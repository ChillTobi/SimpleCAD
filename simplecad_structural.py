"""
SimpleCAD Structural — linear static stress and natural frequencies, the "Structural" study type
of the Thermal window (simplecad_simulation.py loads this file; it has no window of its own).

  * every body is meshed with tetrahedra by gmsh (its surface is re-parametrised and re-meshed
    at the element size, finer on curved faces); quadratic tetrahedra (10 nodes) by default,
    since linear ones are far too stiff in bending.
  * stiffness and mass matrices of the straight-sided elements are assembled in numpy; isotropic
    linear elastic materials (E, ν, density, thermal expansion α from the material list).
  * 3D-printed bodies: transversely isotropic about the build direction (E and strength within a
    layer, the weaker bond across the layers); a solid skin (walls, top and bottom layers) around
    an infill core whose stiffness, strength and density follow the infill share and pattern,
    mixed per element by the share of its volume in the skin. The strength check names the
    failure: layer separation (pull and shear on the layer plane against the bond strength) or
    breaking within the layers (von Mises against the in-layer strength).
  * bodies that touch are bonded: the nodes of one body on the other's surface follow that
    surface (tied by its quadratic shape functions). A separating contact instead keeps them
    from passing into it only while they press on it: stiff springs (penalty) on the closed
    points, along the normal (sliding freely) or in all directions (no sliding, or stuck by
    friction); the points open and close in rounds of linear solves until the state settles.
    With Coulomb friction a point slips once its spring force along the faces passes μ × its
    pressing force; slipping points carry μN against the slip (Newton steps with the turning
    stiffness of that force) until the stick / slip pattern and the slip forces settle.
  * supports (fixed, sliding / roller, pinned on a round face, prescribed displacement) remove
    the constrained directions of their nodes exactly (a prescribed displacement moves them by
    its value); loads: force, pressure, torque on faces, remote loads (a force and moment at a
    point, spread over faces by an RBE3-style coupling, or with a rigid connection: the
    face nodes share the six unknowns of the point), rotation (centrifugal load about the
    axis of the picked faces), gravity, thermal expansion (uniform temperature, or the
    temperatures of a Conduction run).
  * bolts: a beam between the couplings of the two ends of the hole (no extra unknowns: the
    coupling expresses the end displacements by the face nodes); the preload is reached
    exactly for all bolts together by one unit solve per bolt (linear superposition, like a
    locked pretension section), then the bolt check (force, shear, bending, stress, safety).
  * static: one linear solve (direct for small models, else conjugate gradients with a two-level
    preconditioner: Gauss–Seidel around an exact solve on the corner nodes); stresses are recovered at the element corners and averaged per body. Every run
    checks the force balance (reactions against applied loads).
  * modal: the lowest natural frequencies and mode shapes (shift-invert Lanczos).
Units in the window: mm, N, MPa, N·m; the solver works in mm, N, MPa, t (tonnes), s.
"""
import math, time

import numpy as np

import simplecad_simulation as th

GRAVITY_MM_S2 = 9810.0
DEFAULT_MAX_ELEMENTS = 30000
DIRECT_LIMIT = 20000                 # unknowns up to which the sparse direct solver is used
EIGEN_DIRECT_LIMIT = 50000           # natural frequencies: direct factorisation up to here
TIE_TOLERANCE = 0.02                 # share of the element size within which surfaces touch
PIN_PLANAR = 0.9                     # share of Σ n nᵀ along one direction: a flat face


class StructuralUnavailable(th.ThermalError):
    pass


def missing_packages():
    """Names of the pip packages a structural run needs and that are not installed."""
    missing = []
    for module, package in (("gmsh", "gmsh"),):
        try:
            __import__(module)
        except Exception:
            missing.append(package)
    return missing


def _require():
    missing = missing_packages()
    if missing:
        raise StructuralUnavailable(
            "Structural studies need the Python package" + ("s " if len(missing) > 1 else " ") +
            " and ".join(missing) + ". Install with 'pip install " + " ".join(missing) +
            "' (or run 'python build.py --venv').")


# ── materials ─────────────────────────────────────────────────────────────────
def mechanical_properties(props):
    """{"E" MPa, "nu", "yield" MPa or None, "alpha" 1/K, "rho" t/mm³, "brittle"} from the
    material data of the Simulation add-on, or None when the elastic data are missing."""
    if props is None or not props.get("E"):
        return None
    nu = float(props.get("nu") if props.get("nu") is not None else 0.3)
    return {"E": float(props["E"]) * 1000.0, "nu": min(0.49, max(-0.99, nu)),
            "yield": None if not props.get("yield") else float(props["yield"]),
            "alpha": float(props.get("alpha") or 0.0) * 1e-6,
            "rho": float(props.get("density") or 0.0) * 1e-12,
            "brittle": bool(props.get("brittle", False))}


def _lame(E, nu):
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


# ── 3D-printed parts ──────────────────────────────────────────────────────────
# A printed body is transversely isotropic about its build direction (layers: E and strength
# within a layer, across them the weaker bond), with a solid skin (walls, top and bottom layers)
# around an infill core whose stiffness and strength follow the infill share and pattern. Each
# element gets the share of its volume that lies in the skin and mixes the two.
LAYER_SHEAR_HUBER = True             # G across the layers = √(E_in E_across) / 2(1 + ν)
INFILL_FLOOR = 1e-4                  # least stiffness share of an empty core (keeps it solvable)
VERTICAL_FACE = 0.7                  # |n · build| above this: a top or bottom face
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def printed_values(props):
    """(E within a layer MPa, E across the layers MPa, strength within MPa or None, strength
    across MPa or None, estimated) of a material for a printed body."""
    estimated = not props.get("print_E")
    data = th.printed_estimate(props) if estimated else props
    return (float(data["print_E"]) * 1000.0, float(data["print_E_z"]) * 1000.0,
            data.get("print_S") or None, data.get("print_S_z") or None, estimated)


def _iso_tensor(E, nu):
    """Elasticity tensors C_ijkl (k, 3, 3, 3, 3) of isotropic materials."""
    lam, mu = _lame(np.asarray(E, float), np.asarray(nu, float))
    I = np.eye(3)
    return (lam[:, None, None, None, None] * np.einsum("ij,kl->ijkl", I, I) +
            mu[:, None, None, None, None] * (np.einsum("ik,jl->ijkl", I, I) +
                                             np.einsum("il,jk->ijkl", I, I)))


def _layered_tensor(E_in, E_across, nu, build):
    """Elasticity tensors (k, 3, 3, 3, 3) of transversely isotropic materials whose weak axis
    (across the layers) is the unit vector `build`."""
    E_in, E_across = np.asarray(E_in, float), np.asarray(E_across, float)
    k = len(E_in)
    G_in = E_in / (2.0 * (1.0 + nu))
    G_across = np.sqrt(E_in * E_across) / (2.0 * (1.0 + nu))
    S = np.zeros((k, 6, 6))
    S[:, 0, 0] = S[:, 1, 1] = 1.0 / E_in
    S[:, 2, 2] = 1.0 / E_across
    for i, j in ((0, 1), (0, 2), (1, 2)):
        S[:, i, j] = S[:, j, i] = -nu / E_in
    S[:, 3, 3] = S[:, 4, 4] = 1.0 / G_across
    S[:, 5, 5] = 1.0 / G_in
    Cv = np.linalg.inv(S)
    local = np.zeros((k, 3, 3, 3, 3))
    for I, (i, j) in enumerate(_VOIGT):
        for J, (p, q) in enumerate(_VOIGT):
            for a, b in {(i, j), (j, i)}:
                for c, d in {(p, q), (q, p)}:
                    local[:, a, b, c, d] = Cv[:, I, J]
    z = np.asarray(build, float) / max(float(np.linalg.norm(build)), 1e-30)
    x = np.cross(z, np.eye(3)[int(np.argmin(np.abs(z)))])
    x /= np.linalg.norm(x)
    Q = np.stack([x, np.cross(z, x), z])                         # rows: local axes in the world
    return np.einsum("ai,bj,ck,dl,mabcd->mijkl", Q, Q, Q, Q, local)


def infill_factors(settings):
    """(stiffness within a layer, along the build direction, strength within, along) of the
    infill core relative to solid printed material."""
    _title, n_in, n_across, _note = th.INFILL_PATTERNS[settings["pattern"]]
    share = settings["infill"] / 100.0
    if share >= 0.999:
        return 1.0, 1.0, 1.0, 1.0
    return (max(share ** n_in, INFILL_FLOOR), max(share ** n_across, INFILL_FLOOR),
            max(share ** ((n_in + 1.0) / 2.0), INFILL_FLOOR),
            max(share ** ((n_across + 1.0) / 2.0), INFILL_FLOOR))


def _skin_share(model, index, build, settings):
    """Share of each element of body `index` that lies in the solid skin: within the wall
    thickness (walls × line width) of a side face, or within the top / bottom thickness (layers
    × layer height) of a face across the build direction. Distances to the two kinds of faces at
    the corners, linear in between; the share from fixed sample points in each element."""
    from scipy.spatial import cKDTree
    elements = np.flatnonzero(model.element_body == index)
    facets = np.flatnonzero(model.facet_body == index)
    X = model.mesh.p.T
    t = model.mesh.t[:, elements].T                              # (k, 4) corner vertices
    vertices = np.unique(t)
    levels = 4                                                   # sample points on each facet
    bary = np.array([(i, j, levels - i - j) for i in range(levels + 1)
                     for j in range(levels + 1 - i)], float) / levels
    across = np.abs(model.facet_normal[facets] @ build) > VERTICAL_FACE
    points = np.random.default_rng(7).dirichlet(np.ones(4), 64)  # uniform in a tetrahedron
    skin = np.zeros((len(elements), len(points)), bool)
    wall = settings["walls"] * settings["line_mm"]
    cap = settings["top_bottom"] * settings["layer_mm"]
    for kind, thickness in ((~across, wall), (across, cap)):
        if thickness <= 0 or not kind.any():
            continue
        corners = model.facet_nodes[facets[kind]][:, :3]
        samples = np.einsum("sk,fkd->fsd", bary, X[corners]).reshape(-1, 3)
        distance, _nearest = cKDTree(samples).query(X[vertices])
        on_surface = np.zeros(model.nv, bool)
        on_surface[np.unique(corners)] = True
        distance[on_surface[vertices]] = 0.0
        g = np.zeros(model.nv)
        g[vertices] = distance - thickness                        # < 0: in this skin
        skin |= (g[t] @ points.T) < 0.0
    return skin.mean(axis=1), elements, max(wall, cap)


def _material_model(model, jobs, mech, size, notes):
    """Elasticity tensors, densities and strengths per element (printed bodies layered, with skin
    and infill): {"C" (m, 3, 3, 3, 3), "rho_scale" (m,), "S_in" (m,), "S_across" (m,) MPa (0 = no
    strength), "build" (m, 3) (0 for unprinted), "skin" (m,) share}."""
    m = model.mesh.t.shape[1]
    body = model.element_body
    E = np.array([d["E"] for d in mech])[body]
    nu = np.array([d["nu"] for d in mech])[body]
    C = _iso_tensor(E, nu)
    out = {"C": C, "rho_scale": np.ones(m), "skin": np.ones(m), "build": np.zeros((m, 3)),
           "S_in": np.array([d["yield"] or 0.0 for d in mech])[body],
           "S_across": np.array([d["yield"] or 0.0 for d in mech])[body]}
    for index, job in enumerate(jobs):
        settings = job.get("print")
        if not settings:
            continue
        data = mech[index]
        build = np.asarray(job.get("build_dir", (0.0, 0.0, 1.0)), float)
        build /= max(float(np.linalg.norm(build)), 1e-30)
        share, elements, skin_mm = _skin_share(model, index, build, settings)
        f_in, f_across, s_in, s_across = infill_factors(settings)
        E_in = data["E_in"] * (share + (1.0 - share) * f_in)
        E_across = data["E_across"] * (share + (1.0 - share) * f_across)
        C[elements] = _layered_tensor(E_in, E_across, data["nu"], build)
        out["rho_scale"][elements] = share + (1.0 - share) * settings["infill"] / 100.0
        out["skin"][elements] = share
        out["build"][elements] = build
        out["S_in"][elements] = (data["S_in"] or 0.0) * (share + (1.0 - share) * s_in)
        out["S_across"][elements] = (data["S_across"] or 0.0) * (share + (1.0 - share) * s_across)
        if settings["infill"] < 99.9 and skin_mm > 0 and size > 2.0 * skin_mm:
            notes.append(f"'{job['name']}': its walls ({skin_mm:.2g} mm) are thinner than the elements "
                         f"({size:g} mm), so they are spread over the outer elements; that makes "
                         "the part a little too soft in bending. An element size near the wall "
                         "thickness gives the walls more accurately.")
    return out


def _vertex_safety(model, mech, material, vm, sigma):
    """(safety factor, governed by the layer bond) at the corner vertices. Unprinted: strength /
    von Mises. Printed: the smaller of in-layer strength / von Mises and layer bond strength /
    √(pull² + shear²) of the stress on the layer plane (pressing across the layers does not
    separate them). Strengths are the means of the elements at a vertex (skin and infill
    mixed); inf where nothing is known."""
    body = model.element_body
    t = model.mesh.t.T
    count = np.zeros(model.nv)
    np.add.at(count, t.ravel(), 1.0)
    count = np.maximum(count, 1.0)

    def at_vertices(values):
        total = np.zeros((model.nv,) + values.shape[1:])
        np.add.at(total, t.ravel(), np.repeat(values, 4, axis=0))
        return total / count.reshape((-1,) + (1,) * (values.ndim - 1))
    if material is None:
        S_in = np.array([d["yield"] or 0.0 for d in mech])[body]
        S_across, build = np.zeros(len(body)), np.zeros((len(body), 3))
    else:
        S_in, S_across, build = material["S_in"], material["S_across"], material["build"]
    S_in_v, S_across_v, build_v = at_vertices(S_in), at_vertices(S_across), at_vertices(build)
    with np.errstate(divide="ignore", invalid="ignore"):
        util_in = np.where(S_in_v > 0, vm / np.where(S_in_v > 0, S_in_v, 1.0), 0.0)
        length = np.linalg.norm(build_v, axis=1)
        b = build_v / np.maximum(length, 1e-30)[:, None]
        s = sigma
        full = np.stack([np.stack([s[:, 0], s[:, 3], s[:, 5]], 1),
                         np.stack([s[:, 3], s[:, 1], s[:, 4]], 1),
                         np.stack([s[:, 5], s[:, 4], s[:, 2]], 1)], 1)
        traction = np.einsum("vij,vj->vi", full, b)
        normal = (traction * b).sum(1)
        shear = np.linalg.norm(traction - normal[:, None] * b, axis=1)
        across = np.sqrt(np.maximum(normal, 0.0) ** 2 + shear ** 2)
        util_layer = np.where((length > 0.5) & (S_across_v > 0),
                              across / np.where(S_across_v > 0, S_across_v, 1.0), 0.0)
        util = np.maximum(util_in, util_layer)
        safety = np.where(util > 1e-12, 1.0 / util, np.inf)
    return safety, util_layer > util_in


def _stiffness_tensor(model, C):
    """Stiffness matrix with a full elasticity tensor C_ijkl per element (m, 3, 3, 3, 3)."""
    X, t = model.mesh.p.T, model.mesh.t.T
    G, volume = _tet_geometry(X, t)
    L, w = _TET_QUAD
    n = 4 if model.order == 1 else 10

    def block(part):
        k = len(part)
        dN = _shape_gradients(G[part], L, model.order)                       # (k, q, n, 3)
        T1 = np.einsum("kqap,kqbl,q->kabpl", dN, dN, w)                     # ∫ ∂_p N_a ∂_l N_b
        Cm = C[part].transpose(0, 2, 4, 1, 3).reshape(k, 9, 9)              # (p l) × (i j)
        Ke = np.matmul(T1.reshape(k, n * n, 9), Cm).reshape(k, n, n, 3, 3)
        Ke *= volume[part, None, None, None, None]
        return Ke.transpose(0, 1, 3, 2, 4).reshape(k, 3 * n, 3 * n)
    return _assemble_elements(model, block)


# ── meshing ───────────────────────────────────────────────────────────────────
def _weld(V, T):
    V = np.asarray(V, float).reshape(-1, 3)
    T = np.asarray(T, np.int64).reshape(-1, 3)
    scale = max(float(np.ptp(V, axis=0).max()) if len(V) else 1.0, 1e-9)
    _keys, first, inverse = np.unique(np.round(V / (scale * 1e-7)).astype(np.int64), axis=0,
                                      return_index=True, return_inverse=True)
    W = inverse.ravel()[T]
    keep = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    return V[first], W[keep]


ROUND_DIVISIONS = 24                 # elements around a full circle of a round face


def _patch_radius(gmsh, tag):
    """Smallest typical radius of curvature (mm) of a surface patch from its input triangles:
    the turn of the normal between neighbouring triangles over their distance; None for a
    flat patch."""
    try:
        types, _elements, nodes = gmsh.model.mesh.getElements(2, tag)
        node_tags, coords, _p = gmsh.model.mesh.getNodes(2, tag, includeBoundary=True)
    except Exception:
        return None
    if not len(types) or not len(node_tags):
        return None
    lookup = {int(t): i for i, t in enumerate(node_tags)}
    try:
        F = np.array([lookup[int(n)] for n in nodes[0]], np.int64).reshape(-1, 3)
    except KeyError:
        return None
    X = coords.reshape(-1, 3)
    if len(F) < 2:
        return None
    P = X[F]
    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area2 = np.linalg.norm(normal, axis=1)                      # twice the triangle areas
    normal /= np.maximum(area2[:, None], 1e-30)
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    shared = np.flatnonzero(np.all(edges[1:] == edges[:-1], axis=1))
    a, b = owner[shared], owner[shared + 1]
    if not len(a):
        return None
    angle = np.arccos(np.clip((normal[a] * normal[b]).sum(1), -1.0, 1.0))
    curved = angle > 0.02
    if curved.sum() < max(2, 0.1 * len(a)):
        return None
    # the normal turns by `angle` over the widths of the two triangles across their shared edge
    # (their heights over it): radius = mean width / angle
    length = np.linalg.norm(X[edges[shared, 0]] - X[edges[shared, 1]], axis=1)
    width = 0.5 * (area2[a] + area2[b]) / np.maximum(length, 1e-30)
    radius = width[curved] / angle[curved]
    return float(np.percentile(radius, 20))


def mesh_body(V, T, size, name="body"):
    """Tetrahedra (vertices (n, 3) mm, tets (m, 4)) of a closed triangle mesh at the element
    size `size` mm (finer on curved faces)."""
    import gmsh
    W, F = _weld(V, T)
    if len(F) < 4:
        raise th.ThermalError(f"'{name}' has no closed surface to mesh.")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("body")
        surface = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, surface, np.arange(1, len(W) + 1), W.ravel())
        gmsh.model.mesh.addElementsByType(surface, 2, [], (F + 1).ravel())
        try:
            gmsh.model.mesh.classifySurfaces(math.radians(40.0), True, True, math.pi)
            gmsh.model.mesh.createGeometry()
            surfaces = [tag for _dim, tag in gmsh.model.getEntities(2)]
            # round faces (holes, shafts, fillets): finer elements near them, about
            # ROUND_DIVISIONS around a full circle, never below a fifth of the element size
            thresholds = []
            for tag in surfaces:
                radius = _patch_radius(gmsh, tag)
                if radius is None:
                    continue
                local = max(float(size) / 5.0, 2.0 * math.pi * radius / ROUND_DIVISIONS)
                if local >= 0.95 * float(size):
                    continue
                distance = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", [tag])
                gmsh.model.mesh.field.setNumber(distance, "Sampling", 30)
                threshold = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
                gmsh.model.mesh.field.setNumber(threshold, "SizeMin", local)
                gmsh.model.mesh.field.setNumber(threshold, "SizeMax", float(size))
                gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.5 * local)
                gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.5 * local + 2.0 * float(size))
                thresholds.append(threshold)
            loop = gmsh.model.geo.addSurfaceLoop(surfaces)
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            if thresholds:
                smallest = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(smallest, "FieldsList", thresholds)
                gmsh.model.mesh.field.setAsBackgroundMesh(smallest)
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(size))
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0 if thresholds else 1)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)      # Delaunay
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.model.mesh.generate(3)
        except Exception as ex:
            raise th.ThermalError(f"'{name}' could not be meshed with tetrahedra (is its surface "
                                  f"closed and free of self-intersections?): {ex}")
        tags, coords, _param = gmsh.model.mesh.getNodes()
        element_tags, nodes = gmsh.model.mesh.getElementsByType(4)
        if not len(element_tags):
            raise th.ThermalError(f"'{name}' gave no tetrahedra (is its surface closed?).")
    finally:
        gmsh.finalize()
    tags = tags.astype(np.int64)
    lookup = np.full(int(tags.max()) + 1, -1, np.int64)
    lookup[tags] = np.arange(len(tags))
    tets = lookup[nodes.astype(np.int64)].reshape(-1, 4)
    X = coords.reshape(-1, 3)
    used = np.unique(tets)                          # drop nodes of the surface only
    renumber = np.full(len(X), -1, np.int64)
    renumber[used] = np.arange(len(used))
    X, tets = X[used], renumber[tets]
    P = X[tets]
    volume = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), P[:, 3] - P[:, 0])
    flip = volume < 0                                 # positive orientation for scikit-fem
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return X, tets


def auto_element_size(jobs, settings):
    """(element size mm, notes) for the visible bodies: about the element budget in total, and
    at least two elements through thin parts while the budget allows."""
    limit = max(2000, int(settings.get("struct_max_elements", DEFAULT_MAX_ELEMENTS)))
    volumes, thickness = [], []
    for job in jobs:
        volume = abs(th._mesh_volume(job["V"], job["T"]))
        area = th._mesh_area(job["V"], job["T"])
        volumes.append(volume)
        thickness.append(2.0 * volume / max(area, 1e-9))
    total = max(sum(volumes), 1e-9)
    # gmsh fills a volume with about 1.6 × (volume / regular tetrahedron) elements
    budget_size = (1.6 * total * 6.0 * math.sqrt(2.0) / (0.75 * limit)) ** (1.0 / 3.0)
    thin = min(thickness) / 1.6 if thickness else budget_size
    size = min(budget_size, max(thin, budget_size / 2.5))
    notes = []
    if thickness and size > min(thickness) / 1.5:
        notes.append("Some parts are thin for the element size: they get fewer than two elements "
                     "through their thickness (set a smaller element size for more accuracy).")
    return th._nice(size), notes


# ── geometry helpers ──────────────────────────────────────────────────────────
_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))      # scikit-fem / VTK local edge order
_TRI_QUAD = (np.array([[0.445948490915965, 0.445948490915965, 0.108103018168070],
                       [0.445948490915965, 0.108103018168070, 0.445948490915965],
                       [0.108103018168070, 0.445948490915965, 0.445948490915965],
                       [0.091576213509771, 0.091576213509771, 0.816847572980459],
                       [0.091576213509771, 0.816847572980459, 0.091576213509771],
                       [0.816847572980459, 0.091576213509771, 0.091576213509771]]),
             np.array([0.223381589678011] * 3 + [0.109951743655322] * 3))   # degree 4, Σw = 1


def _tri_shape(L, order):
    """Shape functions of a triangle at barycentric points L (q, 3): (q, 3) linear or (q, 6)
    quadratic (corners, then edges 01, 12, 20)."""
    if order == 1:
        return L
    corners = L * (2.0 * L - 1.0)
    edges = 4.0 * np.stack([L[:, 0] * L[:, 1], L[:, 1] * L[:, 2], L[:, 2] * L[:, 0]], axis=1)
    return np.concatenate([corners, edges], axis=1)


def _fit_axis(normals, areas, centres):
    """(unit axis, point on it, planar) of a face from its facet normals: a flat face's axis is
    its normal through its centroid, a round face's the direction normal to all its normals
    through the fitted circle centre."""
    S = (normals[:, :, None] * normals[:, None, :] * areas[:, None, None]).sum(0)
    values, vectors = np.linalg.eigh(S)
    centroid = (centres * areas[:, None]).sum(0) / max(float(areas.sum()), 1e-30)
    if values[2] >= PIN_PLANAR * max(float(values.sum()), 1e-30):
        axis = vectors[:, 2]
        if float((normals * areas[:, None]).sum(0) @ axis) < 0:
            axis = -axis
        return axis, centroid, True
    axis = vectors[:, 0]
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    u = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    x, y = (centres - centroid) @ u, (centres - centroid) @ v
    A = np.stack([x, y, np.ones_like(x)], axis=1) * np.sqrt(areas)[:, None]
    b = (x * x + y * y) * np.sqrt(areas)
    try:
        cx, cy, _c = np.linalg.lstsq(A, b, rcond=None)[0] / np.array([2.0, 2.0, 1.0])
    except np.linalg.LinAlgError:
        cx = cy = 0.0
    return axis, centroid + cx * u + cy * v, False


class _Mesh:
    """Vertices p (3, nv), tetrahedra t (4, m), edges (2, ne), element edges t2e (6, m)."""

    def __init__(self, p, t, edges, t2e):
        self.p, self.t, self.edges, self.t2e = p, t, edges, t2e


# ── element matrices (straight-sided tetrahedra, vectorised over the elements) ──
_TET_QUAD = (np.array([[0.5854101966249685, 0.1381966011250105, 0.1381966011250105, 0.1381966011250105],
                       [0.1381966011250105, 0.5854101966249685, 0.1381966011250105, 0.1381966011250105],
                       [0.1381966011250105, 0.1381966011250105, 0.5854101966249685, 0.1381966011250105],
                       [0.1381966011250105, 0.1381966011250105, 0.1381966011250105, 0.5854101966249685]]),
             np.full(4, 0.25))                              # degree 2, barycentric, Σw = 1


def _tet_geometry(X, t):
    """(∇L of the four corners (m, 4, 3), volumes (m,)) of straight tetrahedra."""
    Xv = X[t]
    J = np.stack([Xv[:, 1] - Xv[:, 0], Xv[:, 2] - Xv[:, 0], Xv[:, 3] - Xv[:, 0]], axis=2)
    volume = np.linalg.det(J) / 6.0
    inverse = np.linalg.inv(J)                                # rows: ∇L1, ∇L2, ∇L3
    G = np.concatenate([-inverse.sum(1, keepdims=True), inverse], axis=1)
    return G, volume


def _shape_gradients(G, L, order):
    """∇N of the element's shape functions at barycentric points L (q, 4): (m, q, n, 3)."""
    if order == 1:
        return np.broadcast_to(G[:, None], (G.shape[0], L.shape[0], 4, 3))
    out = np.empty((G.shape[0], L.shape[0], 10, 3))
    for i in range(4):
        out[:, :, i] = (4.0 * L[None, :, i, None] - 1.0) * G[:, None, i]
    for e, (i, j) in enumerate(_EDGES):
        out[:, :, 4 + e] = 4.0 * (L[None, :, j, None] * G[:, None, i] + L[None, :, i, None] * G[:, None, j])
    return out


def _reference_mass(order):
    """∫ N_a N_b dV / V of a tetrahedron (exact, from ∫ L^α dV = 6 V α! / (|α| + 3)!)."""
    if order == 1:
        return (np.ones((4, 4)) + np.eye(4)) / 20.0
    polys = []                                               # {exponents (4,): coefficient}
    for i in range(4):
        e2, e1 = [0] * 4, [0] * 4
        e2[i], e1[i] = 2, 1
        polys.append({tuple(e2): 2.0, tuple(e1): -1.0})
    for i, j in _EDGES:
        e = [0] * 4
        e[i], e[j] = 1, 1
        polys.append({tuple(e): 4.0})

    def integral(alpha):
        return 6.0 * np.prod([math.factorial(a) for a in alpha]) / math.factorial(sum(alpha) + 3)
    M = np.zeros((10, 10))
    for a, pa in enumerate(polys):
        for b, pb in enumerate(polys):
            M[a, b] = sum(ca * cb * integral(tuple(x + y for x, y in zip(ea, eb)))
                          for ea, ca in pa.items() for eb, cb in pb.items())
    return M


def _assemble_elements(model, block, chunk=4000):
    """Global sparse matrix from element blocks: block(elements) → (k, 3n, 3n)."""
    import scipy.sparse as sp
    el = model.element_nodes()
    n_dof = 3 * model.n_nodes
    dofs = (3 * el[:, :, None] + np.arange(3)).reshape(len(el), -1)
    total = None
    for start in range(0, len(el), chunk):
        part = np.arange(start, min(start + chunk, len(el)))
        Ke = block(part)
        d = dofs[part]
        rows = np.repeat(d[:, :, None], d.shape[1], axis=2).ravel()
        cols = np.repeat(d[:, None, :], d.shape[1], axis=1).ravel()
        matrix = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n_dof, n_dof)).tocsr()
        total = matrix if total is None else total + matrix
    return total


def _stiffness(model, lam, mu):
    X, t = model.mesh.p.T, model.mesh.t.T
    G, volume = _tet_geometry(X, t)
    L, w = _TET_QUAD
    n = 4 if model.order == 1 else 10

    def block(part):
        dN = _shape_gradients(G[part], L, model.order)                       # (k, q, n, 3)
        T1 = np.einsum("kqai,kqbj,q->kabij", dN, dN, w)                     # Σ w ∂N_a/∂x_i ∂N_b/∂x_j
        trace = np.einsum("kabii->kab", T1)
        Ke = lam[part, None, None, None, None] * T1 + \
            mu[part, None, None, None, None] * T1.transpose(0, 1, 2, 4, 3) + \
            (mu[part, None, None] * trace)[..., None, None] * np.eye(3)
        Ke *= volume[part, None, None, None, None]
        return Ke.transpose(0, 1, 3, 2, 4).reshape(len(part), 3 * n, 3 * n)
    return _assemble_elements(model, block)


def _mass(model, rho):
    X, t = model.mesh.p.T, model.mesh.t.T
    _G, volume = _tet_geometry(X, t)
    reference = _reference_mass(model.order)
    n = reference.shape[0]

    def block(part):
        Me = (rho[part] * volume[part])[:, None, None] * reference
        return np.einsum("kab,ij->kaibj", Me, np.eye(3)).reshape(len(part), 3 * n, 3 * n)
    return _assemble_elements(model, block)


def _element_stresses(model, u, lam, mu, material=None):
    """Stress tensors (m, q, 3, 3) at the quadrature points of every element for the
    displacements `u` (no thermal strain)."""
    X, t = model.mesh.p.T, model.mesh.t.T
    G, _volume = _tet_geometry(X, t)
    L, _w = _TET_QUAD
    dN = _shape_gradients(G, L, model.order)                              # (m, q, n, 3)
    Ue = u.reshape(-1, 3)[model.element_nodes()]                          # (m, n, 3)
    grad = np.einsum("mna,mqnb->mqab", Ue, dN)                             # ∂u_a/∂x_b
    eps = 0.5 * (grad + grad.transpose(0, 1, 3, 2))
    if material is None:
        trace = np.trace(eps, axis1=2, axis2=3)
        return 2.0 * mu[:, None, None, None] * eps + (lam[:, None] * trace)[..., None, None] * np.eye(3)
    return np.einsum("mijkl,mqkl->mqij", material["C"], eps)


def _geometric_stiffness(model, sigma):
    """Stress (geometric) stiffness ∫ ∇N_a · σ · ∇N_b dV δ_ij of the stresses `sigma` (m, q, 3, 3):
    a part under tension gets stiffer against bending (a spinning blade)."""
    X, t = model.mesh.p.T, model.mesh.t.T
    G, volume = _tet_geometry(X, t)
    L, w = _TET_QUAD
    n = 4 if model.order == 1 else 10

    def block(part):
        dN = _shape_gradients(G[part], L, model.order)                     # (k, q, n, 3)
        Ke = np.einsum("kqai,kqij,kqbj,q->kab", dN, sigma[part], dN, w) * volume[part, None, None]
        return np.einsum("kab,ij->kaibj", Ke, np.eye(3)).reshape(len(part), 3 * n, 3 * n)
    return _assemble_elements(model, block)


def _spin_softening(model, rho, axis, omega, mask):
    """−ω² ∫ ρ N_a N_b (I − a aᵀ) dV of the turning elements: the centrifugal force grows as a
    point moves away from the axis, which softens motion across it."""
    X, t = model.mesh.p.T, model.mesh.t.T
    _G, volume = _tet_geometry(X, t)
    reference = _reference_mass(model.order)
    n = reference.shape[0]
    a = np.asarray(axis, float)
    across = np.eye(3) - np.outer(a, a)

    def block(part):
        Me = (rho[part] * volume[part] * mask[part])[:, None, None] * reference
        return -omega ** 2 * np.einsum("kab,ij->kaibj", Me, across).reshape(len(part), 3 * n, 3 * n)
    return _assemble_elements(model, block)


def _body_load_weights(model):
    """∫ N_a dV per element node (m, n)."""
    _G, volume = _tet_geometry(model.mesh.p.T, model.mesh.t.T)
    if model.order == 1:
        return np.repeat(volume[:, None] / 4.0, 4, axis=1)
    return np.concatenate([np.repeat(-volume[:, None] / 20.0, 4, axis=1),
                           np.repeat(volume[:, None] / 5.0, 6, axis=1)], axis=1)


def _thermal_load(model, k3, delta_vertex):
    """∫ (3λ + 2μ) α ΔT ∂N_a/∂x_i dV per degree of freedom (ΔT linear in each element); with
    `k3` a tensor per element (m, 3, 3) — α C_ijkk of an anisotropic material — ∫ β_ij ΔT
    ∂N_a/∂x_j dV."""
    G, volume = _tet_geometry(model.mesh.p.T, model.mesh.t.T)
    L, w = _TET_QUAD
    dN = _shape_gradients(G, L, model.order)                                    # (m, q, n, 3)
    delta_q = delta_vertex[model.mesh.t.T] @ L.T                               # (m, q)
    if np.ndim(k3) == 3:
        nodal = np.einsum("mqaj,mij,mq,q->mai", dN, k3, delta_q, w) * volume[:, None, None]
    else:
        nodal = np.einsum("mqai,mq,q->mai", dN, delta_q, w) * (k3 * volume)[:, None, None]
    f = np.zeros(3 * model.n_nodes)
    el = model.element_nodes()
    for c in range(3):
        np.add.at(f, 3 * el.ravel() + c, nodal[:, :, c].ravel())
    return f


class _Model:
    """The tetrahedra of all bodies in one mesh, their nodes (corners, then edge midpoints of
    quadratic elements) and the boundary facets with the body face they lie on."""

    def __init__(self, meshes, order):
        self.order = order
        points, tets, body = [], [], []
        offset = 0
        for index, (X, T) in enumerate(meshes):
            points.append(X)
            tets.append(T + offset)
            body.append(np.full(len(T), index, np.int64))
            offset += len(X)
        X = np.concatenate(points)
        t = np.concatenate(tets)
        self.nv = len(X)
        # edges (sorted vertex pairs) and the element-to-edge table in _EDGES order
        pairs = np.sort(t[:, np.array(_EDGES)].reshape(-1, 2), axis=1)
        keys = pairs[:, 0] * self.nv + pairs[:, 1]
        self._edge_keys, first, t2e = np.unique(keys, return_index=True, return_inverse=True)
        edges = pairs[first].T                                    # (2, ne)
        self.mesh = _Mesh(X.T, t.T, edges, t2e.reshape(-1, 6).T)
        self.element_body = np.concatenate(body)
        self.vertex_body = np.zeros(self.nv, np.int64)
        self.vertex_body[t.ravel()] = np.repeat(self.element_body, 4)
        self.ne = edges.shape[1] if order == 2 else 0
        self.n_nodes = self.nv + self.ne
        self.nodes = X if order == 1 else np.concatenate([X, 0.5 * (X[edges[0]] + X[edges[1]])])
        # boundary facets (a face of one element only), outward
        faces = t[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
        face_keys = np.sort(faces, axis=1)
        _u, index, counts = np.unique(face_keys, axis=0, return_index=True, return_counts=True)
        single = index[counts == 1]
        F = faces[single].copy()
        owner = single // 4
        P = X[F]
        normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        apex = X[self.mesh.t[:, owner].T].sum(1) - P.sum(1)             # the fourth corner
        inward = np.einsum("ij,ij->i", normal, apex - P[:, 0]) > 0
        F[inward] = F[inward][:, [0, 2, 1]]
        normal[inward] *= -1.0
        self.facets = F                               # (k, 3) corner vertices, outward
        self.facet_area = 0.5 * np.linalg.norm(normal, axis=1)
        self.facet_normal = normal / np.maximum(2.0 * self.facet_area[:, None], 1e-30)
        self.facet_centre = P.mean(1)
        self.facet_body = self.element_body[owner]
        self.facet_face = np.full(len(F), -1, np.int64)
        self.facet_nodes = self._facet_nodes(F)

    def edge_index(self, a, b):
        """Indices of the mesh edges between vertices a and b (arrays)."""
        keys = np.minimum(a, b) * self.nv + np.maximum(a, b)
        return np.minimum(np.searchsorted(self._edge_keys, keys), len(self._edge_keys) - 1)

    def _facet_nodes(self, F):
        """Nodes of the facets: (k, 3) linear or (k, 6) quadratic (corners, edges 01, 12, 20)."""
        if self.order == 1:
            return F
        e = [self.nv + self.edge_index(F[:, a], F[:, b]) for a, b in ((0, 1), (1, 2), (2, 0))]
        return np.concatenate([F, np.stack(e, axis=1)], axis=1)

    def element_nodes(self):
        """(m, 4) or (m, 10) nodes per element (corners, then edges in _EDGES order)."""
        t = self.mesh.t.T
        if self.order == 1:
            return t
        e = self.nv + self.mesh.t2e.T
        return np.concatenate([t, e], axis=1)


def _label_facets(model, jobs, size):
    """Body face index of every boundary facet: the nearest point sampled on the body's
    original faces whose normal agrees."""
    from scipy.spatial import cKDTree
    for index, job in enumerate(jobs):
        mine = np.flatnonzero(model.facet_body == index)
        if not len(mine) or not job["faces"]:
            continue
        T = np.asarray(job["T"], np.int64).reshape(-1, 3)
        V = np.asarray(job["V"], float)
        face_of = np.full(len(T), -1, np.int64)
        for f, tris in enumerate(job["faces"]):
            face_of[np.asarray(tris, np.int64)] = f
        points, _tris, source = th.refine_triangles(V, T, max(size / 3.0, 1e-3), with_source=True)
        P = V[T]
        tri_normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        tri_normal /= np.maximum(np.linalg.norm(tri_normal, axis=1, keepdims=True), 1e-30)
        tree = cKDTree(points)
        k = min(12, len(points))
        _d, near = tree.query(model.facet_centre[mine], k=k)
        near = near.reshape(len(mine), k)
        agree = (tri_normal[source[near]] * model.facet_normal[mine][:, None, :]).sum(2) > 0.5
        choice = np.where(agree.any(1), np.argmax(agree, axis=1), 0)
        model.facet_face[mine] = face_of[source[near[np.arange(len(mine)), choice]]]


# ── supports, ties and the reduced system ─────────────────────────────────────
def _nullspace_rows(vectors):
    """(constrained basis (k, 3), free basis (3 − k, 3)) of the directions in `vectors`."""
    if not len(vectors):
        return np.zeros((0, 3)), np.eye(3)
    _u, s, vt = np.linalg.svd(np.asarray(vectors, float))
    rank = int((s > 1e-6 * max(s[0], 1e-30)).sum())
    return vt[:rank], vt[rank:]


def _ties(model, jobs, size, supported):
    """Touching surfaces: {slave node: ([(master node, weight)], unit normal of the master
    facet (out of the master body), (slave body, master body))} — the boundary nodes of one
    body that lie on another body's surface (bonded: they follow it; separating contact:
    they may not pass into it)."""
    from scipy.spatial import cKDTree
    tolerance = max(TIE_TOLERANCE * size, 1e-4)
    order = model.order
    n_local = 3 if order == 1 else 6
    nodes = model.nodes
    # outward direction of every boundary node (area-weighted facet normals): where several
    # facets are within reach (the rim of a joint face), the node lies on the one facing it
    node_dir = np.zeros((model.n_nodes, 3))
    np.add.at(node_dir, model.facet_nodes[:, :n_local].ravel(),
              np.repeat(model.facet_normal * model.facet_area[:, None], n_local, axis=0))
    node_dir /= np.maximum(np.linalg.norm(node_dir, axis=1, keepdims=True), 1e-30)
    boxes = []
    for index in range(len(jobs)):
        mine = model.facet_nodes[model.facet_body == index].ravel()
        boxes.append((nodes[mine].min(0) - tolerance, nodes[mine].max(0) + tolerance)
                     if len(mine) else None)
    slaves = {}
    for a in range(len(jobs)):
        for b in range(len(jobs)):
            if a == b or boxes[a] is None or boxes[b] is None:
                continue
            if np.any(boxes[a][1] < boxes[b][0]) or np.any(boxes[b][1] < boxes[a][0]):
                continue
            # the body with the finer surface mesh follows the other one (once per pair)
            area_a = model.facet_area[model.facet_body == a].mean()
            area_b = model.facet_area[model.facet_body == b].mean()
            if (area_a, a) > (area_b, b):
                continue
            candidates = np.unique(model.facet_nodes[model.facet_body == a].ravel())
            inside = np.all((nodes[candidates] >= boxes[b][0]) & (nodes[candidates] <= boxes[b][1]), axis=1)
            candidates = candidates[inside]
            if not len(candidates):
                continue
            target = np.flatnonzero(model.facet_body == b)
            tree = cKDTree(model.facet_centre[target])
            k = min(8, len(target))
            _d, near = tree.query(nodes[candidates], k=k)
            near = target[near.reshape(len(candidates), k)]
            P = nodes[model.facets[near]]                              # (c, k, 3, 3)
            p = nodes[candidates][:, None, :]
            e0, e1 = P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0]
            d = p - P[:, :, 0]
            a00, a01, a11 = (e0 * e0).sum(-1), (e0 * e1).sum(-1), (e1 * e1).sum(-1)
            b0, b1 = (d * e0).sum(-1), (d * e1).sum(-1)
            det = np.maximum(a00 * a11 - a01 * a01, 1e-30)
            s = (a11 * b0 - a01 * b1) / det
            t = (a00 * b1 - a01 * b0) / det
            margin = 1e-3
            inside_tri = (s >= -margin) & (t >= -margin) & (s + t <= 1.0 + margin)
            closest = P[:, :, 0] + s[..., None] * e0 + t[..., None] * e1
            distance = np.linalg.norm(p - closest, axis=-1)
            distance = np.where(inside_tri, distance, np.inf)
            within = distance <= tolerance
            facing = (model.facet_normal[near] * node_dir[candidates][:, None, :]).sum(-1)
            best = np.where(within.any(1), np.argmin(np.where(within, facing, np.inf), axis=1),
                            np.argmin(distance, axis=1))
            rows = np.arange(len(candidates))
            ok = distance[rows, best] <= tolerance
            for c in np.flatnonzero(ok):
                node = int(candidates[c])
                if node in slaves or node in supported:
                    continue
                facet = near[c, best[c]]
                ss, tt = float(np.clip(s[c, best[c]], 0, 1)), float(np.clip(t[c, best[c]], 0, 1))
                L = np.array([[max(0.0, 1.0 - ss - tt), ss, tt]])
                L /= L.sum()                # just outside the facet: back onto it (weights sum to 1)
                weights = _tri_shape(L, order)[0]
                masters = model.facet_nodes[facet][:n_local]
                slaves[node] = ([(int(m), float(w)) for m, w in zip(masters, weights) if abs(w) > 1e-12],
                                model.facet_normal[facet].copy(), (a, b))
    return slaves


def _reduction(model, constraints, slaves, rigid=()):
    """Sparse T (3 n_nodes × n_reduced) with u = T q: tied nodes follow their masters, supported
    nodes keep only their free directions. `rigid`: [{"nodes", "point"}], sets of nodes that
    move as one rigid body: each set shares six unknowns, the translation of its point and the
    rotation about it (nodes that are tied or supported keep that instead; "columns" is set to
    the first of the six, "count" to the nodes that follow). Also returns R, R_coarse (R with
    the rigid columns as their least-squares inverse, for the coarse space) and the ties W."""
    import scipy.sparse as sp
    n = model.n_nodes
    rows, cols, vals = list(range(n)), list(range(n)), [1.0] * n
    is_slave = np.zeros(n, bool)
    for node, masters in slaves.items():
        is_slave[node] = True
        rows[node] = None
    rows = [r for r in rows if r is not None]
    cols = list(rows)
    vals = [1.0] * len(rows)
    for node, masters in slaves.items():
        for master, weight in masters:
            rows.append(node); cols.append(master); vals.append(weight)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    for _round in range(8):                     # chains: a master that follows another body
        if not is_slave[W.indices].any():
            break
        W = (W @ W).tocsr()
        W.eliminate_zeros()
    if is_slave[W.indices].any():                 # a loop of ties: cut it
        W = W.tocoo()
        keep = ~is_slave[W.col]
        W = sp.csr_matrix((W.data[keep], (W.row[keep], W.col[keep])), shape=(n, n))
    independent = np.flatnonzero(~is_slave)
    # supports: free directions of the independent nodes
    r_rows, r_cols, r_vals, column = [], [], [], 0
    free_bases = {}
    in_rigid = np.zeros(n, bool)
    blocks = []                                 # (rows, first column, B, B (BᵀB)⁻¹) of rigid sets
    for entry in rigid:
        mine = np.array([int(k) for k in entry["nodes"] if not is_slave[k] and not in_rigid[k]
                         and int(k) not in constraints], np.int64)
        entry["columns"], entry["count"] = column, len(mine)
        if len(mine) < 3:
            entry["columns"] = None
            continue
        in_rigid[mine] = True
        B = np.zeros((3 * len(mine), 6))        # u = t + θ × r
        for c in range(3):
            B[c::3, c] = 1.0
        B[:, 3:] = -_skew(model.nodes[mine] - np.asarray(entry["point"], float)).reshape(-1, 3)
        dofs = (3 * mine[:, None] + np.arange(3)).ravel()
        blocks.append((dofs, column, B, B @ np.linalg.pinv(B.T @ B)))
        r_rows += list(np.repeat(dofs, 6)); r_cols += list(np.tile(column + np.arange(6), len(dofs)))
        r_vals += list(B.ravel())
        column += 6
    for node in independent:
        node = int(node)
        if in_rigid[node]:
            continue
        vectors = constraints.get(node)
        if vectors is None:
            basis = np.eye(3)
        else:
            _constrained, basis = _nullspace_rows(vectors)
            free_bases[node] = basis
        for direction in basis:
            for c in range(3):
                if abs(direction[c]) > 1e-14:
                    r_rows.append(3 * node + c); r_cols.append(column); r_vals.append(direction[c])
            column += 1
    R = sp.csr_matrix((r_vals, (r_rows, r_cols)), shape=(3 * n, column))
    R_coarse = R
    if blocks:
        R_coarse = R.tolil()
        for dofs, first, _B, B_inverse in blocks:
            R_coarse[np.ix_(dofs, first + np.arange(6))] = B_inverse
        R_coarse = R_coarse.tocsr()
    W3 = sp.kron(W, sp.identity(3, format="csr"), format="csr")
    return (W3 @ R).tocsr(), R, R_coarse, W3


def _skew(v):
    """[v]× of vectors (k, 3): (k, 3, 3) with [v]× u = v × u."""
    v = np.asarray(v, float).reshape(-1, 3)
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -v[:, 2], v[:, 1]
    out[:, 1, 0], out[:, 1, 2] = v[:, 2], -v[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -v[:, 1], v[:, 0]
    return out


def _coupling(model, facets, consistent=True):
    """RBE3-style coupling of a point to the nodes of boundary facets: {"nodes", "w" (weights
    ∫N dA), "W", "centre" (weighted centroid), "r" (node − centre), "Qinv"}. `consistent`: the
    weights of the element's own shape functions (loads); else the corners with a third of
    each facet's area (stiff connections: fewer nodes)."""
    areas = model.facet_area[facets]
    if consistent and model.order == 2:
        fn = model.facet_nodes[facets]
        L_q, w_q = _TRI_QUAD
        wn = areas[:, None] * (w_q @ _tri_shape(L_q, 2))[None, :]
    else:
        fn = model.facets[facets]
        wn = np.repeat(areas[:, None] / 3.0, 3, axis=1)
    nodes, inverse = np.unique(fn.ravel(), return_inverse=True)
    w = np.zeros(len(nodes))
    np.add.at(w, inverse.ravel(), wn.ravel())
    keep = w > 1e-12 * max(float(w.max()), 1e-300)
    nodes, w = nodes[keep], w[keep]
    x = model.nodes[nodes]
    W = float(w.sum())
    centre = (w[:, None] * x).sum(0) / max(W, 1e-300)
    r = x - centre
    Q = (w[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) -
                             r[:, :, None] * r[:, None, :])).sum(0)
    return {"nodes": nodes, "w": w, "W": W, "centre": centre, "r": r, "Qinv": np.linalg.pinv(Q)}


def _coupling_matrix(cp, point):
    """(6, 3k) dense: the translation of `point` and the rotation of the coupling from the
    displacements of its k nodes (weighted mean translation, least-squares rotation)."""
    d = np.asarray(point, float) - cp["centre"]
    k = len(cp["nodes"])
    G_rot = np.einsum("ab,kbc->kac", cp["Qinv"], cp["w"][:, None, None] * _skew(cp["r"]))
    G_tr = (cp["w"] / cp["W"])[:, None, None] * np.eye(3) - np.einsum("ab,kbc->kac", _skew(d)[0], G_rot)
    G = np.empty((6, 3 * k))
    G[:3] = G_tr.transpose(1, 0, 2).reshape(3, 3 * k)
    G[3:] = G_rot.transpose(1, 0, 2).reshape(3, 3 * k)
    return G


def _frame(axis):
    """3×3 rows: the unit axis and two unit directions normal to it."""
    axis = np.asarray(axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-300)
    e1 = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    e1 /= np.linalg.norm(e1)
    return np.stack([axis, e1, np.cross(axis, e1)])


def _beam_stiffness(E, G, A, I, J, length, axis):
    """12×12 stiffness of a straight Euler–Bernoulli beam (two nodes with three translations and
    three rotations each) along `axis`, in world directions."""
    L = float(length)
    k = np.zeros((12, 12))
    ea, gj = E * A / L, G * J / L
    a, b, c, d = 12.0 * E * I / L ** 3, 6.0 * E * I / L ** 2, 4.0 * E * I / L, 2.0 * E * I / L
    for (i, j), value in (((0, 0), ea), ((6, 6), ea), ((0, 6), -ea),
                          ((3, 3), gj), ((9, 9), gj), ((3, 9), -gj)):
        k[i, j] = k[j, i] = value
    # bending in the local xy plane (v, θz) and xz plane (w, θy)
    for (v1, t1, v2, t2), s in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):
        block = np.array([[a, s * b, -a, s * b], [s * b, c, -s * b, d],
                          [-a, -s * b, a, -s * b], [s * b, d, -s * b, c]])
        index = np.array([v1, t1, v2, t2])
        k[np.ix_(index, index)] = block
    R = _frame(axis)
    T = np.kron(np.eye(4), R)
    return T.T @ k @ T


BOLT_FRICTION = 0.12                 # thread and head friction for the tightening-torque estimate
BOLT_PRELOAD_SHARE = 0.7             # usual preload: 70 % of the yield load (VDI 2230 ballpark)
BOLT_SLIP_FRICTION = 0.15            # between the clamped parts, for the slip hint


def bolt_data(size, grade):
    """{"d", "pitch", "As", "Rp", "Rm", "E"} of a metric bolt (mm, mm², MPa)."""
    d, pitch, As = th.BOLT_SIZES.get(size, th.BOLT_SIZES["M6"])
    Rp, Rm, E = th.BOLT_GRADES.get(grade, th.BOLT_GRADES["8.8"])
    return {"d": d, "pitch": pitch, "As": As, "Rp": Rp, "Rm": Rm, "E": E}


def bolt_preload(condition):
    """Preload in N of a bolt condition: its own value or the usual share of the yield load."""
    data = bolt_data(condition.get("bolt_size", "M6"), condition.get("bolt_grade", "8.8"))
    if condition.get("preload_auto", True):
        return BOLT_PRELOAD_SHARE * data["Rp"] * data["As"]
    return max(0.0, float(condition.get("preload_n", 0.0)))


def bolt_torque(data, preload):
    """Tightening torque in N·m for a preload (VDI 2230 form, μ 0.12, head bearing ≈ 1.35 d)."""
    d2 = data["d"] - 0.6495 * data["pitch"]
    return preload * (0.16 * data["pitch"] + 0.58 * d2 * BOLT_FRICTION +
                      BOLT_FRICTION * 1.35 * data["d"] / 2.0) / 1000.0


def _bolt_ends(model, facets):
    """(axis, [facets of the head end], [facets of the nut end], clamp length mm) of a bolt from
    the picked faces: the faces are grouped along the fitted axis; the first and last group
    are the two ends. None when all faces lie at one place along the axis."""
    normals, areas = model.facet_normal[facets], model.facet_area[facets]
    axis, _centre, _planar = _fit_axis(normals, areas, model.facet_centre[facets])
    along = model.facet_centre[facets] @ axis
    keys = model.facet_body[facets] * 1_000_000 + model.facet_face[facets]
    groups = []
    for key in np.unique(keys):
        mine = keys == key
        groups.append([float(along[mine].min()), float(along[mine].max()), facets[mine]])
    groups.sort(key=lambda g: 0.5 * (g[0] + g[1]))
    clusters = []
    for low, high, members in groups:
        if clusters and low <= clusters[-1][1] + 1e-6:
            clusters[-1][1] = max(clusters[-1][1], high)
            clusters[-1][2] = np.concatenate([clusters[-1][2], members])
        else:
            clusters.append([low, high, members])
    if len(clusters) < 2:
        return None
    nodes = model.nodes[model.facet_nodes[facets].ravel()] @ axis
    return axis, clusters[0][2], clusters[-1][2], float(nodes.max() - nodes.min())


CONTACT_PENALTY = 100.0              # contact spring: this × E × node area / element size
CONTACT_ITERATIONS = 40              # most open / close rounds of the contact state
FRICTION_ITERATIONS = 120            # most rounds with friction (stick / slip and the slip forces)
FRICTION_TOLERANCE = 1e-5            # slip forces settled: change below this × the largest one
FLIP_LIMIT = 4                       # stick ⇄ slip changes of a point before it stays slipping
# contact point states
OPEN, CLOSED, SLIPPING = 0, 1, 2     # closed: stuck where friction (or no sliding) holds it


def _node_areas(model, slaves, normals):
    """Surface area (mm²) each contact point (boundary node `slaves[i]`, contact normal
    `normals[i]` of the other part) stands for: its share of the facets that face the other part,
    as an even pressure loads them (quadratic facets: the edge midpoints a third each, the
    corners nothing; linear: a third each). Facets at the rim that face sideways do not count.
    (Springs in proportion to the even-pressure loads keep the contact pressure smooth; with
    lumped shares the corners of quadratic facets would carry little or pull.)"""
    if model.order == 2:
        shares = np.array([0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3])
    else:
        shares = np.full(3, 1 / 3)
    point_of = np.full(model.n_nodes, -1, np.int64)
    point_of[slaves] = np.arange(len(slaves))
    nodes = model.facet_nodes[:, :len(shares)]
    points = point_of[nodes]                                       # (facets, local nodes)
    facet, local = np.nonzero(points >= 0)
    index = points[facet, local]
    facing = (model.facet_normal[facet] * normals[index]).sum(1) < -0.5
    area = np.zeros(len(slaves))
    np.add.at(area, index[facing], model.facet_area[facet[facing]] * shares[local[facing]])
    return area


def _contact_set(model, points, names, E_body, size):
    """The contact points of separating contacts from `points` [(slave, masters, normal, pair,
    mode, μ)]: sparse operators (rows = points) of the normal gap and the relative displacement
    along X, Y, Z, penalty stiffness, friction coefficient (0: sliding freely, inf: no sliding)
    and the contact each point belongs to."""
    import scipy.sparse as sp
    n_dof = 3 * model.n_nodes
    # points without a share of the facing area (corners of quadratic facets) are left free
    area = _node_areas(model, np.array([p[0] for p in points], np.int64),
                       np.array([p[2] for p in points]).reshape(-1, 3))
    points = [p for p, a in zip(points, area) if a > 0.0]
    if not points:
        return None
    k = len(points)
    rows, cols, weights = [], [], []
    for i, (slave, masters, _normal, _pair, _mode, _mu) in enumerate(points):
        rows.append(i); cols.append(slave); weights.append(1.0)
        for master, w in masters:
            rows.append(i); cols.append(master); weights.append(-w)
    rows, cols, weights = np.array(rows), np.array(cols), np.array(weights)
    normals = np.array([p[2] for p in points]).reshape(-1, 3)
    relative = [sp.csr_matrix((weights, (rows, 3 * cols + d)), shape=(k, n_dof)) for d in range(3)]
    gap = sp.csr_matrix((weights * normals[rows, 0], (rows, 3 * cols)), shape=(k, n_dof)) + \
        sp.csr_matrix((weights * normals[rows, 1], (rows, 3 * cols + 1)), shape=(k, n_dof)) + \
        sp.csr_matrix((weights * normals[rows, 2], (rows, 3 * cols + 2)), shape=(k, n_dof))
    slaves = np.array([p[0] for p in points], np.int64)
    pairs = [p[3] for p in points]
    E = np.array([min(E_body[a], E_body[b]) for a, b in pairs])
    node_area = area[area > 0.0]
    mu = np.array([math.inf if p[4] == "separating_rough" else
                   max(0.0, float(p[5])) if p[4] == "separating_friction" else 0.0 for p in points])
    return {"gap": gap.tocsr(), "relative": relative, "normal": normals,
            "k": CONTACT_PENALTY * E * node_area / max(size, 1e-9), "area": node_area,
            "mu": mu, "rough": np.isinf(mu), "friction": np.isfinite(mu) & (mu > 0.0),
            "contact": np.array([names[frozenset(p[3])] for p in points], np.int64),
            "slaves": slaves, "points": model.nodes[slaves]}


def _contact_stiffness(contact, state, turn=None):
    """Penalty stiffness (full sparse) of the closed contact points: along the normal only
    (sliding freely, or slipping), or in all directions (stuck by friction, no sliding). `turn`
    (k × 3 × 3): for slipping points the stiffness of the friction force's direction, μN/|t|
    across the slip within the faces (the tangent of Coulomb's law; without it the slip
    directions swing from round to round)."""
    import scipy.sparse as sp
    k = contact["k"]
    held = (state == CLOSED) & (contact["mu"] > 0.0)
    along_normal = (state > OPEN) & ~held
    K = contact["gap"].T @ sp.diags(k * along_normal) @ contact["gap"]
    R = contact["relative"]
    if held.any():
        stick = sp.diags(k * held)
        for Rd in R:
            K = K + Rd.T @ stick @ Rd
    if turn is not None and (state == SLIPPING).any():
        for d in range(3):
            for e in range(3):
                K = K + R[d].T @ sp.diags(turn[:, d, e] * (state == SLIPPING)) @ R[e]
    return K.tocsr()


def _friction_load(contact, slip_force):
    """Nodal forces (full vector) of the slip forces (k × 3, the force on the slave point; its
    master points get the opposite, spread by their weights)."""
    return sum((R.T @ slip_force[:, d] for d, R in enumerate(contact["relative"])),
               np.zeros(contact["relative"][0].shape[1]))


def _tangential(contact, u):
    """Relative displacement of every contact point along the faces (k × 3)."""
    relative = np.stack([R @ u for R in contact["relative"]], axis=1)
    n = contact["normal"]
    return relative - (relative * n).sum(1)[:, None] * n


def _contact_update(contact, state, u, slip_dir=None, allow_slip=False, flips=None):
    """The contact state for the displacements u: a closed point that pulls opens, an open
    point that passes into the other part closes (stuck). With friction (allow_slip), Coulomb's
    law with the contact spring as its elastic part: a point sticks while the spring force
    along the faces, k |t|, stays within μ × its pressing force, else it slips along t with the
    force μ N against it. `flips` counts the stick ⇄ slip changes of every point (updated in
    place); a point that keeps changing (at the edge of the slipping zone) stays slipping at
    the friction limit. (new state, gaps, normal forces N (pressing > 0), slip directions
    (k × 3), slip forces on the slave points (k × 3), the turning stiffness of the slipping
    points (k × 3 × 3, see _contact_stiffness))."""
    gap = contact["gap"] @ u
    closed = state > OPEN
    force = np.where(closed, -contact["k"] * gap, 0.0)
    scale = max(float(np.abs(force).max()), 1e-12)
    reach = max(float(np.abs(gap).max()), 1e-12)
    new = state.copy()
    new[closed & (force < -1e-9 * scale)] = OPEN
    new[~closed & (gap < -1e-9 * reach)] = CLOSED
    n_points = len(state)
    direction = np.zeros((n_points, 3)) if slip_dir is None else slip_dir.copy()
    slip_force = np.zeros((n_points, 3))
    turn = np.zeros((n_points, 3, 3))
    friction = contact["friction"]
    if not allow_slip or not friction.any():
        new[new == SLIPPING] = CLOSED
        return new, gap, force, direction, slip_force, turn
    t = _tangential(contact, u)
    length = np.linalg.norm(t, axis=1)
    tiny = 1e-12 * max(float(length.max()), 1e-30)
    capacity = contact["mu"] * np.maximum(force, 0.0)
    capacity[~friction] = 0.0
    trial = contact["k"] * length                     # the force along the faces if it stuck
    stays = friction & closed & (new > OPEN)
    beyond = trial > capacity * (1.0 + 1e-6) + 1e-12 * scale
    within = trial < capacity * (1.0 - 1e-6)
    new[stays & beyond] = SLIPPING
    new[stays & within & (state == SLIPPING)] = CLOSED
    if flips is not None:
        flips[stays & ((new == SLIPPING) != (state == SLIPPING))] += 1
        new[stays & (flips >= FLIP_LIMIT)] = SLIPPING
    # a slipping point moves along t; one that stays within its elastic reach keeps its direction
    moving = (new == SLIPPING) & ~within & (length > tiny)
    direction[moving] = t[moving] / length[moving, None]
    sliding = new == SLIPPING
    slip_force[sliding] = -capacity[sliding, None] * direction[sliding]
    # Coulomb's law T = −μN t/|t| turns with t: linearised, T ≈ −μN t̂ − (μN/|t|)(P − t̂ t̂ᵀ) t
    # (P: the plane of the faces); the second part is a spring across the slip (at most k)
    n = contact["normal"]
    plane = np.eye(3)[None, :, :] - n[:, :, None] * n[:, None, :]
    across = plane - direction[:, :, None] * direction[:, None, :]
    spring = np.minimum(capacity / np.maximum(length, tiny), contact["k"])
    turn[sliding] = spring[sliding, None, None] * across[sliding]
    return new, gap, force, direction, slip_force, turn


def _contact_report(contact, names, state, gap, force, u, preload_state=None, slip_force=None):
    """Per separating contact: share of the touching area that is closed (and slipping), the
    pressing force, the highest pressure, the widest opening, the force along the faces, how
    far it slips; the open and the slipping points for the view."""
    out = []
    closed = state > OPEN
    t = _tangential(contact, u)
    along = -contact["k"][:, None] * t                      # stuck: the spring along the faces
    along[~closed | (contact["mu"] <= 0.0) | (state == SLIPPING)] = 0.0
    if slip_force is not None:
        along = along + slip_force
    disp = u.reshape(-1, 3)
    for name, index in names.items():
        mine = contact["contact"] == index
        if not mine.any():
            continue
        area = contact["area"][mine]
        total = max(area.sum(), 1e-30)
        share = float(area[closed[mine]].sum() / total)
        slipping = mine & (state == SLIPPING)
        mu = contact["mu"][mine]
        out.append({"name": name, "area_mm2": float(area.sum()), "closed_share": share,
                    "preload_share": None if preload_state is None else
                    float(area[preload_state[mine] > OPEN].sum() / total),
                    "force": float(force[mine].sum()),
                    "pressure_max": float((force[mine] / area).max()) if mine.any() else 0.0,
                    "opening_max": float(max(gap[mine].max(), 0.0)),
                    "sideways": float(np.linalg.norm(along[mine].sum(0))),
                    "mu": float(mu[0]) if np.isfinite(mu[0]) else None,
                    "rough": bool(np.isinf(mu[0])),
                    "slip_share": float(area[(state[mine] == SLIPPING)].sum() / total),
                    "slip_max": float(np.linalg.norm(t[slipping], axis=1).max()) if slipping.any() else 0.0,
                    "points": int(mine.sum()), "open_points": contact["points"][mine & ~closed],
                    "open_disp": disp[contact["slaves"][mine & ~closed]],
                    "slip_points": contact["points"][slipping],
                    "slip_disp": disp[contact["slaves"][slipping]]})
    return out


def _bolt_setup(model, facets, condition, messages):
    """A bolt between the two ends of its picked faces: {"K" (its stiffness, full sparse), "Gb"
    (12 × dofs: end displacements and rotations), "Kb", "pair" (the unit pull), "k" (axial
    stiffness N/mm), ...}, or None (with a message)."""
    import scipy.sparse as sp
    name = condition["name"]
    ends = _bolt_ends(model, facets)
    if ends is None:
        messages.append(f"⚠ Bolt '{name}': its faces lie at one place along the bolt axis. Pick "
                        "the hole (or the faces under head and nut) in two parts: left out.")
        return None
    _axis, head, nut, clamp = ends
    size, grade = condition.get("bolt_size", "M6"), condition.get("bolt_grade", "8.8")
    data = bolt_data(size, grade)
    couplings = [_coupling(model, head, consistent=False), _coupling(model, nut, consistent=False)]
    a, b = couplings[0]["centre"], couplings[1]["centre"]
    length = float(np.linalg.norm(b - a))
    if length < 1e-6:
        messages.append(f"⚠ Bolt '{name}': both ends are at the same point: left out.")
        return None
    axis = (b - a) / length
    n_dof = 3 * model.n_nodes
    rows, cols, vals = [], [], []
    for end, cp in enumerate(couplings):
        G = _coupling_matrix(cp, cp["centre"])
        dofs = (3 * cp["nodes"][:, None] + np.arange(3)).ravel()
        for r in range(6):
            rows.append(np.full(len(dofs), 6 * end + r)); cols.append(dofs); vals.append(G[r])
    Gb = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(12, n_dof))
    # the bolt stretches over the clamped length plus about 0.4 d in head and nut each
    # (VDI 2230); its shank as a round bar of the stress cross-section
    stretch_length = clamp + 0.8 * data["d"]
    area = data["As"] * length / stretch_length         # axial stiffness E As / stretch length
    d_eq = math.sqrt(4.0 * data["As"] / math.pi)
    I = math.pi * d_eq ** 4 / 64.0
    Kb = _beam_stiffness(data["E"], data["E"] / 2.6, area, I, 2.0 * I, length, axis)
    pair = np.zeros(12)
    pair[0:3], pair[6:9] = axis, -axis                  # 1 N pulls the ends together
    bodies = [np.unique(model.facet_body[head]), np.unique(model.facet_body[nut])]
    return {"name": name, "size": size, "grade": grade, "data": data, "axis": axis, "a": a, "b": b,
            "length": length, "clamp": clamp, "k": data["E"] * area / length,
            "K": (Gb.T @ sp.csr_matrix(Kb) @ Gb).tocsr(), "Gb": Gb, "Kb": Kb,
            "pair": np.asarray(Gb.T @ pair).ravel(), "preload": bolt_preload(condition),
            "links": [(int(x), int(y)) for x in bodies[0] for y in bodies[1] if x != y],
            "pull": 0.0}


def _bolt_stretch(bolt, u):
    """Lengthening (mm) of a bolt between its two ends for the displacements u."""
    z = bolt["Gb"] @ u
    return float((z[6:9] - z[0:3]) @ bolt["axis"])


def _bolt_check(bolt, u):
    """Forces in the bolt and its check against the yield strength."""
    data = bolt["data"]
    z = bolt["Gb"] @ u
    end_forces = bolt["Kb"] @ z                    # on the beam's ends from the parts
    frame = _frame(bolt["axis"])
    force_b, moment_a, moment_b = end_forces[6:9], end_forces[3:6], end_forces[9:12]
    tension = float(bolt["k"] * _bolt_stretch(bolt, u) + bolt["pull"])
    shear = float(np.linalg.norm(frame[1:] @ force_b))
    torsion = float(abs(frame[0] @ moment_b))                                  # N·mm
    bending = float(max(np.linalg.norm(frame[1:] @ moment_a), np.linalg.norm(frame[1:] @ moment_b)))
    d_eq = math.sqrt(4.0 * data["As"] / math.pi)
    W_b = math.pi * d_eq ** 3 / 32.0
    sigma = abs(tension) / data["As"] + bending / W_b
    tau = shear / data["As"] + torsion / (2.0 * W_b)
    stress = math.sqrt(sigma ** 2 + 3.0 * tau ** 2)
    return {"name": bolt["name"], "size": bolt["size"], "grade": bolt["grade"],
            "preload": bolt["preload"], "force": tension, "change": tension - bolt["preload"],
            "shear": shear, "bending": bending / 1000.0, "torsion": torsion / 1000.0,
            "stress": stress, "yield": data["Rp"],
            "safety": data["Rp"] / stress if stress > 1e-9 else None,
            "preload_share": bolt["preload"] / (data["Rp"] * data["As"]),
            "torque": bolt_torque(data, bolt["preload"]), "a": bolt["a"], "b": bolt["b"],
            "clamp": bolt["clamp"]}


def _rigid_modes(points):
    """(3n × 6) translations and rotations of the nodes (near null space for multigrid)."""
    n = len(points)
    B = np.zeros((3 * n, 6))
    x, y, z = (points - points.mean(0)).T / max(float(np.ptp(points)), 1e-9)
    for c in range(3):
        B[c::3, c] = 1.0
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    return B


def _coarse_prolongation(model, R):
    """P (n_reduced × coarse) from the corner displacements (a linear-element field: the edge
    nodes take the mean of their corners) to the reduced unknowns; columns that vanish under
    the supports and ties are left out."""
    import scipy.sparse as sp
    nv, ne = model.nv, model.ne
    if model.order == 1:
        return None
    edges = model.mesh.edges
    rows = np.concatenate([np.arange(nv), nv + np.arange(ne), nv + np.arange(ne)])
    cols = np.concatenate([np.arange(nv), edges[0], edges[1]])
    vals = np.concatenate([np.ones(nv), np.full(ne, 0.5), np.full(ne, 0.5)])
    P_nodes = sp.csr_matrix((vals, (rows, cols)), shape=(nv + ne, nv))
    P = (R.T @ sp.kron(P_nodes, sp.identity(3, format="csr"), format="csr")).tocsc()
    keep = np.flatnonzero(np.diff(P.indptr) > 0)
    return P[:, keep].tocsr()


class _TwoLevel:
    """Preconditioner of quadratic-element elasticity: symmetric Gauss–Seidel on the full
    system around an exact solve on the corner (linear-element) space."""

    def __init__(self, A, P, B=None):
        import scipy.sparse.linalg as spla
        self.A, self.P = A.tocsr(), P
        coarse = (P.T @ self.A @ P).tocsc()
        self.n_coarse = coarse.shape[0]
        if self.n_coarse <= 40000:
            factor = spla.splu(coarse, permc_spec="COLAMD")
            self.coarse_solve = factor.solve
        else:
            import pyamg
            ml = pyamg.smoothed_aggregation_solver(coarse.tocsr(), max_coarse=2000,
                                                   B=None if B is None else P.T @ B)
            self.coarse_solve = lambda r: ml.solve(r, tol=1e-3, accel="cg", maxiter=50)
        try:
            from pyamg.relaxation.relaxation import gauss_seidel
            self.smooth = lambda x, b, sweep: gauss_seidel(self.A, x, b, iterations=1, sweep=sweep)
        except Exception:                                   # Jacobi without pyamg
            inverse = 1.0 / self.A.diagonal()
            self.smooth = lambda x, b, sweep: x.__iadd__(0.6 * inverse * (b - self.A @ x))

    def __call__(self, r):
        x = np.zeros_like(r)
        self.smooth(x, r, "forward")
        x += self.P @ self.coarse_solve(self.P.T @ (r - self.A @ x))
        self.smooth(x, r, "backward")
        return x


class _LinearSolver:
    """Solves the symmetric positive definite system A x = b for any number of right-hand
    sides: a direct factorisation when small, else conjugate gradients with the two-level
    preconditioner (both prepared once)."""

    def __init__(self, A, P=None, B=None, cancelled=None):
        import scipy.sparse.linalg as spla
        self.A, self.cancelled = A.tocsr(), cancelled
        self.solves, self.most = 0, 0
        if A.shape[0] <= DIRECT_LIMIT or P is None:
            try:
                # symmetric positive definite: a symmetric ordering without pivoting fills in
                # about half as much as COLAMD and factorises about twice as fast
                self.factor = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                        options={"SymmetricMode": True})
            except RuntimeError:                          # exactly singular
                raise th.ThermalError(LOOSE_TEXT)
            self.pre = None
        else:
            self.factor = None
            self.pre = _TwoLevel(self.A, P, B)

    def solve(self, b):
        self.solves += 1
        b = np.ascontiguousarray(b, float)
        if self.pre is None:
            return self.factor.solve(b)
        x, iterations = _pcg(self.A, b, self.pre, 1e-10, 2000, self.cancelled)
        self.most = max(self.most, iterations)
        return x

    def text(self):
        if self.pre is None:
            return "direct"
        return f"conjugate gradients, up to {self.most} iterations"


LOOSE_TEXT = ("The supports do not hold the parts in place (a part can still slide or turn). Add a "
              "fixed support or more supports.")
SLIDES_AWAY_TEXT = ("A part slides away: the force along a contact with friction is more than "
                    "friction holds (μ × the pressing force), and nothing else holds the part. Add "
                    "a support or a bolt, more preload or a higher friction coefficient.")


def _eigen(K, M, shift, wanted, P=None, B=None, cancelled=None):
    """(ω² values, vectors, method) of the `wanted` lowest modes of K φ = ω² M φ by shift-invert
    Lanczos: (K + shift·M)⁻¹ by a direct factorisation up to EIGEN_DIRECT_LIMIT unknowns (far
    faster), above by conjugate gradients with the two-level preconditioner (less memory)."""
    import os
    import scipy.sparse.linalg as spla
    n = K.shape[0]
    A = (K + shift * M).tocsr()
    method = os.environ.get("SIMPLECAD_EIGEN", "")
    if (n <= EIGEN_DIRECT_LIMIT or P is None) and method != "iterative" or method == "direct":
        factor = spla.splu(A.tocsc(), permc_spec="COLAMD")
        op = spla.LinearOperator(A.shape, matvec=factor.solve, dtype=float)
        how = "direct"
    else:
        pre = _TwoLevel(A, P, B)
        op = spla.LinearOperator(A.shape, matvec=lambda b: _pcg(A, b, pre, 1e-9, 2000, cancelled)[0],
                                 dtype=float)
        how = "conjugate gradients"
    values, vectors = spla.eigsh(K, k=wanted, M=M, sigma=-shift, which="LM", OPinv=op)
    return values, vectors, f"shift-invert Lanczos, {how}"


def _pcg(A, b, pre, tolerance, limit, cancelled=None):
    """Preconditioned conjugate gradients to a relative residual `tolerance`."""
    x = np.zeros_like(b)
    r = b.copy()
    norm_b = max(float(np.linalg.norm(b)), 1e-300)
    z = pre(r)
    p = z.copy()
    rz = float(r @ z)
    for iteration in range(1, limit + 1):
        Ap = A @ p
        curvature = float(p @ Ap)
        if not (curvature > 0.0 and rz != 0.0 and math.isfinite(curvature)):
            return x, iteration         # breakdown (a part held by nothing): the caller's residual check reports it
        step = rz / curvature
        x += step * p
        r -= step * Ap
        if float(np.linalg.norm(r)) <= tolerance * norm_b:
            return x, iteration
        if cancelled is not None and iteration % 10 == 0 and cancelled():
            raise th.ThermalCancelled()
        z = pre(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, limit


# ── the run ───────────────────────────────────────────────────────────────────
STRUCTURAL_LOADS = ("force", "pressure", "torque", "remote", "rotation")
STRUCTURAL_SUPPORTS = ("support_fixed", "support_roller", "support_pin", "displacement")
STRUCTURAL_CONNECTORS = ("bolt",)
SEPARATING_KINDS = ("separating", "separating_friction", "separating_rough")


def solve_structural(jobs, settings, progress=None, cancelled=None, conditions=(),
                     temperatures=None, contacts=()):
    """Linear static stresses or natural frequencies of the bodies (`jobs` of study_jobs).
    `temperatures`: callable world points (n, 3) → °C for thermal expansion, or None.
    `contacts`: [{"name", "pair" (job indices), "structural": "bonded" | "separating" |
    "separating_friction" | "separating_rough", "friction" (μ for separating_friction)}];
    touching bodies without a separating contact are bonded."""
    _require()
    import scipy.sparse as sp
    started = time.perf_counter()

    def step(percent, text):
        if cancelled is not None and cancelled():
            raise th.ThermalCancelled()
        if progress is not None:
            progress(int(percent), text)

    modal = settings.get("struct_analysis") == "modal"
    order = 1 if int(settings.get("struct_order", 2)) == 1 else 2
    messages, notes = [], []
    mech = []
    for job in jobs:
        data = mechanical_properties(job.get("props"))
        if data is None:
            raise th.ThermalError(f"'{job['name']}' has no elastic data (Young's modulus) for its "
                                  f"material {job.get('material') or '—'}; choose a material with "
                                  "mechanical data or add them in Materials.")
        if (modal or settings.get("struct_gravity")) and data["rho"] <= 0:
            raise th.ThermalError(f"'{job['name']}': its material has no density.")
        if job.get("print"):
            data["E_in"], data["E_across"], data["S_in"], data["S_across"], estimated = \
                printed_values(job["props"])
            data["E"] = data["E_in"]                    # contact springs of the body
            data["print_estimated"] = estimated
        mech.append(data)

    # 1. mesh ---------------------------------------------------------------------------
    size = float(settings.get("struct_mesh_mm") or 0.0)
    if size <= 0:
        size, size_notes = auto_element_size(jobs, settings)
        notes += size_notes
    meshes = []
    for index, job in enumerate(jobs):
        step(2 + 25 * index / max(len(jobs), 1), f"Meshing '{job['name']}' ({size:g} mm)...")
        X, T = mesh_body(job["V"], job["T"], size, job["name"])
        expected = abs(th._mesh_volume(job["V"], job["T"]))
        P = X[T]
        got = float(np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]),
                              P[:, 3] - P[:, 0]).sum() / 6.0)
        if expected > 0 and abs(got - expected) > 0.03 * expected:
            messages.append(f"⚠ The mesh of '{job['name']}' has {got / expected:.1%} of the part's "
                            "volume (a smaller element size follows the shape better).")
        meshes.append((X, T))
    limit = int(settings.get("struct_max_elements", DEFAULT_MAX_ELEMENTS))
    count = sum(len(T) for _X, T in meshes)
    if count > 2.0 * limit:
        raise th.ThermalError(f"{count:,} elements at {size:g} mm — more than twice the limit of "
                              f"{limit:,}. Choose a larger element size or raise the limit.")
    step(28, "Building the model...")
    model = _Model(meshes, order)
    _label_facets(model, jobs, size)
    E = np.array([m["E"] for m in mech])[model.element_body]
    nu = np.array([m["nu"] for m in mech])[model.element_body]
    rho = np.array([m["rho"] for m in mech])[model.element_body]
    alpha = np.array([m["alpha"] for m in mech])[model.element_body]
    lam, mu = _lame(E, nu)
    n_dof = 3 * model.n_nodes
    printed = [index for index, job in enumerate(jobs) if job.get("print")]
    material = None
    if printed:
        step(30, "Layers, walls and infill of the printed parts...")
        material = _material_model(model, jobs, mech, size, notes)
        rho = rho * material["rho_scale"]
    step(32, f"Assembling ({len(model.mesh.t.T):,} elements, {n_dof:,} unknowns)...")
    K = _stiffness(model, lam, mu) if material is None else _stiffness_tensor(model, material["C"])
    f = np.zeros(n_dof)
    spins = []                  # modal: the rotations, for the frequencies at speed
    nodes = model.nodes

    # 2. conditions ----------------------------------------------------------------------
    def facets_of(condition):
        chosen = np.zeros(len(model.facets), bool)
        for job_index, faces in condition.get("targets", {}).items():
            chosen |= (model.facet_body == job_index) & np.isin(model.facet_face, faces)
        return np.flatnonzero(chosen)

    constraints, supported, support_entries = {}, set(), []
    constraint_values = {}                  # node → value along each of its constraint vectors
    load_entries, bolts, rigid_sets = [], [], []
    n_local = 3 if order == 1 else 6
    L_q, w_q = _TRI_QUAD
    N_q = _tri_shape(L_q, order)                                  # (q, n_local)
    element_volume = None
    for condition in conditions:
        kind = condition["kind"]
        if kind not in STRUCTURAL_SUPPORTS + STRUCTURAL_LOADS + STRUCTURAL_CONNECTORS:
            continue
        facets = facets_of(condition)
        entry = {"name": condition["name"], "kind": kind, "facets": facets,
                 "area_mm2": float(model.facet_area[facets].sum())}
        if not len(facets):
            messages.append(f"Condition '{condition['name']}' has no faces on the simulated bodies.")
            continue
        normals, areas = model.facet_normal[facets], model.facet_area[facets]
        if kind == "bolt":
            bolt = _bolt_setup(model, facets, condition, messages)
            if bolt is not None:
                K = K + bolt.pop("K")
                bolts.append(bolt)
            continue
        if kind == "displacement":
            axes = [(np.eye(3)[a], float(condition.get(key, 0.0)))
                    for a, key in enumerate(("ux", "uy", "uz")) if condition.get(key + "_on", True)]
            if not axes:
                messages.append(f"Prescribed displacement '{condition['name']}' sets no direction "
                                "(tick X, Y or Z): left out.")
                continue
            entry["value"] = np.array([float(condition.get(key, 0.0)) if condition.get(key + "_on", True)
                                       else 0.0 for key in ("ux", "uy", "uz")])
        if kind in STRUCTURAL_SUPPORTS:
            fn = model.facet_nodes[facets][:, :n_local]
            node_normal = np.zeros((model.n_nodes, 3))
            np.add.at(node_normal, fn.ravel(), np.repeat(normals * areas[:, None], n_local, axis=0))
            mine = np.unique(fn)
            entry["nodes"] = np.array([n for n in mine if int(n) not in supported], np.int64)
            axis = None
            if kind == "support_pin":
                axis, centre, planar = _fit_axis(normals, areas, model.facet_centre[facets])
                if planar:
                    messages.append(f"Pinned support '{condition['name']}' is on a flat face: it "
                                    "acts as a sliding support there (pick a round face, e.g. a "
                                    "hole on a pin).")
                entry["axis"], entry["centre"] = axis, centre
            for node in mine:
                node = int(node)
                n = node_normal[node]
                n = n / max(float(np.linalg.norm(n)), 1e-30)
                values = None
                if kind == "support_fixed":
                    new = list(np.eye(3))
                elif kind == "displacement":
                    new = [vector for vector, _value in axes]
                    values = [value for _vector, value in axes]
                elif kind == "support_roller" or axis is None:
                    new = [n]
                else:
                    # radial from the fitted axis (not the node normal of the faceted hole, which
                    # leans a little and would hold the rotation about the pin)
                    offset = nodes[node] - centre
                    radial = offset - (offset @ axis) * axis
                    new = [radial / max(float(np.linalg.norm(radial)), 1e-30)] if \
                        np.linalg.norm(radial) > 1e-9 else []
                    if not condition.get("pin_axial_free", False):
                        new.append(axis)
                constraints.setdefault(node, []).extend(new)
                constraint_values.setdefault(node, []).extend(values or [0.0] * len(new))
                supported.add(node)
            support_entries.append(entry)
            continue
        if kind == "remote":
            # a force and moment at a point, spread over the faces like an RBE3 element: the
            # faces stay free to deform; the nodal forces have exactly this resultant and moment
            coupling = _coupling(model, facets, consistent=True)
            point = coupling["centre"] if condition.get("remote_at_centre", True) else \
                np.asarray(condition.get("remote_point", (0.0, 0.0, 0.0)), float)
            F = np.asarray(condition.get("remote_f", (0.0, 0.0, 0.0)), float)
            M = np.asarray(condition.get("remote_m", (0.0, 0.0, 0.0)), float) * 1000.0   # N·mm
            nodal = (_coupling_matrix(coupling, point).T @ np.concatenate([F, M])).reshape(-1, 3)
            for c in range(3):
                np.add.at(f, 3 * coupling["nodes"] + c, nodal[:, c])
            entry.update(resultant=nodal.sum(0), point=point, moment=M / 1000.0,
                         centre=coupling["centre"])
            if condition.get("remote_rigid"):
                # rigid: the faces keep their shape and follow the point (six shared unknowns
                # in the reduction); any loads with this resultant and moment then act alike
                rigid_sets.append({"nodes": np.unique(model.facet_nodes[facets]), "point": point,
                                   "entry": entry,
                                   "bodies": [int(b) for b in np.unique(model.facet_body[facets])]})
            load_entries.append(entry)
            continue
        if kind == "rotation":
            # centrifugal load ρ ω² r⊥ of the whole bodies of the picked faces about their axis
            axis, centre, _planar = _fit_axis(normals, areas, model.facet_centre[facets])
            spinning = np.unique(model.facet_body[facets])
            mask = np.isin(model.element_body, spinning)
            if (rho[mask] <= 0).any():
                raise th.ThermalError(f"Rotation '{condition['name']}': the material of a turning "
                                      "part has no density.")
            omega = 2.0 * math.pi * float(condition.get("rpm", 0.0)) / 60.0
            offset = nodes - centre
            acceleration = omega ** 2 * (offset - (offset @ axis)[:, None] * axis)     # mm/s²
            if element_volume is None:
                element_volume = _tet_geometry(model.mesh.p.T, model.mesh.t.T)[1]
            el = model.element_nodes()[mask]
            nodal = np.einsum("ab,mbd->mad", _reference_mass(order), acceleration[el]) * \
                (rho[mask] * element_volume[mask])[:, None, None]
            if modal:
                # natural frequencies at this speed: the load prestresses the parts (see below)
                spin_force = np.zeros(n_dof)
                for c in range(3):
                    np.add.at(spin_force, 3 * el.ravel() + c, nodal[:, :, c].ravel())
                spins.append({"force": spin_force, "axis": axis, "omega": omega, "mask": mask,
                              "name": condition["name"], "rpm": float(condition.get("rpm", 0.0))})
                entry.update(resultant=nodal.reshape(-1, 3).sum(0), axis=axis, centre=centre,
                             rpm=float(condition.get("rpm", 0.0)),
                             bodies=[jobs[int(b)]["name"] for b in spinning])
                load_entries.append(entry)
                continue
            for c in range(3):
                np.add.at(f, 3 * el.ravel() + c, nodal[:, :, c].ravel())
            entry.update(resultant=nodal.reshape(-1, 3).sum(0), axis=axis, centre=centre,
                         rpm=float(condition.get("rpm", 0.0)),
                         bodies=[jobs[int(b)]["name"] for b in spinning])
            load_entries.append(entry)
            continue
        # loads: consistent nodal forces from the traction t(x) on the facets
        P = nodes[model.facets[facets]]                           # corners (k, 3, 3)
        X_q = np.einsum("qc,kcd->kqd", L_q, P)                    # quadrature points (k, q, 3)
        dA = areas[:, None] * w_q[None, :]                        # (k, q)
        if kind == "force":
            F = np.array([condition.get("fx", 0.0), condition.get("fy", 0.0),
                          condition.get("fz", 0.0)], float)
            traction = np.broadcast_to(F / max(float(areas.sum()), 1e-30), X_q.shape)
        elif kind == "pressure":
            traction = -float(condition.get("pressure_mpa", 0.0)) * \
                np.broadcast_to(normals[:, None, :], X_q.shape)
        else:                                                     # torque about the face axis
            axis, centre, _planar = _fit_axis(normals, areas, model.facet_centre[facets])
            if condition.get("torque_reverse"):
                axis = -axis
            r = X_q - centre
            r_perp = r - (r @ axis)[..., None] * axis
            J = float((np.einsum("kqd,kqd->kq", r_perp, r_perp) * dA).sum())
            torque = float(condition.get("torque_nm", 0.0)) * 1000.0          # N·mm
            traction = torque / max(J, 1e-30) * np.cross(axis, r_perp)
            entry["axis"], entry["centre"] = axis, centre
        nodal = np.einsum("qn,kqd,kq->knd", N_q, traction, dA)       # (k, n_local, 3)
        fn = model.facet_nodes[facets][:, :n_local]
        for c in range(3):
            np.add.at(f, 3 * fn.ravel() + c, nodal[:, :, c].ravel())
        entry["resultant"] = nodal.reshape(-1, 3).sum(0)
        load_entries.append(entry)
    if not support_entries and not modal:
        raise th.ThermalError("Nothing holds the parts: add a support (Face Condition → Fixed "
                              "support, Sliding support, Pinned support or Prescribed "
                              "displacement).")
    # prescribed displacements: the displacement u0 of the supported nodes (the smallest one
    # meeting all their constraints; plain supports ask for zero along theirs)
    u0 = np.zeros(n_dof)
    conflict = False
    if not modal:
        for node, values in constraint_values.items():
            if not any(abs(v) > 0.0 for v in values):
                continue
            A = np.asarray(constraints[node], float)
            b = np.asarray(values, float)
            solution = np.linalg.lstsq(A, b, rcond=None)[0]
            conflict |= bool(np.linalg.norm(A @ solution - b) > 1e-9 * max(float(np.abs(b).max()), 1e-12))
            u0[3 * node:3 * node + 3] = solution
    if conflict:
        messages.append("⚠ A prescribed displacement shares faces with another support that holds "
                        "the same direction: the faces get a compromise between both.")
    preloaded = any(bolt["preload"] > 0 for bolt in bolts)
    if not modal and not load_entries and not settings.get("struct_gravity") and \
            settings.get("struct_thermal", "none") == "none" and not u0.any() and not preloaded:
        raise th.ThermalError("There is no load: add a force, pressure, torque, remote load, "
                              "rotation, a prescribed displacement other than zero or a bolt "
                              "preload, or switch on gravity or thermal expansion.")

    # gravity and thermal expansion (body loads)
    gravity_force = np.zeros(3)
    if settings.get("struct_gravity") and not modal:
        share = np.zeros(model.n_nodes)                                 # ∫ ρ N dV per node
        np.add.at(share, model.element_nodes().ravel(),
                  (_body_load_weights(model) * rho[:, None]).ravel())
        f[2::3] -= GRAVITY_MM_S2 * share
        gravity_force = np.array([0.0, 0.0, -GRAVITY_MM_S2 * float(share.sum())])
    thermal_mode = settings.get("struct_thermal", "none")
    reference = float(settings.get("struct_reference_c", 20.0))
    delta_vertex = None
    if thermal_mode != "none" and not modal:
        if thermal_mode == "uniform":
            delta_vertex = np.full(model.nv, float(settings.get("struct_uniform_c", 70.0)) - reference)
        elif temperatures is not None:
            delta_vertex = np.asarray(temperatures(model.mesh.p.T), float) - reference
        if delta_vertex is not None:
            f += _thermal_load(model, (3.0 * lam + 2.0 * mu) * alpha if material is None else
                               alpha[:, None, None] * np.einsum("mijkk->mij", material["C"]),
                               delta_vertex)

    # 3. bonded and separating contact, the reduced system -------------------------------
    step(40, "Bonding the parts that touch...")
    touching = _ties(model, jobs, size, supported) if len(jobs) > 1 else {}
    separating = {}                             # body pair → (mode, contact name, μ)
    for entry in contacts:
        mode = entry.get("structural", "bonded")
        if mode in SEPARATING_KINDS:
            separating[frozenset(entry["pair"])] = (mode, entry["name"],
                                                    float(entry.get("friction", 0.0) or 0.0))
    slaves, contact_points = {}, []
    for node, (masters, normal, pair) in touching.items():
        found = separating.get(frozenset(pair))
        if found is None:
            slaves[node] = masters
        else:
            contact_points.append((node, masters, normal, pair, found[0], found[2]))
    contact_names = {}
    for point in contact_points:
        name = separating[frozenset(point[3])][1]
        contact_names.setdefault(name, len(contact_names))
    for _mode, name, _mu in separating.values():
        if name not in contact_names:
            messages.append(f"Contact '{name}' (separating): its bodies do not touch here (no "
                            "touching surfaces found at this element size).")
    contact = None
    if contact_points:
        by_pair = {frozenset(p[3]): contact_names[separating[frozenset(p[3])][1]] for p in contact_points}
        E_body = [m["E"] for m in mech]
        contact = _contact_set(model, contact_points, by_pair, E_body, size)
    T_red, _R_support, R_support, W_ties = _reduction(model, constraints, slaves, rigid_sets)
    for item in rigid_sets:
        if item["columns"] is None:
            messages.append(f"Remote load '{item['entry']['name']}': its faces are held by a "
                            "support or bonded to another part, so the rigid connection is left "
                            "out (the load acts as a deformable one).")
        else:
            item["entry"]["rigid"] = True
            item["entry"]["rigid_nodes"] = item["nodes"]
            if item["count"] < len(item["nodes"]):
                messages.append(f"Remote load '{item['entry']['name']}': {len(item['nodes']) - item['count']} "
                                "of its nodes are held by a support or bonded to another part "
                                "and stay with that; the others move rigidly with the point.")
    links = [link for bolt in bolts for link in bolt["links"]] + \
        list({tuple(p[3]) for p in contact_points}) + \
        [pair for item in rigid_sets if item["columns"] is not None
         for pair in zip(item["bodies"], item["bodies"][1:])]
    groups = _groups(model, jobs, slaves, links)
    held = {model.vertex_body[n] if n < model.nv else None for n in supported}
    loose = [g for g in groups if not any(b in held for b in g)]
    if loose and not modal:
        names = ", ".join(f"'{jobs[b]['name']}'" for b in loose[0][:4])
        raise th.ThermalError(f"Nothing holds {names}: it touches no supported part. Add a "
                              "support or move it so it touches a held part.")
    u0_full = W_ties @ u0                       # tied nodes follow prescribed masters too
    B_red = T_red.T @ _rigid_modes(nodes)
    n_red = T_red.shape[1]
    tie_count = len(slaves)
    contact_state = None
    slip_dir = slip_force = None
    if contact is not None:
        # separating contact starts closed (and stuck where friction holds): the parts touch
        n_points = len(contact["k"])
        contact_state = np.full(n_points, CLOSED, np.int8)
        slip_dir, slip_force = np.zeros((n_points, 3)), np.zeros((n_points, 3))
        flips = np.zeros(n_points, np.int64)     # stick ⇄ slip changes of every point
        K = K + _contact_stiffness(contact, contact_state) if modal else K
    K_red = (T_red.T @ K @ T_red).tocsr() if modal else None

    # 4. solve ---------------------------------------------------------------------------
    result_modes = None
    if modal:
        import scipy.sparse.linalg as spla
        M = _mass(model, rho)
        M_red = (T_red.T @ M @ T_red).tocsr()
        if spins:
            if not support_entries:
                raise th.ThermalError("Natural frequencies of a turning part need a support that holds "
                                      "it (its hub or shaft), so the centrifugal load has something to "
                                      "pull against.")
            # at speed: the centrifugal stresses stiffen the parts (geometric stiffness) and the
            # centrifugal force softens motion across the axis (−ω² M); frequencies in the
            # turning frame, without Coriolis coupling (as on a Campbell diagram)
            step(50, "Centrifugal prestress...")
            prestress = _LinearSolver(K_red, _coarse_prolongation(model, R_support), B_red, cancelled)
            u_spin = T_red @ prestress.solve(T_red.T @ sum(s["force"] for s in spins))
            K_geo = _geometric_stiffness(model, _element_stresses(model, u_spin, lam, mu, material))
            K_spin = K + K_geo
            for s in spins:
                K_spin = K_spin + _spin_softening(model, rho, s["axis"], s["omega"], s["mask"])
            K_red = (T_red.T @ K_spin @ T_red).tocsr()
            notes.append("At " + ", ".join(f"{s['rpm']:g} rpm ({s['name']})" for s in spins) +
                         ": natural frequencies with the stiffening of the centrifugal stresses and the "
                         "softening of the spin, in the turning frame (no Coriolis coupling).")
        count = max(1, min(30, int(settings.get("struct_modes", 6))))
        rigid = 0 if support_entries else 6 * len(groups)
        wanted = min(count + rigid, n_red - 2)
        diag_k = K_red.diagonal().mean()
        diag_m = max(M_red.diagonal().mean(), 1e-30)
        shift = 1e-6 * diag_k / diag_m
        step(55, f"Natural frequencies ({n_red:,} unknowns)...")
        values, vectors, how = _eigen(K_red, M_red, shift, wanted,
                                      _coarse_prolongation(model, R_support), B_red, cancelled)
        order_ = np.argsort(values)
        values, vectors = values[order_], vectors[:, order_]
        omega2 = np.maximum(values, 0.0)
        frequencies = np.sqrt(omega2) / (2.0 * math.pi)
        if rigid:
            frequencies, vectors = frequencies[rigid:], vectors[:, rigid:]
            notes.append(f"No supports: the parts are free; their {rigid} rigid-body modes "
                         "(0 Hz) are left out.")
        U_modes = np.stack([T_red @ vectors[:, k] for k in range(vectors.shape[1])])   # (k, 3n)
        for k in range(len(U_modes)):                 # largest displacement of a mode shape = 1
            largest = np.linalg.norm(U_modes[k].reshape(-1, 3), axis=1).max()
            U_modes[k] /= max(float(largest), 1e-300)
        result_modes = (frequencies[:count], U_modes[:count])
        u = np.zeros(n_dof)
        solve_text = how
    else:
        step(55, f"Solving ({n_red:,} unknowns" + (f", {len(bolts)} bolt preload"
                                                   f"{'s' if len(bolts) > 1 else ''}" if bolts else "") +
             (f", {len(contact['k']):,} contact points" if contact is not None else "") + ")...")
        coarse = _coarse_prolongation(model, R_support)
        K_base = K
        solver_box = {}
        extent = float(np.linalg.norm(np.ptp(model.nodes, axis=0)))

        def prepare(state, turn=None):
            """The stiffness with the contact springs of `state` and its prepared solver."""
            K_now = K_base if contact is None else K_base + _contact_stiffness(contact, state, turn)
            solver_box["turn"] = None if turn is None else turn * (state == SLIPPING)[:, None, None]
            solver_box["K"] = K_now
            solver_box["K_red"] = (T_red.T @ K_now @ T_red).tocsr()
            solver_box["solver"] = _LinearSolver(solver_box["K_red"], coarse, B_red, cancelled)
            solver_box["count"] = solver_box.get("count", 0) + 1

        def solve(rhs_red):
            x = solver_box["solver"].solve(rhs_red)
            size_rhs = float(np.linalg.norm(rhs_red))
            residual = float(np.linalg.norm(solver_box["K_red"] @ x - rhs_red)) / size_rhs \
                if size_rhs > 0 else 0.0
            # a part held by nothing but open contact: the direct solver fails or leaves a
            # residual, the iterative one may instead move it by more than the model's size
            floating = contact is not None and float(np.abs(x).max(initial=0.0)) > extent
            if not np.all(np.isfinite(x)) or residual > 1e-4 or floating:
                raise th.ThermalError(LOOSE_TEXT if contact is None else
                                      "A part comes loose: with separating contact it lifts off "
                                      "or slides away (sliding freely, or more force along the "
                                      "faces than friction holds) and nothing else holds it. Add "
                                      "a support or a bolt, more preload or friction, or use "
                                      "'Separating, no sliding' where it must not slide.")
            return x

        def next_state(state, u_now, rounds, allow_slip=False):
            """(new state, slip directions, slip forces, turning stiffness, stiffness changed),
            or None when the contact has settled (or a message when it keeps changing)."""
            if contact is None:
                return None
            new, _gap, _force, direction, forces, turn = _contact_update(
                contact, state, u_now, slip_dir, allow_slip, flips if allow_slip else None)
            switched = bool((new != state).any())
            largest = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
            moved = float(np.linalg.norm(forces - slip_force, axis=1).max(initial=0.0))
            if not switched and moved <= FRICTION_TOLERANCE * max(largest, 1e-12):
                return None
            limit = FRICTION_ITERATIONS if allow_slip and contact["friction"].any() else CONTACT_ITERATIONS
            if rounds >= limit:
                if allow_slip and moved > 0.01 * max(largest, 1e-12):
                    # the slip keeps growing: friction cannot hold the load and nothing else does
                    raise th.ThermalError(SLIDES_AWAY_TEXT)
                messages.append(f"⚠ The contact did not settle in {limit} rounds ("
                                + (f"{int((new != state).sum())} points still change"
                                   if switched else "the slip forces still change by "
                                   f"{moved / max(largest, 1e-12):.1%}") + "): check the result.")
                return None
            # a new factorisation when the state changes, or when the slip forces settle slowly;
            # else the last one serves (its turning stiffness is close enough: the loads make
            # up for the difference)
            slow = moved > 0.3 * solver_box.get("moved", math.inf)
            solver_box["moved"] = moved
            return new, direction, forces, turn, switched or (slow and bool((new == SLIPPING).any()))

        prepare(contact_state)
        rounds = 0
        tight = [j for j, bolt in enumerate(bolts) if bolt["preload"] > 0]
        pulls = np.zeros(len(bolts))
        preload_state = None
        if tight:
            # stage 1, the preloads with the loads off: bolt forces N_j = k_j e_j + s_j (stretch
            # e, pull s); the pulls that give every preloaded bolt its preload (a locked
            # pretension) — for the contact state they leave, found again until it settles;
            # a bolt without preload is a plain connector (s = 0)
            pair_red = [T_red.T @ bolts[j]["pair"] for j in tight]
            while True:
                rounds += 1
                units = [T_red @ solve(rhs) for rhs in pair_red]
                C_t = np.array([[bolts[j]["k"] * _bolt_stretch(bolts[j], u_unit) + (a == b)
                                 for a, u_unit in enumerate(units)] for b, j in enumerate(tight)])
                # a bolt clamps something when its own unit pull leaves a tension in it: with
                # nothing between its ends they just move together and the tension stays ~0
                loose = [bolts[j]["name"] for k, j in enumerate(tight) if C_t[k, k] < 1e-3]
                if loose:
                    raise th.ThermalError(
                        f"Bolt '{loose[0]}' clamps nothing: its ends can move together freely, so "
                        "no preload builds up. A preload needs a part held between its ends (or "
                        "set the preload to 0 for a plain connection).")
                pulls[tight] = np.linalg.solve(C_t, [bolts[j]["preload"] for j in tight])
                u_pre = sum(s * unit for s, unit in zip(pulls[tight], units))
                # while tightening, friction holds (the joint faces stick)
                update = next_state(contact_state, u_pre, rounds)
                if update is None:
                    break
                contact_state = update[0]
                prepare(contact_state)
            preload_state = None if contact_state is None else contact_state.copy()
        for bolt, pull in zip(bolts, pulls):
            bolt["pull"] = float(pull)
        f = f + sum((pull * bolt["pair"] for bolt, pull in zip(bolts, pulls)), np.zeros(n_dof))
        # stage 2: the loads on top (the pulls stay: the bolts are locked at their length);
        # with friction, slipping points carry μ × their pressing force against the slip as a
        # pair of loads, found again until the stick / slip state and those forces settle
        f_loads = f
        t_now = None
        while True:
            rounds += 1
            K_now = solver_box["K"]
            if contact is None or not slip_force.any():
                f = f_loads
            else:
                # the slip forces of the last displacements; the turning springs in the matrix
                # act on the change from there only (T ≈ T(t) − S (t' − t)), so the settled
                # result follows Coulomb's law whichever factorisation was used
                acting = slip_force
                if solver_box.get("turn") is not None and t_now is not None:
                    acting = slip_force + np.einsum("kij,kj->ki", solver_box["turn"], t_now)
                f = f_loads + _friction_load(contact, acting)
            f_red = T_red.T @ (f - K_now @ u0_full) if u0.any() else T_red.T @ f
            u = T_red @ solve(f_red) + u0_full
            if contact is not None:
                t_now = _tangential(contact, u)
            update = next_state(contact_state, u, rounds, allow_slip=True)
            if update is None:
                break
            contact_state, slip_dir, slip_force, turn, changed = update
            if changed:
                prepare(contact_state, turn)
        K = solver_box["K"]
        solver = solver_box["solver"]
        solve_text = solver.text() + (f", {solver_box['count']} factorisations, {rounds} contact "
                                      f"rounds" if contact is not None else
                                      f", {solver.solves} load case{'s' if solver.solves > 1 else ''}"
                                      if solver.solves > 1 else "")
    step(85, "Stresses...")

    # 5. results -------------------------------------------------------------------------
    def stresses(u_full):
        """Von Mises stress and the stress tensor (6 components) at the corner vertices."""
        el = model.element_nodes()
        Xv = model.mesh.p.T[model.mesh.t.T]                       # (m, 4, 3)
        J = np.stack([Xv[:, 1] - Xv[:, 0], Xv[:, 2] - Xv[:, 0], Xv[:, 3] - Xv[:, 0]], axis=2)
        Jinv = np.linalg.inv(J)                                   # (m, 3, 3): rows = ∇L1..3
        G = np.concatenate([-Jinv.sum(1, keepdims=True), Jinv], axis=1)   # (m, 4, 3) ∇L_i
        Ue = u_full.reshape(-1, 3)[el]                            # (m, nodes, 3)
        grads = np.zeros((len(el), 4, 3, 3))
        for k in range(4):
            if order == 1:
                grads[:, k] = np.einsum("mia,mib->mab", Ue[:, :4], G)
                continue
            for i in range(4):
                coefficient = 4.0 * (i == k) - 1.0
                grads[:, k] += coefficient * np.einsum("ma,mb->mab", Ue[:, i], G[:, i])
            for e, (i, j) in enumerate(_EDGES):
                if j == k:
                    grads[:, k] += 4.0 * np.einsum("ma,mb->mab", Ue[:, 4 + e], G[:, i])
                if i == k:
                    grads[:, k] += 4.0 * np.einsum("ma,mb->mab", Ue[:, 4 + e], G[:, j])
        eps = 0.5 * (grads + grads.transpose(0, 1, 3, 2))
        if delta_vertex is not None:
            thermal = (alpha[:, None] * delta_vertex[model.mesh.t.T])[:, :, None, None] * np.eye(3)
            eps = eps - thermal
        if material is None:
            tr = np.trace(eps, axis1=2, axis2=3)
            sigma = 2.0 * mu[:, None, None, None] * eps + (lam[:, None] * tr)[:, :, None, None] * np.eye(3)
        else:
            sigma = np.einsum("mijkl,mvkl->mvij", material["C"], eps)
        comps = np.stack([sigma[..., 0, 0], sigma[..., 1, 1], sigma[..., 2, 2],
                          sigma[..., 0, 1], sigma[..., 1, 2], sigma[..., 0, 2]], axis=-1)
        total = np.zeros((model.nv, 6))
        count = np.zeros(model.nv)
        np.add.at(total, model.mesh.t.T.ravel(), comps.reshape(-1, 6))
        np.add.at(count, model.mesh.t.T.ravel(), 1.0)
        s = total / np.maximum(count, 1.0)[:, None]
        vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 +
                            (s[:, 2] - s[:, 0]) ** 2) + 3.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
        return vm, s

    U = u.reshape(-1, 3)
    vm_vertex, sigma_vertex = stresses(u) if not modal else (np.zeros(model.nv), np.zeros((model.nv, 6)))
    safety_vertex, layer_vertex = _vertex_safety(model, mech, material, vm_vertex, sigma_vertex) \
        if not modal else (np.full(model.nv, np.inf), np.zeros(model.nv, bool))
    # reactions of the supports and the force balance
    reactions = []
    applied = sum((entry["resultant"] for entry in load_entries), np.zeros(3)) + gravity_force
    if not modal:
        # nodal residuals = reactions; a tied node passes its share on to its masters
        r = (W_ties.T @ (K @ u - f)).reshape(-1, 3)
        held_total = np.zeros(3)
        for entry in support_entries:
            nodes_r = entry["nodes"]
            force = r[nodes_r].sum(0)
            centre = (model.facet_centre[entry["facets"]] * model.facet_area[entry["facets"]][:, None]).sum(0) / \
                max(entry["area_mm2"], 1e-30)
            moment = np.cross(nodes[nodes_r] - centre, r[nodes_r]).sum(0) / 1000.0        # N·m
            held_total += force
            reactions.append({"name": entry["name"], "kind": entry["kind"], "force": force,
                              "moment": moment, "area_mm2": entry["area_mm2"], "centre": centre,
                              "points": nodes[nodes_r], "nodal": r[nodes_r]})
        # relative to the applied load, or to the largest reaction (prescribed displacements push
        # the parts against their supports), or to the nodal loads (a pure moment, bolt preloads
        # and loads that cancel out have little or no resultant)
        scale = max([float(np.linalg.norm(applied)),
                     float(np.linalg.norm(f.reshape(-1, 3), axis=1).sum()) / 3.0] +
                    [float(np.linalg.norm(entry["force"])) for entry in reactions] + [1e-12])
        balance = float(np.linalg.norm(held_total + applied)) / scale
    else:
        balance = 0.0
    bolt_results = [_bolt_check(bolt, u) for bolt in bolts] if not modal else []
    contact_results = []
    if contact is not None and not modal:
        gap, force = _contact_update(contact, contact_state, u)[1:3]
        contact_results = _contact_report(contact, contact_names, contact_state, gap, force, u,
                                          preload_state, slip_force)
        undecided = int(((flips >= FLIP_LIMIT) & (contact_state == SLIPPING)).sum())
        if undecided:
            notes.append(f"Friction: {undecided} contact point{'s' if undecided > 1 else ''} at the "
                         "edge of a slipping zone kept switching between sticking and slipping; "
                         "they are taken as slipping at the friction limit.")

    # surfaces for the 3-D view: the boundary facets of every body, quadratic facets split in four
    surface, bodies = {}, []
    for index, job in enumerate(jobs):
        mine = np.flatnonzero(model.facet_body == index)
        fn = model.facet_nodes[mine]
        used, local = np.unique(fn, return_inverse=True)
        local = local.reshape(fn.shape)
        if order == 2:
            a, b, c, ab, bc, ca = local.T
            tris = np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                                   np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])
        else:
            tris = local
        vertex_value = lambda values: _node_values(model, values, used)
        item = {"vertices": nodes[used], "triangles": tris, "disp": U[used],
                "vm": vertex_value(vm_vertex), "safety": vertex_value(safety_vertex), "nodes": used}
        if result_modes is not None:
            item["modes"] = np.stack([mode.reshape(-1, 3)[used] for mode in result_modes[1]])
        surface[job["key"]] = item
        elements = model.element_body == index
        corner = np.unique(model.mesh.t[:, elements])
        data = mech[index]
        vm_max = float(vm_vertex[corner].max()) if len(corner) else 0.0
        hot = int(corner[np.argmax(vm_vertex[corner])]) if len(corner) else 0
        disp = np.linalg.norm(U[np.unique(model.element_nodes()[elements])], axis=1)
        P = model.mesh.p.T[model.mesh.t[:, elements].T]
        element_volume_b = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]),
                                     P[:, 3] - P[:, 0]) / 6.0
        mass_kg = float((element_volume_b * rho[elements]).sum()) * 1000.0
        weakest = int(corner[np.argmin(safety_vertex[corner])]) if len(corner) else 0
        lowest = float(safety_vertex[weakest]) if len(corner) else np.inf
        entry = {"name": job["name"], "key": job["key"], "material": job.get("material"),
                 "power": 0.0, "max_c": None,
                 "vm_max": vm_max, "vm_point": model.mesh.p[:, hot],
                 "disp_max": float(disp.max()) if len(disp) else 0.0,
                 "mass_kg": mass_kg,
                 "yield": data["yield"], "brittle": data["brittle"],
                 "safety": lowest if np.isfinite(lowest) and not modal else None,
                 "safety_point": model.mesh.p[:, weakest], "failure": None,
                 "elements": int(elements.sum()), "print": None,
                 # the temperature table columns of the Thermal window: min, mean, max
                 "min": 0.0, "mean": 0.0, "max": vm_max}
        if job.get("print"):
            skin = material["skin"][elements]
            entry["yield"] = data["S_in"]
            entry["brittle"] = False
            build = np.asarray(job.get("build_dir", (0.0, 0.0, 1.0)), float)
            entry["print"] = {"settings": job["print"],
                              "build": build / max(float(np.linalg.norm(build)), 1e-30),
                              "skin_share": float((skin * element_volume_b).sum() /
                                                  max(float(element_volume_b.sum()), 1e-30)),
                              "estimated": data["print_estimated"],
                              "E_in": data["E_in"], "E_across": data["E_across"],
                              "S_in": data["S_in"], "S_across": data["S_across"]}
            if entry["safety"] is not None:
                around = (model.mesh.t[:, elements] == weakest).any(axis=0)
                in_skin = float(skin[around].mean()) if around.any() else 1.0
                entry["failure"] = ("layer separation" if layer_vertex[weakest] else
                                    "breaking within the layers") + \
                    (" in the infill" if in_skin < 0.5 else "")
        bodies.append(entry)
    elapsed = time.perf_counter() - started
    summary = [f"Structural, {'natural frequencies' if modal else 'linear static'}: "
               f"{len(model.mesh.t.T):,} {'quadratic' if order == 2 else 'linear'} tetrahedra, "
               f"element size {size:g} mm, {model.n_nodes:,} nodes, {n_red:,} unknowns "
               f"({solve_text}), solved in {elapsed:.1f} s"]
    if tie_count:
        summary.append(f"Bonded contact: {tie_count:,} nodes follow the surface of a touching part.")
    if contact is not None and modal:
        notes.append("Separating contact: natural frequencies take the touching parts as closed "
                     "(pressed together and stuck where friction acts; sliding freely along the "
                     "faces where set so).")
    friction_any = contact is not None and bool(contact["friction"].any())
    for entry in contact_results:
        mu = entry["mu"]
        kind = "no sliding" if entry["rough"] else f"friction μ {mu:g}" if mu else "sliding freely"
        text = (f"Contact '{entry['name']}' (separating, {kind}): closed on {entry['closed_share']:.0%} of "
                f"{entry['area_mm2']:.4g} mm² touching area")
        if entry["preload_share"] is not None:
            text += f" ({entry['preload_share']:.0%} with the bolt preload alone)"
        text += (f", pressing force {entry['force']:.4g} N, highest pressure "
                 f"{entry['pressure_max']:.4g} MPa")
        if entry["opening_max"] > 0.0:
            text += f", opens up to {entry['opening_max']:.3g} mm"
        if entry["sideways"] > 0.0:
            text += f", force along the faces {entry['sideways']:.4g} N"
            if mu:
                text += f" (friction holds up to {mu * max(entry['force'], 0.0):.4g} N)"
        if entry["slip_share"] > 0.0:
            text += (f", slips on {entry['slip_share']:.0%} of the area by up to "
                     f"{entry['slip_max']:.3g} mm")
        summary.append(text)
        if entry["rough"] and entry["sideways"] > 1e-6 and \
                entry["sideways"] > BOLT_SLIP_FRICTION * max(entry["force"], 0.0):
            messages.append(f"⚠ Contact '{entry['name']}' (no sliding) carries {entry['sideways']:.4g} N "
                            f"along the faces, but friction (μ {BOLT_SLIP_FRICTION:g}) holds only about "
                            f"{BOLT_SLIP_FRICTION * max(entry['force'], 0.0):.4g} N at its pressing "
                            f"force: the real joint would slip (choose 'Separating, with friction' to "
                            f"see where).")
        if mu and entry["closed_share"] >= 0.005:
            if entry["slip_share"] >= entry["closed_share"] - 0.005:
                messages.append(
                    f"⚠ Contact '{entry['name']}' slips as a whole: friction holds only "
                    f"{mu * max(entry['force'], 0.0):.4g} N along the faces (μ {mu:g} × "
                    f"{max(entry['force'], 0.0):.4g} N pressing force); the rest goes through " +
                    ("the bolts, taken as fitting their holes — a real joint slips until the bolts "
                     "bear on their holes" if bolts else "the supports") + ".")
            elif entry["slip_share"] > 0.005:
                messages.append(f"Contact '{entry['name']}' slips on {entry['slip_share']:.0%} of its "
                                f"area (by up to {entry['slip_max']:.3g} mm; orange dots in the view); "
                                "the rest sticks.")
        if entry["closed_share"] < 0.005:
            messages.append(f"⚠ Contact '{entry['name']}' opens fully: the parts no longer press on "
                            "each other there" + ("; the bolts carry the whole load" if bolts else "") +
                            " (see the deformed shape and the dots in the view).")
        elif entry["preload_share"] is not None and \
                entry["preload_share"] > entry["closed_share"] + 0.005:
            messages.append(f"⚠ Contact '{entry['name']}': the joint opens under the load "
                            f"({entry['preload_share'] - entry['closed_share']:.0%} of the touching area "
                            "lifts off; see the deformed shape and the dots in the view).")
    for body in bodies:
        printed_body = body["print"]
        if printed_body is None:
            continue
        summary.append(
            f"'{body['name']}' printed: {th.print_text(printed_body['settings'])}; build direction "
            f"{_vector_text(printed_body['build'])} in the study; E {printed_body['E_in'] / 1000:.3g} GPa "
            f"within the layers, {printed_body['E_across'] / 1000:.3g} GPa across them; "
            f"{printed_body['skin_share']:.0%} of the volume solid skin, mass {body['mass_kg'] * 1000:.4g} g")
        if printed_body["estimated"]:
            notes.append(f"'{body['name']}': its material ({body['material']}) has no printed values; "
                         f"they are estimated from the moulded ones (across the layers "
                         f"{th.PRINT_ESTIMATE['print_E_z']:.0%} of E and "
                         f"{th.PRINT_ESTIMATE['print_S_z']:.0%} of the strength). Test bars give "
                         "your printer's values (Materials, From test bars).")
    if printed and not modal:
        messages.append("3D-printed parts: stiffness and deflection come out reasonably well; "
                        "strength varies a lot with the printer and its settings, and a linear "
                        "analysis leaves out creep under a lasting load (PLA and PETG, especially "
                        "when warm).")
    if modal:
        frequencies = result_modes[0]
        summary.append("Natural frequencies: " + ", ".join(
            f"{k + 1}: {value:.4g} Hz" for k, value in enumerate(frequencies)))
    else:
        for entry in load_entries:
            F = entry["resultant"]
            if entry["kind"] == "rotation":
                summary.append(f"Rotation '{entry['name']}': {entry['rpm']:g} rpm about the axis "
                               f"{_vector_text(entry['axis'])} through {_vector_text(entry['centre'])} mm "
                               f"({', '.join(entry['bodies'])}); net centrifugal force "
                               f"{_vector_text(F)} N (0 for a balanced part)")
                continue
            summary.append(f"Load '{entry['name']}' ({_KIND_TITLES[entry['kind']]}, "
                           f"{entry['area_mm2']:.4g} mm²): resultant {_vector_text(F)} N" +
                           (f", moment {_vector_text(entry['moment'])} N·m at "
                            f"{_vector_text(entry['point'])} mm" if entry["kind"] == "remote" else ""))
            if entry.get("rigid"):
                # the motion of the point: the rigid motion that fits its faces
                mine = entry.pop("rigid_nodes")
                B = np.zeros((3 * len(mine), 6))
                for c in range(3):
                    B[c::3, c] = 1.0
                B[:, 3:] = -_skew(nodes[mine] - entry["point"]).reshape(-1, 3)
                motion = np.linalg.lstsq(B, u.reshape(-1, 3)[mine].ravel(), rcond=None)[0]
                entry["point_move"], entry["point_turn"] = motion[:3], np.degrees(motion[3:])
                summary[-1] += (f"; rigid connection: the point moves by {_vector_text(motion[:3])} "
                                f"mm and turns by {_vector_text(np.degrees(motion[3:]))}°")
        for bolt in bolt_results:
            summary.append(f"Bolt '{bolt['name']}' ({bolt['size']} {bolt['grade']}, clamped "
                           f"{bolt['clamp']:.3g} mm): preload {bolt['preload']:.4g} N "
                           f"({bolt['preload_share']:.0%} of the yield load, tighten to ≈ "
                           f"{bolt['torque']:.3g} N·m), under the loads {bolt['force']:.4g} N "
                           f"({bolt['change']:+.4g} N), shear {bolt['shear']:.4g} N, bending "
                           f"{bolt['bending']:.3g} N·m; stress {bolt['stress']:.4g} MPa" +
                           (f", safety factor {bolt['safety']:.3g} against yield ({bolt['yield']:g} MPa)"
                            if bolt["safety"] is not None else ""))
            if bolt["safety"] is not None and bolt["safety"] < 1.0:
                messages.append(f"⚠ Bolt '{bolt['name']}' is stressed beyond its yield strength "
                                f"({bolt['stress']:.4g} > {bolt['yield']:g} MPa): choose a larger "
                                "size, a higher grade or less preload.")
            elif bolt["safety"] is not None and bolt["safety"] < 1.1:
                messages.append(f"Bolt '{bolt['name']}': safety factor {bolt['safety']:.2g} — little "
                                "reserve (tightening also twists the bolt, which this check leaves out).")
            if bolt["force"] < 0.0:
                messages.append(f"⚠ Bolt '{bolt['name']}' is pushed together ({bolt['force']:.4g} N): "
                                "its preload is gone" + ("." if contact is not None else
                                                         "; the joint would open (a bonded joint "
                                                         "cannot open: give the contact 'Separating')."))
            if not friction_any and bolt["shear"] > BOLT_SLIP_FRICTION * max(bolt["force"], 0.0) and \
                    bolt["shear"] > 1e-6:
                messages.append(f"Bolt '{bolt['name']}' carries {bolt['shear']:.4g} N across its axis: "
                                f"friction would hold that only with about "
                                f"{bolt['shear'] / BOLT_SLIP_FRICTION:.4g} N clamp force (μ "
                                f"{BOLT_SLIP_FRICTION:g}); with less the parts slip onto the bolt.")
        if bolts and contact is None:
            messages.append("Bolts: the parts are bonded where they touch, so a joint cannot open or "
                            "slip here; the bolt force follows the stiffness of the joint. A "
                            "contact set to 'Separating' lets a bolted joint open.")
        if settings.get("struct_gravity"):
            summary.append(f"Gravity: weight {abs(gravity_force[2]):.4g} N")
        if delta_vertex is not None:
            summary.append(f"Thermal expansion: {'uniform ' + format(float(settings.get('struct_uniform_c', 70.0)), 'g') + ' °C' if thermal_mode == 'uniform' else 'temperatures of the Conduction run'}, "
                           f"stress-free at {reference:g} °C (ΔT {delta_vertex.min():+.3g} … {delta_vertex.max():+.3g} K)")
        for entry in reactions:
            summary.append(f"Reaction at '{entry['name']}' ({_KIND_TITLES[entry['kind']]}): force "
                           f"{_vector_text(entry['force'])} N (|F| {np.linalg.norm(entry['force']):.4g} N), "
                           f"moment {_vector_text(entry['moment'])} N·m about the face centre")
        summary.append(f"Force balance: reactions against applied loads, difference {balance:.2e}")
        for body in bodies:
            text = f"'{body['name']}' ({body['material']}): max von Mises {body['vm_max']:.4g} MPa, " \
                   f"max displacement {body['disp_max']:.4g} mm"
            printed_body = body["print"]
            if printed_body is not None:
                if body["safety"] is not None:
                    text += (f", safety factor {body['safety']:.3g} ({body['failure']} first; "
                             f"strength {printed_body['S_in']:.3g} MPa within the layers, "
                             f"{printed_body['S_across']:.3g} MPa across them)")
                summary.append(text)
                if body["safety"] is not None and body["safety"] < 1.0:
                    messages.append(f"⚠ '{body['name']}' fails by {body['failure']} (safety factor "
                                    f"{body['safety']:.2g}; red in the safety factor view)" +
                                    (": turning the part so the load runs along the layers, or "
                                     "more walls there, helps most." if "layer" in body["failure"]
                                     else "."))
                elif body["safety"] is not None and body["safety"] < 2.0:
                    messages.append(f"'{body['name']}': safety factor {body['safety']:.2g} against "
                                    f"{body['failure']} — printed parts vary a lot; aim for 2 or more.")
                continue
            if body["safety"] is not None:
                text += f", safety factor {body['safety']:.3g} against " + \
                    ("strength" if body["brittle"] else "yield") + f" ({body['yield']:g} MPa)"
            summary.append(text)
            if body["safety"] is not None and body["safety"] < 1.0:
                messages.append(f"⚠ '{body['name']}' is stressed beyond its "
                                f"{'strength' if body['brittle'] else 'yield strength'} "
                                f"({body['vm_max']:.4g} > {body['yield']:g} MPa): a linear analysis "
                                "is not valid there; the part would yield or break.")
            elif body["safety"] is not None and body["safety"] < 1.5:
                messages.append(f"'{body['name']}': safety factor {body['safety']:.2g} — little reserve.")
        if balance > 1e-3:
            messages.append(f"⚠ Force balance off by {balance:.1%}: check the result.")
        messages.append("Stresses at sharp inside corners grow with finer meshes (a singularity); "
                        "judge stresses a little away from such corners or round the corner.")
    hot_body = max(bodies, key=lambda b: b["vm_max"]) if bodies and not modal else None
    disp_all = np.linalg.norm(U, axis=1)
    result = {"mode": "structural", "analysis": "modal" if modal else "static",
              "elements": int(len(model.mesh.t.T)), "nodes": int(model.n_nodes), "dofs": int(n_red),
              "element_size": size, "order": order, "bodies": bodies, "surface": surface,
              "reactions": reactions, "loads": [{"name": e["name"], "kind": e["kind"],
                                                 "resultant": e["resultant"], "area_mm2": e["area_mm2"]}
                                                for e in load_entries],
              "bolts": bolt_results, "contact_states": contact_results,
              "gravity": gravity_force, "balance_error": balance, "ties": tie_count,
              "vm_max": float(vm_vertex.max()) if len(vm_vertex) else 0.0,
              "disp_max": float(disp_all.max()) if len(disp_all) else 0.0,
              "hot_point": hot_body["vm_point"] if hot_body else nodes.mean(0),
              "hot_value": hot_body["vm_max"] if hot_body else 0.0,
              "frequencies": None if result_modes is None else result_modes[0],
              "volume": {"points": nodes, "elements": model.element_nodes(), "order": order,
                         "element_body": model.element_body, "disp": U,
                         "vm": _node_values(model, vm_vertex, np.arange(model.n_nodes)),
                         "safety": _node_values(model, safety_vertex, np.arange(model.n_nodes)),
                         "sigma": _node_values(model, sigma_vertex, np.arange(model.n_nodes)),
                         "modes": None if result_modes is None else
                         np.stack([m.reshape(-1, 3) for m in result_modes[1]])},
              "seconds": elapsed, "summary": summary, "messages": notes + messages,
              # fields of a Thermal result the window looks at
              "series": None, "frame_times": np.zeros(1), "frame_steps": np.zeros(1, int),
              "hot_points": None, "hot_values": None, "conditions": [], "contacts": [],
              "thermostats": [], "liquids": [], "junctions": [], "power": 0.0}
    step(100, "Done")
    return result


_KIND_TITLES = {"force": "Force", "pressure": "Pressure", "torque": "Torque",
                "remote": "Remote load", "rotation": "Rotation",
                "support_fixed": "Fixed support", "support_roller": "Sliding support",
                "support_pin": "Pinned support", "displacement": "Prescribed displacement"}


def _vector_text(v):
    return "(" + ", ".join(f"{x:.4g}" for x in v) + ")"


def _node_values(model, vertex_values, nodes):
    """Values at nodes from corner values: corners as they are, edge midpoints the mean of
    their two corners."""
    vertex_values = np.asarray(vertex_values)
    nodes = np.asarray(nodes, np.int64)
    out = np.empty((len(nodes),) + vertex_values.shape[1:], vertex_values.dtype)
    corner = nodes < model.nv
    out[corner] = vertex_values[nodes[corner]]
    if (~corner).any():
        edges = model.mesh.edges[:, nodes[~corner] - model.nv]
        out[~corner] = 0.5 * (vertex_values[edges[0]] + vertex_values[edges[1]])
    return out


def _groups(model, jobs, slaves, links=()):
    """Bodies joined by bonded contact or by bolts (`links`: body index pairs): [[body indices]]."""
    parent = list(range(len(jobs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for node, masters in slaves.items():
        a = int(model.vertex_body[node]) if node < model.nv else \
            int(model.vertex_body[model.mesh.edges[0, node - model.nv]])
        for master, _w in masters:
            b = int(model.vertex_body[master]) if master < model.nv else \
                int(model.vertex_body[model.mesh.edges[0, master - model.nv]])
            parent[find(a)] = find(b)
    for a, b in links:
        parent[find(int(a))] = find(int(b))
    groups = {}
    for index in range(len(jobs)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def export_vtu(result, path):
    """The whole structural result for ParaView: quadratic (or linear) tetrahedra with the
    displacement, von Mises stress and stress tensor at the nodes (natural frequencies: one
    mode shape per array), the body index per element."""
    volume = result["volume"]
    order = volume["order"]
    point_data = []
    if result["analysis"] == "modal":
        for k, (frequency, mode) in enumerate(zip(result["frequencies"], volume["modes"])):
            point_data.append((f"Mode{k + 1}_{frequency:.4g}Hz", mode.astype(np.float32)))
    else:
        sigma = volume["sigma"]
        point_data += [("Displacement", volume["disp"].astype(np.float32)),
                       ("VonMises", volume["vm"].astype(np.float32)),
                       ("Stress", sigma.astype(np.float32))]   # xx yy zz xy yz xz
    comment = ("SimpleCAD Structural result: mm, N, MPa. " +
               ("Mode shapes normalised to a largest displacement of 1."
                if result["analysis"] == "modal" else
                "Stress components xx yy zz xy yz xz (MPa)."))
    th.write_vtu(path, volume["points"], volume["elements"], point_data,
                 [("Body", volume["element_body"].astype(np.int32))], comment,
                 cell_type=24 if order == 2 else 10)
    return [path]
