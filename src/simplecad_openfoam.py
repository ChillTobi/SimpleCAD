"""SimpleCAD Simulation add-on: OpenFOAM case export and result import.

Used by simplecad_simulation.py (Simulation panel → Airflow + heat → OpenFOAM). It writes a
ready-to-run case folder for OpenFOAM v2312 (openfoam.com) from a study and reads the VTK files
of a finished run back. OpenFOAM itself is not part of SimpleCAD: install it (Linux, WSL or
Docker) and start the case with its Allrun script.

Two kinds of cases:
  "cht"   conjugate heat transfer (chtMultiRegionSimpleFoam): the air of the domain, every part
          as a solid region with its material and heat, coolant channels as liquid regions
  "flow"  steady incompressible flow (simpleFoam) through one coolant channel: pressure drop

No Qt in here: the functions take the simulation module (for its study helpers) and plain data.
"""
import base64
import math
import os
import re
import shutil
import stat
import struct
import xml.etree.ElementTree as ElementTree
import zlib

import numpy as np

FOAM_VERSION = "v2312"
DOCKER_IMAGE = "opencfd/openfoam-default:2312"
AIR = {"rho": 1.184, "cp": 1006.0, "mu": 1.846e-5, "k": 0.0259, "molar": 28.96}
SIDES = (("xMin", 0, 0, "-X"), ("xMax", 0, 1, "+X"), ("yMin", 1, 0, "-Y"), ("yMax", 1, 1, "+Y"),
         ("zMin", 2, 0, "-Z"), ("zMax", 2, 1, "+Z"))
DEFAULT_OPTIONS = {
    "physics": "auto",        # "auto" / "cht" (heat, all regions) or "flow" (one channel, no heat)
    "iterations": 2000,       # steady iterations (endTime)
    "processes": 1,           # > 1: decomposePar and mpirun
    "surface_level": 2,       # refinement levels between the background cells and the surfaces
    "layers": 3,              # boundary-layer cells at the walls ("flow" cases)
    "rotating": [],           # rotating zones (MRF): [{"body": name, "rpm": 3000, "axis": "Z"}]
}


class FoamError(Exception):
    """A study that cannot be written as an OpenFOAM case (the message says why)."""


# ── dictionary writer ─────────────────────────────────────────────────────────
def foam_text(value, indent=0):
    """OpenFOAM dictionary syntax of nested dicts / lists; strings are written as they are."""
    pad = "    " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, dict):
                lines.append(f"{pad}{key}\n{pad}{{\n{foam_text(item, indent + 1)}{pad}}}\n")
            elif isinstance(item, Block):
                lines.append(f"{pad}{key}\n{pad}(\n{foam_text(item, indent + 1)}{pad});\n")
            else:
                lines.append(f"{pad}{key} {foam_value(item)};\n")
        return "".join(lines)
    if isinstance(value, Block):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append(f"{pad}{{\n{foam_text(item, indent + 1)}{pad}}}\n")
            else:
                out.append(f"{pad}{foam_value(item)}\n")
        return "".join(out)
    return f"{pad}{foam_value(value)}\n"


class Block(list):
    """A list written one entry per line (lists of dictionaries, of patches, of points)."""


def foam_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.9g}"
    if isinstance(value, (list, tuple, np.ndarray)):
        return "(" + " ".join(foam_value(item) for item in value) + ")"
    return str(value)


def foam_file(cls, name, body, location=None):
    header = {"version": "2.0", "format": "ascii", "class": cls, "object": name}
    if location:
        header["location"] = f'"{location}"'
    banner = ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
              f"| OpenFOAM {FOAM_VERSION} case written by SimpleCAD (Simulation add-on)                 |\n"
              "\\*---------------------------------------------------------------------------*/\n")
    return banner + "FoamFile\n{\n" + foam_text(header, 1) + "}\n\n" + \
        (body if isinstance(body, str) else foam_text(body)) + "\n"


def safe_name(text, used, fallback="part"):
    """A word OpenFOAM accepts as a patch / region name, unique in `used` (a set, updated)."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_") or fallback
    if not name[0].isalpha():
        name = f"{fallback}_{name}"
    base, count = name, 2
    while name in used:
        name = f"{base}_{count}"
        count += 1
    used.add(name)
    return name


def vec(values):
    return "(" + " ".join(f"{float(v) + 0.0:.9g}" for v in values) + ")"


# ── geometry ──────────────────────────────────────────────────────────────────
def write_stl(path, solids):
    """ASCII STL with one named solid per entry of `solids`: [(name, triangles (n, 3, 3) in m)]."""
    with open(path, "w", encoding="ascii") as handle:
        for name, triangles in solids:
            triangles = np.asarray(triangles, float).reshape(-1, 3, 3)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
            handle.write(f"solid {name}\n")
            for normal, corners in zip(normals, triangles):
                handle.write(f" facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}\n  outer loop\n")
                for corner in corners:
                    handle.write(f"   vertex {corner[0]:.9e} {corner[1]:.9e} {corner[2]:.9e}\n")
                handle.write("  endloop\n endfacet\n")
            handle.write(f"endsolid {name}\n")


def open_loops(triangles, tolerance=1e-6):
    """Closed loops of the open edges of a triangle patch (n, 3, 3): [(points (m, 3) in order,
    mean of the third corners of the triangles at the loop)]."""
    triangles = np.asarray(triangles, float).reshape(-1, 3, 3)
    keys = np.round(triangles.reshape(-1, 3) / tolerance).astype(np.int64)
    _unique, index = np.unique(keys, axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    points = np.zeros((int(index.max()) + 1, 3))
    points[index.ravel()] = triangles.reshape(-1, 3)
    count = {}
    for tri in index:
        for a, b, c in ((tri[0], tri[1], tri[2]), (tri[1], tri[2], tri[0]), (tri[2], tri[0], tri[1])):
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            entry = count.setdefault(key, [0, (a, b), c])
            entry[0] += 1
    follow, third = {}, {}
    for key, (uses, (a, b), c) in count.items():
        if uses == 1:
            follow[a] = b
            third[a] = c
    loops = []
    while follow:
        start = next(iter(follow))
        chain, inner, node = [], [], start
        while node in follow:
            chain.append(node)
            inner.append(third[node])
            node = follow.pop(node)
        if node == start and len(chain) >= 3:
            loops.append((points[chain], points[inner].mean(0)))
    return loops


def cap_triangles(loop, inside):
    """Fan of triangles that closes a loop of points, facing away from the point `inside`."""
    centre = loop.mean(0)
    following = np.roll(loop, -1, axis=0)
    triangles = np.stack([np.broadcast_to(centre, loop.shape), loop, following], axis=1)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).sum(0)
    if float(normal @ (np.asarray(inside, float) - centre)) > 0:
        triangles = triangles[:, ::-1]
    return triangles


def boxes_of(groups, margin):
    """One box (low, high) around each group of triangles (m), widened by `margin`."""
    out = []
    for triangles in groups:
        points = np.asarray(triangles, float).reshape(-1, 3)
        if len(points):
            out.append((points.min(0) - margin, points.max(0) + margin))
    return out


# ── the model of a case ───────────────────────────────────────────────────────
def collect(sim, study, options=None):
    """Everything of a study an OpenFOAM case needs, in SI units:
    {"kind", "ambient" K, "box" (low, high), "sides", "cell" m, "solids", "liquids", "devices",
     "patches" (face conditions), "zones" (heat zones), "notes", "settings"}."""
    options = dict(DEFAULT_OPTIONS, **(options or {}))
    jobs, settings, conditions, _contacts, flow_items, notes = sim.study_inputs(study)
    settings = sim.study_settings(settings)
    notes = list(notes)
    if not jobs:
        raise FoamError("The study has no visible bodies.")
    plan = sim.plan_flow_grid(jobs, settings, flow_items)
    cell = float(plan["h_mm"]) / 1000.0
    ambient = float(settings["ambient_c"]) + 273.15
    used = {"air", "inlet", "outlet", "walls"} | {side[0] for side in SIDES}
    solids, zones = [], []
    for index, job in enumerate(jobs):
        vertices = np.asarray(job["V"], float) / 1000.0
        triangles = vertices[np.asarray(job["T"], np.int64).reshape(-1, 3)]
        props = job.get("props") or {}
        if not props or not props.get("k"):
            notes.append(f"'{job['name']}' has no material: written as aluminium.")
            props = dict(sim.material_properties("Aluminium") or {"k": 200.0, "cp": 900.0, "density": 2700.0})
        conductivity = np.atleast_1d(np.asarray(props["k"], float))
        if len(conductivity) > 1 and float(np.ptp(conductivity)) > 1e-9 * float(conductivity.max()):
            notes.append(f"'{job['name']}' conducts differently along its axes; the case uses the "
                         f"mean ({float(conductivity.mean()):.3g} W/(m·K)).")
        entry = {"job": index, "label": job["name"], "triangles": triangles,
                 "low": vertices.min(0), "high": vertices.max(0),
                 "k": float(conductivity.mean()), "cp": float(props.get("cp", 900.0)),
                 "rho": float(props.get("density") or 2700.0),
                 "power": float(sim.profile_steady_power(job.get("profile"), job.get("power", 0.0)))}
        if job.get("zone"):
            zones.append(entry)
        else:
            entry["name"] = safe_name(job["name"], used, "solid")
            solids.append(entry)
    if not solids:
        raise FoamError("The study has heat zones only: a case needs at least one solid part.")
    solid_of_job = {solid["job"]: solid for solid in solids}
    for zone in zones:                       # a heat zone heats the part it lies in
        centre = (zone["low"] + zone["high"]) / 2.0
        host = next((solid for solid in solids
                     if np.all(centre >= solid["low"]) and np.all(centre <= solid["high"])), None)
        zone["host"] = host["name"] if host else None
        zone["name"] = safe_name(zone["label"], used, "zone")
        if host is None and zone["power"] > 0:
            notes.append(f"The heat zone '{zone['label']}' lies in no part; its {zone['power']:g} W are left out.")

    def faces_of(condition):
        groups = []
        for job_index, faces in condition["targets"].items():
            job = jobs[job_index]
            vertices = np.asarray(job["V"], float) / 1000.0
            tri = np.asarray(job["T"], np.int64).reshape(-1, 3)
            for face in faces:
                if 0 <= face < len(job["faces"]) and len(job["faces"][face]):
                    groups.append((job_index, vertices[tri[np.asarray(job["faces"][face], np.int64)]]))
        return groups

    liquids, patches = [], []
    for condition in conditions:
        kind = condition["kind"]
        groups = faces_of(condition) if condition.get("targets") else []
        if not groups:
            continue
        if kind == "coolant":
            walls = np.concatenate([g[1] for g in groups])
            loops = open_loops(walls)
            if len(loops) != 2:
                notes.append(f"The channel '{condition['name']}' has {len(loops)} open ends (a case "
                             "needs one inlet and one outlet); it is left out.")
                continue
            geometry = sim.channel_geometry(walls * 1000.0, condition.get("reverse", False))
            inlet_point = np.asarray(geometry["inlet"], float) / 1000.0
            order = sorted(loops, key=lambda loop: float(np.linalg.norm(loop[0].mean(0) - inlet_point)))
            fluid = sim.fluid_props(condition["fluid"], condition.get("inlet_c", 25.0))
            flow = float(condition.get("flow_lpm", 1.0)) / 60000.0
            if condition.get("flow_mode") == "pump":
                flow = float(condition.get("pump_max_lpm", 4.0)) / 2.0 / 60000.0
                notes.append(f"'{condition['name']}' runs on a pump curve: the case uses half its "
                             f"free flow ({flow * 60000.0:.3g} L/min); set the operating point in "
                             "0.orig/…/U (flowRateInletVelocity).")
            points = np.asarray(geometry["centre"], float) / 1000.0
            liquids.append({
                "name": safe_name(condition["name"], used, "liquid"), "label": condition["name"],
                "walls": walls[:, ::-1],                       # facing out of the liquid
                "inlet": cap_triangles(order[0][0], order[0][1]),
                "outlet": cap_triangles(order[1][0], order[1][1]),
                "inside": points[len(points) // 2], "fluid": condition["fluid"], "props": fluid,
                "flow": flow, "inlet_t": float(condition.get("inlet_c", 25.0)) + 273.15,
                "dh": float(geometry["dh_mm"]) / 1000.0, "area": float(geometry["area_mm2"]) * 1e-6,
                "solids": sorted({solid_of_job[j]["name"] for j, _t in groups if j in solid_of_job})})
        elif kind in ("fixed", "flux", "insulated"):
            owners = sorted({solid_of_job[j]["name"] for j, _t in groups if j in solid_of_job})
            area = float(sum(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
                             for _j, t in groups) / 2.0)
            power = 0.0
            if kind == "flux":
                power = float(condition["power_w"]) if condition.get("flux_mode", "total") == "total" \
                    else float(condition["flux_w_m2"]) * area
                power = float(sim.profile_steady_power(condition.get("profile"), power))
            patches.append({"name": safe_name(condition["name"], used, "face"), "label": condition["name"],
                            "kind": kind, "groups": [t for _j, t in groups], "solids": owners,
                            "temperature": float(condition.get("temperature_c", 25.0)) + 273.15,
                            "power": power, "area": area,
                            # a fixed face is covered by what holds it, unless the air touches it
                            "in_air": kind == "fixed" and bool(condition.get("in_air"))})
        elif kind == "bath":
            notes.append(f"The liquid bath '{condition['name']}' is not written (a free surface "
                         "needs another solver); its space is air in the case.")
        elif kind == "convection":
            notes.append(f"The convection faces '{condition['name']}' are not written: the air "
                         "flow of the case cools the surfaces itself.")
    devices = []
    for item in flow_items:
        low, high = np.asarray(item["low"], float) / 1000.0, np.asarray(item["high"], float) / 1000.0
        axis = int(item["axis"])
        direction = np.zeros(3)
        direction[axis] = float(item["sign"])
        size = high - low
        across = [a for a in range(3) if a != axis]
        flow = item["flow"]
        disc = flow.get("form") == "disc"
        area = math.pi / 4.0 * float(size[across[0]] * size[across[1]]) if disc \
            else float(size[across[0]] * size[across[1]])
        device = {"name": safe_name(item["name"], used, item["kind"]), "label": item["name"],
                  "kind": item["kind"], "low": low, "high": high, "axis": axis, "direction": direction,
                  "disc": disc, "area": area, "thickness": float(size[axis])}
        if item["kind"] == "fan":
            q = float(flow["flow_m3h"]) / 3600.0
            if flow["flow_mode"] == "curve":
                flows, _pressures = sim.flow_curve(flow)
                q = float(max(flows)) / 2.0 / 3600.0
                notes.append(f"The fan '{item['name']}' runs on a curve: the case blows half its "
                             f"free flow ({q * 3600.0:.3g} m³/h); set the operating point in "
                             "constant/air/fvOptions (Ubar).")
            device["speed"] = q / max(area, 1e-12)
        else:
            device["zeta"] = float(sim.vent_loss_coefficient(flow["free_area"]))
        if not item.get("aligned", True):
            notes.append(f"'{item['name']}' is not aligned with an axis; it acts along "
                         f"{'+' if item['sign'] > 0 else '−'}{'XYZ'[axis]}.")
        devices.append(device)
    low, high = np.asarray(plan["low"], float) / 1000.0, np.asarray(plan["high"], float) / 1000.0
    base = cell * 2 ** int(options["surface_level"])
    body_low = np.min([s["low"] for s in solids], axis=0)
    body_high = np.max([s["high"] for s in solids], axis=0)
    sides = {name: settings["flow_sides"].get(key, "open") for name, _a, _s, key in SIDES}
    if np.all(body_low - low < 2.0 * cell) and np.all(high - body_high < 2.0 * cell):
        # no air around the parts in the study (a cold plate between symmetry sides): a shell of
        # still air between closed walls stands in for it
        low, high = body_low - 3.0 * base, body_high + 3.0 * base
        sides = {name: "wall" for name in sides}
        notes.append("The study has no air around the parts: the case puts them in a closed box "
                     "of still air (no heat leaves through it).")
    rotating = []
    for entry in options.get("rotating") or []:
        solid = next((s for s in solids if s["label"] == entry.get("body")), None)
        if solid is None or not float(entry.get("rpm", 0.0)):
            notes.append(f"Rotating zone: no part '{entry.get('body')}' (or no speed); left out.")
            continue
        axis = "XYZ".index(str(entry.get("axis", "Z")).upper()[-1])
        direction = np.zeros(3)
        direction[axis] = -1.0 if str(entry.get("axis", "Z")).startswith("-") else 1.0
        across = [a for a in range(3) if a != axis]
        centre = (solid["low"] + solid["high"]) / 2.0
        radius = 0.5 * float(np.linalg.norm((solid["high"] - solid["low"])[across])) + 2.0 * cell
        half = 0.5 * float(solid["high"][axis] - solid["low"][axis]) + 2.0 * cell
        region = next((l["name"] for l in liquids
                       if np.all(centre >= l["walls"].reshape(-1, 3).min(0)) and
                       np.all(centre <= l["walls"].reshape(-1, 3).max(0))), "air")
        rotating.append({"name": safe_name(f"{solid['name']}_zone", used, "zone"), "label": solid["label"],
                         "region": region, "origin": centre, "axis": direction,
                         "p1": centre - direction * half, "p2": centre + direction * half,
                         "radius": radius, "omega": float(entry["rpm"]) * 2.0 * math.pi / 60.0})
    kind = options["physics"]
    if kind == "auto":
        kind = "cht"
    if kind == "flow" and not liquids:
        raise FoamError("A flow case needs a coolant channel with an inlet and an outlet "
                        "(Face conditions → Coolant channel).")
    if settings.get("radiation", True) and kind == "cht":
        notes.append("Radiation between the surfaces is not written: OpenFOAM's result is that of "
                     "convection and conduction alone (in SimpleCAD: untick Radiation to compare).")
    laminar = settings.get("turbulence") == "laminar"
    return {"kind": kind, "ambient": ambient, "box": (low, high), "sides": sides, "cell": cell,
            "base": base, "solids": solids, "liquids": liquids, "devices": devices,
            "patches": patches, "zones": zones, "notes": notes, "settings": settings, "rotating": rotating,
            "options": options, "laminar": laminar,
            "inlet_speed": float(settings.get("inlet_speed", 1.0)),
            "wall_t": float(settings.get("wall_c", 25.0)) + 273.15}


def location_in_mesh(sim, model, low, high, base):
    """A point in the air: the centre of the background cell farthest from every surface."""
    counts = np.maximum(np.round((high - low) / base).astype(int), 1)
    centres = [low[a] + (np.arange(counts[a]) + 0.5) * (high[a] - low[a]) / counts[a] for a in range(3)]
    solid = np.zeros(tuple(counts), bool)
    surfaces = [s["triangles"] for s in model["solids"]] + \
               [np.concatenate([l["walls"], l["inlet"], l["outlet"]]) for l in model["liquids"]]
    for triangles in surfaces:
        solid |= sim.voxelize_rect(np.asarray(triangles) * 1000.0, [c * 1000.0 for c in centres])
    for device in model["devices"]:
        index = tuple(slice(int(np.searchsorted(centres[a], device["low"][a])),
                            int(np.searchsorted(centres[a], device["high"][a]))) for a in range(3))
        solid[index] = True
    if solid.all():
        raise FoamError("The background cells are larger than the air gaps: choose a smaller cell size.")
    from scipy import ndimage
    distance = ndimage.distance_transform_edt(~np.pad(solid, 1, constant_values=True))[1:-1, 1:-1, 1:-1]
    i, j, k = np.unravel_index(int(np.argmax(distance)), distance.shape)
    step = (high - low) / counts
    return np.array([centres[0][i], centres[1][j], centres[2][k]]) + step * np.array([0.137, 0.091, 0.113])


# ── case files ────────────────────────────────────────────────────────────────
def _block_mesh(low, high, base, sides):
    counts = np.maximum(np.round((high - low) / base).astype(int), 2)
    x, y, z = zip(low, high)
    vertices = Block(vec((x[i], y[j], z[k])) for k in (0, 1) for j in (0, 1) for i in (0, 1))
    quads = {"xMin": "(0 4 6 2)", "xMax": "(1 3 7 5)", "yMin": "(0 1 5 4)", "yMax": "(2 6 7 3)",
             "zMin": "(0 2 3 1)", "zMax": "(4 5 7 6)"}
    kinds = {"open": "patch", "inlet": "patch", "wall": "wall", "wall_fixed": "wall", "symmetry": "symmetry"}
    boundary = Block()
    for name, quad in quads.items():
        boundary.append(name)
        boundary.append({"type": kinds[sides.get(name, "wall")], "faces": Block([quad])})
    body = {"scale": 1, "vertices": vertices,
            "blocks": Block([f"hex (0 1 3 2 4 5 7 6) ({' '.join(str(int(n)) for n in counts)}) simpleGrading (1 1 1)"]),
            "edges": Block(), "boundary": boundary, "mergePatchPairs": Block()}
    return foam_file("dictionary", "blockMeshDict", body), counts


def _mesh_quality():
    return foam_file("dictionary", "meshQualityDict", {
        "maxNonOrtho": 65, "maxBoundarySkewness": 20, "maxInternalSkewness": 4, "maxConcave": 80,
        "minVol": 1e-13, "minTetQuality": 1e-15, "minArea": -1, "minTwist": 0.02,
        "minDeterminant": 0.001, "minFaceWeight": 0.05, "minVolRatio": 0.01, "minTriangleTwist": -1,
        "nSmoothScale": 4, "errorReduction": 0.75, "relaxed": {"maxNonOrtho": 75}})


def _snappy(geometry, surfaces, regions, location, layers=None):
    body = {
        "castellatedMesh": True, "snap": True, "addLayers": bool(layers),
        "geometry": geometry,
        "castellatedMeshControls": {
            "maxLocalCells": 4000000, "maxGlobalCells": 12000000, "minRefinementCells": 10,
            "maxLoadUnbalance": 0.1, "nCellsBetweenLevels": 3, "features": Block(),
            "refinementSurfaces": surfaces, "resolveFeatureAngle": 30, "refinementRegions": regions,
            "locationInMesh": vec(location), "allowFreeStandingZoneFaces": False},
        "snapControls": {"nSmoothPatch": 3, "tolerance": 2.0, "nSolveIter": 50, "nRelaxIter": 5,
                         "nFeatureSnapIter": 10, "implicitFeatureSnap": True,
                         "explicitFeatureSnap": False, "multiRegionFeatureSnap": True},
        "addLayersControls": {
            "relativeSizes": True, "layers": layers or {}, "expansionRatio": 1.2,
            "finalLayerThickness": 0.4, "minThickness": 0.1, "nGrow": 0, "featureAngle": 120,
            "slipFeatureAngle": 30, "nRelaxIter": 5, "nSmoothSurfaceNormals": 1,
            "nSmoothNormals": 3, "nSmoothThickness": 10, "maxFaceThicknessRatio": 0.5,
            "maxThicknessToMedialRatio": 0.3, "minMedialAxisAngle": 90, "nBufferCellsNoExtrude": 0,
            "nLayerIter": 50, "nRelaxedIter": 20},
        "meshQualityControls": {"#include": '"meshQualityDict"'},
        "mergeTolerance": 1e-6}
    text = foam_text(body).replace('#include "meshQualityDict";', '#include "meshQualityDict"')
    return foam_file("dictionary", "snappyHexMeshDict", text)


def _control(application, iterations, functions):
    return foam_file("dictionary", "controlDict", {
        "application": application, "startFrom": "startTime", "startTime": 0, "stopAt": "endTime",
        "endTime": int(iterations), "deltaT": 1, "writeControl": "timeStep",
        "writeInterval": max(int(iterations) // 10, 50), "purgeWrite": 2, "writeFormat": "ascii",
        "writePrecision": 8, "writeCompression": "off", "timeFormat": "general", "timePrecision": 6,
        "runTimeModifiable": True, "functions": functions})


def _decompose(processes):
    return foam_file("dictionary", "decomposeParDict",
                     {"numberOfSubdomains": max(int(processes), 1), "method": "scotch"})


def _fluid_schemes(turbulent):
    div = {"default": "none", "div(phi,U)": "bounded Gauss upwind", "div(phi,K)": "bounded Gauss upwind",
           "div(phi,h)": "bounded Gauss upwind",
           "div(((rho*nuEff)*dev2(T(grad(U)))))": "Gauss linear"}
    if turbulent:
        div.update({"div(phi,k)": "bounded Gauss upwind", "div(phi,omega)": "bounded Gauss upwind"})
    return {"ddtSchemes": {"default": "steadyState"},
            "gradSchemes": {"default": "cellLimited Gauss linear 1"},
            "divSchemes": div,
            "laplacianSchemes": {"default": "Gauss linear limited corrected 0.5"},
            "interpolationSchemes": {"default": "linear"},
            "snGradSchemes": {"default": "limited corrected 0.5"},
            "wallDist": {"method": "meshWave"}}


def _fluid_solution():
    return {
        "solvers": {
            "rho": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-7, "relTol": 0.1},
            "p_rgh": {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-7, "relTol": 0.01},
            '"(U|h|k|omega)"': {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-7,
                                "relTol": 0.1}},
        "SIMPLE": {"momentumPredictor": True, "nNonOrthogonalCorrectors": 1, "pRefCell": 0,
                   "pRefValue": 1e5, "rhoMin": 0.2, "rhoMax": 2000},
        "relaxationFactors": {"fields": {"rho": 1.0, "p_rgh": 0.7},
                              "equations": {"U": 0.3, "h": 0.7, '"(k|omega)"': 0.7}}}


def _solid_files(solid):
    thermo = {"thermoType": {"type": "heSolidThermo", "mixture": "pureMixture", "transport": "constIso",
                             "thermo": "hConst", "equationOfState": "rhoConst", "specie": "specie",
                             "energy": "sensibleEnthalpy"},
              "mixture": {"specie": {"molWeight": 50}, "transport": {"kappa": solid["k"]},
                          "thermodynamics": {"Hf": 0, "Cp": solid["cp"]},
                          "equationOfState": {"rho": solid["rho"]}}}
    schemes = {"ddtSchemes": {"default": "steadyState"}, "gradSchemes": {"default": "Gauss linear"},
               "divSchemes": {"default": "none"},
               "laplacianSchemes": {"default": "none", "laplacian(alpha,h)": "Gauss linear corrected"},
               "interpolationSchemes": {"default": "linear"}, "snGradSchemes": {"default": "corrected"}}
    solution = {"solvers": {"h": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-7,
                                  "relTol": 0.1}},
                "SIMPLE": {"nNonOrthogonalCorrectors": 1},
                "relaxationFactors": {"equations": {"h": 1.0}}}
    return thermo, schemes, solution


def _fluid_thermo(props, gas):
    if gas:
        state, equation = "perfectGas", {}
    else:
        state, equation = "rhoConst", {"equationOfState": {"rho": props["rho"]}}
    mixture = {"specie": {"molWeight": props.get("molar", 18.0)},
               "thermodynamics": {"Cp": props["cp"], "Hf": 0},
               "transport": {"mu": props["mu"], "Pr": props["mu"] * props["cp"] / props["k"]}}
    mixture.update(equation)
    return {"thermoType": {"type": "heRhoThermo", "mixture": "pureMixture", "transport": "const",
                           "thermo": "hConst", "equationOfState": state, "specie": "specie",
                           "energy": "sensibleEnthalpy"},
            "mixture": mixture}


def _turbulence(turbulent):
    if not turbulent:
        return {"simulationType": "laminar"}
    return {"simulationType": "RAS", "RAS": {"RASModel": "kOmegaSST", "turbulence": True, "printCoeffs": True}}


def _patch_order(boundary):
    """Patch entries in the order OpenFOAM needs: of the patterns the last match wins, so the
    catch-all ".*" comes before the other patterns (plain names always win)."""
    plain = {key: value for key, value in boundary.items() if not key.startswith('"')}
    patterns = {key: value for key, value in boundary.items() if key.startswith('"') and key != '".*"'}
    ordered = dict(plain)
    if '".*"' in boundary:
        ordered['".*"'] = boundary['".*"']
    ordered.update(patterns)
    return ordered


def _field(cls, name, dimensions, internal, boundary, region):
    boundary = _patch_order(boundary)
    return foam_file(cls, name, {"dimensions": dimensions, "internalField": f"uniform {internal}",
                                 "boundaryField": boundary}, location=f"0/{region}")


def _inlet_turbulence(speed, length):
    k = 1.5 * (0.05 * max(speed, 0.05)) ** 2
    omega = math.sqrt(k) / (0.09 ** 0.25 * max(length, 1e-4))
    return k, omega


def export_case(sim, study, folder, options=None):
    """Write the case folder of a study. Returns {"folder", "kind", "regions", "notes", "cells"
    (rough count), "command" (how to start it)}."""
    model = collect(sim, study, options)
    os.makedirs(folder, exist_ok=True)
    for sub in ("0.orig", "constant", "system"):
        target = os.path.join(folder, sub)
        if os.path.isdir(target):
            shutil.rmtree(target)

    def put(relative, text, executable=False):
        path = os.path.join(folder, *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        if executable:
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    os.makedirs(os.path.join(folder, "constant", "triSurface"), exist_ok=True)
    if model["kind"] == "flow":
        info = _write_flow_case(sim, model, folder, put)
    else:
        info = _write_cht_case(sim, model, folder, put)
    put("case.foam", "")
    put("Allclean", "#!/bin/sh\ncd \"${0%/*}\" || exit 1\n. ${WM_PROJECT_DIR:?}/bin/tools/CleanFunctions\n"
                    "cleanCase0\nrm -rf VTK constant/polyMesh constant/*/polyMesh constant/cellToRegion\n",
        executable=True)
    put("Allrun-docker", "#!/bin/sh\n# runs the case in the OpenFOAM container of openfoam.com\n"
                         "cd \"${0%/*}\" || exit 1\n"
                         f"docker run --rm -v \"$PWD\":/case -w /case {DOCKER_IMAGE} ./Allrun\n",
        executable=True)
    put("Allrun-wsl.bat", "@echo off\r\nrem runs the case in WSL (OpenFOAM installed and sourced in ~/.bashrc)\r\n"
                          "cd /d %~dp0\r\nwsl bash -lic \"./Allrun\"\r\npause\r\n")
    put("README.txt", _readme(model, info))
    return {"folder": folder, "kind": model["kind"], "regions": info["regions"], "notes": model["notes"],
            "cells": info["cells"], "command": run_command(folder)}


def _allrun(steps, application, processes, regions):
    lines = ["#!/bin/sh", "# written by SimpleCAD: meshes, runs and converts the case",
             'cd "${0%/*}" || exit 1', ". ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions", ""]
    lines += steps
    lines += ["", "rm -rf 0", "cp -r 0.orig 0", ""]
    every = " -allRegions" if regions else ""
    if processes > 1:
        lines += [f"runApplication decomposePar{every}", f"runParallel {application}",
                  f"runApplication reconstructPar{every} -latestTime"]
    else:
        lines.append(f"runApplication {application}")
    lines += ["", f"runApplication foamToVTK -ascii -latestTime{every}", "touch case.foam", ""]
    return "\n".join(lines)


def _readme(model, info):
    lines = [
        "OpenFOAM case written by SimpleCAD (Simulation add-on)",
        "=======================================================",
        "",
        f"For OpenFOAM {FOAM_VERSION} of openfoam.com (other versions and the openfoam.org fork name",
        "some dictionaries differently).",
        "",
        "Run:      ./Allrun            (Linux or WSL with OpenFOAM sourced)",
        "          ./Allrun-docker     (Docker: " + DOCKER_IMAGE + ")",
        "          Allrun-wsl.bat      (Windows with WSL)",
        "Clean:    ./Allclean",
        "Look:     paraview case.foam, or the files in VTK/",
        "Back in:  SimpleCAD → Simulation → OpenFOAM → Import results… and choose this folder",
        "",
        "Solver:   " + info["application"],
        "Regions:  " + ", ".join(info["regions"]),
        f"Cells:    about {info['cells']:,} (background {model['base'] * 1000:.3g} mm, "
        f"{model['cell'] * 1000:.3g} mm at the surfaces)".replace(",", " "),
        "",
        "Patches and zones",
        "-----------------"]
    lines += info["patch_notes"]
    lines += ["", "Results the run writes (postProcessing/):", "-----------------------------------------"]
    lines += info["result_notes"]
    if model["notes"]:
        lines += ["", "Notes", "-----"] + [f"* {note}" for note in model["notes"]]
    lines += ["", "The boundary conditions are in 0.orig/, the materials in constant/<region>/, the",
              "heat sources, fans and vents in constant/<region>/fvOptions.", ""]
    return "\n".join(lines)


def run_command(folder):
    """How this computer can start the case: ["./Allrun"] with OpenFOAM in the environment,
    else Docker or WSL where found, else None."""
    if os.environ.get("WM_PROJECT_DIR") and os.name != "nt":
        return [os.path.join(folder, "Allrun")]
    if os.name == "nt" and shutil.which("wsl"):
        return ["wsl", "bash", "-lic", "./Allrun"]
    if shutil.which("docker"):
        return ["docker", "run", "--rm", "-v", f"{os.path.abspath(folder)}:/case", "-w", "/case",
                DOCKER_IMAGE, "./Allrun"]
    return None


# ── conjugate heat transfer ───────────────────────────────────────────────────
def _write_cht_case(sim, model, folder, put):
    low, high = model["box"]
    base, cell = model["base"], model["cell"]
    level = int(model["options"]["surface_level"])
    ambient = model["ambient"]
    turbulent = not model["laminar"]
    solids, liquids, devices = model["solids"], model["liquids"], model["devices"]
    surface = os.path.join(folder, "constant", "triSurface")
    geometry, surfaces, regions = {}, {}, {}
    for solid in solids:
        write_stl(os.path.join(surface, f"{solid['name']}.stl"), [(solid["name"], solid["triangles"])])
        geometry[f"{solid['name']}.stl"] = {"type": "triSurfaceMesh", "name": solid["name"]}
        surfaces[solid["name"]] = {"level": f"({level} {level})", "faceZone": solid["name"],
                                   "cellZone": solid["name"], "cellZoneInside": "inside"}
        if solid["power"] > 0:
            geometry[f"near_{solid['name']}"] = {"type": "searchableBox",
                                                 "min": vec(solid["low"] - 4.0 * cell),
                                                 "max": vec(solid["high"] + 4.0 * cell)}
            regions[f"near_{solid['name']}"] = {"mode": "inside", "levels": f"((1e15 {max(level - 1, 0)}))"}
    for liquid in liquids:
        write_stl(os.path.join(surface, f"{liquid['name']}.stl"),
                  [("walls", liquid["walls"]), ("inlet", liquid["inlet"]), ("outlet", liquid["outlet"])])
        geometry[f"{liquid['name']}.stl"] = {"type": "triSurfaceMesh", "name": liquid["name"]}
        surfaces[liquid["name"]] = {"level": f"({level} {level})", "faceZone": liquid["name"],
                                    "cellZone": liquid["name"], "cellZoneInside": "inside"}
    for patch in model["patches"]:           # for a look in ParaView; the case selects by boxes
        write_stl(os.path.join(surface, f"{patch['name']}.stl"),
                  [(patch["name"], np.concatenate(patch["groups"]))])
    block, counts = _block_mesh(low, high, base, model["sides"])
    put("system/blockMeshDict", block)
    put("system/meshQualityDict", _mesh_quality())
    put("system/snappyHexMeshDict", _snappy(geometry, surfaces, regions,
                                            location_in_mesh(sim, model, low, high, base)))
    fluids = ["air"] + [liquid["name"] for liquid in liquids]
    solid_names = [solid["name"] for solid in solids]
    put("constant/regionProperties", foam_file("dictionary", "regionProperties", {
        "regions": Block([f"fluid ({' '.join(fluids)})", f"solid ({' '.join(solid_names)})"])},
        location="constant"))
    put("constant/g", foam_file("uniformDimensionedVectorField", "g",
                                {"dimensions": "[0 1 -2 0 0 0 0]", "value": "(0 0 -9.81)"}, location="constant"))
    put("system/fvSchemes", foam_file("dictionary", "fvSchemes", {
        "ddtSchemes": {}, "gradSchemes": {}, "divSchemes": {}, "laplacianSchemes": {},
        "interpolationSchemes": {}, "snGradSchemes": {}}))
    put("system/fvSolution", foam_file("dictionary", "fvSolution", {"PIMPLE": {"nOuterCorrectors": 1}}))
    processes = int(model["options"]["processes"])
    put("system/decomposeParDict", _decompose(processes))

    functions, result_notes, patch_notes = {}, [], []
    steps = ["runApplication blockMesh", "runApplication snappyHexMesh -overwrite",
             "runApplication splitMeshRegions -cellZones -defaultRegionName air -overwrite"]
    margin = 0.6 * cell

    def box_actions(name, patch, boxes):
        return [{"name": name, "type": "faceSet", "action": "new", "source": "patchToFace", "patch": patch},
                {"name": name, "type": "faceSet", "action": "subset", "source": "boxToFace",
                 "boxes": Block(f"{vec(lo)} {vec(hi)}" for lo, hi in boxes)}]

    topo = {name: [] for name in fluids + solid_names}          # topoSet actions per region
    create = {name: [] for name in fluids + solid_names}        # createPatch entries per region
    # coupled walls everywhere; the named patches come first in the boundary dictionaries
    air_T, air_U, air_p, air_prgh = {}, {}, {}, {}
    air_k, air_omega, air_nut, air_alphat = {}, {}, {}, {}
    k_in, omega_in = _inlet_turbulence(model["inlet_speed"], 0.1 * float(np.min(high - low)))
    for name, axis, side, _key in SIDES:
        kind = model["sides"][name]
        normal = np.zeros(3)
        normal[axis] = 1.0 if side else -1.0
        if kind == "symmetry":
            for field in (air_T, air_U, air_p, air_prgh, air_k, air_omega, air_nut, air_alphat):
                field[name] = {"type": "symmetry"}
        elif kind == "open":
            air_T[name] = {"type": "inletOutlet", "inletValue": f"uniform {ambient:.6g}", "value": f"uniform {ambient:.6g}"}
            air_U[name] = {"type": "pressureInletOutletVelocity", "value": "uniform (0 0 0)"}
            air_prgh[name] = {"type": "prghTotalPressure", "p0": "uniform 1e5", "value": "uniform 1e5"}
            air_p[name] = {"type": "calculated", "value": "uniform 1e5"}
            air_k[name] = {"type": "inletOutlet", "inletValue": f"uniform {k_in:.4g}", "value": f"uniform {k_in:.4g}"}
            air_omega[name] = {"type": "inletOutlet", "inletValue": f"uniform {omega_in:.4g}", "value": f"uniform {omega_in:.4g}"}
            air_nut[name] = {"type": "calculated", "value": "uniform 0"}
            air_alphat[name] = {"type": "calculated", "value": "uniform 0"}
        elif kind == "inlet":
            air_T[name] = {"type": "fixedValue", "value": f"uniform {ambient:.6g}"}
            air_U[name] = {"type": "fixedValue", "value": f"uniform {vec(-normal * model['inlet_speed'])}"}
            air_prgh[name] = {"type": "fixedFluxPressure", "value": "uniform 1e5"}
            air_p[name] = {"type": "calculated", "value": "uniform 1e5"}
            air_k[name] = {"type": "fixedValue", "value": f"uniform {k_in:.4g}"}
            air_omega[name] = {"type": "fixedValue", "value": f"uniform {omega_in:.4g}"}
            air_nut[name] = {"type": "calculated", "value": "uniform 0"}
            air_alphat[name] = {"type": "calculated", "value": "uniform 0"}
        else:
            air_T[name] = {"type": "fixedValue", "value": f"uniform {model['wall_t']:.6g}"} \
                if kind == "wall_fixed" else {"type": "zeroGradient"}
    walls = '".*"'

    def wall_fields(T, U, p, prgh, k, omega, nut, alphat, t_start):
        T.setdefault(walls, {"type": "zeroGradient"})
        U[walls] = {"type": "noSlip"}
        p[walls] = {"type": "calculated", "value": "uniform 1e5"}
        prgh[walls] = {"type": "fixedFluxPressure", "value": "uniform 1e5"}
        k[walls] = {"type": "kqRWallFunction", "value": f"uniform {k_in:.4g}"}
        omega[walls] = {"type": "omegaWallFunction", "value": f"uniform {omega_in:.4g}"}
        nut[walls] = {"type": "nutkWallFunction", "value": "uniform 0"}
        alphat[walls] = {"type": "compressible::alphatWallFunction", "Prt": 0.85, "value": "uniform 0"}

    def coupled(method, start):
        return {"type": "compressible::turbulentTemperatureCoupledBaffleMixed", "Tnbr": "T",
                "kappaMethod": method, "value": f"uniform {start:.6g}"}

    def write_fluid(region, T, U, p, prgh, k, omega, nut, alphat, start, props, gas, options_entries):
        fields = [("volScalarField", "T", "[0 0 0 1 0 0 0]", f"{start:.6g}", T),
                  ("volVectorField", "U", "[0 1 -1 0 0 0 0]", "(0 0 0)", U),
                  ("volScalarField", "p", "[1 -1 -2 0 0 0 0]", "1e5", p),
                  ("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]", "1e5", prgh)]
        if turbulent:
            fields += [("volScalarField", "k", "[0 2 -2 0 0 0 0]", f"{k_in:.4g}", k),
                       ("volScalarField", "omega", "[0 0 -1 0 0 0 0]", f"{omega_in:.4g}", omega),
                       ("volScalarField", "nut", "[0 2 -1 0 0 0 0]", "0", nut),
                       ("volScalarField", "alphat", "[1 -1 -1 0 0 0 0]", "0", alphat)]
        for cls, name, dimensions, internal, boundary in fields:
            put(f"0.orig/{region}/{name}", _field(cls, name, dimensions, internal, boundary, region))
        put(f"constant/{region}/thermophysicalProperties",
            foam_file("dictionary", "thermophysicalProperties", _fluid_thermo(props, gas),
                      location=f"constant/{region}"))
        put(f"constant/{region}/turbulenceProperties",
            foam_file("dictionary", "turbulenceProperties", _turbulence(turbulent), location=f"constant/{region}"))
        put(f"constant/{region}/radiationProperties",
            foam_file("dictionary", "radiationProperties", {"radiation": "off", "radiationModel": "none"},
                      location=f"constant/{region}"))
        put(f"constant/{region}/fvOptions", foam_file("dictionary", "fvOptions", options_entries,
                                                     location=f"constant/{region}"))
        spinning = {}
        for zone in model["rotating"]:
            if zone["region"] == region:
                spinning[zone["name"]] = {"cellZone": zone["name"], "active": True,
                                          "nonRotatingPatches": "()", "origin": vec(zone["origin"]),
                                          "axis": vec(zone["axis"]), "omega": zone["omega"]}
        if spinning:
            put(f"constant/{region}/MRFProperties", foam_file("dictionary", "MRFProperties", spinning,
                                                             location=f"constant/{region}"))
        put(f"system/{region}/fvSchemes", foam_file("dictionary", "fvSchemes", _fluid_schemes(turbulent)))
        put(f"system/{region}/fvSolution", foam_file("dictionary", "fvSolution", _fluid_solution()))
        put(f"system/{region}/decomposeParDict", _decompose(processes))

    # face conditions: the faces move out of the coupled patches into patches of their own
    solid_T = {solid["name"]: {} for solid in solids}
    for patch in model["patches"]:
        boxes = boxes_of(patch["groups"], margin)
        for owner in patch["solids"]:
            topo[owner] += box_actions(patch["name"], f"{owner}_to_air", boxes)
            create[owner].append({"name": patch["name"], "patchInfo": {"type": "wall"},
                                  "constructFrom": "set", "set": patch["name"]})
            if patch["kind"] == "fixed":
                solid_T[owner][patch["name"]] = {"type": "fixedValue", "value": f"uniform {patch['temperature']:.6g}"}
            elif patch["kind"] == "flux":
                solid_T[owner][patch["name"]] = {
                    "type": "externalWallHeatFluxTemperature", "mode": "power",
                    "Q": patch["power"] / max(len(patch["solids"]), 1), "kappaMethod": "solidThermo",
                    "value": f"uniform {ambient:.6g}"}
            else:
                solid_T[owner][patch["name"]] = {"type": "zeroGradient"}
            air_name = f"{patch['name']}_air"
            topo["air"] += box_actions(air_name, f"air_to_{owner}", boxes)
            create["air"].append({"name": air_name, "patchInfo": {"type": "wall"},
                                  "constructFrom": "set", "set": air_name})
            air_T[air_name] = {"type": "fixedValue", "value": f"uniform {patch['temperature']:.6g}"} \
                if patch["in_air"] else {"type": "zeroGradient"}
        touched = "" if patch["kind"] != "fixed" else \
            ", the air touches them" if patch["in_air"] else ", covered: no heat to the air beside them"
        patch_notes.append(f"{patch['name']}: {patch['kind']} faces '{patch['label']}' on "
                           f"{', '.join(patch['solids'])}{touched} (selected by boxes around the faces: "
                           "check the patch in ParaView)")
    for zone in model["rotating"]:
        topo[zone["region"]].append({"name": zone["name"], "type": "cellZoneSet", "action": "new",
                                     "source": "cylinderToCell", "p1": vec(zone["p1"]), "p2": vec(zone["p2"]),
                                     "radius": zone["radius"]})
        patch_notes.append(f"{zone['name']}: rotating zone (MRF) around '{zone['label']}' in {zone['region']}, "
                           f"{zone['omega'] * 60.0 / (2.0 * math.pi):.4g} rpm about {vec(zone['axis'])}")
    # air: fans, vents, heat
    air_options = {}
    for device in devices:
        centre = (device["low"] + device["high"]) / 2.0
        half = device["direction"] * max(device["thickness"], 2.0 * cell) / 2.0
        if device["disc"]:
            across = [a for a in range(3) if a != device["axis"]]
            radius = float(max(device["high"][a] - device["low"][a] for a in across)) / 2.0
            topo["air"].append({"name": device["name"], "type": "cellZoneSet", "action": "new",
                                "source": "cylinderToCell", "p1": vec(centre - half),
                                "p2": vec(centre + half), "radius": radius})
        else:
            lo, hi = device["low"].copy(), device["high"].copy()
            lo[device["axis"]] = centre[device["axis"]] - abs(half[device["axis"]])
            hi[device["axis"]] = centre[device["axis"]] + abs(half[device["axis"]])
            topo["air"].append({"name": device["name"], "type": "cellZoneSet", "action": "new",
                                "source": "boxToCell", "box": f"{vec(lo)} {vec(hi)}"})
        if device["kind"] == "fan":
            air_options[device["name"]] = {
                "type": "meanVelocityForce", "active": True, "selectionMode": "cellZone",
                "cellZone": device["name"], "fields": "(U)",
                "Ubar": vec(device["direction"] * device["speed"]), "relaxation": 0.5}
            patch_notes.append(f"{device['name']}: fan '{device['label']}', a cell zone that holds "
                               f"{device['speed']:.3g} m/s along {vec(device['direction'])} "
                               f"({device['speed'] * device['area'] * 3600.0:.3g} m³/h)")
        else:
            resistance = np.abs(device["direction"]) * device["zeta"] / max(device["thickness"], 2.0 * cell)
            air_options[device["name"]] = {
                "type": "explicitPorositySource", "active": True,
                "explicitPorositySourceCoeffs": {
                    "selectionMode": "cellZone", "cellZone": device["name"], "type": "DarcyForchheimer",
                    "d": "(0 0 0)", "f": vec(resistance),
                    "coordinateSystem": {"origin": "(0 0 0)", "e1": "(1 0 0)", "e2": "(0 1 0)"}}}
            patch_notes.append(f"{device['name']}: vent '{device['label']}', a porous cell zone "
                               f"with the loss coefficient {device['zeta']:.3g}")
    # liquids: the caps of each channel become its inlet and outlet
    for liquid in liquids:
        name = liquid["name"]
        topo[name] += box_actions("inlet", f"{name}_to_air", boxes_of([liquid["inlet"]], margin))
        topo[name] += box_actions("outlet", f"{name}_to_air", boxes_of([liquid["outlet"]], margin))
        create[name] += [{"name": "inlet", "patchInfo": {"type": "patch"}, "constructFrom": "set", "set": "inlet"},
                         {"name": "outlet", "patchInfo": {"type": "patch"}, "constructFrom": "set", "set": "outlet"}]
        caps = f"{name}_caps"
        create["air"].append({"name": caps, "patchInfo": {"type": "wall"}, "constructFrom": "patches",
                              "patches": f'("air_to_{name}")'})
        speed = liquid["flow"] / max(liquid["area"], 1e-12)
        k_l, omega_l = _inlet_turbulence(speed, 0.07 * liquid["dh"])
        reynolds = speed * liquid["dh"] * liquid["props"]["rho"] / liquid["props"]["mu"]
        T = {"inlet": {"type": "fixedValue", "value": f"uniform {liquid['inlet_t']:.6g}"},
             "outlet": {"type": "inletOutlet", "inletValue": f"uniform {liquid['inlet_t']:.6g}",
                        "value": f"uniform {liquid['inlet_t']:.6g}"},
             '".*_to_.*"': coupled("fluidThermo", liquid["inlet_t"])}
        U = {"inlet": {"type": "flowRateInletVelocity", "volumetricFlowRate": liquid["flow"],
                       "value": "uniform (0 0 0)"},
             "outlet": {"type": "inletOutlet", "inletValue": "uniform (0 0 0)", "value": "uniform (0 0 0)"}}
        prgh = {"inlet": {"type": "fixedFluxPressure", "value": "uniform 1e5"},
                "outlet": {"type": "fixedValue", "value": "uniform 1e5"}}
        p = {"inlet": {"type": "calculated", "value": "uniform 1e5"},
             "outlet": {"type": "calculated", "value": "uniform 1e5"}}
        k = {"inlet": {"type": "fixedValue", "value": f"uniform {k_l:.4g}"},
             "outlet": {"type": "inletOutlet", "inletValue": f"uniform {k_l:.4g}", "value": f"uniform {k_l:.4g}"}}
        omega = {"inlet": {"type": "fixedValue", "value": f"uniform {omega_l:.4g}"},
                 "outlet": {"type": "inletOutlet", "inletValue": f"uniform {omega_l:.4g}",
                            "value": f"uniform {omega_l:.4g}"}}
        nut = {"inlet": {"type": "calculated", "value": "uniform 0"},
               "outlet": {"type": "calculated", "value": "uniform 0"}}
        alphat = {"inlet": {"type": "calculated", "value": "uniform 0"},
                  "outlet": {"type": "calculated", "value": "uniform 0"}}
        wall_fields(T, U, p, prgh, k, omega, nut, alphat, liquid["inlet_t"])
        write_fluid(name, T, U, p, prgh, k, omega, nut, alphat, liquid["inlet_t"], liquid["props"], False, {})
        air_T[caps] = {"type": "zeroGradient"}
        for patch_name, operation, field in (("inlet", "areaAverage", "p"), ("outlet", "areaAverage", "p"),
                                             ("inlet", "sum", "phi"), ("outlet", "weightedAverage", "T")):
            entry = {"type": "surfaceFieldValue", "libs": "(fieldFunctionObjects)", "region": name,
                     "regionType": "patch", "name": patch_name, "operation": operation,
                     "fields": f"({field})", "writeFields": False, "log": True,
                     "writeControl": "timeStep", "writeInterval": 10}
            if operation == "weightedAverage":
                entry["weightField"] = "phi"
            functions[f"{name}_{patch_name}_{field}"] = entry
        result_notes.append(f"{name}_inlet_p − {name}_outlet_p: pressure drop of '{liquid['label']}' in Pa; "
                            f"{name}_inlet_phi: its mass flow in kg/s; {name}_outlet_T: outlet temperature in K")
        patch_notes.append(f"{name}: liquid region of the channel '{liquid['label']}' ({liquid['fluid']}, "
                           f"{liquid['flow'] * 60000.0:.3g} L/min, Re ≈ {reynolds:.0f}); its patches inlet "
                           "and outlet are the caps of the channel")
    air_T['".*_to_.*"'] = coupled("fluidThermo", ambient)
    air_fields = (air_T, air_U, air_p, air_prgh, air_k, air_omega, air_nut, air_alphat)
    wall_fields(*air_fields, ambient)
    write_fluid("air", *air_fields, ambient, AIR, True, air_options)
    # solids
    for solid in solids:
        name = solid["name"]
        thermo, schemes, solution = _solid_files(solid)
        T = dict(solid_T[name])
        for side, _axis, _s, _key in SIDES:
            kind = model["sides"][side]
            T[side] = {"type": "symmetry"} if kind == "symmetry" else \
                {"type": "fixedValue", "value": f"uniform {model['wall_t']:.6g}"} if kind == "wall_fixed" \
                else {"type": "zeroGradient"}
        T['".*_to_.*"'] = coupled("solidThermo", ambient)
        T[walls] = {"type": "zeroGradient"}
        p = {side: ({"type": "symmetry"} if model["sides"][side] == "symmetry"
                    else {"type": "calculated", "value": "uniform 1e5"}) for side, _a, _s, _k in SIDES}
        p[walls] = {"type": "calculated", "value": "uniform 1e5"}
        put(f"0.orig/{name}/T", _field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"{ambient:.6g}", T, name))
        put(f"0.orig/{name}/p", _field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", "1e5", p, name))
        put(f"constant/{name}/thermophysicalProperties",
            foam_file("dictionary", "thermophysicalProperties", thermo, location=f"constant/{name}"))
        put(f"constant/{name}/radiationProperties",
            foam_file("dictionary", "radiationProperties", {"radiation": "off", "radiationModel": "none"},
                      location=f"constant/{name}"))
        sources = {}
        if solid["power"] > 0:
            sources["heat"] = {"type": "scalarSemiImplicitSource", "active": True, "selectionMode": "all",
                               "volumeMode": "absolute",
                               "sources": {"h": {"explicit": solid["power"], "implicit": 0}}}
            patch_notes.append(f"{name}: solid '{solid['label']}', {solid['power']:g} W in its volume")
        else:
            patch_notes.append(f"{name}: solid '{solid['label']}'")
        for zone in model["zones"]:
            if zone.get("host") == name and zone["power"] > 0:
                topo[name].append({"name": zone["name"], "type": "cellZoneSet", "action": "new",
                                   "source": "boxToCell", "box": f"{vec(zone['low'])} {vec(zone['high'])}"})
                sources[zone["name"]] = {"type": "scalarSemiImplicitSource", "active": True,
                                         "selectionMode": "cellZone", "cellZone": zone["name"],
                                         "volumeMode": "absolute",
                                         "sources": {"h": {"explicit": zone["power"], "implicit": 0}}}
                patch_notes.append(f"{zone['name']}: heat zone '{zone['label']}', {zone['power']:g} W "
                                   f"in a box of cells of {name}")
        put(f"constant/{name}/fvOptions", foam_file("dictionary", "fvOptions", sources,
                                                   location=f"constant/{name}"))
        put(f"system/{name}/fvSchemes", foam_file("dictionary", "fvSchemes", schemes))
        put(f"system/{name}/fvSolution", foam_file("dictionary", "fvSolution", solution))
        put(f"system/{name}/decomposeParDict", _decompose(processes))
        functions[f"{name}_T"] = {"type": "volFieldValue", "libs": "(fieldFunctionObjects)", "region": name,
                                  "regionType": "all", "operation": "max", "fields": "(T)",
                                  "writeFields": False, "log": True, "writeControl": "timeStep",
                                  "writeInterval": 10}
        functions[f"{name}_wallHeatFlux"] = {"type": "wallHeatFlux", "libs": "(fieldFunctionObjects)",
                                             "region": name, "writeControl": "writeTime", "log": False}
    result_notes.append("<solid>_T: hottest cell of every solid in K; <solid>_wallHeatFlux: heat "
                        "through each of its patches in W (min, max, integral)")
    for region in fluids + solid_names:
        if topo[region]:
            put(f"system/{region}/topoSetDict", foam_file("dictionary", "topoSetDict",
                                                          {"actions": Block(topo[region])}))
            steps.append(f"runApplication -s {region} topoSet -region {region}")
        if create[region]:
            put(f"system/{region}/createPatchDict", foam_file("dictionary", "createPatchDict", {
                "pointSync": False, "patches": Block(create[region])}))
            steps.append(f"runApplication -s {region} createPatch -region {region} -overwrite")
    put("system/controlDict", _control("chtMultiRegionSimpleFoam", model["options"]["iterations"], functions))
    put("Allrun", _allrun(steps, "chtMultiRegionSimpleFoam", processes, True), executable=True)
    cells = int(np.prod(counts))
    area = sum(float(np.linalg.norm(np.cross(s["triangles"][:, 1] - s["triangles"][:, 0],
                                             s["triangles"][:, 2] - s["triangles"][:, 0]), axis=1).sum()) / 2.0
               for s in solids)
    cells += int(3.0 * area / cell ** 2)
    return {"regions": fluids + solid_names, "cells": cells, "application": "chtMultiRegionSimpleFoam",
            "patch_notes": patch_notes, "result_notes": result_notes}


# ── flow through one channel ──────────────────────────────────────────────────
def _write_flow_case(sim, model, folder, put):
    liquid = model["liquids"][0]
    if len(model["liquids"]) > 1:
        model["notes"].append(f"A flow case holds one channel: '{liquid['label']}' is written, the "
                              "others are left out.")
    cell = min(model["cell"], liquid["dh"] / 8.0)
    level = int(model["options"]["surface_level"])
    base = cell * 2 ** level
    surface = os.path.join(folder, "constant", "triSurface")
    write_stl(os.path.join(surface, "channel.stl"),
              [("walls", liquid["walls"]), ("inlet", liquid["inlet"]), ("outlet", liquid["outlet"])])
    points = np.concatenate([liquid["walls"], liquid["inlet"], liquid["outlet"]]).reshape(-1, 3)
    low, high = points.min(0) - 1.5 * base, points.max(0) + 1.5 * base
    block, counts = _block_mesh(low, high, base, {})
    put("system/blockMeshDict", block)
    put("system/meshQualityDict", _mesh_quality())
    geometry = {"channel.stl": {"type": "triSurfaceMesh", "name": "channel",
                                "regions": {"walls": {"name": "walls"}, "inlet": {"name": "inlet"},
                                            "outlet": {"name": "outlet"}}}}
    surfaces = {"channel": {"level": f"({level} {level})",
                            "regions": {"walls": {"level": f"({level} {level})", "patchInfo": {"type": "wall"}},
                                        "inlet": {"level": f"({level} {level})", "patchInfo": {"type": "patch"}},
                                        "outlet": {"level": f"({level} {level})", "patchInfo": {"type": "patch"}}}}}
    layers = int(model["options"]["layers"])
    put("system/snappyHexMeshDict", _snappy(geometry, surfaces, {},
                                            liquid["inside"] + cell * np.array([0.0137, 0.0091, 0.0113]),
                                            {"walls": {"nSurfaceLayers": layers}} if layers > 0 else None))
    props = liquid["props"]
    speed = liquid["flow"] / max(liquid["area"], 1e-12)
    reynolds = speed * liquid["dh"] * props["rho"] / props["mu"]
    turbulent = reynolds > 2300.0 and not model["laminar"]
    k_in, omega_in = _inlet_turbulence(speed, 0.07 * liquid["dh"])
    U = {"inlet": {"type": "flowRateInletVelocity", "volumetricFlowRate": liquid["flow"], "value": "uniform (0 0 0)"},
         "outlet": {"type": "inletOutlet", "inletValue": "uniform (0 0 0)", "value": "uniform (0 0 0)"},
         "walls": {"type": "noSlip"}}
    p = {"inlet": {"type": "zeroGradient"}, "outlet": {"type": "fixedValue", "value": "uniform 0"},
         "walls": {"type": "zeroGradient"}}
    put("0.orig/U", foam_file("volVectorField", "U", {"dimensions": "[0 1 -1 0 0 0 0]",
                                                     "internalField": "uniform (0 0 0)", "boundaryField": U}))
    put("0.orig/p", foam_file("volScalarField", "p", {"dimensions": "[0 2 -2 0 0 0 0]",
                                                     "internalField": "uniform 0", "boundaryField": p}))
    if turbulent:
        k = {"inlet": {"type": "fixedValue", "value": f"uniform {k_in:.4g}"},
             "outlet": {"type": "inletOutlet", "inletValue": f"uniform {k_in:.4g}", "value": f"uniform {k_in:.4g}"},
             "walls": {"type": "kqRWallFunction", "value": f"uniform {k_in:.4g}"}}
        omega = {"inlet": {"type": "fixedValue", "value": f"uniform {omega_in:.4g}"},
                 "outlet": {"type": "inletOutlet", "inletValue": f"uniform {omega_in:.4g}",
                            "value": f"uniform {omega_in:.4g}"},
                 "walls": {"type": "omegaWallFunction", "value": f"uniform {omega_in:.4g}"}}
        nut = {"inlet": {"type": "calculated", "value": "uniform 0"},
               "outlet": {"type": "calculated", "value": "uniform 0"},
               "walls": {"type": "nutkWallFunction", "value": "uniform 0"}}
        for name, dimensions, internal, boundary in (("k", "[0 2 -2 0 0 0 0]", f"{k_in:.4g}", k),
                                                     ("omega", "[0 0 -1 0 0 0 0]", f"{omega_in:.4g}", omega),
                                                     ("nut", "[0 2 -1 0 0 0 0]", "0", nut)):
            put(f"0.orig/{name}", foam_file("volScalarField", name, {
                "dimensions": dimensions, "internalField": f"uniform {internal}", "boundaryField": boundary}))
    put("constant/transportProperties", foam_file("dictionary", "transportProperties", {
        "transportModel": "Newtonian", "nu": props["mu"] / props["rho"]}, location="constant"))
    put("constant/turbulenceProperties", foam_file("dictionary", "turbulenceProperties",
                                                   _turbulence(turbulent), location="constant"))
    div = {"default": "none", "div(phi,U)": "bounded Gauss linearUpwind grad(U)",
           "div((nuEff*dev2(T(grad(U)))))": "Gauss linear"}
    if turbulent:
        div.update({"div(phi,k)": "bounded Gauss upwind", "div(phi,omega)": "bounded Gauss upwind"})
    put("system/fvSchemes", foam_file("dictionary", "fvSchemes", {
        "ddtSchemes": {"default": "steadyState"}, "gradSchemes": {"default": "cellLimited Gauss linear 1"},
        "divSchemes": div, "laplacianSchemes": {"default": "Gauss linear limited corrected 0.5"},
        "interpolationSchemes": {"default": "linear"}, "snGradSchemes": {"default": "limited corrected 0.5"},
        "wallDist": {"method": "meshWave"}}))
    put("system/fvSolution", foam_file("dictionary", "fvSolution", {
        "solvers": {"p": {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-7, "relTol": 0.01},
                    '"(U|k|omega)"': {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-8,
                                      "relTol": 0.1}},
        "SIMPLE": {"nNonOrthogonalCorrectors": 1, "consistent": True,
                   "residualControl": {"p": 1e-5, "U": 1e-6, '"(k|omega)"': 1e-5}},
        "relaxationFactors": {"equations": {"U": 0.9, '".*"': 0.8}}}))
    processes = int(model["options"]["processes"])
    put("system/decomposeParDict", _decompose(processes))
    functions = {}
    for patch_name, operation, field in (("inlet", "areaAverage", "p"), ("outlet", "areaAverage", "p"),
                                         ("inlet", "sum", "phi")):
        functions[f"{patch_name}_{field}"] = {
            "type": "surfaceFieldValue", "libs": "(fieldFunctionObjects)", "regionType": "patch",
            "name": patch_name, "operation": operation, "fields": f"({field})", "writeFields": False,
            "log": True, "writeControl": "timeStep", "writeInterval": 10}
    put("system/controlDict", _control("simpleFoam", model["options"]["iterations"], functions))
    steps = ["runApplication blockMesh", "runApplication snappyHexMesh -overwrite"]
    spinning, sets, zone_notes = {}, [], []
    for zone in model["rotating"]:
        sets.append({"name": zone["name"], "type": "cellZoneSet", "action": "new", "source": "cylinderToCell",
                     "p1": vec(zone["p1"]), "p2": vec(zone["p2"]), "radius": zone["radius"]})
        spinning[zone["name"]] = {"cellZone": zone["name"], "active": True, "nonRotatingPatches": "()",
                                  "origin": vec(zone["origin"]), "axis": vec(zone["axis"]), "omega": zone["omega"]}
        zone_notes.append(f"{zone['name']}: rotating zone (MRF) around '{zone['label']}', "
                          f"{zone['omega'] * 60.0 / (2.0 * math.pi):.4g} rpm about {vec(zone['axis'])}")
    if spinning:
        put("system/topoSetDict", foam_file("dictionary", "topoSetDict", {"actions": Block(sets)}))
        put("constant/MRFProperties", foam_file("dictionary", "MRFProperties", spinning, location="constant"))
        steps.append("runApplication topoSet")
    put("Allrun", _allrun(steps, "simpleFoam", processes, False), executable=True)
    area = float(np.linalg.norm(np.cross(liquid["walls"][:, 1] - liquid["walls"][:, 0],
                                         liquid["walls"][:, 2] - liquid["walls"][:, 0]), axis=1).sum()) / 2.0
    cells = int(liquid["area"] * area / max(liquid["dh"], 1e-9) / cell ** 3 * 0.25) + int(area / cell ** 2) * layers
    return {"regions": ["channel"], "cells": max(cells, 1000), "application": "simpleFoam",
            "patch_notes": [f"walls / inlet / outlet: the channel '{liquid['label']}' ({liquid['fluid']}, "
                            f"{liquid['flow'] * 60000.0:.3g} L/min, Re ≈ {reynolds:.0f}, "
                            f"{'k-ω SST' if turbulent else 'laminar'}); the pressure is kinematic "
                            f"(p / ρ, m²/s²): × {props['rho']:.4g} kg/m³ gives Pa"] + zone_notes,
            "result_notes": ["inlet_p − outlet_p: pressure drop in m²/s² (× density = Pa); "
                             "inlet_phi: volume flow in m³/s"]}


# ── reading results (VTK files of foamToVTK) ──────────────────────────────────
_VTK_TYPES = {"Float32": "f4", "Float64": "f8", "Int8": "i1", "UInt8": "u1", "Int16": "i2",
              "UInt16": "u2", "Int32": "i4", "UInt32": "u4", "Int64": "i8", "UInt64": "u8"}


def _vtk_binary(raw, dtype, header, compressed):
    """Values of one binary data block (its header, then the data, zlib blocks if compressed)."""
    size = np.dtype(header).itemsize
    if not compressed:
        count = int(np.frombuffer(raw[:size], header)[0])
        return np.frombuffer(raw[size:size + count], dtype)
    blocks = int(np.frombuffer(raw[:size], header)[0])
    sizes = np.frombuffer(raw[3 * size:(3 + blocks) * size], header)
    position, parts = (3 + blocks) * size, []
    for length in sizes:
        parts.append(zlib.decompress(raw[position:position + int(length)]))
        position += int(length)
    return np.frombuffer(b"".join(parts), dtype)


def _vtk_base64(text, dtype, header, compressed):
    """Values of a base64 data block: uncompressed one stream; compressed the header and the
    blocks are encoded one after the other."""
    text = b"".join(text.split()) if isinstance(text, bytes) else "".join(text.split()).encode("ascii")
    if not compressed:
        return _vtk_binary(base64.b64decode(text), dtype, header, False)
    size = np.dtype(header).itemsize
    first = 4 * math.ceil(size / 3)
    blocks = int(np.frombuffer(base64.b64decode(text[:first])[:size], header)[0])
    length = 4 * math.ceil((3 + blocks) * size / 3)
    return _vtk_binary(base64.b64decode(text[:length])[:(3 + blocks) * size] + base64.b64decode(text[length:]),
                       dtype, header, True)


def read_vtk_xml(path):
    """A .vtu / .vtp file: {"points" (n, 3), "connectivity", "offsets", "cell" {name: array},
    "point" {name: array}} (ascii, base64 and appended data, zlib-compressed or not)."""
    with open(path, "rb") as handle:
        content = handle.read()
    appended, encoding = None, "base64"
    cut = content.find(b"<AppendedData")
    if cut >= 0:
        tag_end = content.find(b">", cut)
        tag = content[cut:tag_end].decode("ascii", "replace")
        encoding = "raw" if "raw" in tag else "base64"
        start = content.find(b"_", tag_end) + 1
        end = content.rfind(b"</AppendedData>")
        appended = content[start:end if end > start else len(content)]
        content = content[:cut] + b"</VTKFile>"
    root = ElementTree.fromstring(content)
    header = _VTK_TYPES.get(root.get("header_type", "UInt32"), "u4")
    compressed = bool(root.get("compressor"))
    order = "<" if root.get("byte_order", "LittleEndian") == "LittleEndian" else ">"

    def values(node):
        dtype = np.dtype(order + _VTK_TYPES.get(node.get("type", "Float32"), "f4"))
        kind = node.get("format", "ascii")
        if kind == "ascii":
            data = np.array((node.text or "").split(), dtype=float).astype(dtype.newbyteorder("="))
        elif kind == "binary":
            data = _vtk_base64(node.text or "", dtype, order + header, compressed)
        else:
            offset = int(node.get("offset", 0))
            if encoding == "raw":
                data = _vtk_binary(appended[offset:], dtype, order + header, compressed)
            else:
                data = _vtk_base64(appended[offset:], dtype, order + header, compressed)
        components = int(node.get("NumberOfComponents", 1))
        return data.reshape(-1, components) if components > 1 else np.asarray(data)

    piece = root.find(".//Piece")
    if piece is None:
        raise FoamError(f"{os.path.basename(path)} holds no data.")
    out = {"points": np.zeros((0, 3)), "connectivity": np.zeros(0, np.int64),
           "offsets": np.zeros(0, np.int64), "cell": {}, "point": {}}
    points = piece.find("Points/DataArray")
    if points is not None:
        out["points"] = np.asarray(values(points), float).reshape(-1, 3)
    for section in ("Cells", "Polys"):
        for node in piece.findall(f"{section}/DataArray"):
            if node.get("Name") in ("connectivity", "offsets"):
                out[node.get("Name")] = np.asarray(values(node)).astype(np.int64).ravel()
    for key, section in (("cell", "CellData"), ("point", "PointData")):
        for node in piece.findall(f"{section}/DataArray"):
            out[key][node.get("Name")] = np.asarray(values(node), float)
    return out


def read_vtk_legacy(path):
    """A legacy ASCII .vtk file (UNSTRUCTURED_GRID or POLYDATA), as read_vtk_xml returns."""
    with open(path, "r", encoding="ascii", errors="replace") as handle:
        tokens = handle.read().split("\n", 4)
    if len(tokens) < 5 or "ASCII" not in tokens[2].upper():
        raise FoamError(f"{os.path.basename(path)} is a binary legacy VTK file: convert with "
                        "foamToVTK -ascii (or without -legacy).")
    words = tokens[4].split()
    out = {"points": np.zeros((0, 3)), "connectivity": np.zeros(0, np.int64),
           "offsets": np.zeros(0, np.int64), "cell": {}, "point": {}}
    position, target, count = 0, None, 0

    def take(n):
        nonlocal position
        values = np.array(words[position:position + n], float)
        position += n
        return values

    while position < len(words):
        word = words[position].upper()
        position += 1
        if word == "POINTS":
            n = int(words[position])
            position += 2
            out["points"] = take(3 * n).reshape(-1, 3)
        elif word in ("CELLS", "POLYGONS"):
            n, total = int(words[position]), int(words[position + 1])
            position += 2
            if position < len(words) and words[position].upper() == "OFFSETS":      # VTK 5 files
                position += 2
                offsets = take(n).astype(np.int64)
                position += 2
                out["connectivity"] = take(total).astype(np.int64)
                out["offsets"] = offsets[1:]
            else:
                data = take(total).astype(np.int64)
                connectivity, offsets, at, used = [], [], 0, 0
                while at < len(data):
                    size = int(data[at])
                    connectivity.append(data[at + 1:at + 1 + size])
                    at += size + 1
                    used += size
                    offsets.append(used)
                out["connectivity"] = np.concatenate(connectivity) if connectivity else np.zeros(0, np.int64)
                out["offsets"] = np.array(offsets, np.int64)
        elif word == "CELL_TYPES":
            position += 1 + int(words[position])
        elif word in ("CELL_DATA", "POINT_DATA"):
            target, count = ("cell" if word == "CELL_DATA" else "point"), int(words[position])
            position += 1
        elif word == "SCALARS" and target:
            name = words[position]
            position += 2
            components = 1
            if words[position].upper() != "LOOKUP_TABLE":
                components = int(words[position])
                position += 1
            position += 2
            data = take(count * components)
            out[target][name] = data.reshape(-1, components) if components > 1 else data
        elif word == "VECTORS" and target:
            name = words[position]
            position += 2
            out[target][name] = take(3 * count).reshape(-1, 3)
        elif word == "FIELD" and target:
            arrays = int(words[position + 1])
            position += 2
            for _ in range(arrays):
                name, components, tuples = words[position], int(words[position + 1]), int(words[position + 2])
                position += 4
                data = take(components * tuples)
                out[target][name] = data.reshape(-1, components) if components > 1 else data
    return out


def read_vtk(path):
    return read_vtk_legacy(path) if path.lower().endswith(".vtk") else read_vtk_xml(path)


def _centres(data):
    """Centre of every cell / face: the mean of its points."""
    offsets, connectivity = data["offsets"], data["connectivity"]
    if not len(offsets):
        return np.zeros((0, 3))
    starts = np.concatenate([[0], offsets[:-1]])
    sums = np.add.reduceat(data["points"][connectivity], starts, axis=0)
    return sums / np.maximum(offsets - starts, 1)[:, None]


def _face_areas(data):
    """Area vector of every polygon of a surface file."""
    offsets, connectivity, points = data["offsets"], data["connectivity"], data["points"]
    areas = np.zeros((len(offsets), 3))
    start = 0
    for index, end in enumerate(offsets):
        corners = points[connectivity[start:end]]
        if len(corners) >= 3:
            areas[index] = 0.5 * np.cross(corners[1:-1] - corners[0], corners[2:] - corners[0]).sum(0)
        start = int(end)
    return areas


def find_results(folder):
    """The newest VTK output below a case folder: {region: {"internal": path, "patches":
    {name: path}}} and the time it belongs to. A single-region case has the region ""."""
    root = os.path.join(folder, "VTK") if os.path.isdir(os.path.join(folder, "VTK")) else folder
    found = {}
    for directory, _dirs, files in os.walk(root):
        for name in files:
            lower = name.lower()
            if lower in ("internal.vtu", "internal.vtk", "internalmesh.vtk") or \
                    (lower.endswith((".vtu", ".vtk")) and os.path.basename(directory).lower() != "boundary"
                     and "boundary" not in directory.lower().split(os.sep)):
                found.setdefault(directory, []).append(name)
    if not found:
        raise FoamError("No VTK files found: run the case first (its Allrun ends with foamToVTK), "
                        "or choose the folder that holds the VTK folder.")

    def time_of(directory):
        numbers = re.findall(r"(\d+(?:\.\d+)?)", os.path.relpath(directory, root))
        return float(numbers[-1]) if numbers else 0.0

    newest = max(time_of(directory) for directory in found)
    regions = {}
    for directory, names in found.items():
        if time_of(directory) != newest:
            continue
        internal = next((n for n in names if n.lower().startswith("internal")), sorted(names)[0])
        relative = os.path.relpath(directory, root).split(os.sep)
        region = relative[-1] if len(relative) >= 2 else ""
        patches = {}
        boundary = os.path.join(directory, "boundary")
        if os.path.isdir(boundary):
            for name in sorted(os.listdir(boundary)):
                if name.lower().endswith((".vtp", ".vtk")):
                    patches[os.path.splitext(name)[0]] = os.path.join(boundary, name)
        regions[region] = {"internal": os.path.join(directory, internal), "patches": patches}
    return regions, newest


def _case_properties(folder, region):
    """(Cp, ρ or None for a gas) of a region from its thermophysicalProperties, if readable."""
    path = os.path.join(folder, "constant", region, "thermophysicalProperties")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return None, None
    cp = re.search(r"\bCp\s+([-+0-9.eE]+)", text)
    rho = re.search(r"\brho\s+([-+0-9.eE]+)", text)
    return (float(cp.group(1)) if cp else None), (float(rho.group(1)) if rho else None)


def read_results(folder):
    """The fields of a finished case: {"time", "regions": {name: {"centres" (n, 3) m, "T" K,
    "U" m/s, "p" Pa, "solid": bool, "patches": {name: {"area" m², "flow" m³/s out of the region,
    "p" Pa, "T" K, "heat" W or None}}}}, "summary": [lines], "values": {...}}."""
    files, time_value = find_results(folder)
    regions, lines, values = {}, [], {}
    for region, entry in sorted(files.items()):
        data = read_vtk(entry["internal"])
        cell = data["cell"]
        if "T" not in cell and "U" not in cell and "p" not in cell:
            continue
        centres = _centres(data)
        n = len(centres)
        cp, rho_const = _case_properties(folder, region) if region else (None, None)
        item = {"centres": centres, "T": cell.get("T"), "U": cell.get("U"),
                "p": cell.get("p") if "p" in cell else cell.get("p_rgh"),
                "solid": "U" not in cell, "patches": {}, "cells": n}
        title = region or "channel"
        if item["T"] is not None and n:
            values[f"{title}: T max"] = float(np.max(item["T"])) - 273.15
            lines.append(f"{title}: {float(np.min(item['T'])) - 273.15:.1f} … "
                         f"{float(np.max(item['T'])) - 273.15:.1f} °C ({n:,} cells)".replace(",", " "))
        for name, path in entry["patches"].items():
            surface = read_vtk(path)
            areas = _face_areas(surface)
            magnitude = np.linalg.norm(areas, axis=1)
            total = float(magnitude.sum())
            if total <= 0:
                continue
            fields = surface["cell"]
            patch = {"area": total, "flow": None, "p": None, "T": None, "heat": None}
            if "U" in fields:
                patch["flow"] = float(np.einsum("ij,ij->", fields["U"], areas))
            pressure = fields.get("p") if "p" in fields else fields.get("p_rgh")
            if pressure is not None:
                patch["p"] = float((pressure * magnitude).sum() / total)
            if "T" in fields:
                weights = np.abs(np.einsum("ij,ij->i", fields["U"], areas)) if "U" in fields else magnitude
                weights = weights if float(weights.sum()) > 0 else magnitude
                patch["T"] = float((fields["T"] * weights).sum() / weights.sum())
            if "wallHeatFlux" in fields:
                patch["heat"] = float((fields["wallHeatFlux"] * magnitude).sum())
            item["patches"][name] = patch
        inlet, outlet = item["patches"].get("inlet"), item["patches"].get("outlet")
        if inlet and outlet and inlet["flow"] is not None:
            flow = 0.5 * (abs(inlet["flow"]) + abs(outlet["flow"] or inlet["flow"]))
            values[f"{title}: flow"] = flow
            text = f"{title}: {flow * 60000.0:.3g} L/min"
            if inlet["p"] is not None and outlet["p"] is not None:
                drop = inlet["p"] - outlet["p"]
                if not region:                       # simpleFoam: kinematic pressure
                    density = _flow_density(folder)
                    drop *= density
                values[f"{title}: pressure drop"] = drop
                text += f", pressure drop {drop:.4g} Pa"
            if inlet["T"] is not None and outlet["T"] is not None and cp and rho_const:
                heat = rho_const * flow * cp * (outlet["T"] - inlet["T"])
                values[f"{title}: heat"] = heat
                text += f", {outlet['T'] - 273.15:.1f} °C at the outlet, {heat:.4g} W taken up"
            lines.append(text)
        for name, patch in item["patches"].items():
            if patch["heat"] is not None and abs(patch["heat"]) > 1e-6:
                values[f"{title} / {name}: heat"] = patch["heat"]
                lines.append(f"{title} / {name}: {patch['heat']:.4g} W through the wall")
            elif patch["flow"] is not None and name not in ("inlet", "outlet") and abs(patch["flow"]) > 1e-9:
                lines.append(f"{title} / {name}: {patch['flow'] * 3600.0:.3g} m³/h out")
        regions[region] = item
    if not regions:
        raise FoamError("The VTK files hold no temperature, velocity or pressure fields.")
    return {"time": time_value, "regions": regions, "summary": lines, "values": values, "folder": folder}


def _flow_density(folder):
    """Density noted in the README of a flow case (the pressure of simpleFoam is p / ρ)."""
    try:
        with open(os.path.join(folder, "README.txt"), "r", encoding="utf-8") as handle:
            found = re.search(r"× ([0-9.eE+-]+) kg/m³ gives Pa", handle.read())
        return float(found.group(1)) if found else 1000.0
    except OSError:
        return 1000.0


def fields_on_grid(results, centres, owner, names, liquid=None, liquid_names=()):
    """The OpenFOAM fields at the cells of SimpleCAD's grid (nearest cell of the matching
    region): {"T" °C, "U" (…, 3) m/s, "p" Pa}. `centres`: cell centres per axis in m; `owner`:
    body index per cell (−1 fluid); `names`: region name of every body (None = unknown);
    `liquid`: liquid region number per cell (0 = none) with `liquid_names` for 1, 2, …"""
    from scipy.spatial import cKDTree
    shape = owner.shape
    grid = np.stack(np.meshgrid(*centres, indexing="ij"), axis=-1).reshape(-1, 3)
    owner_flat = owner.ravel()
    liquid_flat = np.zeros(len(owner_flat), np.int64) if liquid is None else np.asarray(liquid).ravel()
    T = np.full(len(grid), np.nan)
    U = np.zeros((len(grid), 3))
    p = np.zeros(len(grid))
    regions = results["regions"]
    fluid_names = [name for name, item in regions.items() if not item["solid"]]
    main = "air" if "air" in regions else (fluid_names[0] if fluid_names else None)

    def fill(cells, region):
        item = regions.get(region)
        if item is None or not len(cells) or not item["cells"]:
            return False
        _distance, nearest = cKDTree(item["centres"]).query(grid[cells])
        if item["T"] is not None:
            T[cells] = item["T"][nearest] - 273.15
        if item["U"] is not None:
            U[cells] = item["U"][nearest]
        if item["p"] is not None:
            p[cells] = item["p"][nearest]
        return True

    for index, name in enumerate(names):
        fill(np.flatnonzero(owner_flat == index), name)
    for number, name in enumerate(liquid_names, start=1):
        fill(np.flatnonzero((owner_flat < 0) & (liquid_flat == number)), name)
    rest = np.flatnonzero((owner_flat < 0) & ~np.isfinite(T))
    if main is not None:
        fill(rest, main)
    known = np.isfinite(T)
    if not known.any():
        raise FoamError("The result holds no temperatures (a flow case): its pressure drop and "
                        "flow are in the summary.")
    if not known.all():                   # parts the case does not hold: the nearest known cell
        _distance, nearest = cKDTree(grid[known]).query(grid[~known])
        T[~known] = T[known][nearest]
    if main is not None and regions[main]["p"] is not None:
        p -= float(np.median(regions[main]["p"]))
    return {"T": T.reshape(shape), "U": U.reshape(shape + (3,)), "p": p.reshape(shape)}


def grid_fields(results, model):
    """The function simplecad_simulation.show_fields takes: the OpenFOAM fields of `results` on
    the grid of the study (`model`: collect() of the study, for the names of its regions)."""
    solid_names = {solid["label"]: solid["name"] for solid in model["solids"]}
    liquid_regions = {liquid["label"]: liquid["name"] for liquid in model["liquids"]}

    def fields(centres, owner, names, liquid, liquid_names):
        if "" in results["regions"]:
            raise FoamError("A flow case has no temperatures to show; its pressure drop and flow "
                            "are in the summary.")
        given = fields_on_grid(results, centres, owner, [solid_names.get(name) for name in names],
                               liquid, [liquid_regions.get(name) for name in liquid_names])
        return {"T": given["T"], "U": given["U"], "p": given["p"]}
    return fields


def add_curve_point(item, flow_m3s, pressure_pa, fan=False):
    """Write an operating point of an OpenFOAM run of a fan or pump (a case with a rotating
    zone) back as a point of its curve: "curve" [[m³/h, Pa], …] of a fan's flow settings, or
    "pump_curve" [[L/min, kPa], …] of a coolant channel. A point at the same flow replaces the
    older one. Returns the curve."""
    key = "curve" if fan else "pump_curve"
    point = [round(flow_m3s * 3600.0, 6), round(pressure_pa, 6)] if fan else \
        [round(flow_m3s * 60000.0, 6), round(pressure_pa / 1000.0, 6)]
    curve = [list(p) for p in item.get(key) or [] if abs(p[0] - point[0]) > 1e-6 * max(abs(point[0]), 1.0)]
    curve.append(point)
    item[key] = sorted(curve)
    return item[key]
