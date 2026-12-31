"""Fasteners (Phase 7c): the Fastener tool's parts and placement, the joint check, fasteners
following their part into an assembly, and bolts made from screws in a Structural study.

Run from the repository folder:   python -m unittest tests.test_fasteners
"""
import itertools
import math
import os
import sys
import types
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
try:
    import qt_modern_style  # noqa: F401  (styling only)
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "not installed"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import manifold3d  # noqa: E402
import numpy as np  # noqa: E402
import SimpleCAD as cad  # noqa: E402
import simplecad_simulation as sim  # noqa: E402
import simplecad_structural as structural  # noqa: E402


def block(name, size, z0, hole_d, hole_from=None, material="Aluminium", chamfer=0.0, sink=None, bore=None):
    """A block (x, y, z) standing on z0 with a hole along Z through its centre (from
    `hole_from` upwards: a blind hole), as a project object with face records. `chamfer`: of both
    ends of the hole, `sink`: diameter of a 90° countersink at the top, `bore`: (diameter, height
    of the floor) of a counterbore there."""
    body = manifold3d.Manifold.cube(list(size)).translate([-size[0] / 2, -size[1] / 2, z0])
    low = z0 - 1 if hole_from is None else hole_from
    body = body - manifold3d.Manifold.cylinder(z0 + size[2] + 1 - low, hole_d / 2, hole_d / 2, 48) \
        .translate([0, 0, low])
    top, r, cone = z0 + size[2], hole_d / 2, manifold3d.Manifold.cylinder
    up = chamfer if sink is None else sink / 2 - r
    if up:
        body = body - cone(up + 1e-4, r, r + up, 48).translate([0, 0, top - up])
    if chamfer and hole_from is None:
        body = body - cone(chamfer + 1e-4, r + chamfer, r, 48).translate([0, 0, z0 - 1e-4])
    if bore:
        body = body - cone(top + 1 - bore[1], bore[0] / 2, bore[0] / 2, 48).translate([0, 0, bore[1]])
    mesh = body.to_mesh()
    V = np.asarray(mesh.vert_properties, float)[:, :3].tolist()
    T = [tuple(int(i) for i in t) for t in np.asarray(mesh.tri_verts)]
    return {"type": "imported", "name": name, "visible": True, "solid": (V, T), "triangles": T,
            "mesh_vertices": V, "faces": sim.segment_faces(V, T), "material": material,
            "position": [0, 0, 0], "rotation": [0, 0, 0], "parent": None}


def hole_face(entry, radius):
    for index, face in enumerate(entry["faces"]):
        fitted = None if face.get("planar") else cad._fit_curved_surface(entry, index)
        if fitted is not None and fitted[0] == "cylinder" and abs(fitted[5] - radius) < 0.05:
            return index
    raise KeyError(radius)


def tapped_joint(blind=True):
    """A steel base with an M6 threaded hole (15 mm deep when blind) and a 10 mm aluminium
    plate with a clearance hole on top: (objects, fit of the hole)."""
    base = block("Base", (40, 40, 20), 0, 6.0, hole_from=5 if blind else None, material="Steel")
    plate = block("Plate", (40, 40, 10), 20, 6.6)
    thread = {"type": "feature", "name": "thread", "parent": base, "visible": True,
              "feat": {"type": "thread", "kind": "internal", "nominal": 6.0, "pitch": 1.0,
                       "standard": "ISO", "axis": [0, 0, 1], "point": [0, 0, 20], "radius": 3.0}}
    objects = [base, plate, thread]
    return objects, cad.fastener_fit(cad.fastener_hole(base, hole_face(base, 3.0), objects), objects)


def place(objects, plan, host):
    """The parts of a plan as project objects (what the Fastener tool does)."""
    made = []
    for index, (part, origin, axis) in enumerate(plan["parts"]):
        data = cad.fastener_data(part)
        V, T = cad.fastener_mesh(part)
        position, rotation = cad.fastener_placement(origin, axis)
        world = (np.asarray(V) @ cad._import_rotation_matrix(rotation).T + position).tolist()
        data["host"] = host
        if index == 0:
            data["joint"] = plan["joint"]
        made.append({"type": "imported", "name": data["label"], "visible": True, "solid": (world, T),
                     "triangles": T, "mesh_vertices": V, "faces": cad._mesh_face_records([], T),
                     "material": "Steel", "position": position, "rotation": rotation,
                     "parent": None, "fastener": data})
    objects.extend(made)
    return made


class Parts(unittest.TestCase):
    def test_solids(self):
        for kind in cad.FASTENER_KINDS:
            for size in (2.0, 3.0, 6.0, 10.0, 24.0):
                if kind == "insert" and size > 10:
                    with self.assertRaises(ValueError):
                        cad.fastener_data({"kind": kind, "size": size})
                    continue
                p = cad.fastener_parameters({"kind": kind, "size": size, "length": 4 * size})
                V, T = cad.fastener_mesh(p)
                solid = manifold3d.Manifold(manifold3d.Mesh(np.asarray(V, np.float32),
                                                            np.asarray(T, np.uint32)))
                self.assertEqual(solid.status(), manifold3d.Error.NoError, (kind, size))
                self.assertGreater(solid.volume(), 0.0)

    def test_screw_dimensions(self):
        data = cad.fastener_data({"kind": "cap", "size": 8, "length": 40, "grade": "10.9"})
        self.assertEqual(data["name"], "ISO 4762 M8×40 - 10.9")
        self.assertAlmostEqual(data["As"], 36.6, delta=0.05)              # ISO 898-1
        self.assertAlmostEqual(data["thread_length"], 28.0)               # b = 2 d + 12
        V = np.asarray(cad.fastener_mesh(data)[0])
        self.assertAlmostEqual(V[:, 2].min(), -40.0, places=6)            # length below the head
        self.assertAlmostEqual(V[:, 2].max(), 8.0, places=6)              # head height = d
        self.assertAlmostEqual(np.hypot(V[:, 0], V[:, 1]).max(), 6.5, places=6)     # head Ø 13
        end = V[np.isclose(V[:, 2], -12.0, atol=1e-6)]                    # where the thread ends
        np.testing.assert_allclose(np.hypot(end[:, 0], end[:, 1]), 4.0, atol=1e-6)
        threaded = V[(V[:, 2] < -15.0) & (V[:, 2] > -38.0)]
        radius = np.hypot(threaded[:, 0], threaded[:, 1])
        self.assertAlmostEqual(radius.max(), 4.0, places=6)               # crests on d
        self.assertAlmostEqual(radius.min(), 4.0 - 0.613435 * 1.25, places=4)   # roots: d − 2·0.6134 P
        fine = cad.fastener_data({"kind": "hex", "size": 8, "pitch": 1.0, "length": 20})
        self.assertEqual(fine["name"], "ISO 4017 M8×1×20 - 8.8")
        self.assertAlmostEqual(fine["thread_length"], 20.0)               # threaded to the head

    def test_thread_follows_the_pitch(self):
        """Along one line of the shank the thread repeats with the pitch (a right-hand helix)."""
        V = np.asarray(cad.fastener_mesh({"kind": "hex", "size": 10, "length": 40})[0])
        line = V[(np.abs(V[:, 1]) < 1e-9) & (V[:, 0] > 0) & (V[:, 2] < -5) & (V[:, 2] > -35)]
        crest = np.sort(line[np.isclose(line[:, 0], 5.0, atol=1e-6)][:, 2])
        # each turn has a crest flat P / 8 wide: its two corners, then the next turn one pitch on
        np.testing.assert_allclose(crest[1::2] - crest[0::2], 1.5 / 8.0, atol=1e-6)
        np.testing.assert_allclose(np.diff(crest[0::2]), 1.5, atol=1e-6)
        self.assertGreater(len(crest), 20)


class Placement(unittest.TestCase):
    def test_screw_fits_the_threaded_hole(self):
        objects, fit = tapped_joint()
        self.assertTrue(fit["threaded"])
        self.assertEqual((fit["size"], fit["pitch"]), (6.0, 1.0))
        self.assertFalse(fit["through"])
        self.assertAlmostEqual(fit["depth"], 15.0, places=6)
        self.assertAlmostEqual(fit["clamped"], 10.0, places=6)
        self.assertEqual(fit["clamped_material"], "Aluminium")
        np.testing.assert_allclose(fit["start"], [0, 0, 20], atol=1e-9)
        np.testing.assert_allclose(fit["axis"], [0, 0, 1], atol=1e-12)
        plan = cad.fastener_plan({"kind": "cap", "size": 6, "pitch": 1.0}, fit, washer=True)
        # clamped 10 + washer 1.6 + 1 × d in steel = 17.6 → the next standard length
        self.assertEqual(plan["length"], 20.0)
        self.assertAlmostEqual(plan["longest"], 10 + 1.6 + 15 - 0.5, places=6)
        (screw, seat, axis), (washer, under, _axis) = plan["parts"]
        np.testing.assert_allclose(seat, [0, 0, 31.6], atol=1e-9)
        np.testing.assert_allclose(under, [0, 0, 30.0], atol=1e-9)
        self.assertEqual(washer["kind"], "washer")
        joint = plan["joint"]
        self.assertEqual((joint["thread"], joint["thread_material"], joint["clamped_material"]),
                         ("tapped", "Steel", "Aluminium"))
        self.assertAlmostEqual(joint["clamped"], 10.0)
        self.assertEqual(joint["host"], "Base")
        # a screw of another size or too long is reported
        notes = cad.fastener_plan({"kind": "cap", "size": 5, "length": 40}, fit)["notes"]
        self.assertTrue(any("made for M6" in note for note in notes))
        self.assertTrue(any("too long" in note for note in notes))

    def test_through_bolt_with_nut(self):
        lower, upper = block("A", (40, 40, 8), 0, 9.0), block("B", (40, 40, 12), 8, 9.0)
        objects = [lower, upper]
        fit = cad.fastener_fit(cad.fastener_hole(upper, hole_face(upper, 4.5), objects), objects,
                               view_dir=(0, 0, 1))
        self.assertTrue(fit["through"] and not fit["threaded"])
        self.assertEqual(fit["size"], 8.0)                   # Ø 9 is the clearance hole of M8
        plan = cad.fastener_plan({"kind": "hex", "size": 8}, fit["flipped"], washer=True, nut=True)
        kinds = [part["kind"] for part, _o, _a in plan["parts"]]
        self.assertEqual(kinds, ["hex", "washer", "washer", "nut"])
        # grip 20 + two washers 3.2 + nut 6.8 + two pitches 2.5 = 32.5 → 35
        self.assertEqual(plan["length"], 35.0)
        np.testing.assert_allclose(plan["parts"][0][1], [0, 0, 21.6], atol=1e-9)    # head on top
        np.testing.assert_allclose(plan["parts"][3][1], [0, 0, -1.6], atol=1e-9)    # nut below
        np.testing.assert_allclose(plan["parts"][3][2], [0, 0, -1], atol=1e-12)
        self.assertEqual(plan["joint"]["thread"], "nut")
        self.assertAlmostEqual(plan["joint"]["clamped"], 20.0)

    def heights(self, objects, host, kind="cap", washer=False, size=6.0):
        """of the parts of a joint with a nut, its head up, and the clamped thickness"""
        fit = cad.fastener_fit(cad.fastener_hole(host, hole_face(host, 3.3), objects), objects, np.array([0, 0, 1.0]))
        fit = fit if fit["axis"][2] > 0 else fit["flipped"]
        plan = cad.fastener_plan({"kind": kind, "size": size}, fit, washer=washer, nut=True)
        return [round(float(origin[2]), 2) for _p, origin, _a in plan["parts"]], round(plan["joint"]["clamped"], 2)

    def test_chamfered_hole(self):
        """head and nut lie on the surface, not at the bottom of the chamfers"""
        for chamfer in (0.0, 0.3, 0.5, 1.0, 1.5):
            for kind in ("cap", "hex", "countersunk"):
                with self.subTest(chamfer=chamfer, kind=kind):
                    plate = block("Plate", (60, 40, 10), 0, 6.6, chamfer=chamfer)
                    self.assertEqual(self.heights([plate], plate, kind), ([10.0, 0.0], 10.0))
            plate = block("Plate", (60, 40, 10), 0, 6.6, chamfer=chamfer)
            self.assertEqual(self.heights([plate], plate, washer=True), ([11.6, 10.0, 0.0, -1.6], 10.0))

    def test_countersunk_hole(self):
        """the head lies flush, or lower when the countersink is wider than the head"""
        for sink, seat in ((12.0, 10.0), (13.44, 10.0), (16.0, 8.72)):
            with self.subTest(sink=sink):
                plate = block("Plate", (60, 40, 10), 0, 6.6, sink=sink)
                (head, nut), clamped = self.heights([plate], plate, "countersunk")
                self.assertAlmostEqual(head, seat, delta=0.03)
                self.assertAlmostEqual(clamped, seat, delta=0.03)
                self.assertEqual(nut, 0.0)

    def test_stack_in_any_order(self):
        """plates count from the hole outwards, however they were made and with chamfers between them"""
        for chamfer in (0.0, 0.5, 1.0, 1.5):
            plates = [block(name, (60, 40, high - low), low, 6.6, chamfer=chamfer)
                      for name, low, high in (("A", 0, 10), ("B", 10, 16), ("C", 16, 20), ("D", 20, 25))]
            for objects in itertools.permutations(plates):
                for host in plates:
                    with self.subTest(chamfer=chamfer, order="".join(o["name"] for o in objects), host=host["name"]):
                        self.assertEqual(self.heights(list(objects), host), ([25.0, 0.0], 25.0))

    def test_gap_ends_the_stack(self):
        plates = [block("A", (60, 40, 10), 0, 6.6), block("B", (60, 40, 5), 12, 6.6)]
        self.assertEqual(self.heights(plates, plates[0]), ([10.0, 0.0], 10.0))

    def test_counterbore(self):
        """the head goes in when it fits, in the clicked part and in one on top of it"""
        own = block("Plate", (60, 40, 10), 0, 6.6, bore=(11, 4))
        self.assertEqual(self.heights([own], own), ([4.0, 0.0], 4.0))
        base, top = block("Base", (60, 40, 10), 0, 6.6), block("Top", (60, 40, 10), 10, 6.6, bore=(11, 14))
        self.assertEqual(self.heights([base, top], base), ([14.0, 0.0], 14.0))
        narrow = block("Plate", (60, 40, 10), 0, 6.6, bore=(9, 4))
        self.assertEqual(self.heights([narrow], narrow), ([10.0, 0.0], 10.0))

    def test_washer_wider_than_the_counterbore(self):
        """stays on the surface"""
        base, top = block("Base", (60, 40, 10), 0, 6.6), block("Top", (60, 40, 10), 10, 6.6, bore=(11, 14))
        self.assertEqual(self.heights([base, top], base, washer=True), ([21.6, 20.0, 0.0, -1.6], 20.0))

    def test_insert_in_its_own_hole(self):
        """a lid on top does not lift it"""
        base, lid = block("Base", (60, 40, 10), 0, 4.0), block("Lid", (60, 40, 3), 10, 4.0)
        fit = cad.fastener_fit(cad.fastener_hole(base, hole_face(base, 2.0), [base, lid]), [base, lid])
        (part, origin, _axis), = cad.fastener_plan({"kind": "insert", "size": 3}, fit)["parts"]
        self.assertEqual((part["kind"], round(float(origin[2]), 3)), ("insert", 10.0))

    def test_countersunk_length(self):
        """the head counts once: through the nut, and not into the floor of a blind hole"""
        plate = block("Plate", (60, 40, 12), 0, 6.6, sink=13.44)
        fit = cad.fastener_fit(cad.fastener_hole(plate, hole_face(plate, 3.3), [plate]), [plate], np.array([0, 0, 1.0]))
        fit = fit if fit["axis"][2] > 0 else fit["flipped"]
        plan = cad.fastener_plan({"kind": "countersunk", "size": 6}, fit, nut=True)
        self.assertEqual(plan["length"], 20.0)               # (12 of plate, 5.2 of nut, 2 threads)
        for length, short in ((20, False), (18, False), (17, True)):
            notes = cad.fastener_plan({"kind": "countersunk", "size": 6, "length": length}, fit, nut=True)["notes"]
            self.assertEqual(any("too short for the nut" in note for note in notes), short, length)
        base = block("Base", (40, 40, 20), 0, 6.0, hole_from=11, material="Steel")
        sheet = block("Sheet", (40, 40, 4), 20, 6.6, sink=13.44)
        thread = {"type": "feature", "name": "thread", "parent": base, "visible": True,
                  "feat": {"type": "thread", "kind": "internal", "nominal": 6.0, "pitch": 1.0,
                           "standard": "ISO", "axis": [0, 0, 1], "point": [0, 0, 20], "radius": 3.0}}
        objects = [base, sheet, thread]
        fit = cad.fastener_fit(cad.fastener_hole(base, hole_face(base, 3.0), objects), objects)
        plan = cad.fastener_plan({"kind": "countersunk", "size": 6}, fit)
        self.assertEqual(plan["length"], 10.0)               # (4 of sheet, 6 in the steel)
        self.assertAlmostEqual(plan["longest"], 4 + 9 - 0.5, delta=0.05)

    def test_countersunk_head_in_the_thread(self):
        """tapped hole without a countersink: the head takes thread away, which the length makes up for"""
        for size, sheet_h, length, engaged in ((6, 0.0, 10.0, 6.28), (8, 0.0, 16.0, 11.04), (6, 1.5, 10.0, 6.28)):
            with self.subTest(size=size, sheet=sheet_h):
                radius = size / 2
                base = block("Base", (40, 40, 30), 0, size, hole_from=4, material="Steel")
                thread = {"type": "feature", "name": "thread", "parent": base, "visible": True,
                          "feat": {"type": "thread", "kind": "internal", "nominal": float(size),
                                   "pitch": cad.fastener_coarse_pitch(size), "standard": "ISO",
                                   "axis": [0, 0, 1], "point": [0, 0, 30], "radius": radius}}
                objects = [base, thread]
                if sheet_h:
                    objects.append(block("Sheet", (40, 40, sheet_h), 30, size + 0.6))
                fit = cad.fastener_fit(cad.fastener_hole(base, hole_face(base, radius), objects), objects)
                plan = cad.fastener_plan({"kind": "countersunk", "size": size, "length": length}, fit)
                self.assertEqual(plan["length"], length)
                self.assertAlmostEqual(plan["joint"]["engagement"], engaged, 2)
                self.assertFalse([note for note in plan["notes"] if "engage" in note])
                short = cad.fastener_plan({"kind": "countersunk", "size": size, "length": size + 1.0}, fit)
                self.assertTrue([note for note in short["notes"] if "engage" in note])

    def test_bodies_far_away_cost_nothing(self):
        """they are not cut, and meshes that have gone are not kept"""
        plate = block("Plate", (60, 40, 10), 0, 6.6)
        far = [block(f"Far {k}", (10, 10, 10), 0, 4.0) for k in range(5)]
        for k, entry in enumerate(far):
            entry["solid"] = ((np.asarray(entry["solid"][0]) + [100.0 + 20 * k, 0, 0]).tolist(), entry["solid"][1])
        objects = [plate, *far]
        self.assertEqual(self.heights(objects, plate), ([10.0, 0.0], 10.0))
        self.assertEqual([len(cad.mesh_near_axis(o, np.zeros(3), np.array([0, 0, 1.0]), 25.0)) > 0 for o in objects],
                         [True] + 5 * [False])
        for _ in range(3):                                   # (as when a part is moved again and again)
            plate["solid"] = (list(plate["solid"][0]), plate["solid"][1])
            self.heights([plate], plate)
        self.assertEqual(len(cad._MESH_ARRAYS), 1)

    def test_shank_keeps_its_radius(self):
        """up to the head, and the grooves of an insert have upright sides"""
        def radius(body, z):
            return max(np.hypot(*np.asarray(p).T).max() for p in body.slice(z).to_polygons())
        def solid(**p):
            V, T = cad.fastener_mesh(cad.fastener_parameters(p))
            return manifold3d.Manifold(manifold3d.Mesh64(np.asarray(V, float), np.asarray(T).astype(np.uint64)))
        for kind in ("cap", "hex", "countersunk"):
            for size, length in ((3, 40), (6, 16), (6, 30), (12, 100)):
                with self.subTest(kind=kind, size=size, length=length):
                    body = solid(kind=kind, size=size, length=length)
                    top = 0.62 * size + 0.01 if kind == "countersunk" else 0.01
                    self.assertAlmostEqual(max(radius(body, z) for z in np.linspace(-length + 0.1, -top, 12)),
                                           size / 2, 3)
        data = cad.fastener_data({"kind": "insert", "size": 4})
        body, height = solid(kind="insert", size=4), data["insert_length"]
        for part, groove in ((0.39, 0), (0.41, 1), (0.49, 1), (0.51, 0), (0.74, 0), (0.76, 1)):
            self.assertAlmostEqual(radius(body, -part * height), (0.5 - 0.12 * groove) * data["outside"], 3)

    def test_wall_beside_the_hole(self):
        """it does not lift the head"""
        plate = block("Plate", (60, 40, 10), 0, 6.6, chamfer=0.5)
        V, T = plate["solid"]
        body = manifold3d.Manifold(manifold3d.Mesh(np.asarray(V, np.float32), np.asarray(T, np.uint32)))
        mesh = (body + manifold3d.Manifold.cube([10, 40, 40]).translate([4.5, -20, 0])).to_mesh()
        V = np.asarray(mesh.vert_properties, float)[:, :3].tolist()
        T = [tuple(int(i) for i in t) for t in np.asarray(mesh.tri_verts)]
        plate.update(solid=(V, T), triangles=T, mesh_vertices=V, faces=sim.segment_faces(V, T))
        self.assertEqual(self.heights([plate], plate), ([10.0, 0.0], 10.0))

    def test_placement_frame(self):
        position, rotation = cad.fastener_placement([1.0, 2.0, 3.0], [1.0, 0.0, 0.0])
        origin, axis = cad.fastener_frame({"position": position, "rotation": rotation})
        np.testing.assert_allclose(origin, [1, 2, 3])
        np.testing.assert_allclose(axis, [1, 0, 0], atol=1e-12)

    def test_follows_its_part_into_the_assembly(self):
        objects, fit = tapped_joint()
        screw, washer = place(objects, cad.fastener_plan({"kind": "cap"}, fit, washer=True), "Base")
        assembly = cad.assembly_new()
        for name in (screw["name"], washer["name"], "Plate", "Base"):
            cad.assembly_add_project_components(
                assembly, next(o for o in objects if o["name"] == name), objects)
        self.assertEqual(cad.assembly_place_fasteners(assembly, objects), [screw["name"], washer["name"]])
        self.assertEqual(len(assembly["constraints"]), 2)
        host = cad.assembly_component(assembly, "Base")
        host["position"], host["rotation"] = [100.0, 5.0, 0.0], [90.0, 0.0, 0.0]
        cad.assembly_solve(assembly)
        part = cad.assembly_component(assembly, screw["name"])
        _data, _joint, seat, axis = cad.assembly_fastener(part, objects)
        np.testing.assert_allclose(seat, cad.assembly_world_point(host, [0, 0, 31.6]), atol=1e-6)
        np.testing.assert_allclose(axis, cad.assembly_world_direction(host, [0, 0, 1]), atol=1e-9)
        self.assertEqual(cad.assembly_place_fasteners(assembly, objects), [])      # only once


class JointCheck(unittest.TestCase):
    SCREW = {"kind": "cap", "size": 8, "length": 40, "grade": "8.8"}

    def check(self, **settings):
        base = {"mode": "torque", "torque_nm": 20.0, "k_factor": 0.2, "scatter": 0.25,
                "thread": "tapped", "clamped": 20.0, "clamped_material": "Steel",
                "engagement": 12.0, "thread_material": "Steel"}
        return cad.joint_check(self.SCREW, dict(base, **settings))

    def test_preload_from_torque(self):
        result = self.check()
        self.assertAlmostEqual(result["preload"], 20000.0 / (0.2 * 8.0), places=6)       # T / (K d)
        self.assertAlmostEqual(result["preload_max"], 1.25 * 12500.0, places=6)
        back = self.check(mode="preload", preload_n=12500.0)
        self.assertAlmostEqual(back["torque"], 20.0, places=9)
        share = self.check(mode="share", share=0.6)
        self.assertAlmostEqual(share["preload"], 0.6 * 580.0 * share["data"]["As"], places=6)

    def test_strength_by_hand(self):
        result = self.check()
        As, d, P = math.pi / 4 * (8 - 0.9382 * 1.25) ** 2, 8.0, 1.25
        d2 = d - 0.649519 * P
        mu = (0.2 * d - 0.159 * P) / (0.577 * d2 + 0.5 * (13.0 + 9.0) / 2)
        self.assertAlmostEqual(result["friction"], mu, places=9)
        twist = 4 * (0.159 * P + 0.577 * d2 * mu) / math.sqrt(4 * As / math.pi)
        stress = 15625.0 / As * math.sqrt(1 + 3 * twist ** 2)
        self.assertAlmostEqual(result["tightening_stress"] / stress, 1.0, delta=1e-9)
        self.assertAlmostEqual(result["tightening_safety"], 640.0 / stress, places=9)
        # the torque at which 90 % of the yield strength is reached
        self.assertAlmostEqual(result["torque_max"],
                               0.2 * d * 0.9 * 640.0 * As / math.sqrt(1 + 3 * twist ** 2) / 1000.0, places=9)

    def test_member_stiffness_matches_the_textbook(self):
        # Shigley, eq. 8-22 (two equal 30° cones, washer face 1.5 d):
        # km = 0.5774 π E d / (2 ln(5 (0.5774 l + 0.5 d) / (0.5774 l + 2.5 d)))
        E, d = 207000.0, 10.0
        for l in (5.0, 20.0, 50.0):
            ours = cad._joint_frustum(E, l / 2, 1.5 * d, d, math.tan(math.radians(30.0))) / 2
            book = 0.5774 * math.pi * E * d / (2 * math.log(5 * (0.5774 * l + 0.5 * d) /
                                                            (0.5774 * l + 2.5 * d)))
            self.assertAlmostEqual(ours / book, 1.0, delta=2e-4)

    def test_load_sharing_and_opening(self):
        quiet = self.check()
        loaded = self.check(axial_n=5000.0, shear_n=500.0)
        phi = loaded["load_factor"]
        self.assertAlmostEqual(phi, loaded["k_screw"] / (loaded["k_screw"] + loaded["k_parts"]))
        self.assertTrue(0.03 < phi < 0.3, phi)               # stiff steel parts carry most of it
        self.assertAlmostEqual(loaded["screw_force_max"], quiet["screw_force_max"] + phi * 5000.0, places=6)
        self.assertAlmostEqual(loaded["clamp_min"], quiet["clamp_min"] - (1 - phi) * 5000.0, places=6)
        self.assertAlmostEqual(loaded["opening_load"], quiet["clamp_min"] / (1 - phi), places=6)
        self.assertAlmostEqual(loaded["slip_safety"], loaded["clamp_min"] * 0.15 / 500.0, places=9)
        opened = self.check(axial_n=quiet["opening_load"] + 100.0)
        self.assertTrue(any("joint opens" in text for text in opened["warnings"]))

    def test_thread_stripping(self):
        steel = self.check()
        As = steel["data"]["As"]
        self.assertAlmostEqual(steel["strip_force"], 215.0 * 0.875 * math.pi * 8.0 * 12.0, places=6)
        self.assertAlmostEqual(steel["engagement_needed"], 800.0 * As / (215.0 * 0.875 * math.pi * 8.0), places=9)
        self.assertTrue(0.6 < steel["engagement_needed"] / 8.0 < 1.0)        # about 0.8 d in steel
        printed = self.check(thread_material="PLA (printed)")
        self.assertLess(printed["strip_safety"], 1.0)
        self.assertTrue(any("strips" in text for text in printed["warnings"]))
        short = self.check(thread_material="ABS", mode="preload", preload_n=1500.0, engagement=10.0)
        self.assertTrue(any("heat-set insert" in text for text in short["warnings"]))
        nut = self.check(thread="nut")
        self.assertGreaterEqual(nut["strip_safety"], 1.0)

    def test_temperature(self):
        result = self.check(clamped_material="Aluminium", hot_c=80.0, cold_c=-20.0)
        k = result["k_screw"] * result["k_parts"] / (result["k_screw"] + result["k_parts"])
        per_k = (23.5 - 11.5) * 1e-6 * 20.0 * k
        self.assertAlmostEqual(result["thermal_per_k"], per_k, places=9)
        cold, hot = result["thermal"]
        self.assertAlmostEqual(hot["change"], 60.0 * per_k, places=6)        # tighter when hot
        self.assertAlmostEqual(cold["change"], -40.0 * per_k, places=6)
        same = self.check(clamped_material="Steel", hot_c=80.0)
        self.assertAlmostEqual(same["thermal_per_k"], 0.0, places=9)
        # a plastic part clamped by a steel screw comes loose in the cold
        plastic = self.check(clamped_material="ABS", mode="preload", preload_n=1500.0, cold_c=-30.0)
        self.assertTrue(any("comes loose" in text for text in plastic["warnings"]), plastic["warnings"])

    def test_report(self):
        html = cad.joint_report_html([("Screw 1", self.check(axial_n=1000.0))])
        self.assertIn("Screw 1", html)
        self.assertIn("ISO 4762 M8×40 - 8.8", html)
        self.assertIn("Tightening torque 20 N·m", html)


@unittest.skipIf(structural.missing_packages(), "gmsh is not installed")
class StructuralBolts(unittest.TestCase):
    def test_bolt_from_a_screw(self):
        objects, fit = tapped_joint(blind=False)
        (screw,) = place(objects, cad.fastener_plan({"kind": "cap"}, fit), "Base")
        assembly = cad.assembly_new()
        for name in ("Base", "Plate", screw["name"]):
            cad.assembly_add_project_components(
                assembly, next(o for o in objects if o["name"] == name), objects)
        study = sim.study_new()
        for item in assembly["components"]:
            study["components"].append({
                "name": item["name"], "visible": True, "kind": "project", "position": [0.0, 0.0, 0.0],
                "rotation": list(item["rotation"]), "pivot": list(item["pivot"]),
                "bodies": [sim.thermal_body_from_assembly(b, b.get("material")) for b in item["bodies"]],
                "source_name": item["source_name"]})
        study["settings"].update(mode="structural", struct_mesh_mm=8.0)
        added, hidden, messages = sim.study_bolts_from_screws(study, objects)
        self.assertEqual((len(added), hidden, messages), (1, [screw["name"]], []))
        bolt = added[0]
        preload = cad.joint_check(screw["fastener"], screw["fastener"]["joint"])["preload"]
        self.assertEqual((bolt["bolt_size"], bolt["bolt_grade"], bolt["preload_auto"]), ("M6", "8.8", False))
        self.assertAlmostEqual(bolt["preload_n"], preload)
        self.assertEqual(sorted(ref["component"] for ref in bolt["faces"]), ["Base", "Plate"])
        self.assertEqual(sim.study_bolts_from_screws(study, objects), ([], [], []))    # only once
        body = study["components"][0]["bodies"][0]
        V, T = np.asarray(body["vertices"]), np.asarray(body["triangles"])
        bottom = next(i for i, f in enumerate(body["faces"]) if f.get("planar") and
                      np.abs(V[T[np.asarray(f["tris"])]][:, :, 2]).max() < 1e-6)
        fixed = sim.condition_new("support_fixed", "Fix")
        fixed["faces"] = [{"component": "Base", "body": 0, "face": bottom}]
        study["conditions"].append(fixed)
        result = sim.solve_study(study)
        self.assertEqual(len(result["bolts"]), 1)                      # the screw itself is not meshed
        self.assertAlmostEqual(result["bolts"][0]["force"] / preload, 1.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
