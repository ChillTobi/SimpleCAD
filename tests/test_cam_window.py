"""CAM window (simplecad_cam.py): library, job data, calculation, lines of the view, export and the
window itself. Expected numbers are worked out by hand from the plate below, not taken from the add-on.

The window runs offscreen, without OpenGL: clicks into the 3-D view are given as the line of sight."""
import copy
import json
import math
import os
import re
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    import qt_modern_style  # noqa: F401  (styling only)
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "stub"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import manifold3d as m3  # noqa: E402
import numpy as np  # noqa: E402
import SimpleCAD as cad  # noqa: E402
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt5.QtGui import QKeyEvent, QTextCursor, QWheelEvent  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import (QApplication, QFileDialog, QLineEdit, QMenu, QMessageBox, QPushButton,  # noqa: E402
                             QToolButton)

cam = cad.load_addon("simplecad_cam")
import simplecad_cam_gcode as gcode  # noqa: E402
import simplecad_cam_paths as paths  # noqa: E402

LIBRARY_FOLDER = tempfile.TemporaryDirectory()      # never the user's library
cam.library_path = lambda: os.path.join(LIBRARY_FOLDER.name, "cam_library.json")
cam.load_library()

MILLING_TOOLS = [tool for tool in cam.default_tools() if tool["kind"] != "laser"]
HOLES = ((6.0, 6.0), (74.0, 6.0), (74.0, 44.0), (6.0, 44.0))


def plate(shift=(0.0, 0.0, 0.0), depth=6.0):
    """80 x 50 x 12 mm; a pocket of 40 x 24 (corners R4, floor at 12 - depth) from x 20, y 13; four
    through holes of 5 mm. Its lower corner is at `shift`."""
    solid = m3.Manifold.cube([80, 50, 12])
    outline = m3.CrossSection.square([32, 16]).translate([24, 17]).offset(4, m3.JoinType.Round, 2, 96)
    solid -= m3.Manifold.extrude(outline, 20).translate([0, 0, 12 - depth])
    for x, y in HOLES:
        solid -= m3.Manifold.cylinder(20, 2.5, 2.5, 64).translate([x, y, -4])
    return solid.translate(list(shift))


def project_object(solid, name):
    mesh = solid.to_mesh()
    vertices, triangles = np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, int)
    vertices = np.round(vertices, 5)                # (single precision of the mesh)
    return {"type": "imported", "name": name, "parent": None, "visible": True, "opacity": 1.0,
            "color": (0.5, 0.8, 1.0), "mesh_vertices": vertices.tolist(), "triangles": triangles.tolist(),
            "solid": ([tuple(p) for p in vertices.tolist()], [tuple(t) for t in triangles.tolist()]),
            "faces": cam.segment_faces(vertices, triangles), "tree_item": None}


def component(solid, name="Plate"):
    item = project_object(solid, name)
    return {"name": name, "visible": True, "source": None, "bodies": [
        {"name": name, "vertices": np.array(item["mesh_vertices"]), "triangles": item["triangles"],
         "faces": item["faces"], "color": [0.5, 0.8, 1.0], "opacity": 1.0}]}


def job_of(*solids):
    job = cam.job_new()
    job["components"] = [component(solid, f"Plate {k}" if k else "Plate") for k, solid in enumerate(solids)]
    return job


def add(job, kind, tool, geometry=(), **values):
    if cam.job_tool(job, tool) is None:
        job["tools"].append(copy.deepcopy(next(t for t in cam.LIBRARY["tools"] if t["uid"] == tool)))
    op = cam.operation_from_data({"kind": kind, "name": f"{kind} {len(job['operations'])}", "tool": tool,
                                  "geometry": list(geometry), **values})
    job["operations"].append(op)
    return op


def hole(x, y, top=12.0, bottom=0.0):
    return {"kind": "hole", "c": [x, y], "d": 5.0, "top": top, "bottom": bottom, "through": True}


class LibraryCase(unittest.TestCase):
    def test_every_tool_has_usable_data_for_every_material(self):
        numbers = [tool["number"] for tool in cam.default_tools()]
        self.assertEqual(len(numbers), len(set(numbers)))
        self.assertEqual(set(cam.MATERIALS), {"Aluminium", "Steel", "Brass", "Hardwood", "Softwood", "Plywood",
                                              "MDF", "Acrylic", "POM", "FR-4", "Cardboard"})
        for tool in MILLING_TOOLS:
            self.assertGreater(tool["flute_length"], 0)
            self.assertGreaterEqual(tool["length"], tool["flute_length"])
            for material in cam.MATERIALS:
                with self.subTest(tool=tool["name"], material=material):
                    data = tool["data"][material]
                    self.assertGreater(data["vc"], 0)
                    # tooth load of small tools: never more than 2 % of the diameter
                    self.assertGreater(data["fz"], 0)
                    self.assertLessEqual(data["fz"], 0.02 * tool["diameter"] + 1e-9)
                    if tool["kind"] == "drill" and material == "Steel":
                        self.assertLessEqual(data["vc"], 25)            # HSS in mild steel

    def test_speed_of_a_mill_in_aluminium(self):
        tool = next(t for t in cam.default_tools() if t["uid"] == "flat-6")
        vc, fz = tool["data"]["Aluminium"]["vc"], tool["data"]["Aluminium"]["fz"]
        machine = dict(cam.default_machines()[0], max_speed=30000, max_feed=5000, max_plunge=5000)
        data = paths.cutting_data({"kind": "face"}, tool, "Aluminium", machine)
        self.assertAlmostEqual(data["speed"], vc * 1000 / (math.pi * 6), places=3)
        self.assertAlmostEqual(data["feed"], data["speed"] * 2 * fz, places=3)

    def test_metal_on_a_small_router(self):
        """A 3018 gives about 50 W at the tool and a frame that yields to some ten newtons: 700 N/mm²
        in aluminium, 1900 in brass and steel. Every end mill across its full width, every drill at no
        more than 0.05 mm and 1 % of its diameter per turn."""
        machine = cam.default_machines()[0]
        for tool in MILLING_TOOLS:
            for material, force in (("Aluminium", 700.0), ("Brass", 1200.0), ("Steel", 1900.0)):
                with self.subTest(tool=tool["name"], material=material):
                    data = paths.cutting_data({"kind": tool["kind"]}, tool, material, machine)
                    if tool["kind"] == "drill":
                        turn = data["plunge"] / data["speed"]
                        self.assertLessEqual(turn, 0.05 + 1e-9)
                        self.assertLessEqual(turn, max(0.01 * tool["diameter"], 0.008) + 1e-9)
                        continue
                    if tool["kind"] == "thread":   # the first pass of a thread: how far the neck bends (carbide, 2000 N/mm²)
                        deep = cam.threads.PASS_DEPTH[material]
                        wide = tool["tip_width"] + 1.155 * deep
                        push = max(force, 2000.0) * wide * data["feed"] / data["speed"] / tool["flutes"]
                        bent = push * tool["reach"] ** 3 / (3 * 6e5 * math.pi / 64 * tool["neck"] ** 4)
                        self.assertLess(bent, 0.02)
                        self.assertEqual(cam.advised_stepdown(tool, material), 0.0)
                        continue
                    step = cam.advised_stepdown(tool, material)
                    self.assertGreater(step, 0.0)
                    self.assertLessEqual(step, max(0.1 * tool["diameter"], 0.05))
                    power = force * step * tool["diameter"] * data["feed"] / 60e3
                    self.assertLess(power, 40.0)

    def test_name_and_data_follow_the_diameter(self):
        def changed(uid, *values):
            tool = copy.deepcopy(next(t for t in cam.default_tools() if t["uid"] == uid))
            for key, value in values:
                cam.change_tool(tool, key, value)
            return tool
        tool = changed("flat-6", ("diameter", 4.0))
        self.assertEqual(tool["name"], "End mill 4 mm, 2 flutes")
        self.assertEqual(tool["data"], cam.default_cutting_data("flat", 4.0))
        self.assertEqual(changed("flat-6", ("flutes", 3))["name"], "End mill 6 mm, 3 flutes")
        self.assertEqual(changed("flat-6", ("kind", "drill"), ("diameter", 2.0))["name"], "Drill 2 mm, 2 flutes")
        # what the user wrote stays, but the diameter stands beside the name wherever it is shown
        tool = changed("flat-6", ("name", "My 6 mm cutter"), ("diameter", 4.0))
        self.assertEqual(cam.tool_label(tool), "T7  My 6 mm cutter  (Ø 4 mm)")
        tool = copy.deepcopy(next(t for t in cam.default_tools() if t["uid"] == "flat-6"))
        tool["data"]["MDF"] = {"vc": 111.0, "fz": 0.05}
        cam.change_tool(tool, "diameter", 1.0)
        self.assertEqual(tool["data"]["MDF"], {"vc": 111.0, "fz": 0.05})
        self.assertEqual(tool["data"]["Aluminium"], cam.default_cutting_data("flat", 1.0)["Aluminium"])

    def test_new_jobs_start_with_the_machine_chosen_last(self):
        self.addCleanup(cam.load_library)
        self.addCleanup(lambda: os.path.exists(cam.library_path()) and os.remove(cam.library_path()))
        self.assertEqual(cam.job_new()["machine"]["uid"], "router-300")
        cam.remember("machine", "router-800")
        self.assertEqual(cam.job_new()["machine"]["uid"], "router-800")
        cam.load_library()                                             # the next start of the program
        self.assertEqual(cam.job_new()["machine"]["uid"], "router-800")
        cam.LIBRARY["machines"] = cam.LIBRARY["machines"][:2]          # deleted from the library
        self.assertEqual(cam.job_new()["machine"]["uid"], "router-300")
        # a library that cannot be read is not written over by that
        Path(cam.library_path()).write_text("{ broken", encoding="utf-8")
        cam.load_library()
        cam.remember("machine", "router-400")
        self.assertEqual(Path(cam.library_path()).read_text(encoding="utf-8"), "{ broken")

    def test_file_round_trip_and_broken_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.json")
            library = cam.default_library()
            library["tools"][0]["name"] = "Ø 1 – sharp"
            cam.write_library_file(path, library)
            self.assertEqual(cam.read_library_file(path), library)
            Path(path).write_text("{ broken", encoding="utf-8")
            try:
                self.assertIn("Could not read", cam.load_library(path))
                self.assertEqual(cam.LIBRARY, cam.default_library())     # the window still works
                cam.save_library(path)                                   # and keeps the broken file
                self.assertEqual(Path(folder, "library.bad.json").read_text(encoding="utf-8"), "{ broken")
                self.assertEqual(cam.read_library_file(path), cam.default_library())
            finally:
                cam.load_library()


class JobDataCase(unittest.TestCase):
    def test_file_round_trip(self):
        job = job_of(plate())
        add(job, "profile", "flat-6", [{"kind": "outline"}], tabs={"count": 3, "width": 5, "height": 1})
        add(job, "drill", "drill-5", [hole(6, 6)], cycle="peck")
        job["setup"].update(up="-Y", turn=270)
        text = json.dumps(cam.job_to_data(job))
        again = cam.job_from_data(json.loads(text))
        self.assertFalse(again["_notes"] if "_notes" in again else [])
        data = json.loads(json.dumps(cam.job_to_data(again)))
        for key in ("operations", "setup", "tools", "machine", "output", "material", "sketches"):
            self.assertEqual(data[key], json.loads(text)[key], key)
        self.assertEqual(json.loads(json.dumps(cam.job_to_data(cam.job_from_data(data)))), data)
        np.testing.assert_allclose(again["components"][0]["bodies"][0]["vertices"],
                                   job["components"][0]["bodies"][0]["vertices"])

    def test_nonsense_never_raises_and_gives_safe_values(self):
        odd = [None, 3, "x", [], {}, {"operations": 5, "components": "no", "setup": [], "machine": 7},
               {"operations": [None, {"kind": "saw"}, {"kind": "pocket", "stepdown": -4, "stepover": 9,
                                                       "speed": float("nan"), "geometry": [{"kind": "face"}, 4]}],
                "setup": {"up": "sideways", "turn": 45, "stock": {"margin": [1, float("inf")]},
                          "clearance": -5, "retract": "high"},
                "components": [{"name": "a", "bodies": [{"vertices": [[0, 0, 0]], "triangles": [[0, 1, 2]]}]}]}]
        for data in odd:
            with self.subTest(data=repr(data)[:60]):
                job = cam.job_from_data(data)
                self.assertEqual(job["setup"]["up"], "+Z")
                self.assertEqual(job["setup"]["turn"], 0)
                self.assertGreater(job["setup"]["clearance"], 0)
                self.assertGreater(job["setup"]["retract"], 0)
                json.dumps(cam.job_to_data(job), allow_nan=False)
        op = job["operations"][0]
        self.assertEqual((op["stepdown"], op["speed"], op["geometry"]), (0.0, 0.0, []))
        self.assertLessEqual(op["stepover"], 1.0)

    def test_numbers_too_large_for_a_float(self):
        huge = int("9" * 330)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.json")
            library = cam.default_library()
            library["tools"][0]["diameter"] = library["machines"][0]["travel"][0] = huge
            Path(path).write_text(json.dumps(dict(library, format=cam.LIBRARY_FORMAT)), encoding="utf-8")
            self.addCleanup(cam.load_library)
            self.assertIsNone(cam.load_library(path))
            self.assertEqual(cam.LIBRARY["tools"][0]["diameter"], 6.0)
        face = {"kind": "face", "component": "Plate", "body": 0, "face": 0, "signature": [0.0] * 6 + [1.0]}
        good = hole(6, 6)
        bad = [dict(face, body=math.inf), dict(face, face=math.inf),
               dict(face, signature=[0.0, 0.0]), dict(face, signature=[math.nan] * 7), dict(good, c=[math.nan, 1.0]),
               dict(good, d=huge), dict(good, top=math.inf), dict(good, setup=["up", 0]), dict(good, setup=7)]
        data = cam.job_to_data(job_of(plate()))
        data["setup"].update(clearance=huge, stock={"margin": [huge] * 6})
        data["output"]["tool_change"] = [huge, 0]
        data["operations"] = [{"kind": "profile", "name": "P", "geometry": [ref]} for ref in bad] + [
            {"kind": "drill", "name": "D", "geometry": [good, bad[4]], "stepdown": huge}]
        data["sketches"] = [{"name": "s", "frame": [[huge, 0, 0]] * 4, "loops": []},
                            {"name": "n", "frame": [[0.0, 0, 0]] * 4, "loops": [], "points": [[math.nan, 0]]}]
        job = cam.job_from_data(json.loads(json.dumps(data)))
        self.assertEqual(job["setup"]["clearance"], 10.0)
        # a profile that lost its picks would go around the part: it is taken out of the program
        self.assertEqual([(op["geometry"], op["enabled"]) for op in job["operations"][:-1]], [([], False)] * len(bad))
        self.assertEqual((job["operations"][-1]["geometry"], job["operations"][-1]["enabled"]), ([good], True))
        # nothing of these sketches is kept but their names, so that Update can read them again
        self.assertEqual([(s["name"], s["loops"], s["points"], s["damaged"]) for s in job["sketches"]],
                         [(name, [], [], "it cannot be read") for name in ("s", "n")])
        self.assertEqual(sum("press Update to read it again" in note for note in job["_notes"]), 2)
        self.assertEqual(sum("pick them again" in note for note in job["_notes"]), len(bad) + 1)
        json.dumps(cam.job_to_data(job), allow_nan=False)

    def test_snapshot_shares_meshes_and_notices_changes(self):
        job = job_of(plate())
        op = add(job, "profile", "flat-6")
        before = cam.job_state(job)
        key = cam.state_key(before)
        self.assertIs(before["components"][0]["bodies"][0]["vertices"], job["components"][0]["bodies"][0]["vertices"])
        self.assertEqual(key, cam.state_key(cam.job_state(job)))
        op["tabs"]["count"] = 2
        self.assertNotEqual(key, cam.state_key(cam.job_state(job)))
        self.assertEqual(before["operations"][0]["tabs"]["count"], 0)

    def test_stock_box_of_every_side(self):
        job = job_of(plate((-100, 200, -30)))
        margin = job["setup"]["stock"]["margin"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        world = {"X": (-100.0, -20.0), "Y": (200.0, 250.0), "Z": (-30.0, -18.0)}
        # up side: which world axis (with its sign) becomes x, y, z on the table (DESIGN, setup_axes)
        table = {"+Z": ("+X", "+Y", "+Z"), "-Z": ("+X", "-Y", "-Z"), "+X": ("+Y", "+Z", "+X"),
                 "-X": ("-Y", "+Z", "-X"), "+Y": ("-X", "+Z", "+Y"), "-Y": ("+X", "+Z", "-Y")}
        for up, axes in table.items():
            job["setup"]["up"] = up
            low, high = cam.job_stock_box(job)
            for k, axis in enumerate(axes):
                a, b = world[axis[1]]
                if axis[0] == "-":
                    a, b = -b, -a
                with self.subTest(up=up, axis="xyz"[k]):
                    self.assertAlmostEqual(low[k], a - margin[2 * k], places=4)
                    self.assertAlmostEqual(high[k], b + margin[2 * k + 1], places=4)

    def test_box_is_the_one_of_the_toolpaths(self):
        job = job_of(plate((7, -90, 3)))
        job["setup"].update(up="+X", turn=90)
        geometry = paths.PartGeometry(cam.job_state(job))
        low, high = cam.job_stock_box(job)
        np.testing.assert_allclose(low, geometry.stock_low, atol=1e-6)
        np.testing.assert_allclose(high, geometry.stock_high, atol=1e-6)

    def test_turning_the_part_over_takes_holes_and_origin_along(self):
        job = job_of(plate())
        op = add(job, "drill", "drill-5", [hole(6, 44)])
        job["setup"]["origin"].update(x="point", y="point", z="point", point=[80.0, 50.0, 12.0])
        self.assertEqual(cam.turn_setup(job, "-Z", 0), 0)
        ref = op["geometry"][0]                    # upside down: y and z change their sign
        self.assertEqual((ref["c"], ref["top"], ref["bottom"]), ([6.0, -44.0], 0.0, -12.0))
        self.assertEqual(job["setup"]["origin"]["point"], [80.0, -50.0, -12.0])
        self.assertTrue(any(abs(h["c"][0] - 6) < 1e-3 and abs(h["c"][1] + 44) < 1e-3 and abs(h["top"]) < 1e-6
                            for h in paths.PartGeometry(job).holes()))
        self.assertEqual(cam.turn_setup(job, "+X", 0), 1)       # now it stands across the spindle
        cam.turn_setup(job, "+Z", 0)

    def test_a_hole_stays_the_same_over_any_turns(self):
        """A pattern that is symmetric about the axes: a mirrored place would be a hole as well."""
        solid = m3.Manifold.cube([80, 50, 12], True)
        for x, y in ((30, 15), (-30, 15), (30, -15), (-30, -15)):
            solid -= m3.Manifold.cylinder(20, 2.5, 2.5, 64, True).translate([x, y, 0])
        rng = np.random.default_rng(3)
        ways = [[("+X", 0), ("-Z", 0)], [("+Y", 0), ("-Z", 90)], [("-X", 90), ("+Y", 180), ("-Z", 270)]] + [
            [(cam.UP_SIDES[rng.integers(6)], int(rng.integers(4)) * 90) for _ in range(6)] for _ in range(20)]
        for way in ways:
            with self.subTest(way=way):
                job = job_of(solid)
                ref = add(job, "drill", "drill-5", [hole(30, 15, 6.0, -6.0)])["geometry"][0]
                for up, turn in way:
                    lost = cam.turn_setup(job, up, turn)
                    across = up[1] != "Z"
                    self.assertEqual(lost, across)
                    job["operations"][0]["geometry"] = [cam._ref_from_data(json.loads(json.dumps(ref)))]   # saved
                    ref = job["operations"][0]["geometry"][0]
                    if across:                                         # never another hole in this place
                        with self.assertRaises(paths.CamError):
                            paths.PartGeometry(job).resolve(ref)
                    else:
                        world = np.array([*paths.PartGeometry(job).resolve(ref)["c"], 0.0]) @ cam.job_axes(job)
                        np.testing.assert_allclose(world[:2], (30, 15), atol=1e-4)

    def test_faces_of_a_plain_mesh(self):
        item = component(plate())["bodies"][0]
        planar = sorted(round(cam.face_signature(item, k)[6], 1)
                        for k, face in enumerate(item["faces"]) if face["planar"])
        # floor, top, bottom, 4 outer walls; the walls of the pocket run into its round corners
        circle = 64 / 2 * math.sin(2 * math.pi / 64) * 2.5 ** 2        # hole of 64 corners
        corner = 96 / 2 * math.sin(2 * math.pi / 96) * 4.0 ** 2
        floor = 32 * 16 + 2 * 4 * (32 + 16) + corner
        expected = sorted([floor, 4000 - 4 * circle - floor, 4000 - 4 * circle, 960, 960, 600, 600])
        self.assertEqual(len(planar), len(expected))
        np.testing.assert_allclose(planar, expected, atol=0.2)
        self.assertEqual(sum(len(face["tris"]) for face in item["faces"]), len(item["triangles"]))
        self.assertEqual(len(item["faces"]) - len(planar), 4 + 1)      # holes and wall of the pocket

    def test_picked_face_is_found_again(self):
        job = job_of(plate())
        body = job["components"][0]["bodies"][0]
        floor = next(k for k in range(len(body["faces"]))
                     if abs(cam.face_signature(body, k)[2] - 6) < 1e-3 and cam.face_signature(body, k)[5] > 0.99)
        op = add(job, "pocket", "flat-6", [{"kind": "face", "component": "Plate", "body": 0, "face": floor,
                                            "signature": cam.face_signature(body, floor)}])
        new = component(plate(depth=6.4))["bodies"][0]
        new["faces"] = new["faces"][::-1]                              # other numbers
        job["components"][0]["bodies"] = [new]
        self.assertEqual(cam.remap_faces(job, job["components"][0]), 0)
        found = cam.face_signature(new, op["geometry"][0]["face"])
        self.assertAlmostEqual(found[2], 5.6, places=3)
        self.assertGreater(found[5], 0.999)
        job["components"][0]["bodies"] = [component(m3.Manifold.cube([80, 50, 12]))["bodies"][0]]
        self.assertEqual(cam.remap_faces(job, job["components"][0]), 1)


class CalculationCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shift = (-130.0, 40.0, -7.0)
        job = cls.job = job_of(plate(cls.shift))
        job["material"] = "MDF"
        geometry = paths.PartGeometry(job)
        body = job["components"][0]["bodies"][0]
        floor = next(k for k in range(len(body["faces"]))
                     if abs(cam.face_signature(body, k)[2] + 1) < 1e-3 and cam.face_signature(body, k)[5] > 0.99)
        cls.face = add(job, "face", "flat-6")
        cls.pocket = add(job, "pocket", "flat-6", [geometry.face_ref("Plate", 0, floor)])
        cls.drill = add(job, "drill", "drill-5", [hole(x - 130, y + 40, 5, -7) for x, y in HOLES])
        cls.profile = add(job, "profile", "flat-6", [{"kind": "outline"}], tabs={"count": 4, "width": 6, "height": 2})
        cls.said = []
        cls.result = cam.calculate(cam.job_state(job), stage="check", title="Plate",
                                   progress=lambda *step: cls.said.append(step))
        cls.toolpaths = [cls.result["toolpaths"][op["uid"]] for op in job["operations"]]

    def points(self, op, cutting=True):
        toolpath = self.result["toolpaths"][op["uid"]]
        return np.array([move[1:4] for move in toolpath["moves"]
                         if move[0] in (("line", "arc") if cutting else ("line", "arc", "rapid"))])

    def test_no_errors(self):
        self.assertEqual([item["text"] for item in self.result["issues"] if item["severity"] == "error"], [])
        self.assertEqual([m for t in self.toolpaths for m in t["messages"] if m[0] == "error"], [])
        percent = [step[0] for step in self.said]
        self.assertEqual(percent, sorted(percent))
        self.assertEqual(percent[-1], 100)

    def test_depths_and_extents(self):
        # part: x -130 .. -50, y 40 .. 90, z -7 .. 5; stock top 6
        face, pocket, drill, profile = (self.points(op) for op in (self.face, self.pocket, self.drill, self.profile))
        self.assertAlmostEqual(face[:, 2].min(), 5.0, places=4)
        self.assertAlmostEqual(pocket[:, 2].min(), -1.0, places=4)
        inside = pocket[pocket[:, 2] < 5]
        # the tool centre stays 3 mm away from the walls x -110 .. -70, y 53 .. 77
        self.assertAlmostEqual(inside[:, 0].min(), -107.0, delta=0.011)
        self.assertAlmostEqual(inside[:, 0].max(), -73.0, delta=0.011)
        self.assertAlmostEqual(inside[:, 1].min(), 56.0, delta=0.011)
        self.assertAlmostEqual(inside[:, 1].max(), 74.0, delta=0.011)
        tip = 2.5 / math.tan(math.radians(59))                         # 118 degree tip
        self.assertAlmostEqual(drill[:, 2].min(), -7 - 0.5 - tip, places=3)
        self.assertEqual({(round(x), round(y)) for x, y, _z in drill}, {(round(x - 130), round(y + 40)) for x, y in HOLES})
        deep = profile[profile[:, 2] < -7]
        self.assertAlmostEqual(profile[:, 2].min(), -7.2, places=4)
        self.assertAlmostEqual(deep[:, 0].max(), -47.0, delta=0.011)
        self.assertAlmostEqual(deep[:, 1].min(), 37.0, delta=0.011)

    def test_programs_are_what_the_machine_shall_do(self):
        programs = self.result["programs"]
        self.assertEqual([p["tool"]["uid"] for p in programs], ["flat-6", "drill-5", "flat-6"])
        low = {0: math.inf, 1: math.inf, 2: math.inf}
        for program in programs:
            read = gcode.interpret(program["text"])
            self.assertEqual(read.errors, [])
            ends = np.array([move[2] for move in read.moves], float)
            self.assertGreaterEqual(ends[:, :2].min(), -8.0)
            for axis in range(3):
                low[axis] = min(low[axis], np.nanmin(ends[:, axis]))
        tip = 2.5 / math.tan(math.radians(59))
        self.assertAlmostEqual(low[2], -(13 + 0.5 + tip), places=2)    # zero is the top of the stock

    def test_every_line_belongs_to_its_move(self):
        """Click a line: the tool stands where the line ends (work zero = corner of the stock)."""
        timeline = cam.build_timeline(self.toolpaths, 6.0 + 10.0)
        places = {toolpath["op"]: k for k, toolpath in enumerate(self.toolpaths)}
        zero, checked, rapids = np.array([-140.0, 30.0, 6.0]), 0, 0
        for program in self.result["programs"]:
            table = cam.line_pieces(program, timeline, places)
            for k, (code, _start, end, _arc, _feed, _speed, line) in enumerate(gcode.interpret(program["text"]).moves):
                if k == 0:                                             # (up at the start: over an unknown place)
                    self.assertNotIn(line, table)
                    continue
                np.testing.assert_allclose(timeline["points"][table[line] + 1] - zero, end, atol=0.0011)
                checked += 1
                rapids += code == 0
        self.assertGreater(checked, 100)
        self.assertGreater(rapids, 12)                                 # also the way between operations

    def test_one_file_with_pauses(self):
        job = copy.deepcopy(self.job)
        job["output"].update(split="pause", tool_change=[1.0, 2.0])
        programs = cam.make_programs(job, self.toolpaths, self.result["geometry"], "Plate")
        self.assertEqual(len(programs), 1)
        self.assertEqual(programs[0]["text"].split("\n").count("M0"), 2)          # mill, drill, mill
        timeline = cam.build_timeline(self.toolpaths, 16.0)
        table = cam.line_pieces(programs[0], timeline, {t["op"]: k for k, t in enumerate(self.toolpaths)})
        read = gcode.interpret(programs[0]["text"])
        self.assertEqual(read.errors, [])
        parked = [move[6] for move in read.moves if tuple(move[2][:2]) == (1.0, 2.0)]
        self.assertGreaterEqual(len(parked), 2)
        for move in read.moves[1:]:                                    # the place of the tool change is not played
            if move[6] not in parked:
                np.testing.assert_allclose(timeline["points"][table[move[6]] + 1] - (-140, 30, 6), move[2], atol=0.0011)
        last = [move for move in read.moves if move[0] and move[6] in table][-1]
        np.testing.assert_allclose(timeline["points"][table[last[6]] + 1] - (-140, 30, 6), last[2], atol=0.0011)

    def test_timeline_follows_arcs(self):
        toolpath = {"op": "a", "start": (0.0, 0.0, 2.0), "moves": [
            ("line", 0.0, 0.0, -1.0, "plunge"), ("arc", 20.0, 0.0, -2.0, 10.0, 0.0, False, "ramp"),
            ("line", 20.0, 5.0, -2.0, "cut"), ("rapid", 20.0, 5.0, 2.0)]}
        timeline = cam.build_timeline([toolpath], 10.0, chord=0.02)
        P = timeline["points"]
        arc = P[1:][timeline["moves"] == 1]
        np.testing.assert_allclose(np.hypot(arc[:, 0] - 10, arc[:, 1]), 10, atol=1e-9)
        self.assertGreater(arc[:-1, 1].min(), 0)                       # clockwise from the left: over the top
        middle = arc[np.argmin(abs(arc[:, 0] - 10))]
        self.assertAlmostEqual(middle[2], -1.5, delta=0.05)            # half way down
        chord = np.hypot(*np.diff(np.vstack([P[1:][timeline["moves"] == 0], arc])[:, :2], axis=0).T).max()
        self.assertLess(10 - math.sqrt(100 - chord ** 2 / 4), 0.0201)
        np.testing.assert_allclose(P[0], (0, 0, 10)); np.testing.assert_allclose(P[-1], (20, 5, 10))

    def test_only_what_is_outdated_is_made_again(self):
        job = copy.deepcopy(self.job)
        job["operations"][2]["breakthrough"] = 1.0
        job["setup"]["origin"]["x"] = "right"                          # no reason for a new toolpath
        with mock.patch.object(paths, "generate", wraps=paths.generate) as made:
            result = cam.calculate(cam.job_state(job), self.result["toolpaths"], self.result["geometry"],
                                   self.result["geometry_key"])
        self.assertEqual([call.args[1]["uid"] for call in made.call_args_list], [self.drill["uid"]])
        self.assertIsNone(result["issues"])
        first = gcode.interpret(result["programs"][0]["text"]).moves
        self.assertLess(max(move[2][0] for move in first if move[2][0] is not None), 8.0)

    def test_cancel_and_impossible_jobs(self):
        with self.assertRaises(Exception) as caught:
            cam.calculate(cam.job_state(self.job), cancelled=lambda: True)
        self.assertEqual(type(caught.exception).__name__, "Cancelled")
        with self.assertRaises(paths.CamError):
            cam.calculate(cam.job_new())
        with self.assertRaises(paths.CamError):
            cam.calculate(job_of(plate()))

    def test_one_failing_operation_leaves_the_others(self):
        job = job_of(plate())
        add(job, "pocket", "flat-6", [hole(6, 6)])                     # 6 mm mill, 5 mm hole
        add(job, "drill", "drill-5", [hole(74, 6)])
        result = cam.calculate(cam.job_state(job), stage="check")
        bad, good = (result["toolpaths"][op["uid"]] for op in job["operations"])
        self.assertTrue(any(m[0] == "error" for m in bad["messages"]))
        self.assertEqual(len(bad["moves"]), 0)
        self.assertGreater(len(good["moves"]), 0)
        errors = [i for i in cam.collect_issues(job, result["toolpaths"], result["issues"]) if i["severity"] == "error"]
        self.assertTrue(errors and errors[0]["op"] == job["operations"][0]["uid"])

    def test_advice(self):
        job = job_of(plate())
        job["setup"]["stock"]["margin"][5] = 0.0
        profile = add(job, "profile", "flat-6", [{"kind": "outline"}], stepdown=3.0)
        self.assertEqual([i["code"] for i in cam.advice_issues(job)], ["stepdown"])
        profile["stepdown"] = 1.2                                      # (0.2 x the diameter stalls a 3018)
        self.assertEqual([i["code"] for i in cam.advice_issues(job)], ["stepdown"])
        profile["stepdown"] = 0.5
        add(job, "drill", "drill-5", [hole(6, 6)])
        self.assertEqual([i["code"] for i in cam.advice_issues(job)], ["loose"])
        profile["tabs"]["count"] = 3
        self.assertEqual(cam.advice_issues(job), [])


    def test_stock_left_on_top_of_the_part(self):
        job = job_of(plate())                                          # 1 mm above it
        job["material"] = "MDF"                                        # (no word about deep passes)
        add(job, "drill", "drill-5", [hole(6, 6)])
        told = [i for i in cam.advice_issues(job) if i["code"] == "thick"]
        self.assertEqual([i["severity"] for i in told], ["warning"])
        self.assertIn("1 mm of stock", told[0]["text"])
        face = add(job, "face", "flat-6", depth=0.4)
        self.assertIn("0.6 mm of stock", next(i["text"] for i in cam.advice_issues(job) if i["code"] == "thick"))
        face["depth"] = None                                           # down to the part
        self.assertEqual(cam.advice_issues(job), [])
        face["enabled"] = False
        self.assertEqual([i["code"] for i in cam.advice_issues(job)], ["thick"])
        job["setup"]["stock"]["margin"][5] = 0.0
        self.assertEqual(cam.advice_issues(job), [])


class ExportCase(unittest.TestCase):
    def test_file_names(self):
        tool = lambda number: {"tool": {"number": number}}
        self.assertEqual(cam.program_file_names("/a/part.nc", [tool(3)]), ["/a/part.nc"])
        self.assertEqual(cam.program_file_names("/a/part 1.5", [tool(3)]), ["/a/part 1.5.nc"])
        self.assertEqual(cam.program_file_names("/a/part.gcode", [tool(3), tool(12)]),
                         ["/a/part_1_T3.gcode", "/a/part_2_T12.gcode"])

    def test_nothing_half_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.nc")
            cam.write_programs([path], ["G0 Z5\n"])
            self.assertEqual(Path(path).read_bytes(), b"G0 Z5\n")
            with self.assertRaises(ValueError):
                cam.write_programs([path], ["(Ø)\n"])
            with mock.patch("os.replace", side_effect=OSError("full")), self.assertRaises(OSError):
                cam.write_programs([path], ["G0 Z6\n"])
            self.assertEqual(os.listdir(folder), ["a.nc"])
            self.assertEqual(Path(path).read_bytes(), b"G0 Z5\n")

    def test_new_and_old_programs_do_not_mix(self):
        """The second of two files cannot be written: the first keeps its old content, too."""
        with tempfile.TemporaryDirectory() as folder:
            files = [os.path.join(folder, name) for name in ("p_1.nc", "p_2.nc")]
            cam.write_programs(files, ["old 1\n", "old 2\n"])
            real, written = open, []
            def full(name, mode="r", *args, **kwargs):
                if "w" in mode and "p_2" in str(name):
                    raise OSError(28, "No space left on device")
                return real(name, mode, *args, **kwargs)
            with mock.patch("builtins.open", full), self.assertRaises(OSError):
                cam.write_programs(files, ["new 1\n", "new 2\n"], written)
            self.assertEqual(written, [])
            self.assertEqual([Path(name).read_text() for name in files], ["old 1\n", "old 2\n"])
            self.assertEqual(sorted(os.listdir(folder)), ["p_1.nc", "p_2.nc"])

    def test_time(self):
        self.assertEqual(cam.format_time(65.4), "1:05 min")
        self.assertEqual(cam.format_time(3725), "1:02:05 h")
        self.assertEqual(cam.format_time(192, 1342), "3:12 / 22:22 min")
        self.assertEqual(cam.format_time(192, 7200), "0:03:12 / 2:00:00 h")


class Boxes:
    """Answers the message boxes by their title and keeps what they said."""

    def __init__(self, case):
        self.said, self.answers = [], {}
        for kind in ("information", "warning", "critical", "question"):
            patcher = mock.patch.object(QMessageBox, kind, self.box(kind))
            patcher.start()
            case.addCleanup(patcher.stop)

    def box(self, kind):
        def show(_parent, title, text, *_args, **_kwargs):
            self.said.append((kind, title, text))
            return self.answers.get(title, QMessageBox.Yes)
        return show


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.boxes = Boxes(self)
        self.window = cad.MainWindow()
        self.window._settings_path = os.path.join(self.folder, ".settings")      # not the user's
        self.addCleanup(self.discard)
        self.objects = self.window.state["objects"]
        self.objects.append(project_object(plate(), "Plate"))
        self.window._open_cam()
        self.dialog = self.window._cam_dialog

    def discard(self):
        dialog = self.window._cam_dialog
        if dialog is not None:
            self.boxes.answers["Unsaved CAM job"] = QMessageBox.Discard
            dialog.close()
        self.window._drop_cam_job()
        self.window._dirty = False
        self.window.close()
        self.app.processEvents()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)     # (closed CAM windows; the main loop does it in the program)

    # -- helpers
    def import_plate(self):
        with mock.patch.object(self.dialog, "_choose", lambda title, text, labels: list(range(len(labels)))):
            self.dialog._import_project_parts()

    def look(self, x, y, z=None):
        """A click straight from above on the part at x, y (z: height of the surface there)."""
        dialog = self.dialog
        origin, direction = np.array([x, y, 100.0]), np.array([0.0, 0.0, -1.0])
        record = {"entry": None, "face": -1, "point": None, "origin": origin, "direction": direction}
        if z is not None:
            entry = dialog._scene[0]
            body = dialog.job["components"][0]["bodies"][0]
            faces = [(k, cam.face_signature(body, k)) for k in range(len(body["faces"])) if body["faces"][k]["planar"]]
            face = min((math.dist(sign[:2], (x, y)), k) for k, sign in faces
                       if sign[5] > 0.99 and abs(sign[2] - z) < 1e-3)[1]
            record.update(entry=entry, face=face, point=np.array([x, y, z]))
        dialog._on_scene_picked(record)

    def wait(self):
        end = time.time() + 120
        while self.dialog._worker is not None and time.time() < end:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertIsNone(self.dialog._worker, "the calculation does not end")
        self.app.processEvents()

    def type(self, widget, text):
        widget.setFocus()
        widget.selectAll()
        QTest.keyClicks(widget, text)
        QTest.keyClick(widget, Qt.Key_Return)

    def four_operations(self):
        dialog = self.dialog
        self.import_plate()
        dialog._add_operation("face")
        dialog._add_operation("pocket")
        self.look(30, 25, 6.0)
        dialog._add_operation("drill")
        self.look(74, 6)
        dialog._add_holes(True)
        dialog._add_operation("profile")
        dialog._set_pick(None)

    def type_only(self, widget, text):
        """Typed, but neither Enter nor a click elsewhere yet."""
        widget.setFocus()
        widget.selectAll()
        QTest.keyClicks(widget, text)

    # -- tests
    def test_first_job_with_everything_on_default(self):
        """Import, Profile, Check: the tabs hold, and what the program cannot know is said."""
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("profile")
        self.assertEqual(dialog._operation()["tabs"]["count"], 4)
        dialog._start("check"); self.wait()
        self.assertEqual(sorted(item["code"] for item in dialog._shown_issues if item["severity"] != "info"),
                         ["thick"])
        self.assertEqual(self.export(), ["plate.nc"])
        text = self.boxes.said[-1][2]
        self.assertIn("T7  End mill 6 mm, 2 flutes  (Ø 6 mm)", text)
        # 80 x 50 x 12 with 10 mm at the sides and 1 mm above
        self.assertIn("100.00 × 70.00 × 13.00 mm", text)
        self.assertIn("its top at Z 0.00, the top of the part at Z -1.00", text)
        self.assertIn("only 2 mm above the stock", text)
        self.assertNotIn("SAME height", text)                          # one tool
        # cut free without tabs, also as the last operation
        self.type(dialog.forms["profile"].fields["tabs.count"][1], "0")
        self.boxes.said.clear()
        self.export()
        warning = next(text for kind, _title, text in self.boxes.said if kind == "warning")
        self.assertIn("no tabs", warning)
        # a cut that only frees waste gets no tabs
        dialog._select("stock"); dialog._set_pick("faces")
        self.look(6, 6)
        dialog._add_operation("profile")
        self.assertEqual((dialog._operation()["side"], dialog._operation()["tabs"]["count"]), ("inside", 0))

    def test_clamps_are_told_the_height_of_the_rapid_moves(self):
        self.import_plate()
        dialog = self.dialog
        self.type(dialog.forms["stock"].fields["setup.retract"][1], "3.5")
        self.assertIn("only 3.5 mm above the stock", dialog.lbl_clamps.text())
        self.assertNotIn("lower than the clearance", dialog.lbl_clamps.text())

    def test_the_diameter_stands_beside_every_name(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("profile")
        dialog._add_operation("drill"); self.look(6, 6); dialog._set_pick(None)
        tool = cam.job_tool(dialog.job, dialog.job["operations"][0]["tool"])
        tool["diameter"] = 4.0                                         # its name still says 6 mm
        dialog._changed()
        dialog._select(f"op:{dialog.job['operations'][0]['uid']}")
        self.assertIn("(Ø 4 mm)", dialog.forms["profile"].fields["tool"][1].currentText())
        self.export()
        self.assertIn("T7  End mill 6 mm, 2 flutes  (Ø 4 mm)", self.boxes.said[-1][2])
        self.assertIn("(Ø 4 mm)", dialog.cb_program.itemText(0))
        library = cam.LibraryDialog(dialog, 0, "flat-6")
        self.addCleanup(library.deleteLater)
        library._new("tools", "flat")
        library.forms["tools"].fields["diameter"][1].setValue(8.0)
        self.assertIn("End mill 8 mm  (Ø 8 mm)", library.lists["tools"].currentItem().text())
        self.assertEqual(library.forms["tools"].fields["name"][1].text(), "End mill 8 mm")
        self.assertAlmostEqual(library.data_fields["Aluminium"][1].value(), 0.04)

    def test_same_z_zero_for_every_tool(self):
        self.four_operations()
        dialog = self.dialog
        dialog._select("machine")
        self.assertFalse(dialog.lbl_zero.isHidden())
        for words in ("EVERY tool", "SAME height", gcode.zero_place(dialog.job), "mills this surface away"):
            self.assertIn(words, dialog.lbl_zero.text())
        self.export()
        for words in ("SAME height for EVERY tool as for the first one", gcode.zero_place(dialog.job)):
            self.assertIn(words, self.boxes.said[-1][2])
        dialog.job["setup"]["origin"]["z"] = "bottom"
        dialog._after_setup_change()
        self.assertIn(gcode.zero_place(dialog.job), dialog.lbl_zero.text())
        self.assertNotIn("mills this surface away", dialog.lbl_zero.text())
        self.boxes.said.clear()
        self.export()
        self.assertIn("• the underside of the stock", self.boxes.said[-1][2])

    def test_a_value_still_being_typed_goes_where_it_was_typed(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("pocket"); self.look(30, 25, 6.0); dialog._set_pick(None)
        pocket = dialog._operation()
        drill_action = dialog._add_actions[cam.OPERATION_KINDS.index("drill")]
        pocket_action = dialog._add_actions[cam.OPERATION_KINDS.index("pocket")]
        profile_action = dialog._add_actions[cam.OPERATION_KINDS.index("profile")]
        self.type_only(dialog.forms["pocket"].fields["stepdown"][1], "0.4")
        drill_action.trigger()
        drill = dialog._operation()
        self.assertEqual((pocket["stepdown"], drill["stepdown"]), (0.4, 0.0))
        self.type_only(dialog.forms["drill"].fields["name"][1], "Screw holes")
        profile_action.trigger()
        profile = dialog._operation()
        self.assertEqual((drill["name"], profile["name"]), ("Screw holes", "Profile 1"))
        profile["bottom"] = "value"
        dialog._changed(); dialog._show_page()
        self.type_only(dialog.forms["profile"].fields["depth"][1], "4")
        pocket_action.trigger()
        self.assertEqual((profile["depth"], dialog._operation()["depth"]), (4.0, 1.0))
        # the same form is loaded with another operation
        self.type_only(dialog.forms["pocket"].fields["finish"][1], "0.7")
        dialog._select(f"op:{pocket['uid']}")
        self.assertEqual((pocket["finish"], dialog.job["operations"][-1]["finish"]), (0.2, 0.7))
        self.type_only(dialog.forms["pocket"].fields["finish"][1], "0.3")
        dialog.act_stock.trigger()
        self.assertEqual(pocket["finish"], 0.3)
        dialog._select(f"op:{pocket['uid']}")
        self.type_only(dialog.forms["pocket"].fields["finish"][1], "0.9")
        dialog.act_save.trigger()
        self.assertEqual(self.objects[-1]["cam_data"]["operations"][0]["finish"], 0.9)
        self.assertFalse(dialog.has_unsaved_changes())
        # saving the project or closing it from the main window
        self.type_only(dialog.forms["pocket"].fields["name"][1], "Deep")
        self.assertTrue(dialog.has_unsaved_changes())
        self.assertEqual(pocket["name"], "Deep")
        self.type_only(dialog.forms["pocket"].fields["finish"][1], "0.1")
        dialog.act_undo.trigger()
        self.assertEqual(dialog.job["operations"][0]["finish"], 0.9)

    def test_an_edit_that_comes_late_belongs_to_its_operation(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("profile"); first = dialog._operation()
        dialog._add_operation("face")
        dialog.forms["profile"].edited.emit("finish", 0.3)             # from the page that is hidden now
        self.assertEqual(first["finish"], 0.3)
        self.assertNotIn("finish", dialog._operation())

    def test_escape_takes_back_what_is_typed_and_leaves_the_window_open(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        dialog._start(); self.wait()
        dialog._save()                                                 # (closing would not ask)
        spin = dialog.forms["face"].fields["feed"][1]
        self.type_only(spin, "99")
        QTest.keyClick(spin, Qt.Key_Escape)
        self.app.processEvents()
        self.assertTrue(dialog.isVisible())
        self.assertIs(self.window._cam_dialog, dialog)
        self.assertEqual((spin.value(), dialog._operation()["feed"]), (0.0, 0.0))
        self.assertTrue(dialog._all_current())
        QTest.keyClick(dialog, Qt.Key_Escape)                          # nothing to end: stays open, too
        self.assertTrue(dialog.isVisible())
        dialog._set_pick("faces")
        QTest.keyClick(dialog, Qt.Key_Escape)
        self.assertIsNone(dialog._pick)

    def test_free_picks_do_not_survive_an_undone_turn(self):
        self.import_plate()
        dialog = self.dialog
        combo = dialog.forms["stock"].fields["setup.up"][1]
        combo.setCurrentIndex(combo.findData("-Z"))
        dialog._picked = [dict(hole(6, -44, 0.0, -12.0))]
        dialog._undo()
        self.assertEqual(dialog._picked, [])
        dialog._picked = [hole(6, 44)]
        dialog._redo()
        self.assertEqual(dialog._picked, [])

    def test_no_export_of_a_job_that_is_gone(self):
        """The calculation is done, but its signals still wait when the job is replaced or the window
        closed: nothing is written."""
        self.four_operations()
        dialog = self.dialog
        dialog._save()
        asked = []
        with mock.patch.object(QFileDialog, "getSaveFileName", staticmethod(
                lambda *a, **k: (asked.append(1), (os.path.join(self.folder, "late.nc"), ""))[1])):
            for leave in (lambda: dialog.load_job(cam.job_new(), "Other job"), dialog.close):
                dialog.load_job(cam.job_from_data(self.objects[-1]["cam_data"]))
                dialog._export()
                dialog._worker.wait()                                  # done; the window does not know yet
                self.boxes.answers["Unsaved CAM job"] = QMessageBox.Discard
                self.window._cam_entry = self.objects[-1]
                leave()
                for _ in range(5):
                    self.app.processEvents()
                self.assertEqual((asked, [f for f in os.listdir(self.folder) if f.endswith(".nc")]), ([], []))

    def test_save_while_the_calculation_runs(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        def slow(job, op, geometry, progress=None, cancelled=None):
            while not cancelled():
                time.sleep(0.005)
            raise paths.Cancelled()
        with mock.patch.object(paths, "generate", slow):
            dialog._start()
            self.assertTrue(dialog._save())
            self.assertEqual(len(self.objects[-1]["cam_data"]["operations"]), 1)
            self.assertFalse(dialog.has_unsaved_changes())
            dialog.btn_cancel.click()
            self.wait()

    def test_the_machine_chosen_last_is_taken_for_the_next_job(self):
        self.addCleanup(cam.load_library)
        self.addCleanup(lambda: os.path.exists(cam.library_path()) and os.remove(cam.library_path()))
        self.dialog._select("machine")
        combo = self.dialog.forms["machine"].fields["machine"][1]
        combo.setCurrentIndex(combo.findData("router-400"))
        self.assertEqual(self.dialog.job["machine"]["uid"], "router-400")
        self.assertEqual(cam.job_new()["machine"]["uid"], "router-400")

    def test_update_says_when_a_picked_face_is_another_one(self):
        self.four_operations()
        dialog = self.dialog
        def update(solid):
            self.objects[0].update({key: value for key, value in project_object(solid, "Plate").items()
                                    if key not in ("tree_item", "visible")})
            dialog._update_sources()
            return dialog.status.text()
        self.assertNotIn("Check the picked face", update(plate()))
        self.assertIn("Check the picked face of Pocket 1 (face now 0.50 mm lower)", update(plate(depth=6.5)))
        # the pocket is gone: the top of the part, four times as large, is not its floor
        solid = m3.Manifold.cube([80, 50, 12])
        self.assertIn("no longer exist", update(solid))

    def test_a_failed_export_names_the_old_files(self):
        self.four_operations()
        dialog = self.dialog
        self.export()
        real = os.replace
        def locked(source, target):
            if str(target).endswith("plate_2_T21.nc"):
                raise PermissionError(13, "The file is in use")
            return real(source, target)
        dialog.job["setup"]["origin"]["z"] = "bottom"
        dialog._after_setup_change()
        with mock.patch("os.replace", locked):
            self.export()
        kind, _title, text = self.boxes.said[-1]
        new, old = text.split("OLD")
        self.assertEqual(kind, "critical")
        self.assertIn("plate_1_T7.nc", new)
        self.assertIn("plate_2_T21.nc", old); self.assertIn("plate_3_T7.nc", old)
        self.assertIn("Do not run them", old)

    def test_import_is_stored_in_the_project(self):
        self.import_plate()
        self.assertEqual([o["type"] for o in self.objects], ["imported", "cam"])
        self.assertFalse(self.dialog.has_unsaved_changes())
        np.testing.assert_allclose(cam.job_stock_box(self.dialog.job), [[-10, -10, 0], [90, 60, 13]], atol=1e-4)
        self.import_plate()
        self.assertEqual([c["name"] for c in self.dialog.job["components"]], ["Plate", "Plate (2)"])

    def test_operations_from_picks(self):
        self.four_operations()
        face, pocket, drill, profile = self.dialog.job["operations"]
        self.assertAlmostEqual(pocket["geometry"][0]["signature"][2], 6.0, places=3)
        self.assertEqual({(round(r["c"][0]), round(r["c"][1])) for r in drill["geometry"]}, set(HOLES))
        self.assertEqual(cam.job_tool(self.dialog.job, drill["tool"])["diameter"], 5.0)
        self.assertEqual(cam.job_tool(self.dialog.job, face["tool"])["diameter"], 6.0)
        self.assertAlmostEqual(face["stepdown"], 0.08 * 6.0)           # aluminium on a light machine
        self.look(74, 6)                                               # nothing: no picking
        self.assertEqual(len(profile["geometry"]), 0)

    def test_drill_is_never_chosen_too_large(self):
        """No drill of 5.3 mm in the library: the next smaller one, 5.5 mm would cut into the part."""
        hole = m3.Manifold.cube([80, 50, 12]) - m3.Manifold.cylinder(20, 2.65, 2.65, 96).translate([30, 20, -4])
        self.objects[0].update({key: value for key, value in project_object(hole, "Plate").items()
                                if key not in ("tree_item", "visible")})
        self.import_plate()
        self.dialog._add_operation("drill")
        self.look(30, 20)
        sizes = [tool["diameter"] for tool in cam.LIBRARY["tools"] if tool["kind"] == "drill"]
        self.assertIn(5.5, sizes)
        self.assertEqual(cam.job_tool(self.dialog.job, self.dialog.job["operations"][0]["tool"])["diameter"], 5.0)

    def test_second_click_takes_out_and_free_picks_go_to_the_new_operation(self):
        self.import_plate()
        dialog = self.dialog
        dialog._set_pick("faces")
        self.look(6, 6); self.look(74, 6); self.look(6, 6)
        self.assertEqual([round(ref["c"][0]) for ref in dialog._picked], [74])
        self.look(30, 25, 6.0)
        dialog._add_operation("drill")
        self.assertEqual([ref["kind"] for ref in dialog._operation()["geometry"]], ["hole"])
        self.assertEqual(dialog._picked, [])

    def test_values_undo_redo(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("profile")
        spin = dialog.forms["profile"].fields["stepdown"][1]
        self.type(spin, "2.5")
        self.assertEqual(dialog._operation()["stepdown"], 2.5)
        dialog.act_undo.trigger()
        self.assertAlmostEqual(dialog._operation()["stepdown"], 0.48)
        self.assertAlmostEqual(spin.value(), 0.48)
        dialog.act_undo.trigger()
        self.assertEqual(dialog.job["operations"], [])
        dialog.act_redo.trigger(); dialog.act_redo.trigger()
        self.assertEqual(dialog.job["operations"][0]["stepdown"], 2.5)
        self.assertFalse(dialog.act_redo.isEnabled())
        self.assertEqual(len(dialog.job["tools"]), 1)

    def test_wheel_does_not_change_numbers(self):
        self.import_plate()
        self.dialog._select("stock")
        for spin in self.dialog.findChildren(cam.QAbstractSpinBox) + self.dialog.findChildren(cam.QComboBox):
            before = spin.value() if hasattr(spin, "value") else spin.currentIndex()
            event = QWheelEvent(QPointF(4, 4), QPointF(spin.mapToGlobal(QPoint(4, 4))), QPoint(), QPoint(0, 120),
                                Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            self.app.sendEvent(spin, event)
            self.assertEqual(before, spin.value() if hasattr(spin, "value") else spin.currentIndex())

    def test_generate_and_gcode_tab(self):
        self.four_operations()
        dialog = self.dialog
        dialog.act_generate.trigger()
        self.assertFalse(dialog._left_content.isEnabled())             # locked meanwhile
        self.wait()
        self.assertTrue(dialog._left_content.isEnabled())
        self.assertTrue(dialog._all_current())
        self.assertEqual(dialog.cb_program.count(), 3)                 # mill, drill, mill
        moves = gcode.interpret(dialog.txt_code.toPlainText()).moves
        code, _start, end, _arc, _feed, _speed, line = next(m for m in moves if m[0] == 1 and m[2][2] < -2)
        block = dialog.txt_code.document().findBlockByNumber(line - 1)
        dialog.txt_code.setTextCursor(QTextCursor(block))
        shown = [float(v) for v in re.findall(r"[XYZ] (-?[\d.]+)", dialog.lbl_move.text())]
        np.testing.assert_allclose(shown, end, atol=0.0015)
        np.testing.assert_allclose(dialog.view.tool_marker[0], np.add(end, (-10, -10, 13)), atol=0.0015)
        dialog.slider.setValue(dialog.slider.maximum())
        self.assertIsNone(dialog.view.tool_marker)
        # another work zero: same toolpaths, new program
        self.assertEqual(dialog.cb_program.currentIndex(), 2)          # the G-code went along
        dialog.cb_program.setCurrentIndex(0)
        old, results = dialog.txt_code.toPlainText(), dict(dialog._results)
        dialog._select("origin")
        dialog.job["setup"]["origin"]["z"] = "bottom"
        dialog._after_setup_change()
        self.assertEqual(dialog.txt_code.toPlainText(), "")            # never an old program
        dialog._rebuild_programs()
        self.assertTrue(all(dialog._results[uid] is toolpath for uid, toolpath in results.items()))
        lowest = lambda text: min(m[2][2] for m in gcode.interpret(text).moves if m[2][2] is not None)
        self.assertAlmostEqual(lowest(dialog.txt_code.toPlainText()) - lowest(old), 13.0, places=3)
        # written again while the slider stands somewhere: its line is marked
        piece = sorted(dialog._line_map(2).values())[-20]
        dialog.slider.setValue(round(1000 * dialog._clock.time_of(piece)))
        dialog.job["setup"]["origin"]["z"] = "top"; dialog._after_setup_change()
        self.assertEqual(dialog.txt_code.toPlainText(), "")
        dialog._rebuild_programs()
        self.assertEqual(dialog.cb_program.currentIndex(), 2)
        self.assertTrue(dialog.txt_code.extraSelections())

    # -- playback
    def played(self, at=None):
        """The four operations calculated and the stock prepared; the slider stands at this part of the time."""
        self.four_operations()
        dialog = self.dialog
        dialog._start(); self.wait()
        dialog.act_cut.trigger(); self.wait()
        self.assertTrue(dialog.act_cut.isChecked())
        if at is not None:
            dialog._go_to(at * dialog._clock.duration)
        return dialog

    def play_until(self, done, limit=20.0):
        end = time.time() + limit
        while not done() and time.time() < end:
            self.app.processEvents()
            time.sleep(0.001)
        self.assertTrue(done())

    def assert_nothing_plays(self):
        dialog = self.dialog
        self.assertFalse(dialog._playing or dialog._play_timer.isActive())
        self.assertIsNone(dialog._play)
        self.assertIsNone(dialog._surface)
        self.assertIsNone(dialog.view.cut_stock)
        self.assertFalse(dialog.act_cut.isChecked())

    def shown_place(self):
        """X Y Z of the label, in setup coordinates"""
        return np.array([float(v) for v in re.findall(r"[XYZ] (-?[\d.]+)", self.dialog.lbl_move.text())]) + (-10, -10, 13)

    def test_nothing_is_prepared_before_somebody_plays(self):
        self.four_operations()
        dialog = self.dialog
        self.assertIn("Nothing to play", dialog.lbl_move.text())
        dialog._play_pause()                                           # says why instead
        self.assertIsNone(dialog._worker)
        self.assertIn("not calculated", dialog.status.text())
        dialog.act_cut.trigger()
        self.assertIn("not calculated", dialog.status.text())
        self.assert_nothing_plays()
        dialog._start(); self.wait()
        self.assert_nothing_plays()
        self.assertEqual(dialog.lbl_clock.text(), "{0} / {1}".format(cam.format_time(dialog._time).split()[0],
                                                                     cam.format_time(dialog._time)))
        self.assertAlmostEqual(dialog._clock.duration, dialog._time, places=6)
        self.assertEqual(dialog.slider.maximum(), round(1000 * dialog._time))
        dialog.slider.setValue(dialog.slider.maximum() // 2)           # the slider alone needs no stock
        np.testing.assert_allclose(self.shown_place(), dialog.view.tool_marker[0], atol=0.00051)
        self.assertIsNone(dialog._play)

    def test_play_prepares_and_keeps_real_time(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start(); self.wait()
        before = cam.state_key(cam.job_state(dialog.job))
        QTest.keyClick(dialog.view, Qt.Key_Space)
        self.assertTrue(dialog._preparing())
        self.assertFalse(dialog._left_content.isEnabled() or dialog.slider.isEnabled() or dialog.btn_play.isEnabled())
        self.wait()
        self.assertTrue(dialog._playing)                               # from the start: it stood at the end
        self.assertLess(dialog._now, 0.2 * dialog._clock.duration)
        self.assertIsNotNone(dialog.view.cut_stock)
        self.assertEqual(dialog.cb_speed.currentText(), "20x")
        dialog.cb_speed.setCurrentIndex(cam.SPEEDS.index(100))
        first, began = dialog._now, dialog._played_at
        self.play_until(lambda: dialog._played_at - began > 0.4)
        self.assertAlmostEqual(dialog._now - first, 100 * (dialog._played_at - began), delta=1e-3)
        # one slow picture: the next step makes up for it, once
        dialog._play_timer.stop()
        first, began = dialog._now, dialog._played_at
        time.sleep(0.3)
        dialog._play_step()
        self.assertGreater(dialog._now - first, 30.0)
        self.assertAlmostEqual(dialog._now - first, 100 * (dialog._played_at - began), delta=1e-3)
        # the user holds the slider: it goes on from there
        dialog.slider.setSliderDown(True)
        dialog.slider.setValue(700_000)
        time.sleep(0.05)
        dialog._play_step()
        self.assertEqual(dialog._now, 700.0)
        dialog.slider.setSliderDown(False)
        self.assertTrue(dialog._playing)
        QTest.keyClick(dialog.view, Qt.Key_Space)
        self.assertFalse(dialog._playing or dialog._play_timer.isActive())
        # to the end: it stops there, and starts again from the beginning
        dialog._go_to(dialog._clock.duration - 20.0)
        dialog.btn_play.click()
        self.play_until(lambda: not dialog._playing)
        self.assertEqual(dialog._now, dialog._clock.duration)
        self.assertIsNone(dialog.view.tool_marker)
        dialog.btn_play.click()
        self.play_until(lambda: dialog._now > 1.0)
        self.assertLess(dialog._now, 700.0)
        # the job knows nothing of all this
        self.assertEqual(cam.state_key(cam.job_state(dialog.job)), before)
        self.assertNotIn("play", json.dumps(cam.job_to_data(dialog.job)).lower())

    def test_line_slider_tool_and_stock_agree(self):
        dialog = self.played()
        check = cam.sim.Playback(cam.job_state(dialog.job), dialog._play.toolpaths, dialog._geometry, dialog._timeline)
        def agree():
            tip, piece, part = check.position(dialog._now)
            check.seek(dialog._now)
            np.testing.assert_array_equal(dialog._play.heights, check.heights)
            np.testing.assert_allclose(self.shown_place(), tip, atol=0.00051)
            self.assertEqual(dialog.slider.value(), round(1000 * dialog._now))
            np.testing.assert_allclose(dialog.view.tool_marker[0], tip)
            self.assertEqual(dialog.view.path_shown, piece + (part >= 1.0))
            # the marked line belongs to the move the tool is in
            line = dialog.txt_code.textCursor().blockNumber() + 1
            table = dialog._line_map(dialog.cb_program.currentIndex())
            self.assertGreaterEqual(table[line], piece)
            self.assertFalse([p for p in table.values() if piece <= p < table[line]])
            surface = dialog._surface
            quads = [sorted(row.tobytes() for row in one.data[:one.size] if row["c"].any()) for one in (surface, fresh())]
            self.assertEqual(*quads)
        def fresh():
            surface = cam.sim.Surface(check)
            surface.paint(cam.sim.MATERIAL, cam.MATERIAL_COLORS)
            return surface
        for value in (0.23, 0.61, 0.6101, 0.4, 0.97):
            dialog.slider.setValue(int(value * dialog.slider.maximum()))
            agree()
        # a click on a line, also while it plays
        dialog.cb_program.setCurrentIndex(0)
        moves = gcode.interpret(dialog.txt_code.toPlainText()).moves
        dialog._play_pause()
        for _code, _start, end, _arc, _feed, _speed, line in [m for m in moves if m[0] and m[2][2] < -2][::60][:4]:
            dialog.txt_code.setTextCursor(QTextCursor(dialog.txt_code.document().findBlockByNumber(line - 1)))
            self.assertFalse(dialog._playing)
            agree()
            np.testing.assert_allclose(self.shown_place(), np.add(end, (-10, -10, 13)), atol=0.0015)
            self.assertEqual(dialog.txt_code.textCursor().blockNumber(), line - 1)
            dialog._play_pause()
        self.play_until(lambda: dialog._now > 0.1 * dialog._clock.duration)
        dialog._pause()
        agree()

    def test_buttons_and_arrow_keys(self):
        dialog = self.played(0.0)
        clock = dialog._clock
        start, back, _play, forward, end = dialog._play_buttons
        starts = [0.0] + [t for _place, t, _done in clock.operations[1:]]
        for t in starts[1:]:
            forward.click()
            self.assertAlmostEqual(dialog._now, t)
        forward.click()
        self.assertEqual(dialog._now, clock.duration)
        back.click()
        self.assertAlmostEqual(dialog._now, starts[3])
        dialog._go_to(starts[2] + 5.0)
        back.click(); self.assertAlmostEqual(dialog._now, starts[2])
        back.click(); self.assertAlmostEqual(dialog._now, starts[1])
        end.click(); self.assertEqual(dialog._now, clock.duration)
        start.click(); self.assertEqual(dialog._now, 0.0)
        for step in range(1, 5):
            QTest.keyClick(dialog.slider, Qt.Key_Right)
            self.assertAlmostEqual(dialog._now, clock.time_of(step - 1))
        dialog._go_to(0.5 * (clock.time_of(3) + clock.time_of(4)))
        QTest.keyClick(dialog.slider, Qt.Key_Left)
        self.assertAlmostEqual(dialog._now, clock.time_of(3))
        QTest.keyClick(dialog.slider, Qt.Key_Left)
        self.assertAlmostEqual(dialog._now, clock.time_of(2))

    def test_tool_change_names_the_next_tool(self):
        dialog = self.played()
        (when, old, new), _back = dialog._clock.changes
        drill, mill = (cam.tool_label(dialog._shown[k][1]["tool"]) for k in (new, old))
        dialog.lbl_next.resize(900, 20)                                # (else it may be cut off)
        dialog._go_to(when - 1.0)
        self.assertEqual(dialog.lbl_next.text(), f"Next: {drill}, at {cam.format_time(when)}")
        self.assertEqual(cam.tool_label(dialog.view.tool_marker[1]), mill)
        dialog._go_to(when)
        self.assertEqual(dialog.lbl_next.text(), f"Tool change: {drill}")
        self.assertEqual(cam.tool_label(dialog.view.tool_marker[1]), drill)
        self.assertIn("the spindle runs up", dialog.lbl_move.text())
        dialog._go_to(when + dialog.job["machine"]["spinup"] + 1.0)
        self.assertNotIn(drill, dialog.lbl_next.text())
        self.assertNotIn("runs up", dialog.lbl_move.text())

    def test_every_change_drops_the_playback(self):
        dialog = self.played(0.4)
        uid = dialog.job["operations"][1]["uid"]
        def again():
            if not dialog._all_current():
                dialog._start(); self.wait()
            dialog._go_to(0.0)
            dialog._play_pause(); self.wait()
            self.assertTrue(dialog._playing and dialog._play is not None)
        again()
        dialog._select(f"op:{uid}")                                    # looking is no change
        self.assertTrue(dialog._playing)
        self.type(dialog.forms["pocket"].fields["floor_allowance"][1], "0.5")
        self.assert_nothing_plays()
        self.assertIsNone(dialog._clock)
        self.assertIn("Pocket 1 is outdated", dialog.lbl_move.text())
        self.assertRegex(dialog.lbl_clock.text(), r"^(\d+) / \1 moves$")
        dialog._play_pause()
        self.assertIsNone(dialog._worker)
        self.assertIn("Pocket 1 is outdated", dialog.status.text())
        again()
        dialog._undo()
        self.assert_nothing_plays()
        again()
        dialog._select("origin")                                       # the toolpaths stay, the job is another one
        dialog.job["setup"]["origin"]["z"] = "bottom"; dialog._after_setup_change()
        self.assert_nothing_plays()
        self.assertIsNotNone(dialog._clock)
        again()
        self.assertTrue(dialog._program_timer.isActive() or dialog.txt_code.toPlainText())       # is still written
        for change in (dialog._update_sources, dialog.act_generate.trigger, lambda: dialog.load_job(cam.job_new())):
            change()
            self.assert_nothing_plays()
            self.wait()
            if dialog.job["operations"]:
                again()
        self.assertIn("Nothing to play yet", dialog.lbl_move.text())

    def test_machine_changes_the_time_only(self):
        dialog = self.played(0.4)
        piece, toolpaths = dialog._pieces_done(), dict(dialog._results)
        old = dialog._clock.duration
        dialog._select("machine")
        dialog.job["machine"]["acceleration"] = 5.0; dialog._after_setup_change()
        self.assert_nothing_plays()
        self.assertTrue(all(dialog._results[uid] is t for uid, t in toolpaths.items()))
        self.assertEqual(dialog._pieces_done(), piece)                 # the slider stays at its move
        self.assertGreater(dialog._clock.duration, old)

    def test_check_keeps_it_and_errors_do_not_matter(self):
        dialog = self.played()
        play, uid = dialog._play, dialog.job["operations"][1]["uid"]
        dialog._play_pause()
        dialog._start("check")
        self.assertFalse(dialog._playing)
        self.wait()
        self.assertIs(dialog._play, play)
        self.assertIsNotNone(dialog.view.cut_stock)
        self.assertTrue(dialog.btn_crash.isHidden())
        # a rapid move through the material: the check blocks the export, the playback shows it in red
        toolpath = dialog._results[uid]
        middle = [k for k, move in enumerate(toolpath["moves"]) if move[0] != "rapid"][300]
        x, y, z = toolpath["moves"][middle][1:4]
        toolpath["moves"][middle + 1:middle + 1] = [("rapid", x + 40, y, z), ("rapid", x, y, z)]
        dialog._timeline_key = None
        dialog._refresh_paths()
        self.assert_nothing_plays()
        self.assertEqual(self.export(), [])
        self.assertTrue(any(i["severity"] == "error" for i in dialog._shown_issues))
        dialog._play_pause(); self.wait()
        dialog._pause()
        self.assertFalse(dialog.btn_crash.isHidden())
        dialog.btn_crash.click()
        piece = dialog._play.crashes[0][0]
        self.assertEqual(dialog._now, dialog._clock.time_of(piece))
        for kind in (cam.sim.COMPARED, cam.sim.OPERATION, cam.sim.MATERIAL):
            dialog._color_actions[kind].trigger(); self.wait()
            self.assertEqual(dialog._surface.kind, kind)
            self.assertIn(cam.RAPID_CUT_COLOR, [color for color, _text in dialog.legend.rows])
            self.assertTrue((dialog._surface._class == cam.sim.RAPID).any())
        # its message leads there as well
        row = next(k for k, i in enumerate(dialog._shown_issues) if i["code"] == "rapid" or "rapid move goes" in i["text"])
        dialog._go_to(0.0)
        dialog._on_message_clicked(dialog.list_messages.item(row))
        self.assertIn(dialog._timeline["moves"][dialog._pieces_done() - 1], (middle + 1, middle + 2))

    def test_a_message_with_a_place_only(self):
        dialog = self.played(0.0)
        drill = dialog.job["operations"][2]
        x, y = drill["geometry"][2]["c"]
        dialog._shown_issues = [cam.issue("warning", "x", "there", drill["uid"], None, (x + 1.0, y, 4.0)),
                                cam.issue("warning", "y", "nowhere", None, None, None)]
        dialog._fill_messages("")
        dialog._on_message_clicked(dialog.list_messages.item(0))
        tip = dialog.view.tool_marker[0]
        np.testing.assert_allclose(tip[:2], (x, y), atol=1e-6)
        self.assertLessEqual(tip[2], 4.0 + 1e-6)
        now = dialog._now
        dialog._on_message_clicked(dialog.list_messages.item(1))
        self.assertEqual(dialog._now, now)

    def tick_box(self, row):
        """a click of the mouse on the tick box of an operation"""
        tree = self.dialog.tree
        item = tree.findItems(self.dialog.job["operations"][row]["name"], Qt.MatchStartsWith | Qt.MatchRecursive)[0]
        tree.scrollToItem(item)
        rect, before = tree.visualItemRect(item), item.checkState(0)
        QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=QPoint(rect.left() + 10, rect.center().y()))
        self.app.processEvents()
        self.assertEqual(self.dialog.job["operations"][row]["enabled"], before != Qt.Checked)

    def test_space_plays_in_the_operation_tree_and_changes_nothing(self):
        dialog = self.played(0.1)
        dialog._save()
        enabled = lambda: [op["enabled"] for op in dialog.job["operations"]]
        before, programs = cam.state_key(cam.job_state(dialog.job)), [p["text"] for p in dialog._programs]
        for key in (*(f"op:{op['uid']}" for op in dialog.job["operations"]), "part:0", "stock"):
            dialog._select(key)
            dialog.tree.setFocus()
            self.assertEqual(dialog.tree.currentItem().data(0, Qt.UserRole), key)
            for on in (True, False):                                   # watch it, look at an operation, pause
                QTest.keyClick(dialog.tree, Qt.Key_Space)
                self.app.processEvents()
                self.assertEqual(dialog._playing, on, key)
            self.assertEqual(cam.state_key(cam.job_state(dialog.job)), before)
        self.assertEqual(enabled(), [True] * 4)
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertIsNotNone(dialog._play)
        self.assertEqual([p["text"] for p in dialog._programs], programs)
        # the mouse ticks one off that is not the selected one: Space after it plays, or tells why not, no more
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")
        self.tick_box(2)
        self.assertEqual(enabled(), [True, True, False, True])
        QTest.keyClick(dialog.tree, Qt.Key_Space); self.wait()
        self.assertTrue(dialog._playing)
        self.assertEqual(enabled(), [True, True, False, True])
        self.tick_box(2)
        self.assertFalse(dialog._playing)
        self.assertEqual(enabled(), [True] * 4)
        dialog._select(f"op:{dialog.job['operations'][2]['uid']}")
        QTest.keyClick(dialog.forms["drill"].geometry, Qt.Key_Space); self.wait()
        self.assertTrue(dialog._playing)

    def test_space_belongs_to_fields_and_buttons_first(self):
        dialog = self.played(0.1)
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")
        field = dialog.forms["pocket"].fields["name"][1]
        self.type_only(field, "My pocket")
        self.assertEqual(field.text(), "My pocket")
        QTest.keyClick(dialog.forms["pocket"].fields["stepdown"][1], Qt.Key_Space)
        self.assertFalse(dialog._playing)
        dialog._show_page()
        for button in (dialog.btn_play, dialog.btn_duplicate):
            count = len(dialog.job["operations"])
            QTest.keyClick(button, Qt.Key_Space)
            self.assertEqual((dialog._playing, len(dialog.job["operations"]) > count), (button is dialog.btn_play,
                                                                                         button is dialog.btn_duplicate))
            dialog._pause()
        dialog._undo()
        dialog._play_pause(); self.wait(); dialog._pause()
        QTest.keyClick(dialog.cb_speed, Qt.Key_Space)
        dialog.cb_speed.hidePopup()
        self.assertFalse(dialog._playing)
        for widget, on in ((dialog.txt_code, True), (dialog.list_messages, False), (dialog.slider, True), (dialog.view, False)):
            QTest.keyClick(widget, Qt.Key_Space)
            self.assertEqual(dialog._playing, on, widget)
        self.assertEqual(QTest.keyClick(dialog.view, Qt.Key_Space, Qt.ShiftModifier), None)
        self.assertFalse(dialog._playing)

    # the next tests press keys where the focus really is, as the keyboard does
    def space(self, modifiers=Qt.NoModifier):
        QTest.keyClick(self.dialog.focusWidget() or self.dialog, Qt.Key_Space, modifiers)

    def tool_button(self, action):
        return next(b for b in self.dialog.findChildren(QToolButton) if b.defaultAction() is action and b.isVisible())

    def click(self, button):
        self.assertTrue(button.isVisible() and button.isEnabled())
        QTest.mouseClick(button, Qt.LeftButton)
        self.app.processEvents()

    def test_space_plays_in_a_window_nobody_clicked_into(self):
        dialog = self.dialog
        self.app.setActiveWindow(dialog)
        self.assertIs(dialog.focusWidget(), dialog.view)
        self.import_plate()
        for action in dialog._add_actions[:2]:
            self.click(self.tool_button(action))
        self.click(self.tool_button(dialog.act_generate)); self.wait()
        self.assertIs(dialog.focusWidget(), dialog.view)
        self.space()
        self.assertTrue(dialog._preparing())
        self.wait()
        self.assertTrue(dialog._playing)
        camera = dialog.view.rot_x, dialog.view.rot_z
        self.space()
        self.assertFalse(dialog._playing)
        self.click(dialog.btn_play)                                    # by mouse, then paused with the key
        self.assertTrue(dialog._playing)
        self.space()
        self.assertFalse(dialog._playing)
        self.assertEqual((dialog.view.rot_x, dialog.view.rot_z), camera)
        # a saved job is opened: Space says why nothing plays, and leaves it alone
        dialog._save()
        dialog.close()
        entry = next(e for e in self.objects if e["type"] == "cam")
        self.window._open_cam_entry(entry)
        dialog = self.dialog = self.window._cam_dialog
        self.app.setActiveWindow(dialog)
        before = cam.state_key(cam.job_state(dialog.job))
        self.space()
        self.assertEqual(cam.state_key(cam.job_state(dialog.job)), before)
        self.assertEqual(len(dialog.job["operations"]), 2)
        self.assertIn("not calculated", dialog.status.text())
        QTest.keyClick(dialog, Qt.Key_F5); self.wait()
        self.space(); self.wait()
        self.assertTrue(dialog._playing)
        # another job in the same window
        dialog.tree.setFocus()
        dialog.load_job(cam.job_new())
        self.assertIs(dialog.focusWidget(), dialog.view)

    def test_no_button_waits_for_space(self):
        """No button of the toolbar takes the focus, and none gets it from a neighbour that is disabled or hidden."""
        self.four_operations()
        dialog = self.dialog
        dialog.resize(1710, 900)                       # (every button of the toolbar is seen)
        self.app.processEvents()
        actions = {*dialog._add_actions, *dialog._view_actions, dialog.act_new, dialog.act_generate, dialog.act_cut}
        buttons = [b for b in dialog.findChildren(QToolButton) if b.defaultAction() in actions]
        self.assertGreaterEqual(len(buttons), len(actions))
        for button in (*buttons, dialog.btn_close):
            self.assertEqual(button.focusPolicy(), Qt.NoFocus, button.toolTip())
        uids = lambda: [op["uid"] for op in dialog.job["operations"]]
        # Up becomes disabled at the top: Space must not press Down
        dialog._select(f"op:{uids()[1]}")
        dialog.btn_up.setFocus()
        order = [uids()[1], uids()[0], *uids()[2:]]
        self.space()
        self.assertEqual(uids(), order)
        self.assertFalse(dialog.btn_up.isEnabled())
        self.assertIs(dialog.focusWidget(), dialog.view)
        self.space()
        self.assertEqual(uids(), order)
        # what is typed counts when one of them is clicked, and Space does not press it again
        dialog._select(f"op:{order[2]}")
        dialog.view.setFocus()
        self.click(dialog.btn_remove)
        self.assertEqual(len(uids()), 3)
        self.space()
        self.assertEqual(len(uids()), 3)
        dialog._select(f"op:{order[0]}")
        self.type_only(dialog.forms["pocket"].fields["name"][1], "Typed")
        self.click(dialog.btn_duplicate)
        self.assertEqual([op["name"] for op in dialog.job["operations"]].count("Typed"), 1)
        self.assertEqual(len(uids()), 4)
        self.assertTrue(dialog.job["operations"][1]["name"].startswith("Typed"))
        # from a field to another page: no field or button there waits for Space
        dialog._select(f"op:{order[0]}")
        dialog.forms["pocket"].fields["stepdown"][1].setFocus()
        self.click(self.tool_button(dialog.act_machine))
        self.assertIs(dialog.focusWidget(), dialog.view)

    def test_space_after_cancel(self):
        self.four_operations()
        dialog = self.dialog
        self.app.setActiveWindow(dialog)
        def held(name):                                                # works until it is cancelled
            def work(*args, cancelled=None, **_more):
                cancelled = cancelled or args[-1]                      # (generate gets it without its name)
                while not cancelled():
                    time.sleep(0.002)
                raise gcode.Cancelled()
            return mock.patch.object(*name, work)
        with held((paths, "generate")):
            for keyboard in (False, True):
                QTest.keyClick(dialog, Qt.Key_F5)
                self.assertIsNotNone(dialog._worker)
                if keyboard:
                    dialog.btn_cancel.setFocus()
                    self.space()
                else:
                    self.click(dialog.btn_cancel)
                self.wait()
                self.assertEqual(dialog.status.text(), "Cancelled")
                self.assertFalse(dialog.btn_cancel.isVisible())
                self.assertIs(dialog.focusWidget(), dialog.view)
        self.space()
        self.assertTrue(dialog.isVisible())
        QTest.keyClick(dialog, Qt.Key_F5); self.wait()
        with held((cam.sim, "Playback")):
            self.space()
            self.assertTrue(dialog._preparing())
            self.click(dialog.btn_cancel); self.wait()
        self.assertFalse(dialog._playing)
        self.assertIs(dialog.focusWidget(), dialog.view)
        self.assertFalse(any(isinstance(dialog.focusWidget(), kind) for kind in (QPushButton, QToolButton)))
        self.space(); self.wait()                                      # after all
        self.assertIs(self.window._cam_dialog, dialog)
        self.assertTrue(dialog.isVisible() and dialog._playing)

    def test_shift_and_ctrl_space_leave_the_operations_alone(self):
        dialog = self.played(0.1)
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")
        dialog.tree.setFocus()
        for modifiers in (Qt.ShiftModifier, Qt.ControlModifier):
            self.space(modifiers)
            self.app.processEvents()
            self.assertTrue(all(op["enabled"] for op in dialog.job["operations"]))
            self.assertIsNotNone(dialog._play)

    def test_another_file_chosen_while_it_plays_stays(self):
        dialog = self.played(0.1)
        self.assertGreater(dialog.cb_program.count(), 1)
        dialog._play_pause()
        self.assertTrue(dialog._playing)
        last = dialog.cb_program.count() - 1
        dialog.cb_program.setFocus()
        dialog.cb_program.setCurrentIndex(last)
        dialog.cb_program.activated.emit(last)                         # as the list does after a click
        self.assertFalse(dialog._playing)
        for _ in range(20):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(dialog.cb_program.currentIndex(), last)
        self.assertEqual(dialog.txt_code.toPlainText(), dialog._programs[last]["text"])
        self.space()                                                   # and goes on
        self.assertTrue(dialog._playing)

    def test_comparison_and_what_is_hidden(self):
        dialog = self.played(1.0)
        view, sim = dialog.view, cam.sim
        self.assertTrue(view.part_hidden() and view.hide_paths)
        dialog._color_actions[sim.COMPARED].trigger()
        self.assertTrue(dialog._preparing())                           # in the worker, once
        self.wait()
        self.assertTrue(dialog._play.compared)
        texts = [text for _color, text in dialog.legend.rows]
        self.assertIn("Holding tab", texts)
        self.assertFalse(any("overhang" in text or "allow" in text for text in texts))
        kinds = np.unique(dialog._surface._class)
        self.assertFalse((kinds >= sim.FIRST_MORE).any(), kinds)       # a correct job: nothing over, nothing missing
        self.assertTrue(np.isin([sim.FIRST, sim.FIRST + 1, sim.FIRST + 2], kinds).all())
        dialog._go_to(0.0)
        self.assertTrue((dialog._surface._class >= sim.FIRST_MORE).any())
        self.assertFalse((dialog._surface._class >= sim.FIRST_LESS).any())
        dialog._color_actions[sim.OPERATION].trigger()
        self.assertIsNone(dialog._worker)
        self.assertIn("Pocket 1", [text for _color, text in dialog.legend.rows])
        dialog._color_actions[sim.MATERIAL].trigger()
        self.assertTrue(dialog.legend.isHidden())
        dialog.act_hide_part.trigger(); dialog.act_hide_paths.trigger()
        self.assertFalse(view.part_hidden() or view.hide_paths)
        # picking needs the part: the stock steps aside meanwhile
        dialog.act_hide_part.trigger()
        dialog._play_pause()
        dialog._set_pick("faces")
        self.assertFalse(dialog._playing or view.part_hidden())
        self.assertIsNone(view.cut_stock)
        dialog._set_pick(None)
        self.assertIsNotNone(view.cut_stock)
        # not wanted: it plays without the stock
        dialog.act_cut.trigger()
        self.assertIsNone(view.cut_stock)
        dialog._play_pause()
        self.assertTrue(dialog._playing)
        self.assertFalse(dialog.act_cut.isChecked())
        self.play_until(lambda: dialog._now > 1.0)
        dialog.act_cut.trigger()                                       # and shows the right moment again
        self.assertIsNotNone(view.cut_stock)
        self.assertEqual(dialog._play.time, dialog._now)

    def test_choosing_colours_shows_the_stock(self):
        self.four_operations()
        dialog, sim = self.dialog, cam.sim
        dialog._color_actions[sim.OPERATION].trigger()
        self.assertIn("not calculated", dialog.status.text())
        dialog._start(); self.wait()
        dialog._color_actions[sim.COMPARED].trigger()                  # nothing is prepared yet
        self.assertTrue(dialog._preparing()); self.wait()
        self.assertEqual((dialog._surface.kind, dialog._playing), (sim.COMPARED, False))
        self.assertTrue(dialog.act_cut.isChecked() and dialog.legend.rows)
        dialog.act_cut.trigger()                                       # switched off
        self.assertIsNone(dialog.view.cut_stock)
        dialog._color_actions[sim.OPERATION].trigger()
        self.assertTrue(dialog.act_cut.isChecked())
        self.assertIs(dialog.view.cut_stock, dialog._surface)
        self.assertEqual(dialog._surface.kind, sim.OPERATION)

    def test_the_line_below_the_slider_tells_what_is_missing_now(self):
        dialog = self.dialog
        said = lambda: dialog.lbl_move.text()
        self.assertEqual(said(), "Nothing to play yet: import a part, add operations, then Generate (F5)")
        self.import_plate()
        self.assertEqual(said(), "Nothing to play yet: add operations, then Generate (F5)")
        dialog._add_operation("face")
        self.assertIn("Face 1 is not calculated", said())
        dialog._add_operation("profile"); dialog._set_pick(None)
        self.assertIn("Face 1, Profile 1 are not calculated", said())
        self.tick_box(0)
        self.assertIn("play: Profile 1 is not calculated", said())
        self.tick_box(1)
        self.assertEqual(said(), "Nothing to play: no operation is ticked in the job")
        self.tick_box(0); self.tick_box(1)
        dialog.tree.topLevelItem(0).child(0).setCheckState(0, Qt.Unchecked)
        self.app.processEvents()
        self.assertEqual(said(), "Nothing to play: no part is ticked in the job")
        dialog._undo()
        dialog._start(); self.wait()
        dialog._go_to(20.0)
        self.assertIn("Face 1: X", said())
        dialog._select(f"op:{dialog.job['operations'][0]['uid']}")
        self.type(dialog.forms["face"].fields["name"][1], "Top")
        self.assertIn("Top: X", said())
        dialog.forms["face"].fields["name"][1].clearFocus()
        # what picking says goes when picking ends
        dialog.act_pick.trigger()
        self.assertIn("Click faces", dialog.status.text())
        QTest.keyClick(dialog.view, Qt.Key_Space); self.wait()
        self.assertTrue(dialog._playing)
        self.assertNotIn("Click faces", dialog.status.text())

    def test_pause_tells_the_moment_it_stands_at(self):
        """while it plays, a tool change is told for longer than it takes"""
        dialog = self.played()
        when = dialog._clock.changes[0][0]
        dialog.cb_speed.setCurrentIndex(cam.SPEEDS.index(20))
        dialog._go_to(when - 1.0)
        dialog._play_pause()
        self.play_until(lambda: dialog._now > when + 10.0)
        self.assertLess(dialog._now, when + 40.0)
        self.assertIn("Tool change", dialog.lbl_next.toolTip())        # (the text may be cut off)
        dialog._pause()
        self.assertIn("Next: ", dialog.lbl_next.toolTip())

    def test_a_click_beside_the_handle_goes_there(self):
        dialog = self.played(0.0)
        slider = dialog.slider
        slider.resize(600, slider.height())
        for part in (0.8, 0.25, 0.5):
            QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(int(part * slider.width()), slider.height() // 2))
            self.assertAlmostEqual(dialog._now / dialog._clock.duration, part, delta=0.02)
            self.assertAlmostEqual(dialog._play.time, dialog._now)
            self.assertFalse(slider.isSliderDown())
        QTest.mousePress(slider, Qt.LeftButton, pos=QPoint(100, slider.height() // 2))
        self.assertTrue(slider.isSliderDown())                         # it can be dragged on from there
        QTest.mouseRelease(slider, Qt.LeftButton, pos=QPoint(100, slider.height() // 2))

    def test_lines_without_a_time_of_their_own(self):
        """the first lines of a program, the last ones, and those around a tool change"""
        self.four_operations()
        dialog = self.dialog
        for split in ("tool", "pause"):
            dialog.job["output"].update(split=split, tool_change=[1.0, 2.0])
            dialog._changed()
            dialog._start(); self.wait()
            self.assertEqual(len(dialog._programs), 3 if split == "tool" else 1)
            uids, clock = [op["uid"] for op in dialog.job["operations"]], dialog._clock
            def click(index, line):
                dialog.cb_program.setCurrentIndex(index)
                dialog.txt_code.moveCursor(QTextCursor.End if line == 1 else QTextCursor.Start)
                dialog.txt_code.setTextCursor(QTextCursor(dialog.txt_code.document().findBlockByNumber(line - 1)))
                return dialog.view.tool_marker
            starts = {place: start for place, start, _end in clock.operations}
            if split == "tool":
                for index, place in ((0, 0), (1, 2), (2, 3)):
                    for line in (1, 5, 10):                            # above the first place, with its own tool
                        tip, tool = click(index, line)
                        self.assertAlmostEqual(dialog._now, starts[place])
                        self.assertEqual(tool, dialog._results[uids[place]]["tool"])
                for index, place in ((0, 1), (1, 2)):
                    count = dialog.txt_code.document().blockCount() if click(index, 1) else 0
                    for line in range(count - 4, count):               # G0 Z10, M5, M30: up from its last place
                        tip, tool = click(index, line)
                        last = np.array(dialog._results[uids[place]]["moves"][-1][1:3])
                        np.testing.assert_allclose(tip[:2], last, atol=1e-3)
                        self.assertEqual(tool, dialog._results[uids[place]]["tool"])
                click(2, 1)
                click(2, dialog.txt_code.document().blockCount() - 1)
                self.assertEqual(dialog._now, clock.duration)
                continue
            texts = dialog.txt_code.toPlainText().split("\n")
            stops = [k for k, text in enumerate(texts, 1) if text == "M0"]
            self.assertEqual(len(stops), 2)
            for stop, old, new in zip(stops, (1, 2), (2, 3)):
                last = np.array(dialog._results[uids[old]]["moves"][-1][1:3])
                up = max(k for k, text in enumerate(texts[:stop], 1) if text == "G0 Z10")
                for line in (up, up + 2, stop):
                    tip, tool = click(0, line)
                    np.testing.assert_allclose(tip[:2], last, atol=1e-3)
                    self.assertEqual(tool, dialog._results[uids[old]]["tool"])
                for line in (stop + 1, stop + 3):                      # the new tool is in
                    tip, tool = click(0, line)
                    np.testing.assert_allclose(tip[:2], dialog._results[uids[new]]["start"][:2], atol=1e-6)
                    self.assertEqual(tool, dialog._results[uids[new]]["tool"])

    def test_a_failed_operation_is_left_out_and_named(self):
        self.four_operations()
        dialog = self.dialog
        dialog.job["operations"][1]["geometry"] = [hole(6, 6)]         # 6 mm mill, 5 mm hole
        dialog._changed()
        dialog._start(); self.wait()
        dialog._play_pause(); self.wait()
        self.assertTrue(dialog._playing)
        name = dialog.job["operations"][1]["name"]
        self.assertIn(f"Without {name}: no toolpath", dialog.status.text())
        dialog._go_to(dialog._clock.duration)
        self.assertIn(f"Without {name}", dialog.lbl_next.toolTip())
        self.assertEqual(len(dialog._clock.operations), 3)
        for op in dialog.job["operations"]:                            # nothing at all
            op["enabled"] = op["name"] == name
        dialog._changed()
        self.assert_nothing_plays()
        dialog._start(); self.wait()
        dialog._play_pause()
        self.assertIn("no operation has a toolpath", dialog.status.text())

    def test_cancelled_preparation(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start(); self.wait()
        def slow(*_args, cancelled=None, **_more):
            while not cancelled():
                time.sleep(0.005)
            raise gcode.Cancelled()
        with mock.patch.object(cam.sim, "Playback", slow):
            dialog._play_pause()
            self.app.processEvents()
            dialog.btn_cancel.click()
            self.wait()
        self.assertEqual(dialog.status.text(), "Cancelled")
        self.assert_nothing_plays()
        self.assertTrue(dialog.btn_play.isEnabled() and dialog.slider.isEnabled())
        dialog._play_pause(); self.wait()
        self.assertTrue(dialog._playing)
        with mock.patch.object(cam.sim.Playback, "prepare_comparison", lambda *_args: slow(cancelled=_args[2])):
            dialog._color_actions[cam.sim.COMPARED].trigger()
            self.app.processEvents()
            dialog.btn_cancel.click()
            self.wait()
        self.assertEqual(dialog._stock_kind(), cam.sim.MATERIAL)       # the colours it can show
        self.assertIsNotNone(dialog.view.cut_stock)
        with mock.patch.object(cam.sim, "Playback", side_effect=ValueError("no way")):
            dialog._drop_play()
            dialog._play_pause(); self.wait()
        self.assertEqual(self.boxes.said[-1][1], "Playback not possible")
        self.assert_nothing_plays()
        # the window is closed while it is prepared, and while it plays
        dialog._play_pause()
        self.boxes.answers["Unsaved CAM job"] = QMessageBox.Discard
        dialog.close()
        self.assertIsNone(self.window._cam_dialog)
        self.assertFalse(dialog._playing or dialog._play_timer.isActive())

    def test_change_makes_outdated(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start(); self.wait()
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")
        self.type(dialog.forms["pocket"].fields["floor_allowance"][1], "0.5")
        self.assertEqual([dialog._is_current(op) for op in dialog.job["operations"]], [True, False, True, True])
        self.assertEqual(dialog.txt_code.toPlainText(), "")
        self.assertEqual(dialog._programs_key == dialog._program_key(), False)
        dialog._undo()
        self.assertTrue(dialog._all_current())
        self.assertNotEqual(dialog.txt_code.toPlainText(), "")

    def export(self, name="plate.nc"):
        with mock.patch.object(QFileDialog, "getSaveFileName",
                               staticmethod(lambda *a, **k: (os.path.join(self.folder, name), ""))):
            self.dialog.act_export.trigger()
            self.wait()
        return sorted(f for f in os.listdir(self.folder) if f.endswith(".nc"))

    def test_export_checks_and_writes_what_is_shown(self):
        self.four_operations()
        dialog = self.dialog
        files = self.export()
        self.assertEqual(files, ["plate_1_T7.nc", "plate_2_T21.nc", "plate_3_T7.nc"])
        self.assertIsNotNone(dialog._issues)
        for program, name in zip(dialog._programs, files):
            text = Path(self.folder, name).read_text(encoding="ascii")
            self.assertEqual(text, program["text"])
            self.assertEqual(gcode.interpret(text).errors, [])
            self.assertTrue(text.rstrip().endswith("M30"))
        self.assertIn("dry run", self.boxes.said[-1][2])
        # the surface to touch for the second tool is the faced one, 1 mm lower than the zero
        self.assertIn("plate_2_T21.nc: that surface is Z -1.00, not 0", self.boxes.said[-1][2])
        self.assertNotIn("plate_1_T7.nc: that", self.boxes.said[-1][2])
        # the same name again with one program less: asks, writes and names the file left over
        dialog._select(f"op:{dialog.job['operations'][3]['uid']}")
        dialog._remove_selected()
        self.boxes.said.clear()
        self.export()
        self.assertTrue(any(kind == "question" and "Replace them?" in text for kind, _t, text in self.boxes.said))
        self.assertIn("plate_3_T7.nc", self.boxes.said[-1][2])

    def test_errors_and_refused_warnings_are_not_exported(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("pocket")
        self.look(6, 6)
        op = dialog._operation()
        op["tool"] = dialog._use_tool("flat-6")["uid"]
        dialog._changed()
        self.assertEqual(self.export(), [])
        self.assertEqual(self.boxes.said[-1][0], "critical")
        dialog._remove_selected()
        dialog._add_operation("drill")                                 # goes into the table: a warning
        self.look(6, 6)
        self.boxes.answers["Export G-code"] = QMessageBox.No
        self.assertEqual(self.export(), [])
        self.assertEqual(self.boxes.said[-1][0], "warning")
        self.assertIn("Not exported", dialog.status.text())

    def test_message_leads_to_its_operation(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start("check"); self.wait()
        row = next(k for k, item in enumerate(dialog._shown_issues) if item["code"] == "table")
        item = dialog._shown_issues[row]
        dialog._on_message_clicked(dialog.list_messages.item(row))
        self.assertEqual(dialog._selected, f"op:{item['op']}")
        self.assertIsNotNone(dialog.view.tool_marker)
        self.assertEqual(dialog.tabs.tabText(1).split("(")[0].strip(), "Messages")

    def test_places_in_messages_are_those_of_the_gcode(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("pocket")
        dialog._operation()["geometry"] = [dict(hole(10.0, 20.0), d=30.0)]       # there is none
        dialog._changed()
        dialog._start(); self.wait()
        self.assertIn("X 20.00 Y 30.00", dialog.list_messages.item(0).text())    # stock from -10, -10
        self.assertEqual(dialog._work_text("no place, 6 mm, x 5 is alone"), "no place, 6 mm, x 5 is alone")

    def test_cancel(self):
        self.four_operations()
        dialog = self.dialog
        def slow(job, op, geometry, progress=None, cancelled=None):
            while not cancelled():
                time.sleep(0.005)
            raise paths.Cancelled()
        with mock.patch.object(paths, "generate", slow):
            dialog._start()
            self.app.processEvents()
            dialog.btn_cancel.click()
            self.wait()
        self.assertEqual(dialog._results, {})
        self.assertEqual(dialog.status.text(), "Cancelled")
        self.assertTrue(dialog.act_generate.isEnabled())

    def test_source_changed_and_updated(self):
        self.four_operations()
        dialog = self.dialog
        dialog._save()
        self.objects[0].update({key: value for key, value in project_object(plate(depth=6.5), "Plate").items()
                                if key not in ("tree_item", "visible")})
        self.app.sendEvent(dialog, QEvent(QEvent.WindowActivate))       # the user comes back to the window
        self.assertIn("source", [item["code"] for item in dialog._shown_issues])
        dialog._update_sources()
        self.assertNotIn("source", [item["code"] for item in dialog._all_issues()])
        self.assertAlmostEqual(dialog.job["operations"][1]["geometry"][0]["signature"][2], 5.5, places=3)
        self.assertTrue(dialog.has_unsaved_changes())

    def test_update_gives_the_holes_their_new_depth(self):
        self.four_operations()
        dialog = self.dialog
        thick = m3.Manifold.cube([80, 50, 20]) - m3.Manifold.cylinder(60, 2.5, 2.5, 64).translate([*HOLES[0], -4])
        self.objects[0].update({key: value for key, value in project_object(thick, "Plate").items()
                                if key not in ("tree_item", "visible")})
        dialog._update_sources()
        holes = [ref for ref in dialog.job["operations"][2]["geometry"]]
        self.assertEqual(sorted(round(hole["top"], 3) for hole in holes), [12.0, 12.0, 12.0, 20.0])
        self.assertIn("4 picked face(s) or hole(s) no longer exist", dialog.status.text())

    def test_undone_removal_needs_no_new_calculation(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start("paths"); self.wait()
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")
        dialog._remove_selected()
        self.assertNotIn("Pocket 1", [op["name"] for op, _path in dialog._shown_toolpaths()])
        dialog._undo()
        self.assertTrue(dialog._all_current())

    def test_upside_down(self):
        self.four_operations()
        dialog = self.dialog
        dialog._start(); self.wait()
        combo = dialog.forms["stock"].fields["setup.up"][1]
        combo.setCurrentIndex(combo.findData("-Z"))
        self.assertEqual(dialog.job["setup"]["up"], "-Z")
        self.assertFalse(dialog._all_current())
        self.assertEqual(dialog._shown_toolpaths(), [])                # they lie beside the part now
        dialog._start("check"); self.wait()
        drill = dialog._results[dialog.job["operations"][2]["uid"]]
        self.assertFalse([m for m in drill["messages"] if m[0] == "error"])
        self.assertEqual({(round(m[1]), round(m[2])) for m in drill["moves"] if m[0] == "line"},
                         {(round(x), round(-y)) for x, y in HOLES})
        pocket = dialog._results[dialog.job["operations"][1]["uid"]]
        self.assertTrue([m for m in pocket["messages"] if m[0] == "error"])      # its floor looks down

    def test_sketch_circles_and_points(self):
        self.import_plate()
        sketch = cad.Sketch("XY", "marks")
        centre, point = cad.Vertex(40, -20), cad.Vertex(6, 25)
        sketch.vertices.append(centre)
        sketch.circles.append(cad.Circle(centre, 3.0))
        sketch.points_free.append(point)
        entry = {"type": "sketch", "name": "marks", "parent": None, "face": None, "visible": True, "sketch": sketch,
                 "tree_item": None}
        self.objects.append(entry)
        dialog = self.dialog
        dialog._add_operation("drill")
        dialog._add_sketch(entry, None)
        op = dialog._operation()
        self.assertEqual(cam.job_tool(dialog.job, op["tool"])["diameter"], 6.0)      # circle of 6 mm
        self.assertEqual([s["name"] for s in dialog.job["sketches"]], ["marks"])
        op.update(bottom="value", depth=4.0)
        dialog._changed()
        dialog._start(); self.wait()
        low = {(round(m[1]), round(m[2])): m[3] for m in dialog._results[op["uid"]]["moves"] if m[0] == "line"}
        self.assertEqual(low, {(40, -20): 8.0, (6, 25): 8.0})          # part top 12 - 4
        self.objects.remove(entry)
        dialog._refresh_status()
        self.assertEqual(dialog._sketch_state["marks"], "missing")

    def sketch_entry(self, name, *circles):
        sketch = cad.Sketch("XY", name)
        for x, y, r in circles:
            centre = cad.Vertex(x, y)
            sketch.vertices.append(centre)
            sketch.circles.append(cad.Circle(centre, r))
        entry = {"type": "sketch", "name": name, "parent": None, "face": None, "visible": True, "sketch": sketch,
                 "tree_item": None}
        self.objects.append(entry)
        return entry

    def test_sketch_pocket_in_the_solid_part_is_exported_after_a_warning(self):
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("P", (12, 25, 7))
        dialog._add_operation("pocket")
        dialog._add_sketch(entry, None)
        op = dialog._operation()
        self.assertEqual(self.export(), [])                            # automatic depth: there is no floor
        self.assertIn("choose Depth and enter how deep to cut", self.boxes.said[-1][2])
        dialog._on_operation_edited("bottom", "value"); dialog._on_operation_edited("depth", 5.0)
        self.boxes.answers["Export G-code"] = QMessageBox.No
        self.assertEqual(self.export(), [])
        self.assertIn("Pocket 1: cuts 5.00 mm deep into the solid part where the sketch 'P' says so",
                      self.boxes.said[-1][2])
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertEqual(len(self.export()), 1)
        dialog._results[op["uid"]]["moves"] = [
            m if m[0] == "dwell" else (m[0], m[1] + 0.3) + m[2:4] + ((m[4] + 0.3,) + m[5:] if m[0] == "arc" else m[4:])
            for m in dialog._results[op["uid"]]["moves"]]
        dialog._start("check"); self.wait()
        self.assertIn(("error", "gouge"), {(i["severity"], i["code"]) for i in dialog._shown_issues})

    def sketch_pocket(self, depth=5.0):
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("P", (12, 25, 7))
        dialog._add_operation("pocket"); dialog._add_sketch(entry, None)
        dialog._on_operation_edited("bottom", "value"); dialog._on_operation_edited("depth", depth)
        return dialog._operation()

    def moved(self):
        return [i["text"] for i in self.dialog._all_issues() if i["code"] == "moved"]

    def test_a_turned_part_asks_again_for_cuts_of_their_own_depth(self):
        """Nothing in the part stops them when another side is on top."""
        op, dialog = self.sketch_pocket(), self.dialog
        self.assertEqual(len(self.export()), 1)
        dialog._on_stock_edited("setup.turn", 90)                      # the same side
        self.assertEqual(self.moved(), [])
        dialog._on_stock_edited("setup.up", "-Z")
        self.assertIn("Pocket 1 cuts a sketch to its own depth, now from the side -Z", dialog.status.text())
        self.assertEqual(len(self.moved()), 1)
        self.assertIn("side on top +Z → -Z", self.moved()[0])
        # there and back again: as before
        dialog._on_stock_edited("setup.up", "+X"); dialog._on_stock_edited("setup.up", "+Z")
        self.assertEqual((self.moved(), [o for o in dialog.job["operations"] if "moved" in o]), ([], []))
        dialog._on_stock_edited("setup.up", "+X"); dialog._on_stock_edited("setup.up", "-Z")
        self.assertIn("side on top +Z → -Z", self.moved()[0])
        # kept in the file, asked at the export, and quiet only after a program was written
        again = cam.job_from_data(json.loads(json.dumps(cam.job_to_data(dialog.job), default=cad._json_default)))
        self.assertEqual([o.get("moved") for o in again["operations"]], [o.get("moved") for o in dialog.job["operations"]])
        self.boxes.answers["Export G-code"] = QMessageBox.No
        before = len(self.boxes.said)
        self.export()                                                  # (the file of the other side is still there)
        self.assertEqual((len(self.boxes.said) - before, dialog.status.text()), (1, "Not exported"))
        self.assertIn("now goes into the part from the side -Z, before it was +Z", self.boxes.said[-1][2])
        self.assertIn("so, from the side -Z", self.boxes.said[-1][2])
        self.assertEqual(len(self.moved()), 1)
        dialog._undo(); self.assertIn("+Z → +X", self.moved()[0])
        dialog._redo(); self.assertIn("+Z → -Z", self.moved()[0])
        dialog._on_operation_edited("bottom", "auto", op["uid"])       # follows the part again: nothing to ask
        self.assertEqual(self.moved(), [])
        dialog._on_operation_edited("bottom", "value", op["uid"])
        self.assertEqual(len(self.moved()), 1)
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertEqual(len(self.export()), 1)
        self.assertEqual(self.moved(), [])

    def test_update_says_when_the_part_lies_elsewhere_under_a_sketch(self):
        op, dialog = self.sketch_pocket(), self.dialog
        solid = plate()
        def update(new):
            cam.forget_moved(cam.job_operation(dialog.job, op["uid"]), everything=True)      # (as after an export)
            self.objects[0].update({key: value for key, value in project_object(new, "Plate").items()
                                    if key not in ("tree_item", "visible")})
            dialog._update_sources()
            return dialog.status.text(), self.moved()
        self.assertEqual(update(solid)[1], [])
        for new, text in ((solid.translate([15, 0, 0]), "15.00 mm aside"),
                          (solid.translate([15, 0, 0]), None),
                          (solid, "15.00 mm aside"),
                          (solid.translate([0, 0, 2]), "its top 2.00 mm higher"),
                          (solid, "its top 2.00 mm lower"),
                          (solid - m3.Manifold.cylinder(20, 1.5, 1.5, 32).translate([12, 25, -1]), "another surface on "),
                          (solid, "another surface on "),
                          (solid + m3.Manifold.cube([5, 5, 12]).translate([79, 0, 0]), None)):    # far away from it
            status, moved = update(new)
            if text is None:
                self.assertEqual((moved, "Check the place" in status), ([], False))
                continue
            self.assertIn("Check the place of Pocket 1 (part under the sketch: " + text, status)
            self.assertEqual(len(moved), 1)
            self.assertIn("The part does not lie below the sketch as it did when this operation was last exported or its "
                          f"geometry was picked ({text}", moved[0])
        # moved together with its sketch it is only the sketch that is named
        update(solid)
        next(o for o in self.objects if o["name"] == "P")["sketch"].circles[0].center.x += 15
        self.assertIn("contour of the sketch 'P'", " ".join(update(solid.translate([15, 0, 0]))[1]))
        self.assertEqual(len(self.moved()), 1)
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertTrue(self.export())
        self.assertEqual(self.moved(), [])

    def test_cuts_into_the_solid_part_are_drawn_through_it(self):
        op, dialog = self.sketch_pocket(), self.dialog
        dialog._select("stock"); dialog._add_operation("profile")      # beside the part: nothing hides it
        dialog._start(); self.wait()
        layers, timeline = dialog.view._layers, dialog._timeline
        pocket = np.flatnonzero((timeline["ops"] == [o["uid"] for o, _ in dialog._shown_toolpaths()].index(op["uid"])) &
                                (timeline["codes"] != cam.CODE_RAPID))
        self.assertTrue(layers["inside"]["inside"] and layers["region"]["inside"])
        self.assertFalse(layers["feed"]["inside"])
        self.assertEqual(layers["inside"]["order"].tolist(), pocket.tolist())        # (cut off by the slider as well)
        self.assertAlmostEqual(float(layers["region"]["box"][0][2]), 7.0, 5)
        dialog._show_move(int(pocket[len(pocket) // 2]))
        self.assertTrue(dialog.view.tool_inside)
        dialog._show_move(int(np.flatnonzero(timeline["ops"] != timeline["ops"][pocket[0]])[40]))
        self.assertFalse(dialog.view.tool_inside)
        cam.job_operation(dialog.job, op["uid"])["enabled"] = False
        dialog._changed()
        self.assertFalse({"inside", "region"} & set(dialog.view._layers))

    def test_sketches_that_exchange_their_names(self):
        """After Update both operations are named, and exported only with that warning."""
        self.import_plate()
        dialog = self.dialog
        one, two = self.sketch_entry("one", (12, 25, 5)), self.sketch_entry("two", (68, 25, 7))
        for entry in (one, two):
            dialog._select("stock")
            dialog._add_operation("pocket"); dialog._add_sketch(entry, None)
            dialog._operation().update(bottom="value", depth=3.0)
        dialog._changed(); dialog._save()
        moved = lambda: [(i["severity"], dialog.job["operations"].index(cam.job_operation(dialog.job, i["op"])))
                         for i in dialog._all_issues() if i["code"] == "moved"]
        dialog._update_sources()
        self.assertEqual((moved(), "Check" in dialog.status.text()), ([], False))
        one["sketch"].circles[0].radius += 0.2                         # a small correction needs no question
        dialog._update_sources()
        self.assertEqual(moved(), [])
        one["name"], two["name"] = "two", "one"
        dialog._update_sources()
        text = dialog.status.text()
        self.assertIn("Check the sketch contour of Pocket 1 (sketch one now 56.00 mm aside, 9.995 × 9.998 → 14 × 14 mm)", text)
        self.assertIn("Pocket 2 (sketch two now 56.00 mm aside", text)
        self.assertEqual(moved(), [("warning", 0), ("warning", 1)])
        # the reminder survives saving and is no change by itself
        dialog._save()
        again = cam.job_from_data(json.loads(json.dumps(cam.job_to_data(dialog.job), default=cad._json_default)))
        self.assertEqual([op["moved"] for op in again["operations"]], [op["moved"] for op in dialog.job["operations"]])
        self.boxes.answers["Export G-code"] = QMessageBox.No
        self.assertEqual(self.export(), [])
        self.assertIn("The contour of the sketch 'one' is not what it was when this operation was last exported or its "
                      "geometry was picked (56.00 mm aside", self.boxes.said[-1][2])
        self.assertEqual(len(moved()), 2)
        dialog._undo()                                                 # as before the update
        self.assertEqual(moved(), [])
        dialog._redo()
        self.assertEqual(len(moved()), 2)
        dialog._select(f"op:{dialog.job['operations'][1]['uid']}")     # chosen again: done
        dialog._add_sketch(one, None); dialog._add_sketch(one, None)
        self.assertEqual(moved(), [("warning", 0)])
        dialog._save()
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertTrue(self.export())
        self.assertEqual((moved(), dialog.has_unsaved_changes()), ([], False))

    def test_a_sketch_read_again_for_another_operation(self):
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("S", (12, 25, 5), (68, 25, 5))
        for loop in (0, 1):
            dialog._select("stock")
            dialog._add_operation("pocket"); dialog._add_sketch(entry, loop)
        for circle in entry["sketch"].circles:
            circle.center.y += 4.0
        dialog._select("stock"); dialog._add_operation("drill"); dialog._add_sketch(entry, None)
        self.assertEqual([sorted(op.get("moved") or ()) for op in dialog.job["operations"]],
                         [["contour of the sketch 'S'"]]*2 + [[]])

    # -- what was confirmed last
    def outline_entry(self, name, *polygons):
        """A sketch of closed polygons."""
        entry = self.sketch_entry(name)
        self.redraw(entry, *polygons)
        return entry

    @staticmethod
    def redraw(entry, *polygons):
        sketch = cad.Sketch("XY", entry["name"])
        for points in polygons:
            corners = [cad.Vertex(*point) for point in points]
            sketch.vertices += corners
            sketch.segments += [cad.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
        entry["sketch"] = sketch

    def own_pocket(self, entry, depth=3.0):
        dialog = self.dialog
        dialog._select("stock"); dialog._add_operation("pocket"); dialog._add_sketch(entry, None)
        dialog._on_operation_edited("bottom", "value"); dialog._on_operation_edited("depth", depth)
        return dialog._operation()["uid"]

    def saved_and_read(self):
        """The job as it comes back from the project file."""
        dialog = self.dialog
        dialog.job = cam.job_from_data(json.loads(json.dumps(cam.job_to_data(dialog.job), default=cad._json_default)))
        self.window._cam_job = dialog.job
        dialog._refresh_all()

    def test_a_contour_of_another_shape_is_told(self):
        """Mirrored it has the same box and area, but something else is cut."""
        self.import_plate()
        shape = [(4, 14), (22, 14), (22, 22), (12, 22), (12, 40), (4, 40)]
        entry = self.outline_entry("L", shape)
        self.own_pocket(entry)
        self.dialog._update_sources()
        self.assertEqual(self.moved(), [])
        self.redraw(entry, [(x, y + 0.3) for x, y in shape])           # a small correction needs no question
        self.dialog._update_sources()
        self.assertEqual(self.moved(), [])
        self.redraw(entry, [(26 - x, y) for x, y in shape][::-1])
        self.dialog._update_sources()
        self.assertEqual(len(self.moved()), 1)
        self.assertIn("another shape, 288 mm² differ, up to 10.00 mm", self.moved()[0])
        self.assertIn("another shape", self.dialog.status.text())
        self.redraw(entry, shape)                                      # drawn back: nothing to ask
        self.dialog._update_sources()
        self.assertEqual(self.moved(), [])
        # an island on the other side as well
        ring = [(4, 4), (34, 4), (34, 44), (4, 44)]
        self.redraw(entry, ring, [(8, 8), (14, 8), (14, 14), (8, 14)])
        self.dialog._update_sources()
        cam.forget_moved(self.dialog.job["operations"][0], everything=True)
        self.redraw(entry, ring, [(24, 8), (30, 8), (30, 14), (24, 14)])
        self.dialog._update_sources()
        self.assertIn("16.00 mm aside", self.moved()[0])

    def test_many_small_moves_count_together(self):
        """What is asked is what has changed since the user has seen it, not since the last Update."""
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("P", (12, 25, 7))
        self.own_pocket(entry)
        for step in range(1, 5):
            entry["sketch"].circles[0].center.x += 0.3
            dialog._update_sources()
            if step == 2:
                self.saved_and_read()
            self.assertEqual(["1.20 mm aside" in text or "0.90 mm aside" in text or "0.60 mm aside" in text
                              for text in self.moved()], [True] * (step > 1), step)
        self.assertIn("(1.20 mm aside)", self.moved()[0])
        dialog._update_sources()                                       # again, with nothing changed
        self.assertIn("(1.20 mm aside)", self.moved()[0])
        entry["name"] = "Q"
        self.window._cam_follow_rename(entry, "P", "Q")
        self.assertIn("The contour of the sketch 'Q' is not", self.moved()[0])
        entry["sketch"].circles[0].center.x -= 1.2
        dialog._update_sources()
        self.assertEqual((self.moved(), [key for key in ("moved", "confirmed") if key in dialog.job["operations"][0]]),
                         ([], []))
        # the same for the part under the sketch
        solid = plate()
        def update(new):
            self.objects[0].update({key: value for key, value in project_object(new, "Plate").items()
                                    if key not in ("tree_item", "visible")})
            dialog._update_sources()
        for shift in (0.3, 0.6, 0.9):
            update(solid.translate([shift, 0, 0]))
            self.saved_and_read()
        self.assertIn("(0.90 mm aside)", self.moved()[0])
        update(solid.translate([0.9, 0, 1.0]))
        self.assertIn("(0.90 mm aside, its top 1.00 mm higher)", self.moved()[0])
        dialog._on_stock_edited("setup.turn", 90)                      # looked at from another side of the table
        dialog._update_sources()
        self.assertIn("(0.90 mm aside, its top 1.00 mm higher)", self.moved()[0])
        dialog._on_stock_edited("setup.turn", 0)
        update(solid)
        self.assertEqual(self.moved(), [])
        # a program was written: from now on that is what was seen
        update(solid.translate([2, 0, 0]))
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertTrue(self.export())
        self.assertEqual(self.moved(), [])
        update(solid.translate([2.3, 0, 0]))
        self.assertNotIn("aside", " ".join(self.moved()))
        update(solid)
        self.assertIn("(2.00 mm aside)", self.moved()[0])

    def test_a_picked_face_is_compared_with_the_picked_one(self):
        """Up and down with the part is a question about the depth, not about exchanged names."""
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("pocket"); self.look(30, 25, 6.0); dialog._set_pick(None)
        base = m3.Manifold.cube([80, 50, 12])
        def update(floor):
            solid = plate() + m3.Manifold.cube([50, 30, 6 + floor]).translate([15, 10, 0]) if floor > 0 else plate()
            self.objects[0].update({key: value for key, value in project_object(solid, "Plate").items()
                                    if key not in ("tree_item", "visible")})
            dialog._update_sources()
        self.assertGreater(base.volume(), plate().volume())
        op = dialog.job["operations"][0]
        old = op["geometry"][0]["signature"]
        for floor in (0.5, 1.0, 1.5):
            update(floor)
        if op["geometry"][0]["signature"] != old:
            self.assertEqual(len(self.moved()), 1)
            self.assertIn("it is 1.50 mm higher now", self.moved()[0])
            self.assertNotIn("exchanged", self.moved()[0])
        update(0)
        self.assertEqual(self.moved(), [])

    def test_several_picked_faces_keep_their_own_state(self):
        """An Update can give a picked face the number another one had, whatever order they were picked in."""
        def solid(higher=0.0, more=False, without=()):
            part = m3.Manifold.cube([120, 50, 12 + higher])
            for x in (30, 60, 90):
                if x not in without:
                    part -= m3.Manifold.cube([20, 20, 40]).translate([x, 15, 6 + higher])
            return part - m3.Manifold.cube([10, 10, 40]).translate([105, 3, 9 + higher]) if more else part
        dialog = self.dialog
        source = project_object(solid(), "Row")
        self.objects.append(source)
        with mock.patch.object(dialog, "_choose", lambda title, text, labels: [len(labels) - 1]):
            dialog._import_project_parts()
        def update(*args, **kwargs):
            source.update({key: value for key, value in project_object(solid(*args, **kwargs), "Row").items()
                           if key not in ("tree_item", "visible")})
            dialog._update_sources()
            return cam.job_operation(dialog.job, uid).get("moved")
        for order in ((40, 70, 100), (100, 70, 40), (70, 100, 40)):
            dialog._select("stock"); dialog._add_operation("pocket")
            for x in order:
                self.look(x, 25, 6.0)
            dialog._set_pick(None)
            uid = dialog._operation()["uid"]
            numbers = lambda: [ref["face"] for ref in cam.job_operation(dialog.job, uid)["geometry"]]
            before = numbers()
            self.assertEqual(len(before), 3)
            self.assertEqual(update(0.5, True), {"picked face": "0.50 mm higher"}, order)
            self.assertTrue(set(before) & set(numbers()) and before != numbers())
            self.assertEqual(dialog.status.text().count(cam.job_operation(dialog.job, uid)["name"] + " "), 1)
            entries = cam.job_operation(dialog.job, uid)["confirmed"]
            self.assertEqual([round(entry["signature"][0]) for entry in entries], list(order))
            self.assertEqual([entry["face"] for entry in entries], numbers())
            self.saved_and_read()
            self.assertEqual(update(1.0, False), {"picked face": "1.00 mm higher"})
            self.assertIsNone(update(), order)
            self.assertNotIn("confirmed", cam.job_operation(dialog.job, uid))
            # one of them is gone for a while and keeps its old number, which now belongs to another one
            update(0.5, True, without=(90,))
            self.assertEqual(update(0.5, True), {"picked face": "0.50 mm higher"}, order)
            self.assertIsNone(update(), order)
            dialog.job["operations"].clear()

    def test_marks_of_an_older_version_stay(self):
        op = self.sketch_pocket()
        data = json.loads(json.dumps(cam.job_to_data(self.dialog.job), default=cad._json_default))
        data["operations"][0]["moved"] = {"contour of the sketch 'P'": "3.00 mm aside"}
        data["operations"][0]["confirmed"] = [{"source": "sketch", "name": "P"}, 5, {"source": "part", "up": "+Z"}]
        self.dialog.job = self.window._cam_job = cam.job_from_data(data)
        self.dialog._refresh_all()
        self.dialog._update_sources()
        self.assertEqual(len(self.moved()), 1)
        next(o for o in self.objects if o["name"] == "P")["sketch"].circles[0].center.x += 2
        self.dialog._update_sources()
        self.assertIn("(3.00 mm aside; 2.00 mm aside)", self.moved()[0])
        self.assertEqual(op["uid"], self.dialog.job["operations"][0]["uid"])

    def test_parts_that_come_and_go(self):
        """The depth of a sketch counts from the top of the visible parts."""
        op, dialog = self.sketch_pocket(), self.dialog
        self.objects.append(project_object(m3.Manifold.cube([10, 10, 20]).translate([90, 0, 0]), "Tower"))
        with mock.patch.object(dialog, "_choose", lambda title, text, labels: [len(labels) - 1]):
            dialog._import_project_parts()
        self.assertEqual([c["name"] for c in dialog.job["components"]], ["Plate", "Tower"])
        self.assertIn("its top 8.00 mm higher", self.moved()[0])
        self.assertIn("Check the place of Pocket 1", dialog.status.text())
        def show(index, on):
            group = next(dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())
                         if dialog.tree.topLevelItem(i).data(0, Qt.UserRole) == "parts")
            group.child(index).setCheckState(0, Qt.Checked if on else Qt.Unchecked)
            self.app.processEvents()
        show(1, False)
        self.assertEqual((self.moved(), dialog.job["components"][1]["visible"]), ([], False))
        show(1, True)
        self.assertEqual(len(self.moved()), 1)
        show(0, False); show(1, False); show(1, True)                  # (nothing visible in between)
        self.assertIn("its top 8.00 mm higher", self.moved()[0])
        show(1, False); show(0, True)
        self.assertEqual(self.moved(), [])
        dialog._show_all()
        self.assertEqual(len(self.moved()), 1)
        dialog._undo()
        self.assertEqual(self.moved(), [])
        dialog._redo()
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        self.assertTrue(self.export())
        self.assertEqual(self.moved(), [])
        self.boxes.answers["Remove"] = QMessageBox.Yes
        dialog._select("part:1"); dialog._remove_selected()
        self.assertIn("its top 8.00 mm lower", self.moved()[0])
        self.assertIn("Check the place of Pocket 1", dialog.status.text())
        # a part of the same height beside it changes nothing for the operation
        cam.forget_moved(cam.job_operation(dialog.job, op["uid"]), everything=True)
        self.objects.append(project_object(m3.Manifold.cube([10, 10, 12]).translate([90, 0, 0]), "Block"))
        with mock.patch.object(dialog, "_choose", lambda title, text, labels: [len(labels) - 1]):
            dialog._import_project_parts()
        self.assertEqual(self.moved(), [])

    def show_part(self, index, on):
        tree = self.dialog.tree
        group = next(tree.topLevelItem(i) for i in range(tree.topLevelItemCount())
                     if tree.topLevelItem(i).data(0, Qt.UserRole) == "parts")
        group.child(index).setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        self.app.processEvents()

    def import_block(self, height, name):
        self.objects.append(project_object(m3.Manifold.cube([80, 50, height]), name))
        with mock.patch.object(self.dialog, "_choose", lambda title, text, labels: [len(labels) - 1]):
            self.dialog._import_project_parts()

    def test_part_replaced_while_nothing_is_visible(self):
        """What was seen last is kept until a part is visible again."""
        self.boxes.answers["Remove"] = QMessageBox.Yes
        dialog = self.dialog
        def pocket():
            dialog.job["operations"].clear()
            entry = self.sketch_entry("P", (40, 25, 6)) if not any(o["name"] == "P" for o in self.objects) else \
                next(o for o in self.objects if o["name"] == "P")
            return self.own_pocket(entry)
        # the only part removed, another one imported
        for height, expected in ((20, "its top 8.00 mm higher"), (12, None)):
            for between in (lambda: None, self.saved_and_read):
                dialog.job["components"].clear(); dialog._refresh_all()
                self.import_block(12, "First")
                pocket()
                dialog._select("part:0"); dialog._remove_selected()
                self.assertEqual((dialog.job["components"], self.moved()), ([], []))
                between()
                self.import_block(height, "Second")
                self.assertEqual(len(self.moved()), int(expected is not None))
                if expected:
                    self.assertIn(expected, self.moved()[0])
                    self.assertIn("Check the place of Pocket 1", dialog.status.text())
        # one hidden, then the other shown
        dialog.job["components"].clear(); dialog._refresh_all()
        self.import_block(12, "A"); self.import_block(20, "B")
        self.show_part(1, False)
        uid = pocket()
        self.show_part(0, False)
        self.assertEqual(self.moved(), [])
        self.show_part(1, True)
        self.assertIn("its top 8.00 mm higher", self.moved()[0])
        self.show_part(1, False); self.show_part(0, True)
        self.assertEqual(self.moved(), [])
        # updated while it is hidden
        def update(height):
            source = next(o for o in self.objects if o["name"] == "A")
            source.update({key: value for key, value in
                           project_object(m3.Manifold.cube([80, 50, height]), "A").items()
                           if key not in ("tree_item", "visible")})
            dialog._update_sources()
        self.show_part(0, False); update(20); self.show_part(0, True)
        self.assertIn("its top 8.00 mm higher", self.moved()[0])
        self.show_part(0, False); update(12); self.show_part(0, True)
        self.assertEqual(self.moved(), [])
        self.assertNotIn("confirmed", cam.job_operation(dialog.job, uid))
        # changed while another side is on top: compared again when this one comes back
        dialog._on_stock_edited("setup.up", "-Z"); update(20); dialog._on_stock_edited("setup.up", "+Z")
        self.assertIn("its top 8.00 mm higher", self.moved()[0])
        self.assertIn("Check the place of Pocket 1", dialog.status.text())
        dialog._on_stock_edited("setup.up", "-Z"); update(12); dialog._on_stock_edited("setup.up", "+Z")
        self.assertEqual(self.moved(), [])

    # -- files
    def mesh_file(self, name, solid):
        mesh = solid.to_mesh()
        P, T = np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts)
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as stream:
            if name.endswith(".stl"):
                stream.write("solid a\n" + "".join(
                    "facet normal 0 0 0\nouter loop\n" + "".join("vertex %.6f %.6f %.6f\n" % tuple(P[k]) for k in t) +
                    "endloop\nendfacet\n" for t in T) + "endsolid a\n")
            else:
                stream.write("".join("v %.6f %.6f %.6f\n" % tuple(p) for p in P) +
                             "".join("f %d %d %d\n" % tuple(t + 1) for t in T))
        return path

    def test_mesh_files_keep_their_coordinates(self):
        """New imports lie where the file says; in jobs saved before that they stay centred."""
        dialog, solid = self.dialog, plate().translate([100, 200, 5])
        box = lambda index: np.round(cam.job_part_box(dict(dialog.job, components=[dialog.job["components"][index]])), 3)
        for index, name in enumerate(("one.stl", "two.obj")):
            path = self.mesh_file(name, solid)
            with mock.patch.object(QFileDialog, "getOpenFileNames", lambda *a, **k: ([path], "")):
                dialog._import_files()
            self.assertEqual(box(index).tolist(), [[100, 200, 5], [180, 250, 17]])
            dialog._select(f"part:{index}")
            self.assertIn("keeps the coordinates of its file", dialog.lbl_part_place.text())
            self.mesh_file(name, solid.translate([1, 0, 0]))
            os.utime(path, (1, 1))
            dialog._update_selected()
            self.assertEqual(box(index).tolist(), [[101, 200, 5], [181, 250, 17]])
        # a job of before: the same component without the note about the file
        old = cad.assembly_add_file_components({"components": []}, path)[0]
        self.assertNotIn("file_coordinates", old)
        dialog.job["components"][1].update(bodies=old["bodies"])
        del dialog.job["components"][1]["file_coordinates"]
        self.saved_and_read()
        self.assertEqual(box(1).tolist(), [[-40, -25, -6], [40, 25, 6]])
        self.assertTrue(dialog.job["components"][0]["file_coordinates"])
        os.utime(path, (2, 2))
        dialog._update_sources()
        self.assertEqual(dialog._status[id(dialog.job["components"][1])], "ok")
        self.assertEqual(box(1).tolist(), [[-40, -25, -6], [40, 25, 6]])
        self.assertEqual(box(0).tolist(), [[101, 200, 5], [181, 250, 17]])
        dialog._select("part:1")
        self.assertIn("lies at the zero point of the project", dialog.lbl_part_place.text())
        self.import_plate()
        dialog._select("part:2")
        self.assertIn("keeps the coordinates it has in the project", dialog.lbl_part_place.text())

    def test_damaged_sketch_of_a_file(self):
        """It cannot pass as up to date, and nothing is milled with it until it is read again."""
        self.sketch_pocket()
        good = json.loads(json.dumps(cam.job_to_data(self.dialog.job), default=cad._json_default))
        self.assertNotIn("_notes", cam.job_from_data(good))
        def scaled(sketch): sketch["frame"][1] = [1.5, 0.0, 0.0]
        def skewed(sketch): sketch["frame"][2] = [0.6, 0.8, 0.0]
        def moved(sketch): sketch["loops"][0]["segs"][0]["c"] = [30.0, 25.0]
        def grown(sketch): sketch["loops"][0]["segs"][0]["r"] = 9.0
        def island(sketch): sketch["loops"][0]["depth"] = 1
        def around(sketch): sketch["loops"][0]["parent"] = 0
        def unsigned(sketch): del sketch["signature"]
        def flat(sketch): sketch["frame"][2] = [None, 0.0, 0.0]        # these two cannot be read at all
        def text(sketch): sketch["loops"] = "x"
        for number, harm in enumerate((scaled, skewed, moved, grown, island, around, unsigned, flat, text)):
            data = copy.deepcopy(good)
            harm(data["sketches"][0])
            dialog = self.dialog
            dialog.job = self.window._cam_job = cam.job_from_data(data)
            self.assertEqual((len(dialog.job["sketches"]), len(dialog.job["operations"])), (1, 1))
            self.assertIn("damaged", " ".join(dialog.job["_notes"]))
            dialog._refresh_status(); dialog._refresh_all()
            self.assertEqual(dialog._sketch_state, {"P": "damaged"}, harm)
            dialog._select(f"op:{dialog.job['operations'][0]['uid']}")
            self.boxes.answers["Export G-code"] = QMessageBox.Yes
            self.assertEqual([name for name in self.export() if "damaged" in name], [])
            self.assertIn("The copy of the sketch 'P' in this job is damaged", self.boxes.said[-1][2])
            self.assertEqual(self.boxes.said[-1][0], "critical")
            self.saved_and_read()
            dialog._refresh_status()
            self.assertEqual(dialog._sketch_state, {"P": "damaged"})
            dialog._update_sources()
            self.assertEqual((dialog._sketch_state, dialog.job["sketches"][0].get("damaged")), ({"P": "ok"}, None))
            self.assertIn("its copy in the job was damaged", self.moved()[0])
            self.boxes.said.clear()
            self.export()
            self.assertEqual([kind for kind, *_ in self.boxes.said if kind == "critical"], [], harm)
        # the project does not have the sketch any more: the job stays, and the texts say what is left to do
        for harm in (scaled, text):
            data = copy.deepcopy(good)
            harm(data["sketches"][0])
            dialog.job = self.window._cam_job = cam.job_from_data(data)
            before = self.window.state["objects"]
            self.window.state["objects"] = [entry for entry in before if entry["type"] != "sketch"]
            dialog._refresh_status(); dialog._refresh_all()
            dialog._update_sources()
            self.assertIn("no longer in the project, and its copy is damaged: take it out of the operation",
                          dialog.status.text())
            self.boxes.said.clear()
            self.assertEqual([name for name in self.export() if "damaged" in name], [])
            self.assertEqual(self.boxes.said[-1][0], "critical")
            self.assertIn("take it out of the operation and choose another one", self.boxes.said[-1][2])
            self.window.state["objects"] = before
        # without a name it is not known which one it was
        data = copy.deepcopy(good)
        data["sketches"][0]["name"] = None
        job = cam.job_from_data(data)
        self.assertEqual((job["sketches"], len(job["operations"])), ([], 1))
        self.assertIn("could not be read", " ".join(job["_notes"]))

    # -- small things
    def test_the_status_after_a_sketch_was_read_again(self):
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("S", (12, 25, 5), (68, 25, 5))
        dialog._add_operation("pocket"); dialog._add_sketch(entry, 0)
        for circle in entry["sketch"].circles:
            circle.center.y += 4.0
        dialog._select("stock"); dialog._add_operation("pocket"); dialog._add_sketch(entry, 1)
        self.assertIn("Picked: Sketch S, contour 2", dialog.status.text())
        self.assertIn("The sketch was read again. Check the contour of Pocket 1 (sketch S now 4.00 mm aside)",
                      dialog.status.text())

    def test_outer_contour_with_islands(self):
        self.import_plate()
        dialog, entry = self.dialog, self.sketch_entry("S", (40, 25, 15), (34, 25, 3), (46, 25, 3), (72, 25, 4))
        def texts():
            menu = QMenu()
            dialog._fill_sketch_menu(menu)
            sub = next(action.menu() for action in menu.actions() if action.text() == "S")
            return [action.text() for action in sub.actions() if action.text().startswith("Contour")]
        dialog._add_operation("pocket")
        self.assertEqual([text.partition("mm")[2] for text in texts()],
                         ["   (its 2 islands are milled away)", "", "", ""])
        dialog._add_sketch(entry, 0)
        self.assertIn("contour 1 — its 2 islands are milled away, All contours keeps them", dialog.status.text())
        dialog._add_sketch(entry, 0)
        self.assertNotIn("island", dialog.status.text())
        for loop in (1, 3, None):
            dialog._add_sketch(entry, loop)
            self.assertNotIn("island", dialog.status.text())
        dialog._select("stock"); dialog._add_operation("profile")
        self.assertNotIn("island", " ".join(texts()))

    def test_export_key_in_a_number_field(self):
        """On Linux Ctrl+E goes to the end of the line in a text field: the field must not keep it."""
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        field = dialog.forms["face"].fields["depth"][1]
        seen, guard = [], cam._WheelGuard.eventFilter
        def spy(this, obj, event):
            result = guard(this, obj, event)
            if event.type() == QEvent.ShortcutOverride:
                seen.append((obj, result, event.isAccepted()))
            return result
        with mock.patch.object(cam._WheelGuard, "eventFilter", spy):
            for widget in [field, *dialog.findChildren(QLineEdit)]:
                for key, kept in ((Qt.Key_E, True), (Qt.Key_A, False)):  # (every other key is left alone)
                    seen.clear()
                    QApplication.sendEvent(widget, QKeyEvent(QEvent.ShortcutOverride, key, Qt.ControlModifier))
                    self.assertTrue(seen)
                    self.assertEqual(seen[0][:2], (widget, kept))
                    self.assertFalse(kept and seen[0][2])

    def test_pauses_name_the_milled_surface(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        dialog._add_operation("drill"); self.look(6, 6); dialog._set_pick(None)
        dialog.job["output"]["split"] = "pause"
        dialog._changed()
        self.assertEqual(self.export(), ["plate.nc"])
        text = self.boxes.said[-1][2]
        self.assertIn("The program stops (M0) at every change of the tool", text)
        self.assertRegex(text, r"At these stops, the surface you can touch is not where it was; set Z to this value "
                               r"there:\n• at the stop for T\d+  .*: that surface is Z -1.00, not 0")
        dialog.job["operations"].reverse()                             # drilled first: the first tool faces last
        dialog._changed()
        self.export()
        self.assertNotIn("Careful with Z", self.boxes.said[-1][2])

    def test_close_with_unsaved_changes(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        self.assertIn("*", dialog.windowTitle())
        self.boxes.answers["Unsaved CAM job"] = QMessageBox.Cancel
        self.assertFalse(dialog.close())
        self.assertIs(self.window._cam_dialog, dialog)
        self.boxes.answers["Unsaved CAM job"] = QMessageBox.Save
        self.assertTrue(dialog.close())
        self.app.processEvents()
        self.assertIsNone(self.window._cam_dialog)
        self.window._open_cam_entry(self.objects[-1])
        self.dialog = self.window._cam_dialog
        self.assertIsNot(self.dialog, dialog)
        self.assertEqual([op["kind"] for op in self.dialog.job["operations"]], ["face"])
        self.assertFalse(self.dialog.has_unsaved_changes())

    def test_library_changes_reach_the_job_only_on_demand(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("face")
        op = dialog._operation()
        dialog._start(); self.wait()

        def edit(diameter, before="6"):
            def run(library):
                self.assertEqual(library.forms["tools"].fields["name"][1].text(), f"End mill {before} mm, 2 flutes")
                library.forms["tools"].fields["diameter"][1].setValue(diameter)
                library.accept()
                return cam.QDialog.Accepted
            with mock.patch.object(cam.LibraryDialog, "exec_", run):
                dialog._open_library(0)

        self.addCleanup(cam.load_library)
        self.addCleanup(lambda: os.remove(cam.library_path()))
        self.boxes.answers["Tools of this job"] = QMessageBox.No
        edit(5.9)
        self.assertEqual(cam.job_tool(dialog.job, op["tool"])["diameter"], 6.0)
        self.assertTrue(dialog._all_current())
        self.boxes.answers["Tools of this job"] = QMessageBox.Yes
        edit(5.8, "5.9")                                               # (the name follows)
        self.assertEqual(cam.job_tool(dialog.job, op["tool"])["diameter"], 5.8)
        self.assertFalse(dialog._all_current())
        saved = json.loads(Path(cam.library_path()).read_text(encoding="utf-8"))
        self.assertEqual(next(t["diameter"] for t in saved["tools"] if t["uid"] == "flat-6"), 5.8)
        # the suggested step down (aluminium: 0.08 x the diameter) and lead-in go with it, a value of the user stays
        self.assertAlmostEqual(op["stepdown"], 0.46)
        dialog._select("stock"); dialog._add_operation("profile")
        profile = dialog._operation()
        dialog._on_operation_edited("tool", "flat-6")
        dialog._on_operation_edited("stepdown", 0.3, op["uid"])
        edit(5.0, "5.8")
        self.assertAlmostEqual(op["stepdown"], 0.3)
        self.assertAlmostEqual(profile["stepdown"], 0.4)
        self.assertAlmostEqual(profile["lead"], 1.25)


if __name__ == "__main__":
    unittest.main()
