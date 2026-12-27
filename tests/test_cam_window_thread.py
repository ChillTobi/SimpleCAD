"""Thread milling in the CAM window (simplecad_cam.py): the tools, the library, saved jobs, picking, the page of the operation,
export and setup sheet.

Run from the repository folder:   python -m unittest discover -s tests -p "test_cam_window_thread.py" -v"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import test_cam_window as base  # noqa: E402
from test_cam_window import cad, cam, m3, paths  # noqa: E402
import simplecad_cam_thread as threads  # noqa: E402

HOLES = ((10.0, 10.0), (70.0, 10.0), (70.0, 40.0))


def threaded(mesh, x, y, r, z, length, pitch, kind):
    return cad.apply_thread_feature(tuple(mesh[:3]), {
        "type": "thread", "visible": True, "kind": kind, "axis": (0, 0, -1.0), "point": (x, y, z), "radius": r, "pitch": pitch,
        "fit": "6", "standard": "ISO", "length": length, "whole": length >= 12, "hand": "right"})


def block():
    """80 x 50 x 12 with three through holes M8 (modelled), a plain hole of 5 mm, 10 deep, and on top a boss M12 (modelled),
    10 mm high"""
    round_ = lambda x, y, r, low, high: m3.Manifold.cylinder(high - low, r, r, 96).translate([x, y, low])
    solid = m3.Manifold.cube([80, 50, 12]) + round_(40, 25, 6, 11, 22)
    for x, y in HOLES:
        solid -= round_(x, y, 4, -1, 13)
    solid -= round_(10, 40, 2.5, 2, 13)
    mesh = solid.to_mesh()
    vertices, triangles = np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, int)
    out = (vertices, triangles, cam.segment_faces(vertices, triangles))
    for x, y in HOLES:
        out = threaded(out, x, y, 4.0, 12.0, 12.0, 1.25, "internal")
    out = threaded(out, 40, 25, 6.0, 22.0, 8.0, 1.75, "external")

    class Solid:
        vert_properties, tri_verts = np.asarray(out[0], float), np.asarray(out[1], int)

        def to_mesh(self):
            return self
    return Solid()


BLOCK = block()


class Data(unittest.TestCase):
    def tool(self, uid="thread-6"):
        return next(tool for tool in cam.default_tools() if tool["uid"] == uid)

    def test_the_tools_that_come_with_it_make_the_usual_threads(self):
        mills = [tool for tool in cam.default_tools() if tool["kind"] == "thread"]
        self.assertEqual(cam.known_tools(mills), mills)
        for label in ("M3 × 0.5", "M4 × 0.7", "M5 × 0.8", "M6 × 1", "M8 × 1.25", "M10 × 1.5", "M12 × 1.75", "M16 × 2"):
            size = threads.SIZES[label]
            best = threads.best_tool(mills, [(size, True, threads.core_drill(size), 1.5 * size["major"])])
            self.assertIsNotNone(best, label)
            self.assertGreaterEqual(best["reach"], min(1.5 * size["major"], 24.0), label)
            self.assertIsNotNone(threads.best_tool(mills, [(size, False, size["major"], 5.0)]), label)

    def test_a_library_of_before_gets_them_once_and_an_older_version_does_not_see_them(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.json")
            old = {"format": cam.LIBRARY_FORMAT, "version": 3, "machines": cam.default_machines(),
                   "tools": [tool for tool in cam.default_tools() if tool["kind"] in ("flat", "drill")]}
            Path(path).write_text(json.dumps(old), encoding="utf-8")
            try:
                cam.load_library(path)
                mills = [tool for tool in cam.LIBRARY["tools"] if tool["kind"] == "thread"]
                self.assertEqual(len(mills), 6)
                numbers = [tool["number"] for tool in cam.LIBRARY["tools"]]
                self.assertEqual(len(set(numbers)), len(numbers))
                cam.LIBRARY["tools"].remove(mills[0])
                cam.save_library(path); cam.load_library(path)
                self.assertEqual([tool for tool in cam.LIBRARY["tools"] if tool["kind"] == "thread"], mills[1:])
                self.assertNotIn("thread", {tool["kind"] for tool in json.loads(Path(path).read_text(encoding="utf-8"))["tools"]})
            finally:
                cam.load_library()

    def test_a_changed_tool_stays_one_that_can_exist(self):
        tool = self.tool()
        cam.change_tool(tool, "diameter", 5.0)
        self.assertEqual((tool["name"], tool["neck"]), ("Thread mill 5 mm", cam.thread_shape(5.0)["neck"]))
        cam.change_tool(tool, "neck", 9.0)
        self.assertLess(tool["neck"], tool["diameter"])
        cam.change_tool(tool, "flute_length", 40.0)
        self.assertEqual(tool["reach"], 40.0)
        self.assertEqual(cam.known_tools([tool]), [tool])
        for kind in ("flat", "drill", "vbit", "thread", "flat"):       # there and back: no key is left over
            cam.change_tool(tool, "kind", kind)
            self.assertEqual(cam.tool_settings(tool), tool, kind)
            self.assertEqual("neck" in tool, kind == "thread")
        for diameter in (0.1, 0.05, 1.0, 30.0):    # (a laser of 0.1 mm made into a thread mill)
            thin = dict(self.tool(), kind="flat", diameter=diameter)
            cam.change_tool(thin, "kind", "thread")
            self.assertEqual(cam.known_tools([thin]), [thin], diameter)
        for key, value in (("neck", "x"), ("tip_width", float("nan")), ("pitch", -1.0)):
            self.assertEqual(cam.known_tools([dict(self.tool(), **{key: value})]), [], key)

    def test_the_drawn_tool(self):
        rings, cutting = cam.thread_rings(self.tool(), 5.0)
        heights, radii = zip(*rings)
        self.assertEqual(list(heights), sorted(heights))
        self.assertGreaterEqual(heights[0], 5.0)
        self.assertEqual((max(radii[:cutting + 1]), rings[-1]), (3.0, (5.0 + self.tool()["length"], 0.5 * self.tool()["shank"])))
        several = dict(self.tool(), pitch=1.0, flute_length=6.0, tip_width=0.0)
        rings, cutting = cam.thread_rings(several)
        self.assertEqual(sum(a[1] == b[1] == 3.0 for a, b in zip(rings[:cutting], rings[1:cutting + 1])), 6)

    def test_saved_and_loaded(self):
        job = base.job_of(BLOCK)
        job["tools"] = [self.tool(), self.tool("thread-8")]
        refs = [{"kind": "hole", "c": [10.0, 10.0], "d": 6.8, "top": 12.0, "bottom": 0.0, "through": True},
                {"kind": "boss", "c": [40.0, 25.0], "d": 12.0, "top": 22.0, "bottom": 12.0}]
        op = cam.operation_from_data(dict(paths.default_operation("thread", job, refs), passes=3, spring=True, allowance=0.12, hand="left"))
        job["operations"] = [op]
        data = json.loads(json.dumps(cam.job_to_data(job)))
        self.assertEqual(data["version"], 6)
        self.assertEqual([tool["kind"] for tool in data["tools"]], [])                 # nothing an older version reads as a mill
        again = cam.job_from_data(data)
        self.assertEqual((again["operations"], again["tools"]), (job["operations"], job["tools"]))
        for change in ({"size": "M7.5"}, {"hand": "both"}, {"passes": "x"}):
            loaded = cam.operation_from_data(dict(op, **change))
            self.assertEqual(loaded[next(iter(change))], {"size": "auto", "hand": "auto", "passes": 0}[next(iter(change))])
        job["operations"], job["tools"] = [], []
        self.assertEqual(cam.job_to_data(job)["version"], 1)

    def test_turned_over(self):
        job = base.job_of(BLOCK)
        boss = {"kind": "boss", "c": [40.0, 25.0], "d": 12.0, "top": 22.0, "bottom": 12.0}
        job["operations"] = [cam.operation_from_data(paths.default_operation("thread", job, [boss]))]
        ref = job["operations"][0]["geometry"][0]
        self.assertEqual(cam.turn_setup(job, "+X", 0), 1)
        self.assertEqual(ref["setup"], ["+Z", 0])
        self.assertEqual(cam.turn_setup(job, "+Z", 0), 0)
        self.assertEqual(ref, boss)


class Window(base.WindowCase):
    """a part with threads, used as a user does"""

    def setUp(self):
        super().setUp()
        self.objects[:] = [base.project_object(BLOCK, "Block")]
        self.import_plate()

    def page(self):
        return self.dialog.forms["thread"]

    def tool(self):
        return cam.job_tool(self.dialog.job, self.dialog._operation()["tool"])

    def lines(self):
        return [self.page().geometry.item(row).text() for row in range(self.page().geometry.count())]

    def set(self, key, value):
        combo = self.page().fields[key][1]
        combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == value))

    def codes(self, severity="error"):
        return sorted(item["code"] for item in self.dialog._shown_issues if item["severity"] == severity)

    def test_modelled_threads_are_found(self):
        dialog = self.dialog
        dialog._add_operation("thread")
        self.assertEqual(len(dialog._operation()["geometry"]), 3)
        self.assertTrue(all(line.startswith("M8 × 1.25, Hole Ø 6.797") for line in self.lines()), self.lines())
        self.assertIn("M12 × 1.75 need", dialog.status.text())
        self.assertEqual(self.tool()["name"], "Thread mill 6 mm")
        self.assertIn("drill the hole with 6.8 mm", dialog._thread_note.text())
        dialog._add_operation("thread")                                # those have theirs already
        self.assertEqual([ref["kind"] for ref in dialog._operation()["geometry"]], ["boss"])
        self.assertTrue(self.lines()[0].startswith("M12 × 1.75, Boss Ø 12"), self.lines())
        self.assertEqual(self.tool()["name"], "Thread mill 8 mm")
        dialog._add_threads()
        self.assertEqual(len(self.lines()), 4)
        self.page().geometry.item(0).setSelected(True)                 # without the boss a thinner one is needed again
        dialog._remove_geometry()
        self.assertEqual(self.tool()["name"], "Thread mill 6 mm")

    def test_a_plain_hole_needs_a_size(self):
        dialog = self.dialog
        dialog._select("stock"); dialog._set_pick("faces")
        self.look(10, 40)
        dialog._add_operation("thread")
        self.assertEqual([round(ref["d"], 3) for ref in dialog._operation()["geometry"]], [5.0])
        self.assertIn("5 mm fits M6 × 1", dialog._thread_note.text())
        self.assertFalse(self.page().fields["major"][1].isVisibleTo(self.page()))
        self.set("size", "M6 × 1")
        self.assertEqual(self.tool()["name"], "Thread mill 4.7 mm")
        self.set("size", "custom")
        self.assertTrue(self.page().fields["major"][1].isVisibleTo(self.page()))
        self.type(self.page().fields["major"][1], "6"); self.type(self.page().fields["pitch"][1], "1")
        dialog._start("paths"); self.wait()
        self.assertEqual(dialog._operation_state(dialog._operation())[0], "ok")
        self.assertIn("Ø6 × 1" if "Ø6 × 1" in dialog._thread_note.text() else "M6 × 1", dialog._thread_note.text())

    def test_clicks_on_threads(self):
        """the wall of a modelled thread, and the boss, whose thread is not round either"""
        dialog = self.dialog
        dialog._add_operation("thread")
        self.page().geometry.selectAll(); dialog._remove_geometry()
        self.assertEqual(dialog._operation()["geometry"], [])
        dialog._set_pick("faces")
        entry = dialog._scene[0]
        def click(point, origin):
            point, origin = np.array(point, float), np.array(origin, float)
            dialog._on_scene_picked({"entry": entry, "face": 0, "point": point, "origin": origin, "direction": point - origin})
        for out in (3.45, 3.7, 3.99):
            click((10 + out, 10, 9.0), (10 - 40, 10, 100))
            self.assertEqual([ref["kind"] for ref in dialog._operation()["geometry"]], ["hole"], out)
            click((10 + out, 10, 9.0), (10 - 40, 10, 100))
            self.assertEqual(dialog._operation()["geometry"], [], out)
        for point in ((46, 25, 18), (45, 25, 18), (40, 25, 22)):
            click(point, (90, 25, 100))
            self.assertEqual([ref["kind"] for ref in dialog._operation()["geometry"]], ["boss"], point)
            click(point, (90, 25, 100))
        click((25, 25, 12), (25, 25, 100))
        self.assertEqual(dialog._operation()["geometry"], [])
        self.assertIn("no round hole or boss", dialog.status.text())

    def test_job_with_drill_check_export_and_sheet(self):
        dialog = self.dialog
        dialog._add_operation("thread")
        dialog._start("check"); self.wait()
        self.assertIn("undrilled", self.codes())
        thread = dialog.job["operations"].pop()
        dialog._selected = "stock"
        # the top is cleared round the boss, then the holes are drilled
        dialog._add_operation("pocket"); self.look(25, 25, 12.0)
        dialog._add_operation("drill"); self.look(10, 10); dialog._add_holes(True)
        self.assertEqual(cam.job_tool(dialog.job, dialog._operation()["tool"])["diameter"], 6.8)
        dialog._operation()["cycle"] = "peck"
        dialog._use_tool(thread["tool"])
        dialog.job["operations"].append(thread)
        dialog._changed(); dialog._rebuild_tree()
        dialog._add_operation("thread")
        dialog._set_pick(None)
        dialog._start("check"); self.wait()
        self.assertEqual(self.codes(), [], [item["text"] for item in dialog._shown_issues])
        files = self.export()
        self.assertEqual(len(files), 4, files)
        text = " ".join(Path(self.folder, name).read_text(encoding="utf-8") for name in files)
        self.assertIn("thread mill", text)
        self.assertIn("single tooth", cam.setup_sheet._tool_name(cam.job_tool(dialog.job, thread["tool"])))


def load_tests(loader, tests, pattern):
    """(not those of the other file once more)"""
    suite = unittest.TestSuite()
    for case in (Data, Window):
        suite.addTests(case(name) for name in vars(case) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
