"""CAM window: Chamfer, Engrave and the cone tools: library, job data, picking, sketches with open lines."""
import copy
import json
import math
import os
import sys
import tempfile
import unittest
import time
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cam_window as base  # noqa: E402  (the plate, the message boxes and the window)
from test_cam_window import Boxes, add, cad, cam, component, job_of, np, paths, plate  # noqa: E402,F401


APP = base.QApplication.instance() or base.QApplication([])        # (text needs its fonts)


def lines_sketch(*ways, text=None, size=8.0):
    sketch = cad.Sketch("XY")
    for way in ways:
        for a, b in zip(way, way[1:]):
            sketch.segments.append(cad.Segment(sketch.get_or_merge(*a, 1e-6), sketch.get_or_merge(*b, 1e-6)))
    if text:
        sketch.add_text_label((22, 46), text, {"font_family": "Arial", "font_size": size})
    return sketch


def entry(name, sketch):
    return {"type": "sketch", "name": name, "sketch": sketch, "visible": True, "parent": None, "tree_item": None}


def cone(uid="vbit-60-6"):
    return copy.deepcopy(next(tool for tool in cam.default_tools() if tool["uid"] == uid))


class ConeToolCase(unittest.TestCase):
    def test_geometry_of_a_cone(self):
        tool = cam.tool_settings({"kind": "vbit", "diameter": 6.0, "tip_angle": 90.0, "tip_width": 1.0})
        self.assertAlmostEqual(paths.cone_height(tool), 2.5)
        self.assertAlmostEqual(tool["flute_length"], 2.5)
        self.assertAlmostEqual(paths.groove_width(tool, 0.5), 2.0)
        self.assertAlmostEqual(paths.groove_width(tool, 9.0), 6.0)
        sharp = cam.tool_settings({"kind": "vbit", "diameter": 6.0, "tip_angle": 60.0, "tip_width": 0.0})
        self.assertAlmostEqual(paths.cone_height(sharp), 3.0 * math.sqrt(3.0))

    def test_a_slender_tip_takes_small_steps(self):
        """1.5 times the tangent of half the angle, a quarter of the diameter at most."""
        self.assertAlmostEqual(paths.automatic_stepdown(cone("vbit-20-3")), 0.264, places=3)
        self.assertAlmostEqual(paths.automatic_stepdown(cone()), 0.866, places=3)
        for tool in cam.default_cones(1):
            for material in ("Aluminium", "Steel", "Brass"):
                self.assertLessEqual(cam.advised_stepdown(tool, material), 0.1 * tool["diameter"] + 1e-9)

    def test_toolpath_and_check_have_the_same_pass(self):
        """the rule stands in two modules that do not know each other"""
        import simplecad_cam_gcode as gcode
        op = {"kind": "engrave", "stepdown": 0.0}
        for tool in cam.default_tools():
            if tool["kind"] != "drill":
                self.assertAlmostEqual(paths.automatic_stepdown(tool), gcode._pass_depth(op, tool), places=9)

    def test_name_flutes_and_data_follow_until_they_are_changed(self):
        tool = cam.tool_settings({"kind": "vbit", "diameter": 6.0, "tip_angle": 90.0, "tip_width": 0.0})
        self.assertEqual(tool["name"], "V-bit 90°, 6 mm")
        cam.change_tool(tool, "diameter", 8.0)
        self.assertEqual((tool["name"], tool["flute_length"]), ("V-bit 90°, 8 mm", 4.0))
        cam.change_tool(tool, "tip_angle", 30.0)
        self.assertEqual(tool["name"], "Engraving cutter 30°, 8 mm")
        cam.change_tool(tool, "flute_length", 5.0)
        cam.change_tool(tool, "tip_width", 100.0)                     # never wider than the tool
        self.assertEqual((tool["tip_width"], tool["flute_length"]), (7.2, 5.0))
        cam.change_tool(tool, "kind", "drill")
        self.assertEqual(tool["tip_angle"], 118.0)

    def test_what_is_entered_survives_the_library_file(self):
        """an angle no tool has was stored, and the tool left out as damaged at the next start"""
        for kind, entered, kept in (("vbit", 178.0, 170.0), ("vbit", 1.0, 10.0), ("drill", 12.0, 30.0)):
            tool = cam.tool_settings({"kind": kind, "diameter": 6.0})
            cam.change_tool(tool, "tip_angle", entered)
            self.assertEqual(tool["tip_angle"], kept)
            self.assertEqual(cam.known_tools([json.loads(json.dumps(tool))]), [tool])

    def test_ramp_and_flutes_follow_the_kind(self):
        tool = cam.tool_settings({"kind": "flat", "diameter": 6.0})
        self.assertEqual((tool["ramp_angle"], tool["length"]), (3.0, 30.0))
        cam.change_tool(tool, "kind", "vbit")
        self.assertEqual((tool["ramp_angle"], tool["flute_length"]), (10.0, 2.95))
        cam.change_tool(tool, "tip_width", 2.0)
        self.assertEqual((tool["ramp_angle"], tool["flute_length"]), (5.0, 2.0))
        cam.change_tool(tool, "kind", "flat")
        self.assertEqual((tool["ramp_angle"], tool["flute_length"]), (3.0, 18.0))
        cam.change_tool(tool, "ramp_angle", 7.0)
        cam.change_tool(tool, "kind", "vbit")
        self.assertEqual(tool["ramp_angle"], 7.0)
        # a new cone sticks out three diameters, a slim one as far as its cone goes at least
        self.assertEqual(cam.tool_settings({"kind": "vbit", "diameter": 6.0})["length"], 18.0)
        slim = cam.tool_settings({"kind": "vbit", "diameter": 6.0, "tip_angle": 10.0})
        self.assertEqual(slim["length"], slim["flute_length"])

    def test_what_the_settings_come_to(self):
        chamfer = cam.operation_from_data({"kind": "chamfer", "width": 0.5})
        self.assertEqual(cam.cone_text(chamfer, cone("vbit-90-6-blunt")),
                         "On a sharp edge: 0.5 mm wide and 0.5 mm high, the tip goes 0.8 mm deep.")
        chamfer["width"] = 3.0
        self.assertIn("ends 2.5 mm above its tip: too small", cam.cone_text(chamfer, cone("vbit-90-6-blunt")))
        chamfer.update(width=0.2, tip_below=5.0)       # (the width would fit, the tip does not)
        self.assertEqual(cam.cone_text(chamfer, cone("vbit-90-6-blunt")),
                         "The tip would go 5.2 mm deep, but the cone of this tool ends 2.5 mm above it: enter 2.3 mm or "
                         "less for 'Tip below it', or 0 for automatic.")
        chamfer.update(width=2.4, tip_below=0.0)
        self.assertIn("the tip goes 2.48 mm deep", cam.cone_text(chamfer, cone("vbit-90-6-blunt")))
        self.assertEqual(cam.cone_text(chamfer, None), "")
        flat = cam.tool_settings({"kind": "flat"})     # (its type was changed in the library)
        self.assertEqual(cam.cone_text(chamfer, flat), "")
        op = cam.operation_from_data({"kind": "engrave"})
        self.assertEqual(cam.cone_text(op, cone()), "The lines get 0.331 mm wide.")
        op["mode"] = "carve"
        self.assertIn("up to 6 mm wide come to a point; that is 5.11 mm deep", cam.cone_text(op, cone()))
        op["max_depth"] = 1.0
        self.assertIn("up to 1.25 mm wide come to a point; that is 1 mm deep", cam.cone_text(op, cone()))

    def test_step_down_in_hard_material(self):
        """a warning only when the tool goes as deep as that at all"""
        job = job_of(plate())
        job["material"] = "Aluminium"
        for values, warned in (({"depth": 0.2}, False), ({"depth": 0.5}, True), ({"mode": "carve"}, True),
                               ({"mode": "carve", "max_depth": 0.2}, False), ({"depth": 0.5, "stepdown": 0.15}, False)):
            job["operations"] = []
            add(job, "engrave", "vbit-60-6", [], **values)
            self.assertEqual("stepdown" in [item["code"] for item in cam.advice_issues(job)], warned, values)

    def test_a_step_longer_than_the_flutes(self):
        """the calculation uses no more than the flutes have, so the hint speaks of that depth"""
        job = job_of(plate())
        job["material"] = "Aluminium"
        add(job, "chamfer", "vbit-90-6-blunt", [{"kind": "edges"}], stepdown=9.0)
        said = [item["text"] for item in cam.advice_issues(job) if item["code"] == "stepdown"]
        self.assertEqual(len(said), 1)
        self.assertIn("2.5 mm per pass is deep for Aluminium", said[0])

    def test_library_of_before_gets_cones_once_and_an_older_version_never_reads_one_as_a_mill(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.json")
            old = {"format": cam.LIBRARY_FORMAT, "version": 1, "machines": cam.default_machines(),
                   "tools": [tool for tool in cam.default_tools() if tool["kind"] in ("flat", "drill")]}
            Path(path).write_text(json.dumps(old), encoding="utf-8")
            try:
                cam.load_library(path)
                cones = [tool for tool in cam.LIBRARY["tools"] if tool["kind"] == "vbit"]
                self.assertEqual(len(cones), 7)
                self.assertEqual(len({tool["number"] for tool in cam.LIBRARY["tools"]}), 37 + 3 + 6)   # (and the lasers and thread mills)
                cam.LIBRARY["tools"].remove(cones[0])
                cam.save_library(path)
                cam.load_library(path)
                self.assertNotIn(cones[0]["uid"], [tool["uid"] for tool in cam.LIBRARY["tools"]])   # it stays deleted
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                self.assertEqual({tool["kind"] for tool in data["tools"]}, {"flat", "drill"})      # all version 1 reads
            finally:
                cam.load_library()

    def test_no_guessed_cones(self):
        good = cone()
        for key in ("tip_angle", "tip_width", "diameter"):
            for value in (None, "x", float("nan"), -5.0, 1e9):
                self.assertEqual(cam.known_tools([dict(good, **{key: value})]), [], (key, value))
        self.assertEqual(cam.known_tools([dict(good, kind="plasma")]), [])
        self.assertEqual(cam.known_tools([good]), [good])

    def test_only_tools_that_fit(self):
        flat, drill = ({"kind": kind, "centre_cutting": True} for kind in ("flat", "drill"))
        blunt = cone("vbit-90-6-blunt")
        for kind, fits in (("profile", (flat,)), ("pocket", (flat,)), ("drill", (drill,)), ("chamfer", (cone(), blunt)),
                           ("engrave", (flat, cone(), blunt)), ({"kind": "engrave", "mode": "carve"}, (cone(),))):
            self.assertEqual([tool for tool in (flat, drill, cone(), blunt) if paths.tool_fits(kind, tool)],
                             [tool for tool in (flat, drill, cone(), blunt) if tool in fits], kind)
        for op, tool in (("pocket", "vbit-60-6"), ("chamfer", "flat-6")):
            job = job_of(plate())
            path = paths.generate(job, add(job, op, tool, [{"kind": "outline"}]), paths.PartGeometry(job))
            self.assertEqual([message[0] for message in path["messages"]], ["error"])
            self.assertIn("V-bit", path["messages"][0][2])


class ConeJobCase(unittest.TestCase):
    def test_round_trip_and_version(self):
        job = job_of(plate())
        job["sketches"] = [paths.sketch_snapshot(entry("S", lines_sketch(((0, 0), (10, 0), (10, 5)), text="Ab")))]
        add(job, "profile", "flat-6", [{"kind": "outline"}])
        self.assertEqual(cam.job_to_data(dict(job, sketches=[]))["version"], 1)
        add(job, "chamfer", "vbit-90-6-blunt", [{"kind": "edges"}], width=0.3)
        add(job, "engrave", "vbit-60-6", [{"kind": "sketch", "name": "S", "loop": None}], mode="carve", max_depth=1.5)
        data = json.loads(json.dumps(cam.job_to_data(job), default=cad._json_default))
        self.assertEqual(data["version"], 2)
        self.assertEqual([tool["kind"] for tool in data["tools"]], ["flat"])
        again = cam.job_from_data(data)
        self.assertNotIn("_notes", again)
        data["cone_tools"][0]["tip_angle"] = 500.0                 # left out, and said
        damaged = cam.job_from_data(data)
        self.assertEqual(len(damaged["tools"]), 2)
        self.assertIn("1 tool(s) of the job could not be read", damaged["_notes"][0])
        data = json.loads(json.dumps(cam.job_to_data(job), default=cad._json_default))
        self.assertEqual(again["operations"], job["operations"])
        self.assertEqual({tool["uid"] for tool in again["tools"]}, {tool["uid"] for tool in job["tools"]})
        self.assertEqual({key: value for key, value in json.loads(json.dumps(
            cam.job_to_data(again), default=cad._json_default)).items() if key != "components"},
            {key: value for key, value in data.items() if key != "components"})

    def test_islands_of_a_contour(self):
        """frame, outer line of an O, its inner line: a V-carve keeps the middle of the O also inside a frame"""
        loops = [{"depth": 0, "parent": None}, {"depth": 1, "parent": 0}, {"depth": 2, "parent": 1}]
        self.assertEqual([cam._islands(loops, k, True) for k in (None, 0, 1, 2)], [0, 1, 1, 0])
        self.assertEqual([cam._islands(loops, k) for k in (None, 0, 1, 2)], [0, 1, 0, 0])

    def test_only_the_text_of_a_sketch(self):
        """the letters are known by themselves, also after they were changed, saved and loaded"""
        def make(text, wide):
            frame = ((5, 5), (wide, 5), (wide, 30), (5, 30), (5, 5))
            return lines_sketch(frame, ((0, 0), (3, 0)), text=text)
        job = job_of(plate())
        job["sketches"] = [paths.sketch_snapshot(entry("S", make("AO", 70)))]
        snapshot = job["sketches"][0]
        self.assertEqual((len(snapshot["loops"]), len(snapshot["text_loops"])), (5, 4))
        self.assertEqual(paths.loop_numbers(snapshot, "text"), snapshot["text_loops"])
        op = add(job, "engrave", "vbit-60-6", [{"kind": "sketch", "name": "S", "loop": "text"}], mode="carve")
        again = cam.job_from_data(json.loads(json.dumps(cam.job_to_data(job), default=cad._json_default)))
        self.assertEqual(again["operations"], job["operations"])
        self.assertEqual(again["sketches"][0]["text_loops"], snapshot["text_loops"])
        self.assertEqual(paths.snapshot_damage(again["sketches"][0]), "")
        again["sketches"][0]["text_loops"] = snapshot["text_loops"][1:]
        self.assertNotEqual(paths.snapshot_damage(again["sketches"][0]), "")
        # another frame is nothing to this operation, another text is
        self.assertEqual(cam.replace_sketch(job, 0, paths.sketch_snapshot(entry("S", make("AO", 75)))), [])
        told = cam.replace_sketch(job, 0, paths.sketch_snapshot(entry("S", make("AX", 75))))
        self.assertEqual(len(told), 1)
        self.assertIn("confirmed", op)
        data = json.loads(json.dumps(cam.job_to_data(job), default=cad._json_default))
        self.assertEqual(cam.job_from_data(data)["operations"][0]["confirmed"],
                         json.loads(json.dumps(op["confirmed"])))

    def test_nonsense_gives_safe_values(self):
        op = cam.operation_from_data({"kind": "chamfer", "width": -3, "tip_below": "a", "geometry": [{"kind": "x"}]})
        self.assertEqual((op["width"], op["tip_below"], op["geometry"]), (0.01, 0.0, []))
        op = cam.operation_from_data({"kind": "engrave", "mode": "burn", "surface": 5, "depth": None, "level": -1})
        self.assertEqual((op["mode"], op["surface"], op["depth"], op["level"]), ("line", "auto", 0.2, 0.0))

    def test_open_lines_of_a_sketch(self):
        square = ((30, 0), (40, 0), (40, 10), (30, 10), (30, 0))
        sketch = lines_sketch(((0, 0), (10, 0), (20, 0)), ((10, -10), (10, 0), (10, 10)), square, ((40, 10), (50, 20)))
        snapshot = paths.sketch_snapshot(entry("S", sketch))
        self.assertEqual(len(snapshot["loops"]), 1)
        # straight on over the crossing, the square is no open line, its tail is
        self.assertEqual(sorted([chain["segs"][0]["a"], chain["segs"][-1]["b"]] for chain in snapshot["chains"]),
                         [[(0, 0), (20, 0)], [(10, -10), (10, 10)], [(40, 10), (50, 20)]])
        stored = json.loads(json.dumps(snapshot, default=cad._json_default))
        self.assertEqual(paths.snapshot_damage(stored), "")
        stored["chains"][0]["segs"][0]["b"][0] += 1.0
        self.assertIn("open lines", paths.snapshot_damage(stored))
        # a copy of version 1 is as good as before
        old = {key: value for key, value in snapshot.items() if key not in ("chains", "chain_signature")}
        self.assertEqual(paths.snapshot_damage(json.loads(json.dumps(old, default=cad._json_default))), "")
        self.assertTrue(cam.sketch_matches(old, entry("S", sketch)))
        sketch.segments[0].v0.y += 1.0
        self.assertTrue(cam.sketch_matches(old, entry("S", sketch)))
        self.assertFalse(cam.sketch_matches(snapshot, entry("S", sketch)))

    def test_open_lines_make_only_engravings_outdated(self):
        job = job_of(plate())
        sketch = lines_sketch(((30, 20), (40, 20), (40, 30), (30, 30), (30, 20)), ((5, 5), (15, 5)))
        job["sketches"] = [paths.sketch_snapshot(entry("S", sketch))]
        ref = {"kind": "sketch", "name": "S", "loop": None}
        ops = add(job, "pocket", "flat-3", [ref], bottom="value"), add(job, "engrave", "vbit-60-6", [ref])
        keys = [paths.operation_key(job, op) for op in ops]
        sketch.segments[-1].v1.y += 2.0
        told = cam.replace_sketch(job, 0, paths.sketch_snapshot(entry("S", sketch)))
        now = [paths.operation_key(job, op) for op in ops]
        self.assertEqual([a == b for a, b in zip(keys, now)], [True, False])
        self.assertEqual(len(told), 1)
        self.assertIn("1.00 mm aside, 10 × 0 → 10 × 2 mm", told[0])
        # over the other diagonal of the same box
        sketch.segments[-1].v0.y, sketch.segments[-1].v1.y = 7.0, 5.0
        del ops[1]["confirmed"], ops[1]["moved"]
        self.assertIn("another direction, up to 2.00 mm",
                      cam.replace_sketch(job, 0, paths.sketch_snapshot(entry("S", sketch)))[0])

    def test_a_moved_point_or_line_can_be_updated(self):
        """(numpy's own False cannot multiply a list: Update failed for every sketch with a moved free point)"""
        for kind, tool, make in (("drill", "drill-3", self.points),
                                 ("engrave", "vbit-60-6", lambda x: lines_sketch(((x, 5), (x + 9, 5))))):
            job = job_of(plate())
            job["sketches"] = [paths.sketch_snapshot(entry("S", make(10.0)))]
            add(job, kind, tool, [{"kind": "sketch", "name": "S", "loop": None}])
            told = cam.replace_sketch(job, 0, paths.sketch_snapshot(entry("S", make(15.0))))
            self.assertIn("5.00 mm aside", told[0])

    @staticmethod
    def points(x):
        sketch = cad.Sketch("XY")
        vertex = cad.Vertex(x, 10.0)
        sketch.vertices.append(vertex)
        sketch.points_free.append(vertex)
        return sketch

    def test_turning_the_part_over_asks_for_every_engraving(self):
        job = job_of(plate())
        job["sketches"] = [paths.sketch_snapshot(entry("S", lines_sketch(((10, 5), (30, 5)))))]
        op = add(job, "engrave", "vbit-60-6", [{"kind": "sketch", "name": "S", "loop": None}])
        cam.turn_setup(job, "-Z", 0)
        self.assertEqual(op["moved"], {cam.TURNED: "+Z → -Z"})

    def test_edges_of_the_plate(self):
        """Outline 260, four holes of 5 mm, the pocket 40 x 24 with corners R4."""
        geometry = paths.PartGeometry(job_of(plate()))
        length = sum(float(np.linalg.norm(p[:, 1] - p[:, 0], axis=1).sum()) for p in geometry.upper_edges())
        self.assertAlmostEqual(length, 260 + 20 * math.pi + 2 * (32 + 16) + 8 * math.pi, delta=0.3)


class ConeWindowCase(base.WindowCase):
    def test_four_tasks(self):
        self.import_plate()
        dialog = self.dialog
        self.objects += [entry("Drawing", lines_sketch(((10, 3), (30, 8), (50, 3)))),
                         entry("Name", lines_sketch(text="CAM")),
                         entry("Both", lines_sketch(((10, 3), (30, 3)), text="A"))]
        drawing, name, both = self.objects[-3:]
        # deburr everything: one click and a width
        dialog._add_operation("chamfer")
        op = dialog._operation()
        self.assertEqual(op["geometry"], [{"kind": "edges"}])
        self.assertEqual(cam.job_tool(dialog.job, op["tool"])["uid"], "vbit-90-6-blunt")
        self.type(dialog.forms["chamfer"].fields["width"][1], "0.2")
        self.assertIn("0.2 mm wide and 0.2 mm high, the tip goes 0.5 mm deep", dialog._cone_notes["chamfer"].text())
        # the outline and the holes: the top face instead of everything
        self.look(40, 3, 12.0)
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["face"])
        dialog._use_whole("edges")
        dialog._add_holes(False)
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["hole"] * 4)
        # both together, one hole taken out and put back; all edges stand for themselves
        dialog._use_whole("outline")
        dialog._use_whole("outline")
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["hole"] * 4 + ["outline"])
        self.look(74, 6)
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["hole"] * 3 + ["outline"])
        self.look(74, 6)
        self.assertEqual(len(op["geometry"]), 5)
        dialog._use_whole("edges")
        self.assertEqual(op["geometry"], [{"kind": "edges"}])
        self.assertEqual(dialog.status.text(), "Picked: All upper edges of the part")
        dialog._use_whole("outline")
        dialog._add_holes(False)
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["outline"] + ["hole"] * 4)
        # a line drawing
        dialog._add_operation("engrave")
        op = dialog._operation()
        menu = dialog.forms["engrave"].sketch_menu
        dialog._fill_sketch_menu(menu)
        self.assertEqual([action.isEnabled() for action in menu.actions()], [True] * 3)
        dialog._add_sketch(drawing, None)
        self.assertEqual((op["mode"], op["geometry"][0]["name"]), ("line", "Drawing"))
        dialog._refresh_geometry_view()
        # a name
        dialog._add_operation("engrave")
        dialog._add_sketch(name, None)
        op = dialog._operation()
        self.assertEqual(op["mode"], "carve")
        form = dialog.forms["engrave"]
        self.assertTrue(form.fields["depth"][1].isHidden())
        self.assertFalse(form.fields["max_depth"][1].isHidden())
        dialog._on_operation_edited("mode", "line")
        dialog._on_operation_edited("tool", "flat-1")
        dialog._on_operation_edited("mode", "carve")
        self.assertEqual(op["tool"], "vbit-60-6")
        dialog._add_operation("engrave")
        dialog._add_sketch(both, None)
        self.assertEqual(dialog._operation()["mode"], "line")
        # its text alone: the first line of its menu, for a V-carve
        dialog._add_operation("engrave")
        op, menu = dialog._operation(), dialog.forms["engrave"].sketch_menu
        dialog._fill_sketch_menu(menu)
        sub = [action.menu() for action in menu.actions()][2]
        self.assertEqual([action.text() for action in sub.actions()][:2], ["Only the text", "All lines and contours"])
        sub.actions()[0].trigger()
        self.assertEqual((op["mode"], op["geometry"][0]["loop"]), ("carve", "text"))
        self.assertEqual(dialog._ref_text(op["geometry"][0]), "Sketch Both, only the text")
        dialog._refresh_geometry_view()
        dialog._fill_sketch_menu(menu)
        sub = [action.menu() for action in menu.actions()][2]
        self.assertTrue(any("without its island" in action.text() for action in sub.actions()))
        # the page shows the speed the toolpath has: from the width it really cuts with
        form.fields["speed"][1].setValue(0)
        dialog.job["machine"]["max_speed"] = 200000.0
        dialog._changed()
        dialog._show_page()
        before = form.fields["speed"][1].specialValueText()
        path = paths.generate(dialog.job, op, paths.PartGeometry(dialog.job))
        self.assertLess(path["width"], 3.0)
        dialog._results[op["uid"]] = dict(path, key=dialog._keys[op["uid"]])
        dialog._show_page()
        self.assertEqual(form.fields["speed"][1].specialValueText(), f"auto  {path['speed']:.0f} rpm")
        self.assertNotEqual(form.fields["speed"][1].specialValueText(), before)
        # the same sketches are not offered for a pocket without a closed contour
        dialog._add_operation("pocket")
        menu = dialog.forms["pocket"].sketch_menu
        dialog._fill_sketch_menu(menu)
        self.assertEqual([action.isEnabled() for action in menu.actions()], [False, True, True])

    def test_what_the_window_says(self):
        """the status after Remove, a menu with more contours than fit into it, a text that is gone after Update"""
        self.import_plate()
        dialog = self.dialog
        dots = [((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1), (x, y)) for x in range(2, 38, 3) for y in (2, 6, 10, 14)]
        self.objects += [entry("Dots", lines_sketch(*dots)), entry("Name", lines_sketch(text="CAM"))]
        many, name = self.objects[-2:]
        dialog._add_operation("chamfer")
        dialog._use_whole("outline")
        dialog._remove_geometry()
        self.assertIn("Mark the lines", dialog.status.text())
        dialog.forms["chamfer"].geometry.setCurrentRow(0)
        dialog._remove_geometry()
        self.assertIn("Taken out of the list: 1 — nothing is picked now", dialog.status.text())
        dialog._add_operation("engrave")
        menu = dialog.forms["engrave"].sketch_menu
        dialog._fill_sketch_menu(menu)
        last = [action.menu() for action in menu.actions() if action.text() == "Dots"][0].actions()[-1]
        self.assertFalse(last.isEnabled())
        self.assertIn(f"{len(dots) - 40} more contours", last.text())
        op = dialog._operation()
        dialog._add_sketch(name, paths.TEXT)
        self.assertEqual(op["geometry"][0]["loop"], paths.TEXT)
        name["sketch"] = lines_sketch(((10, 3), (20, 3), (20, 9), (10, 9), (10, 3)))
        dialog._update_sources()
        self.assertIn(f"{op['name']}: the sketch 'Name' has no text any more", dialog.status.text())

    def test_an_empty_list_means_nothing(self):
        """list, picture and toolpath say the same: the last face taken out does not leave all edges of the part"""
        self.import_plate()
        dialog = self.dialog
        for way in ("button", "click"):
            dialog._add_operation("chamfer")
            op, form = dialog._operation(), dialog.forms["chamfer"]
            self.look(40, 3, 12.0)
            self.assertEqual([ref["kind"] for ref in op["geometry"]], ["face"])
            if way == "click":
                self.look(40, 3, 12.0)
            else:
                form.geometry.setCurrentRow(0)
                dialog._remove_geometry()
            self.assertEqual(op["geometry"], [], way)
            self.assertEqual(form.geometry.item(0).text(), "Nothing picked yet")
            path = paths.generate(dialog.job, op, paths.PartGeometry(dialog.job))
            self.assertEqual(path["moves"], [])
            self.assertIn("Nothing picked yet", path["messages"][0][2])
            # and it stays so in the file of the job
            self.assertEqual(cam.operation_from_data(json.loads(json.dumps(op)))["geometry"], [])

    def test_holes_as_large_as_which(self):
        """nothing marked: a chamfer asks for a hole, and does not take the diameter of the cone for one"""
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("chamfer")
        op = dialog._operation()
        dialog._add_holes(True)
        self.assertEqual(op["geometry"], [{"kind": "edges"}])
        self.assertIn("Mark a hole in the list", dialog.status.text())
        self.look(74, 6)
        dialog._add_holes(True)
        self.assertEqual([ref["kind"] for ref in op["geometry"]], ["hole"] * 4)

    def test_outline_is_drawn_without_the_holes(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("chamfer")
        with mock.patch.object(dialog.view, "set_lines", wraps=dialog.view.set_lines) as drawn:
            dialog._use_whole("outline")
        lines = [call.args[1] for call in drawn.call_args_list if call.args[0] == "picked"][-1]
        length = float(np.linalg.norm(np.asarray(lines)[:, 1] - np.asarray(lines)[:, 0], axis=1).sum())
        self.assertAlmostEqual(length, 260, delta=0.5)

    def test_a_message_of_the_calculation_shows_its_place(self):
        self.import_plate()
        dialog = self.dialog
        dialog._add_operation("chamfer")
        uid = dialog._operation()["uid"]
        dialog._shown_issues = [cam.issue("warning", "blocked", "3 mm are left out: no room, first near x 12.5 y -3.0.", uid)]
        dialog._issues = []
        dialog._fill_messages("")
        dialog._on_message_clicked(dialog.list_messages.item(0))
        self.assertEqual(dialog.view.issue_point[:2], [12.5, -3.0])

    def settle(self):
        """Until the thread that looks for the edges has sent them."""
        end = time.time() + 30
        self.app.processEvents()
        while self.dialog._edge_worker is not None and time.time() < end:
            self.app.processEvents()
            time.sleep(0.002)

    def test_edges_come_from_a_thread(self):
        """The window does not wait for the upper edges; the picture belongs to the part as it lies now."""
        self.import_plate()
        dialog, drawn = self.dialog, []
        real = dialog.view.set_lines
        def set_lines(name, lines=None, *args, **kwargs):
            if name == "picked":
                long = np.zeros(1) if lines is None else np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
                drawn.append(round(float(long.sum())))
            return real(name, lines, *args, **kwargs)
        with mock.patch.object(dialog.view, "set_lines", set_lines):
            dialog._add_operation("chamfer")
            self.assertEqual(drawn[-1], 0)
            self.settle()
            self.assertEqual(drawn[-1], 444)               # 260 + 20 pi + 96 + 8 pi
            dialog._show_page()
            self.assertIsNone(dialog._edge_worker)         # they are kept
            # on its side the plate has other upper edges, and those of before are not drawn meanwhile
            dialog._on_stock_edited("setup.up", "+X")
            self.assertEqual(drawn[-1], 0)
            self.settle()
            self.assertGreater(drawn[-1], 0)
            self.assertNotEqual(drawn[-1], 444)
            dialog._undo()
            self.settle()
            self.assertEqual(drawn[-1], 444)
        # closing does not leave the thread behind
        find = cam.find_edges
        def slow(*args, **kwargs):
            time.sleep(0.3)
            return find(*args, **kwargs)
        with mock.patch.object(cam, "find_edges", slow):
            dialog._on_stock_edited("setup.up", "-Z")
            self.app.processEvents()
            worker = dialog._edge_worker
            self.assertTrue(worker.isRunning())
            self.discard()
        self.assertIsNone(self.window._cam_dialog)
        self.assertTrue(worker.isFinished())

    def test_the_first_sketch_chooses_how_it_is_cut(self):
        """Text is carved and open lines are followed; what the user has chosen stays. One step of undo."""
        self.import_plate()
        dialog = self.dialog
        square = ((10, 3), (20, 3), (20, 9), (10, 9), (10, 3))
        self.objects += [entry("Lines", lines_sketch(((10, 3), (30, 8)))), entry("Name", lines_sketch(text="CAM")),
                         entry("Square", lines_sketch(square))]
        lines, name, frame = self.objects[-3:]
        dialog._add_operation("engrave")
        dialog._on_operation_edited("mode", "carve")
        dialog._add_sketch(frame, None)
        self.assertEqual(dialog._operation()["mode"], "carve")
        dialog._add_operation("engrave")
        dialog._on_operation_edited("mode", "carve")
        dialog._add_sketch(lines, None)
        self.assertEqual(dialog._operation()["mode"], "line")
        self.assertIn("open lines: along the lines", dialog.status.text())
        # the tool of the lines cannot carve: with the text it is another one, and both go back together
        dialog._add_operation("engrave")
        dialog._on_operation_edited("tool", "flat-1")
        before = dialog._history_index
        dialog._fill_sketch_menu(dialog.forms["engrave"].sketch_menu)
        dialog._add_sketch(name, None)
        op = dialog._operation()
        self.assertEqual((op["mode"], op["tool"], dialog._history_index), ("carve", "vbit-60-6", before + 1))
        self.assertIn("text: V-carve", dialog.status.text())
        self.assertIn("tool: V-bit 60", dialog.status.text())
        dialog._undo()
        op = dialog._operation()
        self.assertEqual((op["mode"], op["tool"], op["geometry"]), ("line", "flat-1", []))
        dialog._redo()
        op = dialog._operation()
        self.assertEqual((op["mode"], op["tool"]), ("carve", "vbit-60-6"))
        # the same by hand
        dialog._on_operation_edited("mode", "line")
        dialog._on_operation_edited("tool", "vbit-90-6-blunt")
        before = dialog._history_index
        dialog._on_operation_edited("mode", "carve")
        self.assertEqual((op["tool"], dialog._history_index), ("vbit-60-6", before + 1))
        self.assertIn("needs a tool with a cutting tip", dialog.status.text())
        dialog._undo()
        self.assertEqual((dialog._operation()["mode"], dialog._operation()["tool"]), ("line", "vbit-90-6-blunt"))

    def test_job_of_version_1_with_a_sketch(self):
        """Its copy of the sketch has no open lines: From a sketch and Update both bring them."""
        self.import_plate()
        dialog = self.dialog
        square = ((30, 20), (40, 20), (40, 30), (30, 30), (30, 20))
        self.objects.append(entry("S", lines_sketch(square, ((5, 5), (15, 5)))))
        live, new = self.objects[-1], ("chains", "chain_signature", "text_loops")
        old = {key: value for key, value in paths.sketch_snapshot(live).items() if key not in new}
        dialog.job["sketches"] = [copy.deepcopy(old)]
        ref = {"kind": "sketch", "name": "S", "loop": None}
        pocket = add(dialog.job, "pocket", "flat-3", [ref], bottom="value")
        dialog._refresh_all()
        self.assertEqual(dialog._sketch_state["S"], "ok")          # nothing is wrong with it for a pocket
        dialog._add_operation("engrave")
        dialog._add_sketch(live, None)
        self.assertIn("chains", dialog.job["sketches"][0])
        self.assertNotIn("moved", pocket)
        engraving = dialog._operation()
        # an engraving on an old copy (from a file that was edited): an error that says what to do
        dialog.job["sketches"] = [copy.deepcopy(old)]
        dialog._refresh_all()
        self.assertEqual(dialog._sketch_state["S"], "outdated")
        path = paths.generate(dialog.job, engraving, paths.PartGeometry(dialog.job))
        self.assertEqual(path["moves"], [])
        self.assertIn("press Update", path["messages"][0][2])
        dialog._update_sources()
        self.assertEqual(len(dialog.job["sketches"][0]["chains"]), 1)
        self.assertEqual(dialog._sketch_state["S"], "ok")
        self.assertNotIn("moved", pocket)
        path = paths.generate(dialog.job, engraving, paths.PartGeometry(dialog.job))
        self.assertTrue(path["moves"])

    def test_cuts_into_the_solid_part_ask_at_every_export(self):
        self.import_plate()
        dialog = self.dialog
        dialog._on_stock_edited("margin5", 0.0)
        dialog._add_operation("chamfer")
        form = dialog.forms["chamfer"]
        self.boxes.answers["Export G-code"] = base.QMessageBox.No
        self.assertEqual(self.export(), [])
        self.assertIn("cuts a chamfer of 0.5 mm into edges that are sharp in the part", self.boxes.said[-1][2])
        self.boxes.answers["Export G-code"] = base.QMessageBox.Yes
        self.assertEqual(self.export(), ["plate.nc"])
        self.type(form.fields["width"][1], "0.8")
        said = len(self.boxes.said)
        self.export()
        self.assertTrue(any("cuts a chamfer of 0.8 mm" in text for _kind, _title, text in self.boxes.said[said:]))

    def test_deepest_place_in_the_status(self):
        self.import_plate()
        dialog = self.dialog
        self.objects.append(entry("Name", lines_sketch(text="I", size=6.0)))
        dialog._add_operation("engrave")
        dialog._add_sketch(self.objects[-1], None)
        dialog._start("paths")
        self.wait()
        op = dialog._operation()
        texts = [text for _severity, code, text in dialog._results[op["uid"]]["messages"] if code == "deepest"]
        self.assertEqual(len(texts), 1)
        self.assertTrue(dialog.status.text().endswith(f"{op['name']}: {texts[0]}"), dialog.status.text())

    def test_enter_in_the_library_only_takes_the_value(self):
        """the box with OK makes it the default button when it is shown: Enter closed the window and saved"""
        library = cam.LibraryDialog(self.dialog, 0, "vbit-60-6")
        self.addCleanup(library.close)
        library.show()
        self.app.processEvents()
        field = library.forms["tools"].fields["tip_width"][1]
        self.type(field, "0.3")
        self.assertTrue(library.isVisible())
        self.assertEqual(library._current["tools"]["tip_width"], 0.3)
        self.assertAlmostEqual(library.forms["tools"].fields["flute_length"][1].value(), 4.936, places=3)
        library._new("tools", "vbit")
        self.assertIn("V-bit 90°, 3 mm", library.lists["tools"].currentItem().text())

    def test_fields_are_wide_enough_for_a_large_font(self):
        font, sized = self.app.font(), self.app.font()
        try:
            sized.setPixelSize(12)
            self.app.setFont(sized)
            self.assertEqual(cam._field_width(), cad.ui_px(cam.FIELD_WIDTH))
            sized.setPixelSize(24)
            self.app.setFont(sized)
            form = cam._Form()
            field = form.number("feed", "Feed:", 0.0, 1e5, " mm/min", special="auto  10000 mm/min")
            room = field.lineEdit()
            form.show()
            self.app.processEvents()
            self.assertGreaterEqual(room.width(), room.fontMetrics().horizontalAdvance("auto  10000 mm/min"))
            form.close()
        finally:
            self.app.setFont(font)

    def test_the_arrow_of_a_list_is_light(self):
        """the image of the style is nearly black, on a dark ground nobody sees it"""
        sheet, palette = self.app.styleSheet(), self.app.palette()
        try:
            cad._apply_dark_theme(self.app)
            brightest = {}
            for enabled in (True, False):
                combo = cam.QComboBox()
                combo.setEnabled(enabled)
                combo.resize(120, 32)
                image = combo.grab().toImage()                     # (no entry: all that is light is the arrow)
                brightest[enabled] = max(image.pixelColor(x, y).lightness() for x in range(90, 117)
                                         for y in range(8, 24))
            self.assertGreater(brightest[True], 180)
            self.assertTrue(90 < brightest[False] < 150, brightest)
        finally:
            self.app.setStyleSheet(sheet)
            self.app.setPalette(palette)

    def test_number_fields_have_arrows(self):
        """one points up and one down, and the one that leads nowhere is dim"""
        sheet, palette = self.app.styleSheet(), self.app.palette()
        try:
            cad._apply_dark_theme(self.app)
            for value, bright in ((5, (True, True)), (0, (True, False)), (10, (False, True))):
                spin = cam.QDoubleSpinBox()
                spin.setRange(0, 10)
                spin.setValue(value)
                spin.resize(spin.sizeHint())
                image, middle = spin.grab().toImage(), spin.height() // 2
                for half, (rows, light) in enumerate(zip((range(2, middle - 1), range(middle + 1, 2 * middle - 2)), bright)):
                    level = {(x, y): image.pixelColor(x, y).lightness()
                             for x in range(spin.width() - 14, spin.width() - 2) for y in rows}
                    self.assertEqual(max(level.values()) > 180, light, (value, half))
                    # how wide the arrow is in its first and in its last row
                    seen = [[x for x, y in level if y == row and level[x, y] > 80] for row in rows]
                    spans = [max(xs) - min(xs) for xs in seen if xs]
                    self.assertTrue(spans[0] < spans[-1] if half == 0 else spans[0] > spans[-1], (value, half, spans))
        finally:
            self.app.setStyleSheet(sheet)
            self.app.setPalette(palette)

    def test_number_fields_of_the_other_windows_have_arrows(self):
        """nothing in the style of a single window or field takes them away"""
        sheet, palette = self.app.styleSheet(), self.app.palette()
        try:
            cad._apply_dark_theme(self.app)
            window = cad.MainWindow()
            simulation = cad.load_addon("simplecad_simulation")
            for root in (window, cad.AssemblyDialog(window), simulation.ThermalDialog(window), cad.FanDialog(window)):
                spins = root.findChildren(cam.QAbstractSpinBox)
                self.assertGreater(len(spins), 3)
                for spin in spins:
                    spin.ensurePolished()
                    spin.resize(max(spin.sizeHint().width(), 80), spin.sizeHint().height())
                    image, middle = spin.grab().toImage(), spin.height() // 2
                    for half, rows in enumerate((range(2, middle - 1), range(middle + 1, 2 * middle - 2))):
                        spans = []
                        for y in rows:
                            seen = [x for x in range(spin.width() - 14, spin.width() - 2)
                                    if image.pixelColor(x, y).lightness() > 80]
                            spans += [seen[-1] - seen[0]] if seen else []
                        self.assertTrue(spans, (type(root).__name__, spin.toolTip()))
                        self.assertTrue(spans[0] < spans[-1] if half == 0 else spans[0] > spans[-1],
                                        (type(root).__name__, spin.toolTip(), spans))
        finally:
            self.app.setStyleSheet(sheet)
            self.app.setPalette(palette)

    def test_toolbar_follows_the_screen(self):
        """larger buttons on a screen with more dots, smaller ones when the window has no room for all"""
        simulation, scale = cad.load_addon("simplecad_simulation"), cad.ui_scale
        try:
            for window in (cam.CamDialog, simulation.ThermalDialog):
                sizes = []
                for factor in (1.0, 1.5):
                    cad.ui_scale = lambda: factor
                    dialog = window(cad.MainWindow())
                    dialog.show()
                    narrow = max(dialog.minimumSizeHint().width(), 900)
                    for width in (4000, 1700, 1366, narrow):
                        dialog.resize(width, 860)
                        self.app.processEvents()
                        bar = dialog._toolbar
                        for button, full in cad.toolbar_buttons(bar):
                            self.assertTrue(button.isVisible(), (window, factor, width, button.toolTip()))
                            self.assertLessEqual(button.mapTo(bar, cam.QPoint(button.width(), 0)).x(), bar.width(),
                                                 (window, factor, width, button.toolTip()))
                            self.assertLess(button.iconSize().height(), button.height())
                            if width == 4000 or width == narrow and window is cam.CamDialog:
                                self.assertEqual(button.size() == full, width == 4000, (window, factor, width))
                        if width == 4000:
                            sizes.append(button.height())
                    dialog.close()
                self.assertGreater(sizes[1], 1.3 * sizes[0])
        finally:
            cad.ui_scale = scale

    def test_nothing_in_the_job_panel_is_cut_off(self):
        """every page, in a small and in large fonts: whole entries, no scrolling sideways"""
        font, sized = self.app.font(), self.app.font()
        try:
            for size in (12, 18, 24):
                sized.setPixelSize(size)
                self.app.setFont(sized)
                window = cad.MainWindow() if size == 12 else window
                dialog = cam.CamDialog(window)
                dialog.resize(1700, 900)
                dialog.show()
                self.app.processEvents()
                least = dialog._job_panel.minimumWidth()
                dialog._panel_splitter.setSizes([least, 900, 360])                 # as narrow as it gets
                for index in range(dialog.pages.count()):
                    dialog.pages.setCurrentIndex(index)
                    self.app.processEvents()
                    self.assertEqual(dialog.pages.widget(index).horizontalScrollBar().maximum(), 0, (size, index))
                for name, form in dialog.forms.items():
                    for key, (kind, widget, _low) in form.fields.items():
                        if kind == "choice" and key not in ("tool", "machine"):
                            self.assertGreaterEqual(widget.width(), cam._combo_width(widget), (size, name, key))
                dialog.close()
        finally:
            self.app.setFont(font)


def load_tests(loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for case in (ConeToolCase, ConeJobCase):
        suite.addTests(loader.loadTestsFromTestCase(case))
    for name in vars(ConeWindowCase):              # (not those of the other file once more)
        if name.startswith("test_"):
            suite.addTest(ConeWindowCase(name))
    return suite


if __name__ == "__main__":
    unittest.main()
