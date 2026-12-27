"""Diode laser of the CAM add-on (simplecad_cam_laser.py) and what the other modules make of it. The numbers are worked
out by hand from a sheet of 80 x 50 x 4 mm with a hole of 20 mm in its middle, in a stock with 5 mm at the sides."""
import copy
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cam_window as base  # noqa: E402  (sets the application up)
from test_cam_window import add, cad, cam, gcode, job_of, m3, np, paths  # noqa: E402
from test_cam_window_cones import entry, lines_sketch  # noqa: E402

from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import simplecad_cam_laser as laser  # noqa: E402
import simplecad_cam_sheet as sheets  # noqa: E402
import simplecad_cam_sim as sim  # noqa: E402

APP = QApplication.instance() or QApplication([])
OUTLINE = [{"kind": "outline"}]
SQUARE = ((20, 5), (40, 5), (40, 12), (20, 12), (20, 5))


def sheet_metal(thick=4.0):
    return m3.Manifold.cube([80, 50, thick]) - m3.Manifold.cylinder(20, 10, 10, 96).translate([40, 25, -4])


def laser_machine(**values):
    return dict(copy.deepcopy(next(m for m in cam.default_machines() if m["kind"] == "laser")), **values)


def router(**values):
    """a router with a laser 30 mm to the right and 10 mm in front of its spindle"""
    return dict(copy.deepcopy(cam.default_machines()[0]), **{"travel": [400.0, 400.0, 80.0], "laser": True, "laser_offset": [30.0, -10.0],
                                                            "laser_s": 255.0, **values})


def laser_job(machine=None, material="Plywood", solid=None, margin=(5, 5, 5, 5, 0, 0), sketches=()):
    job = job_of(sheet_metal() if solid is None else solid)
    job["material"], job["machine"] = material, machine or laser_machine()
    job["setup"]["stock"]["margin"] = list(margin)
    job["sketches"] = [paths.sketch_snapshot(entry(name, sketch)) for name, sketch in sketches]
    return job


def sketch_ref(name="S", loop=None):
    return {"kind": "sketch", "name": name, "loop": loop}


def checked(job):
    result = cam.calculate(cam.job_state(job), stage="check", title="Plate")
    return result, [item for item in result["issues"] if item["severity"] == "error"], [result["toolpaths"].get(op["uid"])
                                                                                        for op in job["operations"]]


def burning(path):
    """[(start, move)] of the moves with the laser on"""
    out, at = [], path["start"][:2]
    for move in path["moves"]:
        if move[0] != "rapid" and move[-1] == "cut":
            out.append((at, move))
        at = move[1:3]
    return out


class SettingsCase(unittest.TestCase):
    def values(self, watts=10.0, material="Plywood", thick=4.0, kind="lasercut", limit=6000.0, **op):
        tool = {"kind": "laser", "diameter": 0.1, "power": watts}
        return laser.settings({"kind": kind, **op}, tool, material, {"max_feed": limit}, thick)

    def test_a_cut_needs_its_energy(self):
        """0.9 J for a mm2 of plywood, 0.28 mm deep for each watt"""
        one = self.values(thick=2.7)
        self.assertEqual((one["power"], one["passes"]), (100.0, 1))
        self.assertAlmostEqual(one["feed"], 60 * 10 / (0.9 * 2.7), delta=2.5)
        two = self.values(thick=4.0)
        self.assertEqual(two["passes"], 2)
        self.assertAlmostEqual(two["feed"], 60 * 10 / (0.9 * 2.0), delta=2.5)

    def test_thicker_weaker_or_harder_is_never_faster(self):
        def effort(**kwargs):
            found = self.values(**kwargs)
            return found["passes"] / found["feed"]
        for material in laser.STARTING:
            effort_of = [effort(material=material, thick=t) for t in (1, 2, 3, 4, 6, 8, 10)]
            self.assertEqual(effort_of, sorted(effort_of), material)
            by_power = [effort(material=material, watts=w) for w in (2, 5, 10, 20, 40)]
            self.assertEqual(by_power, sorted(by_power, reverse=True), material)

    def test_every_material_is_sorted(self):
        self.assertEqual(set(cam.MATERIALS), {*laser.STARTING, *laser.METALS, "FR-4"})
        for material in (*laser.METALS, "FR-4"):
            self.assertIn("error", [note[0] for note in self.values(material=material)["notes"]])

    def test_what_is_entered_counts(self):
        found = self.values(power=60.0, feed=222.0, passes=5)
        self.assertEqual((found["power"], found["feed"], found["passes"]), (60.0, 222.0, 5))
        slow = self.values(limit=200.0, feed=500.0)
        self.assertEqual((slow["feed"], slow["notes"][0][1]), (200.0, "limit"))

    def test_an_engraving_takes_less_power_from_a_strong_laser(self):
        weak, strong = (self.values(watts=w, kind="laserengrave") for w in (5, 20))
        self.assertGreater(weak["power"], 3.5 * strong["power"])
        self.assertEqual(strong["feed"], 3000.0)
        dense = self.values(kind="laserengrave", mode="fill", step=0.05)
        self.assertAlmostEqual(dense["power"], self.values(kind="laserengrave", mode="fill")["power"] / 2, delta=0.2)

    def test_power_word(self):
        self.assertEqual(laser.power_word(50.0, {"laser_s": 255.0}), 128)
        self.assertEqual(laser.power_word(100.0, {"laser_s": 1000.0}), 1000)
        self.assertEqual(laser.power_word(0.01, {"laser_s": 255.0}), 1)

    def test_lines_far_apart_are_burnt_no_deeper(self):
        """the power of a line that is alone must stay that of an engraving, far from that of a cut"""
        def energy(found):
            return found["power"] / 100 * 10.0 / found["feed"] * 60
        close = energy(self.values(kind="laserengrave", mode="fill"))
        for step in (0.2, 0.5, 1.0, 3.0):
            self.assertAlmostEqual(energy(self.values(kind="laserengrave", mode="fill", step=step)), close, delta=0.01)
        self.assertLess(close, 0.2 * energy(self.values(thick=1.0)))

    def test_a_slow_machine_takes_less_power(self):
        slow = self.values(watts=20.0, material="Cardboard", thick=2.0, limit=1000.0)
        self.assertEqual((slow["feed"], slow["notes"]), (1000.0, []))
        fast = self.values(watts=20.0, material="Cardboard", thick=2.0)
        self.assertAlmostEqual(slow["power"] / 1000.0, fast["power"] / fast["feed"], delta=0.001)

    def test_a_weak_laser_says_that_it_will_not_go_through(self):
        found = self.values(watts=5.0, material="MDF", thick=10.0, passes=1)
        self.assertEqual([note[1] for note in found["notes"]], ["weak"])

    def test_power_word_of_a_small_scale(self):
        self.assertEqual([laser.power_word(p, {"laser_s": 1.0}) for p in (30.0, 100.0)], [0.3, 1.0])
        self.assertEqual(laser.power_word(30.0, {"laser_s": 3.0}), 0.9)


class CutCase(unittest.TestCase):
    def test_outline_and_opening(self):
        job = laser_job()
        op = add(job, "lasercut", "laser-10", OUTLINE)
        result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        moves = burning(path)
        self.assertEqual(path["passes"], 2)
        # the hole first, half the beam inside of its edge, then the outline half a beam outside
        inner = [move for _a, move in moves if 20 < move[1] < 60 and 10 < move[2] < 40]
        self.assertEqual([move for _a, move in moves[:len(inner)]], inner)
        for _a, move in moves[:len(inner)]:
            self.assertAlmostEqual(math.hypot(move[1] - 40, move[2] - 25), 9.95, places=3)
            self.assertEqual(move[0], "arc")
        ends = np.array([move[1:3] for _a, move in moves[len(inner):]])
        np.testing.assert_allclose([ends.min(0), ends.max(0)], [[-0.05, -0.05], [80.05, 50.05]], atol=1e-6)
        self.assertEqual({move[3] for move in path["moves"]}, {4.0})                  # it stays in its focus
        burnt = sorted(set(path["depths"]))
        np.testing.assert_allclose(burnt, [-0.1, 2.0, 4.0], atol=1e-9)
        self.assertIn("loose", [message[1] for message in path["messages"]])
        # both passes around: 2 (2 pi 9.95 + 2 (80 + 50) + 2 pi 0.05)
        length = sum(math.dist(a, move[1:3]) if move[0] == "line" else 0.0 for a, move in moves)
        self.assertAlmostEqual(length, 2 * 260.0, delta=0.01)
        self.assertEqual(op["side"], "outside")

    def test_side_on_the_line_makes_it_smaller(self):
        job = laser_job()
        add(job, "lasercut", "laser-10", OUTLINE, side="on")
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        ends = np.array([move[1:3] for _a, move in burning(path)])
        np.testing.assert_allclose(ends.max(0), [80.0, 50.0], atol=1e-6)
        self.assertIn("on", [message[1] for message in path["messages"]])

    def test_a_cut_into_the_part_is_an_error(self):
        job = laser_job()
        add(job, "lasercut", "laser-10", OUTLINE, side="inside")
        _result, errors, _paths = checked(job)
        self.assertIn("solid", [item["code"] for item in errors])

    def test_a_sketch_in_the_part_is_a_warning(self):
        """what is drawn on the sheet is cut out of it: that can be meant"""
        job = laser_job(sketches=[("S", lines_sketch(SQUARE))])
        add(job, "lasercut", "laser-10", [sketch_ref()], side="inside")
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        self.assertIn(("warning", "solid"), [message[:2] for message in path["messages"]])
        ends = np.array([move[1:3] for _a, move in burning(path)])
        np.testing.assert_allclose([ends.min(0), ends.max(0)], [[20.05, 5.05], [39.95, 11.95]], atol=1e-6)

    def test_an_open_line(self):
        job = laser_job(sketches=[("S", lines_sketch(((10, 5), (70, 5))))])
        add(job, "lasercut", "laser-10", [sketch_ref()], side="on")
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        self.assertEqual([round(move[1], 6) for _a, move in burning(path)], [70.0, 10.0])      # two passes, to and fro

    def test_tabs_are_dark(self):
        job = laser_job()
        add(job, "lasercut", "laser-10", OUTLINE, tabs={"count": 4, "width": 2.0, "height": 1.0})
        result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        gaps, at = [], path["start"][:2]
        for move in path["moves"]:
            if move[0] == "rapid":
                gaps.append(math.dist(at, move[1:3]))
            at = move[1:3]
        # four in each of two passes, the last one at the end of the job; what stays is as wide as entered, the way is half the beam longer at both ends
        self.assertEqual(sum(abs(gap - 2.1) < 0.02 for gap in gaps), 7, gaps)
        self.assertNotIn("loose", [message[1] for message in path["messages"]])
        # and none in the hole: what falls out of it is waste
        inner = [move for move in path["moves"] if 25 < move[1] < 55 and 10 < move[2] < 40]
        self.assertNotIn("rapid", [move[0] for move in inner])

    def test_materials_it_cannot_cut(self):
        for material, stops in (("Aluminium", True), ("FR-4", True), ("Acrylic", False), ("MDF", False)):
            job = laser_job(material=material)
            add(job, "lasercut", "laser-10", OUTLINE, feed=300.0, passes=1)
            self.assertEqual(bool(checked(job)[1]), stops, material)

    def test_a_part_that_is_no_plate(self):
        for solid, warned in ((sheet_metal(), False), (base.plate(), True)):
            job = laser_job(solid=solid)
            add(job, "lasercut", "laser-10", OUTLINE)
            path = checked(job)[2][0]
            self.assertEqual("flat" in [message[1] for message in path["messages"]], warned)

    def test_no_laser_no_path(self):
        job = laser_job(dict(router(), laser=False))
        add(job, "lasercut", "laser-10", OUTLINE)
        result, errors, _paths = checked(job)
        self.assertIn("has no laser", " ".join(item["text"] for item in errors))
        self.assertEqual(result["programs"], [])
        job = laser_job()
        add(job, "lasercut", "flat-6", OUTLINE)
        self.assertIn("needs a laser", " ".join(item["text"] for item in checked(job)[1]))


class EngraveCase(unittest.TestCase):
    def job(self, *ways, machine=None, text=None, **values):
        job = laser_job(machine, sketches=[("S", lines_sketch(*ways, text=text))])
        add(job, "laserengrave", "laser-10", [sketch_ref()], **values)
        return job

    def test_along_the_lines(self):
        job = self.job(((5, 5), (30, 5), (30, 12)), passes=1)
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        self.assertAlmostEqual(sum(math.dist(a, move[1:3]) for a, move in burning(path)), 32.0, places=6)
        self.assertEqual(sorted(set(path["depths"]))[0], 3.9)

    def test_fill(self):
        """20 x 7 mm, the lines 0.5 mm apart: 14 of them, 19.9 mm each"""
        for angle, count, length in ((0, 14, 19.9), (90, 40, 6.9)):
            job = self.job(SQUARE, mode="fill", step=0.5, angle=angle, overscan=3.0, passes=1)
            _result, errors, (path,) = checked(job)
            self.assertEqual(errors, [])
            lines = burning(path)
            self.assertEqual(len(lines), count)
            axis = 1 if angle else 0
            for a, move in lines:
                self.assertAlmostEqual(math.dist(a, move[1:3]), length, places=6)
                self.assertAlmostEqual(a[1 - axis], move[2 - axis], places=9)
            across = np.array([a[1 - axis] for a, _move in lines])
            np.testing.assert_allclose(np.diff(across), 0.5, atol=1e-9)
            low, high = ((5, 12) if not angle else (20, 40))
            self.assertGreaterEqual(across.min(), low + 0.05 - 1e-9)
            self.assertLessEqual(across.max(), high - 0.05 + 1e-9)
            # every line is approached and left with the laser off, at the same speed
            leads = [move for move in path["moves"] if move[-1] == "lead"]
            self.assertEqual(len(leads), 2 * count)
            text = "\n".join(program["text"] for program in _result["programs"])
            self.assertEqual(len(re.findall(r"^G1 .*S0", text, re.M)), count)       # (the run-out; the run-up follows a dark move)

    def test_letters_keep_their_holes(self):
        job = self.job(text="O", mode="fill", step=0.2, passes=1)
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        snapshot = job["sketches"][0]
        region = paths.PartGeometry(job).resolve(sketch_ref(), job)["region"]
        middles = np.array([[(a[0] + move[1]) / 2, (a[1] + move[2]) / 2] for a, move in burning(path)])
        self.assertTrue(region.contains(middles).all())
        self.assertGreater(len(middles), len({round(y, 6) for y in middles[:, 1]}))     # two pieces in the rows across the hole
        self.assertTrue(snapshot["text_loops"])

    def test_where_it_does_not_belong(self):
        for way, code in ((((5, 5), (120, 5)), "beside"), (((35, 25), (45, 25)), "beside")):
            path = checked(self.job(way, passes=1))[2][0]
            self.assertIn(code, [message[1] for message in path["messages"]])


class ProgramCase(unittest.TestCase):
    def test_text_of_a_cut(self):
        job = laser_job(laser_machine(laser_s=255.0))
        add(job, "lasercut", "laser-10", OUTLINE, power=80.0, feed=300.0, passes=1, air=True)
        result, errors, _paths = checked(job)
        self.assertEqual(errors, [])
        (program,) = result["programs"]
        lines = program["text"].strip().split("\n")
        code = [line for line in lines if not line.startswith("(")]
        self.assertTrue(program["laser"])
        self.assertEqual(code[:3], ["G90 G21 G17 G94", "G54", "M5"])
        self.assertEqual(code[-3:], ["M5", "M9", "M30"])
        self.assertEqual(sum(line == "M4 S0" for line in code), 1)
        self.assertNotRegex(" ".join(code), r"M3\b")
        self.assertFalse(any("Z" in line for line in code))
        self.assertEqual({int(s) for s in re.findall(r"S(\d+)", " ".join(code))}, {0, 204})
        self.assertIn("32=1 and 30=255", program["text"])
        self.assertLessEqual(max(map(len, lines)), 72)
        # after a burning move every rapid one turns it off
        power = 0
        for line in code:
            found = re.search(r"S(\d+)", line)
            power = int(found.group(1)) if found else power
            if line.startswith("G0"):
                self.assertEqual(power, 0, line)

    def test_beside_a_spindle(self):
        """zero is the left front corner of the stock at (-10, -10): the hole is at 50, 35 from there, the spindle stands
        30 mm to the left and 10 mm behind the beam"""
        job = laser_job(router(), margin=(10, 10, 10, 10, 0, 1))
        add(job, "face", "flat-6")
        add(job, "lasercut", "laser-10", OUTLINE, passes=1)
        add(job, "profile", "flat-6", OUTLINE, tabs={"count": 4, "width": 6, "height": 2})
        result, errors, _paths = checked(job)
        self.assertEqual(errors, [])
        self.assertEqual([bool(p.get("laser")) for p in result["programs"]], [False, True, False])
        self.assertEqual(cam.program_file_names("a/b.nc", result["programs"]),
                         ["a/b_1_T7.nc", f"a/b_2_laser_T{result['programs'][1]['tool']['number']}.nc", "a/b_3_T7.nc"])
        for program in result["programs"]:
            self.assertIn("32=1" if program.get("laser") else "32=0", program["text"])
        done = gcode.interpret(result["programs"][1]["text"])
        burns = np.array([move[2][:2] for move in done.moves if move[5] > 0])
        hole = burns[np.hypot(burns[:, 0] - 20, burns[:, 1] - 45) < 11]
        np.testing.assert_allclose(np.hypot(hole[:, 0] - 20, hole[:, 1] - 45), 9.95, atol=0.003)
        np.testing.assert_allclose([burns.min(0), burns.max(0)], [[-20.05, 19.95], [60.05, 70.05]], atol=0.002)
        # one file with pauses for the mill, the laser is no tool of the spindle all the same
        job["output"]["split"] = "pause"
        programs = checked(job)[0]["programs"]
        self.assertEqual([bool(p.get("laser")) for p in programs], [False, True, False])

    def test_travel_counts_the_way_to_the_beam(self):
        """the outline needs 80.1 mm; with a milling program that starts at 0 the laser needs 25 mm more to the left"""
        for travel, stops in ((130.0, False), (100.0, True)):
            job = laser_job(router(travel=[travel, 400.0, 80.0]), margin=(5, 5, 5, 5, 0, 1))
            add(job, "face", "flat-6", stepover=40)
            add(job, "lasercut", "laser-10", OUTLINE, passes=1)
            codes = [item["code"] for item in checked(job)[1]]
            self.assertEqual("travel" in codes, stops, (travel, codes))
        job = laser_job(laser_machine(travel=[85.0, 60.0, 1.0]))          # (its Z is not used)
        add(job, "lasercut", "laser-10", OUTLINE)
        self.assertEqual(checked(job)[1], [])

    def test_no_milling_with_a_laser_only(self):
        job = laser_job(margin=(5, 5, 5, 5, 0, 1))
        add(job, "face", "flat-6")
        self.assertIn("cannot mill", " ".join(item["text"] for item in checked(job)[1]))

    def test_the_check_finds_planted_faults(self):
        job = laser_job(laser_machine())
        add(job, "lasercut", "laser-10", OUTLINE, tabs={"count": 4, "width": 2.0, "height": 1.0})
        result, errors, _paths = checked(job)
        self.assertEqual(errors, [])
        geometry = paths.PartGeometry(job)
        origin = gcode.stock_origin(job, geometry.stock_low, geometry.stock_high)
        good = result["programs"][0]
        def faults(change):
            text = change(good["text"])
            self.assertNotEqual(text, good["text"])
            return laser.check_text(job, dict(good, text=text), origin)[0]
        self.assertEqual(laser.check_text(job, good, origin)[0], [])
        def once(pattern, by):
            return lambda text: re.sub(pattern, by, text, count=1, flags=re.M)
        for name, change in {
                "burns in a rapid": lambda text: text.replace(" S0\nG1", "\nG1", 1),
                "constant power": once("^M4 S0", "M3 S0"),
                "on at the start": once("^M4 S0", "M4 S1000"),
                "not off at the end": once("^M5\nM30", "M30"),
                "too much power": lambda text: text.replace("S1000", "S1100"),
                "another power": lambda text: text.replace("S1000", "S900"),
                "another speed": lambda text: re.sub(r"F\d+", "F200", text),
                "another place": once(r"^G1 Y5 ", "G1 Y6 "),
                "a move is missing": once(r"^G1 X.*\n", ""),
                "a height": once(r"^G1 Y5 ", "G1 Y5 Z-1 "),
                "the other way around": once("^G2 ", "G3 ")}.items():
            with self.subTest(name):
                self.assertTrue([item for item in faults(change) if item["severity"] == "error"], name)

    def test_two_operations_in_one_program(self):
        """the second line begins where the first one ends: off all the same while the machine stands"""
        for second, alone in ((((30, 5), (30, 12)), 1), (((60, 5), (70, 5)), 0)):
            job = laser_job(sketches=[("S", lines_sketch(((10, 5), (30, 5)))), ("T", lines_sketch(second))])
            add(job, "laserengrave", "laser-10", [sketch_ref()], passes=1)
            add(job, "laserengrave", "laser-10", [sketch_ref("T")], passes=1, air=True)
            result, errors, _paths = checked(job)
            self.assertEqual(errors, [])
            lines = result["programs"][0]["text"].split("\n")
            self.assertEqual(lines.count("S0"), alone)
            self.assertEqual(lines.count("M8"), 1)

    def test_nobody_has_measured_the_offset(self):
        for machine, warned in ((router(laser_offset=[0.0, 0.0]), True), (router(), False), (laser_machine(), False)):
            job = laser_job(machine)
            add(job, "lasercut", "laser-10", OUTLINE)
            self.assertEqual("offset" in [item["code"] for item in checked(job)[0]["issues"]], warned)

    def test_order(self):
        job = laser_job(sketches=[("S", lines_sketch(((5, 5), (30, 5))))])
        add(job, "lasercut", "laser-10", OUTLINE)
        late = add(job, "laserengrave", "laser-10", [sketch_ref()])
        found = [item for item in checked(job)[0]["issues"] if item["code"] == "order"]
        self.assertEqual([item["op"] for item in found], [late["uid"]])
        job["operations"].reverse()
        self.assertEqual([item for item in checked(job)[0]["issues"] if item["code"] == "order"], [])

    def codes(self, job):
        result, errors, _ = checked(job)
        self.assertEqual(errors, [])
        return [issue["code"] for issue in result["issues"]]

    def test_another_work_offset_is_found(self):
        job = laser_job()
        job["setup"]["origin"]["wcs"] = "G55"
        add(job, "lasercut", geometry=OUTLINE, tool="laser-10")
        result, errors, _ = checked(job)
        self.assertEqual(errors, [])
        program = result["programs"][0]
        origin = gcode.stock_origin(job, *cam.job_stock_box(job))
        bad = dict(program, text=program["text"].replace("G55", "G54"))
        self.assertTrue(any("G54" in fault["text"] for fault in laser.check_text(job, bad, origin)[0]))

    def test_small_scale_of_the_power(self):
        job = laser_job(laser_machine(laser_s=1.0))
        add(job, "lasercut", geometry=OUTLINE, tool="laser-10", power=30.0)
        result, errors, _ = checked(job)
        self.assertEqual(errors, [])
        self.assertIn("S0.3 ", result["programs"][0]["text"])

    def test_a_cut_beside_the_stock_is_named(self):
        square = ((-30, -30), (-20, -30), (-20, -20), (-30, -20), (-30, -30))
        job = laser_job(sketches=[("S", lines_sketch(square))])
        add(job, "lasercut", geometry=[sketch_ref()], side="inside", tool="laser-10")
        self.assertIn("beside", self.codes(job))
        job = laser_job(margin=(0, 0, 0, 0, 0, 0))                 # (as large as the stock: that is no fault)
        add(job, "lasercut", geometry=OUTLINE, tool="laser-10")
        self.assertNotIn("beside", self.codes(job))

    def test_a_line_over_a_hole_is_named(self):
        job = laser_job(sketches=[("S", lines_sketch(((10, 25), (70, 25))))])
        add(job, "laserengrave", geometry=[sketch_ref()], tool="laser-10")
        self.assertIn("beside", self.codes(job))

    def test_order_only_for_what_is_loose(self):
        window = ((8, 8), (20, 8), (20, 20), (8, 20), (8, 8))
        def codes(*cuts):
            job = laser_job(sketches=[("S", lines_sketch(window)), ("L", lines_sketch(((5, 5), (75, 5))))])
            for kind, values in cuts:
                add(job, kind, tool="laser-10", **values)
            return self.codes(job)
        line = ("laserengrave", {"geometry": [sketch_ref("L")]})
        self.assertIn("order", codes(("lasercut", {"geometry": OUTLINE}), line))
        self.assertIn("order", codes(("lasercut", {"geometry": OUTLINE}), ("lasercut", {"geometry": [sketch_ref()], "side": "inside"})))
        self.assertNotIn("order", codes(("lasercut", {"geometry": OUTLINE, "tabs": {"count": 3, "width": 0.5}}), line))
        plain = laser_job(solid=m3.Manifold.cube([80, 50, 4]))     # the same cut once more
        for _ in range(2):
            add(plain, "lasercut", geometry=OUTLINE, tool="laser-10")
        self.assertNotIn("order", self.codes(plain))
        self.assertNotIn("order", codes(("lasercut", {"geometry": [sketch_ref("L")], "side": "on"}), line))      # an open line
        self.assertNotIn("order", codes(("lasercut", {"geometry": [sketch_ref()], "side": "inside"}), line))      # beside it

    def test_openings_get_no_tabs_on_the_line(self):
        job = laser_job()
        add(job, "lasercut", geometry=OUTLINE, side="on", tool="laser-10", tabs={"count": 3, "width": 1.0})
        _result, errors, (path,) = checked(job)
        self.assertEqual(errors, [])
        self.assertEqual(sum(move[0] == "rapid" for move in path["moves"]), 3 * path["passes"])      # (none in the hole)


class PlaybackCase(unittest.TestCase):
    def play(self, job):
        result, errors, found = checked(job)
        self.assertEqual(errors, [])
        geometry = paths.PartGeometry(job)
        timeline = cam.build_timeline(found, geometry.stock_high[2] + job["setup"]["clearance"])
        return sim.Playback(job, found, geometry, timeline), timeline, result, found, geometry

    def test_clock_picture_and_time_agree(self):
        for machine, mill in ((laser_machine(), False), (router(), True)):
            job = laser_job(machine, margin=(5, 5, 5, 5, 0, 1 if mill else 0),
                            sketches=[("S", lines_sketch(SQUARE))])
            if mill:
                add(job, "face", "flat-6")
            add(job, "laserengrave", "laser-10", [sketch_ref()], mode="fill", step=0.5)
            add(job, "lasercut", "laser-10", OUTLINE)
            if mill:
                add(job, "profile", "flat-6", OUTLINE, tabs={"count": 0, "width": 6, "height": 2})
            play, timeline, result, found, geometry = self.play(job)
            self.assertAlmostEqual(play.duration, result["time"], delta=1e-6)
            self.assertAlmostEqual(play.duration, gcode.run_time(job, found, geometry)[0], delta=1e-6)
            if not mill:
                self.assertEqual(set(np.round(timeline["points"][:, 2], 6)), {4.0})       # nothing goes up
            self.assertEqual(play.crashes, [])

    def test_what_it_cuts(self):
        job = laser_job()
        add(job, "lasercut", "laser-10", OUTLINE, passes=1)
        play, _timeline, _result, _found, _geometry = self.play(job)
        play.seek(play.duration)
        def height(x, y):                          # the lowest one within half a millimetre
            column, row = int((x - play.low[0]) / play.cell), int((y - play.low[1]) / play.cell)
            reach = int(math.ceil(0.5 / play.cell))
            return float(play.heights[row - reach:row + reach + 1, column - reach:column + reach + 1].min())
        for x, y, cut in ((80, 20, True), (30, 50, True), (40, 15, True), (10, 10, False), (83, 20, False), (40, 25, False)):
            self.assertAlmostEqual(height(x, y), -0.1 if cut else 4.0, places=5, msg=(x, y))
        self.assertLess(play.cell, 0.6)

    def test_what_is_drawn_is_no_fault_in_the_comparison(self):
        job = laser_job(sketches=[("S", lines_sketch(SQUARE))])
        add(job, "laserengrave", "laser-10", [sketch_ref()], mode="fill")
        add(job, "lasercut", "laser-10", OUTLINE)
        play = self.play(job)[0]
        play.seek(play.duration)
        play.prepare_comparison()
        found, _miss = play.comparison()
        column, row = int((30 - play.low[0]) / play.cell), int((8 - play.low[1]) / play.cell)
        self.assertEqual(found[row, column], sim.ALLOWED)
        self.assertNotIn(sim.OVERCUT, np.unique(found))
        self.assertNotIn(sim.REMAINING, np.unique(found))


class DataCase(unittest.TestCase):
    def test_round_trip_and_version(self):
        job = laser_job(router(), sketches=[("S", lines_sketch(SQUARE))])
        add(job, "lasercut", "laser-5", OUTLINE, power=70.0, passes=3, air=True, tabs={"count": 3, "width": 1.5, "height": 1.0})
        add(job, "laserengrave", "laser-20", [sketch_ref()], mode="fill", step=0.15, angle=90, overscan=4.0)
        data = json.loads(json.dumps(cam.job_to_data(job)))
        self.assertEqual(data["version"], 4)
        self.assertNotIn("laser", [tool["kind"] for tool in data["tools"]])       # (an older version would mill with it)
        again = cam.job_from_data(data)
        for key in ("tools", "operations", "machine"):
            self.assertEqual(json.loads(json.dumps(again[key])), json.loads(json.dumps(job[key])), key)
        plain = base.job_of(base.plate())
        plain["machine"] = copy.deepcopy(cam.default_machines()[0])
        add(plain, "face", "flat-6")
        self.assertEqual(cam.job_to_data(plain)["version"], 1)

    def test_older_versions_do_not_see_a_router_in_a_laser_machine(self):
        job = laser_job()
        data = json.loads(json.dumps(cam.job_to_data(job)))
        self.assertNotIn("machine", data)
        self.assertEqual(cam.job_from_data(data)["machine"], job["machine"])
        self.assertIn("machine", cam.job_to_data(laser_job(router())))

    def test_library_of_before_gets_the_lasers_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.json")
            tools = [tool for tool in cam.default_tools() if tool["kind"] != "laser"]
            mills, cones = cam.split_cones(tools)
            mine = dict(copy.deepcopy(cam.default_machines()[0]), uid="mine", name="Mine")
            for key in ("kind", "laser", "laser_offset", "laser_s"):
                del mine[key]
            Path(path).write_text(json.dumps({"format": cam.LIBRARY_FORMAT, "version": 2, "tools": mills, "cone_tools": cones,
                                              "machines": [mine]}), encoding="utf-8")
            try:
                cam.load_library(path)
                self.assertEqual([m["uid"] for m in cam.LIBRARY["machines"]], ["mine", "laser-400"])
                self.assertEqual(cam.LIBRARY["machines"][0]["kind"], "router")
                self.assertEqual(sum(tool["kind"] == "laser" for tool in cam.LIBRARY["tools"]), 3)
                numbers = [tool["number"] for tool in cam.LIBRARY["tools"]]
                self.assertEqual(len(numbers), len(set(numbers)))
                cam.LIBRARY["tools"] = [tool for tool in cam.LIBRARY["tools"] if tool["uid"] != "laser-5"]
                cam.save_library(path)
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                self.assertEqual([m["uid"] for m in data["machines"]], ["mine"])     # what an older version reads
                cam.load_library(path)
                self.assertEqual([m["uid"] for m in cam.LIBRARY["machines"]], ["mine", "laser-400"])
                self.assertNotIn("laser-5", [tool["uid"] for tool in cam.LIBRARY["tools"]])      # it stays deleted
            finally:
                cam.load_library()

    def test_a_tool_that_becomes_a_laser_and_back(self):
        tool = cam.tool_settings({"kind": "flat", "diameter": 6.0})
        cam.change_tool(tool, "kind", "laser")
        self.assertEqual((tool["diameter"], tool["power"], tool["data"]), (0.1, 5.0, {}))
        self.assertEqual(cam.known_tools([json.loads(json.dumps(tool))]), [tool])
        cam.change_tool(tool, "kind", "flat")
        self.assertNotIn("power", tool)
        self.assertEqual(set(tool["data"]), set(cam.MATERIALS))
        self.assertEqual(cam.known_tools([dict(cam.default_lasers(1)[0], power=None)]), [])

    def test_key_follows_what_matters(self):
        job = laser_job()
        op = add(job, "lasercut", "laser-10", OUTLINE)
        key = paths.operation_key(job, op)
        for change in (lambda: op.update(power=50.0), lambda: job.update(material="MDF"),
                       lambda: job["machine"].update(max_feed=100.0), lambda: job["tools"][0].update(power=7.0)):
            change()
            self.assertNotEqual(paths.operation_key(job, op), key)
            key = paths.operation_key(job, op)
        job["machine"]["laser_offset"] = [1.0, 2.0]                 # (only the program is written anew)
        self.assertEqual(paths.operation_key(job, op), key)


class SheetCase(unittest.TestCase):
    def test_sheet(self):
        for machine, mill in ((laser_machine(), False), (router(), True)):
            job = laser_job(machine, margin=(5, 5, 5, 5, 0, 1 if mill else 0))
            if mill:
                add(job, "face", "flat-6")
            add(job, "lasercut", "laser-10", OUTLINE)
            result, errors, _paths = checked(job)
            self.assertEqual(errors, [])
            sheet = sheets.new_sheet(job, result["programs"], result["geometry"], result["op_times"], title="Plate", files=None,
                                     seconds=result["time"])
            said = []
            write = sheets._Page.text
            def text(page, x, y, width, words, *args, **kwargs):
                said.append(words)
                return write(page, x, y, width, words, *args, **kwargs)
            with mock.patch.object(sheets._Page, "text", text):
                data, _pages = sheets.sheet_pdf(sheet)
            said = " ".join(said)
            self.assertTrue(data.startswith(b"%PDF"))
            for words in ("Laser glasses", "NEVER leave it alone", "PVC", "$32=1", "100 %", "through"):
                self.assertIn(words, said)
            self.assertEqual("Goggles" in said, mill)
            self.assertEqual("$32=0" in said, mill)
            row = sheet["rows"][-1]
            self.assertTrue(row["laser"])
            # the drawing shows the place of the beam, not that of the spindle
            beams = np.concatenate([line for size, lines in sheets._swept(sheet) if size < 1 for line in lines])
            np.testing.assert_allclose([beams.min(0), beams.max(0)], [[-0.05, -0.05], [80.05, 50.05]], atol=0.01)


class LaserWindowCase(base.WindowCase):
    def setUp(self):
        for key in ("machine", "laser"):           # (what another test has chosen last)
            cam.LIBRARY.pop(key, None)
        super().setUp()
        self.objects.clear()
        self.objects.append(base.project_object(sheet_metal(), "Plate"))
        self.objects.append(entry("S", lines_sketch(SQUARE)))
        self.objects.append(entry("Name", lines_sketch(text="Ab")))
        self.import_plate()

    def answer(self, words):
        """presses the button of the next message box whose text begins with these words"""
        def exec_(box):
            self.asked = box.text() + " " + box.informativeText()
            self.offered = [button.text() for button in box.buttons()]
            pressed = next(button for button in box.buttons() if button.text().startswith(words))
            box.clickedButton = lambda: pressed
        return mock.patch.object(QMessageBox, "exec_", exec_)

    def to_laser(self):
        with self.answer("Use Diode laser"):
            self.dialog._add_operation("lasercut")

    def test_first_cut(self):
        """a new job on a router: Laser cut offers the laser machine, and the job becomes one for a sheet"""
        dialog = self.dialog
        with self.answer("Cancel"):
            dialog._add_operation("lasercut")
        self.assertEqual(dialog.job["operations"], [])
        self.assertIn("has no laser", self.asked)
        self.to_laser()
        job, op = dialog.job, dialog._operation()
        self.assertEqual((job["machine"]["uid"], job["material"], job["setup"]["stock"]["margin"][5]), ("laser-400", "Plywood", 0.0))
        self.assertEqual((op["kind"], op["side"], op["geometry"]), ("lasercut", "outside", []))         # (the outline)
        self.assertEqual(cam.job_tool(job, op["tool"])["kind"], "laser")
        dialog._start("check"); self.wait()
        self.assertEqual([item["text"] for item in dialog._shown_issues if item["severity"] in ("error", "warning")], [])
        form = dialog.forms["lasercut"]
        watts = cam.job_tool(job, op["tool"])["power"]
        self.assertEqual(watts, 10.0)
        self.assertEqual(form.fields["power"][1].text(), "auto  100 %")
        self.assertRegex(form.fields["feed"][1].text(), r"auto  \d+ mm/min")
        self.assertIn(f"100 % of {watts:g} W", dialog._notes_labels["lasercut"].text())
        self.assertIn("4 mm of Plywood", dialog._notes_labels["lasercut"].text())
        # what the user enters stays, the rest follows
        self.type(form.fields["passes"][1], "4")
        self.assertEqual(op["passes"], 4)
        self.assertNotIn("auto", form.fields["passes"][1].text())
        self.assertTrue(form.fields["tabs.width"][1].isHidden())
        self.type(form.fields["tabs.count"][1], "4")
        self.assertFalse(form.fields["tabs.width"][1].isHidden())
        # the next one starts with the laser the user has chosen
        dialog._on_operation_edited("tool", "laser-5")
        self.assertRegex(form.fields["passes"][1].text(), "4")
        dialog._add_operation("lasercut")
        self.assertEqual(dialog._operation()["tool"], "laser-5")
        self.assertEqual(cam.read_library_file(cam.library_path())["laser"], "laser-5")
        # nothing can be milled here
        enabled = {kind: act.isEnabled() for kind, act in zip(cam.OPERATION_KINDS, dialog._add_actions)}
        self.assertEqual({kind for kind, on in enabled.items() if on}, set(cam.LASER_KINDS))

    def test_a_job_that_mills_already(self):
        """no other machine is offered: it could not mill"""
        dialog = self.dialog
        dialog._add_operation("face")
        with self.answer("Cancel"):
            dialog._add_operation("laserengrave")
        self.assertEqual(self.offered, ["Cancel", "Edit machines…"])
        dialog.job["machine"].update(laser=True, laser_offset=[30.0, -10.0])
        dialog._add_operation("laserengrave")
        self.assertEqual(dialog._operation()["kind"], "laserengrave")
        self.assertEqual(dialog.job["setup"]["stock"]["margin"][5], 1.0)
        dialog._select("machine")
        self.assertIn("$32=0 for milling", dialog.lbl_machine.text())
        self.assertIn("30 / -10 mm", dialog.lbl_machine.text())

    def test_machine_changes_there_and_back(self):
        """only values nobody has changed follow"""
        dialog = self.dialog
        router = dialog.job["machine"]["uid"]
        dialog._on_machine_edited("machine", "laser-400")
        self.assertEqual((dialog.job["material"], dialog.job["setup"]["stock"]["margin"][5]), ("Plywood", 0.0))
        dialog._show_machine()
        self.assertIn("$32=1", dialog.lbl_machine.text())
        dialog._on_machine_edited("machine", router)
        self.assertEqual((dialog.job["material"], dialog.job["setup"]["stock"]["margin"][5]), ("Aluminium", 1.0))
        dialog.job["material"], dialog.job["setup"]["stock"]["margin"][5] = "MDF", 3.0
        dialog._on_machine_edited("machine", "laser-400")
        self.assertEqual((dialog.job["material"], dialog.job["setup"]["stock"]["margin"][5]), ("MDF", 3.0))

    def test_text_is_filled_lines_are_followed(self):
        dialog = self.dialog
        dialog._on_machine_edited("machine", "laser-400")
        for name, mode in (("Name", "fill"), ("S", "line")):
            dialog._add_operation("laserengrave")
            op = dialog._operation()
            dialog._add_sketch(next(item for item in self.objects if item["name"] == name), None)
            self.assertEqual(op["geometry"], [{"kind": "sketch", "name": name, "loop": None}])
            self.assertEqual(op["mode"], mode, name)
            self.assertEqual(dialog.forms["laserengrave"].fields["step"][1].isHidden(), mode == "line")

    def test_export_and_sheet(self):
        self.to_laser()
        dialog = self.dialog
        dialog.job["output"]["sheet"] = True
        self.assertEqual(self.export(), ["plate.nc"])
        self.assertTrue(Path(self.folder, "plate_setup.pdf").read_bytes().startswith(b"%PDF"))
        text = Path(self.folder, "plate.nc").read_text(encoding="ascii")
        self.assertIn("M4 S0", text)
        said = self.boxes.said[-1][2]
        for words in ("$32=1 and $30=1000", "never leave it alone", "PVC", "scrap piece"):
            self.assertIn(words, said)
        for words in ("Clamps", "$32=0", "spindle"):
            self.assertNotIn(words, said)

    def test_export_of_mill_and_laser(self):
        dialog = self.dialog
        dialog.job["machine"].update(laser=True, laser_offset=[30.0, -10.0])
        dialog.job["material"] = "Plywood"
        dialog._changed()
        dialog._add_operation("face")
        dialog._add_operation("laserengrave")
        dialog._add_sketch(next(item for item in self.objects if item["name"] == "Name"), None)
        dialog._add_operation("profile")
        files = self.export()
        self.assertEqual(files, ["plate_1_T7.nc", "plate_2_laser_T39.nc", "plate_3_T7.nc"])
        said = self.boxes.said[-1][2]
        for words in ("Before each milling file", "$32=0 again", "30 / -10 mm beside", "plate_3_T7.nc: that surface is Z -1.00"):
            self.assertIn(words, said)
        self.assertNotIn("plate_2_laser_T39.nc: that", said)
        dialog._on_operation_edited("enabled", False, dialog.job["operations"][1]["uid"])
        files = self.export()
        self.assertIn("plate_2_laser_T39.nc", self.boxes.said[-1][2])          # left over from before

    def test_playback(self):
        self.to_laser()
        dialog = self.dialog
        dialog._start("check"); self.wait()
        clock = dialog._clock
        self.assertIsNotNone(clock)
        seen = set()
        for t in np.linspace(0.0, clock.duration * 0.999, 200):
            dialog._show_time(float(t))
            _tip, tool = dialog.view.tool_marker
            seen.add(tool["on"])
            self.assertIn("laser on" if tool["on"] else "laser off", dialog.lbl_move.text())
        self.assertEqual(seen, {True, False})

    def test_library_forms(self):
        library = cam.LibraryDialog(self.dialog, 0, "laser-10")
        self.addCleanup(library.deleteLater)
        form = library.forms["tools"]
        shown = lambda key: not form.fields[key][1].isHidden()
        self.assertEqual([shown(key) for key in ("beam", "power", "diameter", "flutes")], [True, True, False, False])
        form.fields["beam"][1].setValue(0.2)
        form.fields["power"][1].setValue(12.0)
        library._new("tools", "laser")
        self.assertEqual(library.forms["tools"].fields["name"][1].text(), "Diode laser")
        tools = library.items["tools"]
        mine = next(tool for tool in tools if tool["uid"] == "laser-10")
        self.assertEqual((mine["diameter"], mine["power"]), (0.2, 12.0))
        library = cam.LibraryDialog(self.dialog, 1, self.dialog.job["machine"]["uid"])
        self.addCleanup(library.deleteLater)
        form = library.forms["machines"]
        self.assertFalse(shown("laser_x"))
        form.fields["laser"][1].setChecked(True)
        self.assertTrue(shown("laser_x"))
        form.fields["laser_x"][1].setValue(32.0)
        form.fields["laser_y"][1].setValue(-8.0)
        form.fields["kind"][1].setCurrentIndex(1)
        self.assertEqual([shown(key) for key in ("laser", "laser_x", "laser_s", "max_speed", "travel_z")], [False, False, True, False, False])


for _name in [name for name in dir(base.WindowCase) if name.startswith("test_")]:
    setattr(LaserWindowCase, _name, None)            # (they are run in their own file)


if __name__ == "__main__":
    unittest.main()
