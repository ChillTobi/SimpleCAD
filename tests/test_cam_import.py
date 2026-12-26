"""G-code of other programs in the CAM add-on (simplecad_cam_import.py and its jobs in simplecad_cam.py). The expected
ways are worked out by hand from the texts."""
import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cam_window as base  # noqa: E402  (sets the application up)
import test_cam_sheet as sheets  # noqa: E402

import numpy as np  # noqa: E402
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import simplecad_cam_import as importer  # noqa: E402

cam = base.cam

# as Fusion 360 writes for GRBL: spaces, a tool comment, G28 at both ends, arcs with I and J
FUSION = """(1001)
(T1  D=6. CR=0. - ZMIN=-3. - flat end mill)
G90 G94
G17
G21
G28 G91 Z0
G90

(2D Contour1)
S12000 M3
G54
G0 X30 Y0
G0 Z15
G0 Z5
G1 Z1 F1000
G1 Z-3 F300
G1 X10 F800
G2 X0 Y10 I0 J10
G1 Y20
G0 Z15
M5
G28 G91 Z0
G90
M30
"""
# as many controllers of larger machines want it: line numbers, no spaces, a changer, cycles
FANUC = """%
O1234 (PLATE)
N10G21G17G40G49G80G90
N20T3M6 (DRILL)
N30G0G90G54X10.Y5.S2000M3
N40G43H3Z25.
N50G83X10.Y5.Z-12.R2.Q5.F150.
N60X30.
N70G80
N80G0Z25.M5
N90T4M6
N100S8000M3
N110G0X0.Y0.
N120Z2.
N130G1Z-1.F200.
N140X40.F600.
N150G0Z25.
N160M30
%
"""


def ways(program):
    """[(code, end)] rounded"""
    return [(move[0], tuple(round(v, 4) for v in move[2])) for move in program.moves]


class ReaderCase(unittest.TestCase):
    def test_file_with_arcs_and_machine_places(self):
        program = importer.read(FUSION)
        cuts = [way for way in ways(program) if way[0]]
        self.assertEqual(cuts, [(1, (30, 0, 1)), (1, (30, 0, -3)), (1, (10, 0, -3)), (2, (0, 10, -3)), (1, (0, 20, -3))])
        cx, cy, ccw, sweep = next(move[3] for move in program.moves if move[3])
        np.testing.assert_allclose((cx, cy, sweep), (10, 10, math.pi / 2), atol=1e-9)
        self.assertFalse(ccw)
        self.assertEqual({move[4] for move in program.moves if move[0]}, {1000, 300, 800})
        self.assertEqual({move[5] for move in program.moves if move[0]}, {12000})
        # nothing sinks into the material before the file says so, and G28 goes up
        self.assertTrue(all(min(move[1][2], move[2][2]) >= 1 for move in program.moves if not move[0] and move[1][2] >= 1))
        self.assertEqual([note[1] for note in program.notes], ["machine"])
        self.assertEqual(importer.tool_sizes(FUSION), {1: 6.0})
        for line, text in enumerate(FUSION.splitlines(), 1):        # every move knows its line
            for move in program.moves:
                if move[6] == line:
                    self.assertRegex(text, "[XYZ]")

    def test_cycles_and_tool_changes(self):
        program = importer.read(FANUC)
        self.assertEqual(program.tools, [3, 4])
        runs = importer.runs(program)
        self.assertEqual([(run["number"], run["drilling"]) for run in runs], [(3, True), (4, False)])
        drilling = [move for move in program.moves if move[7] == 3 and move[0]]
        # G83 with Q5 from R2 to -12: down to -3, -8, -12, at both places, each time with the feed of the file
        self.assertEqual([(move[2][0], move[2][2]) for move in drilling],
                         [(10, -3), (10, -8), (10, -12), (30, -3), (30, -8), (30, -12)])
        self.assertEqual({move[4] for move in drilling}, {150})
        between = next(k for k, move in enumerate(program.moves) if move[2][:2] == (30, 5))
        self.assertEqual(program.moves[between][1][2], 25)           # G98: back to the initial height

    def test_inches_become_millimetres(self):
        program = importer.read("G20 G90 G17\nS5000 M3\nG0 X1 Y.5 Z.1\nG1 Z-.02 F10\nX2 F40\nG3 X2 Y1.5 R.5\nG0 Z1\nM2")
        self.assertTrue(program.inches and program.named)
        self.assertEqual([way for way in ways(program) if way[0]],
                         [(1, (25.4, 12.7, -0.508)), (1, (50.8, 12.7, -0.508)), (3, (50.8, 38.1, -0.508))])
        self.assertEqual([move[4] for move in program.moves if move[0]], [254, 1016, 1016])
        arc = next(move[3] for move in program.moves if move[3])
        np.testing.assert_allclose(arc[:2] + (arc[3],), (50.8, 25.4, math.pi), atol=1e-6)

    def test_a_file_without_a_unit(self):
        text = "M3 S1000\nG0 X0 Y0 Z1\nG1 Z-1 F100\nX2"
        program, other = importer.read(text), importer.read(text, inches=True)
        self.assertEqual([program.named, program.inches, other.inches], [False, False, True])
        self.assertIn("units", [note[1] for note in program.notes])
        self.assertEqual(ways(program)[-1][1], (2, 0, -1))
        self.assertEqual(ways(other)[-1][1], (50.8, 0, -25.4))
        self.assertTrue(importer.read("G21\n" + text, inches=True).named)
        self.assertEqual(ways(importer.read("G21\n" + text, inches=True)), ways(program))      # the file counts

    def test_arcs_with_a_radius(self):
        """R > 0 is the shorter way around, R < 0 the longer one"""
        for r, code, centre, sweep in ((10, 2, (10, 0), 90), (-10, 2, (0, 10), 270), (10, 3, (0, 10), 90), (-10, 3, (10, 0), 270)):
            program = importer.read(f"G21 G90 M3 S1\nG0 X0 Y0 Z0\nG{code} X10 Y10 R{r} F100")
            cx, cy, ccw, angle = program.moves[-1][3]
            self.assertEqual(ccw, code == 3)
            np.testing.assert_allclose((cx, cy, math.degrees(angle)), (*centre, sweep), atol=1e-6)

    def test_arcs_of_all_kinds_stay_on_their_circle(self):
        program = importer.read("G21 G90 M3 S1\nG0 X10 Y0 Z0\nG3 X10 Y0 Z-2 I-10 F100\nG18\nG0 X0 Y0 Z0\nG3 X20 Z0 I10 K0")
        path = importer.toolpath(program, importer.runs(program)[0], (1.0, 2.0, 3.0))
        points = np.asarray(cam.paths.move_points(path)[0], float) - (1, 2, 3)
        helix = points[(np.abs(np.hypot(points[:, 0], points[:, 1]) - 10) < 0.03) & (points[:, 2] > -2.001)]
        self.assertAlmostEqual(helix[:, 2].min(), -2, places=6)
        self.assertLess(points[:, 0].min(), -9.97)                    # a whole turn, not a point
        arcs = [move for move in path["moves"] if move[0] == "arc"]
        self.assertGreater(len(arcs), 1)
        # seen from +Y, G3 turns from +Z to +X: from the left end over the top to the right, G2 below
        self.assertAlmostEqual(points[:, 2].max(), 10, places=1)
        program = importer.read("G21 G90 M3 S1 G18\nG0 X0 Y0 Z0\nG2 X20 Z0 I10 K0 F1")
        self.assertAlmostEqual(min(move[2][2] for move in program.moves), -10, places=1)

    def test_centres_that_are_absolute(self):
        program = importer.read("G21 G90 M3 S1\nG0 X20 Y10 Z0\nG2 X10 Y0 I10 J10 F100")
        self.assertIn("centres", [note[1] for note in program.notes])
        np.testing.assert_allclose(program.moves[-1][3][:2], (10, 10))

    def test_relative_moves_and_a_shifted_zero(self):
        program = importer.read("G21 G90 M3 S1\nG0 X5 Y5 Z5\nG91\nG1 Z-6 F100\nX10\nG90\nG92 X0 Y0\nG1 X1 Y1\nG92.1\nG0 Z5")
        self.assertEqual(ways(program)[-4:], [(1, (5, 5, -1)), (1, (15, 5, -1)), (1, (16, 6, -1)), (0, (16, 6, 5))])

    def test_only_a_stop_without_spindle_is_a_tool_change(self):
        text = "G21 G90\nM3 S1\nG0 X0 Y0 Z5\nG1 Z-1 F1\nM0\nG1 X5\nG0 Z5\nM5\nM0\nM3 S1\nG1 Z-1\nG0 Z5\nM5\nM0\nM2"
        program = importer.read(text)
        self.assertEqual([run["number"] for run in importer.runs(program)], [None, -1])
        self.assertEqual(program.stops[-1], 9)
        self.assertEqual(len(importer.runs(importer.read(text.replace("G21", "T1 M6 G21")))), 1)

    def test_what_cannot_be_followed_is_refused(self):
        for text, word in (("G1 X#1", "variables"), ("M98 P100", "subprogram"), ("G1 X1 A90", "axis A"), ("G1 X1 E.2", "3-D printer"),
                           ("G5 X1 Y1 I1 J1", "splines"), ("G68 X0 Y0 R45", "turned"), ("G51 P2", "scaled"), ("hello world", "G-code"),
                           ("", "no moves"), ("G2 X10 Y0 R1", "too small"), ("G2 X10 Y0 I3 J3", "misses"), ("G2 X5 Y5", "centre"),
                           ("PK\0\3", "text file"), ("O100 SUB\nG1 X1", "subprograms")):
            with self.assertRaisesRegex(importer.Unreadable, word, msg=text):
                importer.read(("G21 G90 F100\nG0 X0 Y0 Z0\n" if word != "no moves" else "") + text)

    def test_what_is_assumed_is_said(self):
        for text, code in (("G1 X5", "no_feed"), ("G1 X5 F10", "spindle"), ("G41 D1 G1 X5 F1", "side"), ("G55 G1 X5 F1", "zeros"),
                           ("/G1 X5 F1", "optional"), ("G10 L2 P1 X0", "offsets"), ("G123", "g123"), ("M4 S1", "m4")):
            self.assertIn(code, [note[1] for note in importer.read("G21 G90\nG0 X0 Y0 Z0\n" + text).notes], text)
        self.assertEqual(importer.read("G21\nM3 S1\nG0 X0 Y0 Z1\nG1 Z-1 F1").notes, [])


    def ways(self, text, head="G21 G90\nM3 S1000\n"):
        """[(code, end)] of every move and the codes of the notes"""
        out = importer.read(head + text.replace(" | ", "\n"))
        return [(m[0], tuple(round(v, 3) + 0.0 for v in m[2])) for m in out.moves], [n[1] for n in out.notes], out

    def test_first_cuts_from_the_zero_point(self):
        """An axis first named by a cut: the tool stands at zero, the first side of the square is there"""
        for text in ("G0 Z5 | G1 Z-2 F100 | G1 X50 F300 | G1 Y50 | G1 X0 | G1 Y0",
                     "G91 G0 Z5 | G1 Z-7 F100 | G1 X50 F300 | G1 Y50 | G1 X-50 | G1 Y-50"):
            ways, notes, _out = self.ways(text)
            self.assertEqual([end for code, end in ways if code], [(0, 0, -2), (50, 0, -2), (50, 50, -2), (0, 50, -2), (0, 0, -2)])
            self.assertIn("start", notes)
        ways, notes, _out = self.ways("G0 Z-2 | G0 X50 | G1 Y50 F300")      # a rapid move at depth is a way too
        self.assertIn((0, (50, 0, -2)), ways)
        ways, notes, _out = self.ways("G0 Z5 | G1 Z-2 F100 | G2 X10 Y0 I5 J0")
        self.assertAlmostEqual(_out.moves[-1][3][3], math.pi)
        self.assertEqual(_out.moves[-1][1], (0, 0, -2))
        for text in ("G0 Z5 | G0 X10 Y10 | G1 Z-1 F100 | X20", "G0 X10 Y10 | G0 Z5 | G1 Z-1 F100 | X20"):
            ways, notes, out = self.ways(text)                              # above everything it may come from anywhere
            self.assertEqual((out.moves[0][1], notes), ((10, 10, 5), []))

    def test_moves_in_a_line_with_g80(self):
        ways, _n, _o = self.ways("G0 G17 G40 G49 G80 G90 X40. Y40. | G43 H1 Z10. | G1 Z-2. F100. | X60.")
        self.assertEqual(ways, [(1, (40, 40, -2)), (1, (60, 40, -2))])
        ways, _n, _o = self.ways("G0 X0 Y0 Z50 | G98 G81 X10 Y10 Z-5 R2 F100 | X20 | G80 | Z45 | X60 Y60 | G1 Z-1 | Y80")
        self.assertEqual(ways[-4:], [(0, (20, 10, 45)), (0, (60, 60, 45)), (1, (60, 60, -1)), (1, (60, 80, -1))])
        ways, notes, _o = self.ways("G0 X0 Y0 Z5 | G81 X5 Z-3 R1 F100 | G80 Z50.")
        self.assertEqual(ways[-1], (0, (5, 0, 50)))
        self.assertIn("g80", notes)

    def test_ways_to_a_place_of_the_machine(self):
        cut = "G0 X30 Y0 Z5 | G1 Z-3 F100 | X10 | "
        for text in ("G28 X0 Y0", "G28", "G53 G0 X-100 Y-100"):             # sideways while the tool is down
            _w, _n, out = self.ways(cut + text)
            self.assertEqual([n[0] for n in out.notes if n[1] == "home"], ["error"], text)
        self.assertEqual(self.ways(cut + "G28 X0 Y0")[0][-1], (0, (0, 0, -3)))     # first to the point in the line
        self.assertIn((0, (50, 50, -5)), self.ways(cut + "G0 Z15 | X50 Y50 | G90 G28 Z-5")[0])
        self.assertIn("machine_z", self.ways(cut + "G53 G0 Z-60")[1])
        self.assertIn("away", self.ways(cut + "G0 Z5 | G53 G0 X-100 | G1 Z-1")[1])
        for text in ("G91 G28 Z0 | G28 X0 Y0 | G90", "G53 G0 Z0 | G53 G0 X0 Y0", "G0 Z5 | G28 G91 Z0 | G90 | G0 X0 Y0"):
            _w, notes, out = self.ways(cut + text)
            self.assertFalse({"home", "machine_z", "away"} & set(notes), text)
            self.assertEqual(out.moves[-1][2][2], 5)

    def test_flow_of_the_program_is_refused(self):
        for text in ("o100 repeat [5]", "o100 while [1 gt 0]", "o100 if [0]", "o1 sub", "IF 1 GOTO 5", "WHILE 1 DO1"):
            with self.assertRaisesRegex(importer.Unreadable, "subprograms", msg=text):
                importer.read("G21 G0 X0 Y0 Z1\n" + text + "\nG1 X5 F1")
        self.assertTrue(importer.read("O0001 G20 G90\nG0 X1 Y1 Z1\nG1 Z-.1 F10").inches)      # code behind the number
        for text, word in (("G1 X5 F1 G0 Z20", "two commands"), ("G1 X5 X10 F1", "twice"), ("G1 X1.5e1", "exponent"),
                           ("G22 X100 Z-5", "not known")):
            with self.assertRaisesRegex(importer.Unreadable, word):
                importer.read("G21 G0 X0 Y0 Z1\n" + text)

    def test_place_at_the_start(self):
        """G92 before the first move says where the tool stands; the zero of the file is the one it makes"""
        ways, notes, out = self.ways("G92 X0 Y0 Z25 | G0 Z30 | G0 X10 Y10 | G1 Z-3 F100 | X40")
        self.assertEqual((ways[-1], notes), ((1, (40, 10, -3)), ["place"]))
        self.assertEqual(out.moves[0][1], (0, 0, 25))
        ways, notes, _out = self.ways("G0 X10 Y10 Z5 | G92 X0 Y0 | G1 Z-3 F100 | X40")
        self.assertEqual((ways[-1], notes), ((1, (50, 10, -3)), ["shifted"]))

    def test_centres_hold_for_the_whole_file(self):
        """A full circle fits every centre: the arc after it shows how the centres are meant"""
        _w, notes, out = self.ways("G0 X20 Y10 Z5 | G1 Z-1 F100 | G2 X20 Y10 I10 J10 | G2 X10 Y0 I10 J10")
        self.assertEqual([m[3][:2] for m in out.moves if m[3]], [(10, 10), (10, 10)])
        self.assertIn("centres", notes)
        self.assertIn("circles", self.ways("G0 X20 Y10 Z5 | G1 Z-1 F100 | G2 I10 J10")[1])
        self.assertNotIn("circles", self.ways("G91.1 G0 X20 Y10 Z5 | G1 Z-1 F100 | G2 I10 J10")[1])
        self.assertIn("inexact", self.ways("G0 X0 Y0 Z5 | G1 Z-1 F100 | G2 X10.04 Y0 I5 J0")[1])

    def test_offsets_are_no_moves(self):
        ways, notes, _out = self.ways("G0 X0 Y0 Z25 | G43.1 Z-10 | G1 X10 F100")
        self.assertEqual(ways, [(1, (10, 0, 25))])
        self.assertIn("g43.1", notes)
        self.assertIn("zeros", self.ways("G0 X0 Y0 Z25 | G1 Z-1 F100 | G54.1 P2 | X5")[1])

    def test_waiting_times(self):
        _w, _n, out = self.ways("G0 X0 Y0 Z5 | G82 X0 Y0 Z-5 R1 P20 F300 | X10 | X20")
        self.assertEqual([(out.moves[place - 1][2], seconds) for _l, place, seconds in out.dwells],
                         [((x, 0, -5), 20) for x in (0, 10, 20)])
        _w, notes, out = self.ways("G0 X0 Y0 Z5 | G1 Z-1 F100 | G4 P1000 | G0 Z5")
        self.assertEqual((out.dwells[0][1:], notes), ((1, 1.0), ["dwell"]))

    def test_sizes_only_from_comments(self):
        for text, inches, sizes in (("T1 D1 M6", False, {}), ("N20 T6 H6 D6 M06", False, {}), ("(T3 1/4 D=1/4 FLAT)", True, {}),
                                    ("(T3 DIA.10.0)", False, {}), ("(T1 D=8. CR=0. - ZMIN=-4.)", False, {1: 8.0}),
                                    ("; T2 D=0.25", True, {2: 6.35})):
            self.assertEqual(importer.tool_sizes(text, inches), sizes, text)

    def test_stock_of_a_file_with_zero_on_the_table(self):
        _w, _n, out = self.ways("G0 Z30 | G0 X0 Y0 | G1 Z12 F200 | G1 X100 F800 | G1 Z6 | G1 X0 | G1 Z-0.2 | G1 X100 | G0 Z30")
        low, high = importer.stock_guess(out, {None: 3.0})
        self.assertEqual((low[2], high[2]), (0, 12))
        _w, notes, out = self.ways("G0 X0 Y0 Z5 | X50 Y50 | Z20")            # only rapid moves: nothing in their way
        self.assertIn("nothing", notes)
        self.assertLess(importer.stock_guess(out, {})[1][2], 5)

    def test_what_grbl_does_not_know_is_named(self):
        _w, _n, out = self.ways("G43 H1 G0 X0 Y0 Z5 | G83 X1 Y1 Z-9 R1 Q3000 F9")
        note = next(n for n in out.notes if n[1] == "grbl")
        self.assertIn("G43, G83", note[3])
        self.assertIn("peck", [n[1] for n in out.notes])
        self.assertEqual(max(m[1][2] - m[2][2] for m in out.moves if m[0]), 3.25)

    def test_brackets_and_line_ends(self):
        for text in ("(slot (6mm) G1 X10 F100", "(slot (6mm)) G1 X10 F100", "(Tasche\x85 5mm) G1 X10 F100", "G1 X10 F100\x0c", "G1 X10 F100\n\x1a"):
            out = importer.read("G21 M3 S1 G0 X0 Y0 Z1\n" + text)
            self.assertEqual((out.moves[-1][2], out.moves[-1][6]), ((10, 0, 1), 2), text)


class JobCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def job(self, text=FUSION, **more):
        return cam.program_job("file.nc", text, tools=cam.LIBRARY["tools"], **more)

    def checked(self, job):
        return cam.calculate(cam.job_state(job), stage="check", title="x")

    def codes(self, job):
        return {item["code"]: item for item in self.checked(job)["issues"]}

    def test_stock_and_tools_are_guessed(self):
        job = self.job()
        self.assertEqual([(op["kind"], op["number"], op["guessed"]) for op in job["operations"]], [("gcode", None, False)])
        self.assertEqual(job["tools"][0]["diameter"], 6)
        np.testing.assert_allclose(job["program"]["box"], [[-3, -3, -3], [33, 23, 0]], atol=0.011)
        self.assertEqual(job["setup"]["clearance"], 15)
        codes = self.codes(job)
        self.assertIn("stock", codes)
        self.assertNotIn("guessed", codes)
        self.assertFalse([item for item in codes.values() if item["severity"] == "error"], codes)
        job = self.job(FANUC)
        self.assertEqual([(op["name"], op["guessed"], cam.job_tool(job, op["tool"])["kind"]) for op in job["operations"]],
                         [("Tool 3 of the file", True, "drill"), ("Tool 4 of the file", True, "flat")])
        self.assertIn("guessed", self.codes(job))

    def test_the_gcode_is_shown_as_it_is(self):
        job = self.job()
        result = self.checked(job)
        program, = result["programs"]
        self.assertEqual(program["text"], FUSION)
        path = result["toolpaths"][job["operations"][0]["uid"]]
        timeline = cam.build_timeline([path], 15.0)
        table = cam.line_pieces(program, timeline, {job["operations"][0]["uid"]: 0})
        lines = FUSION.splitlines()
        for text, end in (("G1 X10 F800", (10, 0, -3)), ("G1 Y20", (0, 20, -3)), ("G2 X0 Y10 I0 J10", (0, 10, -3))):
            piece = table[lines.index(text) + 1]
            np.testing.assert_allclose(timeline["points"][piece + 1], end, atol=1e-6)

    def test_errors_of_the_file_are_found(self):
        """A rapid move through the stock, a way outside the machine, a cut while the spindle stands, nothing cut at all"""
        job = self.job(FUSION.replace("G0 Z15\nM5", "G0 X30 Y20\nG0 Z15\nM5"))
        item = self.codes(job)["rapid"]
        self.assertEqual(item["severity"], "error")
        self.assertEqual(item["op"], job["operations"][0]["uid"])
        job = self.job(FUSION.replace("G1 Y20", "G1 Y900"))
        self.assertEqual(self.codes(job)["travel"]["severity"], "error")
        self.assertIn("spindle", self.codes(self.job(FUSION.replace("S12000 M3", ""))))
        job = self.job()
        job["program"].update(box=[[100, 100, -3], [120, 120, 0]], guessed=False)
        codes = self.codes(job)
        self.assertIn("beside", codes)
        self.assertNotIn("stock", codes)

    def test_own_files_come_back_as_they_were(self):
        """What SimpleCAD writes and what is read from it are the same job: tools, ways, time, and no error against the part"""
        for split in ("pause", "tool"):
            job = sheets.plate_job(split=split)
            first = cam.calculate(cam.job_state(job), stage="check", title="Plate")
            paths_there = [first["toolpaths"][op["uid"]] for op in job["operations"]]
            surface = cam.gcode.simulate(job, paths_there, first["geometry"]).problems
            self.assertFalse([item for item in surface if item["severity"] == "error"])
            for number, program in enumerate(first["programs"]):
                again = self.job(program["text"])
                self.assertEqual([op["guessed"] for op in again["operations"]], [False] * (3 if split == "pause" else 1))
                self.assertEqual([cam.job_tool(again, op["tool"])["number"] for op in again["operations"]],
                                 [7, 21, 7] if split == "pause" else [[7, 21, 7][number]])
                again["components"], again["setup"] = job["components"], base.copy.deepcopy(job["setup"])
                again["machine"] = job["machine"]
                cam.fit_clearance(again)
                result = self.checked(again)
                if split == "pause":              # (a single file of several does not know what was cut before)
                    self.assertFalse([item for item in result["issues"] if item["severity"] == "error"], result["issues"])
                cut = lambda toolpaths: np.concatenate([[move[1:4] for move in path["moves"] if move[0] in ("line", "arc")]
                                                        for path in toolpaths])
                mine = cut([path for path in program["toolpaths"]])
                back = cut([result["toolpaths"][op["uid"]] for op in again["operations"]])
                np.testing.assert_allclose(back.min(0), mine.min(0), atol=0.002)
                np.testing.assert_allclose(back.max(0), mine.max(0), atol=0.002)
                self.assertLess(abs(result["time"] - sum(first["op_times"][path["op"]] for path in program["toolpaths"])),
                                0.05 * first["time"])

    def test_job_in_the_project(self):
        job = self.job(FANUC)
        job["program"]["guessed"] = False
        data = json.loads(json.dumps(cam.job_to_data(job)))
        self.assertEqual(data["version"], 3)
        back = cam.job_from_data(data)
        self.assertNotIn("_notes", {key for key, value in back.items() if value})
        self.assertEqual(json.loads(json.dumps(cam.job_to_data(back))), data)
        self.assertEqual([cam.operation_key(back, op) for op in back["operations"]],
                         [cam.operation_key(job, op) for op in job["operations"]])
        for damage in (lambda d: d["program"].pop("text"), lambda d: d["program"].update(box=[[0, 0, 0], [0, 0, 0]]),
                       lambda d: d["program"].update(text="G1 X#1"), lambda d: d.pop("program"), lambda d: d["operations"].pop()):
            broken = json.loads(json.dumps(data))
            damage(broken)
            back = cam.job_from_data(broken)
            self.assertFalse(back.get("program") or back["operations"])
            self.assertIn("open its file again", " ".join(back["_notes"]))
        # an ordinary job is not touched by all this
        self.assertEqual(cam.job_to_data(sheets.plate_job())["version"], 1)


class WindowCase(unittest.TestCase):
    def test_what_was_set_stays_when_read_again(self):
        self.open(FANUC)
        dialog = self.dialog
        op = dialog.job["operations"][1]
        op.update(name="Holes", enabled=False)
        dialog.job["program"].update(box=[[-9, -9, -30], [90, 90, 0]], guessed=False)
        dialog._read_again()
        self.wait()
        now = dialog.job["operations"][1]
        self.assertEqual((now["uid"], now["name"], now["enabled"]), (op["uid"], "Holes", False))
        dialog._on_program_edited("inches", True)
        self.wait()
        self.assertEqual(dialog.job["program"]["box"], [[-9, -9, -30], [90, 90, 0]])
        for op in dialog.job["operations"]:
            op["enabled"] = False
        with mock.patch.object(QMessageBox, "information") as said:
            dialog._start("check")
        self.assertIn("No tool of the file is ticked", said.call_args[0][2])

    def test_an_operation_without_its_tool(self):
        self.open(FANUC)
        self.dialog.job["operations"][0]["tool"] = "gone"
        self.dialog._changed()
        self.dialog._start("check")
        self.wait()
        self.assertTrue(any("Choose the tool" in text for text in self.texts()), self.texts())

    setUpClass = classmethod(base.WindowCase.setUpClass.__func__)
    for _name in ("setUp", "discard", "import_plate", "look", "wait", "type"):
        locals()[_name] = getattr(base.WindowCase, _name)
    del _name

    def open(self, text, name="file.nc"):
        path = os.path.join(self.folder, name)
        Path(path).write_bytes(text if isinstance(text, bytes) else text.encode())
        with mock.patch.object(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (path, ""))):
            self.dialog._import_program()
        self.wait()
        return path

    def texts(self):
        return [self.dialog.list_messages.item(k).text() for k in range(self.dialog.list_messages.count())]

    def test_open_look_and_play(self):
        self.open(FUSION)
        dialog = self.dialog
        self.assertEqual(dialog._selected, "program")
        self.assertEqual(dialog.txt_code.toPlainText(), FUSION)
        self.assertIn("file.nc", dialog.lbl_file.text())
        self.assertTrue(dialog._all_current())
        self.assertEqual(dialog._why_nothing_plays(), "")
        self.assertFalse(dialog.has_unsaved_changes())
        for act in (*dialog._add_actions, dialog.act_export, dialog.act_sheet, dialog.act_pick):
            self.assertFalse(act.isEnabled())
        self.assertTrue(dialog.act_check.isEnabled())
        # a click on a line shows its move
        line = FUSION.splitlines().index("G1 X10 F800")
        cursor = dialog.txt_code.textCursor()
        cursor.setPosition(dialog.txt_code.document().findBlockByNumber(line).position())
        dialog.txt_code.setTextCursor(cursor)
        self.assertIn("X 10.000", dialog.lbl_move.text())
        dialog._prepare_play()
        self.wait()
        self.assertIsNotNone(dialog._play)
        self.assertEqual(len(dialog._play.crashes), 0)
        # for a new job everything is there again
        with mock.patch.object(dialog, "_confirm_close", lambda: True):
            dialog._new_job()
        self.assertTrue(all(act.isEnabled() for act in (*dialog._add_actions, dialog.act_export, dialog.act_sheet)))
        self.assertNotIn("program", dialog.job)

    def test_tool_and_stock_are_entered(self):
        self.open(FANUC)
        dialog = self.dialog
        self.assertTrue(any("does not say how large" in text for text in self.texts()))
        box = [list(corner) for corner in dialog.job["program"]["box"]]
        op = dialog.job["operations"][1]
        dialog._select(f"op:{op['uid']}")
        self.assertFalse(dialog.btn_remove.isEnabled() or dialog.btn_up.isEnabled() or dialog.btn_duplicate.isEnabled())
        combo = dialog.forms["gcode"].fields["tool"][1]
        small = next(tool for tool in cam.LIBRARY["tools"] if tool["kind"] == "flat" and tool["diameter"] == 3)
        combo.setCurrentIndex(combo.findData(small["uid"]))
        self.assertEqual((op["tool"], op["guessed"]), (small["uid"], False))
        self.assertNotEqual(dialog.job["program"]["box"], box)        # the guessed box follows the tool
        dialog._select("stock")
        form = dialog.forms["stock"]
        shown = {key for key, (_kind, widget, _low) in form.fields.items() if not widget.isHidden()}
        self.assertEqual(shown, {f"box{end}{axis}" for end in (0, 1) for axis in range(3)})
        self.type(form.fields["box02"][1], "-20")
        self.assertEqual(dialog.job["program"]["box"][0][2], -20)
        self.assertFalse(dialog.job["program"]["guessed"])
        dialog._start("check")
        self.wait()
        self.assertFalse(any("size of the stock does not stand" in text for text in self.texts()))
        self.type(form.fields["box02"][1], "50")                      # never above its other edge
        low, high = dialog.job["program"]["box"]
        self.assertLess(low[2], high[2])
        dialog.act_undo.trigger()
        self.assertEqual(dialog.job["program"]["box"][0][2], -20)

    def test_a_part_to_compare_with(self):
        self.open(FUSION)
        dialog = self.dialog
        self.assertFalse(self.window_entry())
        self.import_plate()
        self.assertFalse(cam.own_stock(dialog.job))
        self.assertIsNotNone(dialog._why_nothing_plays())
        dialog._select("origin")
        form = dialog.forms["origin"]
        for axis, place in (("x", "left"), ("y", "front"), ("z", "top")):
            combo = form.fields[axis][1]
            combo.setCurrentIndex(combo.findData(place))
        dialog._select("stock")
        for key in ("margin0", "margin2"):
            self.type(dialog.forms["stock"].fields[key][1], "0")
        dialog._start("check")
        self.wait()
        self.assertEqual(dialog._why_nothing_plays(), "")
        path = dialog._results[dialog.job["operations"][0]["uid"]]
        zero = dialog._origin_point()
        np.testing.assert_allclose(path["moves"][-1][1:3], np.add((0, 20), zero[:2]), atol=1e-6)
        self.assertTrue(any("into the part" in text for text in self.texts()), self.texts())
        # without the part the file has its own zero point again
        dialog._select("part:0")
        dialog._remove_selected()
        self.assertTrue(cam.own_stock(dialog.job))
        np.testing.assert_allclose(dialog._origin_point(), 0, atol=1e-9)

    def window_entry(self):
        return self.dialog._window._bound_cam_entry()

    def test_the_other_unit(self):
        self.open("M3 S1000\nG0 X0 Y0 Z1\nG1 Z-1 F10\nX2\nG0 Z1\nM2")
        dialog = self.dialog
        combo = dialog.forms["program"].fields["unit"][1]
        self.assertTrue(combo.isEnabled())
        size = lambda: np.ptp(dialog.job["program"]["box"], axis=0)[0]
        self.assertAlmostEqual(size(), 8, places=1)
        combo.setCurrentIndex(combo.findData(True))
        self.wait()
        self.assertAlmostEqual(size(), 56.8, places=1)
        self.assertTrue(any("converted to mm" in text or "read as inches" in text for text in self.texts()), self.texts())
        dialog.act_undo.trigger()
        self.assertAlmostEqual(size(), 8, places=1)
        self.open(FUSION)
        self.assertFalse(combo.isEnabled())                           # G21 stands in the file

    def test_read_again_and_save(self):
        path = self.open(FANUC)
        dialog = self.dialog
        op = dialog.job["operations"][1]
        dialog._select(f"op:{op['uid']}")
        small = next(tool for tool in cam.LIBRARY["tools"] if tool["kind"] == "flat" and tool["diameter"] == 3)
        combo = dialog.forms["gcode"].fields["tool"][1]
        combo.setCurrentIndex(combo.findData(small["uid"]))
        Path(path).write_text(FANUC.replace("X40.", "X55."))
        dialog._select("program")
        dialog.btn_read_again.click()
        self.wait()
        self.assertEqual([op["tool"] == small["uid"] for op in dialog.job["operations"]], [False, True])
        self.assertAlmostEqual(dialog.job["program"]["box"][1][0], 56.5, places=1)
        dialog._save()
        entry = self.window_entry()
        self.assertTrue(entry)
        self.assertFalse(dialog.has_unsaved_changes())
        os.remove(path)
        dialog.btn_read_again.click()
        self.assertEqual(self.boxes.said[-1][0], "critical")
        self.assertIn("X55.", dialog.job["program"]["text"])

    def test_a_file_that_cannot_be_read_changes_nothing(self):
        self.import_plate()
        before = cam.job_state(self.dialog.job)
        for text in ("G1 X#1", b"\x00\x01\x02binary", ""):
            self.open(text)
            self.assertEqual(self.boxes.said[-1][0], "critical")
            self.assertIn("cannot be shown", self.boxes.said[-1][2])
            self.assertEqual(cam.state_key(before), cam.state_key(cam.job_state(self.dialog.job)))

    def test_a_large_file_is_shown_before_it_is_checked(self):
        with mock.patch.object(cam, "AUTO_CHECK_MOVES", 5):
            self.open(FUSION)
        self.assertIsNone(self.dialog._issues)
        self.assertTrue(self.dialog._all_current())
        self.assertIn("not checked yet", self.dialog.status.text())


if __name__ == "__main__":
    unittest.main()
