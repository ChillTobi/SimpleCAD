"""Clamps in the CAM add-on: their data, the check that no tool hits one (compared with a tool that is moved in small steps),
the window and the setup sheet."""
import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import test_cam_window as base  # noqa: E402  (the application and the message boxes)
import test_cam_sheet as sheet_tests  # noqa: E402
from test_cam_window import cad, cam  # noqa: E402
import simplecad_cam_clamps as clamps  # noqa: E402
import simplecad_cam_gcode as gcode  # noqa: E402

LOW, HIGH = np.array([-10.0, -10.0, 0.0]), np.array([90.0, 60.0, 14.0])        # of the stock
TOOL = {"uid": "t", "number": 1, "kind": "flat", "diameter": 6.0, "length": 25.0, "flute_length": 15.0}


class Stock:
    stock_low, stock_high = LOW, HIGH


def clamp(**values):
    return {"uid": "c", "name": "Clamp 1", "shape": "box", "x": 20.0, "y": 0.0, "width": 30.0, "depth": 20.0, "height": 10.0,
            "enabled": True, **values}


def path(start, *moves, tool=TOOL, op="o", kind="pocket"):
    return {"op": op, "kind": kind, "name": op, "tool": tool, "start": start, "moves": list(moves), "feeds": {"cut": 500.0}, "speed": 9000}


def job(*held, operations=("o",), **setup):
    return {"setup": {"clearance": 20.0, "retract": 2.0, "origin": {}, **setup, "clamps": list(held)}, "output": {},
            "operations": [{"uid": uid, "enabled": True} for uid in operations]}


def check(job, *paths):
    return clamps.check(job, paths, Stock)


def errors(problems):
    return [p for p in problems if p["severity"] == "error"]


def stepped(job, given, step=0.05):
    """the smallest way (mm) the outside of the tool and of its holder have to a clamp, with the tool moved in small steps"""
    least, clearance = math.inf, HIGH[2] + job["setup"]["clearance"]
    spots, last = [], None
    for one in given:
        x, y, z = one["start"]
        for target in ([(last[0], last[1], clearance), (x, y, clearance)] if last else [(x, y, clearance)]) + [(x, y, z)]:
            spots.append((last or target, target, None))
            last = target
        for move in one["moves"]:
            spots.append((last, tuple(move[1:4]), move[4:7] if move[0] == "arc" else None))
            last = tuple(move[1:4])
    for a, b, arc in spots:
        if arc is None:
            n = max(int(math.dist(a, b) / step), 1)
            points = np.linspace(a, b, n + 1)
        else:
            cx, cy, ccw = arc
            r, begin = math.hypot(a[0] - cx, a[1] - cy), math.atan2(a[1] - cy, a[0] - cx)
            sweep = (math.atan2(b[1] - cy, b[0] - cx) - begin) % (2 * math.pi)
            t = np.linspace(0, sweep if ccw else sweep - 2 * math.pi, max(int(10 * r / step), 2))
            points = np.column_stack((cx + r * np.cos(begin + t), cy + r * np.sin(begin + t), np.linspace(a[2], b[2], len(t))))
        for held in clamps.known(job):
            low, high = clamps.solid(held, LOW, HIGH)
            if held["shape"] == "round":
                away = np.hypot(*(points[:, :2] - (low + high)[:2] / 2).T) - (high[0] - low[0]) / 2
            else:
                away = np.hypot(*np.maximum(np.maximum(low[:2] - points[:, :2], points[:, :2] - high[:2]), 0).T)
            away = np.maximum(away, 0)
            for bottom, radius in ((0.0, TOOL["diameter"] / 2), (TOOL["length"], gcode.HOLDER_RADIUS)):
                there = points[:, 2] + bottom < high[2] - 1e-6
                if there.any():
                    least = min(least, float((away[there] - radius).min()))
    return least


class CheckCase(unittest.TestCase):
    def test_the_shank_of_a_thread_mill(self):
        """above its neck it is thicker than its teeth"""
        tool = {"uid": "t", "number": 1, "kind": "thread", "diameter": 6.0, "neck": 4.0, "flute_length": 1.5, "reach": 8.0, "shank": 12.0,
                "length": 60.0}
        held = clamp(x=20.0, y=20.0, width=20.0, depth=20.0, height=30.0)           # its top is higher than the start of the shank
        low, high = clamps.solid(held, LOW, HIGH)
        for gap, wrong in ((5.0, True), (7.5, False)):
            x, y = float(low[0]) - gap, float(low[1] + high[1]) / 2
            one = path((x, y, 40.0), ("line", x, y, 4.0, "plunge"), ("rapid", x, y, 40.0), tool=tool, kind="thread")
            self.assertEqual(bool(errors(check(job(held), one))), wrong, gap)

    def test_against_a_tool_moved_in_small_steps(self):
        dice, seen = random.Random(5), {True: 0, False: 0}
        for number in range(400):
            given, uids = [], ("a", "b")[:dice.randint(1, 2)]
            for uid in uids:
                at = [dice.uniform(-15, 95), dice.uniform(-15, 65)]
                moves, start = [], (*at, HIGH[2] + 2)
                for _ in range(dice.randint(1, 5)):
                    kind = dice.choice(("line", "line", "rapid", "arc"))
                    z = dice.choice((HIGH[2] + 2, dice.uniform(-2, 14), moves[-1][3] if moves else start[2]))
                    if kind == "arc":
                        turn, ccw = dice.uniform(0.3, 3.0), dice.random() < 0.5
                        cx, cy = at[0] + dice.uniform(-15, 15), at[1] + dice.uniform(-15, 15)
                        r, angle = math.hypot(at[0] - cx, at[1] - cy), math.atan2(at[1] - cy, at[0] - cx)
                        angle += turn if ccw else -turn
                        at = [cx + r * math.cos(angle), cy + r * math.sin(angle)]
                        moves.append(("arc", *at, z, cx, cy, ccw, "cut"))
                    else:
                        at = [dice.uniform(-15, 95), dice.uniform(-15, 65)] if dice.random() < 0.8 else at
                        moves.append((kind, *at, z, "cut")[:5 if kind == "line" else 4])
                given.append(path(start, *moves, op=uid))
            shape = dice.choice(clamps.SHAPES)
            one = clamp(shape=shape, x=dice.uniform(-20, 100), y=dice.uniform(-20, 70), width=dice.uniform(2, 40), depth=dice.uniform(2, 40),
                        height=dice.uniform(-10, 30))
            plan = job(one, operations=uids)
            gap, found = stepped(plan, given), errors(check(plan, *given))
            if gap < -0.1:
                self.assertTrue(found, (number, gap, one))
            elif gap > 0.1 and found:                      # (slanted moves are looked at in steps: a little stricter)
                self.assertTrue(self.lowered(plan, given), (number, gap, one, found))
            seen[bool(found)] += 1
        self.assertGreater(min(seen.values()), 80, seen)

    @staticmethod
    def lowered(plan, given):
        """is it hit when the clamp is as much higher as one step of the check?"""
        taller = [dict(one, height=one["height"] + clamps.STEP + 0.1) for one in plan["setup"]["clamps"]]
        return stepped(dict(plan, setup=dict(plan["setup"], clamps=taller)), given) < 0.1

    def test_what_is_said(self):
        over = path((0.0, 5.0, 16.0), ("rapid", 80.0, 5.0, 16.0))
        found = check(job(clamp()), over)
        self.assertEqual([p["severity"] for p in found], ["error"])
        self.assertIn("the tool hits Clamp 1 in a rapid move, 8.0 mm below its top", found[0]["text"])
        self.assertIn("Set Retract to more than 10 mm", found[0]["text"])
        self.assertEqual((found[0]["code"], found[0]["op"], found[0]["move"]), ("clamp", "o", 0))
        self.assertTrue(-13.1 < found[0]["point"][0] - 20 < 60)
        cut = path((0.0, 5.0, 16.0), ("line", 0.0, 5.0, 10.0, "cut"), ("line", 80.0, 5.0, 10.0, "cut"))
        self.assertIn("while it cuts, 14.0 mm", check(job(clamp()), cut)[0]["text"])
        # the first operation ends left of it, the second begins right of it
        a, b = path((0.0, 5.0, 16.0), ("line", 0.0, 5.0, 10.0, "cut"), op="a"), path((80.0, 5.0, 16.0), ("line", 80.0, 5.0, 10.0, "cut"), op="b")
        found = check(job(clamp(), operations=("a", "b"), clearance=8.0), a, b)
        self.assertEqual([(p["severity"], p["op"]) for p in found], [("error", "b"), ("warning", None)])
        self.assertIn("on the way to this operation", found[0]["text"])
        self.assertIn("Set Clearance to 12 mm", found[1]["text"])
        self.assertEqual(check(job(clamp(), operations=("a", "b"), clearance=12.0), a, b), [])

    def test_the_holder(self):
        deep = path((0.0, 5.0, 16.0), ("line", 0.0, 5.0, -2.0, "cut"))       # 10 mm beside it, 26 mm below its top
        found = check(job(clamp(height=10.0)), deep)
        self.assertIn("the holder of the tool hits Clamp 1 while it cuts, 1.0 mm below its top", found[0]["text"])
        self.assertIn("stick out further", found[0]["text"])
        self.assertEqual(check(job(clamp(height=7.9)), deep), [])            # the holder is over it
        self.assertIn("the holder of the tool passes only 0.2 mm above Clamp 1", check(job(clamp(height=8.8)), deep)[0]["text"])
        self.assertEqual(check(job(clamp(height=10.0)), dict(deep, tool=dict(TOOL, length=40.0))), [])

    def test_near_is_a_warning(self):
        beside = lambda gap: path((10 - 3 - gap, -30.0, 16.0), ("line", 10 - 3 - gap, -30.0, 10.0, "cut"), ("line", 10 - 3 - gap, 60.0, 10.0, "cut"))
        self.assertIn("passes only 1.0 mm beside Clamp 1", check(job(clamp()), beside(1.0))[0]["text"])
        self.assertEqual(check(job(clamp()), beside(1.0))[0]["severity"], "warning")
        self.assertEqual(check(job(clamp()), beside(2.1)), [])
        above = path((0.0, 5.0, 24.5), ("rapid", 80.0, 5.0, 24.5))
        self.assertIn("passes only 0.5 mm above Clamp 1", check(job(clamp()), above)[0]["text"])
        # also when an earlier move of the same height ends beside it
        self.assertIn("passes only 0.5 mm above Clamp 1",
                      check(job(clamp()), path((0.0, 5.0, 24.5), ("rapid", 6.0, 5.0, 24.5), ("rapid", 80.0, 5.0, 24.5)))[0]["text"])

    def test_every_way_with_the_tool_that_makes_it(self):
        """the tool of the operation before goes up and to the tool change, the next one comes over from there"""
        wide, thin = dict(TOOL, uid="w", number=2, diameter=20.0), dict(TOOL, uid="n", number=3, diameter=2.0, length=60.0)
        at = lambda x, y, tool, op: path((x, y, 16.0), ("line", x, y, 10.0, "cut"), tool=tool, op=op)
        # the clamp is 5 mm beside the first hole: room for the thin tool, not for the wide one, which goes away from it
        beside = clamp(x=20.0, y=0.0, width=10.0, depth=20.0, height=30.0)      # setup x 10 .. 20
        plan = job(beside, operations=("a", "b"), clearance=40.0)
        self.assertEqual(check(plan, at(5.0, 0.0, thin, "a"), at(-30.0, 0.0, wide, "b")), [])
        # over a clamp to the place of the tool change: with the wide tool it is hit, with the thin one not
        near = clamp(x=20.0, y=12.0, width=10.0, depth=5.0, height=15.0)        # setup y 2 .. 7
        for first, second, hits in ((wide, thin, 1), (thin, wide, 0)):
            plan = job(near, operations=("a", "b"), clearance=10.0)
            plan["output"] = {"split": "pause", "tool_change": [60.0, 5.0]}     # work zero: left front corner
            found = errors(check(plan, at(-20.0, -5.0, first, "a"), at(50.0, -40.0, second, "b")))
            self.assertEqual([(p["op"], "on the way to the tool change" in p["text"]) for p in found], [("a", True)] * hits)

    def test_a_laser_between_two_tools(self):
        """the files are apart then: no tool change in them, and the spindle comes from where the laser has ended"""
        beam = {"uid": "l", "number": 9, "kind": "laser", "diameter": 0.1}
        other = dict(TOOL, uid="n", number=3)
        burn = dict(path((60.0, 40.0, 14.0), ("line", 70.0, 40.0, 14.0, "cut"), tool=beam, kind="laserengrave", op="l"), depths=[13.9])
        a, b = path((0.0, 0.0, 16.0), ("line", 0.0, 0.0, 10.0, "cut"), op="a"), path((70.0, 0.0, 16.0), ("line", 70.0, 0.0, 10.0, "cut"), op="b", tool=other)
        def said(held, offset=(0.0, 0.0)):
            plan = job(held, operations=("a", "l", "b"), clearance=10.0)
            plan["output"], plan["machine"] = {"split": "pause", "tool_change": [-60.0, -60.0]}, {"laser": True, "laser_offset": list(offset)}
            return [p["op"] for p in errors(check(plan, a, burn, b))]
        self.assertEqual(said(clamp(x=-40.0, y=-40.0, width=10.0, depth=10.0, height=15.0)), [])
        between = clamp(x=78.0, y=28.0, width=4.0, depth=4.0, height=15.0)      # setup 68 .. 72, 18 .. 22
        self.assertEqual(said(between), ["b"])
        self.assertEqual(said(between, (60.0, 0.0)), [])                        # it comes from x 10

    def test_a_file_of_another_program(self):
        """no advice that cannot be followed, and nothing is said about ways at the top of the machine"""
        def found(text, **values):
            plan = cam.program_job("x.nc", "G21 G90 G17\nM3 S10000\n" + text + "M30\n", tools=cam.LIBRARY["tools"])
            plan["program"].update(box=[[0, 0, -10], [100, 60, 0]], guessed=False)
            plan["setup"]["clamps"] = [clamp(x=45.0, y=5.0, width=10.0, depth=10.0, **values)]
            return [p for p in cam.calculate(cam.job_state(plan), stage="check")["issues"] if p["code"] == "clamp"]
        low = "G0 Z5\nG0 X10 Y10\nG1 Z-2 F200\nG0 Z5\nG0 X90 Y10\nG1 Z-2\nG0 Z5\n"
        self.assertIn("change it in the program the file comes from", errors(found(low, height=8.0))[0]["text"])
        top = "G0 G53 Z0\nG0 X10 Y10\nG0 Z5\nG1 Z-2 F200\nG0 Z5\nG0 G53 Z0\nG0 X90 Y10\nG0 Z5\nG1 Z-2\nG0 Z5\nG53 G0 Z0\n"
        self.assertEqual(found(top, height=20.0), [])
        self.assertTrue(errors(found(top.replace("G0 G53 Z0\nG0 X90", "G0 X90"), height=20.0)))        # one of them at Z5

    def test_not_ticked_and_lower_than_the_stock(self):
        cut = path((0.0, 5.0, 16.0), ("rapid", 80.0, 5.0, 16.0))
        self.assertEqual(check(job(clamp(enabled=False)), cut), [])
        self.assertEqual(check(job(clamp(height=-3.0)), cut), [])
        low = path((0.0, 5.0, 16.0), ("line", 0.0, 5.0, 10.0, "cut"), ("line", 80.0, 5.0, 10.0, "cut"))
        self.assertTrue(errors(check(job(clamp(height=-3.0)), low)))

    def test_a_pointed_tool_passes_nearer_with_its_tip(self):
        tool = dict(TOOL, kind="vbit", diameter=20.0, tip_angle=90.0, tip_width=0.0)
        line = path((5.0, -30.0, 16.0), ("line", 5.0, -30.0, 13.0, "cut"), ("line", 5.0, 60.0, 13.0, "cut"), tool=tool)      # 5 mm beside it
        self.assertEqual(check(job(clamp(height=1.0)), line), [])            # 2 mm wide at that height
        self.assertTrue(errors(check(job(clamp(height=6.0)), line)))

    def test_the_laser(self):
        beam = {"uid": "l", "number": 9, "kind": "laser", "diameter": 0.1}
        cut = lambda y: dict(path((0.0, y, 14.0), ("line", 80.0, y, 14.0, "cut"), tool=beam, kind="laserengrave"), depths=[13.9])
        plan = lambda **values: job(clamp(**values))
        self.assertIn("the laser burns Clamp 1", errors(check(plan(height=-2.0), cut(5.0)))[0]["text"])
        near = check(plan(height=8.0), cut(20.0))                             # 10 mm behind it
        self.assertEqual([p["severity"] for p in near], ["warning", "warning"])
        self.assertIn("the way from where it stands to the first cut can hit it", near[1]["text"])
        self.assertIn("10 mm beside Clamp 1, which is 8 mm higher", near[0]["text"])
        self.assertEqual(check(plan(height=0.0), cut(20.0)), [])
        self.assertEqual([p["op"] for p in check(plan(height=8.0), cut(46.0))], [None])
        dark = path((0.0, 5.0, 14.0), ("rapid", 80.0, 5.0, 14.0), tool=beam, kind="laserengrave", op="a")
        self.assertEqual(check(plan(height=-2.0), dict(dark, depths=[14.0])), [])
        # one operation ends in front of it, the next one begins behind it
        two = [dict(path((25.0, y, 14.0), ("line", 26.0, y, 14.0, "cut"), tool=beam, kind="laserengrave", op=op), depths=[13.9])
               for y, op in ((-50.0, "a"), (80.0, "b"))]
        found = check(job(clamp(height=8.0), operations=("a", "b")), *two)
        self.assertEqual([(p["severity"], p["op"]) for p in found], [("warning", "b"), ("warning", None)])
        self.assertIn("the beam passes over Clamp 1", found[0]["text"])

    def test_a_calculated_laser_job(self):
        plan = base.job_of(base.plate())
        plan["machine"] = cam.machine_settings(dict(plan["machine"], kind="laser"))
        plan["material"] = "Plywood"
        beam = next(tool["uid"] for tool in cam.LIBRARY["tools"] if tool["kind"] == "laser")
        base.add(plan, "lasercut", beam, [{"kind": "outline"}])
        size = cam.job_stock_box(plan)[1] - cam.job_stock_box(plan)[0]
        plan["setup"]["clamps"] = [dict(clamps.new_clamp(plan, size), uid="c", height=-1.0)]
        said = lambda: [p for p in cam.calculate(cam.job_state(plan), stage="check")["issues"] if p["code"] == "clamp"]
        self.assertEqual(said(), [])                                           # beside the cut, lower than the stock
        plan["setup"]["clamps"][0]["x"] += 4.0
        self.assertIn("the laser burns Clamp 1", errors(said())[0]["text"])


class DataCase(unittest.TestCase):
    def test_saved_and_read(self):
        job = base.job_of(base.plate())
        self.assertLess(cam.job_to_data(job)["version"], 5)
        job["setup"]["clamps"] = [clamp(), clamp(uid="d", name="Screw 1", shape="round", enabled=False)]
        data = json.loads(json.dumps(cam.job_to_data(job)))
        self.assertEqual(data["version"], 5)                                   # an older version tells that it is one
        again = cam.job_from_data(data)
        self.assertEqual(again["setup"]["clamps"], job["setup"]["clamps"])
        self.assertNotIn("_notes", again)

    def test_damaged_clamps_are_told(self):
        job = base.job_of(base.plate())
        data = cam.job_to_data(job)
        for bad in ([clamp(), clamp(x="?"), clamp(width=-3), clamp(shape="star"), 7, clamp(height=float("nan"))], "x"):
            data["setup"]["clamps"] = bad
            again = cam.job_from_data(data)
            self.assertEqual(len(again["setup"]["clamps"]), int(bad != "x"))
            self.assertIn("clamp(s) of the job could not be read", again["_notes"][0])

    def test_what_is_not_read_counts_as_ticked_or_is_told(self):
        data = cam.job_to_data(base.job_of(base.plate()))
        data["setup"]["clamps"] = [clamp(enabled=value) for value in (None, "no", True, False)]
        self.assertEqual([one["enabled"] for one in cam.job_from_data(data)["setup"]["clamps"]], [True, True, True, False])
        self.assertIn("clamps of the job could not be read", cam.job_from_data(dict(data, setup=[1]))["_notes"][0])

    def test_new_ones_stand_at_the_four_sides(self):
        job = cam.job_new()
        for _ in range(4):
            job["setup"]["clamps"].append(clamps.new_clamp(job, HIGH - LOW))
        boxes = [clamps.solid(one, LOW, HIGH) for one in job["setup"]["clamps"]]
        self.assertEqual([one["name"] for one in job["setup"]["clamps"]], [f"Clamp {n}" for n in (1, 2, 3, 4)])
        for (low, high), axis, side in zip(boxes, (0, 0, 1, 1), (0, 1, 0, 1)):
            on = min(high[axis], HIGH[axis]) - max(low[axis], LOW[axis])
            self.assertAlmostEqual(on, 8.0)
            self.assertTrue((low if side == 0 else -high)[axis] < (LOW if side == 0 else -HIGH)[axis])

    def test_another_shape_keeps_the_middle(self):
        one = clamp()
        middle = clamps.outline(one, LOW, HIGH).mean(0)
        for shape in ("round", "box"):
            clamps.set_shape(one, shape)
            np.testing.assert_allclose(clamps.outline(one, LOW, HIGH).mean(0), middle, atol=1e-9)


class ClampWindowCase(unittest.TestCase):
    app = base.QApplication.instance() or base.QApplication([])
    setUp, discard = base.WindowCase.setUp, base.WindowCase.discard
    import_plate, wait, type = base.WindowCase.import_plate, base.WindowCase.wait, base.WindowCase.type

    def ready(self):
        self.import_plate()
        self.dialog._add_operation("profile")
        self.dialog._set_pick(None)
        self.dialog._select("clamps")

    def check(self):
        self.dialog._start("check")
        self.wait()
        return [item for item in self.dialog._shown_issues if item["code"] == "clamp"]

    def test_the_check_finds_it_and_the_export_is_blocked(self):
        dialog = self.dialog
        self.ready()
        dialog.btn_add_clamp.click()
        self.assertEqual(dialog._clamp()["name"], "Clamp 1")
        found = self.check()
        self.assertEqual({item["severity"] for item in found}, {"error", "warning"})
        self.assertEqual(dialog._hit_clamps, {dialog._clamp()["uid"]})
        self.assertEqual(dialog.view.clamps[0][2], (1.0, 0.36, 0.33))
        dialog._export()
        self.wait()
        self.assertFalse([name for name in os.listdir(self.folder) if name.endswith((".nc", ".gcode"))])
        # out of the way: the result of the check is not valid any more, then nothing is found
        dialog._on_clamp_edited("x", -70.0)                   # (the holder comes down beside the tool)
        self.assertIn("the holder of the tool hits Clamp 1", self.check()[0]["text"])
        dialog._on_clamp_edited("x", -90.0)
        self.assertIsNone(dialog._issues)
        self.assertEqual(dialog._hit_clamps, set())
        self.assertEqual([item["severity"] for item in self.check()], ["warning"])      # (Clearance)
        dialog.btn_raise_too.click()
        self.assertEqual(dialog.job["setup"]["clearance"], 17.0)
        self.assertEqual(self.check(), [])

    def test_only_the_clamp_that_is_hit_turns_red(self):
        dialog = self.dialog
        self.ready()
        for name, x in (("Clamp", -200.0), ("Clamp (left)", None)):
            dialog._add_clamp("box")
            dialog._clamp()["name"] = name
            if x is not None:
                dialog._on_clamp_edited("x", x)
        dialog._after_clamp_change()
        self.check()
        self.assertEqual(dialog._hit_clamps, {dialog.job["setup"]["clamps"][1]["uid"]})

    def test_fields_rows_and_undo(self):
        dialog = self.dialog
        self.ready()
        dialog.btn_add_screw.click()
        form = dialog.forms["clamp"]
        self.assertEqual(form._rows["width"][0].text(), "Diameter:")
        self.assertTrue(form._rows["depth"][1].isHidden())
        self.type(form.fields["height"][1], "12.5")
        self.type(form.fields["name"][1], "Bolt")
        self.assertEqual((dialog._clamp()["height"], dialog._clamp()["name"]), (12.5, "Bolt"))
        rows = [item.text(0) for item in dialog.tree.findItems("Bolt", cad.Qt.MatchStartsWith | cad.Qt.MatchRecursive)]
        self.assertEqual(rows, ["Bolt   +12.5 mm"])
        dialog._remove_selected()
        self.assertEqual((dialog.job["setup"]["clamps"], dialog._selected), ([], "clamps"))
        dialog._undo()
        self.assertEqual(dialog.job["setup"]["clamps"][0]["name"], "Bolt")

    def test_a_row_that_is_not_ticked_is_not_checked(self):
        dialog = self.dialog
        self.ready()
        dialog.btn_add_clamp.click()
        row = dialog.tree.findItems("Clamp 1", cad.Qt.MatchStartsWith | cad.Qt.MatchRecursive)[0]
        row.setCheckState(0, cad.Qt.Unchecked)
        self.app.processEvents()
        self.assertEqual(self.check(), [])
        self.assertEqual(dialog.view.clamps, [])


class SheetCase(unittest.TestCase):
    def test_the_sheet_says_where_they_stand(self):
        job = sheet_tests.plate_job()
        plain = " ".join(sheet_tests.texts_of(sheet_tests.sheet_of(job)[0])[0])
        self.assertIn("does not know your clamps", plain)
        job["setup"]["clamps"] = [clamp(x=-50.0), clamp(uid="d", name="Screw 1", shape="round", x=5.0, y=5.0, width=8.0, height=-2.0)]
        said, pages = sheet_tests.texts_of(sheet_tests.sheet_of(job)[0])
        text = " ".join(said)
        self.assertEqual(pages, 1)
        self.assertIn("Clamp 1: X -50 to -20, Y 0 to 20, top 10 mm above that of the stock; Screw 1: middle at X 5, Y 5, Ø 8, top 2 mm below", text)
        self.assertNotIn("does not know your clamps", text)


if __name__ == "__main__":
    unittest.main()
