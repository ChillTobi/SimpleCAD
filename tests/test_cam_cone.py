"""Tests of the checks, the G-code and the playback with V-bits, chamfer mills and engraving cutters (all of them a cone
with a flat tip).

Run from the repository folder:   python -m unittest tests.test_cam_cone -v
(or:  python tests/test_cam_cone.py).  Takes about a quarter of a minute.

The toolpaths are made by hand, so the right answer is known. The heights of the stock are compared with a slow cutter
of this file that knows only the places of the tool: it stands there every few hundredths of a millimetre, and every
cell gets the lowest height. The exact test is compared with the distance from a cone to a few blocks.
"""
import math
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cam_gcode import FLAT, Part, Path, box, codes, job_of  # noqa: E402
import manifold3d as m3  # noqa: E402
import simplecad_cam as cam  # noqa: E402
import simplecad_cam_gcode as gcode  # noqa: E402
import simplecad_cam_sim as sim  # noqa: E402


def vbit(angle=60.0, d=6.0, tip=0.0, flute=12.0, **more):
    return dict({"uid": "v", "number": 5, "name": "", "kind": "vbit", "diameter": d, "flutes": 2,
                 "flute_length": flute, "length": 30.0, "tip_angle": angle, "tip_width": tip, "centre_cutting": True,
                 "ramp_angle": 3.0}, **more)


def groove(tool, made_for=None, deeper=0.0, shift=0.0, wide=4.0, long=30.0):
    """V-carve of a rectangle 10 .. 10 + long, 10 .. 10 + wide: its spine and the four ways into the corners"""
    c, h = gcode._cone(made_for or tool), wide/2
    z = -(h - gcode._tip(made_for or tool))*c - deeper
    x0, x1, y, r = 10 + shift, 10 + long + shift, 10 + h, gcode._tip(tool)
    p = Path("text", tool, (x0 + h, y, 2), kind="engrave", allowed=[{
        "region": [[(10, 10), (10 + long, 10), (10 + long, 10 + wide), (10, 10 + wide)]], "bottom": -h*c, "top": 0.0,
        "groove": True}])
    p.line(z=z).line(x1 - h)
    for ex, ey in ((x1 - r, 10 + r), (x1 - r, 10 + wide - r)):
        p.line(ex, ey, -deeper).line(x1 - h, y, z)
    p.line(x0 + h)
    for ex, ey in ((x0 + r, 10 + r), (x0 + r, 10 + wide - r)):
        p.line(ex, ey, -deeper).line(x0 + h, y, z)
    p.rapid(z=2)
    return p.data


def job(*paths, **op):
    out = job_of(*paths)
    out["machine"].update(max_plunge=5000)
    for o in out["operations"]:
        o.update({"geometry": [{"kind": "sketch", "name": "s"}], "stepdown": 9.0}, **op)
    return out


def chamfer(tool, width, below=0.3, deeper=0.0, allowed=True):
    """round a plate 60 x 40, with arcs at the corners"""
    c = gcode._cone(tool)
    r, z = gcode._tip(tool) + below/c, -width*c - below - deeper
    p = Path("chamfer", tool, (0, -r, 2), kind="chamfer")
    p.line(z=z).line(60, -r).arc(60 + r, 0, 60, 0, True).line(60 + r, 40).arc(60, 40 + r, 60, 40, True).line(0, 40 + r)
    p.arc(-r, 40, 0, 40, True).line(-r, 0).arc(0, -r, 0, 0, True).rapid(z=2)
    if allowed:
        w = width
        rim = [(0, 0), (60, 0), (60, 40), (0, 40)], [(w, w), (w, 40 - w), (60 - w, 40 - w), (60 - w, w)]
        p.data["allowed"] = [{"region": list(rim), "bottom": -w*c, "top": 0.0}]
    return p.data


def places(path, step):
    """places of the tip along a toolpath, from the numbers of its moves alone"""
    at, out = np.array(path["start"], float), []
    for move in path["moves"]:
        end = np.array(move[1:4], float)
        if move[0] == "arc":
            c = np.array(move[4:6])
            p, q = at[:2] - c, end[:2] - c
            start, turn = math.atan2(p[1], p[0]), math.atan2(q[1], q[0]) - math.atan2(p[1], p[0])
            turn = turn % (2*math.pi) if move[6] else -(-turn % (2*math.pi))
            t = np.linspace(0, 1, int(math.hypot(turn*np.hypot(*p), end[2] - at[2])/step) + 2)
            r = np.hypot(*p) + (np.hypot(*q) - np.hypot(*p))*t
            out.append(np.column_stack((c[0] + r*np.cos(start + turn*t), c[1] + r*np.sin(start + turn*t),
                                        at[2] + (end[2] - at[2])*t)))
        else:
            out.append(at + (end - at)*np.linspace(0, 1, int(math.dist(at, end)/step) + 2)[:, None])
        at = end
    return np.concatenate(out)


def slow_cut(tool, tips, x, y, heights, grow):
    """lowers a copy of the heights with the tool standing at the tips; grow: so much larger is it"""
    out, cell, cone = heights.astype(float), x[1] - x[0], 1/math.tan(math.radians(tool["tip_angle"]/2))
    tips, radius = tips[tips[:, 2] < 0], tool["diameter"]/2 + grow
    n = int(radius/cell) + 1
    i, j = (m.ravel() for m in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)))
    for q in np.array_split(tips, len(tips)//1000 + 1):
        row, column = (np.rint((q[:, k] - v[0])/cell).astype(int)[:, None] + m for k, v, m in ((1, y, i), (0, x, j)))
        away = np.hypot(x[0] + column*cell - q[:, :1], y[0] + row*cell - q[:, 1:2])
        ok = (away <= radius) & (row >= 0) & (row < len(y)) & (column >= 0) & (column < len(x))
        z = q[:, 2:3] + np.maximum(away - tool["tip_width"]/2, 0.0)*cone
        np.minimum.at(out, (row[ok], column[ok]), z[ok])
    return out


def bevelled(width, height):
    """plate 60 x 40 x 10 with a chamfer all around its upper side"""
    top = box(width, 60 - width, width, 40 - width, -10, 0)
    return Part(m3.Manifold.batch_hull([box(0, 60, 0, 40, -10, -height), top]), (5, 5, 5, 5, 0, 0))


class Cone(unittest.TestCase):
    plate = Part(box(0, 60, 0, 40, -10, 0), (5, 5, 5, 5, 0, 0))

    def found(self, path, part=None, severity="error", **op):
        return codes(gcode.check(job(path, **op), [path], part or self.plate), severity)

    def test_height_under_a_moving_cone(self):
        rng = np.random.default_rng(3)
        for angle in (15, 60, 90, 140):
            c = 1/math.tan(math.radians(angle/2))
            for tip in (0.0, 0.4):
                for slope in (0.0, 0.5, -0.9*c, 3*c):
                    a = np.array([0.3, -0.2, -1.0])
                    b = a + (2.0, 1.0, slope*math.hypot(2, 1))
                    p = rng.uniform(-4, 6, (80, 2))
                    z = gcode._under_cone(p[:, 0], p[:, 1], a[None], b[None], tip, c, 3.0)
                    q = a + (b - a)*np.linspace(0, 1, 4001)[:, None]
                    r = np.hypot(p[:, 0] - q[:, :1], p[:, 1] - q[:, 1:2])
                    true = np.where(r <= 3.0, q[:, 2:] + np.maximum(r - tip, 0)*c, np.inf).min(0)
                    both = np.isfinite(true)
                    self.assertTrue((z[both] <= true[both] + 1e-9).all())
                    self.assertLess((true[both] - z[both]).max(), 2.3/4000*(abs(slope) + c) + 1e-9)

    def compare_with_the_slow_cutter(self, tool, path, cell, step):
        cone, work = gcode._cone(tool), job(path)
        result = gcode.simulate(work, [path], self.plate, cell)
        x, y = result.x, result.y
        raw = np.where((x > -5) & (x < 65) & (y[:, None] > -5) & (y[:, None] < 45), 0.0, -10.0)
        # at the rim of the tool a cell belongs to either side; arcs are cut as chords of 5 um
        large, small = (slow_cut(tool, places(path, step), x, y, raw, grow) for grow in (0.012, -0.012 - step))
        self.assertLess((result.heights - small).max(), 0.009*cone + 1e-4)                # nothing is left standing
        self.assertLess((large - result.heights).max(), 0.009*cone + step*(1 + cone) + 1e-4)      # nothing too deep
        play = sim.Playback(work, [path], self.plate, cam.build_timeline([path], 12.0), cell)
        play.seek(play.duration)
        i, j = (np.rint((v - w[0])/cell).astype(int) for v, w in ((play.y, result.y), (play.x, result.x)))
        if abs(result.x[j] - play.x).max() < 1e-6 and abs(result.y[i] - play.y).max() < 1e-6:
            self.assertLess(np.abs(result.heights[np.ix_(i, j)] - play.heights).max(), 1e-5)
            return True
        return False

    def test_against_a_slow_cutter(self):
        """lines, level and sloping, steep ones, arcs, helices and plunges"""
        rng, same = np.random.default_rng(11), 0
        for angle, d, tip in ((20, 3, 0.1), (60, 6, 0), (90, 6, 2.0), (120, 12, 0.2), (170, 6, 1.0)):
            tool, z = vbit(angle, d, tip, 50.0, length=90.0), lambda: -float(rng.uniform(0.2, 6))
            p = Path("text", tool, (30, 20, 2), kind="engrave")
            for _ in range(2):
                x, y = rng.uniform(10, 50), rng.uniform(10, 30)
                p.rapid(x, y).line(z=z()).line(rng.uniform(5, 55), rng.uniform(5, 35)).line(x, y, z())
                p.line(x + 0.3, y - 0.4, z()).arc(x + 6.3, y - 0.4, x + 3.3, y - 0.4, bool(rng.integers(2)))
                p.arc(x + 3.3, y + 2.6, x + 3.3, y - 0.4, bool(rng.integers(2)), z()).rapid(z=2)
            with self.subTest(angle=angle):
                same += self.compare_with_the_slow_cutter(tool, p.data, 0.25, 0.04)
        self.assertGreater(same, 0)

    def test_thousands_of_tiny_moves(self):
        """a wavy way that goes up and down within a few cells of the map: moves must not be joined to ways across"""
        tool = vbit(60, 6, 0.1, 50.0)
        p = Path("text", tool, (20, 20, 2), kind="engrave").line(z=-2)
        for t in np.linspace(0, 1, 2600)[1:]:
            p.line(20 + 20*t, 20 + 3*math.sin(20*t), -2 - 0.4*math.sin(180*t))
        p.rapid(z=2)
        self.compare_with_the_slow_cutter(tool, p.data, 0.31, 0.03)

    def test_straightened(self):
        rng = np.random.default_rng(2)
        p = np.cumsum(rng.uniform(-0.0008, 0.0008, (900, 3)) + np.array([0.02, 0.01, 0.005]), axis=0)
        p[400:, 0] -= 0.06*np.arange(500)                          # a bend
        a, b = np.vstack((p[:-1], [(0, 0, 0)])), np.vstack((p[1:], [(1, 0, 0)]))           # and one that lies apart
        c, d, first = gcode._straightened(a, b)
        self.assertLess(len(c), 60)
        self.assertTrue(np.array_equal(c, a[first]) and np.array_equal(d[-1], b[-1]))
        self.assertEqual(first[-1], 899)
        for start, end, i, j in zip(c, d, first, np.r_[first[1:], 900]):
            w = p[i:j] - start if i < 899 else np.zeros((1, 3))
            t = np.clip(w @ (end - start)/max((end - start) @ (end - start), 1e-30), 0, 1)
            self.assertLess(np.linalg.norm(w - t[:, None]*(end - start), axis=1).max(), gcode.STRAIGHT + 1e-9)

    def test_exact_test_against_blocks(self):
        """A way is lifted until the cone reaches 0.03 .. 0.1 mm over the blocks; what is wider than the tolerance has
        to be found, what is less must not."""
        found = {True: 0, False: 0}
        for seed in range(70):
            rng = np.random.default_rng(seed)
            blocks = [(0, 60, 0, 40, -5.0)]
            for _ in range(3):
                x, y = rng.uniform(5, 45), rng.uniform(5, 28)
                blocks.append((x, x + rng.uniform(2, 12), y, y + rng.uniform(2, 10), float(rng.uniform(-4.5, 0))))
            part = Part(m3.Manifold.batch_boolean([box(*b[:4], -10, b[4]) for b in blocks], m3.OpType.Add))
            tool = vbit(float(rng.choice([20, 60, 90, 120])), 6.0, float(rng.choice([0.1, 1.0])), 50.0)
            cone, tip = gcode._cone(tool), gcode._tip(tool)
            p, (x, y) = Path("text", tool, (*rng.uniform(5, 35, 2), 0), kind="engrave"), rng.uniform(5, 35, 2)
            p.line(*rng.uniform(5, 35, 2)).line(x, y, -0.5)
            if seed % 3:
                p.arc(40 - x, 40 - y, 20, 20, True)
            way = places(p.data, 0.02)
            def reach(lift):
                """widest reach of the discs of the cone over the blocks, at the height of their tops"""
                most = 0.0
                for x0, x1, y0, y1, top in blocks:
                    up = top - way[:, 2] - lift
                    away = np.hypot(np.maximum(np.maximum(x0 - way[:, 0], way[:, 0] - x1), 0),
                                    np.maximum(np.maximum(y0 - way[:, 1], way[:, 1] - y1), 0))
                    over = np.minimum(tip + up/cone, 3.0) - away
                    most = max(most, float(over[up > 0.06].max(initial=0.0)))
                return most
            low, high, want = -5.0, 6.0, rng.uniform(0.03, 0.1)
            for _ in range(30):
                middle = (low + high)/2
                low, high = (middle, high) if reach(middle) > want else (low, middle)
            for lift, much, clear in ((low - 0.05, True, reach(low) > 0.07),
                                      (high + 0.02, False, reach(high) < 0.045)):
                if not clear:
                    continue
                moves = [(m[0], *m[1:3], m[3] + lift, *m[4:]) for m in p.moves]
                path = dict(p.data, start=(*p.data["start"][:2], p.data["start"][2] + lift), moves=moves)
                problem = gcode._gouges(path, gcode._Moves(path), part, gcode._Sections(part))
                with self.subTest(seed=seed, lift=lift):
                    self.assertEqual(problem is not None, much)
                found[much] += 1
        self.assertGreater(min(found.values()), 15)

    def test_v_carve_is_exact_in_the_stock(self):
        for tool in (vbit(60), vbit(90), vbit(40, tip=0.2)):
            path = groove(tool)
            for cell in (0.31, 0.1):
                result = gcode.simulate(job(path), [path], self.plate, cell)
                x, y = np.meshgrid(result.x, result.y)
                d = np.minimum(np.minimum(x - 10, 40 - x), np.minimum(y - 10, 14 - y))
                want = np.where(d > 0, -np.minimum(d, 2 - gcode._tip(tool))*gcode._cone(tool), 0.0)
                on = (x > 0) & (x < 60) & (y > 0) & (y < 40)
                self.assertGreater((result.heights - want)[on].min(), -1e-5)            # nowhere too deep
                if not tool["tip_width"]:
                    self.assertLess((result.heights - want)[on].max(), 1e-5)

    def test_v_carve(self):
        for tool in (vbit(60), vbit(90), vbit(40, tip=0.2), vbit(120)):
            self.assertEqual(self.found(groove(tool)), [])
            self.assertEqual(self.found(groove(tool), severity="warning"), [])
            self.assertIn("gouge", self.found(groove(tool, deeper=0.07*gcode._cone(tool))))
            self.assertIn("gouge", self.found(groove(tool, shift=0.1)))
        self.assertIn("gouge", self.found(groove(vbit(60), made_for=vbit(50))))
        self.assertIn("outline", self.found(groove(vbit(60), made_for=vbit(75)), severity="warning"))

    def test_v_carve_through_beside_and_over_nothing(self):
        path, plate, margin = groove(vbit(60)), box(0, 60, 0, 40, -10, 0), (5, 5, 5, 5, 0, 0)        # 3.46 deep
        for code, solid in (("through", box(0, 60, 0, 40, -3.4, 0)),
                            ("through", plate - box(15, 30, 5, 20, -11, -3)),
                            ("beside", box(0, 60, 20, 40, -10, 0)),
                            ("air", plate - box(5, 50, 5, 20, -5, 1))):
            self.assertIn(code, self.found(path, Part(solid, margin)))
        # a hollow that only the flank of the tool comes near to, and one that leaves a little
        self.assertIn("through", self.found(path, Part(plate - box(15, 30, 13, 20, -11, -1.5), margin)))
        self.assertIn("through", self.found(path, Part(plate - box(15, 30, 5, 20, -11, -3.6), margin), "warning"))
        # the toolpath leaves exactly 0.3 mm when the thickness is its limit: rounding is no reason to warn
        path = groove(vbit(60, tip=0.6))                         # (its flat tip is as deep in every cell)
        deep = min(move[3] for move in path["moves"])
        for left, warned in ((0.3 - 1e-6, False), (0.297, True)):
            codes = self.found(path, Part(box(0, 60, 0, 40, deep - left, 0), margin), "warning")
            self.assertEqual("through" in codes, warned, left)

    def test_only_a_sketch_opens_the_part(self):
        path = groove(vbit(60))
        self.assertIn("gouge", self.found(path, geometry=[{"kind": "outline"}]))

    def test_passes_and_flutes(self):
        path = groove(vbit(60))
        self.assertIn("pass_depth", self.found(path, stepdown=1.0))
        self.assertIn("flute_length", self.found(groove(vbit(60, flute=2.0))))
        path = groove(vbit(60, tip=1.0, centre_cutting=False))
        self.assertIn("plunge", self.found(path))

    def test_chamfer(self):
        for tool in (vbit(60, tip=0.4), vbit(90, tip=0.4), vbit(120, tip=0.4)):
            self.assertEqual(self.found(chamfer(tool, 0.8), width=0.8), [])
            self.assertEqual(self.found(chamfer(tool, 0.8), width=0.8, severity="warning"), [])
            self.assertIn("gouge", self.found(chamfer(tool, 0.8, deeper=0.07*gcode._cone(tool)), width=0.8))
            self.assertIn("gouge", self.found(chamfer(tool, 0.8, allowed=False), width=0.8))
            self.assertIn("gouge", self.found(chamfer(tool, 0.8), width=0.4))
        path = dict(chamfer(vbit(90, tip=0.4), 0.8), tool=vbit(60, tip=0.4))
        self.assertIn("outline", self.found(path, width=0.8, severity="warning"))

    def test_an_allowance_that_makes_no_sense_allows_nothing(self):
        path = chamfer(vbit(90, tip=0.4), 0.8)
        good = path["allowed"][0]
        for wrong in ("x", 5, [{}], [None], [dict(good, region="x")], [dict(good, bottom=None)],
                      [{"region": good["region"], "bottom": good["bottom"]}]):
            path["allowed"] = wrong
            self.assertIn("gouge", self.found(path, width=0.8), wrong)

    def test_a_cut_into_the_part_has_a_place(self):
        path = chamfer(vbit(90, tip=0.4), 0.8, allowed=False)
        said = [i["text"] for i in gcode.check(job(path, width=0.8), [path], self.plate) if i["code"] == "gouge"]
        self.assertRegex(said[0], r"near x -?[\d.]+ y -?[\d.]+")

    def test_changed_tool(self):
        path = groove(vbit(60))
        for change in ({"tip_angle": 61.0}, {"tip_width": 0.1}):
            work = job(path)
            work["tools"][0].update(change)
            self.assertIn("outdated", codes(gcode.check(work, [path], self.plate), "error"))

    def test_a_wall_across_the_line(self):
        """what stands higher than the engraved face is not meant, wherever the drawing goes"""
        part = Part(box(0, 60, 0, 40, -10, 0) + box(20, 25, 0, 40, -1, 3), (5, 5, 5, 5, 0, 0))
        for tool in (vbit(60, tip=0.1), dict(FLAT, diameter=1.0, uid="f1", flute_length=8.0)):
            half = 0.5 if tool["kind"] == "flat" else 0.05 + 0.4*math.tan(math.radians(30))
            path = Path("text", tool, (5, 20, 5), kind="engrave").rapid(z=4).line(z=-0.4).line(50).rapid(z=5).data
            path["allowed"] = [{"region": [[(4, 20 - half), (51, 20 - half), (51, 20 + half), (4, 20 + half)]],
                                "bottom": -0.4, "top": 0.0}]
            self.assertIn("gouge", self.found(path, part))
            self.assertNotIn("gouge", self.found(path))

    def test_an_engraving_is_held_to_its_depth(self):
        path = groove(vbit(90))                       # 2 mm deep
        for mode, key in (("line", "depth"), ("carve", "max_depth")):
            self.assertEqual(self.found(path, mode=mode, **{key: 2.0}), [])
            self.assertIn("gouge", self.found(path, mode=mode, **{key: 1.8}))
        self.assertEqual(self.found(path, mode="carve", max_depth=0.0), [])

    def test_rapid_moves(self):
        """a V-bit that goes sideways through the stock too fast, also when it ends beside it"""
        for tool in (vbit(60), vbit(20, tip=0.1), vbit(150, tip=1.0)):
            path = Path("text", tool, (-20, 20, 2), kind="engrave").rapid(z=-0.5).rapid(80).rapid(z=2).data
            self.assertIn("rapid", self.found(path))
        path = Path("text", vbit(60), (30, 20, 2), kind="engrave").rapid(z=-0.5).rapid(z=2).data
        self.assertIn("rapid", self.found(path))
        # back into its own groove, a little above the ground: nothing is there
        path = Path("text", vbit(60), (10, 20, 2), kind="engrave").line(z=-2).line(30).rapid(z=2).rapid(20).rapid(z=-1)
        self.assertNotIn("rapid", self.found(path.line(z=-2).rapid(z=2).data))

    def test_a_steep_way_is_a_plunge(self):
        """a flat tip that does not cut must not be pressed into the material, neither straight nor steeply"""
        for tool, found in ((vbit(90, tip=2.0, centre_cutting=False), True), (vbit(90, tip=2.0), False)):
            path = Path("text", tool, (20, 20, 2), kind="engrave").line(z=0.2).line(21, z=-1.8).line(40).rapid(z=2).data
            self.assertEqual("plunge" in self.found(path), found)
            path = Path("text", tool, (20, 20, 2), kind="engrave").line(z=0.2).line(50, z=-1.8).line(40).rapid(z=2).data
            self.assertNotIn("plunge", self.found(path))

    def test_what_is_gone_for_later_operations(self):
        """never more than the cone has cut, height by height"""
        path = groove(vbit(60))
        own = gcode._allowed(job(path), path, self.plate)
        cleared = gcode._Cleared([(own, gcode._Moves(path), path["tool"])])
        for z in (-3.0, -1.9, -1.0, -0.3, 0.0):
            wide = 2 + z/gcode._cone(path["tool"])
            true = m3.CrossSection.square((30, 4)).translate((10, 10)).offset(-(2 - wide), m3.JoinType.Miter, 4.0, 16)
            gone = cleared.section(z)
            self.assertLess((gone - true.offset(0.003, m3.JoinType.Miter, 4.0, 16)).area(), 1e-6)
            self.assertGreater(gone.area(), 0.6*true.area())
        # an end mill that follows and is not allowed to cut there may be in the groove, but not beside it
        for y, found in ((12.0, False), (13.5, True)):
            mill = Path("mill", dict(FLAT, diameter=1.0, uid="f1"), (14, y, 2)).line(z=-0.5).line(30).rapid(z=2).data
            work = job(path, mill)
            work["operations"][1]["geometry"] = []
            wrong = [p for p in gcode.check(work, [path, mill], self.plate) if p["code"] == "gouge"]
            self.assertEqual(bool(wrong), found)

    def test_thin_walls(self):
        """a wall between two pockets, chamfered on both sides by two operations"""
        tool = vbit(90, tip=0.2, flute=4.0)
        for thick, found in ((1.4, True), (2.2, False)):
            part = Part(box(0, 60, 0, 40, -10, 0) - box(10, 50, 5, 20, -6, 1) - box(10, 50, 20 + thick, 35, -6, 1),
                        (5, 5, 5, 5, 0, 0))
            paths = []
            for name, y, side in (("one", 20.0, 1), ("two", 20.0 + thick, -1)):
                p = Path(name, tool, (13, y - side*0.2, 2), kind="chamfer").line(z=-1.1).line(47).rapid(z=2).data
                low, high = sorted((y, y + side))
                p["allowed"] = [{"region": [[(10, low), (50, low), (50, high), (10, high)]], "bottom": -1.0,
                                 "top": 0.0}]
                paths.append(p)
            for some in (paths, paths[:1]):
                problems = gcode.check(job(*some, width=1.0), some, part)
                self.assertEqual("thin" in codes(problems, "warning"), found and len(some) == 2)
                self.assertNotIn("gouge", codes(problems))

    def test_the_tool_in_words(self):
        for name, angle, tip, text in (
                ("V-bit 60°, 6 mm", 60.0, 0.1, "V-bit 60 deg, 6 mm, tip 0.1 mm"),         # (the name says it already)
                ("V-bit 60°, 6 mm", 60.0, 0.0, "V-bit 60 deg, 6 mm"),
                ("V-bit 60°, 6 mm", 90.0, 0.0, "V-bit 60 deg, 6 mm, 6 mm 90 deg V-bit"),
                ("old one", 60.0, 0.1, "old one, 6 mm 60 deg V-bit, tip 0.1 mm"),
                ("", 22.5, 0.0, "6 mm 22.5 deg V-bit")):
            self.assertEqual(gcode._comment(gcode._tool_text(vbit(angle, name=name, tip=tip))), f"(tool 5: {text})")

    def test_playback(self):
        """the same stock as in the check, also half way along a sloping move"""
        path = groove(vbit(60))
        work, part = job(path), Part(box(0, 60, 0, 40, -10, 0), (2, 2, 2, 2, 0, 0))
        play = sim.Playback(work, [path], part, cam.build_timeline([path], 12.0), 0.2)
        play.seek(play.duration)
        self.assertLess(np.abs(gcode.simulate(work, [path], part, 0.2).heights - play.heights).max(), 1e-6)
        whole = play.heights.copy()
        play.seek(0.7*play.duration)
        tip = np.asarray(play.position(play.time)[0])
        j, i = np.argmin(np.abs(play.x - tip[0])), np.argmin(np.abs(play.y - tip[1]))
        self.assertLess(play.heights[i, j], tip[2] + 0.15*gcode._cone(path["tool"]) + 1e-3)
        self.assertGreater(int((play.heights > whole + 1e-3).sum()), 50)
        play.seek(play.duration)
        self.assertTrue(np.array_equal(whole, play.heights))

    def shown(self, path, part, **op):
        """(cells of every meaning, lowest and highest difference) along one side of the plate, 1 mm wide"""
        play = sim.Playback(job(path, **op), [path], part, cam.build_timeline([path], 12.0), 0.1)
        play.seek(play.duration)
        what, value = play.comparison()
        some = np.ix_((play.y > 0) & (play.y < 1), (play.x > 2) & (play.x < 58))
        what, value = what[some].ravel(), value[some]
        return np.bincount(what, minlength=8)/len(what), float(value.min()), float(value.max())

    def test_colours_of_a_chamfer(self):
        """right, too deep, not deep enough; a chamfer of the part and one the user cuts into a sharp edge"""
        for angle in (60, 90, 120):
            tool = vbit(angle, tip=0.4)
            part, sharp = bevelled(1.0, gcode._cone(tool)), self.plate
            with self.subTest(angle=angle):
                share, low, high = self.shown(chamfer(tool, 1.0, allowed=False), part, width=1.0)
                self.assertEqual((share[sim.FITS], round(low, 3), round(high, 3)), (1.0, 0.0, 0.0))
                for much in (0.1, 0.3):
                    share, low, _ = self.shown(chamfer(tool, 1.0, deeper=much, allowed=False), part, width=1.0)
                    self.assertAlmostEqual(low, -much, places=3)
                    self.assertGreater(share[sim.OVERCUT], 0.5)
                    share, _, high = self.shown(chamfer(tool, 1.0, deeper=-much, allowed=False), part, width=1.0)
                    self.assertAlmostEqual(high, much, places=3)
                    self.assertGreater(share[sim.REMAINING], 0.5)
                share, *_ = self.shown(chamfer(tool, 1.0), sharp, width=1.0)
                self.assertGreater(share[sim.ALLOWED], 0.85)
                self.assertEqual(share[sim.OVERCUT], 0)
                share, low, _ = self.shown(chamfer(tool, 1.0, deeper=0.3), sharp, width=1.0)
                self.assertGreater(share[sim.OVERCUT], 0.5)
                self.assertAlmostEqual(low, -0.3, places=2)
                share, *_ = self.shown(chamfer(tool, 1.0, allowed=False), sharp, width=1.0)
                self.assertGreater(share[sim.OVERCUT], 0.5)
                self.assertEqual(share[sim.ALLOWED], 0)

    def walls(self, play, use):
        """{class: area} of the upright quads higher than 1 mm at the end of the job; use(x, y): which of them"""
        play.seek(play.duration)
        play.prepare_comparison()
        surface = sim.Surface(play)
        surface.paint(sim.COMPARED, np.eye(sim.COMPARED_CLASSES, 3))
        found, corners = {}, sim.Surface._corners
        def spy(own, around, z, kind, level):
            if z[0] is not z[2]:                                   # (flat ones have one height)
                (x0, y0), (x1, y1) = around[:2]
                high = z[2] - z[0]
                some = (high > 1.0) & use((x0 + x1)/2, (y0 + y1)/2)
                for k, area in zip(kind[some], (high*np.hypot(x1 - x0, y1 - y0))[some]):
                    found[int(k)] = found.get(int(k), 0.0) + float(area)
            return corners(own, around, z, kind, level)
        with mock.patch.object(sim.Surface, "_corners", spy):
            surface.update()
        return found

    def test_the_wall_below_a_chamfer_belongs_to_the_part(self):
        """only what is cut away has the colour of a cut the user allows, not the side of the part under it"""
        fits, allowed = (int(sim._CLASS_OF[what]) for what in (sim.FITS, sim.ALLOWED))
        tool, free = vbit(90, tip=0.4), Part(box(0, 60, 0, 40, -10, 0), (6, 6, 6, 6, 0, 0))
        around = Path("cut", dict(FLAT, diameter=4.0, uid="f1"), (-2, -2, 2), kind="profile").line(z=-10)
        around = around.line(62).line(y=42).line(-2).line(y=-2).rapid(z=2).data
        side = lambda x, y: (np.abs(y) < 0.3) & (x > 3) & (x < 57)
        for paths in ([chamfer(tool, 1.0), around], [around, chamfer(tool, 1.0)]):
            play = sim.Playback(job(*paths, width=1.0), paths, free, cam.build_timeline(paths, 12.0), 0.1)
            found = self.walls(play, side)
            self.assertEqual(set(found), {fits})
            self.assertGreater(found[fits], 0.9*54*8.5)
            what, _ = play.comparison()
            some = np.ix_((play.y > 0.1) & (play.y < 0.9), (play.x > 3) & (play.x < 57))
            self.assertTrue((what[some] == sim.ALLOWED).all())     # the chamfer itself keeps its colour

    def test_a_wall_in_the_solid_part_is_a_cut(self):
        """a deep cut inside of a shallow one, both wanted by the user, also when the deep one goes through"""
        fits, allowed = (int(sim._CLASS_OF[what]) for what in (sim.FITS, sim.ALLOWED))
        mill = dict(FLAT, diameter=6.0, uid="f1")
        for deep in (-6.0, -10.0):
            paths = []
            for name, y0, y1, z in (("wide", 10.0, 22.0, -2.0), ("deep", 13.0, 19.0, deep)):
                path = Path(name, mill, (15, y0 + 3, 2), allowed=[
                    {"region": [[(12, y0), (48, y0), (48, y1), (12, y1)]], "bottom": z, "top": 0.0}]).line(z=z)
                paths.append(path.line(45).line(y=y1 - 3).line(15).rapid(z=2).data)
            play = sim.Playback(job(*paths, bottom="value"), paths, self.plate,
                                cam.build_timeline(paths, 12.0), 0.1)
            found = self.walls(play, lambda x, y: (np.abs(y - 13) < 0.3) & (x > 16) & (x < 44))
            self.assertEqual(set(found), {allowed}, deep)

    def test_colours_of_a_v_carve(self):
        for tool in (vbit(60), vbit(30, tip=0.2), vbit(90, tip=0.1)):
            for deeper, wrong in ((0.0, False), (0.3, True)):
                path = groove(tool, deeper=deeper)
                play = sim.Playback(job(path), [path], self.plate, cam.build_timeline([path], 12.0), 0.1)
                play.seek(play.duration)
                what, _ = play.comparison()
                self.assertEqual((what == sim.OVERCUT).sum() > 0.5*30*4/play.cell**2, wrong)
                self.assertEqual((what == sim.OVERCUT).any(), wrong)
                if not wrong:
                    self.assertGreater((what == sim.ALLOWED).sum(), 0.9*30*4/play.cell**2)

    def test_a_long_v_carve_is_checked_quickly(self):
        """30000 short moves, wavy and up and down as letters are"""
        t = np.arange(30000)*0.15
        row, x = np.divmod(t, 200.0)
        x, y, z = 10 + np.where(row % 2, 200 - x, x), 8 + 4*row + 0.8*np.sin(1.9*t), -1.2 - 0.8*np.sin(0.8*t)
        path = Path("text", vbit(60, tip=0.1), (x[0], y[0], 2), kind="engrave", allowed=[
            {"region": [[(5, 3), (215, 3), (215, 107), (5, 107)]], "bottom": -2.0, "top": 0.0}])
        for p in zip(x.tolist(), y.tolist(), z.tolist()):
            path.line(*p)
        path.rapid(z=2)
        part = Part(box(0, 220, 0, 110, -10, 0), (5, 5, 5, 5, 0, 0))
        start = time.perf_counter()
        self.assertEqual(self.found(path.data, part), [])
        self.assertLess(time.perf_counter() - start, 25.0)          # (4 s on a usual computer)


if __name__ == "__main__":
    unittest.main()
