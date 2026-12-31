"""Tests of the G-code side of the CAM add-on: GRBL post, GRBL interpreter, stock simulation, checks
and run time (simplecad_cam_gcode.py).

Run from the repository folder:   python -m unittest tests.test_cam_gcode -v
(or:  python tests/test_cam_gcode.py).  Takes well under a minute.

The toolpaths are made by hand from the drawing of a plate, so the right answer of every check is
known: the correct job must pass without a single remark, and every fault built into it must be found.
"""
import copy
import math
import os
import re
import sys
import time
import types
import unittest

import numpy as np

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

import manifold3d as m3  # noqa: E402
import simplecad_cam_gcode as gcode  # noqa: E402

TOP, BOTTOM = 0.0, -10.0                       # of the plate; the stock is 1 mm longer downwards
FLAT = {"uid": "f6", "number": 1, "name": "", "kind": "flat", "diameter": 6.0, "flutes": 2, "flute_length": 22.0,
        "length": 30.0, "centre_cutting": True, "ramp_angle": 3.0, "tip_angle": 118.0}
DRILL = {"uid": "d5", "number": 2, "name": "", "kind": "drill", "diameter": 5.0, "flutes": 2, "flute_length": 40.0,
         "length": 50.0, "tip_angle": 118.0}
MACHINE = {"uid": "m", "name": "Router", "travel": [300.0, 180.0, 45.0], "max_speed": 12000, "min_speed": 1000,
           "max_feed": 2000, "max_plunge": 500, "rapid": 2000.0, "rapid_z": 800.0, "acceleration": 200.0, "spinup": 3.0}


def box(x0, x1, y0, y1, z0, z1):
    return m3.Manifold.cube((x1-x0, y1-y0, z1-z0)).translate((x0, y0, z0))


def cylinder(x, y, r, z0, z1, segments=96):
    return m3.Manifold.cylinder(z1-z0, r, r, segments).translate((x, y, z0))


class Part:
    """stands in for paths.PartGeometry: a solid, with the surface height taken from its triangles"""
    def __init__(self, solid, margin=(5, 5, 5, 5, 0, 1)):
        mesh = solid.to_mesh64()
        self.solid = solid
        self.V, self.T = np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts, dtype=np.int64)
        self.low, self.high = self.V.min(0), self.V.max(0)
        self.stock_low = self.low - np.array([margin[0], margin[2], margin[4]], float)
        self.stock_high = self.high + np.array([margin[1], margin[3], margin[5]], float)
        self.stock_low[2], self.stock_high[2] = self.low[2] - margin[4], self.high[2] + margin[5]

    def section_above(self, z):
        return self.solid.trim_by_plane((0.0, 0.0, 1.0), float(z)).project()

    def resolve(self, ref, job=None):
        raise ValueError("these jobs have no sketches")

    def ceiling_heights(self, x, y):
        """highest surface that looks down: the triangles seen from the other side"""
        return self.top_heights(x, y, self.T[:, ::-1])

    def top_heights(self, x, y, triangles=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.full(len(x), -np.inf)
        for a, b, c in self.V[self.T if triangles is None else triangles]:
            area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
            if area < 1e-9:
                continue
            k = np.flatnonzero((x >= min(a[0], b[0], c[0])) & (x <= max(a[0], b[0], c[0])) &
                               (y >= min(a[1], b[1], c[1])) & (y <= max(a[1], b[1], c[1])))
            u = ((x[k]-a[0])*(c[1]-a[1]) - (y[k]-a[1])*(c[0]-a[0]))/area
            v = ((b[0]-a[0])*(y[k]-a[1]) - (b[1]-a[1])*(x[k]-a[0]))/area
            ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            z = a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2])
            out[k[ok]] = np.maximum(out[k[ok]], z[ok])
        return out


def plate():
    """60 x 40 x 10 mm with a pocket 20 x 20 x 4 mm (corners r = 4) in the middle and a 5 mm hole"""
    solid = box(0, 60, 0, 40, BOTTOM, TOP)
    corners = [cylinder(x, y, 4, -4, 1) for x in (24, 36) for y in (14, 26)]
    solid -= m3.Manifold.batch_hull(corners)
    return Part(solid - cylinder(10, 20, 2.5, BOTTOM-1, 1), (5, 5, 5, 5, 1, 0))


class Path:
    """builder of a toolpath; numbers in setup coordinates"""
    def __init__(self, uid, tool, start, speed=10000, feed=600.0, plunge=200.0, ramp=None, **more):
        self.at = tuple(map(float, start))
        self.data = dict({"op": uid, "name": uid.capitalize(), "kind": "pocket", "tool": dict(tool), "speed": speed,
                          "coolant": False, "feeds": {"cut": feed, "ramp": ramp or feed, "plunge": plunge, "lead": feed},
                          "start": self.at, "moves": [], "messages": [], "key": "k"}, **more)
        self.moves = self.data["moves"]

    def _to(self, x, y, z):
        self.at = tuple(float(a if b is None else b) for a, b in zip(self.at, (x, y, z)))
        return self.at

    def rapid(self, x=None, y=None, z=None):
        self.moves.append(("rapid", *self._to(x, y, z))); return self

    def line(self, x=None, y=None, z=None):
        self.moves.append(("line", *self._to(x, y, z), "plunge" if x is y is None else "cut"))
        return self

    def arc(self, x, y, cx, cy, ccw, z=None):
        self.moves.append(("arc", *self._to(x, y, z), float(cx), float(cy), ccw, "cut" if z is None else "ramp")); return self

    def dwell(self, seconds):
        self.moves.append(("dwell", float(seconds))); return self


def outline(off=3.0, levels=(-3.5, -7.0, -10.2), tool=FLAT, **more):
    """climb milling round the plate: 4 lines and 4 corner arcs, in from the side with quarter arcs"""
    p = Path("outline", tool, (20, -off-2, 2), kind="profile", **more)
    previous = 0.0
    for z in levels:
        p.rapid(z=previous + 1.0)
        p.line(z=z)                                # beside the wall, the tool cuts at its centre
        p.arc(18, -off, 18, -off-2, True)          # lead in
        p.line(0).arc(-off, 0, 0, 0, False).line(y=40).arc(0, 40+off, 0, 40, False)
        p.line(60).arc(60+off, 40, 60, 40, False).line(y=0).arc(60, -off, 60, 0, False)
        p.line(18).arc(16, -off-2, 18, -off-2, True)
        p.rapid(z=2)
        if z != levels[-1]:
            p.rapid(20)
        previous = z
    return p.data


def pocket(allowance=0.0, floor=-4.0, tool=FLAT, helix=True, **more):
    """pocket 20..40 x 10..30 with r = 4 corners: helix, rings outwards, wall ring with r = 1 corners"""
    p = Path("pocket", tool, (32, 20, 2), **more)
    if helix:
        p.line(z=0.5)
        z = 0.5
        while z > floor + 1e-9:
            z = max(z - 0.5, floor)
            p.arc(28, 20, 30, 20, True, z).arc(32, 20, 30, 20, True)
        p.arc(28, 20, 30, 20, True).arc(32, 20, 30, 20, True)
    else:
        p.line(z=floor)
    for h in (2.5, 5.0):
        p.line(30+h, 20).line(y=20+h).line(30-h).line(y=20-h).line(30+h).line(y=20)
    h, c = 7.0 - allowance, 6.0                     # centre line 23..37; the corners keep their centres
    p.line(30+h, 20).line(y=20+c).arc(30+c, 20+h, 30+c, 20+c, True).line(30-c).arc(30-h, 20+c, 30-c, 20+c, True)
    p.line(y=20-c).arc(30-c, 20-h, 30-c, 20-c, True).line(30+c).arc(30+h, 20-c, 30+c, 20-c, True).line(y=20)
    p.line(30+h-1).rapid(z=2)
    return p.data


def drilling(x=10.0, y=20.0, depth=-12.0, tool=DRILL, dwell=0.0, **more):
    p = Path("drill", tool, (x, y, 2), speed=3000, kind="drill", **more)
    z = 0.0
    while z > depth:
        if z < 0:
            p.rapid(z=z + 0.5)
        z = max(z - 5.0, depth)
        p.line(z=z)
        if dwell:
            p.dwell(dwell)
        p.rapid(z=2)
    return p.data


def job_of(*toolpaths, **more):
    job = {"version": 1, "units": "mm", "material": "Aluminium", "components": [], "sketches": [],
           "setup": {"up": "+Z", "turn": 0, "stock": {"margin": [5, 5, 5, 5, 1, 0]}, "clearance": 10.0, "retract": 2.0,
                     "origin": {"x": "left", "y": "front", "z": "top", "point": [0, 0, 0], "wcs": "G54"}},
           "machine": copy.deepcopy(MACHINE), "tools": [dict(t["tool"]) for t in toolpaths if t["tool"]],
           "operations": [{"uid": t["op"], "name": t["name"], "kind": t["kind"], "enabled": True} for t in toolpaths],
           "output": {"split": "tool", "tool_change": None, "comments": True}}
    job.update(more)
    return job


def codes(problems, severity=None):
    return sorted({p["code"] for p in problems if severity is None or p["severity"] == severity})


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.part = plate()

    def check(self, *toolpaths, part=None, job=None):
        return gcode.check(job or job_of(*toolpaths), list(toolpaths), part or self.part)

    def assertClean(self, problems):
        self.assertEqual([p["text"] for p in problems], [])

    def assertFound(self, problems, code, op=None, severity="error"):
        found = [p for p in problems if p["code"] == code and p["severity"] == severity and (op is None or p["op"] == op)]
        self.assertTrue(found, f"{code} not reported, only {[(p['code'], p['text']) for p in problems]}")
        return found[0]


class CorrectJobs(Base):
    """nothing may be reported here: a false alarm blocks a good program"""

    def test_whole_job(self):
        self.assertClean(self.check(pocket(), drilling(depth=-11.0), outline()))

    def test_one_program_with_pauses(self):
        paths = [pocket(), drilling(depth=-11.0), outline()]
        for change in (None, [-20.0, 100.0]):
            job = job_of(*paths)
            job["output"].update(split="pause", tool_change=change)
            self.assertClean(gcode.check(job, paths, self.part))

    def test_every_origin(self):
        paths = [pocket(), outline()]
        for x, y, z in (("centre", "centre", "bottom"), ("right", "back", "top"), ("point", "point", "point")):
            job = job_of(*paths)
            job["setup"]["origin"].update(x=x, y=y, z=z, point=[1/3, 2/3, -0.12345], wcs="G57")
            self.assertClean(gcode.check(job, paths, self.part))

    def test_exact_wall_contact_at_any_place_of_the_grid(self):
        """the plate moved by fractions of a cell and turned: tool exactly on the walls"""
        for shift in ((0.03, 0.05, 0), (-211.0777, -97.0333, -50.021), (0.11, 0.07, 3.3)):
            solid = self.part.solid.translate(shift)
            part = Part(solid, (5, 5, 5, 5, 1, 0))
            paths = [moved(p, shift) for p in (pocket(), drilling(depth=-11.0), outline())]
            self.assertClean(gcode.check(job_of(*paths), paths, part))

    def test_turned_part(self):
        angle = math.radians(31)
        part = Part(self.part.solid.rotate((0, 0, 31)), (5, 5, 5, 5, 1, 0))
        paths = [moved(p, (0, 0, 0), angle) for p in (pocket(), outline())]
        self.assertClean(gcode.check(job_of(*paths), paths, part))

    def test_boss_and_round_wall(self):
        """a pocket round a 12 mm boss: concave and convex round walls, from a coarse mesh as well"""
        for segments in (200, 48):                  # r = 25 with 48 chords: 0.05 mm sagitta
            solid = box(0, 60, 0, 60, -10, 0) - (cylinder(30, 30, 25, -5, 1, segments) - cylinder(30, 30, 6, -5, 1, segments))
            part = Part(solid, (2, 2, 2, 2, 0, 0))
            p = Path("ring", FLAT, (30+9, 30, 2))
            p.line(z=-5)
            for r in (9.0, 13.0, 17.0, 21.0, 22.0):
                p.line(30+r, 30).arc(30-r, 30, 30, 30, True).arc(30+r, 30, 30, 30, True)
            p.rapid(z=2)
            self.assertClean(self.check(p.data, part=part))

    def test_facing(self):
        part = Part(box(0, 60, 0, 40, -10, 0), (5, 5, 5, 5, 0, 1.5))
        p = Path("face", FLAT, (-9, -4, 3.5))
        y = -4.0
        p.line(z=0)
        while y < 47:
            p.line(69).line(y=y+4).line(-9).line(y=y+8)
            y += 8
        p.rapid(z=3.5)
        self.assertClean(self.check(p.data, part=part))

    def test_thin_tool_on_large_stock(self):
        """1 mm slot in a 700 x 500 mm plate: cells may not be much finer than the tool"""
        thin = dict(FLAT, diameter=1.0, flute_length=4.0)
        solid = box(0, 700, 0, 500, -10, 0) - box(100.13, 600.13, 249.57, 250.57, -2, 1)
        part = Part(solid, (5, 5, 5, 5, 0, 0))
        p = Path("slot", thin, (100.63, 250.07, 2))
        # two passes: ramp down, back, and the way in again over the cut
        p.line(z=0).line(140, z=-1).line(599.63).line(100.63).rapid(z=2).rapid(z=0).line(z=-1).line(130, z=-2)
        p.line(599.63).line(100.63).rapid(z=2)
        job = job_of(p.data)
        job["machine"]["travel"] = [800, 800, 100]
        self.assertClean(gcode.check(job, [p.data], part))

    def test_blind_hole_with_tip(self):
        r, tip = 2.5, 2.5/math.tan(math.radians(59))
        cone = m3.Manifold.cylinder(tip, 0.0, r, 64).translate((10, 20, -6-tip))
        part = Part(box(0, 60, 0, 40, -10, 0) - cylinder(10, 20, r, -6, 1, 64) - cone, (5, 5, 5, 5, 0, 0))
        self.assertClean(self.check(drilling(depth=-6-tip, dwell=0.25), part=part))
        self.assertFound(self.check(drilling(depth=-6-tip-0.3), part=part), "gouge")

    def test_empty_places_and_disabled_operations(self):
        paths = [pocket(), outline(off=2.0)]        # the second would cut into the part
        job = job_of(*paths)
        job["operations"][1]["enabled"] = False
        self.assertClean(gcode.check(job, paths, self.part))
        self.assertEqual(len(gcode.programs(job, paths, self.part)), 1)
        self.assertClean(gcode.check(job, [paths[0], None], self.part))

    def test_open_side_and_tabs(self):
        """rising over a tab and ramping down behind it"""
        p = Path("tab", FLAT, (-3, -4, 2), kind="profile")
        p.line(z=0).line(y=10, z=-3).line(y=43)
        p.rapid(z=2).rapid(y=-4).rapid(z=1).line(z=-3)
        p.line(y=15).line(z=-1).line(y=25).line(y=43, z=-3 + 0.0)
        p.rapid(z=2)
        self.assertClean(self.check(p.data))


def moved(path, shift, angle=0.0):
    c, s = math.cos(angle), math.sin(angle)
    at = lambda x, y, z=0.0: (x*c - y*s + shift[0], x*s + y*c + shift[1], z + shift[2])
    path = copy.deepcopy(path)
    path["start"] = at(*path["start"])
    for k, m in enumerate(path["moves"]):
        if m[0] == "arc":
            path["moves"][k] = ("arc", *at(*m[1:4]), *at(*m[4:6])[:2], *m[6:])
        elif m[0] != "dwell":
            path["moves"][k] = (m[0], *at(*m[1:4]), *m[4:])
    return path


class Gouges(Base):
    def test_wall_outside(self):
        for shift in (0.0, 0.031, 0.08, 0.11):      # wherever the wall lies between the cells
            part = Part(self.part.solid.translate((shift, shift/2, 0)), (5, 5, 5, 5, 1, 0))
            found = self.check(moved(outline(off=2.7), (shift, shift/2, 0)), part=part)
            self.assertIn("0.30 mm", self.assertFound(found, "gouge", "outline")["text"])

    def test_wall_of_a_pocket(self):
        p = self.assertFound(self.check(pocket(allowance=-0.3)), "gouge", "pocket")
        self.assertIn("0.30 mm", p["text"])
        x, y, z = p["point"]
        self.assertAlmostEqual(max(abs(x-30), abs(y-20)), 7.3, delta=0.01)
        self.assertAlmostEqual(z, -4.0)

    def test_small_wall_gouge_and_tolerance(self):
        self.assertFound(self.check(pocket(allowance=-0.08)), "gouge")
        self.assertClean(self.check(pocket(allowance=-0.04)))

    def test_straight_wall_between_rounded_corners(self):
        """0.1 mm into the middle of a 40 mm long wall whose ends run into inside radii"""
        part = Part(box(0, 60, 0, 60, -10, 0) - m3.Manifold.batch_hull(
            [cylinder(x, y, 5, -4, 1, 40) for x in (15, 45) for y in (15, 45)]), (5, 5, 5, 5, 1, 0))
        for into, bad in ((0.1, True), (0.0, False)):
            p = Path("cut", FLAT, (30, 30, 2)).line(z=-4).line(30, 13 - into).line(35).line(30, 30).rapid(z=2)
            self.assertEqual(codes(self.check(p.data, part=part)), ["gouge"] if bad else [])

    def test_floor(self):
        p = self.assertFound(self.check(pocket(floor=-4.3)), "gouge", "pocket")
        self.assertIn("0.30 mm", p["text"])
        self.assertClean(self.check(pocket(floor=-4.04)))

    def test_corner_between_two_moves(self):
        """a long straight move that passes a corner of the part 0.3 mm too close"""
        part = Part(box(0, 60, 0, 40, -10, 0), (30, 30, 30, 30, 0, 0))
        for size, limit in ((6.0, None), (1.0, None)):
            r = size/2
            d = (r - 0.3)*math.sqrt(2)              # line x + y = -d passes the corner (0, 0) at r - 0.3
            tool = dict(FLAT, diameter=size, flute_length=3.0)
            p = Path("cut", tool, (-d-20.03, 20.03, 2))
            p.line(z=-2).line(20.01, -d-20.01).rapid(z=2)
            self.assertFound(self.check(p.data, part=part), "gouge")
            d = (r + 0.001)*math.sqrt(2)
            p = Path("cut", tool, (-d-20.03, 20.03, 2))
            p.line(z=-2).line(20.01, -d-20.01).rapid(z=2)
            self.assertClean(self.check(p.data, part=part))

    def test_boss_in_the_way(self):
        """a 2 mm pin that the tool runs over between two points of a long move"""
        part = Part(box(0, 60, 0, 40, -10, -3) + cylinder(31, 20, 1, -4, 0, 24), (5, 5, 5, 5, 0, 0))
        p = Path("cut", FLAT, (-9, 20, 2)).line(z=-3).line(70).rapid(z=2)
        found = self.assertFound(self.check(p.data, part=part), "gouge")
        self.assertIn("3.00 mm", found["text"])

    def test_ramp_into_the_floor(self):
        """the ramp ends deeper than the floor, its level part does not touch it"""
        data = Path("pocket", FLAT, (25, 20, 2)).line(z=0).line(35, z=-4.4).line(25, z=-4).rapid(z=2).data
        self.assertFound(self.check(data), "gouge")

    def test_slope(self):
        """45 degree wedge: the corner of the tool may touch the slope, not cut into it"""
        wedge = m3.CrossSection([[(0, 0), (30, 0), (30, 20)]]).extrude(40).rotate((90, 0, 0)).translate((0, 40, -20))
        part = Part(wedge, (5, 5, 5, 5, 0, 0))      # height x*2/3 - 20 from x = 0 to 30
        for extra, clean in ((0.0, True), (0.6, False)):
            x = 15 - 3 + extra                      # the corner is at x = 15 + extra, z = -10
            p = Path("cut", FLAT, (x, -9, 2)).line(z=-10).line(y=49).rapid(z=2)
            found = self.check(p.data, part=part)
            self.assertEqual("gouge" in codes(found), not clean, codes(found))

    def test_drill_beside_its_hole(self):
        self.assertFound(self.check(drilling(x=10.3, depth=-11.0)), "gouge")
        self.assertFound(self.check(drilling(x=50.0, depth=-11.0)), "gouge")

    def test_on_the_line_is_only_a_warning(self):
        data = outline(off=0.0, levels=(-3.0,))
        # (no lead arcs through the plate: straight round the edge)
        p = Path("outline", FLAT, (0, 0, 2), kind="profile")
        p.line(z=-3).line(60).line(y=40).line(0).line(y=0).rapid(z=2)
        job = job_of(p.data)
        job["operations"][0]["side"] = "on"
        # the way of the tool along the contours that are cut on their line
        square = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        p.data["lines"] = [{"region": [square(-3, -3, 63, 43), square(3, 3, 57, 37)[::-1]], "bottom": -3.0}]
        found = gcode.check(job, [p.data], self.part)
        self.assertEqual(codes(found, "error"), [])
        self.assertFound(found, "gouge", severity="warning")
        self.assertEqual(data["op"], "outline")
        # beside its contour or below it a cut is an error, on the line or not
        for change in ((0.3, 0, 0), (0, 0, -0.3)):
            for problems in (gcode.check(job, [moved(p.data, change)], self.part),
                             gcode.simulate(job, [moved(p.data, tuple(3*c for c in change))], self.part).problems):
                self.assertFound(problems, "gouge", severity="error")
        del p.data["lines"]
        self.assertFound(gcode.check(job, [p.data], self.part), "gouge", severity="error")

    def test_height_map_finds_it_as_well(self):
        """the coarse test of the simulation, without the exact one"""
        for data, bad in ((pocket(floor=-4.3), True), (pocket(), False), (pocket(allowance=-1.0), True)):
            result = gcode.simulate(job_of(data), [data], self.part)
            self.assertEqual(codes(result.problems), ["gouge"] if bad else [])


class RapidMoves(Base):
    def test_sideways_through_stock(self):
        data = pocket()
        k = next(i for i, m in enumerate(data["moves"]) if m[0] == "line" and i and m[1:3] != data["moves"][i-1][1:3])
        data["moves"][k] = ("rapid", *data["moves"][k][1:4])
        found = self.check(data)
        self.assertEqual(self.assertFound(found, "rapid", "pocket")["move"], k)
        self.assertFound(found, "clearance")

    def test_long_rapid_through_a_thin_wall(self):
        """only 0.4 mm of stock is left standing in the way of a 600 mm long rapid move"""
        part = Part(box(0, 600, 0, 40, -10, -5), (0, 0, 0, 0, 0, 5))
        tool = dict(FLAT, diameter=3.0, flute_length=6.0)
        p = Path("cut", tool, (-3, 20, 2))
        p.line(z=-5).line(300 - 0.2 - 1.5).rapid(z=2).rapid(300 + 0.2 + 1.5).line(z=-5).line(603).rapid(z=2).rapid(-3)
        p.rapid(z=-4.0).rapid(603).rapid(z=2)
        job = job_of(p.data)
        job["machine"]["travel"] = [800, 800, 100]
        found = gcode.check(job, [p.data], part)
        self.assertAlmostEqual(self.assertFound(found, "rapid")["point"][0], 300, delta=1.7)   # (round ends of the cuts)

    def test_down_into_uncut_stock(self):
        data = outline(levels=(-3.5, -7.0))
        k = [i for i, m in enumerate(data["moves"]) if m[0] == "rapid" and m[3] == -2.5][0]
        data["moves"][k] = ("rapid", *data["moves"][k][1:3], -4.5)
        self.assertEqual(self.assertFound(self.check(data), "rapid", "outline")["move"], k)

    def test_down_onto_the_material(self):
        data = drilling(depth=-11.0)
        data["moves"][0:0] = [("rapid", 10.0, 20.0, 0.0)]
        self.assertIn("touches", self.assertFound(self.check(data), "rapid", "drill")["text"])

    def test_beside_the_cut(self):
        """down again 1 mm beside the place that was cut before"""
        data = outline(levels=(-3.5, -7.0))
        for k in range(len(data["moves"])):
            if data["moves"][k][:3] == ("rapid", 20.0, -5.0) and data["moves"][k-1][0] != "line":
                data["moves"][k] = ("rapid", 20.0, -6.0, data["moves"][k][3])
        data["moves"] = [("line", 20.0, -6.0, *m[3:]) if m[:3] == ("line", 20.0, -5.0) and i > 3 else m
                         for i, m in enumerate(data["moves"])]
        part = Part(self.part.solid, (15, 15, 15, 15, 1, 0))
        self.assertFound(self.check(data, part=part), "rapid")

    def test_into_the_table(self):
        p = Path("cut", FLAT, (-9, 20, 2)).rapid(z=-12).line(z=-3).rapid(z=2)
        self.assertFound(self.check(p.data), "rapid")

    def test_start_too_low(self):
        data = pocket()
        data["start"] = (32.0, 20.0, -1.0)
        found = self.check(data)
        self.assertFound(found, "clearance")

    def test_not_lifted_between_and_at_the_end(self):
        data = pocket()
        data["moves"].pop()
        self.assertFound(self.check(data, drilling(depth=-11.0)), "clearance", "pocket")
        data = pocket()
        data["moves"].insert(0, ("line", 33.0, 20.0, 1.0, "cut"))
        self.assertFound(self.check(data), "clearance")

    def test_diagonal_rapid(self):
        data = pocket()
        data["moves"][-1] = ("rapid", 30.0, 20.0, 2.0)
        self.assertFound(self.check(data), "clearance")

    def test_later_operation_through_earlier_material(self):
        """the rapid move down into the pocket is right only when the pocket is cut first"""
        p = Path("after", FLAT, (30, 20, 2)).rapid(z=-3).line(z=-4).line(33).rapid(z=2)
        self.assertClean(self.check(pocket(), p.data))
        found = gcode.check(job_of(p.data, pocket()), [pocket(), p.data], self.part)   # order of the operations counts
        self.assertFound(found, "rapid", "after")


class ToolLimits(Base):
    def test_flute_length(self):
        short = dict(FLAT, flute_length=9.0)
        data = outline(tool=short)
        found = self.check(data)
        self.assertFound(found, "flute_length", "outline")
        self.assertNotIn("stick_out", codes(found))
        self.assertClean(self.check(outline(tool=dict(FLAT, flute_length=10.2))))

    def test_one_deep_pass(self):
        """everything taken away in one level: no wall is left, but the cut was deeper than the flutes"""
        part = Part(box(0, 60, 0, 40, -10, 0), (0, 0, 0, 0, 0, 8))
        p = Path("face", dict(FLAT, flute_length=6.0), (-5, 0, 10))
        p.line(z=0)
        for y in range(0, 44, 8):
            p.line(65).line(y=y+4).line(-5).line(y=y+8)
        p.rapid(z=10)
        self.assertFound(self.check(p.data, part=part), "flute_length")

    def test_stick_out(self):
        self.assertFound(self.check(outline(tool=dict(FLAT, length=9.0))), "stick_out")

    def test_deep_plunge_without_centre_cutting(self):
        tool = dict(FLAT, centre_cutting=False)
        self.assertFound(self.check(pocket(tool=tool, helix=False)), "plunge", "pocket")
        self.assertClean(self.check(pocket(tool=tool)))
        self.assertClean(self.check(pocket(helix=False)))
        shallow = Path("pocket", tool, (30, 20, 2)).line(z=-0.3).line(35).rapid(z=2).data
        found = self.check(shallow)
        self.assertEqual(codes(found, "error"), [])
        self.assertFound(found, "plunge", severity="warning")

    def test_steep_line_is_a_plunge(self):
        tool = dict(FLAT, centre_cutting=False)
        p = Path("pocket", tool, (30, 20, 2)).line(z=0).line(30.5, z=-3).line(35).rapid(z=2)
        self.assertFound(self.check(p.data), "plunge")

    def test_drill_sideways(self):
        p = Path("drill", DRILL, (10, 20, 2), kind="drill").line(z=-1).line(12).rapid(z=2)
        self.assertFound(self.check(p.data), "sideways")

    def test_into_the_table(self):
        for depth, warned in ((-11.4, False), (-11.6, True)):
            found = self.check(drilling(depth=depth))
            self.assertEqual(codes(found), ["table"] if warned else [])

    def test_missing_tool_data(self):
        data = pocket(tool=dict(FLAT, flute_length=0))
        self.assertFound(self.check(data, job=job_of(data, tools=[])), "tool_data", severity="warning")
        data = pocket(tool=dict(FLAT, diameter=0))
        self.assertFound(self.check(data, job=job_of(data, tools=[])), "toolpath")


class PassDepth(Base):
    """the material taken away at once against the step down of the operation"""
    def job(self, *paths, **values):
        job = job_of(*paths)
        for op in job["operations"]:
            op.update(values)
        return job

    def test_right_depth(self):
        paths = [pocket(), outline(levels=(-3.0, -6.0, -9.0, -10.2))]
        job = self.job(*paths, stepdown=0.0)           # 0: half the diameter
        job["operations"][0]["stepdown"] = 4.0         # (the rings of the pocket are cut at its floor)
        self.assertClean(gcode.check(job, paths, self.part))
        path = outline(levels=(-1.0, -2.0))
        self.assertClean(gcode.check(self.job(path, stepdown=1.0), [path], self.part))
        drill = drilling(depth=-11.0)
        self.assertClean(gcode.check(self.job(drill, cycle="peck", peck=5.0), [drill], self.part))
        self.assertClean(gcode.check(self.job(drill, cycle="plain", peck=2.0), [drill], self.part))

    def test_lost_levels(self):
        path = outline(levels=(-6.0, -9.0, -10.2))
        found = self.assertFound(gcode.check(self.job(path, stepdown=3.0), [path], self.part), "pass_depth", "outline")
        self.assertIn("6.00 mm deep", found["text"]); self.assertIn("3 mm", found["text"])
        self.assertAlmostEqual(found["point"][2], -6.0)

    def test_plunge_through_the_allowance(self):
        part = Part(self.part.solid, (5, 5, 5, 5, 1, 8))
        path = moved(pocket(), (0, 0, 0))
        path["start"] = (32.0, 20.0, 10.0)
        path["moves"][-1] = (*path["moves"][-1][:3], 10.0)
        found = self.assertFound(gcode.check(self.job(path, stepdown=1.2), [path], part), "pass_depth", "pocket")
        self.assertGreater(float(re.search(r"([0-9.]+) mm deep into", found["text"])[1]), 7.4)

    def test_steep_helix(self):
        """each turn of the helix goes 2 mm deeper, a pass may have 1 mm"""
        p = Path("pocket", FLAT, (32, 20, 2)).line(z=0)
        for z in (-1.0, -2.0, -3.0, -4.0):
            p.arc(28, 20, 30, 20, True, z).arc(32, 20, 30, 20, True, z - 0.0)
        p.arc(28, 20, 30, 20, True).rapid(z=2)
        self.assertClean(gcode.check(self.job(p.data, stepdown=1.0), [p.data], self.part))
        self.assertFound(gcode.check(self.job(p.data, stepdown=0.4), [p.data], self.part), "pass_depth")

    def test_peck_too_deep(self):
        drill = drilling(depth=-11.0)
        found = gcode.check(self.job(drill, cycle="peck", peck=2.5), [drill], self.part)
        self.assertIn("5.00 mm deep", self.assertFound(found, "pass_depth", "drill")["text"])


class Loose(Base):
    """tabs were asked for: is the part still connected with the frame?"""
    def ring(self, tabs, width=6.0, off=3.0):
        """round the plate at the last level, over tabs in the middle of the long sides"""
        p = Path("ring", FLAT, (-off, 0, 2), kind="profile")
        p.line(z=-10).line(y=40).arc(0, 40+off, 0, 40, False)
        half = width/2 + 3
        if "back" in tabs:
            p.line(30-half).line(z=-8.5).line(30+half).line(z=-10)
        p.line(60).arc(60+off, 40, 60, 40, False).line(y=0).arc(60, -off, 60, 0, False)
        if "front" in tabs:
            p.line(30+half).line(z=-8.5).line(30-half).line(z=-10)
        p.line(0).arc(-off, 0, 0, 0, False).rapid(z=2)
        return p.data

    def check_ring(self, margin, tabs, count=2, more=(), side="outside"):
        part = Part(self.part.solid, (*margin, 0, 0))
        paths = [self.ring(tabs), *more]
        job = job_of(*paths)
        job["operations"][0].update(side=side, tabs={"count": count, "width": 6.0, "height": 1.5})
        return gcode.check(job, paths, part)

    def test_held(self):
        self.assertNotIn("loose", codes(self.check_ring((10,)*4, ("front", "back"))))
        self.assertNotIn("loose", codes(self.check_ring((10,)*4, ("back",))))
        self.assertNotIn("loose", codes(self.check_ring((10,)*4, (), count=0)))       # not asked for

    def test_no_tab_or_no_frame(self):
        found = self.assertFound(self.check_ring((10,)*4, ()), "loose", "ring")
        self.assertIn("no tab connects it", found["text"])
        self.assertFound(self.check_ring((5,)*4, ("front", "back")), "loose", "ring")
        self.assertFound(self.check_ring((6,)*4, ("front", "back")), "loose", "ring")
        self.assertNotIn("loose", codes(self.check_ring((0, 0, 0, 10), ("back",))))
        self.assertFound(self.check_ring((10, 10, 10, 0), ("back",)), "loose", "ring")

    def test_cut_by_a_later_operation(self):
        """a slot beside the part takes the bridge away again"""
        slot = Path("slot", FLAT, (0, 46, 2)).line(z=-10).line(60).rapid(z=2).data
        self.assertNotIn("loose", codes(self.check_ring((15,)*4, ("back",))))
        self.assertFound(self.check_ring((15,)*4, ("back",), more=[slot]), "loose", "ring")
        self.assertNotIn("loose", codes(self.check_ring((15,)*4, ("back", "front"), more=[slot])))

    def test_pieces(self):
        rng = np.random.default_rng(3)
        for share in (0.3, 0.55, 0.7):
            mask = rng.random((40, 55)) < share
            label, seen, number = gcode._pieces(mask), np.full(mask.shape, -1), 0
            for start in zip(*np.nonzero(mask)):              # flood fill for comparison
                if seen[start] >= 0:
                    continue
                stack = [start]
                seen[start] = number
                while stack:
                    i, j = stack.pop()
                    for q in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                        if 0 <= q[0] < 40 and 0 <= q[1] < 55 and mask[q] and seen[q] < 0:
                            seen[q] = number; stack.append(q)
                number += 1
            self.assertTrue((label[~mask] == -1).all())
            pairs = set(zip(label[mask].tolist(), seen[mask].tolist()))
            self.assertEqual(len(pairs), number)
            self.assertEqual(len({a for a, _ in pairs}), number)


class JobAndMachine(Base):
    def test_travel(self):
        job = job_of(outline())
        # centre line x -3 .. 63 and y -5 .. 43 mm, z -10.2 .. 10 mm
        for travel, bad in (([66.0, 48.0, 20.2], ""), ([65.9, 48.0, 20.2], "in X"), ([66.0, 47.9, 20.2], "in Y"),
                            ([66.0, 48.0, 20.1], "in Z")):
            job["machine"]["travel"] = travel
            found = gcode.check(job, [outline()], self.part)
            self.assertEqual(len(found), 1 if bad else 0, found)
            if bad:
                self.assertIn(bad, self.assertFound(found, "travel")["text"])
        job["machine"]["travel"] = [0, 0, 0]
        self.assertFound(gcode.check(job, [outline()], self.part), "travel_unknown", severity="warning")

    def test_travel_of_all_programs_together(self):
        """each drill hole alone needs nothing, both together 40 mm"""
        part = Part(box(0, 60, 0, 40, -10, 0) - cylinder(10, 20, 2.5, -11, 1) - cylinder(50, 20, 2.5, -11, 1), (5, 5, 5, 5, 1, 0))
        a, b = drilling(depth=-11), drilling(x=50, depth=-11, tool=dict(DRILL, uid="other"))
        b["op"] = "second"
        job = job_of(a, b)
        job["machine"]["travel"] = [39.0, 100, 100]
        self.assertFound(gcode.check(job, [a, b], part), "travel")

    def test_travel_of_an_arc(self):
        """the bulge of a half circle counts, not only its ends"""
        moves = gcode.interpret("G90 G21 G17 G94\nG54\nG0 Z5\nM3 S1000\nG0 X0 Y0\nG1 Z0 F100\nG3 X0 Y40 I0 J20\n"
                                "G0 Z5\nM5\nM30\n")
        self.assertEqual(moves.errors, [])
        self.assertEqual(gcode._travel({"travel": [20.0, 40.0, 5.0]}, [moves]), [])
        self.assertIn("needs 20.0 mm in X", gcode._travel({"travel": [19.9, 40.0, 5.0]}, [moves])[0]["text"])

    def test_missing_feed_and_speed(self):
        for value in (0.0, -5.0, float("nan"), None):
            for name in ("cut", "ramp", "plunge"):
                data = pocket()
                data["feeds"][name] = value
                self.assertIn(name, self.assertFound(self.check(data), "feed", "pocket")["text"])
            self.assertFound(self.check(pocket(speed=value)), "speed")
        data = pocket()
        data["moves"][7] = (*data["moves"][7][:-1], "quick")            # no such feed
        self.assertFound(self.check(data), "feed")
        del data["feeds"]
        self.assertFound(self.check(data), "feed")

    def test_limits_of_the_machine(self):
        found = self.check(pocket(speed=20000, feed=5000.0))
        self.assertEqual(codes(found), ["feed_capped", "speed_capped"])
        text = gcode.programs(job_of(pocket()), [pocket(speed=20000, feed=5000.0)], self.part)[0]["text"]
        self.assertIn("S12000", text); self.assertNotIn("S20000", text)
        self.assertIn("F2000", text); self.assertNotIn("F5000", text)
        self.assertEqual(codes(self.check(pocket(speed=500))), ["speed_low"])
        self.assertEqual(codes(self.check(pocket(plunge=900.0))), ["feed_capped"])

    def test_missing_outdated_empty(self):
        data = pocket()
        self.assertFound(gcode.check(job_of(data, outline()), [data], self.part), "missing", "outline")
        self.assertFound(gcode.check(job_of(data), [data], self.part, keys={"pocket": "other"}), "outdated")
        self.assertClean(gcode.check(job_of(data), [data], self.part, keys={"pocket": "k"}))
        job = job_of(data)
        job["tools"][0]["diameter"] = 8.0
        self.assertFound(gcode.check(job, [data], self.part), "outdated")
        empty = dict(pocket(), op="empty", moves=[])
        self.assertFound(self.check(data, empty), "empty", "empty", "warning")
        self.assertFound(self.check(empty), "nothing")
        empty["messages"] = [("error", "too_small", "the tool does not fit")]
        found = self.check(data, empty)
        self.assertEqual([p["text"] for p in found], ["the tool does not fit"])
        self.assertFound(gcode.check(job_of(), [], self.part), "nothing")

    def test_origin(self):
        data = pocket()
        job = job_of(data)
        job["setup"]["origin"].update(x="point", point=[-30.0, 0, 0])
        self.assertFound(gcode.check(job, [data], self.part), "origin", severity="warning")
        low, high = (-5.0, -5.0, -11.0), (65.0, 45.0, 0.0)
        for names, true in ((("left", "front", "top"), (-5, -5, 0)), (("right", "back", "bottom"), (65, 45, -11)),
                            (("centre", "centre", "top"), (30, 20, 0)), (("point", "centre", "point"), (1, 20, 3))):
            job["setup"]["origin"] = dict(zip("xyz", names), point=[1, 2, 3], wcs="G54")
            np.testing.assert_allclose(gcode.stock_origin(job, low, high), true)

    def test_clearance_settings(self):
        data = pocket()
        job = job_of(data)
        job["setup"].update(clearance=0.0, retract=0.0)
        self.assertFound(gcode.check(job, [data], self.part), "clearance")

    def test_faulty_toolpaths(self):
        """nothing crashes on rubbish, everything is an error"""
        for change in (dict(start=None), dict(start=(0, 0, float("inf"))), dict(moves=[("spline", 1, 2, 3)]),
                       dict(moves=[("line", 1, 2)]), dict(moves=[()]), dict(moves=[("dwell", 2.0)]), dict(tool=None),
                       dict(moves=[("rapid", 1.0, 2.0, float("nan"))])):
            data = dict(pocket(), **change)
            found = gcode.check(job_of(data), [data], self.part)
            self.assertTrue(codes(found, "error"), change)

    def test_wrong_arcs(self):
        k = next(i for i, m in enumerate(pocket()["moves"]) if m[0] == "arc")
        for name, change in (("end off the circle", lambda m: (m[0], m[1]-0.2, *m[2:])),
                             ("wrong direction", None),
                             ("no radius", lambda m: ("arc", 32.0, 20.0, m[3], 32.0, 20.0, True, "cut")),
                             ("full circle", lambda m: ("arc", 32.0, 20.0, *m[3:]))):
            data = pocket()
            if change is None:                      # a corner arc run the long way round
                n = [i for i, m in enumerate(data["moves"]) if m[0] == "arc"][-1]
                m = data["moves"][n]
                data["moves"][n] = (*m[:6], not m[6], m[7])
            else:
                data["moves"][k] = change(data["moves"][k])
            self.assertFound(self.check(data), "arc")

    def test_cancel_and_progress(self):
        seen = []
        gcode.check(job_of(pocket()), [pocket()], self.part, lambda percent, text: seen.append((percent, text)))
        self.assertEqual(seen[-1][0], 100)
        self.assertEqual([p for p, _ in seen], sorted(p for p, _ in seen))
        with self.assertRaises(gcode.Cancelled):
            gcode.check(job_of(pocket()), [pocket()], self.part, None, lambda: True)


HEAD = "G90 G21 G17 G94\nG54\nG0 Z10\nM3 S10000\nG0 X0 Y0\nG1 Z0 F100\n"


class Interpreter(unittest.TestCase):
    """truth: the rules and error numbers of GRBL 1.1"""
    def errors(self, text):
        return [(n, int(re.match(r"error (\d+)", t).group(1))) for n, t in gcode.interpret(text).errors]

    def test_modal_words(self):
        p = gcode.interpret(HEAD + "X10 Y5\nG2 X20 Y5 I5 J0 F50\nX30 I5\nG0 Z10\nG4 P0.5\nG91\nX-5\nM5\nG90 X0\nM30\n")
        self.assertEqual(p.errors, [])
        self.assertEqual([m[0] for m in p.moves], [0, 0, 1, 1, 2, 2, 0, 0, 0])
        self.assertEqual([m[2] for m in p.moves[2:]], [(0, 0, 0), (10, 5, 0), (20, 5, 0), (30, 5, 0), (30, 5, 10),
                                                       (25, 5, 10), (0, 5, 10)])
        self.assertEqual([m[4] for m in p.moves], [0, 0, 100, 100, 50, 50, 0, 0, 0])
        self.assertEqual([m[5] for m in p.moves], [0] + [10000]*7 + [0])
        cx, cy, ccw, sweep = p.moves[4][3]
        self.assertEqual((cx, cy, ccw), (15, 5, False))
        self.assertAlmostEqual(sweep, math.pi)
        self.assertEqual(p.dwells, [(11, 7, 0.5)])
        self.assertEqual((p.wcs, p.assumed, p.ended), ("G54", set(), 16))
        self.assertEqual(p.known[0], (False,)*3)
        self.assertEqual(p.known[2], (True,)*3)
        self.assertEqual(p.moves[0][1], (0, 0, 10))  # shown where it goes first

    def test_full_circle_when_the_end_is_the_start(self):
        for word, ccw in (("G2", False), ("G3", True)):
            p = gcode.interpret(HEAD + f"{word} X0 Y0 I5 J0\n")
            self.assertEqual(p.errors, [])
            self.assertAlmostEqual(p.moves[-1][3][3], 2*math.pi)
            self.assertIs(p.moves[-1][3][2], ccw)
        quarter = gcode.interpret(HEAD + "G3 X5 Y5 I0 J5\n").moves[-1][3]
        self.assertAlmostEqual(quarter[3], math.pi/2)
        long = gcode.interpret(HEAD + "G2 X5 Y5 I0 J5\n").moves[-1][3]
        self.assertAlmostEqual(long[3], 1.5*math.pi)

    def test_arc_radius_rule(self):
        # error 33: ends differ by more than 0.005 mm and more than 0.5 mm or 0.1 % of the radius
        for x, r, good in ((10.004, 5, True), (10.006, 5, False), (20.009, 10, True), (20.011, 10, False),
                           (2000.4, 1000, True), (2000.6, 1000, False)):
            found = self.errors(HEAD + f"G2 X{x} Y0 I{r} J0\n")
            self.assertEqual(found, [] if good else [(7, 33)], x)

    def test_errors(self):
        for line, number in (("X", 2), ("G1 X1.2.3", 1), ("5", 1), ("G1 X--1", 2), ("G43 Z1", 20), ("M6", 20), ("G81 X1 Z-1", 20),
                             ("G1 X1 A3", 20), ("G1 G2 X1", 21), ("G17 G18", 21), ("M3 M5", 21), ("G1 X1 X2", 25),
                             ("G1 X1 F-5", 4), ("G4", 28), ("G2 X1 I1 F", 2), ("G2 I1", 26), ("G2 Z1 I1", 27), ("G2 X1 Y1", 35),
                             ("G1 X1 I2", 36), ("G1 X1 P2", 36), ("X1 G80", 31), ("G28", 20), ("G92 X0", 20), ("$H", 20),
                             ("G1 X1 (a (b) c)", 1), ("G1 X1 (open", 1), ("G1 X1 (wait!)", 1), ("G1 X1 (\u00d85)", 1),
                             ("%", 1), ("G1 X" + "1"*90, 11), ("G2 X1 I0.5 R0.5", 20)):
            self.assertEqual(self.errors(HEAD + line + "\n"), [(7, number)], line)

    def test_an_error_does_nothing(self):
        p = gcode.interpret(HEAD + "G1 X5 Q1 F999\nX1\n")
        self.assertEqual((p.moves[-1][1], p.moves[-1][2], p.moves[-1][4]), ((0, 0, 0), (1, 0, 0), 100))

    def test_missing_feed(self):
        self.assertEqual(self.errors("G90 G21\nG0 X0 Y0 Z0\nG1 X5\nF10\nG1 X5\n"), [(3, 22)])
        self.assertEqual(self.errors("G0 X0 Y0 Z0\nG2 X5 I2.5\n"), [(2, 22)])

    def test_lower_case_spaces_comments(self):
        p = gcode.interpret("g90 g21g17g94 (Start; hello)\ng0 x 1 0 y-.5 z+3. ; rest\n\n/x2\n")
        self.assertEqual(p.errors, [])
        self.assertEqual([m[2] for m in p.moves], [(10, -0.5, 3), (2, -0.5, 3)])

    def test_inches_and_unset_modes(self):
        p = gcode.interpret("G20 G0 X1 Y0 Z1\n")
        self.assertEqual(p.moves[0][2], (25.4, 0, 25.4))
        self.assertEqual(p.assumed, {"distance", "plane", "feed mode", "work offset"})

    def test_pause_forgets_the_position(self):
        p = gcode.interpret(HEAD + "G0 Z10\nM5\n(Insert tool 3)\nM0\nG0 X5\nM30\nG0 X1\n")
        self.assertEqual(p.pauses, [(10, 4, "Insert tool 3")])
        self.assertEqual(p.known[4], (False,)*3)
        self.assertEqual([n for n, _ in p.errors], [13])


class Post(Base):
    def program(self, *paths, **output):
        job = job_of(*paths)
        job["output"].update(output)
        return gcode.programs(job, paths, self.part, "2026-01-31")

    def test_words_and_layout(self):
        names = "Bore Ø5 (left) & go! ~ ä 100%? [x] " + "long "*20
        data = pocket(name=names)
        for path in (data, outline(), drilling()):
            path["tool"]["name"] = "Cutter “A” (new)"
        text = self.program(data, outline(), drilling(dwell=0.5), split="pause")[0]["text"]
        self.assertTrue(text.isascii())
        for line in text.splitlines():
            self.assertLessEqual(len(line), 70)
            self.assertFalse(set("!?~%$[]") & set(line), line)
            code = re.sub(r"\([^()]*\)", "", line)
            self.assertRegex(code, r"^(([GMFSXYZIJP])-?\d+(\.\d+)?( |$))*$")
            for letter, number in re.findall(r"([GMFS])(\S+)", code):
                self.assertTrue(number.isdigit(), line)
                if letter == "G":
                    self.assertIn(int(number), (0, 1, 2, 3, 4, 17, 21, 54, 90, 94))
                elif letter == "M":
                    self.assertIn(int(number), (0, 3, 5, 30))
        self.assertIn("(Bore dia 5 left go ae 100 x long", text)

    def test_order_at_start_and_end(self):
        lines = self.program(pocket(ramp=300.0))[0]["text"].splitlines()
        code = [line for line in lines if not line.startswith("(")]
        # zero: left front top corner of the stock (-5, -5, 0)
        self.assertEqual(code[:8], ["G90 G21 G17 G94", "G54", "G0 Z10", "M3 S10000", "G4 P3", "G0 X37 Y25", "G0 Z2",
                                    "G1 Z0.5 F200"])
        self.assertEqual(code[8:10], ["G3 X33 Y25 Z0 I-2 J0 F300", "G3 X37 Y25 I2 J0 F600"])
        self.assertEqual(code[-4:], ["G0 Z2", "G0 Z10", "M5", "M30"])

    def test_programs_per_tool_and_pause(self):
        paths = [pocket(), outline(), drilling(), dict(pocket(), op="again", moves=pocket()["moves"])]
        found = self.program(*paths)
        self.assertEqual([len(p["toolpaths"]) for p in found], [2, 1, 1])
        self.assertEqual([p["tool"]["uid"] for p in found], ["f6", "d5", "f6"])
        self.assertEqual(len({p["title"] for p in found}), 3)
        found = self.program(*paths, split="pause", tool_change=[-10, 5])
        self.assertEqual(len(found), 1)
        code = [line for line in found[0]["text"].splitlines()]
        k = code.index("M0")
        self.assertEqual(code[k-8:k], ["G0 Z10", "M5", "G0 X-10 Y5", "(The Z zero must be right for the new tool before resuming)",
                                       "(It is the SAME height as for tool 1)",
                                       "(That is the top of the raw stock, before any milling)",
                                       "(Material top now: Z 0)", "(Insert tool 2: 5 mm drill)"])
        # up first: the new tool may still stand on the plate it was measured on when the spindle starts
        self.assertEqual([c for c in code[k+1:k+7] if c[0] != "("], ["G0 Z10", "M3 S3000", "G4 P3", "G0 X15 Y25", "G0 Z2"])
        self.assertEqual(code.count("M0"), 2)

    def test_same_z_zero_for_every_tool(self):
        """With a file for each tool every file says that Z zero is set at the height of the first tool, and where."""
        paths = [pocket(), drilling(), outline()]
        places = {"top": "the top of the raw stock, before any milling",
                  "bottom": "the underside of the stock, where it lies on the table", "point": "the height of the set point"}
        for z, place in places.items():
            job = job_of(*paths)
            job["setup"]["origin"]["z"] = z
            self.assertEqual(gcode.zero_place(job), place)
            found = [p["text"].split("\n") for p in gcode.programs(job, paths, self.part)]
            self.assertEqual(len(found), 3)
            k = found[0].index("(This and all other tools have the SAME Z zero)")
            self.assertEqual(found[0][k+1], f"(That is {place})")
            job["output"]["comments"] = False             # the later files say it all the same
            for program in gcode.programs(job, paths, self.part)[1:]:
                lines = program["text"].split("\n")
                k = lines.index("(Set Z zero again: the SAME height as for tool 1)")
                self.assertEqual(lines[k+1], f"(That is {place})")
                self.assertLess(k, lines.index("G90 G21 G17 G94"))
        self.assertNotIn("SAME", self.program(pocket(), outline())[0]["text"])      # one tool: nothing to say

    def test_surface_after_facing(self):
        """Who touches the faced surface and sets Z to 0 there cuts too deep: the program says so."""
        face = Path("face", FLAT, (-9, -4, 2), kind="face").line(z=-1.5).line(50).rapid(z=2).data
        found = self.program(face, drilling(), comments=False)
        self.assertEqual([(p["surface"], p["faced"]) for p in found], [(0.0, False), (-1.5, True)])
        note = "(Material top at the start: Z -1.5 - faced, do not set it to 0)"
        self.assertNotIn("(", found[0]["text"])
        self.assertIn(note, found[1]["text"])
        text = self.program(face, drilling(), split="pause", comments=False)[0]["text"]
        self.assertIn("(Material top now: Z -1.5 - faced, do not set it to 0)", text)
        job = job_of(face, drilling())
        job["setup"]["origin"]["z"] = "bottom"           # the table is still there: only the height
        found = gcode.programs(job, [face, drilling()], self.part)
        self.assertTrue(found[1]["faced"])
        self.assertGreater(found[1]["surface"], 0)
        self.assertRegex(found[1]["text"], r"\(Material top at the start: Z [0-9.]+\)")

    def test_lines_point_at_the_moves(self):
        paths = [pocket(), outline()]
        program = self.program(*paths)[0]
        lines = program["text"].splitlines()
        self.assertEqual(len(lines), len(program["lines"]))
        for line, mark in zip(lines, program["lines"]):
            if mark is not None and line.startswith(("G1", "G2", "G3")):
                self.assertIn(program["toolpaths"][mark[0]]["moves"][mark[1]][0], ("line", "arc"))

    def test_no_negative_zero_and_short_numbers(self):
        p = Path("pocket", FLAT, (30, 20, 2)).line(z=-1).line(30.0004, 19.9996).line(30.0004, 19.9996, -0.0001)
        p.line(29.9996, 20.0004, 0.00049).line(30.12, 20.1239).rapid(z=2)
        job = job_of(p.data)
        job["setup"]["origin"].update(x="point", y="point", z="point", point=[30.0, 20.0, 0.0])
        text = gcode.programs(job, [p.data], self.part)[0]["text"]
        self.assertNotRegex(text, r"-0(\.0*)?(\s|$)")
        self.assertIn("G1 X0.12 Y0.124", text)
        self.assertClean([q for q in gcode.check(job, [p.data], self.part) if q["code"] != "clearance"])

    def test_change_of_speed(self):
        text = self.program(pocket(), outline(speed=8000))[0]["text"]
        lines = [x for x in text.splitlines() if x[0] != "("]
        k = lines.index("M3 S8000")
        self.assertEqual((lines[k-1], lines[k+1]), ("G0 Z10", "G4 P3"))
        self.assertClean(self.check(pocket(), outline(speed=8000)))

    def test_without_comments(self):
        text = self.program(pocket(), comments=False)[0]["text"]
        self.assertNotIn("(", text)


def run_text(path, part, origin=None):
    job = job_of(path)
    job["machine"]["travel"] = [5000, 5000, 500]
    if origin is not None:
        job["setup"]["origin"].update(x="point", y="point", z="point", point=list(origin))
    text = gcode.programs(job, [path], part)[0]["text"]
    program = gcode.interpret(text)
    return text, program, gcode.compare(job, program, [path], gcode.stock_origin(job, part.stock_low, part.stock_high),
                                        part.stock_high[2])


class Arcs(Base):
    """the written arcs are compared with the exact circle here, not with the post's own numbers"""
    def deviation(self, program, centre, radius):
        worst = 0.0
        for code, a, b, arc, *_ in program.moves:
            if arc is None:
                points = [a, b, tuple((p+q)/2 for p, q in zip(a, b))] if code == 1 and a[:2] != b[:2] else []
            else:
                cx, cy, ccw, sweep = arc
                r, t0 = math.hypot(a[0]-cx, a[1]-cy), math.atan2(a[1]-cy, a[0]-cx)
                points = [(cx + r*math.cos(t0 + (sweep if ccw else -sweep)*k/16),
                           cy + r*math.sin(t0 + (sweep if ccw else -sweep)*k/16)) for k in range(17)] + [b]
            for p in points:
                worst = max(worst, abs(math.hypot(p[0]-centre[0], p[1]-centre[1]) - radius))
        return worst

    def test_radii_and_directions(self):
        rng = np.random.default_rng(3)
        for radius in (0.004, 0.02, 0.3, 3.0, 47.123, 1000.0, 4999.9):
            for ccw in (True, False):
                c = rng.uniform(-50, 50, 2)
                angle, p = rng.uniform(0, 6), None
                at = lambda t: (c[0] + radius*math.cos(t), c[1] + radius*math.sin(t))
                p = Path("cut", FLAT, (*at(angle), 2)).line(z=0.5)
                total, z = 0.0, 0.5
                for sweep in (1e-7, 1e-5, 0.0004, 0.01, 0.3, 1.0, math.pi/2, 3.0, math.pi):
                    angle += sweep if ccw else -sweep
                    total += sweep
                    p.arc(*at(angle), *c, ccw, z)
                p.rapid(z=2)
                origin = rng.uniform(-10, 10, 3)
                text, program, found = run_text(p.data, self.part, origin)
                self.assertClean(found)
                self.assertLess(self.deviation(program, c - origin[:2], radius), 0.002)
                turned = sum(m[3][3] for m in program.moves if m[3])
                self.assertLess(turned, total + 0.6)    # no full circle anywhere

    def test_arcs_that_round_to_nothing(self):
        """start and end the same after rounding: GRBL would cut a full circle of 60 mm"""
        for sweep in (0.0, 1e-9, 3e-6, 1e-5, 3e-5, -1e-9):
            t = 0.7
            p = Path("cut", FLAT, (60*math.cos(t), 60*math.sin(t), 2)).line(z=1)
            p.arc(60*math.cos(t+sweep), 60*math.sin(t+sweep), 0, 0, True).line(50, 50).rapid(z=2)
            text, program, found = run_text(p.data, self.part)
            self.assertClean(found)
            self.assertFalse([m for m in program.moves if m[3] and m[3][3] > 0.1], text)

    def test_tiny_arcs_never_become_circles(self):
        rng = np.random.default_rng(5)
        p = Path("cut", FLAT, (0, 0, 2)).line(z=1)
        x, y, total = 0.0, 0.0, 0.0
        for _ in range(3000):
            r, t, ccw = 10**rng.uniform(-2, 2), rng.uniform(0, 2*math.pi), bool(rng.integers(2))
            sweep = min(10**rng.uniform(-6, 0.45), 3.1)
            cx, cy = x - r*math.cos(t), y - r*math.sin(t)
            t += sweep if ccw else -sweep
            x, y = cx + r*math.cos(t), cy + r*math.sin(t)
            p.arc(x, y, cx, cy, ccw)
            total += sweep
        p.rapid(z=2)
        text, program, found = run_text(p.data, self.part)
        self.assertClean(found)
        self.assertLess(sum(m[3][3] for m in program.moves if m[3]), total*1.05)

    def test_slightly_wrong_arc_is_written_as_lines(self):
        """end 0.008 mm off the circle: error 33 for GRBL (0.1 % of 5 mm), within the tolerance of a toolpath"""
        p = Path("cut", FLAT, (5, 0, 2)).line(z=1).arc(0, 5.008, 0, 0, True).rapid(z=2)
        text, program, found = run_text(p.data, self.part)
        self.assertClean(found)
        self.assertNotIn("G3", text)
        self.assertGreater(text.count("G1"), 10)
        cuts = [m for m in program.moves if m[0] == 1 and m[1][2] == m[2][2]]
        ox, oy, _ = -5.0, -5.0, 0
        for _, a, b, *_ in cuts:
            x, y = (a[0]+b[0])/2 + ox, (a[1]+b[1])/2 + oy
            self.assertAlmostEqual(math.hypot(x, y), 5 + 0.008*math.atan2(y, x)/(math.pi/2), delta=0.002)

    def test_helix(self):
        p = Path("cut", FLAT, (32, 20, 2)).line(z=0)
        for k in range(1, 9):
            p.arc(30 - 2*(-1)**(k+1) if k % 2 else 32, 20, 30, 20, True, -k*0.3333)
        p.arc(28, 20, 30, 20, True).rapid(z=2)
        text, program, found = run_text(p.data, self.part)
        self.assertClean(found)
        arcs = [m for m in program.moves if m[3]]
        self.assertEqual(len(arcs), 9)
        self.assertAlmostEqual(sum(m[3][3] for m in arcs), 9*math.pi, delta=1e-3)
        self.assertEqual(arcs[2][2][2], -1.0)


class Comparison(Base):
    """faults in the text itself, as a faulty post would write them"""
    def differs(self, change, *paths, split="tool"):
        paths = paths or (pocket(), outline())
        job = job_of(*paths)
        job["output"]["split"] = split
        text = gcode.programs(job, paths, self.part)[0]["text"]
        origin = gcode.stock_origin(job, self.part.stock_low, self.part.stock_high)
        check = lambda t: gcode.compare(job, gcode.interpret(t), paths, origin, self.part.stock_high[2])
        self.assertEqual(check(text), [])
        changed = change(text)
        self.assertNotEqual(changed, text)
        found = check(changed)
        self.assertEqual(codes(found), ["program"], changed)
        return found[0]["text"]

    def drop(self, line, nth=0):
        def change(text):
            lines = text.split("\n")
            k = [i for i, x in enumerate(lines) if x == line][nth]
            return "\n".join(lines[:k] + lines[k+1:])
        return change

    def swap(self, old, new, nth=0):
        def change(text):
            parts = text.split(old)
            return old.join(parts[:nth+1]) + new + old.join(parts[nth+1:])
        return change

    def test_text_faults(self):
        self.differs(self.swap("G3 X33 Y25 Z0", "G2 X33 Y25 Z0"))
        self.differs(self.swap("G3 X33 Y25 Z0 I-2", "G3 X33 Y25 Z0 I-2.004"))
        self.differs(self.swap("G1 X37.5", "G1 X37.504"))
        self.differs(self.swap("G1 X37.5", "G0 X37.5"))
        self.differs(self.swap(" F600", ""))
        self.differs(self.swap("S10000", "S9000"))
        self.differs(self.drop("M3 S10000"))
        self.differs(self.drop("G0 Z10"))           # the first one: XY before Z
        self.differs(self.drop("G0 Z10", 1))        # between the operations
        self.differs(self.drop("G0 Z10", 2))        # at the end
        self.differs(self.drop("M5"))
        self.differs(self.drop("M30"))
        self.differs(self.drop("G54"))
        self.differs(self.swap("G54", "G55", 1))
        self.differs(self.swap("G21 ", ""))
        self.differs(self.swap("M3 ", "M4 "))
        self.differs(self.swap("G0 X37 Y25", "G0 X37 Y25 Z2"))
        self.differs(lambda t: t.replace("G1 Y27.5", "G1 Y27.5\nG1 Y27.6", 1))
        self.differs(lambda t: t.replace("M5\nM30", "G1 X0\nM5\nM30"))

    def test_every_move_line_matters(self):
        """leaving out any single line with a move or a feed must be noticed"""
        paths = (pocket(), drilling(depth=-11.0, dwell=0.2))
        job = job_of(*paths)
        for program in gcode.programs(job, paths, self.part):
            lines = program["text"].split("\n")
            origin = gcode.stock_origin(job, self.part.stock_low, self.part.stock_high)
            for k, line in enumerate(lines):
                if not line or line.startswith("("):
                    continue
                found = gcode.compare(job, gcode.interpret("\n".join(lines[:k] + lines[k+1:])), program["toolpaths"],
                                      origin, self.part.stock_high[2])
                self.assertTrue(found, f"line {k + 1} ({line}) is missing without a remark")

    def test_tool_change(self):
        paths = (pocket(), drilling())
        self.differs(self.drop("M0"), *paths, split="pause")
        self.differs(self.drop("M5"), *paths, split="pause")
        self.differs(lambda t: re.sub(r"(M0\n(?:.*\n)*?)G0 Z10\n", r"\1", t), *paths, split="pause")
        self.differs(self.drop("M3 S3000"), *paths, split="pause")
        # the spindle must not start where the tool stands after the change
        text = self.differs(lambda t: re.sub(r"(M0\n(?:\(.*\n)*)(G0 Z10\n)((?:\(.*\n)*M3 S3000\n)", r"\1\3\2", t),
                            *paths, split="pause")
        self.assertIn("spindle starts before", text)
        self.differs(lambda t: t.replace("G0 Z10\n(Pocket)\nM3 S10000\n", "(Pocket)\nM3 S10000\nG0 Z10\n"))

    def test_spindle_run_up(self):
        for old, new in (("G4 P3\n", ""), ("G4 P3", "G4 P0.001"), ("G4 P3", "G4 P1.8"),
                         ("M3 S10000\nG4 P3", "G4 P3\nM3 S10000"), ("G4 P3\nG0 X37 Y25\nG0 Z2", "G0 X37 Y25\nG0 Z2\nG4 P3")):
            text = self.differs(lambda t: t.replace(old, new, 1))
            self.assertTrue("run up" in text or "dwell" in text, text)
        # a change of speed as well, and the time of two dwells counts together
        paths = (pocket(), outline(speed=8000))
        self.assertIn("run up", self.differs(self.drop("G4 P3", 1), *paths))
        job = job_of(*paths)
        text = gcode.programs(job, paths, self.part)[0]["text"].replace("G4 P3", "G4 P1\nG4 P2")
        origin = gcode.stock_origin(job, self.part.stock_low, self.part.stock_high)
        self.assertEqual(gcode.compare(job, gcode.interpret(text), paths, origin, self.part.stock_high[2]), [])
        # a machine profile without a run-up is worth a question
        job["machine"]["spinup"] = 0
        found = gcode.check(job, list(paths), self.part)
        self.assertEqual(codes(found), ["spinup"])
        self.assertEqual(found[0]["severity"], "warning")


class SimulationMap(Base):
    def test_heights(self):
        """heights against the drawing: floor of the pocket, wall, bore, slot outside of the plate"""
        paths = [pocket(), drilling(depth=-11.0), outline()]
        result = gcode.simulate(job_of(*paths), paths, self.part)
        def at(x, y):
            return float(result.heights[np.argmin(abs(result.y - y)), np.argmin(abs(result.x - x))])
        h = result.cell
        for x, y, z in ((30, 20, -4), (20+h, 20, -4), (20-h, 20, 0), (40-h, 20, -4), (40+h, 20, 0), (0-h, 20, -10.2),
                        (0+h, 20, 0), (-5-h, 20, -11), (-5+h, 20, -10.2), (30, 40+h, -10.2), (2, 2, 0)):
            self.assertAlmostEqual(at(x, y), z, places=4, msg=f"at {x:.2f}, {y:.2f}")
        self.assertAlmostEqual(at(10, 20), -11.0, delta=h)          # tip of the drill
        slope = 1/math.tan(math.radians(59))
        self.assertAlmostEqual(at(12, 20), -11.0 + 2*slope, delta=h)
        # volume of the pocket: 20 x 20 with r = 4 corners, 4 mm deep
        inside = (abs(result.x - 30) < 11)[None, :] & (abs(result.y - 20) < 11)[:, None]
        volume = -result.heights[inside].sum()*h*h
        self.assertAlmostEqual(volume, (400 - (4 - math.pi)*16)*4, delta=16)

    def test_covered_cells_against_distances(self):
        """the runs of cells against the distance of every cell to the segments"""
        rng = np.random.default_rng(1)
        grid = gcode._Grid(-3.0, 2.0, 90, 70, 0.31)
        cx, cy = np.meshgrid(-3.0 + np.arange(90)*0.31, 2.0 + np.arange(70)*0.31)
        for n in (1, 3, 60):
            for radius in (0.2, 1.0, 4.0):
                a = rng.uniform((-8, -3), (30, 28), (n, 2))
                b = a + rng.normal(0, 6, (n, 2))*np.array([[1, 1], [0, 1], [1, 0]])[rng.integers(3, size=n)]*(rng.random((n, 1)) > 0.2)
                d, w = b - a, np.stack((cx, cy), -1)[:, :, None] - a
                t = np.clip((w*d).sum(-1)/np.maximum((d*d).sum(-1), 1e-30), 0, 1)
                inside = np.hypot(*np.moveaxis(w - d*t[..., None], -1, 0)) <= radius
                own, cells = grid.cells(a, b, radius)
                self.assertEqual(sorted(zip(own.tolist(), cells.tolist())),
                                 sorted((k, r*90 + c) for r, c, k in np.argwhere(inside).tolist()))
                self.assertEqual(sorted(set(grid.cover(a, b, radius).tolist())), np.flatnonzero(inside.any(-1)).tolist())

    def test_depth_against_distances(self):
        """the binned test of points against an outline, compared with every pair"""
        rng = np.random.default_rng(2)
        t = np.linspace(0, 2*math.pi, 80, endpoint=False)
        ring = np.column_stack((20*np.cos(t), 12*np.sin(t)))*(1 + 0.2*np.sin(5*t))[:, None]
        a, b = ring, np.roll(ring, -1, 0)
        points = rng.uniform((-30, -20), (30, 20), (700, 2))
        w, d = points[:, None] - a, b - a
        s = np.clip((w*d).sum(-1)/(d*d).sum(-1), 0, 1)
        distance = np.hypot(*np.moveaxis(w - d*s[..., None], -1, 0)).min(1)
        for radius in (0.3, 2.0, 7.0):
            np.testing.assert_allclose(gcode._depths(points, a, b, np.zeros(80), radius), np.maximum(radius - distance, 0), atol=1e-12)
        section = m3.CrossSection([ring.tolist()])
        inside = gcode._inside(points, a, b)
        for p, i in list(zip(points, inside))[:200]:
            square = m3.CrossSection.square((1e-4, 1e-4)).translate(tuple(p))
            self.assertEqual((section ^ square).area() > 5e-9, bool(i))


class RunTime(Base):
    def seconds(self, path, **machine):
        job = job_of(path)
        job["machine"].update(dict(spinup=0.0), **machine)
        total, parts = gcode.run_time(job, [path], self.part)
        way_up = 10.0 - path["moves"][-1][3]
        self.assertAlmostEqual(total - sum(parts.values()), way_up/800*60, delta=1e-6)
        return parts[path["op"]]

    def test_long_line(self):
        """100 mm at 600 mm/min = 10 mm/s with 200 mm/s2: 10 s + 0.05 s; the ways up and down on their own"""
        p = Path("cut", FLAT, (0, 0, 2)).line(100, 0).rapid(z=2).data
        down = 8.0/(800/60) + (800/60)/200                          # 8 mm rapid, starts and ends at rest
        self.assertAlmostEqual(self.seconds(p), 10.0 + 0.05 + down, delta=0.02)

    def test_short_line_never_reaches_the_feed(self):
        """1 mm at 200 mm/s2 from rest to rest: 2*sqrt(1/200) s"""
        p = Path("cut", FLAT, (0, 0, 10), feed=6000.0).line(1, 0).data
        self.assertAlmostEqual(self.seconds(p, max_feed=0, rapid=9000), 2*math.sqrt(1/200), delta=1e-6)

    def test_tiny_segments_run_through(self):
        """a straight line in 10000 pieces takes as long as in one"""
        p = Path("cut", FLAT, (0, 0, 10))
        for k in range(1, 10001):
            p.line(k*0.01, 0)
        self.assertAlmostEqual(self.seconds(p.data), 10.05, delta=0.01)

    def test_corner_dwell_and_spinup(self):
        p = Path("cut", FLAT, (0, 0, 10)).line(50, 0).line(0, 0).dwell(2.5).line(50, 0).data
        # every line starts and ends at rest: turning back on the spot
        self.assertAlmostEqual(self.seconds(p), 3*5.05 + 2.5, delta=0.001)
        self.assertAlmostEqual(self.seconds(p, spinup=4.0), 3*5.05 + 2.5 + 4.0, delta=0.001)

    def test_arc(self):
        p = Path("cut", FLAT, (30, 0, 10)).arc(-30, 0, 0, 0, True).data
        self.assertAlmostEqual(self.seconds(p), math.pi*30/10 + 0.05, delta=0.001)


class Large(Base):
    def test_200000_moves(self):
        """a pocket of 200000 tiny moves, half of them sloped: some seconds, no false alarm, one fault found"""
        n = 100000
        t = np.linspace(0, 200*2*math.pi, n)
        r = 6.9*np.sqrt(np.linspace(0.02, 1, n))
        x, y = 30 + r*np.cos(t), 20 + r*np.sin(t)
        wave = -1.5 + 0.4*np.sin(t*3)
        moves = [("line", float(x[0]), float(y[0]), 0.0, "plunge")]
        moves += [("line", *moves[-1][1:3], -1.5, "plunge")]
        moves += [("line", a, b, c, "ramp") for a, b, c in zip(x.tolist(), y.tolist(), wave.tolist())]
        moves += [("line", *moves[-1][1:3], -4.0, "plunge")]
        moves += [("line", a, b, -4.0, "cut") for a, b in zip(x[::-1].tolist(), y[::-1].tolist())]
        moves += [("rapid", *moves[-1][1:3], 2.0)]
        data = dict(pocket(ramp=300.0), start=(float(x[0]), float(y[0]), 2.0), moves=moves)
        begin = time.process_time()                          # (other programs on the computer do not count)
        self.assertClean(self.check(data))
        self.assertLess(time.process_time() - begin, 40)    # about 10 s on a slow machine
        bad = 150000
        moves[bad] = ("line", moves[bad][1], moves[bad][2], -4.4, "cut")
        found = self.check(data)
        self.assertEqual(codes(found, "error"), ["gouge"])
        self.assertLessEqual(abs(found[0]["move"] - bad), 1)


if __name__ == "__main__":
    unittest.main()
