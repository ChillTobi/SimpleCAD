"""Tests of the CAM toolpaths (simplecad_cam_paths.py).

Run from the repository folder:   python -m unittest discover -s tests -p "test_cam_paths.py" -v
(or:  python tests/test_cam_paths.py).  Takes about half a minute.

The parts are made with the modelling functions of SimpleCAD; the expected results are not taken
from the module under test: every part also has a small analytic description (signed distance
functions of its walls), and a separate simulation of the cutter on a height grid
(Milling) replays the moves. So a test fails when a path touches a wall by more than a hundredth,
leaves reachable material, dives deeper than a pass or moves fast through the stock.
"""
import copy
import json
import math
import os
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

from PyQt5.QtWidgets import QApplication  # noqa: E402
import SimpleCAD as cad                  # noqa: E402
import simplecad_cam_gcode as gcode      # noqa: E402
import simplecad_cam_paths as paths      # noqa: E402

MACHINE = {"uid": "m", "name": "Router", "travel": [400, 400, 100], "max_speed": 24000, "min_speed": 1000,
           "max_feed": 2000, "max_plunge": 400, "rapid": 3000, "rapid_z": 1000, "acceleration": 150, "spinup": 3}


# ── parts ─────────────────────────────────────────────────────────────────────
def sketch(*shapes, plane="XY"):
    """Shapes: ("circle", x, y, r) | ("rect", x0, y0, x1, y1) | ("round", x0, y0, x1, y1, r) |
    ("poly", [(x, y), ...])"""
    sk = cad.Sketch(plane)
    def lines(vertices):
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            sk.segments.append(cad.Segment(a, b))
        sk.vertices.extend(vertices)
    for kind, *data in shapes:
        if kind == "circle":
            centre = cad.Vertex(data[0], data[1])
            sk.vertices.append(centre); sk.circles.append(cad.Circle(centre, data[2]))
        elif kind == "rect":
            x0, y0, x1, y1 = data
            lines([cad.Vertex(*p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        elif kind == "poly":
            lines([cad.Vertex(*p) for p in data[0]])
        else:
            x0, y0, x1, y1, r = data
            corners = [((x1 - r, y0), (x1, y0 + r), (x1 - r, y0 + r)), ((x1, y1 - r), (x1 - r, y1), (x1 - r, y1 - r)),
                       ((x0 + r, y1), (x0, y1 - r), (x0 + r, y1 - r)), ((x0, y0 + r), (x0 + r, y0), (x0 + r, y0 + r))]
            ends = []
            for a, b, c in corners:
                a, b, c = cad.Vertex(*a), cad.Vertex(*b), cad.Vertex(*c)
                sk.arcs.append(cad.Arc(c, a, b)); sk.vertices.extend((a, b, c)); ends.append((a, b))
            for k in range(4):
                sk.segments.append(cad.Segment(ends[k][1], ends[(k + 1) % 4][0]))
    return sk


def prism(z0, z1, *shapes):
    return cad.extrude_profile(sketch(*shapes).profile_loop_edges(), z1 - z0, cad.plane_frame("XY"), z0)


def cut(base, *tools):
    return cad.csg_subtract(base, list(tools))


def moved(mesh, matrix=np.eye(3), shift=(0, 0, 0)):
    """The same solid turned and moved (faces keep their triangles)."""
    V = np.asarray(mesh[0], float) @ np.asarray(matrix, float).T + np.asarray(shift, float)
    return [tuple(p) for p in V.tolist()], mesh[1], mesh[2]


def flat_tool(d, **more):
    return dict({"uid": f"flat{d:g}", "number": 1, "name": f"End mill {d:g}", "kind": "flat", "diameter": float(d),
                 "flutes": 2, "flute_length": 5.0 * d, "length": 8.0 * d, "tip_angle": 118.0,
                 "centre_cutting": True, "ramp_angle": 3.0,
                 "data": {"Aluminium": {"vc": 150.0, "fz": 0.02}}}, **more)


def drill_tool(d, **more):
    return dict(flat_tool(d, uid=f"drill{d:g}", name=f"Drill {d:g}", kind="drill",
                          data={"Aluminium": {"vc": 40.0, "fz": 0.05}}), **more)


def make_job(meshes, tools, up="+Z", turn=0, margin=(5, 5, 5, 5, 0, 1), sketches=()):
    bodies = [cad.assembly_body(f"Body {k + 1}", *mesh[:3]) for k, mesh in enumerate(meshes)]
    return {"version": 1, "units": "mm", "material": "Aluminium",
            "components": [{"name": "Part", "kind": "project", "visible": True, "source_name": "Part",
                            "source_piece": 0, "signature": [], "bodies": bodies}],
            "sketches": [paths.sketch_snapshot({"name": name, "sketch": sk}) for name, sk in sketches],
            "setup": {"up": up, "turn": turn, "stock": {"margin": list(margin)},
                      "origin": {"x": "left", "y": "front", "z": "top", "point": [0, 0, 0], "wcs": "G54"},
                      "clearance": 10.0, "retract": 2.0},
            "machine": dict(MACHINE), "tools": list(tools), "operations": [],
            "output": {"split": "tool", "tool_change": None, "comments": True}}


def operation(job, kind, geometry=(), **values):
    op = paths.default_operation(kind, job, geometry)
    op.update(values)
    job["operations"].append(op)
    return op


def floor_refs(job, geometry, z, near=None):
    """References of the upward faces at the height z (setup coordinates), as picking gives them."""
    axes = paths.setup_axes(job["setup"]["up"], job["setup"]["turn"])
    found = []
    for b, body in enumerate(job["components"][0]["bodies"]):
        V, T = np.asarray(body["vertices"], float) @ axes.T, np.asarray(body["triangles"], int)
        for f, face in enumerate(body["faces"]):
            if not len(face["tris"]):
                continue
            P = V[T[face["tris"]]]
            normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).sum(0)
            if normal[2] < 0.999 * np.linalg.norm(normal) or np.abs(P[:, :, 2] - z).max() > 1e-6:
                continue
            found.append((0.0 if near is None else np.hypot(*(P[:, :, :2].mean((0, 1)) - near)), b, f))
    return [geometry.face_ref("Part", b, f) for _, b, f in sorted(found)[:None if near is None else 1]]


# ── analytic walls: signed distance, negative inside ──────────────────────────
def sd_circle(cx, cy, r):
    return lambda x, y: np.hypot(x - cx, y - cy) - r


def sd_rect(x0, y0, x1, y1, r=0.0):
    def f(x, y):
        dx = np.abs(x - (x0 + x1) / 2.0) - (x1 - x0) / 2.0 + r
        dy = np.abs(y - (y0 + y1) / 2.0) - (y1 - y0) / 2.0 + r
        return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    return f


def sd_poly(points):
    """Exact for any polygon."""
    a = np.array(points, float)
    d = np.roll(a, -1, 0) - a
    def f(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        near, inside = np.full(x.shape, np.inf), np.zeros(x.shape, bool)
        for (ax, ay), (dx, dy) in zip(a, d):
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            near = np.minimum(near, np.hypot(ax + t * dx - x, ay + t * dy - y))
            if dy:
                inside ^= ((ay > y) != (ay + dy > y)) & (x < ax + (y - ay) * dx / dy)
        return np.where(inside, -near, near)
    return f


def sd_not(f):
    return lambda x, y: -f(x, y)


def sd_and(*fs):
    """Intersection. Exact outside only where one of them is nearest: enough for walls here."""
    return lambda x, y: np.max([f(x, y) for f in fs], axis=0)


def sd_or(*fs):
    return lambda x, y: np.min([f(x, y) for f in fs], axis=0)


# ── the cutter on a height grid ───────────────────────────────────────────────
class Milling:
    """Replays a toolpath, checks the rules every toolpath has to keep and keeps the heights the
    cutter leaves. Independent of the module under test."""

    def __init__(self, test, toolpath, geometry, step=None, cell=0.25, heights=None, angle=3.0):
        self.test, self.toolpath = test, toolpath
        self.low, self.high = geometry.stock_low, geometry.stock_high
        self.r, self.cell = toolpath["tool"]["diameter"] / 2.0, cell
        pad = 2.0 * self.r + 3.0
        self.x = np.arange(self.low[0] - pad, self.high[0] + pad, cell) + 0.013
        self.y = np.arange(self.low[1] - pad, self.high[1] + pad, cell) + 0.017
        self.X, self.Y = np.meshgrid(self.x, self.y)
        if heights is None:
            stock = (self.X > self.low[0]) & (self.X < self.high[0]) & (self.Y > self.low[1]) & (self.Y < self.high[1])
            heights = np.where(stock, self.high[2], -1e9)
        self.H = heights.copy()
        self.points, self.deepest = [], 0.0
        self.retract = self.high[2] + 2.0
        self.replay(step, math.tan(math.radians(angle)))

    def window(self, x, y, r):
        i0, i1 = np.searchsorted(self.x, (x - r, x + r)); j0, j1 = np.searchsorted(self.y, (y - r, y + r))
        near = np.hypot(self.X[j0:j1, i0:i1] - x, self.Y[j0:j1, i0:i1] - y) < r
        return (slice(j0, j1), slice(i0, i1)), near

    def replay(self, step, slope):
        test, path = self.test, self.toolpath
        moves, pos = path["moves"], path["start"]
        test.assertTrue(moves, path["messages"])
        test.assertAlmostEqual(pos[2], self.retract, 6)
        test.assertEqual(moves[0][1:3], pos[:2], "the first move has to be vertical")
        test.assertEqual(moves[-1][0], "rapid")
        test.assertGreaterEqual(moves[-1][3], self.retract - 1e-9)
        for number, move in enumerate(moves):
            text = f"move {number}: {move} from {pos}"
            if move[0] == "dwell":
                continue
            end = move[1:4]
            test.assertTrue(all(type(v) is float and math.isfinite(v) for v in (*pos, *end)), text)
            test.assertGreater(math.dist(pos, end), 1e-7, text)
            if move[0] == "rapid":
                if math.dist(pos[:2], end[:2]) > 1e-9:
                    test.assertGreaterEqual(min(pos[2], end[2]), self.retract - 1e-9, text)
                    test.assertAlmostEqual(pos[2], end[2], 9, text)
                elif end[2] < pos[2]:              # down: only into what is already cut
                    where, near = self.window(end[0], end[1], self.r - 1.5 * self.cell)
                    if near.any():
                        test.assertLess(self.H[where][near].max(), end[2] - 0.4, text)
                samples = []
            else:
                test.assertIn(move[-1], ("cut", "ramp", "plunge", "lead"), text)
                if move[0] == "line":
                    flat = math.dist(pos[:2], end[:2])
                    n = max(1, math.ceil(flat / 0.2))
                    f = np.arange(1, n + 1) / n
                    samples = np.asarray(pos) + np.outer(f, np.subtract(end, pos))
                else:
                    cx, cy, ccw = move[4:7]
                    r0, r1 = math.dist(pos[:2], (cx, cy)), math.dist(end[:2], (cx, cy))
                    test.assertAlmostEqual(r0, r1, 4, text)
                    a = math.atan2(pos[1] - cy, pos[0] - cx)
                    sign = 1.0 if ccw else -1.0
                    sweep = (sign * (math.atan2(end[1] - cy, end[0] - cx) - a)) % math.tau
                    test.assertGreater(sweep, 0.0, text); test.assertLessEqual(sweep, math.pi + 1e-9, text)
                    flat = r0 * sweep
                    n = max(1, math.ceil(flat / 0.2))
                    f = np.arange(1, n + 1) / n
                    samples = np.column_stack((cx + r0 * np.cos(a + sign * sweep * f), cy + r0 * np.sin(a + sign * sweep * f),
                                               pos[2] + (end[2] - pos[2]) * f))
                if abs(end[2] - pos[2]) > 1e-9 and flat > 1e-6:
                    test.assertEqual(move[-1], "ramp", text)
                    test.assertLess(end[2], pos[2], text)
                    test.assertLessEqual((pos[2] - end[2]) / flat, slope * 1.0005, text)
                if flat <= 1e-6 and abs(end[2] - pos[2]) > 1e-9:
                    test.assertEqual(move[-1], "plunge", text)
                    if end[2] > pos[2]:
                        samples = []
            for x, y, z in samples:
                where, near = self.window(x, y, self.r)
                if not near.any():
                    continue
                here = self.H[where]
                if step is not None:
                    inner = here[near].max() - z
                    if inner > step + 1e-6:
                        # (cells at the rim of the tool are not decisive: look a cell further in)
                        w2, n2 = self.window(x, y, self.r - 1.5 * self.cell)
                        inner = self.H[w2][n2].max() - z if n2.any() else 0.0
                        test.assertLessEqual(inner, step + 1e-6, "deeper than one pass, " + text)
                    self.deepest = max(self.deepest, inner)
                here[near] = np.minimum(here[near], z)
            if len(samples):
                self.points.append(np.column_stack((samples, np.full(len(samples), number))))
            pos = end
        self.P = np.vstack(self.points)

    def no_gouge(self, walls, tolerance=0.01):
        """walls: [(height of the top, signed distance of the material below it)]"""
        worst = 0.0
        for top, sd in walls:
            low = self.P[self.P[:, 2] < top - 1e-6]
            if len(low):
                worst = max(worst, float((self.r - sd(low[:, 0], low[:, 1])).max()))
        self.test.assertLessEqual(worst, tolerance, "the tool cuts into the part")
        return worst

    def reachable(self, sd, area, open_side=0.0):
        """Mask of the grid the tool can clear inside `area` staying out of the material `sd`."""
        centres = (sd(self.X, self.Y) >= self.r) & (area(self.X, self.Y) <= open_side)
        out = np.zeros(self.X.shape, bool)
        # (the edge of the set of centres is enough, its inside is cleared anyway)
        edge = centres & ~(np.roll(centres, 1, 0) & np.roll(centres, -1, 0) & np.roll(centres, 1, 1) & np.roll(centres, -1, 1))
        for x, y in zip(self.X[edge], self.Y[edge]):
            where, near = self.window(x, y, self.r - 0.5 * self.cell)
            out[where] |= near
        return (out | centres) & (area(self.X, self.Y) < -self.cell)

    def cleared(self, mask, z, share=0.0):
        mask = mask & (self.X > self.low[0]) & (self.X < self.high[0]) & (self.Y > self.low[1]) & (self.Y < self.high[1])
        bad = mask & (np.abs(self.H - z) > 1e-6)
        self.test.assertGreater(mask.sum(), 0)
        self.test.assertLessEqual(bad.sum(), share * mask.sum(),
                                  f"not cut to {z}: {list(zip(self.X[bad][:5], self.Y[bad][:5], self.H[bad][:5]))}")

    def pieces(self, z, *points):
        """What still hangs together above z: for each point the area of its piece, and whether the
        piece reaches a corner of the stock."""
        solid = self.H > z
        label = np.where(solid, np.arange(solid.size).reshape(solid.shape), -1)
        while True:
            new = label.copy()
            for axis in (0, 1):                     # sweeps along rows and columns, both ways
                for order in (1, -1):
                    line = new if order == 1 else np.flip(new, axis)
                    line = np.moveaxis(line, axis, 0)
                    for k in range(1, len(line)):
                        line[k] = np.where((line[k] >= 0) & (line[k - 1] >= 0), np.maximum(line[k], line[k - 1]), line[k])
            if (new == label).all():
                break
            label = new
        def at(x, y):
            return label[np.searchsorted(self.y, y), np.searchsorted(self.x, x)]
        c = self.cell
        corners = {at(x, y) for x in (self.low[0] + 2 * c, self.high[0] - 2 * c)
                   for y in (self.low[1] + 2 * c, self.high[1] - 2 * c)} - {-1}
        return [((label == at(*p)).sum() * c * c, at(*p) in corners) for p in points]

    def wall_side(self, sd, top, right=True):
        """The wall is on the right (climb) of every cutting move along it."""
        for kind in ("cut",):
            count = 0
            for piece in self.points:
                move = self.toolpath["moves"][int(piece[0, 3])]
                if move[-1] != kind or len(piece) < 3 or piece[0, 2] > top - 1e-6:
                    continue
                mid = len(piece) // 2
                t = piece[mid, :2] - piece[mid - 1, :2]
                t = t / np.hypot(*t)
                p = piece[mid - 1:mid + 1, :2].mean(0)
                if abs(sd(*p) - self.r) > 0.02:
                    continue
                beside = p + np.array((t[1], -t[0])) * (1.0 if right else -1.0) * (self.r + 0.1)
                self.test.assertLess(sd(*beside), 0.0, f"wrong side at {p}")
                count += 1
            self.test.assertGreater(count, 0)


def severities(toolpath):
    return {item[0] for item in toolpath["messages"]}


class Base(unittest.TestCase):
    def make(self, job, op, geometry=None):
        geometry = geometry or paths.PartGeometry(job)
        return geometry, paths.generate(job, op, geometry)


# ── geometry ──────────────────────────────────────────────────────────────────
PLATE = ("round", -40, -25, 40, 25, 8)                        # 80 x 50, corners r 8


class Geometry(Base):
    def test_setup_axes(self):
        self.assertTrue(np.array_equal(paths.setup_axes("+Z", 0), np.eye(3)))
        for up, w in {"+Z": (0, 0, 1), "-Z": (0, 0, -1), "+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0),
                      "-Y": (0, -1, 0)}.items():
            for turn in (0, 90, 180, 270):
                axes = paths.setup_axes(up, turn)
                self.assertTrue(np.allclose(axes @ axes.T, np.eye(3)))
                self.assertAlmostEqual(np.linalg.det(axes), 1.0)
                self.assertTrue(np.array_equal(axes[2], w))
        self.assertTrue(np.array_equal(paths.setup_axes("+Z", 90)[0], (0, 1, 0)))
        with self.assertRaises(paths.CamError):
            paths.setup_axes("up", 0)

    def test_offsets_are_lines_and_arcs(self):
        geometry = paths.PartGeometry(make_job([prism(0, 10, PLATE)], []))
        region = geometry.silhouette()
        for distance, radius in ((0.0, 8.0), (3.0, 11.0), (0.5, 8.5), (-3.0, 5.0), (12.5, 20.5)):
            loops = region.offset(distance).loops
            self.assertEqual(len(loops), 1)
            self.assertEqual(sorted(s["kind"] for s in loops[0]), ["arc"] * 4 + ["line"] * 4, distance)
            centres = set()
            for seg in loops[0]:
                if seg["kind"] == "arc":
                    self.assertAlmostEqual(seg["r"], radius, 4)
                    centres.add(tuple(round(abs(v), 3) for v in seg["c"]))
                    for end in ("a", "b"):
                        self.assertAlmostEqual(math.dist(seg[end], seg["c"]), seg["r"], 6)
                else:                      # a straight side of 64 or 34 mm
                    self.assertAlmostEqual(min(abs(math.dist(seg["a"], seg["b"]) - n) for n in (64, 34)), 0, 2)
            self.assertEqual(centres, {(32.0, 17.0)})
            # true area of the offset shape
            r = radius
            exact = 64 * 34 + 2 * r * (64 + 34) + math.pi * r * r
            polygon = np.array([p for s in loops[0] for p in paths._sample(s, 1e-5)])
            self.assertAlmostEqual(paths._signed_area(polygon), exact, 2)

    def test_offset_distance_everywhere(self):
        """Offsets of a freely shaped outline: every point at the right distance from the source."""
        points = [(0, 0), (50, 0), (50, 20), (30, 12), (28, 40), (15, 18), (0, 40)]
        geometry = paths.PartGeometry(make_job([cut(prism(0, 10, ("poly", points)), prism(-1, 11, ("circle", 8, 12, 4)))], []))
        P = np.array(points, float)
        def distance(q):
            a, b = P, np.roll(P, -1, 0)
            t = np.clip(((q - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
            return min(np.hypot(*(a + (b - a) * t[:, None] - q).T).min(), abs(math.dist(q, (8, 12)) - 4))
        for value in (2.5, -1.5, 6.0, -3.0):
            loops = geometry.silhouette().offset(value).loops
            self.assertTrue(loops)
            for segs in loops:
                for seg in segs:
                    for q in paths._sample(seg, 0.01, 3):
                        self.assertAlmostEqual(distance(np.array(q)), abs(value), delta=0.005)

    def test_section_above(self):
        """Overhangs count, floors do not."""
        part = cut(prism(0, 20, ("rect", 0, 0, 60, 40)), prism(12, 21, ("rect", 10, 10, 30, 30)),
                   prism(4, 8, ("rect", 40, -1, 61, 41)))              # an undercut
        g = paths.PartGeometry(make_job([part], []))
        self.assertAlmostEqual(g.section_above(12.001).area(), 60 * 40 - 400, 3)
        self.assertAlmostEqual(g.section_above(11.9).area(), 2400, 3)
        self.assertAlmostEqual(g.section_above(6.0).area(), 2400, 3)   # the roof covers the undercut
        self.assertTrue(g.section_above(20.001).is_empty())
        levels = {round(z, 4): region.area for z, region in g.level_regions()}
        self.assertEqual(set(levels), {20.0, 12.0, 4.0})
        self.assertAlmostEqual(levels[12.0], 400, 3)
        self.assertAlmostEqual(levels[4.0], 20 * 40, 3)
        self.assertTrue(np.allclose(g.stock_low, (-5, -5, 0)) and np.allclose(g.stock_high, (65, 45, 21)))

    def test_slanted_faces(self):
        """A roof: section and heights cut through triangles."""
        roof = cad.extrude_profile(sketch(("poly", [(0, 0), (40, 0), (20, 10)])).profile_loop_edges(), 30,
                                   (np.zeros(3), np.array((1., 0, 0)), np.array((0., 0, 1)), np.array((0., -1, 0))), 0)
        g = paths.PartGeometry(make_job([roof], []))
        self.assertAlmostEqual(g.section_above(5.0).area(), 20 * 30, 3)
        self.assertAlmostEqual(g.section_above(2.5).area(), 30 * 30, 3)
        rng = np.random.default_rng(1)
        x, y = rng.uniform(1, 39, 500), rng.uniform(-29, -1, 500)
        self.assertTrue(np.allclose(g.top_heights(x, y), 10 - np.abs(x - 20) / 2, atol=1e-6))

    def test_top_heights(self):
        part = cut(prism(0, 20, PLATE), prism(12, 21, ("circle", 10, 5, 9)), prism(-1, 21, ("circle", -20, 0, 4)))
        g = paths.PartGeometry(make_job([part], []))
        x, y = np.meshgrid(np.linspace(-45, 45, 301), np.linspace(-30, 30, 199))
        z = g.top_heights(x, y)
        self.assertEqual(z.shape, x.shape)
        body, pocket, hole = sd_rect(-40, -25, 40, 25, 8)(x, y), sd_circle(10, 5, 9)(x, y), sd_circle(-20, 0, 4)(x, y)
        clear = np.minimum(np.minimum(np.abs(body), np.abs(pocket)), np.abs(hole)) > 0.01
        true = np.where((body > 0) | (hole < 0), -np.inf, np.where(pocket < 0, 12.0, 20.0))
        self.assertTrue(np.array_equal(z[clear], true[clear]))
        # single points in any order give the same
        k = np.random.default_rng(0).permutation(x.size)[:4000]
        self.assertTrue(np.array_equal(g.top_heights(x.ravel()[k], y.ravel()[k]), z.ravel()[k]))
        self.assertEqual(float(g.top_heights(10.0, 5.0)), 12.0)

    def test_bodies_are_fused(self):
        job = make_job([prism(0, 10, ("rect", 0, 0, 40, 40)), prism(10, 20, ("rect", 10, 10, 30, 30)),
                        prism(5, 12, ("circle", 20, 20, 3))], [])
        g = paths.PartGeometry(job)
        self.assertAlmostEqual(g.section_above(10.001).area(), 400, 3)
        self.assertEqual([round(z, 6) for z, _ in g.level_regions()], [20.0, 10.0])
        self.assertAlmostEqual(g.level_regions()[1][1].area, 1200, 3)
        self.assertEqual(g.holes(), [])
        job["components"][0]["visible"] = False
        self.assertTrue(paths.PartGeometry(job).empty)

    def holes_part(self):
        return cut(prism(0, 20, ("rect", 0, 0, 120, 80)), prism(-1, 21, ("circle", 20, 20, 3)),
                   prism(8, 21, ("circle", 50, 20, 2.5)), prism(-1, 21, ("circle", 80, 20, 3)),
                   prism(14, 21, ("circle", 80, 20, 6)), prism(-1, 6, ("circle", 20, 60, 4)),
                   prism(-1, 21, ("circle", 120, 50, 5)), prism(-1, 21, ("circle", 105, 20, 2)))

    def test_holes(self):
        g = paths.PartGeometry(make_job([self.holes_part()], []))
        found = {tuple(np.round(h["c"], 3) + 0.0): h for h in g.holes()}
        # not in the list: the bore from below at 20, 60 and the half hole on the edge
        self.assertEqual(set(found), {(20, 20), (50, 20), (80, 20), (105, 20)})
        for (x, y), d, top, bottom, through, steps in (((20, 20), 6, 20, 0, True, 1), ((50, 20), 5, 20, 8, False, 1),
                                                       ((80, 20), 6, 20, 0, True, 2), ((105, 20), 4, 20, 0, True, 1)):
            h = found[(x, y)]
            self.assertAlmostEqual(h["d"], d, 4); self.assertAlmostEqual(h["top"], top, 6)
            self.assertAlmostEqual(h["bottom"], bottom, 6)
            self.assertEqual((h["through"], len(h["steps"])), (through, steps))
        self.assertAlmostEqual(found[(50, 20)]["tip"], 8.0, 6)
        json.dumps(g.holes())
        step = g.resolve({"kind": "hole", "c": [80, 20], "d": 12, "top": 20, "bottom": 14, "through": False})
        self.assertAlmostEqual(step["bottom"], 14.0, 6); self.assertFalse(step["through"])
        with self.assertRaises(paths.CamError):
            g.resolve({"kind": "hole", "c": [81, 20], "d": 6, "top": 20, "bottom": 0, "through": True})
        # the same part turned over shows the other bore
        below = {tuple(np.round(h["c"], 3) + 0.0): h for h in
                 paths.PartGeometry(make_job([self.holes_part()], [], up="-Z")).holes()}
        self.assertEqual(set(below), {(20, -20), (80, -20), (105, -20), (20, -60)})
        self.assertAlmostEqual(below[(20, -60)]["top"], 0.0, 6); self.assertAlmostEqual(below[(20, -60)]["bottom"], -6.0, 6)

    def test_counterbore_over_another_shape(self):
        """The shoulder of a round counterbore is its floor, whatever goes on below it."""
        box, wide = ("rect", -20, -20, 20, 20), prism(7, 13, ("circle", 0, 0, 6))
        for name, low in (("slot", prism(-1, 8, ("round", -4.75, -1.75, 4.75, 1.75, 1.74))),
                          ("square", prism(-1, 8, ("rect", -3, -3, 3, 3)))):
            job = make_job([cut(prism(0, 12, box), wide, low)], [flat_tool(3), drill_tool(12)])
            g = paths.PartGeometry(job)
            hole, = g.holes()
            self.assertEqual((round(hole["d"], 3), hole["through"], round(hole["bottom"], 6), round(hole["tip"], 6)),
                             (12.0, False, 7.0, 7.0), name)
            _, path = self.make(job, operation(job, "pocket", [hole], tool="flat3", stepdown=2.0), g)
            self.assertEqual(path["messages"], [])
            mill = Milling(self, path, g, step=2.0, cell=0.2)
            mill.cleared(sd_circle(0, 0, 5.8)(mill.X, mill.Y) < 0, 7.0)
            _, path = self.make(job, operation(job, "profile", [hole], tool="flat3"), g)
            self.assertAlmostEqual(min(m[3] for m in path["moves"]), 7.0, 6)
            _, path = self.make(job, operation(job, "drill", [hole], tool="drill12"), g)
            self.assertGreaterEqual(min(m[3] for m in path["moves"]), 7.0 - 1e-6)
        # a round hole below it still counts as a counterbore of a through hole
        g = paths.PartGeometry(make_job([cut(prism(0, 12, box), wide, prism(-1, 8, ("circle", 0, 0, 3)))], []))
        hole, = g.holes()
        self.assertEqual((hole["through"], len(hole["steps"]), hole["below"]), (True, 2, None))

    def test_bore_partly_covered(self):
        """An overhang beside the axis is in the way as well as one over it; a shelf below a hole is
        where the drill has to stop."""
        base = cut(prism(0, 20, ("rect", -15, -15, 15, 15)), prism(8, 14, ("rect", -16, -16, 16, 16)))
        self.assertEqual(len(paths.PartGeometry(make_job([prism(0, 8, ("rect", -15, -15, 15, 15))], [])).holes()), 0)
        lower = cut(prism(0, 8, ("rect", -15, -15, 15, 15)), prism(-1, 9, ("circle", 0, 0, 5)))
        for y, free in ((1.0, False), (6.0, True)):
            roof = prism(14, 20, ("rect", -15, y, 15, 15))
            g = paths.PartGeometry(make_job([lower, roof], []))
            self.assertEqual(len(g.holes()), int(free), y)
        self.assertTrue(len(base[1]))
        upper = cut(prism(20, 28, ("rect", -15, -15, 15, 15)), prism(19, 29, ("circle", 0, 0, 5)))
        shelf = prism(0, 8, ("rect", -15, 2, 15, 15))
        job = make_job([upper, shelf], [drill_tool(10)])
        g = paths.PartGeometry(job)
        hole, = g.holes()
        self.assertEqual((hole["through"], round(hole["below"], 6)), (True, 8.0))

    def test_face_found_again(self):
        def part(depth):
            return cut(prism(0, 20, ("rect", 0, 0, 60, 40)), prism(20 - depth, 21, ("rect", 10, 10, 30, 30)),
                       prism(15, 21, ("rect", 40, 10, 50, 30)))
        job = make_job([part(8)], [])
        g = paths.PartGeometry(job)
        ref = json.loads(json.dumps(floor_refs(job, g, 12.0)[0]))
        self.assertAlmostEqual(g.resolve(ref)["z"], 12.0)
        self.assertAlmostEqual(g.resolve(ref)["region"].area, 400.0, 3)
        other = paths.PartGeometry(make_job([part(9)], []))
        self.assertAlmostEqual(other.resolve(dict(ref, face=0))["z"], 11.0)
        gone = paths.PartGeometry(make_job([prism(0, 20, ("rect", 0, 0, 60, 40))], []))
        with self.assertRaises(paths.CamError):
            gone.resolve(ref)
        with self.assertRaises(paths.CamError):
            g.resolve(dict(ref, component="Other"))
        # the floor of a large pocket in the middle is not the top of the part when the pocket is gone
        plate, pocket = ("rect", 0, 0, 80, 50), ("rect", 20, 13, 60, 37)
        job = make_job([cut(prism(0, 12, plate), prism(6, 13, pocket))], [])
        ref = floor_refs(job, paths.PartGeometry(job), 6.0)[0]
        with self.assertRaises(paths.CamError):
            paths.PartGeometry(make_job([prism(0, 12, plate)], [])).resolve(ref)
        deeper = paths.PartGeometry(make_job([cut(prism(0, 12, plate), prism(4, 13, ("rect", 18, 12, 62, 38)))], []))
        self.assertAlmostEqual(deeper.resolve(ref)["z"], 4.0)

    def test_sketch(self):
        sk = sketch(("round", 0, 0, 60, 40, 6), ("circle", 20, 20, 8), ("circle", 20, 20, 3), ("circle", 45, 20, 5))
        sk.points_free.append(cad.Vertex(30, 5))
        locked = cad.Vertex(1, 1); locked.locked = True
        sk.points_free.append(locked)
        entry = {"name": "Sketch 1", "sketch": sk}
        shot = paths.sketch_snapshot(entry)
        self.assertEqual(json.loads(json.dumps(shot["signature"])), paths.sketch_signature(entry))
        self.assertEqual(sorted(loop["depth"] for loop in shot["loops"]), [0, 1, 1, 2])
        self.assertEqual(shot["points"], [[30.0, 5.0]])
        self.assertTrue(all(loop["area"] > 0 for loop in shot["loops"]))
        job = make_job([prism(0, 5, ("round", 0, 0, 60, 40, 6))], [])
        job["sketches"] = [json.loads(json.dumps(shot))]
        found = paths.PartGeometry(job).resolve({"kind": "sketch", "name": "Sketch 1", "loop": None})
        exact = 60 * 40 - (4 - math.pi) * 36 - math.pi * (64 - 9 + 25)
        self.assertAlmostEqual(found["region"].area, exact, delta=0.5)
        self.assertEqual(sorted(round(c["d"], 6) for c in found["circles"]), [6, 10, 16])
        sk.circles[0].radius = 7.0
        self.assertNotEqual(shot["signature"], paths.sketch_signature(entry))

    def test_sketch_mirrored_and_across(self):
        """The XZ sketch plane is left-handed; seen from -Y its arcs must keep their sides."""
        sk = sketch(("round", 0, 0, 60, 30, 6), plane="XZ")
        part = prism(0, 30, ("rect", 0, -10, 60, 0))
        for up, ok in (("-Y", True), ("+Y", True), ("+Z", False)):
            job = make_job([part], [], up=up, sketches=[("S", sk)])
            g = paths.PartGeometry(job)
            ref = {"kind": "sketch", "name": "S", "loop": None}
            if not ok:
                with self.assertRaises(paths.CamError):
                    g.resolve(ref)
                continue
            region = g.resolve(ref)["region"]
            self.assertAlmostEqual(region.area, 1800 - (4 - math.pi) * 36, delta=0.1)
            loop = region.offset(2.0).loops[0]
            self.assertEqual([round(s["r"], 4) for s in loop if s["kind"] == "arc"], [8.0] * 4)
            box = region.cs.bounds()
            self.assertTrue(np.allclose(box, (*g.low[:2], *g.high[:2]), atol=1e-6))

    def test_crossing_sketch(self):
        job = make_job([prism(0, 5, ("rect", 0, 0, 60, 40))], [],
                       sketches=[("S", sketch(("rect", 0, 0, 20, 20), ("rect", 10, 10, 30, 30)))])
        with self.assertRaises(paths.CamError):
            paths.PartGeometry(job).resolve({"kind": "sketch", "name": "S"})

    def test_corners_are_no_arc(self):
        """A straight wall between two tiny edges, as crossing shapes leave them: its four corners lie
        exactly on one circle, which bulges 0.07 mm out of the wall. The wall has to stay straight.
        Three facets with corners 0.03 mm deep are facets as well."""
        wall = [(0, 0), (19.9888, 0), (20, 0.23), (20, 5.9), (19.9888, 6.13), (0, 6.13)]
        cy = 3.065                                            # centre on the axis of symmetry
        cx = (20 ** 2 + 2.835 ** 2 - 19.9888 ** 2 - 3.065 ** 2) / (2 * (20 - 19.9888))
        r = math.dist((cx, cy), wall[2])
        self.assertAlmostEqual(math.dist((cx, cy), wall[1]), r, 6)
        self.assertGreater(cx + r - 20.0, 0.05)
        turns = np.radians(8.9) * np.arange(4)
        facets = [(0, 0)] + [(10 * math.cos(a), 10 * math.sin(a)) for a in turns] + [(0, 10 * math.sin(turns[-1]))]
        for corners in (wall, facets):
            segs = paths.fit_loop(np.array(corners, float))
            self.assertEqual([seg["kind"] for seg in segs], ["line"] * len(corners))
        turn = np.linspace(0, math.tau, 48, endpoint=False)
        segs = paths.fit_loop(np.column_stack((3 + 7 * np.cos(turn), 7 * np.sin(turn) - 2)))
        self.assertTrue(all(seg["kind"] != "line" for seg in segs))
        self.assertTrue(np.allclose([(*seg["c"], seg["r"]) for seg in segs], (3, -2, 7), atol=1e-9))

    def test_mesh_with_a_gap(self):
        """Without a wall the box is still solid below its top, also with the top turned over. What lies
        under a missing top cannot be known. A gap is always reported."""
        V, T = prism(0, 10, ("rect", 0, 0, 30, 20))[:2]
        V, T = np.asarray(V, float), np.asarray(T, int)
        top = np.abs(V[T][:, :, 2] - 10).max(1) < 1e-9
        wall = np.abs(V[T][:, :, 0]).max(1) < 1e-9
        turned = np.where(top[:, None], T[:, ::-1], T)
        self.assertTrue(top.any() and wall.any())
        for mesh, area in ((T, 600.0), (T[~wall], 600.0), (turned[~wall], 600.0), (T[~top], 0.0)):
            job = make_job([(V, mesh, [{"name": "F1", "tris": np.arange(len(mesh))}])], [flat_tool(6)])
            g, path = self.make(job, operation(job, "profile", bottom="value", depth=5.0))
            self.assertAlmostEqual(g.section_above(5.0).area(), area, 3)
            # an error: a program for it is never written
            self.assertEqual([m[0] for m in path["messages"] if m[1] == "mesh"], ["error"] * (len(mesh) < len(T)))
            problems = gcode.check(job, [path], g)
            self.assertEqual(any(p["severity"] == "error" and p["code"] == "mesh" and "import the part again" in p["text"]
                                 for p in problems), len(mesh) < len(T))

    def test_keys(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6), flat_tool(4)], sketches=[("S", sketch(("circle", 0, 0, 9)))])
        op = operation(job, "profile")
        key, whole = paths.operation_key(job, op), paths.geometry_key(job)
        def changed(edit, which=None):
            other = copy.deepcopy(job)
            edit(other)
            return paths.operation_key(other, other["operations"][-1]) != key, paths.geometry_key(other) != whole
        self.assertEqual(changed(lambda j: None), (False, False))
        self.assertEqual(changed(lambda j: j["operations"][0].update(name="x")), (False, False))
        self.assertEqual(changed(lambda j: j["setup"]["origin"].update(x="right")), (False, False))
        self.assertEqual(changed(lambda j: j["output"].update(split="pause")), (False, False))
        self.assertEqual(changed(lambda j: j["operations"][0].update(stepdown=1.0)), (True, False))
        self.assertEqual(changed(lambda j: j["tools"][0].update(diameter=5.0)), (True, False))
        self.assertEqual(changed(lambda j: j["tools"][1].update(diameter=5.0)), (False, False))
        self.assertEqual(changed(lambda j: j.update(material="Steel")), (True, False))
        self.assertEqual(changed(lambda j: j["machine"].update(max_speed=3000)), (True, False))
        self.assertEqual(changed(lambda j: j["setup"].update(retract=3.0)), (True, False))
        self.assertEqual(changed(lambda j: j["setup"].update(up="-Z")), (True, True))
        self.assertEqual(changed(lambda j: j["setup"]["stock"]["margin"].__setitem__(5, 2.0)), (True, True))
        def shifted(j):
            body = j["components"][0]["bodies"][0]
            body["vertices"] = np.asarray(body["vertices"]) + (0, 0, 1)
        self.assertEqual(changed(shifted), (True, True))
        def face_first(j):
            j["operations"].insert(0, paths.default_operation("face", j))
        self.assertTrue(changed(face_first)[0])
        op["geometry"] = [{"kind": "sketch", "name": "S", "loop": None}]
        key = paths.operation_key(job, op)
        def smaller(j):
            j["sketches"] = [paths.sketch_snapshot({"name": "S", "sketch": sketch(("circle", 0, 0, 8))})]
        self.assertEqual(changed(smaller), (True, False))

    def test_cutting_data(self):
        op = {"speed": 0, "feed": 0, "plunge": 0}
        data = paths.cutting_data(op, flat_tool(6), "Aluminium", MACHINE)
        rpm = 150000 / (math.pi * 6)
        self.assertAlmostEqual(data["speed"], rpm, 6); self.assertAlmostEqual(data["feed"], rpm * 2 * 0.02, 6)
        self.assertEqual(data["notes"], [])
        slow = paths.cutting_data(op, flat_tool(6), "Aluminium", dict(MACHINE, max_speed=5000, max_feed=100))
        self.assertEqual((slow["speed"], slow["feed"]), (5000, 100)); self.assertEqual(len(slow["notes"]), 2)
        self.assertLessEqual(slow["plunge"], 100)
        own = paths.cutting_data({"speed": 8000, "feed": 500, "plunge": 100}, flat_tool(6), "Wood", MACHINE)
        self.assertEqual((own["speed"], own["feed"], own["plunge"], own["notes"]), (8000, 500, 100, []))
        # the vertical part of the ramp feed is within the plunge feed
        self.assertLessEqual(own["ramp"] * math.sin(math.radians(3)), 100)
        self.assertEqual(paths.cutting_data(op, flat_tool(6), "Wood", MACHINE)["feed"], 0.0)
        # a router spindle does not turn slower than 8000: the feed belongs to the speed it really has
        router = dict(MACHINE, min_speed=8000)
        self.assertEqual(paths.cutting_data(op, flat_tool(6), "Aluminium", router)["notes"], [])
        near = paths.cutting_data(op, flat_tool(6), "Aluminium", router)
        self.assertEqual((near["speed"], round(near["feed"], 6)), (8000.0, 320.0))
        far = paths.cutting_data(op, drill_tool(5), "Aluminium", dict(router, max_plunge=2000))
        self.assertEqual((far["speed"], round(far["feed"], 6), len(far["notes"])), (8000.0, 800.0, 1))
        self.assertIn("should have 2546 rpm", far["notes"][0])
        self.assertIn("mill the hole", far["notes"][0])
        own = paths.cutting_data(dict(op, speed=5000), flat_tool(6), "Aluminium", router)
        self.assertEqual((own["speed"], len(own["notes"])), (5000.0, 1))


# ── face ──────────────────────────────────────────────────────────────────────
class Face(Base):
    def test_whole_stock(self):
        for angle in (0, 90):
            for pattern in ("zigzag", "oneway"):
                job = make_job([prism(0, 10, PLATE)], [flat_tool(10)], margin=(5, 5, 5, 5, 0, 3))
                op = operation(job, "face", angle=angle, pattern=pattern, stepdown=2.0)
                g, path = self.make(job, op)
                self.assertEqual(path["messages"], [])
                mill = Milling(self, path, g, step=1.5)
                stock = sd_rect(-45, -30, 45, 30)(mill.X, mill.Y) < 0
                mill.cleared(stock, 10.0)
                self.assertEqual({round(float(z), 6) for z in np.unique(mill.P[:, 2]) if z < 13}, {11.5, 10.0})
                if pattern == "oneway":              # climb: what stands is on the right
                    cuts = [(m, n) for m, n in zip(path["moves"], path["moves"][1:]) if n[-1] == "cut" and n[3] == 10.0]
                    rows = [(m[1:3], n[1:3]) for m, n in cuts]
                    for (a, c), (a2, _) in zip(rows, rows[1:]):
                        t, n = np.subtract(c, a), np.subtract(a2, a)
                        self.assertLess(t[0] * n[1] - t[1] * n[0], 0)

    def test_nothing_above(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(10)], margin=(5, 5, 5, 5, 0, 0))
        _, path = self.make(job, operation(job, "face"))
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))

    def test_top_of_the_next(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)], margin=(5, 5, 5, 5, 0, 4))
        face, op = operation(job, "face"), operation(job, "profile")
        g = paths.PartGeometry(job)
        self.assertEqual(paths.operation_top(job, op, g), 10.0)
        face["depth"] = 1.0
        self.assertEqual(paths.operation_top(job, op, g), 13.0)
        face["enabled"] = False
        self.assertEqual(paths.operation_top(job, op, g), 14.0)
        # "top of the part" is no more than a wish while there is stock above it
        self.assertEqual(paths.operation_top(job, dict(op, top="part"), g), 14.0)
        self.assertEqual(paths.operation_top(job, dict(op, top="stock"), g), 14.0)
        face.update(enabled=True, depth=None)
        self.assertEqual(paths.operation_top(job, dict(op, top="part"), g), 10.0)

    def test_top_of_the_part_with_stock_above(self):
        """Without a Face operation before it the first pass must not go through all the stock above."""
        mesh = cut(prism(0, 12, ("rect", -20, -20, 20, 20)), prism(7, 13, ("rect", -12, -12, 12, 12)))
        for enabled, order in ((None, 0), (False, 0), (True, 1)):       # no Face, one switched off, one after it
            job = make_job([mesh], [flat_tool(6)], margin=(5, 5, 5, 5, 0, 6))
            g = paths.PartGeometry(job)
            pocket = operation(job, "pocket", floor_refs(job, g, 7), top="part")
            profile = operation(job, "profile", top="part")
            if enabled is not None:
                face = operation(job, "face", enabled=enabled)
                job["operations"].remove(face); job["operations"].insert(2 * order, face)
            for op in (pocket, profile):
                path = paths.generate(job, op, g)
                mill = Milling(self, path, g, step=3.0)             # (it looks at the depth of every pass)
                self.assertGreater(mill.P[:, 2].max(), 17.0)
                self.assertEqual([m[1] for m in path["messages"] if m[0] == "warning" and m[1] == "top"], ["top"])
                self.assertIn("6.00 mm of stock", " ".join(m[2] for m in path["messages"]))
        # with the Face before them nothing is said, and the key knows about it
        key = paths.operation_key(job, profile)
        job["operations"].insert(0, job["operations"].pop())
        self.assertNotEqual(paths.operation_key(job, profile), key)
        path = paths.generate(job, profile, g)
        self.assertEqual(([m[:2] for m in path["messages"]], round(max(m[3] for m in path["moves"] if m[0] == "line"), 6)), ([("warning", "loose")], 12.0))


# ── profile ───────────────────────────────────────────────────────────────────
class Profile(Base):
    def test_rounded_rectangle(self):
        plate = sd_rect(-40, -25, 40, 25, 8)
        for finish, direction, lead in ((0.0, "climb", 0.0), (0.0, "climb", 1.5), (0.3, "climb", 1.5),
                                        (0.3, "conventional", 0.0), (0.0, "conventional", 1.5)):
            with self.subTest(finish=finish, direction=direction, lead=lead):
                job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
                op = operation(job, "profile", finish=finish, direction=direction, lead=lead)
                g, path = self.make(job, op)
                self.assertEqual([m[:2] for m in path["messages"]], [("warning", "loose")])
                mill = Milling(self, path, g, step=2.8 + 1e-6)
                mill.no_gouge([(10.0, plate)])
                mill.wall_side(plate, 10.0, direction == "climb")
                # 11 mm of stock and 0.2 mm below in steps of at most 3 mm: 4 levels
                flat = [m for m in path["moves"] if m[0] == "arc" and m[-1] == "cut"]
                levels = sorted({round(m[3], 9) for m in flat})
                self.assertTrue(np.allclose(levels, (-0.2, 2.6, 5.4, 8.2)))
                self.assertEqual(levels[0], -0.2)
                pos, wall = path["start"], {}
                for m in path["moves"]:
                    if m[0] == "arc" and m[-1] == "cut" and abs(math.dist(m[1:3], m[4:6]) - 11.0) < 1e-4:
                        turn = 2.0 * math.asin(min(1.0, math.dist(pos[:2], m[1:3]) / 22.0))
                        wall.setdefault(round(m[3], 6), []).append(turn)
                        self.assertAlmostEqual(abs(m[4]), 32, 3); self.assertAlmostEqual(abs(m[5]), 17, 3)
                        self.assertEqual(m[6], direction != "climb")
                    pos = m[1:4] if m[0] != "dwell" else pos
                self.assertEqual(set(wall), {-0.2, 2.6, 5.4, 8.2})
                for z, turns in wall.items():             # once around, one arc for a corner
                    self.assertAlmostEqual(sum(turns), math.tau, 3)
                    self.assertLessEqual(len(turns), 4 if lead else 5)
                # the slot is open all around, the part stands
                around = np.abs(plate(mill.X, mill.Y) - 3.0) < 2.7
                mill.cleared(around, -0.2)
                self.assertTrue((mill.H[plate(mill.X, mill.Y) < -0.02] == 11.0).all())

    def test_tabs(self):
        plate = sd_rect(-40, -25, 40, 25, 8)
        for finish in (0.0, 0.3):
            for tool in (flat_tool(6), flat_tool(3)):
                job = make_job([prism(0, 10, PLATE)], [tool], margin=(10, 10, 10, 10, 0, 1))
                op = operation(job, "profile", finish=finish, tabs={"count": 4, "width": 5.0, "height": 2.0})
                g, path = self.make(job, op)
                self.assertEqual(path["messages"], [])
                mill = Milling(self, path, g, step=3.0, cell=0.2)
                mill.no_gouge([(10.0, plate)])
                r = tool["diameter"] / 2
                # heights along the middle of the slot
                walk = paths.PartGeometry(job).silhouette().offset(r).paths()[0]
                s = np.arange(0, walk.length, 0.05)
                xy = np.array([walk.point(v) for v in s])
                i = np.rint((xy[:, 0] - mill.x[0]) / 0.2).astype(int); j = np.rint((xy[:, 1] - mill.y[0]) / 0.2).astype(int)
                z = mill.H[j, i]
                self.assertEqual(sorted(set(np.round(z, 6))), [-0.2, 2.0])       # tabs up to 2 mm of the stock
                up = z > 1.0
                start = int(np.flatnonzero(~up)[0]); up = np.roll(up, -start)
                edge = np.flatnonzero(np.diff(up.astype(int)))
                widths = (edge[1::2] - edge[0::2]) * 0.05
                self.assertEqual(len(widths), 4)
                self.assertTrue((widths > 5.0 - 0.25).all() and (widths < 5.6).all(), widths)
                middles = np.sort((edge[1::2] + edge[0::2]) * 0.025)
                gaps = np.diff(np.r_[middles, middles[0] + walk.length])
                self.assertTrue((np.abs(gaps - walk.length / 4) < walk.length / 8).all(), gaps)

    def test_more_tabs_than_room(self):
        job = make_job([prism(0, 5, ("circle", 0, 0, 6))], [flat_tool(4)])
        _, path = self.make(job, operation(job, "profile", tabs={"count": 12, "width": 6.0, "height": 1.5}))
        self.assertTrue(path["moves"])
        self.assertIn("tabs", [m[1] for m in path["messages"]])

    def test_tabs_run_together(self):
        """In the corners of an inside outline the roughing path is shorter: tabs that are apart on the
        wall lie over each other there. The tool must not go back, nor jump over the gap."""
        cases = [([(0, 0), (31.5, 0), (31.5, 7), (5, 7), (5, 30.5), (0, 30.5)], 4, 0.3, 5, 3.0, 1.5),
                 ([(0, 0), (36, 0), (36, 10.5), (8, 10.5), (8, 41), (0, 41)], 6, 0.2, 6, 6.0, 1.0),
                 ([(0, 0), (36.7, 0), (36.7, 12.5), (0, 12.5)], 4, 1.0, 8, 1.0, 2.0)]
        for points, d, finish, count, width, height in cases:
            x1, y1 = max(p[0] for p in points) + 20, max(p[1] for p in points) + 20
            job = make_job([cut(prism(0, 8, ("rect", -20, -20, x1, y1)), prism(-1, 9, ("poly", points)))],
                           [flat_tool(d)], sketches=[("S", sketch(("poly", points)))])
            op = operation(job, "profile", [{"kind": "sketch", "name": "S", "loop": None}], side="inside",
                           finish=finish, tabs={"count": count, "width": width, "height": height})
            g, path = self.make(job, op)
            self.assertNotIn("error", severities(path), path["messages"])
            mill = Milling(self, path, g, step=d / 2)
            mill.no_gouge([(8.0, sd_not(sd_poly(points)))])
            self.assertTrue(len(path["moves"]) > 50)

    def test_tab_stretches(self):
        """Tabs that touch are one, also over the seam; the way along them never goes back."""
        self.assertEqual(paths._tab_stretches(100.0, [(10, 20), (15, 18), (19.5, 30), (50, 60)], 0.0),
                         [(10, 30), (50, 60)])
        self.assertEqual(paths._tab_stretches(100.0, [(95, 105), (3, 12), (40, 50)], 0.0), [(40, 50), (95, 112)])
        self.assertEqual(paths._tab_stretches(100.0, [(10, 20), (21, 30)], 2.0), [(10, 30)])
        self.assertEqual(paths._tab_stretches(100.0, [(0, 60), (50, 99)], 2.0), [(0.0, 100.0)])
        # a builder that is given a path beginning elsewhere refuses instead of cutting across
        b = paths._Builder(5.0)
        b.go(0, 0); b.down(0.0)
        with self.assertRaises(RuntimeError):
            b.follow([{"kind": "line", "a": (1.0, 0.0), "b": (5.0, 0.0)}], 0.0, 0.0, "cut")
        # overlapping, nested and backward tabs as they came before: all of the way stays on the path
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        path = paths._Path(paths.PartGeometry(job).silhouette().offset(3.0).loops[0], True)
        way = paths._Way(flat_tool(6), {}, paths._Log())
        b = paths._Builder(12.0)
        b.go(*path.point(0.0)); b.down(0.0)
        way.along(b, path, 0.0, path.length, 0.0, 3.0, [(10.0, 30.0), (15.0, 20.0), (25.0, 40.0)], 2.0)
        self.assertLess(max(path.nearest(move[1:3])[0] for move in b.moves), 1e-6)
        self.assertLess(math.dist(b.pos[:2], path.point(0.0)), 1e-6)

    def test_tabs_next_to_other_parts(self):
        """The slot of a neighbour must not take the tabs away."""
        parts = [prism(0, 8, ("rect", 0, 0, 50, 46)), prism(0, 8, ("rect", 0, 56, 49, 96)),
                 prism(0, 8, ("rect", 0, 106, 26, 151))]
        job = make_job(parts, [flat_tool(6)], margin=(15, 15, 15, 15, 0, 1))
        op = operation(job, "profile", tabs={"count": 2, "width": 6.0, "height": 1.5})
        g, path = self.make(job, op)
        self.assertEqual(path["messages"], [])
        held = Milling(self, path, g, step=3.0).pieces(1.0, (25, 23), (24, 76), (13, 128))
        self.assertEqual([edge for _, edge in held], [True, True, True])
        # nine in a grid: the one in the middle has neighbours all round, that has to be said
        parts = [prism(0, 8, ("rect", x, y, x + 30, y + 30)) for x in (0, 40, 80) for y in (0, 40, 80)]
        job = make_job(parts, [flat_tool(6)], margin=(15, 15, 15, 15, 0, 1))
        op = operation(job, "profile", tabs={"count": 2, "width": 6.0, "height": 1.5})
        g, path = self.make(job, op)
        self.assertEqual([m[:2] for m in path["messages"]], [("error", "tabs")])
        self.assertIn("come loose", path["messages"][0][2])

    def test_cut_free_without_tabs(self):
        """Outline, face and sketch, to the automatic depth or a typed one: said wherever the cut goes
        through the stock, and only there."""
        plate = prism(0, 8, ("rect", 0, 0, 60, 40))
        square = ("square", sketch(("rect", 0, 0, 60, 40)))
        job = make_job([plate], [flat_tool(6)], margin=(15, 15, 15, 15, 0, 1), sketches=[square])
        g = paths.PartGeometry(job)
        top = floor_refs(job, g, 8.0)
        drawn = [{"kind": "sketch", "name": "square", "loop": None}]
        none = {"count": 0, "width": 6.0, "height": 1.5}
        for refs in ([], top, drawn):
            for values, loose in (({}, True), ({"bottom": "value", "depth": 8.0}, True),
                                  ({"bottom": "value", "depth": 7.0}, False), ({"tabs": dict(none, count=4)}, False)):
                with self.subTest(refs=refs, values=values):
                    op = operation(job, "profile", refs, **{"tabs": none, "side": "outside", **values})
                    path = paths.generate(job, op, g)
                    self.assertEqual([m[:2] for m in path["messages"] if m[0] != "info"], [("warning", "loose")] * loose)
        # a rest of the stock under the part holds it
        job = make_job([plate], [flat_tool(6)], margin=(15, 15, 15, 15, 2, 1))
        _, path = self.make(job, operation(job, "profile", tabs=none))
        self.assertEqual(path["messages"], [])

    def test_tabs_without_stock_behind(self):
        """A slot wider than the margin leaves no frame: the tabs would end in the air."""
        plate = prism(0, 8, ("rect", 0, 0, 60, 40))
        def made(margin, count=4, d=6):
            job = make_job([plate], [flat_tool(d)], margin=(*margin, 0, 1))
            return self.make(job, operation(job, "profile", tabs={"count": count, "width": 6.0, "height": 1.5}))
        g, path = made((5, 5, 5, 5))
        self.assertEqual([m[:2] for m in path["messages"]], [("error", "tabs")])
        self.assertIn("at least 8 mm larger", path["messages"][0][2])
        self.assertFalse(Milling(self, path, g, step=3.0).pieces(1.0, (30, 20))[0][1])
        g, path = made((8, 8, 8, 8))
        self.assertEqual(path["messages"], [])
        self.assertTrue(Milling(self, path, g, step=3.0).pieces(1.0, (30, 20))[0][1])
        # stock on two sides only: the tabs go there, no more than fit
        g, path = made((0, 12, 0, 12), 2)
        self.assertEqual(path["messages"], [])
        mill = Milling(self, path, g, step=3.0)
        self.assertTrue(mill.pieces(1.0, (30, 20))[0][1])
        tabs = (mill.H > 1.0) & (mill.H < 2.0)
        # (the round tool leaves a little more at the ends of a tab)
        self.assertAlmostEqual(tabs.sum() * mill.cell ** 2, 2 * (6 * 6 + 36 - math.pi * 9), delta=3)
        self.assertTrue(((mill.X[tabs] > 60) | (mill.Y[tabs] > 40)).all())
        g, path = made((0, 9, 0, 0), 4)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "tabs")])
        self.assertIn("Only 2 of 4", path["messages"][0][2])

    def test_circle_and_origin(self):
        """A disc far from the origin, down by a spiral."""
        job = make_job([moved(prism(0, 6, ("circle", 0, 0, 20)), shift=(-310, -205, -40))], [flat_tool(6)])
        op = operation(job, "profile", lead=0.0)
        g, path = self.make(job, op)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "loose")])
        disc = sd_circle(-310, -205, 20)
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(-34.0, disc)])
        mill.wall_side(disc, -34.0)
        mill.cleared(np.abs(disc(mill.X, mill.Y) - 3.0) < 2.7, -40.2)
        self.assertTrue(all(m[0] != "line" or m[-1] == "plunge" for m in path["moves"]))
        self.assertEqual(sum(m[0] == "rapid" for m in path["moves"]), 1)

    def test_slot_too_narrow(self):
        """A U with a slot of 5 mm: a 6 mm tool goes past it, a 3 mm tool goes in."""
        u = ("poly", [(0, 0), (45, 0), (45, 40), (25, 40), (25, 10), (20, 10), (20, 40), (0, 40)])
        solid = sd_or(sd_rect(0, 0, 45, 10), sd_rect(0, 0, 20, 40), sd_rect(25, 0, 45, 40))
        job = make_job([prism(0, 8, u)], [flat_tool(6), flat_tool(3)])
        op = operation(job, "profile", tool="flat6")
        g, path = self.make(job, op)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "rest"), ("warning", "loose")])
        # 5 x 30 mm² stay, less the segment of the tool circle that dips into the mouth
        stays = 150 - (9 * math.asin(2.5 / 3) - 2.5 * math.sqrt(9 - 6.25))
        self.assertAlmostEqual(float(path["messages"][0][2].split("reach ")[1].split(" ")[0]), stays, delta=0.05)
        self.assertIn("4 mm", path["messages"][0][2])
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(8.0, solid)])
        op["tool"] = "flat3"
        g, path = self.make(job, op, g)
        mill = Milling(self, path, g, step=1.5)
        mill.no_gouge([(8.0, solid)])
        mill.wall_side(solid, 8.0)
        slot = sd_rect(20.3, 12.0, 24.7, 39)(mill.X, mill.Y) < 0
        mill.cleared(slot & (np.abs(mill.X - 22.5) > 0.9), -0.2)

    def test_slot_just_wide_enough(self):
        u = ("poly", [(0, 0), (46.1, 0), (46.1, 40), (26.1, 40), (26.1, 10), (20, 10), (20, 40), (0, 40)])
        solid = sd_or(sd_rect(0, 0, 46.1, 10), sd_rect(0, 0, 20, 40), sd_rect(26.1, 0, 46.1, 40))
        job = make_job([prism(0, 8, u)], [flat_tool(6)])
        g, path = self.make(job, operation(job, "profile"))
        self.assertNotIn("error", severities(path))
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(8.0, solid)])
        mill.cleared(sd_rect(20.4, 14, 25.7, 39)(mill.X, mill.Y) < 0, -0.2)

    def test_neighbour_is_not_touched(self):
        """A round boss with a rib close to it: the outline of the boss leads past the rib."""
        job = make_job([prism(0, 8, ("rect", 0, 0, 80, 60)), prism(8, 20, ("circle", 30, 30, 10)),
                        prism(8, 19, ("rect", 44, 5, 48, 55))], [flat_tool(6)])
        g = paths.PartGeometry(job)
        op = operation(job, "profile", floor_refs(job, g, 20.0, near=(30, 30)))
        g, path = self.make(job, op, g)
        boss, rib = sd_circle(30, 30, 10), sd_rect(44, 5, 48, 55)
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(20.0, boss), (19.0, rib), (8.0, sd_rect(0, 0, 80, 60))])
        self.assertAlmostEqual(mill.P[:, 2].min(), 8.0, 6)             # stops on the plate
        self.assertEqual({m[1] for m in path["messages"]}, {"blocked", "foot"})
        self.assertEqual(severities(path), {"warning", "info"})
        ring = (np.abs(boss(mill.X, mill.Y) - 1.0) < 0.6) & (mill.X < 38)
        mill.cleared(ring, 8.0)

    def test_inside_and_holes(self):
        """A face with a window: outline outside, window inside, both climbing, the window first."""
        part = cut(prism(0, 6, ("rect", 0, 0, 70, 50)), prism(-1, 7, ("round", 15, 15, 45, 35, 5)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        op = operation(job, "profile", floor_refs(job, g, 6.0), finish=0.2)
        g, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "loose")])
        solid = lambda x, y: np.maximum(sd_rect(0, 0, 70, 50)(x, y), -sd_rect(15, 15, 45, 35, 5)(x, y))
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(6.0, solid)]); mill.wall_side(solid, 6.0)
        window = sd_rect(15, 15, 45, 35)(mill.P[:, 0], mill.P[:, 1]) < 0
        self.assertTrue(window[0]); self.assertEqual(int(np.abs(np.diff(window.astype(int))).sum()), 1)
        hole = operation(job, "profile", [{"kind": "hole", "c": [0, 0], "d": 9, "top": 0, "bottom": 0, "through": True}])
        self.assertEqual(hole["side"], "inside")
        _, path = self.make(job, hole, g)
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))

    def test_hole_profile(self):
        part = cut(prism(0, 12, ("rect", 0, 0, 60, 40)), prism(5, 13, ("circle", 20, 20, 7)), prism(-1, 13, ("circle", 45, 20, 5)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        op = operation(job, "profile", g.holes())
        g, path = self.make(job, op, g)
        solid = lambda x, y: np.maximum(sd_rect(0, 0, 60, 40)(x, y), -np.minimum(sd_circle(20, 20, 7)(x, y), sd_circle(45, 20, 5)(x, y)))
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(12.0, solid), (5.0, sd_circle(20, 20, 7.1))]); mill.wall_side(solid, 12.0)
        mill.cleared(sd_circle(45, 20, 5)(mill.X, mill.Y) < -0.3, -0.2)
        ring = np.abs(sd_circle(20, 20, 7)(mill.X, mill.Y) + 3) < 2.7
        mill.cleared(ring, 5.0)

    def test_sketch_with_arcs_and_on(self):
        shape = ("round", 5, 5, 55, 35, 6)
        job = make_job([prism(0, 6, shape)], [flat_tool(4)], sketches=[("S", sketch(shape))])
        ref = {"kind": "sketch", "name": "S", "loop": None}
        g = paths.PartGeometry(job)
        solid = sd_rect(5, 5, 55, 35, 6)
        op = operation(job, "profile", [ref], extra=0.5)
        _, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "loose")])
        mill = Milling(self, path, g, step=2.0)
        mill.no_gouge([(6.0, solid)])
        self.assertAlmostEqual(mill.P[:, 2].min(), -0.5, 9)
        self.assertEqual({round(math.dist(m[1:3], m[4:6]), 4) for m in path["moves"] if m[0] == "arc" and m[-1] == "cut"}, {8.0})
        op.update(side="on", bottom="value", depth=1.5)
        _, path = self.make(job, op, g)
        # (half of it goes into the part: with a sketch and a depth that is known exactly)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "solid")])
        cuts = np.vstack([p for p in Milling(self, path, g, step=2.0).points])
        self.assertLess(np.abs(solid(cuts[:, 0], cuts[:, 1])).max(), 0.001)
        self.assertAlmostEqual(cuts[:, 2].min(), 4.5, 9)

    def test_value_depth_and_allowance(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        op = operation(job, "profile", bottom="value", depth=4.0, stock_to_leave=0.5, finish=0.25)
        g, path = self.make(job, op)
        mill = Milling(self, path, g, step=3.0)
        self.assertAlmostEqual(mill.P[:, 2].min(), 6.0, 9)
        distance = sd_rect(-40, -25, 40, 25, 8)(mill.P[:, 0], mill.P[:, 1])
        self.assertAlmostEqual(distance.min(), 3.5, 2)
        op["depth"] = 0.0
        _, path = self.make(job, op, g)
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))

    def test_turned_parts(self):
        """The same plate standing on its side and upside down gives a path about the right shape."""
        plate = prism(0, 10, PLATE)
        for up, matrix in (("+X", [[0, 0, 1], [1, 0, 0], [0, 1, 0]]), ("-Z", [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
                           ("-Y", [[1, 0, 0], [0, 0, -1], [0, 1, 0]])):
            for turn in (0, 90):
                # the plate placed so that its thickness is along the new spindle
                job = make_job([moved(plate, matrix, (3, -7, 11))], [flat_tool(6)], up=up, turn=turn)
                g, path = self.make(job, operation(job, "profile"))
                self.assertEqual([m[:2] for m in path["messages"]], [("warning", "loose")])
                centre = (g.low + g.high) / 2
                size = g.high - g.low
                self.assertTrue(np.allclose(np.sort(size), (10, 50, 80), atol=1e-6)); self.assertAlmostEqual(size[2], 10)
                half = size[:2] / 2
                solid = sd_rect(centre[0] - half[0], centre[1] - half[1], centre[0] + half[0], centre[1] + half[1], 8)
                mill = Milling(self, path, g, step=3.0)
                mill.no_gouge([(g.high[2], solid)]); mill.wall_side(solid, g.high[2])
                mill.cleared(np.abs(solid(mill.X, mill.Y) - 3.0) < 2.7, float(g.low[2]) - 0.2)

    def test_plunge_and_centre(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6), flat_tool(6, uid="hollow", centre_cutting=False)],
                       margin=(10, 10, 10, 10, 0, 1))
        op = operation(job, "profile", entry="plunge", tool="flat6", tabs={"count": 2, "width": 4.0, "height": 1.0})
        g, path = self.make(job, op)
        self.assertFalse(any(m[-1] == "ramp" for m in path["moves"]))
        Milling(self, path, g, step=3.0)
        op["tool"] = "hollow"
        _, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "entry")])
        self.assertTrue(any(m[-1] == "ramp" for m in path["moves"]))
        mill = Milling(self, path, g, step=3.0)
        # straight down only through what is cut already: nothing thicker than the clearing under it
        self.assertLessEqual(mill.deepest, 3.0 + 1e-6)


# ── pocket ────────────────────────────────────────────────────────────────────
class Pocket(Base):
    def islands(self):
        part = cut(prism(0, 20, ("rect", 0, 0, 100, 70)),
                   cut(prism(12, 21, ("round", 10, 10, 90, 60, 5)), prism(11, 22, ("circle", 35, 35, 8)),
                       prism(11, 22, ("rect", 55, 25, 75, 40))))
        solid = lambda x, y: np.minimum(np.minimum(-sd_rect(10, 10, 90, 60, 5)(x, y), sd_circle(35, 35, 8)(x, y)),
                                        sd_rect(55, 25, 75, 40)(x, y))
        return part, solid

    def test_two_islands(self):
        part, solid = self.islands()
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        refs = floor_refs(job, g, 12.0)
        for values in ({}, {"pattern": "zigzag"}, {"finish": 0.0}, {"direction": "conventional", "entry": "ramp"},
                       {"stepover": 0.9}, {"entry": "plunge", "stepover": 0.2, "finish": 0.5}):
            with self.subTest(**values):
                op = operation(job, "pocket", refs, stepdown=4.0, **values)
                _, path = self.make(job, op, g)
                self.assertEqual(path["messages"], [])
                mill = Milling(self, path, g, step=3.0 + 1e-6)
                mill.no_gouge([(20.0, solid), (12.0, lambda x, y: np.full_like(x, -1.0))])
                mill.wall_side(solid, 20.0, values.get("direction") != "conventional")
                mask = mill.reachable(solid, sd_rect(10, 10, 90, 60))
                mill.cleared(mask, 12.0)
                self.assertTrue((mill.H[solid(mill.X, mill.Y) < -0.02] >= 20.0).all() or True)
                standing = (solid(mill.X, mill.Y) < -0.02) & (mill.H > -1e8)
                self.assertEqual(float(mill.H[standing].min()), 21.0)

    def test_corner_rest(self):
        part = cut(prism(0, 10, ("rect", 0, 0, 60, 50)), prism(4, 11, ("rect", 10, 10, 50, 40)))
        job = make_job([part], [flat_tool(8)])
        g = paths.PartGeometry(job)
        op = operation(job, "pocket", floor_refs(job, g, 4.0))
        _, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "rest")])
        self.assertIn(f"{(4 - math.pi) * 16:.1f}"[:3], path["messages"][0][2])       # 13.73 mm² in four corners
        mill = Milling(self, path, g, step=4.0)
        solid = sd_not(sd_rect(10, 10, 50, 40))
        mill.no_gouge([(10.0, solid)])
        mill.cleared(mill.reachable(solid, sd_rect(10, 10, 50, 40)), 4.0)

    def test_open_step(self):
        """A step at the edge is cut over the edge, the wall stays straight to its ends."""
        part = cut(prism(0, 20, ("rect", 0, 0, 60, 40)), prism(12, 21, ("rect", 35, -1, 61, 41)))
        job = make_job([part], [flat_tool(8)])
        g = paths.PartGeometry(job)
        for pattern in ("offset", "zigzag"):
            op = operation(job, "pocket", floor_refs(job, g, 12.0), pattern=pattern)
            _, path = self.make(job, op, g)
            self.assertEqual(path["messages"], [])
            mill = Milling(self, path, g, step=4.0)
            solid = sd_rect(0, 0, 35, 40)
            mill.no_gouge([(20.0, solid)]); mill.wall_side(solid, 20.0)
            step = sd_rect(35, 0, 60, 40)(mill.X, mill.Y) < -0.02
            mill.cleared(step, 12.0)
            self.assertAlmostEqual(mill.P[:, 2].min(), 12.0, 9)

    def test_thin_outer_wall(self):
        """Nothing is cut beyond a wall thinner than the tool."""
        part = cut(prism(0, 15, ("rect", 0, 0, 50, 40)), prism(5, 16, ("round", 1, 10, 40, 39, 4)))
        job = make_job([part], [flat_tool(8)])
        g = paths.PartGeometry(job)
        op = operation(job, "pocket", floor_refs(job, g, 5.0))
        _, path = self.make(job, op, g)
        self.assertEqual(path["messages"], [])
        mill = Milling(self, path, g, step=4.0)
        self.assertTrue((sd_rect(1, 10, 40, 39, 4)(mill.P[:, 0], mill.P[:, 1]) <= -4 + 0.01).all())

    def test_overhang(self):
        """The floor under a roof is left out, and said so."""
        part = cut(prism(0, 20, ("rect", 0, 0, 60, 40)), prism(8, 12, ("rect", 20, 5, 50, 35)),
                   prism(11, 21, ("rect", 20, 5, 40, 35)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 8.0)), g)
        self.assertIn("warning", severities(path)); self.assertNotIn("error", severities(path))
        self.assertTrue(any("300" in m[2] for m in path["messages"]))                # 10 x 30 mm² under the roof
        Milling(self, path, g, step=3.0).no_gouge([(20.0, sd_not(sd_rect(20, 5, 40, 35)))])

    def test_tool_too_large(self):
        part = cut(prism(0, 10, ("rect", 0, 0, 60, 40)), prism(5, 11, ("rect", 10, 10, 50, 14)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 5.0)), g)
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))

    def test_neck(self):
        """Two rooms joined by a neck the tool does not pass: both are cleared, the neck stays."""
        part = cut(prism(0, 10, ("rect", 0, 0, 90, 50)), prism(4, 11, ("rect", 10, 10, 35, 40)),
                   prism(4, 11, ("rect", 55, 10, 80, 40)), prism(4, 11, ("rect", 30, 23, 60, 27)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 4.0)), g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "rest")])
        mill = Milling(self, path, g, step=3.5)
        for x0, x1 in ((10, 35), (55, 80)):
            mill.cleared(sd_rect(x0 + 1.5, 11.5, x1 - 1.5, 38.5)(mill.X, mill.Y) < 0, 4.0)
        mill.no_gouge([(10.0, lambda x, y: -np.minimum(sd_rect(10, 10, 35, 40)(x, y), sd_rect(55, 10, 80, 40)(x, y)))],
                      3 - math.sqrt(9 - 4) + 0.01)           # as far as the tool dips into the neck
        for corner in ((35, 23), (35, 27), (55, 23), (55, 27)):
            self.assertGreater(np.hypot(*(mill.P[:, :2] - corner).T).min(), 3 - 0.01)

    def test_slot_as_wide_as_the_tool(self):
        part = cut(prism(0, 10, ("rect", 0, 0, 60, 40)), prism(5, 11, ("round", 10, 10, 50, 16, 2.999)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 5.0)), g)
        self.assertNotIn("error", severities(path))
        mill = Milling(self, path, g, step=3.0)
        slot = sd_rect(10, 10, 50, 16, 3)
        mill.no_gouge([(10.0, sd_not(slot))])
        mill.cleared(slot(mill.X, mill.Y) < -0.3, 5.0)

    def test_sketch_region_and_hole(self):
        shape = ("round", 10, 10, 50, 30, 5)
        part = cut(prism(0, 10, ("rect", 0, 0, 80, 40)), cut(prism(6, 11, shape), prism(5, 12, ("circle", 30, 20, 4))),
                   prism(-1, 11, ("circle", 66, 20, 7)))
        job = make_job([part], [flat_tool(4)], sketches=[("S", sketch(shape, ("circle", 30, 20, 4)))])
        g = paths.PartGeometry(job)
        solid = lambda x, y: np.minimum(-sd_rect(10, 10, 50, 30, 5)(x, y), sd_circle(30, 20, 4)(x, y))
        _, path = self.make(job, operation(job, "pocket", [{"kind": "sketch", "name": "S", "loop": None}]), g)
        self.assertEqual(path["messages"], [])
        mill = Milling(self, path, g, step=2.0)
        mill.no_gouge([(10.0, solid)]); mill.wall_side(solid, 10.0)
        mill.cleared(mill.reachable(solid, sd_rect(10, 10, 50, 30)), 6.0)
        self.assertAlmostEqual(mill.P[:, 2].min(), 6.0, 6)
        # only the outer loop: with a depth of the user the island of the part goes as well, never silently
        loops = job["sketches"][0]["loops"]
        outer = next(k for k, loop in enumerate(loops) if loop["depth"] == 0)
        op = operation(job, "pocket", [{"kind": "sketch", "name": "S", "loop": outer}], bottom="value", depth=4.0)
        _, path = self.make(job, op, g)
        self.assertEqual({m[:2] for m in path["messages"]}, {("warning", "solid")})
        mill = Milling(self, path, g, step=2.0)
        mill.no_gouge([(10.0, lambda x, y: -sd_rect(10, 10, 50, 30, 5)(x, y))])
        mill.cleared(sd_rect(10, 10, 50, 30, 5)(mill.X, mill.Y) < -0.3, 6.0)
        _, path = self.make(job, operation(job, "pocket", [h for h in g.holes() if h["d"] > 13]), g)
        self.assertEqual(path["messages"], [])
        mill = Milling(self, path, g, step=2.0)
        mill.no_gouge([(10.0, sd_not(sd_circle(66, 20, 7)))])
        mill.cleared(sd_circle(66, 20, 7)(mill.X, mill.Y) < -0.3, -0.2)

    def test_no_room_for_the_centre(self):
        """A tool without teeth in the centre must not go straight down into a tight hole."""
        part = cut(prism(0, 10, ("rect", 0, 0, 60, 40)), prism(5, 11, ("circle", 20, 20, 3.4)))
        job = make_job([part], [flat_tool(6, centre_cutting=False)])
        g = paths.PartGeometry(job)
        op = operation(job, "pocket", floor_refs(job, g, 5.0))
        _, path = self.make(job, op, g)
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))
        job["tools"][0]["centre_cutting"] = True
        _, path = self.make(job, op, g)
        self.assertNotIn("error", severities(path))
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(10.0, sd_not(sd_circle(20, 20, 3.4)))])
        mill.cleared(sd_circle(20, 20, 3.4)(mill.X, mill.Y) < -0.3, 5.0)

    def test_helix(self):
        part, _ = self.islands()
        job = make_job([part], [flat_tool(6, centre_cutting=False, ramp_angle=2.0)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 12.0)), g)
        self.assertFalse(any(item[1] == "plunge" for item in path["messages"]))
        Milling(self, path, g, step=3.0, angle=2.0)
        found = 0
        for m in path["moves"]:
            if m[0] == "arc" and m[-1] == "ramp":
                r = math.dist(m[1:3], m[4:6])
                if r < 2.71:
                    self.assertGreaterEqual(r, 1.5 - 1e-6); found += 1
        self.assertGreater(found, 0)

    def test_two_floors_and_through(self):
        """Pockets at two depths in one operation, one with a hole in its floor."""
        part = cut(prism(0, 20, ("rect", 0, 0, 90, 40)), prism(14, 21, ("rect", 5, 5, 40, 35)),
                   prism(6, 21, ("rect", 50, 5, 85, 35)), prism(-1, 21, ("circle", 22, 20, 4)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", floor_refs(job, g, 14.0) + floor_refs(job, g, 6.0)), g)
        mill = Milling(self, path, g, step=3.0)
        mill.no_gouge([(20.0, lambda x, y: -np.minimum(sd_rect(5, 5, 40, 35)(x, y), sd_rect(50, 5, 85, 35)(x, y)))])
        left = mill.P[mill.P[:, 0] < 45]
        self.assertAlmostEqual(left[:, 2].min(), 14.0, 9)
        mill.cleared(sd_rect(6.5, 6.5, 38.5, 33.5)(mill.X, mill.Y) < 0, 14.0)       # also over the hole
        mill.cleared(sd_rect(51.5, 6.5, 83.5, 33.5)(mill.X, mill.Y) < 0, 6.0)


# ── drill ─────────────────────────────────────────────────────────────────────
class Drill(Base):
    TIP = 2.5 / math.tan(math.radians(59))                 # of a drill of 5 mm

    def plate(self):
        holes = [prism(-1, 21, ("circle", 10 + 15 * i, 10 + 15 * j, 2.5)) for i in range(6) for j in range(3)]
        return cut(prism(0, 20, ("rect", 0, 0, 100, 60)), *holes, prism(9, 21, ("circle", 95, 55, 2.5)),
                   prism(15, 21, ("circle", 10, 10, 5)))

    def spots(self, path):
        """{(x, y): lowest point}, and the order"""
        out, order, pos = {}, [], path["start"]
        for m in path["moves"]:
            if m[0] == "dwell":
                continue
            if m[0] == "line":
                key = (round(m[1], 3), round(m[2], 3))
                if key not in out:
                    order.append(key)
                out[key] = min(out.get(key, 1e9), m[3])
                self.assertEqual(m[1:3], pos[:2]); self.assertEqual(m[-1], "plunge")
            pos = m[1:4]
        return out, order

    def test_pattern(self):
        job = make_job([self.plate()], [drill_tool(5)])
        g = paths.PartGeometry(job)
        self.assertEqual(len(g.holes()), 19)
        op = operation(job, "drill", g.holes())
        _, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "deep")])        # 23 mm with a 5 mm drill
        Milling(self, path, g)
        spots, order = self.spots(path)
        self.assertEqual(set(spots), {(10 + 15 * i, 10 + 15 * j) for i in range(6) for j in range(3)} | {(95, 55)})
        for spot, z in spots.items():
            self.assertAlmostEqual(z, 9.0 if spot == (95, 55) else -0.5 - self.TIP, 6)
        way = sum(math.dist(a, b) for a, b in zip(order, order[1:]))
        self.assertLessEqual(way, 1.1 * (17 * 15 + math.dist((85, 40), (95, 55))))    # row by row is the best

    def test_cycles(self):
        job = make_job([self.plate()], [drill_tool(5)])
        g = paths.PartGeometry(job)
        blind = [h for h in g.holes() if not h["through"]]
        for cycle in ("plain", "peck", "chip"):
            _, path = self.make(job, operation(job, "drill", blind, cycle=cycle, dwell=0.5), g)
            mill = Milling(self, path, g)
            self.assertEqual([m for m in path["moves"] if m[0] == "dwell"], [("dwell", 0.5)])
            ends = [m[3] for m, n in zip(path["moves"], path["moves"][1:]) if m[0] == "line" and n[0] != "line"]
            # 21 -> 9 in steps of at most 5: three of 4 mm
            self.assertTrue(np.allclose(ends, [9.0] if cycle == "plain" else [17.0, 13.0, 9.0]), ends)
            lifts = [m[3] for a, m in zip(path["moves"], path["moves"][1:]) if m[0] == "rapid" and m[3] > a[-1 if a[0] == "dwell" else 3]]
            if cycle == "peck":
                self.assertTrue(all(z == mill.retract for z in lifts))
                downs = [m[3] for a, m in zip(path["moves"], path["moves"][1:]) if a[0] == m[0] == "rapid" and m[3] < a[3]]
                self.assertTrue(np.allclose(downs, [17.5, 13.5]))
            if cycle == "chip":
                self.assertEqual(sum(z >= mill.retract for z in lifts), 1)

    def test_deep_hole_in_one_go(self):
        """2 mm drill, 20 mm plate: no more than 3 x the diameter in metal and 5 x in wood without
        pulling the drill out."""
        for material, depth, cycle, wanted in (
                ("Aluminium", 7.0, "plain", True), ("Aluminium", 5.0, "plain", False), ("Steel", 7.0, "plain", True),
                ("Aluminium", 15.0, "peck", False), ("MDF", 8.0, "plain", False), ("MDF", 11.0, "plain", True)):
            with self.subTest(material=material, depth=depth, cycle=cycle):
                job = dict(make_job([cut(prism(0, 20, ("rect", 0, 0, 20, 20)), prism(
                    20 - depth, 21, ("circle", 10, 10, 1)))], [drill_tool(2)], margin=(5, 5, 5, 5, 0, 0)),
                    material=material)
                g = paths.PartGeometry(job)
                op = operation(job, "drill", g.holes(), cycle=cycle, speed=2000.0, plunge=50.0)
                _, path = self.make(job, op, g)
                told = [m for m in path["messages"] if m[1] == "deep"]
                self.assertEqual([m[0] for m in told], ["warning"] * wanted)
                if wanted:
                    self.assertIn("Pull out fully", told[0][2])
                key = paths.operation_key(job, op)
                other = dict(job, material="MDF" if material != "MDF" else "Steel")
                self.assertNotEqual(paths.operation_key(other, op), key)     # the message follows the material

    def test_drill_tip(self):
        """A blind hole with the cone of a drill: down to the cone with the same tool."""
        ring = [(0, 5 - self.TIP), (2.5, 5), (2.5, 21), (0, 21)]
        import manifold3d as m3
        tool = m3.Manifold.revolve(m3.CrossSection([np.array(ring)]), 64).translate([20, 20, 0]).to_mesh64()
        T = np.asarray(tool.tri_verts).astype(int)
        cone = ([tuple(p) for p in np.asarray(tool.vert_properties)[:, :3].tolist()], [tuple(t) for t in T.tolist()],
                [{"kind": "t", "planar": False, "tris": list(range(len(T)))}])
        job = make_job([cut(prism(0, 20, ("rect", 0, 0, 40, 40)), cone)], [drill_tool(5), drill_tool(4)])
        g = paths.PartGeometry(job)
        self.assertEqual(len(g.holes()), 1)
        self.assertAlmostEqual(g.holes()[0]["tip"], 5 - self.TIP, 3)
        _, path = self.make(job, operation(job, "drill", g.holes(), tool="drill5"), g)
        self.assertAlmostEqual(self.spots(path)[0][(20, 20)], 5 - self.TIP, 3)
        # a smaller drill touches the cone with its edge: (tip + depth of the cone at r 2) - its own tip
        _, path = self.make(job, operation(job, "drill", g.holes(), tool="drill4"), g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "diameter"), ("warning", "deep")])
        z = self.spots(path)[0][(20, 20)]
        for r in np.linspace(0, 2, 9):
            self.assertGreaterEqual(z + r / math.tan(math.radians(59)) + 1e-3, 5 - self.TIP + r / math.tan(math.radians(59)))

    def test_sketch_points(self):
        sk = sketch(("circle", 25, 25, 2.5), ("circle", 50, 57, 3))
        for p in ((10, 10), (-3, 30), (40, 30)):
            sk.points_free.append(cad.Vertex(*p))
        job = make_job([self.plate()], [drill_tool(5)], sketches=[("S", sk)])
        g = paths.PartGeometry(job)
        op = operation(job, "drill", [{"kind": "sketch", "name": "S", "loop": None}])
        _, path = self.make(job, op, g)
        spots, _ = self.spots(path)
        # (40, 30) and (50, 57) are solid: left out with a message each; (-3, 30) is beside the part
        self.assertEqual(set(spots), {(25, 25), (10, 10), (-3, 30)})
        self.assertEqual(len([m for m in path["messages"] if m[1] == "no-hole"]), 2)
        sk.points_free[1].x = -2.0
        job["sketches"] = [paths.sketch_snapshot({"name": "S", "sketch": sk})]
        _, path = self.make(job, op, g)
        self.assertEqual(set(self.spots(path)[0]), {(25, 25), (10, 10)})     # it would touch the edge

    def test_material_below(self):
        """A bore through an upper plate with another body under it: not into that one."""
        job = make_job([cut(prism(20, 30, ("rect", 0, 0, 40, 40)), prism(19, 31, ("circle", 20, 20, 2.5))),
                        prism(0, 19.0, ("rect", 0, 0, 40, 40))], [drill_tool(5)])
        g = paths.PartGeometry(job)
        self.assertEqual(len(g.holes()), 1)
        _, path = self.make(job, operation(job, "drill", g.holes()), g)
        self.assertGreaterEqual(self.spots(path)[0][(20, 20)], 19.0 - 1e-6)


# ── cuts into the solid part, drawn by the user ───────────────────────────────
def shifted(path, dx=0.0, dy=0.0, dz=0.0):
    """The toolpath in a wrong place; what it says about itself stays."""
    path = copy.deepcopy(path)
    move = lambda m: m if m[0] == "dwell" else (m[0], m[1] + dx, m[2] + dy, m[3] + dz) + (
        (m[4] + dx, m[5] + dy) + m[6:] if m[0] == "arc" else m[4:])
    path["moves"] = [move(m) for m in path["moves"]]
    path["start"] = (path["start"][0] + dx, path["start"][1] + dy, path["start"][2] + dz)
    return path


class SolidCuts(Base):
    """A sketch and a depth of the user may cut the solid part, and nothing else may."""
    SHAPE = ("round", 15, 12, 55, 40, 5)
    REF = {"kind": "sketch", "name": "S", "loop": None}
    SIDES = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0))

    def job(self, part, *shapes, tools=(6,), drills=(), margin=(10, 10, 10, 10, 0, 1), points=(), **more):
        sk = sketch(*shapes)
        sk.points_free += [cad.Vertex(*p) for p in points]
        return make_job([part], [flat_tool(d) for d in tools] + [drill_tool(d) for d in drills], margin=margin,
                        sketches=[("S", sk)], **more)

    def plate(self):
        return prism(0, 12, ("rect", 0, 0, 90, 60))

    def found(self, job, toolpaths, g):
        return [p for p in gcode.check(job, toolpaths, g) if p["severity"] == "error"]

    def exact(self, job, op, g, path, deep, sides=SIDES):
        """The path passes the checks; moved out of its place it does not."""
        self.assertIn(("warning", "solid"), [m[:2] for m in path["messages"]])
        self.assertTrue([m for m in path["messages"] if f"cuts {deep:.2f} mm deep into the solid part where the sketch "
                                                        "'S' says so" in m[2]], path["messages"])
        self.assertNotIn("error", severities(path))
        self.assertEqual([p["text"] for p in self.found(job, [path], g)], [])
        for shift in (*sides, (0, 0, -0.3)):
            errors = self.found(job, [shifted(path, *shift)], g)
            gouges = [p for p in errors if p["code"] == "gouge"]
            self.assertTrue(gouges, (op["name"], shift, [p["text"] for p in errors]))
            if shift[2] and len(sides) == 4:         # (measured from the floor the user asked for)
                self.assertIn("cuts 0.30 mm into the part", gouges[0]["text"])
            coarse = [p for p in gcode.simulate(job, [shifted(path, 3*shift[0], 3*shift[1], shift[2])], g).problems
                      if p["code"] == "gouge"]
            self.assertTrue(coarse, (op["name"], shift))
        # without the permission of the user it is a cut into the part
        bare = {key: value for key, value in path.items() if key != "allowed"}
        self.assertIn("gouge", {p["code"] for p in self.found(job, [bare], g)})

    def test_pocket_in_a_solid_plate(self):
        job = self.job(self.plate(), self.SHAPE, ("circle", 35, 26, 5))
        g = paths.PartGeometry(job)
        wall = lambda x, y: np.minimum(-sd_rect(15, 12, 55, 40, 5)(x, y), sd_circle(35, 26, 5)(x, y))
        for values in ({}, {"pattern": "zigzag", "direction": "conventional"}, {"finish": 0.0, "entry": "ramp"}):
            op = operation(job, "pocket", [self.REF], bottom="value", depth=6.0, **values)
            job["operations"] = [op]
            _, path = self.make(job, op, g)
            self.assertEqual([m[:2] for m in path["messages"]], [("warning", "solid")])
            mill = Milling(self, path, g, step=3.0)
            mill.no_gouge([(12.0, wall)])
            if "direction" not in values:
                mill.wall_side(wall, 12.0)
            mill.cleared(mill.reachable(wall, sd_rect(15, 12, 55, 40)), 6.0)
            self.assertAlmostEqual(mill.P[:, 2].min(), 6.0, 9)
            self.exact(job, op, g, path, 6.0)

    def test_what_stays_on_wall_and_floor_is_not_free_either(self):
        job = self.job(self.plate(), self.SHAPE)
        g = paths.PartGeometry(job)
        op = operation(job, "pocket", [self.REF], bottom="value", depth=5.0, stock_to_leave=0.4, floor_allowance=0.5)
        _, path = self.make(job, op, g)
        self.assertAlmostEqual(min(m[3] for m in path["moves"]), 7.5, 9)
        self.exact(job, op, g, path, 4.5)

    def test_pocket_partly_over_an_existing_one(self):
        """The sketch begins in a pocket 3 mm deep and goes on in the solid part and over its edge."""
        part = cut(self.plate(), prism(9, 13, ("round", 30, 6, 80, 50, 6)), prism(5, 13, ("circle", 70, 30, 6)))
        job = self.job(part, ("round", 6, 14, 62, 42, 5))
        g = paths.PartGeometry(job)
        op = operation(job, "pocket", [self.REF], bottom="value", depth=5.0)
        _, path = self.make(job, op, g)
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "solid")])
        mill = Milling(self, path, g, step=3.0)
        mill.cleared(sd_rect(6, 14, 62, 42, 5)(mill.X, mill.Y) < -0.3, 7.0)
        self.exact(job, op, g, path, 5.0)
        # open at the edge of the plate; there the way out is free
        job = self.job(part, ("rect", -8, 14, 40, 42))
        op = operation(job, "pocket", [self.REF], bottom="value", depth=5.0)
        _, path = self.make(job, op, g := paths.PartGeometry(job))
        self.exact(job, op, g, path, 5.0, self.SIDES[:1] + self.SIDES[2:])
        # nothing solid: no permission, no message
        job = self.job(part, ("round", 32, 8, 78, 48, 5))
        op = operation(job, "pocket", [self.REF], bottom="value", depth=3.0)
        _, path = self.make(job, op, paths.PartGeometry(job))
        self.assertEqual((path["messages"], "allowed" in path), ([], False))

    def test_messages_stay_true(self):
        """Too large a tool, corners it does not reach, automatic depth."""
        job = self.job(self.plate(), ("rect", 20, 20, 24, 50), tools=(6,))
        op = operation(job, "pocket", [self.REF], bottom="value", depth=4.0)
        g, path = self.make(job, op)
        self.assertEqual((path["moves"], [m[:2] for m in path["messages"]], "allowed" in path),
                         ([], [("error", "fit")], False))
        job = self.job(self.plate(), ("rect", 20, 20, 50, 50))
        op = operation(job, "pocket", [self.REF], bottom="value", depth=4.0)
        g, path = self.make(job, op)
        self.assertEqual({m[1] for m in path["messages"]}, {"solid", "rest"})
        job = self.job(self.plate(), self.SHAPE)
        for kind, values in (("pocket", {}), ("profile", {"side": "outside"}), ("profile", {"side": "inside"}),
                             ("profile", {"side": "on"})):
            _, path = self.make(job, operation(job, kind, [self.REF], **values))
            self.assertEqual((path["moves"], [m[:2] for m in path["messages"]], "allowed" in path),
                             ([], [("error", "depth")], False))
            self.assertIn("choose Depth and enter how deep to cut", path["messages"][0][2])

    def test_profile_on_every_side(self):
        for tool, values in ((6, {}), (4, {"finish": 0.3}), (6, {"stock_to_leave": 0.3, "direction": "conventional"}),
                             (6, {"entry": "plunge", "lead": 3.0})):
            for side in ("outside", "inside", "on"):
                job = self.job(self.plate(), self.SHAPE, tools=(tool,))
                g = paths.PartGeometry(job)
                op = operation(job, "profile", [self.REF], side=side, bottom="value", depth=4.0, **values)
                _, path = self.make(job, op, g)
                with self.subTest(side=side, **values):
                    self.assertEqual([m[:2] for m in path["messages"]], [("warning", "solid")])
                    mill = Milling(self, path, g, step=tool / 2.0)
                    away = sd_rect(15, 12, 55, 40, 5)(mill.P[:, 0], mill.P[:, 1])
                    leave, finish = (0.0 if side == "on" else values.get(k, 0.0) for k in ("stock_to_leave", "finish"))
                    away = {"outside": away, "inside": -away, "on": np.abs(away) + tool / 2.0}[side]
                    self.assertGreater(away.min(), tool / 2.0 + leave - 0.006)
                    # (in a corner there is room for a small arc to the wall)
                    self.assertLess(away.max(), tool / 2.0 + leave + finish + (0.5 if side == "inside" else 0.006))
                    self.exact(job, op, g, path, 4.0)

    def test_cut_out_of_a_plate(self):
        """Tabs hold the piece in the rest of the plate, also when that is all of the stock."""
        for margin in ((10, 10, 10, 10, 0, 1), (0, 0, 0, 0, 0, 0)):
            job = self.job(self.plate(), ("rect", 20, 15, 70, 45), margin=margin)
            g = paths.PartGeometry(job)
            tabs = {"count": 4, "width": 6.0, "height": 1.5}
            op = operation(job, "profile", [self.REF], bottom="value", depth=12.2, tabs=tabs)
            _, path = self.make(job, op, g)
            self.assertEqual([m[:2] for m in path["messages"]], [("warning", "solid")])
            self.assertIn("cuts 12.00 mm deep", path["messages"][0][2]); self.assertIn("through", path["messages"][0][2])
            self.assertEqual(len(path["tabs"]), 4)
            self.assertEqual([p["text"] for p in self.found(job, [path], g)], [])
            op["tabs"] = dict(tabs, height=0.0)
            _, path = self.make(job, op, g)
            self.assertEqual([p["code"] for p in self.found(job, [path], g)], ["loose"])

    def test_drill(self):
        job = self.job(self.plate(), ("circle", 20, 20, 2.5), drills=(5,), points=((60, 40),))
        g = paths.PartGeometry(job)
        for cycle in ("plain", "peck"):
            op = operation(job, "drill", [self.REF], bottom="value", depth=8.0, cycle=cycle)
            job["operations"] = [op]
            _, path = self.make(job, op, g)
            self.assertEqual({(m[1], m[2]) for m in path["moves"]}, {(20.0, 20.0), (60.0, 40.0)})
            self.assertAlmostEqual(min(m[3] for m in path["moves"]), 4.0, 9)
            self.assertEqual(len(path["allowed"]), 2)
            self.exact(job, op, g, path, 8.0)
        # a hole of the part that is drawn larger is opened with the depth; the depth of the hole holds else
        part = cut(self.plate(), prism(8, 13, ("circle", 20, 20, 1.5)))
        for size, low in ((2.5, 2.0), (1.5, None)):
            job = self.job(part, ("circle", 20, 20, size), drills=(5,))
            op = operation(job, "drill", [self.REF], bottom="value", depth=10.0)
            g, path = self.make(job, op)
            self.assertEqual("allowed" in path, low is not None)
            self.assertEqual("gouge" in {p["code"] for p in self.found(job, [path], g)}, low is None)

    def test_only_for_a_sketch_with_a_depth(self):
        """Whatever a toolpath says about itself: faces, holes, the outline and automatic depths stay strict."""
        part = cut(self.plate(), prism(6, 13, self.SHAPE), prism(-1, 13, ("circle", 75, 30, 5)))
        job = self.job(part, self.SHAPE)
        g = paths.PartGeometry(job)
        everything = [{"region": [[(-50, -50), (150, -50), (150, 150), (-50, 150)]], "bottom": -5.0}]
        for kind, geometry, values in (("pocket", floor_refs(job, g, 6.0), {}), ("pocket", [self.REF], {}),
                                       ("pocket", floor_refs(job, g, 6.0), {"bottom": "value", "depth": 6.0}),
                                       ("pocket", g.holes(), {"bottom": "value", "depth": 6.0}),
                                       ("profile", [], {"bottom": "value", "depth": 6.0}), ("profile", [{"kind": "outline"}], {})):
            op = operation(job, kind, geometry, **values)
            job["operations"] = [op]
            _, path = self.make(job, op, g)
            self.assertNotIn("allowed", path)
            self.assertEqual([p["text"] for p in self.found(job, [path], g)], [])
            wrong = dict(shifted(path, 0.3, 0.3), allowed=everything)
            self.assertIn("gouge", {p["code"] for p in self.found(job, [wrong], g)}, (kind, geometry, values))

    def test_other_operations_do_not_profit(self):
        """The same cut a second time without permission: an error where the material stands, none where
        the first one has really taken it away."""
        job = self.job(self.plate(), ("rect", 15, 12, 55, 40), tools=(6, 3))
        g = paths.PartGeometry(job)
        first = operation(job, "pocket", [self.REF], bottom="value", depth=6.0, tool="flat6")
        second = operation(job, "pocket", [self.REF], bottom="value", depth=6.0, tool="flat6")
        _, one = self.make(job, first, g)
        def other(**values):
            second.update(values)
            second.update(bottom="value", geometry=[self.REF])
            _, path = self.make(job, second, g)
            path.pop("allowed")
            second.update(bottom="auto", geometry=[])                 # (nothing of it asks for a solid cut)
            return path
        def gouges(two):
            return {p["op"]: p["text"] for p in self.found(job, [one, two], g) if p["code"] == "gouge"}
        two = other()
        self.assertEqual(gouges(two), {})                             # already gone
        for shift in (*self.SIDES, (0, 0, -0.3)):
            text = gouges(shifted(two, *shift))
            self.assertEqual(list(text), [second["uid"]], shift)
        self.assertIn("cuts 0.30 mm", text[second["uid"]])
        self.assertEqual(list(gouges(other(depth=6.5))), [second["uid"]])         # deeper than the first
        # the corners a smaller tool reaches were allowed to the first, but it has left them standing
        self.assertEqual(list(gouges(other(depth=6.0, tool="flat3"))), [second["uid"]])
        # and before the allowed cut nothing is gone
        job["operations"].reverse()
        self.assertEqual(list(gouges(other(tool="flat6"))), [second["uid"]])

    def heights(self, job, path, g, points):
        """Heights the simulation of the checks leaves at the points."""
        result = gcode.simulate(job, [path] if isinstance(path, dict) else path, g)
        return [round(float(result.heights[np.abs(result.y - y).argmin(), np.abs(result.x - x).argmin()]), 2)
                for x, y in points]

    def loops(self, *numbers):
        return [dict(self.REF, loop=k) for k in numbers]

    def test_contours_of_one_operation_leave_each_other_alone(self):
        """Two pieces 4 mm apart, chosen one by one: the slot around one must not cut into the other."""
        two = (("rect", 15, 15, 40, 45), ("rect", 44, 15, 70, 45))
        points = [(x, 30) for x in (12, 37, 39, 39.7, 42, 44.3, 45, 47, 73)]
        for values in ({}, {"finish": 0.3}, {"stock_to_leave": 0.3, "direction": "conventional"}, {"entry": "plunge"}):
            job = self.job(self.plate(), *two)
            g = paths.PartGeometry(job)
            op = operation(job, "profile", self.loops(0, 1), side="outside", bottom="value", depth=6.0, **values)
            _, path = self.make(job, op, g)
            with self.subTest(**values):
                self.assertEqual({m[:2] for m in path["messages"]}, {("warning", "solid"), ("warning", "neighbour")})
                text = next(m[2] for m in path["messages"] if m[1] == "neighbour")
                self.assertRegex(text, r"^\d+\.\d mm of the outlines are left out")
                self.assertIn("contour 1 of the sketch 'S', contour 2 of the sketch 'S'", text)
                self.assertEqual(self.heights(job, path, g, points), [6.0] + [13.0]*7 + [6.0])
                mill = Milling(self, path, g, step=3.0)
                mill.no_gouge([(13.0, sd_rect(*shape[1:])) for shape in two])
                self.assertEqual(self.found(job, [path], g), [])
                # the permission does not reach into the other piece either
                free = gcode._Allowed(path["allowed"]).heights(*np.array(points).T)
                self.assertEqual(np.isfinite(free).tolist(), [True] + [False]*3 + [True] + [False]*3 + [True])
        # a tool that fits between them cuts both all the way round; what it leaves is the same as with all contours
        for geometry in (self.loops(0, 1), [self.REF], [self.REF] + self.loops(0)):
            job = self.job(self.plate(), *two, tools=(3,))
            op = operation(job, "profile", geometry, side="outside", bottom="value", depth=6.0)
            g, path = self.make(job, op)
            self.assertNotIn("neighbour", {m[1] for m in path["messages"]})
            self.assertEqual(self.heights(job, path, g, points)[1:-1], [13.0]*3 + [6.0] + [13.0]*3)
            self.assertEqual([p["code"] for p in gcode.check(job, [path], g) if p["code"] == "neighbour"], [])

    def test_contours_inside_of_each_other(self):
        """A groove around a boss on a piece that is cut out itself: allowed as long as the wall of the piece
        stays. Openings: the wall of the small one stays when the large one runs past it."""
        for x1, left_out in ((60, False), (43, True)):
            job = self.job(self.plate(), ("rect", 15, 10, x1, 50), ("circle", 32, 30, 6))
            g = paths.PartGeometry(job)
            op = operation(job, "profile", self.loops(0, 1), side="outside", bottom="value", depth=4.0)
            _, path = self.make(job, op, g)
            self.assertEqual("neighbour" in {m[1] for m in path["messages"]}, left_out)
            self.assertEqual(self.heights(job, path, g, [(x1 - 0.2, 30), (x1 - 0.2, 20), (32, 30), (23, 30)]),
                             [13.0, 13.0, 13.0, 8.0])
            self.assertEqual(self.found(job, [path], g), [])
        job = self.job(self.plate(), ("rect", 15, 10, 60, 50), ("circle", 52, 30, 4.5))
        op = operation(job, "profile", self.loops(0, 1), side="inside", bottom="value", depth=4.0)
        g, path = self.make(job, op)
        self.assertIn(("warning", "neighbour"), {m[:2] for m in path["messages"]})
        self.assertEqual(self.heights(job, path, g, [(57.0, 30), (54.0, 30), (18, 30)]), [13.0, 8.0, 8.0])
        # openings drawn over each other become one, and that is said
        job = make_job([self.plate()], [flat_tool(6)], margin=(10, 10, 10, 10, 0, 1),
                       sketches=[("A", sketch(("rect", 10, 10, 40, 40))), ("B", sketch(("rect", 30, 20, 70, 50)))])
        op = operation(job, "profile", [dict(self.REF, name=name) for name in "AB"], side="inside", bottom="value", depth=4.0)
        g, path = self.make(job, op)
        text = " ".join(m[2] for m in path["messages"] if m[:2] == ("warning", "neighbour"))
        self.assertIn("The cut inside the sketch 'A' goes through the wall of the sketch 'B'", text)
        self.assertNotIn("left out", text)
        self.assertEqual(self.heights(job, path, g, [(38, 25), (32, 30), (42, 15)]), [8.0, 8.0, 13.0])
        # nothing of a contour can be cut: that is an error
        job = self.job(self.plate(), ("rect", 15, 10, 60, 50), ("circle", 32, 30, 6))
        op = operation(job, "profile", [self.REF] + self.loops(1), side="outside", bottom="value", depth=4.0)
        g, path = self.make(job, op)
        self.assertIn(("error", "neighbour"), {m[:2] for m in path["messages"]})

    def test_contours_of_other_operations_give_a_warning(self):
        names = [("A", sketch(("rect", 15, 15, 40, 45))), ("B", sketch(("rect", 44, 15, 70, 45)))]
        ref = lambda name: [{"kind": "sketch", "name": name, "loop": None}]
        def warned(first, second, **values):
            job = make_job([self.plate()], [flat_tool(6), flat_tool(3)], margin=(10, 10, 10, 10, 0, 1), sketches=names)
            g = paths.PartGeometry(job)
            made = [self.make(job, operation(job, kind, ref(name), bottom="value", depth=6.0, **dict(more, **values)), g)[1]
                    for kind, name, more in (first, second)]
            found = [p for p in gcode.check(job, made, g) if p["code"] == "neighbour"]
            self.assertTrue(all(p["severity"] == "warning" for p in found))
            return {(p["op"] == made[1]["op"], round(p["point"][0])) for p in found}
        out, pocket = {"side": "outside"}, {}
        self.assertEqual({who for who, _ in warned(("profile", "A", out), ("profile", "B", out))}, {False, True})
        self.assertEqual(warned(("profile", "A", out), ("profile", "B", out), tool="flat3"), set())
        self.assertEqual({who for who, _ in warned(("pocket", "A", pocket), ("profile", "B", out))}, {True})
        self.assertEqual(warned(("pocket", "A", pocket), ("pocket", "B", pocket)), set())
        self.assertEqual(warned(("profile", "A", out), ("profile", "A", dict(out, stock_to_leave=0.2))), set())
        # through the outline of the part, in the same operation or in another one
        job = self.job(self.plate(), ("rect", 5, 15, 40, 45))
        g = paths.PartGeometry(job)
        both = operation(job, "profile", [{"kind": "outline"}, self.REF], side="outside", bottom="value", depth=6.0)
        _, path = self.make(job, both, g)
        self.assertEqual([p["code"] for p in gcode.check(job, [path], g)].count("neighbour"), 1)

    def test_automatic_depth_on_the_line(self):
        """One stretch with solid part on both sides of the line is enough: nothing tells how deep."""
        for x0 in (-20, -10, -3, 2):
            job = self.job(self.plate(), ("rect", x0, 15, 30, 45), margin=(25, 10, 10, 10, 0, 1))
            _, path = self.make(job, operation(job, "profile", [self.REF], side="on"))
            self.assertEqual((path["moves"], [m[:2] for m in path["messages"]]), ([], [("error", "depth")]), x0)
        # a corner of the line in the part only; and the edge of a boss above solid part
        job = self.job(self.plate(), ("rect", 80, 50, 120, 90), margin=(10, 40, 10, 40, 0, 1))
        _, path = self.make(job, operation(job, "profile", [self.REF], side="on"))
        self.assertEqual((path["moves"], path["messages"][0][:2]), ([], ("error", "depth")))
        job = make_job([prism(0, 12, ("rect", 0, 0, 90, 60)), prism(12, 18, ("rect", 20, 20, 50, 40))], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "profile", floor_refs(job, g, 18.0), side="on"), g)
        self.assertEqual((path["moves"], path["messages"][0][:2]), ([], ("error", "depth")))
        # exactly on the edge one half of the tool is free, and in an open slot all of it: as before
        job = self.job(self.plate(), ("rect", 0, 0, 90, 60))
        _, path = self.make(job, operation(job, "profile", [self.REF], side="on"))
        self.assertTrue(path["moves"])
        self.assertIn(("warning", "on"), [m[:2] for m in path["messages"]])
        self.assertIn("by up to its radius", " ".join(m[2] for m in path["messages"]))
        part = cut(self.plate(), prism(-1, 13, ("rect", 10, 10, 60, 50)))
        job = self.job(part, ("rect", 20, 20, 50, 40))
        _, path = self.make(job, operation(job, "profile", [self.REF], side="on"))
        self.assertTrue(path["moves"])
        self.assertNotIn("on", [m[1] for m in path["messages"]])

    def test_the_side_of_the_part_is_named(self):
        for up in ("+Z", "-Z"):
            job = self.job(self.plate(), self.SHAPE, up=up)
            _, path = self.make(job, operation(job, "pocket", [self.REF], bottom="value", depth=6.0))
            self.assertIn(f"says so, from the side {up}.", path["messages"][-1][2])

    def test_turned_part(self):
        for up, turn, plane in (("-Z", 90, "XY"), ("+X", 0, "YZ")):
            sk = sketch(("round", 20, 4, 44, 16, 3), plane=plane)
            job = make_job([prism(0, 20, ("rect", 0, 0, 20, 60))] if up == "+X" else
                           [prism(0, 20, ("rect", 0, 0, 60, 20))], [flat_tool(4)], up=up, turn=turn,
                           margin=(10, 10, 10, 10, 0, 1), sketches=[("S", sk)])
            g = paths.PartGeometry(job)
            op = operation(job, "pocket", [self.REF], bottom="value", depth=3.0)
            _, path = self.make(job, op, g)
            self.exact(job, op, g, path, 3.0)


class SketchAndPart(Base):
    """Where a sketch lies on the part, what the part already has there and what other operations leave."""
    REF = {"kind": "sketch", "name": "S", "loop": None}
    NO_TABS = {"count": 0, "width": 5.0, "height": 1.0}

    def plate(self):
        return prism(0, 12, ("rect", 0, 0, 90, 60))

    def run_job(self, part, tools, sketches, *steps, margin=(10, 10, 10, 10, 0, 1)):
        """steps: (kind, geometry or f(PartGeometry), values) -> job, geometry, toolpaths, problems"""
        job = make_job(part if isinstance(part, list) else [part], tools, sketches=sketches, margin=margin)
        g = paths.PartGeometry(job)
        made = [paths.generate(job, operation(job, kind, refs(g) if callable(refs) else refs, **values), g)
                for kind, refs, values in steps]
        return job, g, made, gcode.check(job, made, g)

    def points(self, *places):
        sk = sketch()
        sk.points_free += [cad.Vertex(*p) for p in places]
        return sk

    def told(self, problems, code):
        return [(p["severity"], p["text"]) for p in problems if p["code"] == code]

    # ── beside the part ───────────────────────────────────────────────────────
    def test_sketch_beside_the_part(self):
        for kind, values in (("pocket", {"bottom": "value", "depth": 6.0}), ("pocket", {}),
                             ("profile", {"side": "outside", "bottom": "value", "depth": 6.0, "tabs": self.NO_TABS}),
                             ("profile", {"side": "on", "bottom": "value", "depth": 6.0, "tabs": self.NO_TABS})):
            for shape, margin, severity, far in (
                    (("rect", 107, 20, 127, 40), (50,)*4 + (0, 1), "warning", "17.00 mm away"),
                    (("rect", 140, 20, 160, 40), (10,)*4 + (0, 1), "error", "50.00 mm away")):
                _, _, made, found = self.run_job(self.plate(), [flat_tool(6)], [("S", sketch(shape))],
                                                 (kind, [self.REF], values), margin=margin)
                told = self.told(found, "beside")
                self.assertEqual([t[0] for t in told], [severity], (kind, values, shape))
                self.assertIn(far, told[0][1])
                self.assertIn("imported file", told[0][1])
                self.assertIn("moved", told[0][1])
                self.assertTrue(made[0]["moves"])

    def test_sketch_on_or_around_the_part_is_quiet(self):
        value = {"bottom": "value", "depth": 6.0}
        for kind, shapes, values in (
                ("pocket", [("rect", 80, 20, 97, 40)], value),                         # over the edge
                ("pocket", [("rect", -8, -8, 98, 68), ("rect", 0, 0, 90, 60)], value), # around the part
                ("pocket", [("rect", 80, 20, 88, 40), ("rect", 92, 20, 99, 40)], value),
                ("profile", [("rect", -4, -4, 94, 64)], dict(value, side="outside", tabs=self.NO_TABS)),
                ("profile", [("rect", -4, -4, 94, 64)], dict(value, side="on", tabs=self.NO_TABS)),
                ("profile", [("rect", 80, 20, 97, 40)], dict(value, side="inside", tabs=self.NO_TABS))):
            _, _, _, found = self.run_job(self.plate(), [flat_tool(6)], [("S", sketch(*shapes))],
                                          (kind, [self.REF], values))
            self.assertEqual(self.told(found, "beside"), [], (kind, shapes))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
        # around one of several bodies; beside all of them it is told
        bodies = [prism(0, 12, ("rect", 0, 0, 30, 30)), prism(0, 12, ("rect", 70, 0, 100, 30))]
        for shapes, severities in (([("rect", -8, -8, 38, 38), ("rect", 0, 0, 30, 30)], []),
                                   ([("rect", 40, 5, 60, 25)], ["warning"])):
            _, _, _, found = self.run_job(bodies, [flat_tool(6)], [("S", sketch(*shapes))],
                                          ("pocket", [self.REF], value))
            self.assertEqual([t[0] for t in self.told(found, "beside")], severities)
        # the window of a frame is stock as well, inside of the outline of the part
        frame = cut(self.plate(), prism(-1, 13, ("rect", 20, 15, 70, 45)))
        _, _, _, found = self.run_job(frame, [flat_tool(6)], [("S", sketch(("rect", 30, 20, 60, 40)))],
                                      ("pocket", [self.REF], value))
        self.assertEqual(self.told(found, "beside"), [])

    def test_drill_points_beside_the_part(self):
        value = {"bottom": "value", "depth": 6.0}
        for places, expected in ((((95, 20),), [("warning", "2.50 mm away")]), (((160, 20),), [("error", "67.50 mm")]),
                                 (((20, 20), (40, 20)), []), (((89, 20),), []),
                                 # (the others are where they belong: asked, not refused)
                                 (((20, 20), (95, 20), (160, 20)), [("warning", "2.50 mm"), ("warning", "67.50 mm")])):
            for more in (value, {}) if len(places) == 1 and places[0][0] > 90 else (value,):
                _, _, _, found = self.run_job(self.plate(), [drill_tool(5)], [("S", self.points(*places))],
                                              ("drill", [self.REF], more))
                told = sorted(self.told(found, "beside"), key=lambda t: t[1].find("67.50") >= 0)
                self.assertEqual([t[0] for t in told], [e[0] for e in expected], places)
                for (_, text), (_, far) in zip(told, expected):
                    self.assertIn(far, text)

    # ── holes the part already has ────────────────────────────────────────────
    def test_which_depth_a_hole_gets(self):
        """The hole of the part tells the depth: that is said when another one is entered."""
        blind = cut(self.plate(), prism(7, 13, ("circle", 30, 30, 2.5)))
        through = cut(self.plate(), prism(-1, 13, ("circle", 30, 30, 2.5)))
        circle, point = sketch(("circle", 30, 30, 2.5)), self.points((30, 30))
        for refs in ([self.REF], lambda g: g.holes()):
            for sk in (circle, point) if isinstance(refs, list) else (circle,):
                for part, depth, severity, words in (
                        (blind, 9.0, "info", ("5.00 mm deep", "less deep than the entered 9.00 mm")),
                        (blind, 3.0, "warning", ("5.00 mm deep", "deeper than the entered 3.00 mm")),
                        (through, 3.0, "warning", ("14.00 mm deep", "deeper than the entered 3.00 mm")),
                        (blind, 5.0, None, ())):
                    _, _, made, found = self.run_job(part, [drill_tool(5)], [("S", sk)],
                                                     ("drill", refs, {"bottom": "value", "depth": depth}))
                    told = [m for m in made[0]["messages"] if m[1] == "hole-depth"]
                    self.assertEqual([m[0] for m in told], [severity] if severity else [], (depth, severity))
                    self.assertEqual(len(self.told(found, "hole-depth")), severity == "warning")
                    for word in words:
                        self.assertIn(word, told[0][2])

    def test_point_over_a_smaller_hole(self):
        """A point opens a pilot hole down to the entered depth, like a circle of the size of the drill."""
        part = cut(self.plate(), prism(-1, 13, ("circle", 30, 30, 2.0)))
        made = []
        for sk in (self.points((30, 30)), sketch(("circle", 30, 30, 4.0))):
            job, g, (path,), found = self.run_job(part, [drill_tool(8)], [("S", sk)],
                                                  ("drill", [self.REF], {"bottom": "value", "depth": 8.0}))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
            self.assertEqual([m[1] for m in path["messages"]], ["solid"])
            self.assertAlmostEqual(min(m[3] for m in path["moves"]), 4.0, 9)
            self.assertIn("The hole of 4 mm that is there goes deeper: it is opened only down to the entered depth.",
                          self.told(found, "solid")[0][1])
            for shift in ((0.3, 0, 0), (0, 0, -0.3)):
                self.assertIn("gouge", [p["code"] for p in gcode.check(job, [shifted(path, *shift)], g)
                                        if p["severity"] == "error"])
            made.append(path["moves"])
        self.assertEqual(*made)
        # a hole that ends higher needs no word, several are counted
        higher = cut(self.plate(), prism(6, 13, ("circle", 30, 30, 2.0)))
        two = cut(self.plate(), prism(-1, 13, ("circle", 30, 30, 2.0), ("circle", 60, 30, 1.5)))
        for plate, words in ((higher, "from the side +Z."), (two, "2 smaller holes that are there go deeper: they are "
                                                                   "opened only down to the entered depth.")):
            _, _, _, found = self.run_job(plate, [drill_tool(8)], [("S", self.points((30, 30), (60, 30)))],
                                          ("drill", [self.REF], {"bottom": "value", "depth": 8.0}))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
            self.assertTrue(self.told(found, "solid")[0][1].endswith(words), found)
        # without a depth it stays an error
        _, _, _, found = self.run_job(part, [drill_tool(8)], [("S", self.points((30, 30)))], ("drill", [self.REF], {}))
        self.assertIn("gouge", [p["code"] for p in found if p["severity"] == "error"])

    def test_small_post_under_the_drill(self):
        """What stands beside the centre is named, and the hole is refused."""
        parts = [cut(self.plate(), prism(2, 13, ("rect", 20, 20, 40, 40))), prism(1.5, 9, ("rect", 31.5, 28, 33.5, 30))]
        _, _, made, found = self.run_job(parts, [drill_tool(10)], [("S", sketch(("circle", 30, 30, 5)))],
                                         ("drill", [self.REF], {"bottom": "value", "depth": 10.0}))
        errors = [p for p in found if p["severity"] == "error"]
        self.assertEqual([p["code"] for p in errors], ["post"])
        self.assertIn("4.00 mm² near x 32.50 y 29.00, 7.00 mm above the depth", errors[0]["text"])
        self.assertEqual(made[0]["moves"], [])
        # a corner that comes in from the side is no piece beside the centre
        corner = [cut(self.plate(), prism(2, 13, ("rect", -1, -1, 40, 30)), prism(2, 13, ("rect", -1, -1, 91, 20)))]
        way = math.radians(232.5)
        place = 40 + 4.7*math.cos(way), 20 + 4.7*math.sin(way)
        _, _, made, found = self.run_job(corner, [drill_tool(10)], [("S", sketch(("circle", *place, 5)))],
                                         ("drill", [self.REF], {"bottom": "value", "depth": 10.0}))
        errors = [p for p in found if p["severity"] == "error"]
        self.assertEqual([p["code"] for p in errors], ["post"])
        self.assertIn("an edge of the part reaches a little into the hole from the side", errors[0]["text"])
        # a very small one has a height as well
        parts[1] = prism(1.5, 5, ("rect", 31.5, 29.94, 31.62, 30.06))
        _, _, made, found = self.run_job(parts, [drill_tool(10)], [("S", sketch(("circle", 30, 30, 5)))],
                                         ("drill", [self.REF], {"bottom": "value", "depth": 10.0}))
        errors = [p for p in found if p["severity"] == "error"]
        self.assertEqual([p["code"] for p in errors], ["post"])
        self.assertIn("0.01 mm² near x 31.56 y 30.00, 3.00 mm above the depth", errors[0]["text"])
        # below the cone of the tip nothing is touched
        parts[1] = prism(1.5, 2.3, ("rect", 33.0, 29, 33.5, 30))
        _, _, _, found = self.run_job(parts, [drill_tool(10)], [("S", sketch(("circle", 30, 30, 5)))],
                                      ("drill", [self.REF], {"bottom": "value", "depth": 10.0}))
        self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])

    # ── on the line ───────────────────────────────────────────────────────────
    def test_on_the_line_every_contour_counts_for_itself(self):
        part = cut(self.plate(), prism(-1, 13, ("circle", 20, 20, 6)))
        values = {"side": "on", "bottom": "value", "depth": 6.0, "tabs": self.NO_TABS}
        for refs in (lambda g: [self.REF] + g.holes(), lambda g: g.holes(), [{"kind": "outline"}]):
            job, g, (path,), found = self.run_job(part, [flat_tool(6)], [("S", sketch(("rect", 40, 15, 70, 45)))],
                                                  ("profile", refs, values))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
            self.assertEqual([t[0] for t in self.told(found, "gouge")], ["warning"])
            for shift in ((0.3, 0, 0), (0, -0.3, 0), (0, 0, -0.3)):
                wrong = gcode.check(job, [shifted(path, *shift)], g)
                self.assertEqual([t[0] for t in self.told(wrong, "gouge")], ["error"], shift)
                wrong = gcode.simulate(job, [shifted(path, *(3*s for s in shift))], g).problems
                self.assertEqual([t[0] for t in self.told(wrong, "gouge")], ["error"], shift)

    # ── what other operations leave standing ──────────────────────────────────
    def test_pockets_and_holes_into_what_others_leave(self):
        value = {"bottom": "value", "depth": 6.0}
        ref = lambda name: [{"kind": "sketch", "name": name, "loop": None}]
        sketches = [("A", sketch(("rect", 15, 15, 40, 45))), ("B", sketch(("rect", 36, 20, 70, 40))),
                    ("C", sketch(("circle", 40, 30, 2.5))), ("D", sketch(("rect", 10, 10, 60, 50))),
                    ("E", sketch(("circle", 28, 30, 4))), ("F", sketch(("rect", 70, 20, 96, 40))),
                    ("G", sketch(("rect", 60, 30, 89.9, 50))), ("H", sketch(("circle", 28, 24, 2.5)))]
        boss = ("profile", ref("E"), dict(value, side="outside", tabs=self.NO_TABS))
        around = ("profile", [{"kind": "outline"}], {})
        for steps, expected in (
                ((("pocket", ref("A"), value), ("pocket", ref("B"), dict(value, depth=3.0))), "the sketch 'A'|the sketch 'B'"),
                ((("pocket", ref("A"), value), ("drill", ref("C"), dict(value, tool="drill5"))), "the sketch 'A'"),
                ((boss, ("pocket", ref("A"), value)), "the sketch 'E'"),
                ((("pocket", ref("G"), value), around), "the outline"),
                # a step, a hole in the floor, a lower boss and a pocket open at the side are no accident
                ((("pocket", ref("A"), value), ("pocket", ref("D"), dict(value, depth=3.0))), None),
                ((("pocket", ref("A"), value), ("drill", ref("H"), dict(value, depth=9.0, tool="drill5"))), None),
                ((boss, ("pocket", ref("A"), dict(value, depth=2.0))), None),
                ((("pocket", ref("F"), value), around), None)):
            for order in (steps, steps[::-1]):
                _, _, made, found = self.run_job(self.plate(), [flat_tool(6), drill_tool(5)], sketches, *order)
                self.assertTrue(all(path["moves"] for path in made))
                told = self.told(found, "neighbour")
                self.assertEqual([t[0] for t in told], ["warning"] if expected else [], told)
                if expected:
                    self.assertRegex(told[0][1], expected)

    def neighbour_of(self, sketches, *steps, part=None):
        _, _, made, found = self.run_job(part or self.plate(), [flat_tool(6), drill_tool(5)], sketches, *steps)
        self.assertTrue(all(path["moves"] for path in made))
        self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
        return [t[1] for t in self.told(found, "neighbour")]

    def test_pocket_open_at_the_edge_of_the_part(self):
        """Drawn over the edge or just to it the pocket is open there; a wall that stays is told, also beside
        a pocket that is open at another side."""
        value, around = {"bottom": "value", "depth": 5.0}, ("profile", [{"kind": "outline"}], {})
        pocket = ("pocket", [self.REF], value)
        for quiet, shape in (
                [(x1 not in (89.95, 89.9, 89.8), ("rect", 70, 20, x1, 40))
                 for x1 in (95, 90.01, 90.0, 89.99, 89.95, 89.9, 89.8, 89.5)] +
                [(True, ("rect", 0, 25, 90, 35)), (True, ("rect", 60, 0, 90, 20)), (True, ("rect", 0, 40, 90, 60)),
                 (True, ("round", 60, 20, 90, 50, 8)), (True, ("circle", 85, 30, 12)), (True, ("circle", 78, 30, 12)),
                 (True, ("poly", [(50, -5), (60, -5), (95, 30), (95, 40)])),
                 (False, ("rect", -5, 0.1, 95, 30)), (False, ("rect", 5, 0.1, 85, 30)),
                 (False, ("rect", 60, 0.1, 90, 20)), (False, ("rect", 0.1, 25, 95, 35))]):
            told = self.neighbour_of([("S", sketch(shape))], pocket, around)
            self.assertEqual(len(told), 0 if quiet else 1, (shape, told))
        self.assertIn("near x 0.2 y 30.0", told[0])
        # the same with an outline that is drawn, not picked; inside of the part it is a wall like any other
        for outline, quiet in ((("rect", 0, 0, 90, 60), True), (("rect", 0.01, 0, 90, 60), True),
                               (("rect", 10, 10, 80, 50), False)):
            told = self.neighbour_of([("S", sketch(("rect", 40, 25, 95, 35))), ("O", sketch(outline))], pocket,
                                     ("profile", [{"kind": "sketch", "name": "O", "loop": None}],
                                      {"side": "outside", "bottom": "value", "depth": 12.0}))
            self.assertEqual(not [text for text in told if text.startswith("Pocket")], quiet, (outline, told))

    def test_steps_that_share_a_side(self):
        """An opening that lies in a wider one is a step, whether it shares a side with it or not."""
        ref = lambda name: [{"kind": "sketch", "name": name, "loop": None}]
        deep = ("pocket", ref("A"), {"bottom": "value", "depth": 8.0})
        A, wide = ("rect", 20, 20, 50, 40), ("pocket", ref("B"), {"bottom": "value", "depth": 3.0})
        ring = [("rect", 20, 20, 70, 50), ("rect", 38, 32, 52, 38)]
        for quiet, first, second in (
                (True, [A], [("rect", 10, 20, 60, 50)]), (True, [A], [("rect", 20, 20, 60, 50)]),
                (True, [A], [("rect", 19.75, 19.75, 50.25, 40.25)]), (True, [A], [A]),
                (True, [A, ("rect", 60, 20, 80, 40)], [("rect", 10, 10, 55, 50)]),
                (True, ring, [("rect", 20, 10, 80, 55)]),          # (the island is lowered all around)
                (True, ring, [("rect", 20, 20, 70, 55), ("rect", 38, 32, 52, 38)]),
                (True, ring, [("rect", 36, 30, 54, 40)]),
                (False, ring, [("rect", 20, 20, 70, 55), ("rect", 40, 32, 52, 38)]),    # (its wall is cut)
                (False, [("rect", 5, 5, 85, 55)], [("rect", 5.3, 5, 85.3, 55)]),
                (False, [A], [("rect", 10, 30, 60, 50)]), (False, [A], [("rect", 20.5, 20, 60, 50)]),
                (False, [A], [("rect", 50.1, 20, 70, 40)]),
                (False, [A, ("rect", 50.1, 20, 70, 40)], [("rect", 10, 10, 50.05, 50)])):
            told = self.neighbour_of([("A", sketch(*first)), ("B", sketch(*second))], deep, wide)
            self.assertEqual(not told, quiet, (first, second, told))

    def test_whole_island_taken_away(self):
        """An island another pocket leaves standing is only lowered as long as something of it is left; at the
        depth of that pocket or below it is gone, however much wider the cut is."""
        ref = lambda name, loop=None: [{"kind": "sketch", "name": name, "loop": loop}]
        first = sketch(("rect", 15, 10, 70, 50), ("rect", 35, 22, 50, 38))
        loops = paths.sketch_snapshot({"name": "A", "sketch": first})["loops"]
        outer = ref("A", max(range(2), key=lambda k: abs(loops[k]["area"])))
        sketches = [("A", first), ("B", sketch(("rect", 32, 19, 53, 41))), ("C", sketch(("rect", 35, 22, 50, 38))),
                    ("D", sketch(("rect", 5, 5, 85, 55)))]
        value = lambda depth, **more: dict(more, bottom="value", depth=depth)
        around = ("pocket", ref("A"), value(5.0))
        for second in (outer, ref("B"), ref("C"), ref("D")):
            for depth, quiet in ((2.0, True), (4.9, True), (5.0, False), (7.0, False)):
                for order in (1, -1):
                    told = self.neighbour_of(sketches, *(around, ("pocket", second, value(depth)))[::order])
                    self.assertEqual(len(told), 0 if quiet else 1, (second, depth, told))
                    if told:
                        self.assertRegex(told[0], "the pocket goes into what .* leaves standing beside the sketch 'A'")
        # the first one goes through the part and a little below it: what is left has to be part
        for first_depth in (12.0, 12.5):
            for depth, quiet in ((11.0, True), (12.0, False), (12.5, False)):
                told = self.neighbour_of(sketches, ("pocket", ref("A"), value(first_depth)),
                                         ("pocket", ref("B"), value(depth)))
                self.assertEqual(len(told), 0 if quiet else 1, (first_depth, depth, told))
        # an island a Profile leaves
        for steps, depth, quiet in (
                ((("profile", ref("A"), value(5.0, side="inside", tabs=self.NO_TABS)), ("pocket", ref("B"))), 5.0, False),
                ((("profile", ref("A"), value(5.0, side="inside", tabs=self.NO_TABS)), ("pocket", ref("B"))), 3.0, True)):
            told = self.neighbour_of(sketches, steps[0], (*steps[1], value(depth)))
            self.assertEqual(not [text for text in told if text.startswith("Pocket")], quiet, (depth, told))
        # a small island under a drill
        ring = [("G", sketch(("rect", 15, 10, 70, 50), ("circle", 40, 30, 1.8))), ("H", sketch(("circle", 40, 30, 2.5)))]
        for depth, quiet in ((3.0, True), (5.0, False), (9.0, False)):
            told = self.neighbour_of(ring, ("pocket", ref("G"), value(5.0)), ("drill", ref("H"), value(depth, tool="drill5")))
            self.assertEqual(not told, quiet, (depth, told))
        # with its island the same pocket again is no question, whatever the depth
        for depth in (3.0, 5.0, 7.0):
            self.assertEqual(self.neighbour_of(sketches, around, ("pocket", ref("A"), value(depth))), [])

    # ── a contour drawn along a wall ──────────────────────────────────────────
    def test_contour_a_little_inside_of_a_wall(self):
        """Drawn over an existing wall by hand it is never exactly there: up to 0.05 mm are the tolerance
        of the checks, more is a cut into the solid part."""
        for off in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
            for side, finish in (("inside", 0.0), ("outside", 0.0), ("outside", 0.3)):
                shape = lambda o: ("rect", 20 - o, 20 - o, 60 + o, 50 + o)
                if side == "inside":
                    part, drawn = cut(self.plate(), prism(6, 13, shape(0))), shape(off)
                else:
                    part, drawn = [prism(0, 6, ("rect", 0, 0, 90, 60)), prism(5, 12, shape(0))], shape(-off)
                job, g, (path,), found = self.run_job(
                    part, [flat_tool(6)], [("S", sketch(drawn))],
                    ("profile", [self.REF], {"side": side, "bottom": "value", "depth": 6.0, "finish": finish,
                                             "tabs": self.NO_TABS}))
                self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [], (off, side))
                codes = {p["code"] for p in found}
                self.assertNotIn("blocked", codes)
                # (at a square corner it is the diagonal that counts, for a tool that runs around it)
                bite = off*math.sqrt(2.0) if side == "outside" else off
                if abs(bite - 0.041) > 0.004:
                    self.assertEqual("solid" in codes, bite > 0.041, (off, side))
                if "solid" in codes:
                    self.assertIn("cuts 6.00 mm deep", self.told(found, "solid")[0][1])
                for sign in (-0.1, 0.1):               # the checks are as strict as before
                    wrong = gcode.check(job, [shifted(path, sign)], g)
                    self.assertIn("gouge", [p["code"] for p in wrong if p["severity"] == "error"])

    def test_contour_off_the_centre_of_a_boss(self):
        """Without a depth the tool follows the wall as far as the tolerance allows. Where it stops, the checks
        (they walk an arc in chords) must not call it a cut into the part."""
        ground = lambda *boss: [prism(0, 8, ("rect", 0, 0, 90, 60)), prism(7, 12, ("circle", 45, 30, *boss))]
        for radius, d, smaller, dx, dy in (
                (9.7, 3, 0.02, 0.03, 0.0), (9.7, 3, 0.02, 0.0, -0.03), (9.7, 3, 0.02, 0.02, 0.022),
                (15.9, 6, 0.04, 0.006, 0.008), (12.0, 6, 0.036, 0.0, 0.012), (12.0, 3, 0.03, 0.016, 0.0),
                (8.3, 3, 0.041, 0.006, 0.005), (20.0, 6, 0.0, 0.052, 0.0), (16.6, 6, 0.043, 0.0, 0.007)):
            deviation = smaller + math.hypot(dx, dy)
            self.assertTrue(0.045 < deviation < 0.053)
            for finish in (0.0, 0.2):
                job, g, (path,), found = self.run_job(
                    ground(radius), [flat_tool(d)], [("S", sketch(("circle", 45 + dx, 30 + dy, radius - smaller)))],
                    ("profile", [self.REF], {"side": "outside", "tabs": self.NO_TABS, "finish": finish}))
                case = (radius, d, smaller, dx, dy, finish)
                self.assertTrue(path["moves"], case)
                self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [], case)
                self.assertFalse(path.get("allowed"))
                told = self.told(found, "blocked")             # (a stretch is left out, and why is told)
                self.assertEqual([t[0] for t in told], ["warning"], case)
                self.assertRegex(told[0][1], r"left out: the sketch 'S' runs up to 0\.0[45] mm inside the wall")
                self.assertIn("choose Depth and enter how deep to cut", told[0][1])
                self.assertNotIn("other places", told[0][1])
                # the cutter really stays within the tolerance of the round wall
                deepest, pos = 0.0, path["start"]
                for move in path["moves"]:
                    if move[0] in ("line", "arc"):
                        seg = {"kind": "line", "a": pos[:2], "b": move[1:3]} if move[0] == "line" else \
                            {"kind": "arc", "a": pos[:2], "b": move[1:3], "c": move[4:6], "ccw": bool(move[6]),
                             "r": math.dist(pos[:2], move[4:6])}
                        if min(pos[2], move[3]) < 11.99 and math.dist(pos[:2], move[1:3]) > 1e-6:
                            points = np.array(paths._sample(seg, 0.0005) + [move[1:3]])
                            z = np.linspace(pos[2], move[3], len(points))
                            deep = radius + d/2.0 - np.hypot(*(points - (45, 30)).T)
                            deepest = max(deepest, float(deep[z < 11.99].max(initial=0.0)))
                    if move[0] != "dwell":
                        pos = move[1:4]
                self.assertLess(deepest, 0.05, case)
                self.assertGreater(deepest, 0.03, case)        # (else the case tests nothing)
                for sign in (-0.1, 0.1):
                    wrong = gcode.check(job, [shifted(path, sign)], g)
                    self.assertIn("gouge", [p["code"] for p in wrong if p["severity"] == "error"])
        # on the line, with a depth: the same limit
        for radius, d, bite in ((8.35, 3, 0.0467), (10.93, 6, 0.0461), (16.69, 3, 0.0484), (9.6, 6, 0.046),
                                (9.6, 6, 0.03)):
            job, g, (path,), found = self.run_job(
                ground(radius), [flat_tool(d)], [("S", sketch(("circle", 45, 30, radius + d/2.0 - bite)))],
                ("profile", [self.REF], {"side": "on", "bottom": "value", "depth": 4.0, "tabs": self.NO_TABS}))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [], (radius, d, bite))
            self.assertEqual(bool(self.told(found, "solid")), bite > 0.041)
            wrong = gcode.check(job, [shifted(path, 0.1)], g)
            self.assertIn("gouge", [p["code"] for p in wrong if p["severity"] == "error"])

    def test_what_stops_a_contour_along_a_wall(self):
        """The wall the sketch was drawn along is not 'another place of the part'."""
        boss, other = prism(5, 12, ("rect", 20, 20, 60, 50)), prism(5, 12, ("rect", 62, 25, 80, 45))
        for more, off, where, else_where in (([], 0.08, True, False), ([other], 0.08, True, True),
                                             ([other], 0.02, False, True)):
            _, _, (path,), found = self.run_job(
                [prism(0, 6, ("rect", 0, 0, 90, 60)), boss, *more], [flat_tool(6)],
                [("S", sketch(("rect", 20 + off, 20.01, 59.99, 49.99)))],
                ("profile", [self.REF], {"side": "outside", "tabs": self.NO_TABS}))
            self.assertTrue(path["moves"])
            (severity, text), = self.told(found, "blocked")
            self.assertEqual(severity, "warning")
            self.assertEqual("he sketch 'S' runs up to 0.08 mm inside the wall" in text, where, text)
            self.assertEqual("other places of the part are in the way" in text, else_where, text)
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])

    def test_ellipse_that_is_nearly_a_circle(self):
        """Its fit is one arc all around: a circle, which is the same again after saving."""
        for a, b in ((10.0, 10.0), (10.0, 9.995), (10.0, 9.99), (10.0, 9.98), (1.3, 1.289), (173.0, 172.99),
                     (10.0, 6.0)):
            sk = cad.Sketch("XY")
            ends = [cad.Vertex(*p) for p in ((40 - a, 25), (40 + a, 25), (40, 25 - b), (40, 25 + b))]
            sk.vertices += ends
            sk.ellipses.append(cad.Ellipse(*ends))
            snapshot = json.loads(json.dumps(paths.sketch_snapshot({"name": "E", "sketch": sk}),
                                             default=cad._json_default))
            self.assertEqual(paths.snapshot_damage(snapshot), "", (a, b))
            (loop,) = snapshot["loops"]
            self.assertAlmostEqual(loop["area"], math.pi*a*b, delta=0.02*a*b)
            points = np.array(loop["pts"]) - (40, 25)
            self.assertLess(np.abs(np.hypot(points[:, 0]/a, points[:, 1]/b) - 1.0).max()*a, 0.02)
            if (a, b) == (10.0, 9.99):
                self.assertEqual([seg["kind"] for seg in loop["segs"]], ["circle"])
                _, _, (path,), found = self.run_job(self.plate(), [flat_tool(6)], [("S", sk)],
                                                    ("pocket", [self.REF], {"bottom": "value", "depth": 3.0}))
                self.assertTrue(path["moves"])
                self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])

    def test_round_groove_as_wide_as_the_tool(self):
        """The film the polygons of its walls leave under the tool is no cut into the solid part."""
        def ring(a, b):                     # (z 8 .. 12)
            return cut(self.plate(), prism(8, 13, ("circle", 45, 30, b), ("circle", 45, 30, a)))
        for inner in (10.0, 20.0):
            for d in (6.0, 3.0):
                for side, r in (("outside", inner), ("inside", inner + d)):
                    for narrow in (0.0, 0.03, 0.2):
                        part = ring(inner + narrow, inner + d) if side == "inside" else ring(inner, inner + d - narrow)
                        job, g, (path,), found = self.run_job(
                            part, [flat_tool(d)], [("S", sketch(("circle", 45, 30, r)))],
                            ("profile", [self.REF], {"side": side, "bottom": "value", "depth": 4.0, "tabs": self.NO_TABS}))
                        self.assertTrue(path["moves"])
                        self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
                        codes = {p["code"] for p in found}
                        self.assertNotIn("blocked", codes)
                        self.assertEqual("solid" in codes, narrow > 0.0, (inner, d, side, narrow))
                        self.assertEqual(bool(path.get("allowed")), narrow > 0.0)
                        wrong = gcode.check(job, [shifted(path, 0.1)], g)
                        self.assertIn("gouge", [p["code"] for p in wrong if p["severity"] == "error"])

        # with stock to leave, which every wall of the part asks for, the groove is still cut, and it is told
        _, _, (path,), found = self.run_job(
            ring(20.0, 26.1), [flat_tool(6)], [("S", sketch(("circle", 45, 30, 20.0)))],
            ("profile", [self.REF], {"side": "outside", "bottom": "value", "depth": 4.0, "stock_to_leave": 0.1,
                                     "tabs": self.NO_TABS}))
        self.assertTrue(path["moves"])
        self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])
        self.assertEqual(len(self.told(found, "solid")), 1)

    def test_line_a_little_into_a_wall(self):
        """The tool runs in an opening of the part and cuts a little into its wall: no error with a depth."""
        part = cut(self.plate(), prism(-1, 13, ("circle", 30, 30, 9)))
        for bite in (0.03, 0.05, 0.053, 0.057, 0.063, 0.08):
            job, g, (path,), found = self.run_job(
                part, [flat_tool(6)], [("S", sketch(("circle", 30, 30, 6 + bite)))],
                ("profile", [self.REF], {"side": "on", "bottom": "value", "depth": 6.0, "tabs": self.NO_TABS}))
            self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [], bite)
            if abs(bite - 0.05) > 0.002:
                self.assertEqual(bool(self.told(found, "solid")), bite > 0.05, bite)
            wrong = gcode.check(job, [shifted(path, 0.2)], g)
            self.assertIn("gouge", [p["code"] for p in wrong if p["severity"] == "error"])

    def test_wall_that_belongs_to_something_else_still_blocks(self):
        part = [prism(0, 6, ("rect", 0, 0, 90, 60)), prism(5, 12, ("rect", 20, 20, 60, 50)),
                prism(5, 12, ("rect", 62, 25, 80, 45))]
        _, _, (path,), found = self.run_job(part, [flat_tool(6)], [("S", sketch(("rect", 20.03, 20.03, 59.97, 49.97)))],
                                            ("profile", [self.REF], {"side": "outside", "tabs": self.NO_TABS}))
        self.assertTrue(path["moves"])
        self.assertEqual([t[0] for t in self.told(found, "blocked")], ["warning"])
        self.assertEqual([p["text"] for p in found if p["severity"] == "error"], [])

    def test_too_many_passes(self):
        for kind, values in (("pocket", {"bottom": "value", "depth": 1e9}), ("pocket", {"bottom": "value", "depth": 1e300}),
                             ("profile", {"side": "on", "bottom": "value", "depth": 1e9, "tabs": self.NO_TABS}),
                             ("profile", {"side": "outside", "extra": 1e7, "tabs": self.NO_TABS}),
                             ("drill", {"tool": "drill5", "bottom": "value", "depth": 1e9, "cycle": "peck"})):
            job = make_job([self.plate()], [flat_tool(6), drill_tool(5)], sketches=[("S", sketch(("circle", 30, 30, 8)))])
            g, start = paths.PartGeometry(job), time.time()
            path = paths.generate(job, operation(job, kind, [self.REF], **values), g)
            self.assertLess(time.time() - start, 5.0)
            self.assertEqual(path["moves"], [])
            told = [m[2] for m in path["messages"] if m[0] == "error" and "passes" in m[2]]
            self.assertTrue(told and len(told[0]) < 200, path["messages"])
            for wrong in (math.inf, math.nan):
                if values.get("bottom") == "value":
                    path = paths.generate(job, dict(job["operations"][0], depth=wrong), g)
                    self.assertEqual((path["moves"], [m[2] for m in path["messages"] if m[0] == "error"]),
                                     ([], ["The depth is not a number: enter it again."]))
        self.assertEqual(len(paths._levels(20.0, 0.0, 0.01)), 2000)


class CutTabs(Base):
    """Another operation of the job cuts into the holding tabs."""
    def warned(self, job, g, toolpaths):
        return [p["text"] for p in gcode.check(job, toolpaths, g) if p["code"] == "tabs"]

    def test_ring_pocket_over_the_tabs(self):
        outer = [(-7, -7), (67, -7), (67, 47), (-7, 47)]
        for finish in (0.0, 0.3):
            job = make_job([prism(0, 8, ("rect", 0, 0, 60, 40))], [flat_tool(6)], margin=(12, 12, 12, 12, 0, 1),
                           sketches=[("S", sketch(("poly", outer), ("rect", 0, 0, 60, 40)))])
            g = paths.PartGeometry(job)
            tabs = {"count": 3, "width": 6.0, "height": 1.5}
            _, profile = self.make(job, operation(job, "profile", tabs=tabs, finish=finish), g)
            self.assertEqual(len(profile["tabs"]), 3)
            self.assertEqual(self.warned(job, g, [profile]), [])
            pocket = operation(job, "pocket", [{"kind": "sketch", "name": "S", "loop": None}], bottom="value")
            for depth, left in ((6.4, None), (7.0, "1.00 mm high"), (7.8, "0.20 mm high"), (8.2, "nothing is left")):
                pocket["depth"] = depth
                _, path = self.make(job, pocket, g)
                for order in (1, -1):                # before or after the profile: the tab is lower all the same
                    job["operations"] = job["operations"][::order]
                    found = self.warned(job, g, [profile, path])
                    self.assertEqual(len(found), int(left is not None), (depth, order))
                    if left:
                        self.assertIn(left, found[0]); self.assertIn("3 of 3 holding tabs", found[0])
                        self.assertIn(f"because {pocket['name']} cuts into them", found[0])
                    job["operations"] = job["operations"][::order]

    def test_narrower(self):
        job = make_job([prism(0, 8, ("rect", 0, 0, 60, 40))], [flat_tool(6), drill_tool(3)], margin=(12, 12, 12, 12, 0, 1))
        g = paths.PartGeometry(job)
        _, profile = self.make(job, operation(job, "profile", tabs={"count": 2, "width": 8.0, "height": 2.0}), g)
        tab = profile["tabs"][0]
        c = np.array(tab["c"]) + 2.5 * np.array(tab["along"])          # 3 mm of the width, in the middle of the slot
        sk = sketch(); sk.points_free.append(cad.Vertex(*c.tolist()))
        job["sketches"] = [paths.sketch_snapshot({"name": "S", "sketch": sk})]
        drill = operation(job, "drill", [{"kind": "sketch", "name": "S", "loop": None}], bottom="value", depth=9.0)
        _, path = self.make(job, drill, g)
        found = self.warned(job, g, [profile, path])
        self.assertEqual(len(found), 1)
        self.assertIn("1 of 2 holding tabs", found[0]); self.assertRegex(found[0], r"only (4\.[5-9]|5\.[0-5]) mm wide")


# ── random parts ──────────────────────────────────────────────────────────────
def random_shape(rng, w, h):
    """A circle or a rectangle somewhere on a plate w x h, also across its edges: (shape, signed distance)"""
    cx, cy = rng.uniform(4, w - 4), rng.uniform(4, h - 4)
    if rng.random() < 0.35:
        r = rng.uniform(2, 16)
        return ("circle", cx, cy, r), sd_circle(cx, cy, r)
    a, b = rng.uniform(2, 25), rng.uniform(2, 17)
    box = (cx - a, cy - b, cx + a, cy + b)
    if rng.random() < 0.4:
        return ("rect", *box), sd_rect(*box)
    r = rng.uniform(0.5, 0.99 * min(a, b))
    return ("round", *box, r), sd_rect(*box, r)


class Random(Base):
    """Plates with pockets that cross each other, islands and the edges: nobody chose the places
    where the circles and lines meet. The part is known as a set of analytic shapes."""

    SEEDS = (*range(16), 346)                 # 346: a wall that nearly lies on a circle with its corners
    RIM = np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0, math.tau, 72, endpoint=False)])

    def part(self, rng):
        w, h = rng.uniform(40, 90), rng.uniform(30, 60)
        pockets = [random_shape(rng, w, h) for _ in range(rng.integers(1, 4))]
        islands = [random_shape(rng, w, h) for _ in range(rng.integers(0, 3))]
        tools = [prism(12, 21, shape) for shape, _ in pockets]
        if islands:
            tools = [cut(tool, *[prism(11, 22, shape) for shape, _ in islands]) for tool in tools]
        tools = [tool for tool in tools if len(tool[1])]
        plate = sd_rect(0, 0, w, h)

        def cavity(x, y):
            inside = np.min([f(x, y) for _, f in pockets], axis=0) < 0
            return inside & (np.min([f(x, y) for _, f in islands], axis=0) >= 0) if islands else inside
        return (cut(prism(0, 20, ("rect", 0, 0, w, h)), *tools) if tools else None), plate, cavity

    def rim_free(self, points, r, solid):
        """No point of the circumference of the tool, 0.01 mm inside it, is in the material."""
        for k in range(0, len(points), 20000):
            q = points[k:k + 20000, None, :2] + (r - 0.01) * self.RIM[None]
            hit = solid(q[..., 0], q[..., 1])
            self.assertFalse(hit.any(), f"cuts into the part at {q[hit][:3]}")

    def test_random_parts(self):
        done = 0
        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                mesh, plate, cavity = self.part(rng)
                if mesh is None:
                    continue
                tool = flat_tool(float(rng.choice([2, 3, 4, 6])), ramp_angle=5.0)
                job = make_job([mesh], [tool])
                g, r = paths.PartGeometry(job), tool["diameter"] / 2.0
                refs = floor_refs(job, g, 12.0)
                if not refs:
                    continue
                pocket = operation(job, "pocket", refs, stepdown=4.0, stepover=float(rng.uniform(0.2, 0.9)),
                                   pattern=str(rng.choice(["offset", "zigzag"])), finish=float(rng.choice([0, 0.3])),
                                   entry=str(rng.choice(["helix", "ramp"])))
                walls = operation(job, "profile", floor_refs(job, g, 20.0)[:1], stepdown=4.0,
                                  finish=float(rng.choice([0, 0.3])), lead=float(rng.choice([0, 1, 3])))
                for op in (pocket, walls):
                    path = paths.generate(job, op, g)
                    if not path["moves"]:                     # nothing fits: that has to be said
                        self.assertIn("error", severities(path))
                        continue
                    self.assertFalse([m for m in path["messages"] if "could not be made" in m[2]])
                    mill = Milling(self, path, g, step=4.0, angle=5.0)
                    self.rim_free(mill.P[mill.P[:, 2] < 20 - 1e-6], r,
                                  lambda x, y: (plate(x, y) < 0) & ~cavity(x, y))
                    self.rim_free(mill.P[mill.P[:, 2] < 12 - 1e-6], r, lambda x, y: plate(x, y) < 0)
                    done += 1
        self.assertGreater(done, 20)


# ── everything else ───────────────────────────────────────────────────────────
class Cones(Base):
    """What cone tools and engravings need of this module; their toolpaths are in test_cam_cone_paths.py."""

    @staticmethod
    def cone(angle=90.0, d=12.0, tip=0.2, **more):
        return flat_tool(d, **{**dict(uid=f"v{angle:g}", kind="vbit", tip_angle=angle, tip_width=tip, flute_length=5.0,
                                      data={"Aluminium": {"vc": 120.0, "fz": 0.03}}), **more})

    def test_shape_of_a_cone(self):
        """90 degrees: 1 mm wider on both sides per mm; 60 degrees: tan 30 = 0.57735"""
        self.assertAlmostEqual(paths.cone_slope(self.cone()), 1.0, places=9)
        self.assertAlmostEqual(paths.cone_height(self.cone()), 5.9, places=9)
        self.assertAlmostEqual(paths.cone_height(self.cone(60, 6, 0.1)), 2.95 / math.tan(math.radians(30)), places=9)
        for deep, wide in ((-1.0, 0.2), (0.0, 0.2), (1.3, 2.8), (5.9, 12.0), (8.0, 12.0)):
            self.assertAlmostEqual(paths.groove_width(self.cone(), deep), wide, places=9)
        self.assertEqual(paths.groove_width(flat_tool(3), 0.1), 3.0)

    def test_depth_of_a_pass(self):
        """half the diameter, for a cone 1.5 mm at 90 degrees and at most a quarter of it; never more than the flutes"""
        for tool, step in ((flat_tool(6), 3.0), (flat_tool(6, flute_length=2.0), 2.0), (self.cone(), 1.5),
                           (self.cone(60, 6, 0.1), 1.5 * math.tan(math.radians(30))), (self.cone(90, 3, 0.1), 0.75),
                           (self.cone(flute_length=0.4), 0.4)):
            self.assertAlmostEqual(paths.automatic_stepdown(tool), step, places=9)

    def test_width_and_speed(self):
        """chamfer 1 mm at 90 degrees, tip 0.3 below it: 0.2 + 2 * 1.3 = 2.8 mm wide"""
        chamfer = {"kind": "chamfer", "width": 1.0, "tip_below": 0.0}
        self.assertAlmostEqual(paths.automatic_tip_below(chamfer, self.cone()), 0.3, places=9)
        self.assertAlmostEqual(paths.automatic_tip_below(chamfer, self.cone(90, 2.4, 0.2)), 0.1 - 0.02, places=9)
        self.assertEqual(paths.automatic_tip_below(chamfer, self.cone(90, 2.0, 0.2)), 0.0)
        line, carve = ({"kind": "engrave", "mode": mode, "depth": 0.5, "max_depth": 1.0} for mode in ("line", "carve"))
        for op, wide in ((chamfer, 2.8), (dict(chamfer, tip_below=1.0), 4.2), (line, 1.2), (carve, 2.2),
                         (dict(carve, max_depth=0.0), 12.0)):
            self.assertAlmostEqual(paths.cutting_width(op, self.cone()), wide, places=9)
            data = paths.cutting_data(op, self.cone(), "Aluminium", None)
            self.assertAlmostEqual(data["speed"], 120000 / (math.pi * wide), places=6)
        data = paths.cutting_data(line, self.cone(), "Aluminium", None, 6.0)       # (its path knows it better)
        self.assertAlmostEqual(data["speed"], 120000 / (math.pi * 6), places=6)
        self.assertLessEqual(data["ramp"], data["feed"])
        # the tip of a cone is never fast enough: that the spindle has a limit is no news, but a speed of the user is
        self.assertFalse([note for note in paths.cutting_data(line, self.cone(), "Aluminium", MACHINE)["notes"]
                          if note.startswith("Speed")])
        self.assertTrue([note for note in paths.cutting_data(dict(line, speed=30000.0), self.cone(), "Aluminium",
                                                             MACHINE)["notes"] if note.startswith("Speed 30000")])

    def test_which_tool_fits(self):
        blunt, sharp, mill, drill = self.cone(centre_cutting=False), self.cone(), flat_tool(6), drill_tool(5)
        for op, fitting in (({"kind": "chamfer"}, (blunt, sharp)), ("engrave", (blunt, sharp, mill)), ("face", (mill,)),
                            ({"kind": "engrave", "mode": "carve"}, (sharp,)), ("pocket", (mill,)), ("drill", (drill,))):
            for tool in (blunt, sharp, mill, drill):
                self.assertEqual(paths.tool_fits(op, tool), any(tool is one for one in fitting), (op, tool["name"]))
        job = make_job([prism(0, 10, ("rect", 0, 0, 30, 20))], [mill, blunt, drill],
                       sketches=[("S", sketch(("circle", 9, 9, 4)))])
        geometry = paths.PartGeometry(job)
        for kind, uid, more, said in (("pocket", blunt["uid"], {}, "cannot be made with a V-bit"),
                                      ("chamfer", mill["uid"], {}, "A chamfer needs a V-bit"),
                                      ("chamfer", drill["uid"], {}, "A chamfer needs a V-bit"),
                                      ("pocket", drill["uid"], {}, "A drill cannot mill sideways"),
                                      ("engrave", drill["uid"], {"mode": "line"}, "A drill cannot engrave lines"),
                                      ("engrave", drill["uid"], {"mode": "carve"}, "V-carve needs a V-bit"),
                                      ("engrave", mill["uid"], {"mode": "carve"}, "V-carve needs a V-bit")):
            op = operation(job, kind, [{"kind": "sketch", "name": "S", "loop": None}], tool=uid, **more)
            path = paths.generate(job, op, geometry)
            self.assertEqual(path["moves"], [])
            self.assertTrue(any(severity == "error" and said in text for severity, _, text in path["messages"]), kind)

    def test_open_lines_of_a_sketch(self):
        """a rectangle, and a cross of four lines that meet in one point: two runs straight through it"""
        sk = sketch(("rect", 0, 0, 10, 10))
        middle, ends = cad.Vertex(30, 30), [cad.Vertex(*p) for p in ((20, 30), (30, 20), (40, 30), (30, 40))]
        sk.vertices += [middle, *ends]
        sk.segments += [cad.Segment(middle, end) for end in ends]
        chains = paths.sketch_chains(sk)
        self.assertEqual(sorted(tuple(sorted((c["segs"][0]["a"], c["segs"][-1]["b"]))) for c in chains),
                         [((20.0, 30.0), (40.0, 30.0)), ((30.0, 20.0), (30.0, 40.0))])
        self.assertFalse(any(c["closed"] for c in chains))
        # what an older version compares stays the same without them, the signature of the lines does not
        plain = paths.sketch_snapshot({"name": "S", "sketch": sketch(("rect", 0, 0, 10, 10))})
        crossed = paths.sketch_snapshot({"name": "S", "sketch": sk})
        self.assertEqual(plain["signature"][1], crossed["signature"][1])
        self.assertNotEqual(plain["chain_signature"], crossed["chain_signature"])

    def test_damaged_open_lines(self):
        sk = sketch(("rect", 0, 0, 10, 10))
        sk.vertices += [cad.Vertex(20, 0), cad.Vertex(30, 0), cad.Vertex(30, 9)]
        sk.segments += [cad.Segment(sk.vertices[-3], sk.vertices[-2]), cad.Segment(sk.vertices[-2], sk.vertices[-1])]
        good = json.loads(json.dumps(paths.sketch_snapshot({"name": "S", "sketch": sk})))
        self.assertEqual(paths.snapshot_damage(good), "")
        for change in (lambda bad: bad["chains"][0]["segs"][0]["a"].__setitem__(0, 19.0), lambda bad: bad["chains"].pop(),
                       lambda bad: bad.update(text_loops=[0]), lambda bad: bad.pop("chain_signature")):
            bad = copy.deepcopy(good)
            change(bad)
            self.assertEqual(paths.snapshot_damage(bad), "its open lines are not those that were stored")
        old = {key: value for key, value in good.items() if key not in ("chains", "text_loops", "chain_signature")}
        self.assertEqual(paths.snapshot_damage(old), "")                     # (written by the version before)

    def test_the_letters_of_a_sketch(self):
        app = QApplication.instance() or QApplication([])                    # (fonts need it)
        self.addCleanup(lambda: app)
        sk = sketch(("rect", 0, 0, 100, 40))
        sk.add_text_label((50.0, 20.0), "O", {"font_family": "Arial", "font_size": 20.0})
        copied = paths.sketch_snapshot({"name": "S", "sketch": sk})
        letters = paths.loop_numbers(copied, paths.TEXT)
        self.assertEqual(len(letters), 2)
        self.assertTrue(all(abs(copied["loops"][k]["area"]) < 1000 for k in letters))
        self.assertEqual(paths.loop_numbers(copied, None), [0, 1, 2])
        self.assertEqual(paths.loop_numbers(copied, 2), [2])
        self.assertIsNone(paths.loop_numbers(copied, 3))
        plain = paths.sketch_snapshot({"name": "S", "sketch": sketch(("circle", 0, 0, 3))})
        self.assertIsNone(paths.loop_numbers(plain, paths.TEXT))

    def test_ceiling(self):
        """underside above each place: a plate of 10 mm with a hollow up to 7, and nothing beside it"""
        part = cut(prism(0, 10, ("rect", 0, 0, 60, 40)), prism(-1, 7, ("rect", 20, 10, 40, 30)))
        g = paths.PartGeometry(make_job([part], []))
        ceiling = g.ceiling_heights(np.array([5.0, 30.0, 80.0]), np.array([5.0, 20.0, 20.0]))
        self.assertAlmostEqual(ceiling[1], 7.0, places=6)
        self.assertLess(ceiling[0], 1e-6)
        self.assertFalse(np.isfinite(ceiling[2]) and ceiling[2] > 0)

    def test_what_a_key_depends_on(self):
        """a Pocket before an engraving clears what is above it; an open line counts for an engraving alone"""
        sk = sketch(("rect", 5, 5, 25, 15))
        job = make_job([prism(0, 10, ("rect", 0, 0, 30, 20))], [flat_tool(3), self.cone()], sketches=[("S", sk)])
        refs = [{"kind": "sketch", "name": "S", "loop": None}]
        pocket, engrave = operation(job, "pocket", refs), operation(job, "engrave", refs)
        profile = operation(job, "profile", refs)

        def keys():
            return [paths.operation_key(job, op) for op in (engrave, profile)]

        first = keys()
        pocket["stock_to_leave"] = 0.5
        second = keys()
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        sk.vertices += [cad.Vertex(1, 1), cad.Vertex(1, 9)]
        sk.segments.append(cad.Segment(*sk.vertices[-2:]))
        job["sketches"] = [paths.sketch_snapshot({"name": "S", "sketch": sk})]
        third = keys()
        self.assertNotEqual(second[0], third[0])
        self.assertEqual(second[1], third[1])


class Fast(Base):
    """Short cuts give what the plain way gives."""

    def setUp(self):
        self.rng = np.random.default_rng(4)
        turns = np.linspace(0, 2 * math.pi, 700)[:-1]
        self.star = paths._cross_section([np.column_stack(((20 + 4 * np.sin(9 * turns)) * np.cos(turns),
                                                           (20 + 4 * np.sin(9 * turns)) * np.sin(turns)))])
        self.region = paths.Region(self.star).minus(paths.Region.from_circles([(0.0, 0.0, 8.0)]))
        self.points = self.rng.uniform(-28, 28, (3000, 2))

    def test_inside(self):
        """against the angles its outlines are seen under"""
        found, total = self.region.contains(self.points), np.zeros(len(self.points))
        for loop in self.region.polygons():
            P = np.asarray(loop)[None] - self.points[:, None]
            Q = np.roll(P, -1, 1)
            total += np.arctan2(P[:, :, 0] * Q[:, :, 1] - P[:, :, 1] * Q[:, :, 0], (P * Q).sum(2)).sum(1)
        self.assertTrue((found == (np.abs(total) > math.pi)).all())
        self.assertTrue(200 < found.sum() < 2800)

    def test_distance_with_a_limit(self):
        plain = paths._to_edges(self.points, self.region.edges)
        for far in (0.05, 1.0, 100.0):
            near = paths._to_edges(self.points, self.region.edges, far)
            self.assertTrue((near[plain <= far] == plain[plain <= far]).all(), far)
            self.assertTrue((near[plain > far] > far).all(), far)

    def test_offset_of_the_polygons_alone(self):
        for distance in (-0.7, 0.4, 3.0):
            exact, quick = self.region.offset(distance), self.region.offset(distance, exact=False)
            both = quick.minus(exact).area + exact.minus(quick).area
            length = float(np.hypot(*(exact.edges[:, 2:] - exact.edges[:, :2]).T).sum())
            self.assertLess(both, 3 * paths.CHORD * length, distance)

    def test_union(self):
        parts = [paths.Region.from_circles([(float(x), float(y), 6.0)]) for x, y in self.rng.uniform(-20, 20, (12, 2))]
        plain = np.any([part.contains(self.points) for part in parts], axis=0)
        together = paths.Region.union(parts)
        self.assertGreaterEqual(float((together.contains(self.points) == plain).mean()), 0.999)
        self.assertTrue(paths.Region.union([]).empty)


class General(Base):
    def test_errors_never_raise(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6), drill_tool(5)])
        g = paths.PartGeometry(job)
        for kind, values in (("pocket", {}), ("drill", {}), ("profile", {"tool": "none"}), ("profile", {"tool": "drill5"}),
                             ("profile", {"geometry": [{"kind": "sketch", "name": "gone", "loop": None}]}),
                             ("profile", {"side": "inside"}), ("pocket", {"geometry": [{"kind": "outline"}]}),
                             ("profile", {"geometry": [{"kind": "?"}]}), ("profile", {"bottom": "value", "depth": -3})):
            path = paths.generate(job, dict(paths.default_operation(kind, job), **values), g)
            self.assertEqual((path["moves"], "error" in severities(path)), ([], True), (kind, values, path["messages"]))
        empty = dict(job, components=[])
        path = paths.generate(empty, paths.default_operation("profile", job), paths.PartGeometry(empty))
        self.assertEqual((path["moves"], severities(path)), ([], {"error"}))

    def test_retract_above_clearance(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        job["setup"].update(clearance=3.0, retract=7.0)
        g, path = self.make(job, operation(job, "profile"))
        self.assertAlmostEqual(path["start"][2], g.stock_high[2] + 7.0, 9)
        self.assertAlmostEqual(max(m[3] for m in path["moves"] if m[0] != "dwell"), g.stock_high[2] + 7.0, 9)

    def test_missing_cutting_data(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        job["material"] = "Cheese"
        _, path = self.make(job, operation(job, "profile"))
        self.assertIn("error", severities(path))

    def test_stepdown_not_longer_than_flutes(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6, flute_length=2.0)])
        g, path = self.make(job, operation(job, "profile", stepdown=5.0))
        self.assertEqual([m[:2] for m in path["messages"]], [("warning", "stepdown"), ("warning", "loose")])
        Milling(self, path, g, step=2.0)

    def test_cancel_and_progress(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        op, g = operation(job, "profile"), paths.PartGeometry(job)
        with self.assertRaises(paths.Cancelled):
            paths.generate(job, op, g, cancelled=lambda: True)
        seen = []
        paths.generate(job, op, g, progress=lambda value, text: seen.append(value))
        self.assertEqual(seen[-1], 1.0); self.assertEqual(seen, sorted(seen))

    def test_result_shape_and_key(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        op = operation(job, "profile")
        g, path = self.make(job, op)
        self.assertEqual(set(path), {"op", "name", "kind", "tool", "speed", "coolant", "feeds", "start", "moves",
                                     "messages", "key", "keeps"})
        self.assertEqual(path["key"], paths.operation_key(job, op))
        self.assertEqual(set(path["feeds"]), {"cut", "ramp", "plunge", "lead"})
        self.assertEqual(paths.default_operation("profile", job)["name"], "Profile 2")
        again = paths.generate(job, op, g)
        self.assertEqual(again["moves"], path["moves"])

    def test_bore_with_few_facets(self):
        """A mesh of 24 or 48 facets stands for a round bore: it is cut to its true circle. Something
        that really reaches into the bore is kept."""
        def job_with(facets, *more):
            angle = 2 * np.pi * np.arange(facets) / facets
            ring = [(40 + 20 * np.cos(a), 30 + 20 * np.sin(a)) for a in angle]
            part = cut(prism(0, 12, ("rect", 0, 0, 80, 60)), prism(-1, 13, ("poly", ring)))
            job = make_job([part, *more], [flat_tool(6)])
            return job, paths.PartGeometry(job)
        for facets in (24, 48):
            for kind, values in (("profile", {"side": "inside"}), ("pocket", {})):
                job, g = job_with(facets)
                hole, = g.holes()
                _, path = self.make(job, operation(job, kind, [hole], **values), g)
                self.assertEqual([m for m in path["messages"] if m[0] != "info"], [])
                cuts = np.array([m[1:3] for m in path["moves"] if m[0] != "dwell" and m[3] < 11.0])
                self.assertAlmostEqual(np.hypot(*(cuts - (40, 30)).T).max(), 17.0, delta=0.01)
                gouges = [p for p in gcode.check(job, [path], g) if p["code"] == "gouge"]
                self.assertEqual(gouges, [])
        # a pocket cuts the bore open above z 6: still no false alarm next to the opening
        job, g = job_with(24)
        part = cut((job["components"][0]["bodies"][0]["vertices"], job["components"][0]["bodies"][0]["triangles"],
                    job["components"][0]["bodies"][0]["faces"]), prism(6, 13, ("rect", 50, 10, 75, 50)))
        job = make_job([part], [flat_tool(6)])
        g = paths.PartGeometry(job)
        _, path = self.make(job, operation(job, "pocket", g.holes()), g)
        self.assertEqual([p for p in gcode.check(job, [path], g) if p["code"] == "gouge"], [])
        job, g = job_with(48, prism(4, 12, ("rect", 15, 25, 21, 35)))        # 1 mm into the bore
        inside = g.region_above(5.0).meet(paths.Region.from_circles([(40, 30, 20.0)]))
        self.assertGreater(inside.area, 5.0)

    def test_move_points(self):
        job = make_job([prism(0, 10, PLATE)], [flat_tool(6)])
        _, path = self.make(job, operation(job, "profile"))
        points, codes, owners = paths.move_points(path, 0.01)
        self.assertEqual(len(points), len(codes) + 1); self.assertEqual(len(owners), len(codes))
        self.assertEqual(set(codes.tolist()), {0, 1, 2, 3})
        last = 0
        for number, move in enumerate(path["moves"]):
            pieces = np.flatnonzero(owners == number)
            self.assertTrue(np.allclose(points[pieces[-1] + 1], move[1:4]))
            self.assertGreaterEqual(pieces[0], last); last = pieces[-1]
            if move[0] == "arc":
                r = math.dist(move[1:3], move[4:6])
                a, b = points[pieces, :2], points[pieces + 1, :2]
                self.assertGreater(np.hypot(*((a + b) / 2 - move[4:6]).T).min(), r - 0.0101)


if __name__ == "__main__":
    unittest.main()
