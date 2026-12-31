"""Toolpaths of chamfers and engravings: numbers worked out by hand, and every path goes through the complete check."""
import math
import os
import random
import re
import sys
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "src"), HERE]
from PyQt5.QtWidgets import QApplication                                    # noqa: E402

app = QApplication.instance() or QApplication([])
import manifold3d                                                           # noqa: E402
import test_cam_paths as T                                                  # noqa: E402
import numpy as np                                                          # noqa: E402
import SimpleCAD as cad                                                     # noqa: E402
import simplecad_cam_cone as cone                                           # noqa: E402
import simplecad_cam_gcode as gcode                                         # noqa: E402
import simplecad_cam_paths as paths                                         # noqa: E402

SKETCH, EDGES = [{"kind": "sketch", "name": "S", "loop": None}], [{"kind": "edges"}]


def vbit(angle=90.0, diameter=12.0, tip=0.2, **more):
    """(made by hand: these tests do not need the window)"""
    high = 0.5 * (diameter - tip) / math.tan(math.radians(0.5 * angle))
    return {"uid": "v", "number": 9, "name": "V-bit", "kind": "vbit", "diameter": diameter, "tip_angle": angle,
            "tip_width": tip, "flutes": 2,
            "flute_length": high, "length": 40.0, "centre_cutting": tip < 0.5, "ramp_angle": 3.0,
            "data": {"Hardwood": {"vc": 300.0, "fz": 0.036}, "Aluminium": {"vc": 120.0, "fz": 0.03},
                     "Steel": {"vc": 45.0, "fz": 0.02}}, **more}


# (diameter, angle, tip) of the cones of the library
LIBRARY = [(6, 60, 0.1), (6, 90, 0.1), (12, 90, 0.2), (6, 90, 1.0), (10, 90, 2.0), (3, 30, 0.1), (3, 20, 0.1)]
BOX = T.prism(0, 20, ("rect", 0, 0, 60, 40))


def polygons(*loops):
    sketch = cad.Sketch("XY")
    for loop in loops:
        v = [cad.Vertex(*p) for p in loop]
        sketch.vertices += v
        sketch.segments += [cad.Segment(a, b) for a, b in zip(v, v[1:] + v[:1])]
    return sketch


def text(value, size, x=60.0, y=40.0, *more):
    sketch = polygons(*more)
    sketch.add_text_label((x, y), value, {"font_family": "Arial", "font_size": size})
    return sketch


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def curved(*items):
    """a closed contour of lines and arcs: (start, None or (centre of the arc that begins there, counter-clockwise))"""
    sketch, v = cad.Sketch("XY"), [cad.Vertex(*p) for p, _ in items]
    sketch.vertices += v
    for (_, arc), a, b in zip(items, v, v[1:] + v[:1]):
        if arc is None:
            sketch.segments.append(cad.Segment(a, b))
        else:
            c = cad.Vertex(*arc[0])
            sketch.vertices.append(c)
            sketch.arcs.append(cad.Arc(c, a, b) if arc[1] else cad.Arc(c, b, a))
    return sketch


def plaque(x0, y0, x1, y1, r):
    """a sign whose four corners are cut out by arcs around them"""
    return curved(((x0 + r, y0), None), ((x1 - r, y0), ((x1, y0), False)), ((x1, y0 + r), None),
                  ((x1, y1 - r), ((x1, y1), False)), ((x1 - r, y1), None), ((x0 + r, y1), ((x0, y1), False)),
                  ((x0, y1 - r), None), ((x0, y0 + r), ((x0, y0), False)))


def add_circles(sketch, *circles):
    for x, y, r in circles:
        c = cad.Vertex(float(x), float(y))
        sketch.vertices.append(c)
        sketch.circles.append(cad.Circle(c, float(r)))
    return sketch


def with_chamfer(part, z, size, most=None):
    """the part with a modelled chamfer on all its edges at the height z, or on `most` of them"""
    top = [e for e in cad.mesh_edge_chains(*part) if e["convex"] and abs(np.asarray(e["P"])[:, 2] - z).max() < 1e-6]
    return cad.apply_edge_feature(part, {"type": "chamfer", "length": size, "edges": [
        {"faces": e["faces"], "mid": list(e["mid"])} for e in top[:most]]})[0]


def coarse_round(x0, y0, x1, y1, r, chords):
    """a rectangle with round corners, each of them a few chords, as files from other programs have them"""
    turns = [math.radians(90.0 * i / chords) for i in range(chords + 1)]
    return [(x + r * math.cos(a + t), y + r * math.sin(a + t)) for x, y, a in
            ((x1 - r, y0 + r, -math.pi / 2), (x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, math.pi / 2),
             (x0 + r, y0 + r, math.pi)) for t in turns]


def bevelled_plate(rings, high, size):
    """a plate from 0 to `high` with a chamfer of 45 degrees on all its upper edges, every corner of the outline moved
    along its bisector. rings: the outline counter-clockwise, the openings clockwise"""
    def smaller(ring):
        P = np.array(ring, float)
        ahead = np.roll(P, -1, 0) - P
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        left = np.column_stack((-ahead[:, 1], ahead[:, 0]))
        before = np.roll(left, 1, 0)
        return P + (left + before) * size / (1.0 + (left * before).sum(1))[:, None]
    count, faces = sum(map(len, rings)), []
    V = [(x, y, z) for z, change in ((0.0, np.array), (high - size, np.array), (high, smaller))
         for ring in rings for x, y in change(ring)]
    first = 0
    for ring in rings:
        for i in range(len(ring)):
            for low in (first, first + count):
                a, b = low + i, low + (i + 1) % len(ring)
                faces += [(a, b, b + count), (a, b + count, a + count)]
        first += len(ring)
    for low in (0, 2 * count):
        flat = np.array(V)[low:low + count, :2]
        ends = np.cumsum([0] + [len(ring) for ring in rings])
        for a, b, c in np.asarray(manifold3d.triangulate([flat[i:j] for i, j in zip(ends, ends[1:])], 1e-9)) + low:
            faces.append((int(a), int(b), int(c)) if low else (int(c), int(b), int(a)))
    return [tuple(map(float, p)) for p in V], faces, []


def cam_places(path, step):
    """places of the tip along the cuts of a toolpath"""
    at, out = np.array(path["start"], float), []
    for move in path["moves"]:
        if move[0] == "dwell":
            continue
        end = np.array(move[1:4], float)
        if move[0] == "arc":
            centre = np.array(move[4:6])
            p, q = at[:2] - centre, end[:2] - centre
            start, turn = math.atan2(p[1], p[0]), math.atan2(q[1], q[0]) - math.atan2(p[1], p[0])
            turn = turn % math.tau if move[6] else -(-turn % math.tau)
            turn = turn or (math.tau if move[6] else -math.tau)
            t = np.linspace(0, 1, int(abs(turn) * np.hypot(*p) / step) + 2)
            out.append(np.column_stack((centre + np.hypot(*p) * np.column_stack((np.cos(start + turn * t),
                                                                                 np.sin(start + turn * t))),
                                        at[2] + (end[2] - at[2]) * t)))
        elif move[0] == "line":
            out.append(at + (end - at) * np.linspace(0, 1, int(math.dist(at, end) / step) + 2)[:, None])
        at = end
    return out


class ConePathCase(unittest.TestCase):
    def make(self, meshes, tool, kind, refs, sketch=None, before=(), margin=(5, 5, 5, 5, 0, 0), up="+Z", **values):
        self.job = T.make_job(meshes, [tool], sketches=[("S", sketch)] if sketch is not None else (),
                              margin=margin, up=up)
        self.job["material"] = "Hardwood"
        self.g = paths.PartGeometry(self.job)
        made = [paths.generate(self.job, T.operation(self.job, kind, refs, **values), self.g)]
        self.path = made[0]
        self.found = gcode.check(self.job, made, self.g) if self.path["moves"] else []
        return self.path

    def codes(self, *without):
        return sorted({(p["severity"], p["code"]) for p in self.found
                       if p["severity"] != "info" and p["code"] not in ("limit", *without)})

    def lowest(self):
        return min(m[3] for m in self.path["moves"] if m[0] != "dwell")

    def check_on(self, part):
        """the same toolpath on another part"""
        job = T.make_job([part], self.job["tools"], margin=(5, 5, 5, 5, 0, 0))
        job.update(material="Hardwood", operations=self.job["operations"], sketches=self.job["sketches"])
        self.found = gcode.check(job, [self.path], paths.PartGeometry(job))
        return self.codes()

    def walls(self, level, most=math.inf):
        """(mm of the drawn outline at which the wall of a V-carve is more than 0.02 mm too far inside, how far it is
        beside the drawing at the worst place): from the way of the tool, and the room at the outline from the distance
        to all of it. most: Largest depth"""
        tool = self.path["tool"]
        slope, tip = paths.cone_slope(tool), 0.5 * tool["tip_width"]
        cap = min(tip + min(most, paths.cone_height(tool)) * slope, 0.5 * tool["diameter"])
        region = self.g.resolve(dict(SKETCH[0]), self.job)["region"]
        P, size, inwards = (np.concatenate(some) for some in zip(*map(gcode._spots, region.polygons())))
        low, high = np.zeros(len(P)), np.full(len(P), cap)
        for _ in range(20):
            middle = (low + high) / 2
            Q = P + inwards * middle[:, None]                # (in a horn it may lie beyond the other side)
            free = (paths._to_edges(Q, region.edges, cap + 0.1) >= middle - 1e-3) & region.contains(Q)
            low, high = np.where(free, middle, low), np.where(free, high, middle)
        kind, _, a, b = gcode._Moves(self.path).pieces(0.001)
        a, b = a[kind != gcode.RAPID], b[kind != gcode.RAPID]
        aside = np.clip(0.5 * (low - tip), 0.0, 0.3)
        height = gcode._surface_below(P + inwards * aside[:, None], a, b, tool)
        less = (low > tip + 0.03) & (aside - (level - height) * slope > 0.02)
        x0, y0, x1, y1 = region.cs.bounds()
        X, Y = np.meshgrid(np.linspace(x0 - 1, x1 + 1, 90), np.linspace(y0 - 1, y1 + 1, 90))
        Q = np.vstack((np.column_stack((X.ravel(), Y.ravel())), P - 0.03 * inwards, P + 0.03 * inwards,
                       *(np.array(loop).mean(0)[None] for loop in region.polygons())))
        deep = np.maximum(level - gcode._surface_below(Q, a, b, tool), 0.0)
        away = paths._to_edges(Q, region.edges)
        beside = np.where(deep > 1e-3, deep * slope - np.where(region.contains(Q), away, -away), 0.0)
        return float(size[less].sum()), float(beside.max())

    def said(self, code):
        return " / ".join(text for _, c, text in self.path["messages"] if c == code)

    # ── chamfer ──────────────────────────────────────────────────────────────
    def test_sharp_outline_is_an_exact_offset(self):
        """1 mm at 90 degrees, tip 0.3 below it: 1.3 deep, tip 0.1 + 0.3 = 0.4 mm outside, corners arcs of 0.4."""
        path = self.make([T.prism(0, 20, ("rect", 0, 0, 60, 40))], vbit(), "chamfer", EDGES, width=1.0)
        self.assertAlmostEqual(self.lowest(), 18.7, places=6)
        self.assertEqual(self.codes(), [("warning", "solid")])
        arcs = [m for m in path["moves"] if m[0] == "arc" and (m[4], m[5]) in ((0, 0), (60, 0), (60, 40), (0, 40))]
        self.assertTrue(all(abs(math.dist(m[1:3], m[4:6]) - 0.4) < 1e-6 for m in arcs) and len(arcs) >= 4)
        self.assertIn("cuts a chamfer of 1 mm into edges that are sharp in the part (200 mm)", self.said("solid"))

    def test_only_the_strip_may_be_cut(self):
        self.make([T.prism(0, 20, ("rect", 0, 0, 60, 40))], vbit(), "chamfer", EDGES, width=1.0)
        self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] - 0.1, *m[4:]) for m in self.path["moves"]]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("error", "gouge"), self.codes())

    def test_floor_near_the_edge_lifts_the_tip(self):
        block = T.prism(0, 20, ("rect", 0, 0, 60, 40))
        self.make([T.cut(block, T.prism(18.8, 21, ("round", 10, 8, 50, 32, 4)))], vbit(), "chamfer",
                  [{"kind": "edges"}], width=1.0)
        self.assertAlmostEqual(max(z for z in {round(m[3], 4) for m in self.path["moves"]} if z < 19), 18.85, places=4)
        self.assertEqual(self.codes(), [("warning", "solid")])

    def test_other_side_of_a_slot_is_left_out(self):
        """2 rho + width = 2 * 0.4 + 1 = 1.8 mm is the narrowest slot of which one side alone can be cut."""
        for size, whole in ((2.0, True), (1.6, False)):
            block = T.prism(0, 20, ("rect", 0, 0, 60, 40))
            part = T.cut(block, T.prism(10, 21, ("rect", 20, -1, 20 + size, 41)))
            sketch = polygons(rect(20, 0, 0, 40))
            self.make([part], vbit(), "chamfer", SKETCH, sketch=sketch, width=1.0)
            self.assertEqual("left out" in self.said("blocked"), not whole, (size, self.path["messages"]))
            self.assertNotIn(("error", "gouge"), self.codes())

    def test_chamfer_of_the_part_is_used(self):
        """0.8 mm x 45 degrees modelled on a block: no question, Width does not count."""
        block = T.prism(0, 20, ("rect", 0, 0, 60, 40))
        part = with_chamfer(block, 20, 0.8)
        self.make([part], vbit(), "chamfer", EDGES, width=3.0)
        self.assertAlmostEqual(self.lowest(), 18.9, places=3)
        self.assertEqual(self.codes(), [])
        self.assertIn("The chamfer of the part is used: 0.8 mm wide, 0.8 mm high", self.said("modelled"))
        self.make([part], vbit(60.0), "chamfer", EDGES)
        self.assertIn("The part has a chamfer of 90° (full angle) near x ", self.said("angle"))
        self.assertIn("the tool makes 60°: take a tool of 90°, or pick only", self.said("angle"))
        self.assertEqual(self.path["moves"], [])

    # ── engrave ──────────────────────────────────────────────────────────────
    def test_open_and_closed_lines(self):
        sketch = polygons(rect(30, 10, 50, 30))
        v = [cad.Vertex(*p) for p in ((5, 5), (15, 5), (15, 25))]
        c, e = cad.Vertex(15, 30), cad.Vertex(15, 35)
        sketch.vertices += [*v, c, e]
        sketch.segments += [cad.Segment(v[0], v[1]), cad.Segment(v[1], v[2])]
        sketch.arcs.append(cad.Arc(c, v[2], e))
        path = self.make([BOX], vbit(60.0, 6.0, 0.1), "engrave", SKETCH, sketch=sketch, depth=0.3)
        self.assertAlmostEqual(self.lowest(), 19.7, places=6)
        self.assertEqual(self.codes(), [("warning", "solid")])
        self.assertTrue(any(m[0] == "arc" and abs(math.dist(m[1:3], m[4:6]) - 5) < 1e-6 for m in path["moves"]))

    def test_v_carve_of_a_bar(self):
        """20 x 4 mm, 60 degrees, sharp: 2 / tan 30 = 3.464 deep; volume of the roof by hand, on the height map."""
        self.make([T.prism(0, 20, ("rect", 0, 0, 60, 40))], vbit(60.0, 6.0, 0.0), "engrave", SKETCH,
                  sketch=polygons(rect(20, 18, 40, 22)), mode="carve")
        self.assertAlmostEqual(self.lowest(), 20 - 2 / math.tan(math.radians(30)), delta=0.01)
        self.assertEqual(self.codes(), [("warning", "solid")])
        sim = gcode.simulate(self.job, [self.path], self.g, 0.1)
        h = 2 / math.tan(math.radians(30))
        inside = (sim.x > 15) & (sim.x < 45)
        volume = (20 - sim.heights[np.ix_((sim.y > 15) & (sim.y < 25), inside)]).sum() * sim.cell ** 2
        self.assertAlmostEqual(volume, 0.5 * 4 * h * 16 + 4 * 4 * h / 3, delta=1.0)
        x, y = np.meshgrid(sim.x, sim.y)
        d = np.minimum(np.minimum(x - 20, 40 - x), np.minimum(y - 18, 22 - y))
        ideal = 20 - np.maximum(d, 0) / math.tan(math.radians(30))
        near = (x > 10) & (x < 50) & (y > 10) & (y < 30)
        self.assertGreater(float((sim.heights - ideal)[near].min()), -0.012)
        self.assertLess(float((sim.heights - ideal)[near].max()), 0.03)

    def test_largest_depth_leaves_a_bottom_and_says_so(self):
        """1 mm deep with 60 degrees: cap 0.5774; the bottom left is (20 - 1.155) x (4 - 1.155) = 53.6 mm2 less the way
        of the tip"""
        self.make([T.prism(0, 20, ("rect", 0, 0, 60, 40))], vbit(60.0, 6.0, 0.0), "engrave", SKETCH,
                  sketch=polygons(rect(20, 18, 40, 22)), mode="carve", max_depth=1.0)
        self.assertAlmostEqual(self.lowest(), 19.0, places=6)
        self.assertIn("The widest place is 4.0", self.said("rest"))
        self.assertIn("needs a depth of 3.4", self.said("rest"))
        self.assertIn("Largest depth allows 1.00 mm", self.said("rest"))
        rest = (20 - 4 * math.tan(math.radians(30))) * (4 - 4 * math.tan(math.radians(30)))
        self.assertIn(f"{rest:.1f} mm² stay uncut in the middle", self.said("rest"))
        # a groove along each side, and nothing but a ridge between them
        self.make([BOX], vbit(60.0, 6.0, 0.1), "engrave", SKETCH, sketch=polygons(rect(5, 10, 55, 21)), mode="carve")
        self.assertIn("a ridge stays in the middle, lower than the surface. The widest place is 11.00 mm",
                      self.said("rest"))

    def test_thin_part_limits_the_depth(self):
        path = self.make([T.prism(0, 2, ("rect", 0, 0, 60, 40))], vbit(60.0, 6.0, 0.0), "engrave", SKETCH,
                         sketch=polygons(rect(20, 18, 40, 22)), mode="carve")
        self.assertAlmostEqual(self.lowest(), 0.3, places=6)
        self.assertIn("the thickness of the part allows 1.70 mm", self.said("rest"))
        self.assertEqual(self.codes("rest"), [("warning", "solid")])
        path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] - 0.4, *m[4:]) for m in path["moves"]]
        self.found = gcode.check(self.job, [path], self.g)
        self.assertIn(("error", "through"), self.codes())

    def test_beside_over_a_hole_and_beside_a_wall(self):
        self.make([T.prism(0, 20, ("rect", 0, 0, 60, 40))], vbit(60.0, 6.0, 0.0), "engrave", SKETCH,
                  sketch=polygons(rect(100, 18, 120, 22)), mode="carve")
        self.assertIn("lies completely beside the part", self.said("beside"))
        block = T.prism(0, 20, ("rect", 0, 0, 60, 40))
        self.make([T.cut(block, T.prism(-1, 21, ("circle", 30, 20, 5)))], vbit(60.0, 6.0, 0.0), "engrave", SKETCH,
                  sketch=polygons(rect(20, 18, 40, 22)), mode="carve")
        self.assertIn("left out", self.said("blocked"))
        self.assertNotIn("error", {severity for severity, _ in self.codes()})

    # ── a chamfer and what stands beside or below it ─────────────────────────
    def test_every_library_cone_beside_a_step(self):
        """a step of 1.5 mm across the block: all edges, also with a wall flush with the edge"""
        step = T.cut(BOX, T.prism(18.5, 21, ("rect", -1, -1, 20, 41)))
        for diameter, angle, tip in LIBRARY:
            with self.subTest(tool=(diameter, angle, tip)):
                self.make([step], vbit(angle, diameter, tip), "chamfer", EDGES, width=0.5)
                self.assertTrue(self.path["moves"])
                self.assertEqual(self.codes("solid", "blocked"), [])

    def test_wall_flush_with_the_edge(self):
        for thick in (1.5, 2.2):
            for width in (1.0, 1.4):
                with self.subTest(thick=thick, width=width):
                    part = T.cut(BOX, T.prism(15, 21, ("rect", -1, thick, 61, 41)))
                    self.make([part], vbit(), "chamfer", EDGES, width=width)
                    self.assertEqual(self.codes("solid", "blocked", "flute_length"), [])

    def test_random_steps(self):
        rng, cut = random.Random(5), 0
        for number in range(40):
            holes = []
            for _ in range(rng.randint(1, 3)):
                z, x, y = rng.uniform(13, 19.4), rng.uniform(0, 45), rng.uniform(0, 30)
                holes.append(T.prism(z, 21, ("circle", x, y, rng.uniform(1.5, 8)) if rng.random() < 0.5 else
                                     ("rect", x, y, x + rng.uniform(4, 20), y + rng.uniform(4, 20))))
            diameter, angle, tip = rng.choice(LIBRARY[:5])
            width = rng.choice((0.3, 0.5, 0.8, 1.2))
            self.make([T.cut(BOX, *holes)], vbit(angle, diameter, tip), "chamfer", EDGES, width=width)
            cut += bool(self.path["moves"])
            self.assertEqual([c for c in self.codes("flute_length") if c[0] == "error"], [], number)
            self.assertNotIn(("warning", "thin"), self.codes(), number)
        self.assertGreater(cut, 30)

    def test_lip_is_not_cut_through(self):
        lip = T.cut(BOX, T.prism(-1, 19, ("rect", 50, -1, 61, 41)))
        self.make([lip], vbit(), "chamfer", EDGES, width=0.8)                 # 0.2 mm stay
        self.assertEqual(self.codes("solid"), [("warning", "through")])
        self.make([lip], vbit(), "chamfer", EDGES, width=0.6)                 # 0.4 mm stay
        self.assertEqual(self.codes("solid"), [])
        for width in (1.5, 3.0):
            self.make([lip], vbit(), "chamfer", EDGES, width=width)
            self.assertIn("too thin below them for a chamfer", self.said("blocked"))
            self.assertEqual(self.codes("solid", "blocked"), [])
            self.make([BOX], vbit(), "chamfer", EDGES, width=width)           # and the check sees it by itself
            self.assertIn(("error", "through"), self.check_on(lip))

    def test_walls_keep_their_height(self):
        fin = T.prism(0, 20, ("rect", 0, 0, 60, 1.5))
        self.make([fin], vbit(), "chamfer", EDGES, width=1.0)
        self.assertIn("the wall is only 1.50 mm thick there, chamfers of 1 mm on both sides would make it lower",
                      self.said("blocked"))
        self.assertEqual(self.path["moves"], [])
        self.make([fin], vbit(), "chamfer", EDGES, width=0.6)
        self.assertEqual(self.codes("solid"), [])
        # one side each in two operations: only the check can know
        for width, codes in ((0.6, []), (1.0, [("warning", "thin")])):
            sides = [("A", polygons(rect(0, -5, 60, 0))), ("B", polygons(rect(0, 1.5, 60, 6)))]
            job = T.make_job([fin], [vbit()], sketches=sides, margin=(5, 5, 5, 5, 0, 0))
            job["material"], g = "Hardwood", paths.PartGeometry(job)
            made = [paths.generate(job, T.operation(job, "chamfer", [{"kind": "sketch", "name": name, "loop": None}],
                                                    width=width), g) for name, _ in sides]
            self.assertTrue(all(p["moves"] for p in made))
            self.found = gcode.check(job, made, g)
            self.assertEqual(self.codes("solid"), codes)

    def test_deburring_is_no_narrow_chamfer(self):
        for part in (BOX, T.prism(0, 10, ("round", 0, 0, 280, 180, 8))):
            for diameter, angle, tip in LIBRARY[1:5]:
                for width in (0.1, 0.15, 0.2, 0.3):
                    self.make([part], vbit(angle, diameter, tip), "chamfer", EDGES, width=width)
                    self.assertEqual(self.codes(), [("warning", "solid")], (diameter, tip, width))
        # but one that is too high says so
        self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] + 0.1, *m[4:]) for m in self.path["moves"]]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("warning", "outline"), self.codes())

    def test_speed_from_the_width_that_is_cut(self):
        part = with_chamfer(BOX, 20, 3.0)
        path = self.make([part], vbit(90.0, 10.0, 2.0), "chamfer", EDGES, width=0.5)
        self.assertAlmostEqual(path["width"], 2 * (1 + 3.3), places=2)
        self.assertAlmostEqual(path["speed"], 300e3 / math.pi / path["width"], delta=2)
        path = self.make([BOX], vbit(90.0, 10.0, 2.0), "chamfer", EDGES, width=0.5, tip_below=2.0)
        self.assertAlmostEqual(path["width"], 2 * (1 + 2.5), places=2)
        self.assertAlmostEqual(path["speed"], 300e3 / math.pi / path["width"], delta=2)

    def test_the_tip_stays_out_of_the_table(self):
        plate = T.prism(0, 2, ("rect", 0, 0, 60, 40))
        self.make([plate], vbit(), "chamfer", EDGES, width=1.0, tip_below=1.4)
        self.assertIn("0.40 mm below the stock, into the table: 1.00 mm are possible here", self.said("tool"))
        self.make([T.prism(0, 1.1, ("rect", 0, 0, 60, 40))], vbit(), "chamfer", EDGES, width=1.0)
        self.assertGreaterEqual(self.lowest(), -1e-9)

    # ── stock above ──────────────────────────────────────────────────────────
    def test_the_advice_for_the_tip_works(self):
        """on a thin part the table is nearer than the end of the cone; the value of the message is never rounded up"""
        for high, tool, width, entered in ((2.0, vbit(60, 6, 0.1), 0.4, 6.0), (0.54, vbit(60, 6, 0.1), 0.216, 1.0),
                                           (0.54, vbit(60, 6, 0.1), 0.216, 6.0), (6.0, vbit(90, 6, 0.1), 0.5, 5.0)):
            sheet = T.prism(0, high, ("rect", 0, 0, 60, 40))
            self.make([sheet], tool, "chamfer", EDGES, width=width, tip_below=entered)
            advice = re.search(r"Enter ([\d.]+) or less|table: ([\d.]+) mm are", self.said("tool"))
            self.assertTrue(advice, (high, entered, self.said("tool")))
            self.assertNotIn("0.00 mm below", self.said("tool"))
            self.make([sheet], tool, "chamfer", EDGES, width=width, tip_below=float(advice.group(1) or advice.group(2)))
            self.assertEqual(self.said("tool"), "", (high, entered))
            self.assertTrue(self.path["moves"])

    def test_stock_above_the_part(self):
        bar, frame = polygons(rect(10, 10, 50, 15.8)), polygons(rect(10, 10, 50, 30))
        for tool, kind, refs, more in ((vbit(90, 6, 1), "chamfer", EDGES, {"width": 2.0}),
                                       (vbit(60, 6, 0.1), "engrave", SKETCH, {"mode": "carve", "sketch": bar}),
                                       (vbit(60, 6, 0.1), "engrave", SKETCH, {"depth": 4.5, "sketch": frame})):
            self.make([BOX], tool, kind, refs, **more)
            self.assertEqual(self.codes("solid"), [], kind)
            self.make([BOX], tool, kind, refs, margin=(5, 5, 5, 5, 0, 1), **more)
            self.assertIn("1 mm of stock lies above it", self.said("stock"))
            self.assertIn("Put a Face operation before this one, or set Above Z+", self.said("stock"))
            self.assertEqual(self.path["moves"], [])

    # ── engraving beside walls and over hollows ──────────────────────────────
    def test_v_carve_beside_a_wall_higher_than_the_cone(self):
        for deep in (5, 6, 8):
            for gap in (0.5, 1.5, 2.5):
                part = T.cut(BOX, T.prism(20 - deep, 21, ("rect", 10, 5, 50, 35)))
                tool = vbit(60, 6, 0.1)
                job = T.make_job([part], [tool, T.flat_tool(3, data={"Hardwood": {"vc": 300, "fz": 0.01}})],
                                 sketches=[("S", polygons(rect(20, 5 + gap, 40, 8 + gap)))], margin=(5, 5, 5, 5, 0, 0))
                job["material"], g = "Hardwood", paths.PartGeometry(job)
                op = T.operation(job, "engrave", SKETCH, mode="carve", surface="value", level=float(deep))
                path = paths.generate(job, op, g)
                self.assertTrue(any(m[1] == "blocked" for m in path["messages"]), (deep, gap))
                if path["moves"]:
                    found = {p["code"] for p in gcode.check(job, [path], g) if p["severity"] == "error"}
                    # (the pocket is not cut here)
                    self.assertEqual(found - {"flute_length", "pass_depth"}, set(), (deep, gap))

    def test_hollows_beside_the_line(self):
        plate, line = T.prism(0, 10, ("rect", 0, 0, 100, 40)), polygons(rect(-20, 20, 120, 60))
        flat = T.flat_tool(3, data={"Hardwood": {"vc": 300, "fz": 0.01}})
        for tool, depth, y in ((flat, 1.5, 21.0), (vbit(90, 6, 0.1), 2.0, 20.2)):
            hollow = T.cut(plate, T.prism(-1, 9.0, ("rect", 5, y, 95, 39)))
            self.make([hollow], tool, "engrave", SKETCH, sketch=line, depth=depth)
            self.assertIn("the part is only 1.00 mm thick there", self.said("through"))
            self.assertEqual(self.path["moves"], [])
            self.make([plate], tool, "engrave", SKETCH, sketch=line, depth=depth)
            self.assertIn(("error", "through"), self.check_on(hollow))
        self.make([plate], flat, "engrave", SKETCH, sketch=line, depth=0.8)
        self.assertIn(("warning", "through"), self.check_on(T.cut(plate, T.prism(-1, 9.0, ("rect", 5, 21, 95, 39)))))

    def test_a_wall_across_the_line_is_guarded(self):
        """what stands above the engraved face is not allowed to be cut, whatever a toolpath says"""
        low = T.prism(0, 10, ("rect", 0, 0, 100, 40))
        wall = T.cut(T.prism(0, 13, ("rect", 0, 0, 100, 40)), T.prism(10, 14, ("rect", -1, -1, 50, 41)),
                     T.prism(10, 14, ("rect", 51, -1, 101, 41)))
        flat = T.flat_tool(3, data={"Hardwood": {"vc": 300, "fz": 0.01}})
        for tool, more in ((flat, {"depth": 0.5}), (vbit(90, 6, 0.1), {"depth": 0.5}),
                           (vbit(60, 6, 0.1), {"mode": "carve"})):
            for part, own in ((low, False), (wall, True)):
                self.make([part], tool, "engrave", SKETCH, sketch=polygons(rect(20, 15, 80, 18)), surface="value",
                          level=3.0 if own else 0.0, **more)
                if own:
                    self.assertIn("left out", self.said("blocked"))
                    self.assertNotIn(("error", "gouge"), self.codes())
                else:
                    self.assertIn(("error", "gouge"), self.check_on(wall), more)

    # ── what is engraved ─────────────────────────────────────────────────────
    def test_seen_from_behind(self):
        letter = polygons([(0, 0), (10, 0), (10, 3), (3, 3), (3, 16), (0, 16)])
        beside = "Engraved on the top of the part: the sketch 'S' lies on no face that is up now."
        for z, up, more, said in ((-10, "+Z", {"depth": 0.3}, False), (-10, "-Z", {"depth": 0.3}, True),
                                  (0, "-Z", {"mode": "carve"}, True)):
            self.make([T.prism(z, z + 10, ("rect", -20, -20, 30, 30))], vbit(60, 6, 0.1), "engrave", SKETCH,
                      sketch=letter, up=up, **more)
            self.assertEqual("letters come out mirrored" in self.said("mirrored"), said, (z, up))
            self.assertEqual(self.said("surface"), beside if z == -10 and up == "-Z" else "")
            self.assertEqual(("warning", "mirrored") in self.codes(), said)

    def moves(self):
        return [m[:4] for m in self.path["moves"]]

    def test_contours_of_one_sketch_are_one_area(self):
        plate = T.prism(0, 12, ("rect", 0, 0, 120, 80))
        letter = text("O", 24.0)
        self.make([plate], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=letter, mode="carve")
        whole = self.moves()
        for picked in ((0,), (0, 1), (1, 0)):
            refs = [{"kind": "sketch", "name": "S", "loop": k} for k in picked]
            self.make([plate], vbit(60, 6, 0.1), "engrave", refs, sketch=letter, mode="carve")
            self.assertEqual(self.moves(), whole, picked)
            self.assertEqual(self.said("solid").count("cuts"), 1)

    def test_only_the_drawn_shape_is_allowed(self):
        """the checks trust the region of an engraving: compared with the sketch itself here"""
        letter = text("OK", 20.0, 40.0, 30.0)
        plate = T.prism(0, 12, ("rect", 0, 0, 120, 80))
        for mode, grown in (("carve", 0.01), ("line", 0.5 * paths.groove_width(vbit(60, 6, 0.1), 0.3) + 0.02)):
            self.make([plate], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=letter, mode=mode, depth=0.3)
            drawn = self.g.resolve(dict(SKETCH[0]), self.job)["region"]
            for item in self.path["allowed"]:
                region = paths.Region(paths._cross_section([np.asarray(p) for p in item["region"]]))
                self.assertLess(region.minus(drawn.offset(grown)).area, 1e-3, mode)

    def test_only_the_text_of_a_sign(self):
        plate, frame = T.prism(0, 12, ("rect", 0, 0, 120, 80)), rect(15, 20, 105, 60)
        self.make([plate], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=text("OK", 20.0), mode="carve")
        alone = self.moves()
        sign = text("OK", 20.0, 60.0, 40.0, frame)
        only_text = [{"kind": "sketch", "name": "S", "loop": "text"}]
        self.make([plate], vbit(60, 6, 0.1), "engrave", only_text, sketch=sign, mode="carve")
        self.assertEqual(self.moves(), alone)
        self.assertEqual(self.codes("solid"), [])
        self.make([plate], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=sign, mode="carve")
        self.assertIn("To carve the letters choose 'Only the text'", self.said("letters"))
        self.make([plate], vbit(60, 6, 0.1), "engrave", only_text, sketch=polygons(frame), mode="carve")
        self.assertIn("has no text any more", self.said("geometry"))

    def test_small_text_on_a_small_and_a_large_board(self):
        for size in (4.0, 6.0):
            found = []
            for x, y in ((60, 20), (300, 200)):
                self.make([T.prism(0, 12, ("rect", 0, 0, x, y))], vbit(60, 6, 0.1), "engrave", SKETCH,
                          sketch=text("SimpleCAD", size, 30.0, 10.0), mode="carve")
                found.append(self.codes())
            self.assertEqual(found, [[("warning", "solid")]] * 2, size)
        # letters that are cut half a tenth too high do not reach their outline any more
        self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] + 0.15, *m[4:]) for m in self.path["moves"]]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("warning", "outline"), self.codes())

    # ── pockets, holes and slots ─────────────────────────────────────────────
    def test_round_holes(self):
        """arcs around the centre of the hole; the tool centre is 0.1 + 0.3 mm beside a chamfer of 0.3 mm"""
        for d in (2.0, 3.0, 6.0):
            path = self.make([T.cut(BOX, T.prism(-1, 21, ("circle", 30, 20, d / 2)))], vbit(), "chamfer", SKETCH,
                             sketch=T.sketch(("circle", 30, 20, d / 2)), width=0.3)
            self.assertEqual(self.codes(), [("warning", "solid")], d)
            arcs = [m for m in path["moves"] if m[0] == "arc" and math.dist(m[4:6], (30, 20)) < 1e-6 and m[3] < 19.41]
            self.assertTrue(arcs and all(abs(math.dist(m[1:3], (30, 20)) - (d / 2 - 0.4)) < 1e-3 for m in arcs), d)

    def test_shallow_pocket(self):
        """a chamfer of 1 mm needs a wall of 1.05 mm above the floor"""
        rim = T.sketch(("round", 10, 8, 50, 32, 4))
        for deep, made in ((1.2, True), (0.8, False)):
            part = T.cut(BOX, T.prism(20 - deep, 21, ("round", 10, 8, 50, 32, 4)))
            self.make([part], vbit(), "chamfer", SKETCH, sketch=rim, width=1.0)
            self.assertEqual(bool(self.path["moves"]), made, deep)
            self.assertEqual("the wall below them is lower than the chamfer (1 mm)" in self.said("blocked"), not made)
            self.assertNotIn("error", {severity for severity, _ in self.codes()} if made else ())

    def test_both_sides_of_a_slot(self):
        """what one side takes away is not in the way of the other one"""
        for size in (2.0, 1.7, 1.5):
            part = T.cut(BOX, T.prism(-1, 21, ("rect", 20, -1, 20 + size, 41)))
            self.make([part], vbit(), "chamfer", EDGES, width=1.0)
            self.assertEqual(self.said("blocked"), "", size)
            self.assertEqual(self.codes(), [("warning", "solid")], size)

    def test_hole_too_small_for_a_blunt_tool(self):
        """a chamfer mill does not cut in its centre: one hole without room for a ramp must not cost the other edges"""
        part = T.cut(BOX, T.prism(-1, 21, ("circle", 30, 20, 1)), T.prism(-1, 21, ("circle", 45, 20, 3)))
        mill = vbit(90, 6, 1.0)
        path = self.make([part], mill, "chamfer", EDGES, width=0.3)
        self.assertIn("6.3 of 225.1 mm of the edges are left out: there is no room to ramp in there and the tool does "
                      "not cut in its centre, first near x 29.0 y 20.0",
                      self.said("entry"))
        self.assertEqual(self.said("blocked"), "")
        self.assertEqual(self.codes(), [("warning", "entry"), ("warning", "solid")])
        self.assertIn("(219 mm)", self.said("solid"))                        # 200 + 6 pi
        self.assertTrue(all(math.dist(m[1:3], (30, 20)) > 2 for m in path["moves"]))
        # the hole that is left out is not allowed either: a path that cuts it is found out
        chamfer = [m for m in self.make([part], vbit(90, 6, 0.1), "chamfer", EDGES, width=0.3)["moves"]]
        self.make([part], mill, "chamfer", EDGES, width=0.3)
        self.path["moves"], self.path["tool"] = chamfer, vbit(90, 6, 0.1)
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("error", "gouge"), self.codes())
        # alone it is an error
        self.make([part], mill, "chamfer", SKETCH, sketch=T.sketch(("circle", 30, 20, 1)), width=0.3)
        self.assertEqual([m[0] for m in self.path["messages"] if m[1] == "entry"], ["error"])
        self.assertEqual(self.path["moves"], [])

    def test_long_thin_wall(self):
        """edges longer than 200 mm are looked at as closely as short ones"""
        fin = T.prism(0, 20, ("rect", 0, 0, 1000, 1.5))
        self.make([fin], vbit(), "chamfer", EDGES, width=1.0)
        self.assertIn("chamfers of 1 mm on both sides would make it lower", self.said("blocked"))
        self.assertEqual(self.path["moves"], [])
        edge = max(cone.upper_edges(self.g), key=lambda edge: edge.path.length)
        self.assertLessEqual(float(edge.lengths.max()), cone.EDGE_STEP + 1e-9)

    def test_curved_part(self):
        """a ball has no edge; more heights than are looked at one by one give the same chamfer beside it"""
        a = np.linspace(0, math.pi, 400)
        dome = T.prism(-6, 6, ("poly", [(20 + 8 * math.cos(t), 8 * math.sin(t)) for t in a.tolist()]))
        turned = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        part = cad.csg_subtract(T.prism(0, 10, ("rect", 0, 0, 60, 40)), [T.moved(dome, turned, (0, 20, 10))],
                                union=True)
        self.make([part], vbit(), "chamfer", EDGES, width=1.0)
        self.assertGreater(len(np.unique(np.round(self.g.V[:, 2], 3))), cone.MOST_HEIGHTS)
        self.assertAlmostEqual(self.lowest(), 8.7, places=6)
        self.assertEqual(self.codes("solid", "blocked", "flute_length"), [])

    def test_chamfer_on_the_floor_of_a_pocket(self):
        """an island in a pocket: the Pocket before it has taken away what is above, so the cut begins lower"""
        ring = T.cut(T.prism(15, 21, ("rect", 5, 5, 55, 35)), T.prism(14, 18, ("rect", 25, 15, 35, 25)))
        part, refs = T.cut(BOX, ring), [{"kind": "sketch", "name": "S", "loop": None}]
        mill = T.flat_tool(6, data={"Hardwood": {"vc": 300, "fz": 0.03}})
        job = T.make_job([part], [vbit(90, 6, 0.1), mill], sketches=[("S", polygons(rect(25, 15, 35, 25)))],
                         margin=(5, 5, 5, 5, 0, 0))
        job["material"], g = "Hardwood", paths.PartGeometry(job)
        pocket = T.operation(job, "pocket", T.floor_refs(job, g, 15.0) + T.floor_refs(job, g, 18.0, (30, 20)))
        chamfer = T.operation(job, "chamfer", refs, width=0.5)
        made = [paths.generate(job, op, g) for op in (pocket, chamfer)]
        self.assertTrue(all(path["moves"] for path in made), [path["messages"] for path in made])
        self.assertEqual([p for p in gcode.check(job, made, g) if p["severity"] == "error"], [])
        key = made[1]["key"]
        pocket["stock_to_leave"] = 1.0                       # (then it is another cut)
        self.assertNotEqual(paths.operation_key(job, chamfer), key)

    def test_sharp_edge_beside_a_chamfer_of_the_part(self):
        """where the sharp edge ends the slope of the other chamfer begins as narrow as a hair: the cone keeps off it"""
        for size in (0.3, 3.0):
            for most in (1, 2):
                part = with_chamfer(BOX, 20, size, most)
                for tool in (vbit(), vbit(90, 6, 1.0), vbit(90, 10, 2.0)):
                    for width in (0.3, 1.0, 1.5):
                        self.make([part], tool, "chamfer", EDGES, width=width)
                        # ("tool": the chamfer of the part can be too high for it)
                        self.assertEqual(self.codes("solid", "blocked", "tool"), [], (size, most, tool["diameter"], width))
                        self.assertIn("cuts a chamfer of", self.said("solid"))

    def test_a_pocket_with_some_chamfered_edges(self):
        """where the chamfer of the part ends at a sharp wall the tool stops before it, and what stays is named"""
        for right in (50.0, 43.79):
            opening = T.cut(T.prism(0, 20, ("rect", 0, 0, 70, 50)), T.prism(14, 99, ("rect", 20, 15, right, 35)))
            edges = sorted((e for e in cad.mesh_edge_chains(*opening) if e["convex"] and 14 < e["mid"][1] < 36 and
                            19 < e["mid"][0] < 51 and min(p[2] for p in e["P"]) > 19), key=lambda e: tuple(e["mid"]))
            self.assertEqual(len(edges), 4)
            for size, count in ((1.0, 1), (1.5, 1), (1.5, 2), (0.5, 1), (1.5, 4)):
                part = cad.apply_edge_feature(opening, {"type": "chamfer", "length": size, "edges": [
                    {"faces": e["faces"], "mid": list(e["mid"])} for e in edges[:count]]})[0]
                for tool, width in ((vbit(90, 6, 0.1), 0.2), (vbit(90, 6, 0.1), 0.5), (vbit(), 0.2), (vbit(), 0.5),
                                    (vbit(90, 6, 1.0), 0.2)):
                    self.make([part], tool, "chamfer", EDGES, width=width)
                    what = right, size, count, tool["tip_width"], width
                    self.assertEqual(self.codes("solid", "blocked", "entry"), [], what)
                    if width < size and count < 4:           # (else its neighbour is cut back just as far)
                        self.assertIn("it ends at a wall there", self.said("blocked"), what)
                    # the middle of the slope up to 2.5 mm before the wall: the chamfer is not given up
                    kind, _, a, b = gcode._Moves(self.path).pieces(0.003)
                    a, b = a[kind != gcode.RAPID], b[kind != gcode.RAPID]
                    places = np.column_stack((np.full(9, 20.0 - size / 2), np.linspace(17.5, 32.5, 9)))
                    height = gcode._surface_below(places, a, b, tool)
                    self.assertLess(np.abs(height - (20.0 - size / 2)).max(), 0.03, what)

    def test_chamfers_of_different_width_that_meet(self):
        """each one is cut down its own slope, and nothing of them is left out without a word"""
        plate, open_ = (0, 0, 70, 50), T.cut(T.prism(0, 20, ("rect", 0, 0, 70, 50)),
                                             T.prism(12, 99, ("rect", 20, 15, 50, 35)))
        for part, (x0, y0, x1, y1), side in ((T.prism(0, 20, ("rect", *plate)), plate, 1), (open_, (20, 15, 50, 35), -1)):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            middles = ((x0, y, 1, 0), (x, y0, 0, 1), (x1, y, -1, 0), (x, y1, 0, -1))
            for sizes in ((1.5, 1.5, 1.5, 0.5), (1, 1, 0.5, 0.5), (2, 1, 1, 1), (1, 0.8, 1, 0.8), (2, 1.5, 1.5, 1.5),
                          (1, 0.5, None, None), (1, 0.5, 1.5, 2)):
                made = part
                for size in sorted({size for size in sizes if size}, reverse=True):
                    picked = [(px, py, 20) for (px, py, _, _), own in zip(middles, sizes) if own == size]
                    edges = cad.mesh_edge_chains(*made)
                    made = cad.apply_edge_feature(made, {"type": "chamfer", "length": size, "edges": [
                        {"faces": e["faces"], "mid": list(e["mid"])} for e in
                        (min(edges, key=lambda e: math.dist(e["mid"], p)) for p in picked)]})[0]
                for tool in (vbit(90, 6, 0.1), vbit(90, 10, 2.0)):
                    self.make([made], tool, "chamfer", EDGES, width=0.5)
                    what = side, sizes, tool["diameter"]
                    self.assertEqual(self.codes("solid", "blocked"), [], what)
                    kind, _, a, b = gcode._Moves(self.path).pieces(0.003)
                    a, b = a[kind != gcode.RAPID], b[kind != gcode.RAPID]
                    for (px, py, nx, ny), size in zip(middles, sizes):
                        if size:
                            shift = side * size / 2
                            height = gcode._surface_below(np.array([(px + nx * shift, py + ny * shift)]), a, b, tool)[0]
                            self.assertAlmostEqual(height, 20 - size / 2, delta=0.03, msg=(what, size))
                            self.assertIn(f"{size:g} mm wide, {size:g} mm high", self.said("modelled"), what)

    def test_strips_of_a_chamfer(self):
        """what makes one chamfer, and that every piece of an upper rim has a lower one beside it"""
        def found(part):
            return paths.PartGeometry(T.make_job([part], [vbit()]))
        block = with_chamfer(BOX, 20, 1.0)
        self.assertEqual([(c["low"], c["high"]) for c in cone.modelled_chamfers(found(block))], [(19.0, 20.0)])
        # a round corner whose two rims have other facets, and one in facets as coarse as files have them
        both = with_chamfer(T.prism(0, 20, ("round", 0, 0, 60, 40, 2.1)), 20, 1.5)
        coarse = bevelled_plate([coarse_round(0, 0, 60, 40, 8.0, 3)], 20.0, 1.0)
        for part, size in ((both, 1.5), (coarse, 1.0)):
            chamfer, = cone.modelled_chamfers(found(part))
            self.assertAlmostEqual(chamfer["high"] - chamfer["low"], size, delta=0.02)
        # the chamfer of one side of a pocket goes on into the solid beyond the corners: that is no lower rim
        opening = T.cut(T.prism(0, 20, ("rect", 0, 0, 70, 50)), T.prism(14, 99, ("rect", 20, 15, 50, 35)))
        edge = min(cad.mesh_edge_chains(*opening), key=lambda e: math.dist(e["mid"], (20, 25, 20)))
        part = cad.apply_edge_feature(opening, {"type": "chamfer", "length": 1.0, "edges": [
            {"faces": edge["faces"], "mid": list(edge["mid"])}]})[0]
        chamfer, = cone.modelled_chamfers(found(part))
        self.assertTrue(((chamfer["lower"][:, [1, 3]] > 14.99) & (chamfer["lower"][:, [1, 3]] < 35.01)).all())
        self.assertTrue(((chamfer["upper"][:, [1, 3]] > 13) & (chamfer["upper"][:, [1, 3]] < 37)).all())

    def test_the_reason_of_an_edge_that_is_left_out(self):
        step = T.cut(BOX, T.prism(19.7, 21, ("rect", -1, -1, 10, 41)))
        self.make([step], vbit(90, 6, 0.1), "chamfer", EDGES, width=0.5)
        self.assertIn("the wall below them is lower than the chamfer (0.5 mm)", self.said("blocked"))
        self.assertNotIn("sloping", self.said("blocked"))
        self.make([with_chamfer(BOX, 20, 0.8)], vbit(60, 6, 0.1), "chamfer", EDGES, width=0.5)
        self.assertEqual(self.said("blocked"), "")
        self.assertRegex(self.said("angle"), r"near x -?[\d.]+ y .* pick only the edges you want")
        self.make([self.leaning(20)], vbit(90, 6, 1.0), "chamfer", EDGES, width=0.5)
        self.assertIn("rounded or sloping, and that is no chamfer the program recognises", self.said("blocked"))

    def test_tiny_pieces_between_chamfers_are_no_loss(self):
        """a tenth of a millimetre stays of an edge between two chamfers of the part"""
        P = np.array([(20.0, 16.0), (50.0, 14.0), (36.0, 38.0)])
        opening = T.cut(T.prism(0, 20, ("rect", 0, 0, 70, 50)), T.prism(12, 99, ("poly", [tuple(p) for p in P])))
        edges = cad.mesh_edge_chains(*opening)
        for picked in ((0, 1), (1, 2), (2, 0)):
            middles = [(*((P[k] + P[(k + 1) % 3]) / 2), 20) for k in picked]
            part = cad.apply_edge_feature(opening, {"type": "chamfer", "length": 0.6, "edges": [
                {"faces": e["faces"], "mid": list(e["mid"])} for e in
                (min(edges, key=lambda e: math.dist(e["mid"], p)) for p in middles)]})[0]
            self.make([part], vbit(90, 6, 0.1), "chamfer", EDGES, width=0.5)
            self.assertEqual(self.codes("solid", "blocked"), [])
            self.assertNotIn("too narrow", self.said("blocked"), picked)

    def test_a_slope_that_no_cone_can_cut(self):
        """the message names the place and the way out"""
        self.make([with_chamfer(T.prism(0, 30, ("rect", 0, 0, 60, 40)), 30, 8.0)], vbit(90, 6, 0.1), "chamfer", EDGES)
        self.assertIn("The chamfer the part has near x ", self.said("tool"))
        self.assertIn("pick only the edges you want", self.said("tool"))

    # ── letters ──────────────────────────────────────────────────────────────
    def test_a_line_of_letters(self):
        """17 letters of 12 mm on the height map: nothing beside the outline, nothing deeper than the ideal groove"""
        plate = T.prism(0, 12, ("rect", 0, 0, 160, 40))
        started = time.process_time()
        path = self.make([plate], vbit(60, 6, 0.1), "engrave", SKETCH, mode="carve",
                         sketch=text("SimpleCAD V-carve", 12.0, 20.0, 20.0))
        self.assertLess(time.process_time() - started, 30.0)
        self.assertEqual(self.codes(), [("warning", "solid")])
        self.assertLess(len(path["moves"]), 5000)
        sim = gcode.simulate(self.job, [path], self.g, 0.1)
        region, (x, y) = self.g.resolve(dict(SKETCH[0]), self.job)["region"], np.meshgrid(sim.x, sim.y)
        cut = sim.heights < 12 - 1e-6
        P = np.column_stack((x[cut], y[cut]))
        away = paths._to_edges(P, region.edges, 5.0)
        inside = region.contains(P)
        self.assertLess(float(away[~inside].max(initial=0.0)), 0.015)
        ideal = 12 - away[inside] / math.tan(math.radians(30))
        self.assertLess(float((ideal - sim.heights[cut][inside]).max()), 0.02)

    def test_letters_on_the_floor_of_a_pocket(self):
        part = T.cut(T.prism(0, 20, ("rect", 0, 0, 120, 60)), T.prism(15, 21, ("round", 10, 10, 110, 50, 5)))
        mill = T.flat_tool(6, data={"Hardwood": {"vc": 300, "fz": 0.03}})
        job = T.make_job([part], [vbit(60, 6, 0.1, flute_length=5.0), mill],
                         sketches=[("S", text("Pocket", 12.0, 30.0, 30.0))], margin=(5, 5, 5, 5, 0, 0))
        job["material"], g = "Hardwood", paths.PartGeometry(job)
        pocket = T.operation(job, "pocket", T.floor_refs(job, g, 15.0))
        carve = T.operation(job, "engrave", SKETCH, mode="carve", surface="value", level=5.0)
        made = [paths.generate(job, op, g) for op in (pocket, carve)]
        self.assertGreater(len(made[1]["moves"]), 500)
        self.assertEqual({p["code"] for p in gcode.check(job, made, g) if p["severity"] == "error"}, set())
        self.assertLessEqual(max(m[3] for m in made[1]["moves"] if m[0] != "rapid"), 15.0 + 1e-6)
        pocket["enabled"] = False
        alone = paths.generate(job, carve, g)
        self.assertLessEqual({p["code"] for p in gcode.check(job, [alone], g) if p["severity"] == "error"},
                             {"pass_depth", "flute_length"})
        self.assertGreater(max(m[3] for m in alone["moves"] if m[0] != "rapid"), 19.0)

    def test_the_tool_goes_down_with_its_own_angle(self):
        """a ring, 1 mm deep: the first moves of a pass go down to and fro, not steeper than the tool says"""
        for angle in (3.0, 10.0):
            path = self.make([BOX], vbit(60, 6, 0.1, ramp_angle=angle), "engrave", SKETCH, mode="carve", max_depth=1.0,
                             sketch=T.sketch(("circle", 30, 20, 12), ("circle", 30, 20, 4)))
            self.assertEqual(self.codes("rest"), [("warning", "solid")])
            steep, at = [], path["start"]
            for m in path["moves"]:
                if m[0] == "line" and at[2] - m[3] > 1e-6 and math.dist(at[:2], m[1:3]) > 1e-6:
                    steep.append((at[2] - m[3]) / math.dist(at[:2], m[1:3]))
                at = m[1:4]
            self.assertLess(max(steep), 1.01 * math.tan(math.radians(angle)))
            self.assertGreater(max(steep), 0.9 * math.tan(math.radians(angle)))
            self.assertAlmostEqual(self.lowest(), 19.0, places=6)

    def test_round_letters_keep_their_arcs(self):
        path = self.make([BOX], vbit(60, 6, 0.1, ramp_angle=10.0), "engrave", SKETCH, mode="carve", max_depth=1.0,
                         sketch=T.sketch(("circle", 30, 20, 12), ("circle", 30, 20, 4)))
        self.assertEqual(self.codes("rest"), [("warning", "solid")])
        self.assertLess(len(path["moves"]), 80)
        cap = 0.05 + math.tan(math.radians(30))
        radii = {round(math.dist(m[1:3], (30, 20)), 3) for m in path["moves"] if m[0] == "arc" and m[3] < 19.001}
        self.assertEqual(radii, {round(12 - cap, 3), round(4 + cap, 3)})

    def test_horns_between_arcs(self):
        """a crescent: at its two ends an arc that looks outwards leaves no room at all"""
        sketch = cad.Sketch("XY")
        ends, low, high = [cad.Vertex(22, 29), cad.Vertex(38, 29)], cad.Vertex(30, 23), cad.Vertex(30, 35)
        sketch.vertices += [*ends, low, high]
        sketch.arcs += [cad.Arc(low, *ends), cad.Arc(high, *ends)]
        for tool in (vbit(20, 3, 0.2), vbit(60, 6, 0.1), vbit(120, 12, 0.0)):
            path = self.make([BOX], tool, "engrave", SKETCH, sketch=sketch, mode="carve", max_depth=2.0)
            self.assertEqual(self.codes("rest"), [("warning", "solid")], tool["tip_angle"])
            for m in path["moves"]:
                if m[3] < 20 - 1e-6:
                    r = 0.5 * paths.groove_width(tool, 20 - m[3])
                    if r > 0.5 * tool["tip_width"] + 0.01:   # (inside of the lower circle, outside of the upper one)
                        self.assertLess(math.dist(m[1:3], (30, 23)), 10 - r + 0.01)
                        self.assertGreater(math.dist(m[1:3], (30, 35)), 10 + r - 0.01)

    def test_horns_that_end_tangentially(self):
        """yin-yang, comma, spandrel, crescent, circles that touch: the angle at the point is 0, so is the room there. The
        same shapes as islands: there the way goes around the point"""
        def leaf(gap):                                       # (between two circles that cross `gap` mm before they touch)
            e = 5.0 + gap
            x = (225.0 - 100.0 + e * e) / (2 * e)
            y = math.sqrt(225.0 - x * x)
            return ((30 + x, 20 - y), ((30 + e, 20), False)), ((30 + x, 20 + y), ((30, 20), True))
        shapes = {"yin": (((30, 5), ((30, 20), True)), ((30, 35), ((30, 27.5), True)), ((30, 20), ((30, 12.5), False))),
                  "comma": (((45, 20), ((30, 20), True)), ((15, 20), None), ((27, 20), ((36, 20), False))),
                  "spandrel": (((20, 10), None), ((40, 10), ((40, 30), False)), ((20, 30), None)),
                  "crescent": leaf(1e-4), "open crescent": leaf(0.01)}
        frame = rect(5, 2, 55, 38)
        for name, items in shapes.items():
            for number, (diameter, angle, tip) in enumerate(LIBRARY[:3] + LIBRARY[5:]):
                for most, island in ((0.0, False), (0.5, False), (0.5, True)):
                    if island and number % 2:
                        continue
                    sketch = curved(*items)
                    if island:
                        v = [cad.Vertex(*p) for p in frame]
                        sketch.vertices += v
                        sketch.segments += [cad.Segment(a, b) for a, b in zip(v, v[1:] + v[:1])]
                    self.make([BOX], vbit(angle, diameter, tip), "engrave", SKETCH, sketch=sketch, mode="carve",
                              max_depth=most)
                    what = name, diameter, angle, most, island
                    self.assertEqual(self.codes("rest", "stepdown", "outline"), [("warning", "solid")], what)
                    less, beside = self.walls(20.0, most or math.inf)
                    self.assertLess(beside, 0.012, what)
                    self.assertLess(less, 0.5, what)
        for circles in (((30, 20, 15), (35, 20, 10)), ((30, 20, 15), (25, 20, 5), (35, 20, 5)),
                        ((18, 20, 10), (36, 20, 8)), ((30, 20, 15), (34.999, 20, 10))):
            for diameter, angle, tip in LIBRARY[:3] + LIBRARY[6:]:
                self.make([BOX], vbit(angle, diameter, tip), "engrave", SKETCH, mode="carve", max_depth=1.0,
                          sketch=add_circles(cad.Sketch("XY"), *circles))
                self.assertEqual(self.codes("rest", "stepdown", "outline"), [("warning", "solid")], (circles, angle))
                self.assertLess(self.walls(20.0, 1.0)[1], 0.012, (circles, angle))

    def test_room_in_a_horn(self):
        """between two arcs that touch in 0, 0, and outside of them; on both sides of the horn's point there is none"""
        def arc(c, r, a, b, ccw):
            return {"kind": "arc", "c": c, "r": r, "a": a, "b": b, "ccw": ccw}
        horn = [arc((0.0, 7.5), 7.5, (0.0, 15.0), (0.0, 0.0), False), arc((0.0, 15.0), 15.0, (0.0, 0.0), (0.0, 30.0), True),
                {"kind": "line", "a": (0.0, 30.0), "b": (0.0, 15.0)}]
        for outside in (False, True):
            loops = [paths._reversed(horn)] + [[{"kind": "circle", "c": (0.0, 10.0), "r": 60.0, "ccw": True,
                                                 "a": (60.0, 10.0), "b": (60.0, 10.0)}]] if outside else [horn]
            sites = cone._Sites(loops)
            for r, y in ((15.0, 15.0), (7.5, 7.5)):
                s = np.array([0.0, 1e-5, 1e-3, 1e-2, 0.03, 0.3])
                turn = -math.pi / 2 + s / r
                P = np.column_stack((r * np.cos(turn), y + r * np.sin(turn)))
                N = (P - (0.0, y)) / r * (1 if (r == 7.5) != outside else -1)
                room = sites.largest_circles(P, N, 3.0)
                if outside:
                    self.assertGreater(room.min(), 2.99, r)
                else:
                    self.assertLess(room[:5].max(), 2e-5, r)
                    self.assertAlmostEqual(room[5], 0.0015, delta=2e-4)
            self.assertEqual(sites.holds(np.array([(3.0, 0.5), (3.0, 0.1), (3.0, 12.0)]), np.tile((1.0, 0.0), (3, 1))).tolist(),
                             [not outside, outside, outside])
            fans = [k for k, r in enumerate(cone._Outline(loops[0]).data[:, 2])
                    if r == 0 and not cone._Outline(loops[0]).straight[k]]
            self.assertEqual(len(fans) > 0, outside)

    def test_circles_that_nearly_touch(self):
        """polygons of two circles a hair apart overlap: the segments put on them keep the circles as they are"""
        region = paths.Region.from_circles([(50.0, 30.0, 4.9)]).minus(paths.Region.from_circles([(49.54, 29.25, 4.019)]))
        for segs in region.loops:
            for seg, after in zip(segs, segs[1:] + segs[:1]):
                self.assertLess(math.dist(seg["b"], after["a"]), 1e-5)
                if seg["kind"] != "line":
                    self.assertLess(min(math.dist(seg["c"], c) + abs(seg["r"] - r) for c, r in
                                        (((50.0, 30.0), 4.9), ((49.54, 29.25), 4.019))), 0.005)
                    self.assertAlmostEqual(math.dist(seg["a"], seg["c"]), seg["r"], places=5)
                    self.assertAlmostEqual(math.dist(seg["b"], seg["c"]), seg["r"], places=5)

    def test_what_stays_in_wide_places(self):
        """an area in the middle and, elsewhere, a ridge: the number says nothing about that one"""
        ridge, both = polygons(rect(5, 5, 25, 8)), polygons(rect(5, 5, 25, 8), rect(30, 5, 50, 15))
        self.make([BOX], vbit(90, 6, 0.1), "engrave", SKETCH, sketch=ridge, mode="carve", max_depth=1.0)
        self.assertIn("a ridge stays in the middle", self.said("rest"))
        self.make([BOX], vbit(90, 6, 0.1), "engrave", SKETCH, sketch=both, mode="carve", max_depth=1.0)
        self.assertRegex(self.said("rest"), r"[\d.]+ mm² stay uncut in the middle, and in other places a ridge lower than")
        self.make([BOX], vbit(90, 6, 0.1), "engrave", SKETCH, sketch=polygons(rect(30, 5, 50, 15)), mode="carve",
                  max_depth=1.0)
        self.assertNotIn("ridge", self.said("rest"))

    def test_round_groove_that_is_partly_left_out(self):
        """a ring across a step: what is allowed follows its arcs, not the chords between their ends"""
        step = T.cut(BOX, T.prism(15, 21, ("rect", 35, -1, 61, 41)))
        self.make([step], vbit(90, 12, 0.2), "engrave", SKETCH, mode="carve", surface="part", max_depth=0.3,
                  sketch=T.sketch(("circle", 30, 20, 12), ("circle", 30, 20, 4)))
        self.assertTrue(self.path["moves"])
        self.assertIn("left out", self.said("blocked"))
        self.assertEqual(self.codes("rest", "blocked"), [("warning", "solid")])

    # ── what cannot be made ──────────────────────────────────────────────────
    def test_turned_parts(self):
        letter = polygons(rect(20, 10, 40, 14))
        for up, height in (("+Z", 20), ("-Z", 20)):
            for mode in ("line", "carve"):
                self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=letter, up=up, mode=mode, surface="part")
                self.assertTrue(self.path["moves"], (up, mode))
                self.assertNotIn("error", {severity for severity, _ in self.codes()})
        for mode in ("line", "carve"):
            self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=letter, up="+X", mode=mode)
            self.assertIn("is not parallel to the table", self.said("geometry"), mode)
            self.assertEqual(self.path["moves"], [])

    def test_short_line_and_a_tool_that_needs_a_ramp(self):
        sketch = polygons(rect(5, 5, 25, 15))
        ends = [cad.Vertex(30, 5), cad.Vertex(30.7, 5)]
        sketch.vertices += ends
        sketch.segments.append(cad.Segment(*ends))
        mill = T.flat_tool(3, centre_cutting=False, data={"Hardwood": {"vc": 100, "fz": 0.01}})
        path = self.make([BOX], mill, "engrave", SKETCH, sketch=sketch, depth=0.3)
        self.assertIn("0.7 of 60.7 mm of the lines are left out: they are too short to ramp in", self.said("entry"))
        self.assertEqual(self.codes(), [("warning", "entry"), ("warning", "solid")])
        self.assertLess(max(m[1] for m in path["moves"] if m[3] < 20), 26)
        self.assertLess(max(x for item in path["allowed"] for loop in item["region"] for x, _ in loop), 27)

    def test_a_copy_that_cannot_be_trusted(self):
        """damaged, or from a version that kept no open lines"""
        sketch = polygons(rect(20, 10, 40, 14))
        job = T.make_job([BOX], [vbit(60, 6, 0.1)], sketches=[("S", sketch)], margin=(5, 5, 5, 5, 0, 0))
        job["material"] = "Hardwood"
        for change, said in ((lambda copy: copy.update(damaged="its contours are not those that were stored"),
                              "is damaged (its contours are not those that were stored)"),
                             (lambda copy: copy.pop("chains"), "does not know its open lines: press Update")):
            kept = dict(job["sketches"][0])
            change(job["sketches"][0])
            for mode in ("line", "carve"):
                path = paths.generate(job, T.operation(job, "engrave", SKETCH, mode=mode), paths.PartGeometry(job))
                if mode == "carve" and "chains" not in job["sketches"][0]:
                    self.assertTrue(path["moves"])                           # (closed contours are all it needs)
                    continue
                self.assertEqual(path["moves"], [], mode)
                self.assertTrue(any(said in text for _, _, text in path["messages"]), (mode, path["messages"]))
            job["sketches"][0] = kept

    # ── what is left out is named ────────────────────────────────────────────
    def left_out(self):
        """(mm that are left out, mm that were asked for), from the messages"""
        found = [re.search(r"([\d.]+) of ([\d.]+) mm of the edges are left out", text)
                 for severity, _, text in self.path["messages"] if severity in ("warning", "error")]
        found = [tuple(map(float, match.groups())) for match in found if match]
        return round(sum(lost for lost, _ in found), 1), found[0][1] if found else None

    def test_narrow_slots_and_holes_are_named(self):
        """a tool that is wider than the gap has no way in there at all; its edges still count"""
        round_slot = ("round", 20, 15, 40, 16.5, 0.7499)
        around = 2 * (20 - 1.5) + 1.5 * math.pi
        for opening, edge, all_edges in ((round_slot, around, 200 + around),
                                         (("circle", 30, 20, 0.75), 1.5 * math.pi, 200 + 1.5 * math.pi),
                                         (("rect", 20, -1, 21.5, 41), 80.0, 200 - 3 + 80)):
            part = T.cut(BOX, T.prism(-1, 21, opening))
            self.make([part], vbit(90, 6, 1.0), "chamfer", EDGES, width=0.5)
            lost, total = self.left_out()
            self.assertAlmostEqual(lost, edge, delta=0.03 * edge + 0.2, msg=opening)
            self.assertAlmostEqual(total, all_edges, delta=0.3, msg=opening)
            self.assertIn("the slot or the hole beside them is too narrow, the tool is 1.60 mm wide there",
                          self.said("blocked"))
            self.assertEqual(self.codes(), [("warning", "blocked"), ("warning", "solid")], opening)
            said = float(re.search(r"\(([\d.]+) mm\)", self.said("solid")).group(1))
            self.assertAlmostEqual(said, total - lost, delta=1.0)
            # a tool with a finer tip cuts the same edges, and says nothing
            self.make([part], vbit(90, 6, 0.1), "chamfer", EDGES, width=0.5)
            self.assertEqual(self.codes(), [("warning", "solid")], opening)

    def test_two_bodies_side_by_side(self):
        bodies = [T.prism(0, 20, ("rect", x, 0, x + 30, 40)) for x in (0, 31.5)]
        self.make(bodies, vbit(90, 6, 1.0), "chamfer", EDGES, width=0.5)
        lost, total = self.left_out()
        self.assertAlmostEqual(lost, 80, delta=2.5)
        self.assertAlmostEqual(total, 280, delta=0.3)

    def test_a_small_hole_alone_gives_its_reason(self):
        part = T.cut(BOX, T.prism(-1, 21, ("circle", 30, 20, 0.75)))
        rim = T.sketch(("circle", 30, 20, 0.75))
        self.make([part], vbit(90, 6, 1.0), "chamfer", SKETCH, sketch=rim, width=0.5)
        self.assertEqual(self.path["moves"], [])
        self.assertEqual(self.left_out(), (4.7, 4.7))
        self.assertIn("the hole beside them is too narrow", self.said("blocked"))
        self.assertIn("error", [severity for severity, _, _ in self.path["messages"]])

    def test_chamfer_of_the_part_on_a_small_hole(self):
        circle = [(30 + 0.7 * math.cos(math.tau * i / 48), 20 - 0.7 * math.sin(math.tau * i / 48)) for i in range(48)]
        part = bevelled_plate([rect(0, 0, 60, 40), circle], 20, 0.3)
        self.make([part], vbit(90, 6, 1.0), "chamfer", EDGES)
        lost, _ = self.left_out()
        self.assertAlmostEqual(lost, 1.4 * math.pi, delta=0.2)
        self.assertNotIn("error", [severity for severity, _ in self.codes()])

    def test_coarse_round_corners_are_cut_all_around(self):
        """the way beside a corner of a few chords is an arc; no part of it may count as not asked for"""
        for chords, size in ((6, 1.0), (12, 0.5), (12, 1.0), (24, 2.0)):
            part = bevelled_plate([coarse_round(0, 0, 60, 40, 15, chords)], 10, size)
            path = self.make([part], vbit(90, 6, 0.1), "chamfer", EDGES)
            self.assertEqual((self.codes(), self.said("blocked")), ([], ""), chords)
            self.assertEqual(sum(m[0] == "rapid" for m in path["moves"][3:]), 1, chords)     # up at the end only

    # ── height of the cone ───────────────────────────────────────────────────
    def test_a_chamfer_nearly_as_high_as_the_cone(self):
        """what fits is cut, up to the last hundredth; nothing stands in the way of it"""
        for angle, d, tip in ((90, 6, 1.0), (90, 6, 0.1), (90, 10, 2.0), (60, 6, 0.1), (120, 12, 0.2)):
            slope = math.tan(math.radians(angle / 2))
            high = 0.5 * (d - tip) / slope
            for less in (0.31, 0.29, 0.1, 0.02, 0.0):
                self.make([BOX], vbit(angle, d, tip), "chamfer", EDGES, width=(high - less) * slope)
                self.assertEqual(self.said("blocked"), "", (angle, d, less))
                self.assertEqual(self.codes("stepdown"), [("warning", "solid")], (angle, d, less))
            self.make([BOX], vbit(angle, d, tip), "chamfer", EDGES, width=(high + 0.01) * slope)
            self.assertEqual(self.path["moves"], [])
            self.assertIn("mm high", self.said("tool"))
        # the same for a chamfer the part has
        self.make([with_chamfer(BOX, 20, 2.4)], vbit(90, 6, 1.0), "chamfer", EDGES)
        self.assertEqual((self.codes(), self.said("blocked")), ([], ""))

    def test_a_tip_that_goes_too_deep_is_named(self):
        """the value the user has entered is the cause, so the advice is about it and not about the width"""
        self.make([BOX], vbit(90, 6, 1.0), "chamfer", EDGES, width=0.2, tip_below=5.0)
        self.assertIn("Enter 2.3 or less for 'Tip below it', or 0 for automatic", self.said("tool"))
        self.assertNotIn("smaller Width", self.said("tool"))
        self.make([BOX], vbit(90, 6, 1.0), "chamfer", EDGES, width=0.2, tip_below=2.3)
        self.assertEqual(self.codes(), [("warning", "solid")])

    # ── false alarms of the check ────────────────────────────────────────────
    def test_coarse_corners_of_a_chamfered_pocket(self):
        """the outline just below the top has pairs of points almost on each other there"""
        for k, chords in enumerate((6, 6, 6, 8)):
            pocket = coarse_round(10.3 + k, 8, 21, 14.1 + 0.4 * k, 1.0 + 0.5 * (k % 3), chords)[::-1]
            part = bevelled_plate([rect(0, 0, 60, 40), pocket], 10, 1.0)
            self.make([part], vbit(90, 6, 0.1), "chamfer", EDGES)
            self.assertNotIn("error", [severity for severity, _ in self.codes()], chords)
            # and the check still sees a tool that is a tenth too deep
            self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] - 0.1, *m[4:]) for m in self.path["moves"]]
            self.found = gcode.check(self.job, [self.path], self.g)
            self.assertIn(("error", "gouge"), self.codes())

    def test_films_beside_the_allowed_strip(self):
        """a counterbored hole in a groove: slivers of some ten-thousandths of a millimetre stay along the arcs"""
        plate = T.prism(0, 8, ("rect", 0, 0, 100, 60))
        part = T.cut(plate, T.prism(3.5, 9, ("rect", -1, 45.5, 101, 49.5)), T.prism(-1, 9, ("circle", 77, 47.5, 2.5)),
                     T.prism(5, 9, ("circle", 77, 47.5, 4.5)))
        self.make([part], vbit(60, 6, 0.1), "chamfer", EDGES, width=1.0)
        self.assertNotIn("error", [severity for severity, _ in self.codes()])
        self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], m[3] - 0.15, *m[4:]) for m in self.path["moves"]]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("error", "gouge"), self.codes())

    def test_a_thin_skin_is_no_film(self):
        """what is thicker than the slivers stays part: a wall of 0.03 mm beside the strip is not waved through"""
        square = manifold3d.CrossSection([[(0, 0), (20, 0), (20, 10), (0, 10)]])
        for thick, stays in ((0.03, True), (0.01, True), (0.001, False)):
            strip = manifold3d.CrossSection([[(0, 0), (20, 0), (20, 10 - thick), (0, 10 - thick)]])
            self.assertEqual(gcode._thick(square - strip, gcode.FILM).area() > 0.9 * 20 * thick, stays, thick)

    # ── thin lips ────────────────────────────────────────────────────────────
    def lip(self, x1, lip, z0=16.0):
        return T.cut(BOX, T.prism(z0, 20 - lip, ("rect", 12, -1, x1, 4)))

    def below_the_lip(self, x1, lip, tool):
        """how far the lowest cut in the front edge over the groove stays above its ceiling"""
        r, slope = 0.5 * tool["tip_width"], math.tan(math.radians(0.5 * tool["tip_angle"]))
        x = np.arange(12.02, x1 - 0.01, 0.02)
        points = np.concatenate(cam_places(self.path, 0.02))
        points = points[points[:, 2] < 20]
        away = np.hypot(points[:, 0] - x[:, None], points[:, 1] - 0.005)
        height = np.where(away < 0.5 * tool["diameter"], points[:, 2] + np.maximum(away - r, 0) / slope, 99.0)
        return height.min() - (20 - lip)

    def test_a_lip_that_ends_anywhere(self):
        """the stretch that is left out has to cover the end of the groove, wherever it falls between two samples"""
        for tool, width, lip in ((vbit(30, 3, 0.1), 0.5, 0.5), (vbit(60, 6, 0.1), 1.0, 0.3)):
            for i in range(0, 25, 3):
                x1 = 30 + 0.02 * i
                self.make([self.lip(x1, lip)], tool, "chamfer", EDGES, width=width)
                self.assertIn("left out", self.said("blocked") + self.said("thin"))
                self.assertNotIn("error", [severity for severity, _ in self.codes()], x1)
                self.assertGreater(self.below_the_lip(x1, lip, tool), 0.05, x1)

    # ── flat tips in thin strokes ────────────────────────────────────────────
    def test_a_stroke_thinner_than_the_tip_beside_a_wall(self):
        """the tip is as wide as it is, also where the circle in the stroke is smaller"""
        part = T.cut(T.prism(0, 21.5, ("rect", 0, 0, 60, 40)), T.prism(20, 22, ("rect", -1, -1, 61, 30)))
        for tool, wide in ((vbit(120, 12, 0.2), 0.1), (vbit(60, 6, 0.4), 0.2), (vbit(90, 6, 0.8, centre_cutting=True), 0.4)):
            tip, slope = 0.5 * tool["tip_width"], math.tan(math.radians(0.5 * tool["tip_angle"]))
            for less in (0.1, 0.5, 0.9):
                y = 30 - tip - 1.5 * slope + less * tip            # so much too near to the wall
                stroke = rect(15, y - wide / 2, 30, y + wide / 2)
                self.make([part], tool, "engrave", SKETCH, sketch=polygons(stroke, rect(20, 8, 24, 12)), mode="carve",
                          surface="value", level=1.5)
                self.assertNotIn(("error", "gouge"), self.codes())
                points = np.concatenate(cam_places(self.path, 0.02))
                wide_at_top = tip + np.maximum(21.5 - points[:, 2], 0) * slope       # of the tool, where the wall ends
                self.assertLess((points[:, 1] + wide_at_top)[points[:, 2] < 21.4].max(), 30.005, (tool["tip_angle"], less))
                self.assertIn("a wall stands in the way", self.said("blocked"))

    def test_letters_thinner_than_the_tip(self):
        """nothing would be engraved, so there is no program"""
        for size, tip in ((3, 0.4), (4, 0.8), (6, 0.8)):
            self.make([BOX], vbit(60, 6, tip, centre_cutting=True), "engrave", SKETCH, mode="carve",
                      sketch=text("SimpleCAD", size, 30, 20))
            self.assertEqual(self.path["moves"], [], (size, tip))
            self.assertIn("nothing would be engraved. Take a tool with a smaller tip", self.said("tool"))

    def test_a_tool_that_only_rubs(self):
        """the check finds it by itself: a V-carve that never goes below the surface reaches none of its outline"""
        self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, mode="carve", sketch=polygons(rect(20, 18, 40, 20)))
        self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], max(m[3], 20.0), *m[4:]) for m in self.path["moves"]]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("error", "outline"), self.codes())
        self.assertIn("next to nothing would be engraved", " ".join(p["text"] for p in self.found))

    # ── lower faces beside the engraved one ──────────────────────────────────
    def test_a_lower_face_is_not_cut(self):
        """a bar that hangs over a finished recess: it ends before the edge, and the rest is named"""
        for deep, tool, high in ((3, vbit(90, 12, 0.2), 12), (1, vbit(60, 6, 0.1), 6), (3, vbit(30, 3, 0.1), 3)):
            solid = T.prism(0, 15, ("rect", 0, 0, 80, 40))
            part = T.cut(solid, T.prism(15 - deep, 16, ("rect", 30, 5, 70, 35)))
            bar = polygons(rect(10, 20 - high / 2, 60, 20 + high / 2))
            self.make([part], tool, "engrave", SKETCH, sketch=bar, mode="carve")
            self.assertEqual(self.codes("stepdown"), [("warning", "blocked"), ("warning", "solid")], deep)
            self.assertIn("too near to a lower one", self.said("blocked"))
            tip, slope = 0.5 * tool["tip_width"], math.tan(math.radians(0.5 * tool["tip_angle"]))
            for x, _, z in np.concatenate(cam_places(self.path, 0.05)):
                if z < 15 - deep:                  # the cone at the height of the floor stays over its own face
                    self.assertLess(x + tip + (15 - deep - z) * slope, 30.01, deep)
            # the path of the plate without the recess, held against the plate with it
            self.make([solid], tool, "engrave", SKETCH, sketch=bar, mode="carve")
            self.assertIn(("error", "gouge"), self.check_on(part), deep)

    def test_lines_over_a_lower_face(self):
        """an end mill of 3 mm half a millimetre beside the edge of a recess of 1 mm, 2 mm deep"""
        solid = T.prism(0, 15, ("rect", 0, 0, 80, 40))
        part = T.cut(solid, T.prism(14, 16, ("rect", 30, 5, 70, 35)))
        line = polygons(rect(12, 10, 29.5, 30))
        for tool in (T.flat_tool(3, uid="v", data=vbit()["data"]), vbit(90, 6, 0.1)):
            self.make([part], tool, "engrave", SKETCH, sketch=line, mode="line", depth=2.0)
            self.assertIn("too near to a lower one", self.said("blocked"))
            self.assertNotIn("error", [severity for severity, _ in self.codes()])
            self.make([solid], tool, "engrave", SKETCH, sketch=line, mode="line", depth=2.0)
            self.assertIn(("error", "gouge"), self.check_on(part))

    def test_a_slope_beside_the_engraving_is_asked_about(self):
        """a slope is no level face, so the cut in it is allowed; the question before the export names it"""
        part = bevelled_plate([rect(0, 0, 60, 40)], 20, 3.0)
        self.make([part], vbit(90, 12, 0.2), "engrave", SKETCH, sketch=polygons(rect(20, 1, 40, 9)), mode="carve")
        self.assertIn(("warning", "lower"), self.codes())
        self.assertIn("into the surface beside the engraved face that lies lower", " ".join(p["text"] for p in self.found))
        self.make([part], vbit(90, 12, 0.2), "engrave", SKETCH, sketch=polygons(rect(20, 10, 40, 18)), mode="carve")
        self.assertEqual(self.codes("stepdown"), [("warning", "solid")])

    def test_a_forged_region_of_a_v_carve(self):
        """the check knows the drawing from the job: a region over everything in the path does not open the part"""
        self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=polygons(rect(20, 18, 40, 21)), mode="carve")
        self.assertEqual(self.codes("stepdown"), [("warning", "solid")])
        self.path["moves"] = [m if m[0] == "rapid" else (m[0], m[1] + 0.5, m[2] + 0.5, *m[3:])
                              for m in self.path["moves"] if m[0] != "arc"]
        for item in self.path["allowed"]:
            item["region"] = [rect(-5, -5, 65, 45)]
        self.found = gcode.check(self.job, [self.path], self.g)
        self.assertIn(("error", "gouge"), self.codes())

    # ── what was picked, and nothing else ────────────────────────────────────
    def cut_radii(self, x, y, level=20.0):
        """(least, largest) distance from a place of the cuts below the level"""
        points = np.concatenate(cam_places(self.path, 0.1))
        away = np.hypot(*(points[points[:, 2] < level - 1e-6][:, :2] - (x, y)).T)
        return away.min(), away.max()

    def test_an_island_brings_nothing_of_what_lies_in_it(self):
        """circles of 20, 16, 10 and 5 mm: the two outer ones are a ring, whatever lies inside of it"""
        rings = T.sketch(*(("circle", 30, 20, r) for r in (20, 16, 10, 5)))
        plate, tool = T.prism(0, 20, ("rect", -10, -20, 70, 60)), vbit(60, 6, 0.1)
        refs = lambda *loops: [{"kind": "sketch", "name": "S", "loop": k} for k in loops]        # noqa: E731
        for picked, least, most in (((0, 1), 16, 20), ((1, 0), 16, 20), ((0,), 16, 20), ((2,), 5, 10), ((2, 3), 5, 10),
                                    ((3,), 0, 5), ((1,), 10, 16), ((0, 1, 2), 5, 20)):
            self.make([plate], tool, "engrave", refs(*picked), sketch=rings, mode="carve")
            self.assertEqual(self.codes("stepdown", "rest"), [("warning", "solid")], picked)
            low, high = self.cut_radii(30, 20)
            self.assertGreaterEqual(low, least - 0.06, picked)
            self.assertLessEqual(high, most + 0.06, picked)
        # and the check knows it by itself: the path of four circles says that it is one of two
        whole = self.make([plate], tool, "engrave", refs(0, 1, 2, 3), sketch=rings, mode="carve")
        self.job["operations"][0]["geometry"] = refs(0, 1)
        self.found = gcode.check(self.job, [whole], self.g)
        self.assertIn(("error", "gouge"), self.codes())

    def test_only_the_text_leaves_what_stands_in_a_letter(self):
        letter = text("O", 30.0, 30, 20)
        around = np.concatenate(cad.text_contours("O", font_family="Arial", font_size=30.0, align="left"))
        x, y = (30, 20) + 0.5 * (around.min(0) + around.max(0))
        letter.vertices.append(cad.Vertex(x, y))
        letter.circles.append(cad.Circle(letter.vertices[-1], 3.0))
        self.make([BOX], vbit(60, 6, 0.1), "engrave", [{"kind": "sketch", "name": "S", "loop": "text"}], sketch=letter,
                  mode="carve")
        self.assertEqual(self.codes("stepdown", "rest"), [("warning", "solid")])
        self.assertGreater(self.cut_radii(x, y)[0], 3.0)

    def test_an_empty_list_cuts_nothing(self):
        for refs in ([], ()):
            job = T.make_job([BOX], [vbit()])
            op = dict(T.operation(job, "chamfer", EDGES), geometry=refs)
            path = paths.generate(job, op, paths.PartGeometry(job))
            self.assertEqual(path["moves"], [])
            self.assertEqual([(severity, code) for severity, code, _ in path["messages"]], [("error", "failed")])
            self.assertIn("Nothing picked yet", path["messages"][0][2])

    def test_the_outline_leaves_the_holes_alone(self):
        """a plate with a bore and a window: "Outline of the part" means the same as for a Profile"""
        plate = T.cut(BOX, T.prism(-1, 21, ("circle", 15, 20, 5)), T.prism(-1, 21, ("rect", 30, 12, 46, 28)))
        self.make([plate], vbit(90, 6, 1.0), "chamfer", [{"kind": "outline"}], width=0.5)
        self.assertIn("sharp in the part (200 mm)", self.said("solid"))
        points = np.concatenate(cam_places(self.path, 0.1))
        points = points[points[:, 2] < 20]
        self.assertFalse(((points[:, 0] > 1) & (points[:, 0] < 59) & (points[:, 1] > 1) & (points[:, 1] < 39)).any())
        self.assertEqual(self.codes(), [("warning", "solid")])
        self.make([plate], vbit(90, 6, 1.0), "chamfer", EDGES, width=0.5)
        self.assertIn(f"({200 + 64 + 10 * math.pi:.0f} mm)", self.said("solid"))

    # ── hollows inside the part ──────────────────────────────────────────────
    def test_a_closed_hollow_is_a_hollow(self):
        """the shell of a hollow inside the part looks into it: its roof is no top"""
        line, bar = polygons(rect(20, 15, 40, 25)), polygons(rect(20, 17, 40, 23))
        for bottom in (4, -1):                          # (closed, and the same one open below)
            hollow = T.cut(BOX, T.prism(bottom, 19.4, ("rect", 10, 10, 50, 30)))
            self.make([hollow], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=line, depth=1.0)
            self.assertEqual(self.path["moves"], [])
            self.assertIn("is engraved 1 mm deep, the part is only 0.60 mm thick there. 0.3 mm of it have to stay: enter 0.3 "
                          "or less", self.said("through"), bottom)
            self.make([hollow], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=line, depth=0.3)        # (and that works)
            self.assertEqual(self.codes(), [("warning", "solid")])
            self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=line, depth=1.0)       # (the check by itself)
            self.assertIn(("error", "through"), self.check_on(hollow), bottom)
            self.make([hollow], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=bar, mode="carve")
            self.assertAlmostEqual(self.lowest(), 19.7, places=3)
            self.assertIn("the thickness of the part allows", self.said("rest"))
            self.assertNotIn("error", [severity for severity, _ in self.codes()])
            self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=bar, mode="carve")
            self.assertIn(("error", "through"), self.check_on(hollow), bottom)

    def test_shells_look_out_of_the_material(self):
        """a hollow in the part, a core that floats in it, and the same with every shell turned over in the file"""
        shell = T.cut(BOX, T.prism(4, 16, ("rect", 10, 10, 50, 30)))
        core = T.prism(8, 12, ("rect", 20, 15, 40, 25))
        both = (shell[0] + core[0], list(shell[1]) + [tuple(i + len(shell[0]) for i in f) for f in core[1]], [])
        for part in (both, (both[0], [tuple(f[::-1]) for f in both[1]], [])):
            g = paths.PartGeometry(T.make_job([part], [vbit()]))
            self.assertEqual(g.ceiling_heights(np.array([5.0, 12.0, 30.0]), np.full(3, 20.0)).round(6).tolist(),
                             [0.0, 16.0, 16.0])
            P = g.V[g.T]
            normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]
            self.assertEqual(set(P[normal > 0, 0, 2].round(6).tolist()), {4.0, 12.0, 20.0})    # (floor, core, top)
            self.assertEqual(set(P[normal < 0, 0, 2].round(6).tolist()), {0.0, 8.0, 16.0})

    def test_a_roof_thinner_than_the_chamfer_reaches(self):
        """a hollow whose side wall is thinner than the chamfer is wide: over its rim the cone is deeper than beside it"""
        for bottom in (-1, 4):
            for angle, width, wall, roof in ((60, 2.0, 1.62, 0.535), (60, 2.0, 1.66, 0.5), (60, 2.0, 0.42, 2.678),
                                             (60, 2.0, 1.02, 1.392), (60, 1.0, 0.54, 0.53), (30, 0.5, 0.2, 0.9)):
                part = T.cut(BOX, T.prism(bottom, 20 - roof, ("rect", 20, wall, 40, 30)))
                self.make([part], vbit(angle, 6, 0.1), "chamfer", EDGES, width=width)
                case = angle, width, wall, bottom
                self.assertIn("too thin below them for a chamfer", self.said("blocked"), case)
                self.assertEqual(self.codes("solid", "blocked", "stepdown"), [], case)
                self.make([BOX], vbit(angle, 6, 0.1), "chamfer", EDGES, width=width)
                self.assertIn(("error", "through"), self.check_on(part), case)

    def test_a_thin_layer_below_a_chamfer(self):
        """what is left is said when it is less than 0.3 mm: over a hollow, on a thin plate and at a hole"""
        plate = [T.prism(0, z, ("rect", 0, 0, 60, 40)) for z in (1.6, 1.7, 1.85)]
        drilled = T.cut(T.prism(0, 1.7, ("rect", 0, 0, 60, 40)), T.prism(-1, 3, ("circle", 30, 20, 6)))
        # (walls left, front, right and back: the thinnest one counts, on whichever side it is)
        cases = [(T.cut(BOX, T.prism(4, 20 - roof, ("rect", a, b, 60 - c, 40 - d))), refs,
                  round(roof + min(a, b, c, d) - 1.5, 3))
                 for roof, a, b, c, d in ((0.7, 1, 1, 1, 1), (0.75, 1.03, 1.02, 1.04, 0.98), (0.75, 1, 1.03, 0.97, 1.02),
                                          (0.9, 1, 1, 1, 1))
                 for refs in (EDGES, [{"kind": "outline"}])]
        cases += [(plate[0], EDGES, 0.1), (plate[1], EDGES, 0.2), (plate[2], EDGES, 0.35), (drilled, EDGES, 0.2)]
        for part, refs, left in cases:
            self.make([part], vbit(90, 6, 0.1), "chamfer", refs, width=1.5)
            self.assertTrue(self.path["moves"], left)
            said = [p["text"] for p in self.found if p["code"] == "through"]
            if left > 0.3:
                self.assertEqual(said, [], left)
                continue
            self.assertEqual(len(said), 1, left)
            self.assertIn(("warning", "through"), self.codes(), left)
            self.assertAlmostEqual(float(re.search(r"only ([\d.]+) mm", said[0]).group(1)), left, delta=0.021)
            self.assertIn("Take a smaller Width", said[0])

    def test_a_side_leaning_inwards_is_no_thin_layer(self):
        """the material runs out to the edge there by the shape of the part, whatever the chamfer"""
        for degrees in (-0.5, -2, -5, -10, -20, -45, -55):
            for tool in (vbit(90, 6, 1.0), vbit(60, 6, 0.1)):
                self.make([self.leaning(degrees)], tool, "chamfer", EDGES, width=0.5)
                self.assertTrue(self.path["moves"], degrees)
                self.assertNotIn(("warning", "through"), self.codes(), (degrees, tool["tip_angle"], self.found))

    def test_an_edge_under_another_part_says_so(self):
        roofed = [BOX, T.prism(25, 30, ("rect", 20, 0.3, 40, 10))]
        self.make(roofed, vbit(60, 6, 0.1), "chamfer", EDGES, width=0.5)
        self.assertIn("another place of the part lies over them", self.said("blocked"))
        self.assertNotIn("too thin", self.said("blocked"))

    # ── sides that are not upright ───────────────────────────────────────────
    def leaning(self, degrees):
        """a plate of 60 x 40 x 20 with one side that leans so much from upright, wider at its foot"""
        foot = 20 * math.tan(math.radians(degrees))
        profile = [(0, 0), (40 + foot, 0), (40, 20), (0, 20)]
        V = [(float(x), float(y), float(z)) for x in (0, 60) for y, z in profile]
        F = [f for i in range(4) for f in ((i, (i + 1) % 4 + 4, i + 4), (i, (i + 1) % 4, (i + 1) % 4 + 4))]
        F += [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        return V, F, []

    def test_a_leaning_side_is_no_chamfer(self):
        """the other three edges are cut, at any lean, and the one over the slope is named"""
        for degrees in (2, 5, 10, 20, 45, 60):
            for refs in (EDGES, [{"kind": "outline"}]):
                self.make([self.leaning(degrees)], vbit(90, 6, 1.0), "chamfer", refs, width=0.5)
                self.assertEqual(self.said("angle") + self.said("tool") + self.said("modelled"), "", degrees)
                self.assertNotIn("error", [severity for severity, _ in self.codes()], (degrees, self.found))
                if refs is EDGES:
                    self.assertIn("left out", self.said("blocked"), degrees)
                cut = float(re.search(r"\(([\d.]+) mm\)", self.said("solid")).group(1))
                self.assertAlmostEqual(cut, 140, delta=6, msg=degrees)

    def test_a_side_a_hair_under_its_edge_is_no_hollow(self):
        """a side that leans inwards by a degree lies over nothing for some hundredths of a millimetre: no roof"""
        for degrees in (-0.3, -0.5, -1.0, -1.9):
            for tool in (vbit(90, 6, 1.0), vbit(30, 3, 0.1)):
                self.make([self.leaning(degrees)], tool, "chamfer", EDGES, width=0.3)
                self.assertTrue(self.path["moves"])
                self.assertNotIn("error", [severity for severity, _ in self.codes()], (degrees, tool["tip_angle"]))
        # but a lip over an open side is one: its end is the thinnest place, wherever it lies between the cells
        for wide in (40.0, 40.03, 40.07):
            solid = T.prism(0, 20, ("rect", 0, 0, 60, wide))
            lip = T.cut(solid, T.prism(-1, 19.7, ("rect", 20, 30, 40, 45)))
            self.make([solid], vbit(90, 6, 0.1), "chamfer", EDGES, width=0.3)
            self.assertIn(("error", "through"), self.check_on(lip), wide)

    def test_edges_that_end_at_a_groove(self):
        """a half-round groove across the plate, the start tool: no error where the edges end at it"""
        angles = np.linspace(math.pi, 2 * math.pi, 33)
        channel = [(20 + 4 * math.cos(a), 20 + 4 * math.sin(a)) for a in angles] + [(24, 25), (16, 25)]
        count = len(channel)
        V = [(float(x), float(y), float(z)) for x in (-1, 61) for y, z in channel]
        F = [f for i in range(count) for f in ((i, (i + 1) % count, (i + 1) % count + count),
                                               (i, (i + 1) % count + count, i + count))]
        for a, b, c in np.asarray(manifold3d.triangulate([np.array(channel)], 1e-9)).tolist():
            F += [(a, c, b), (a + count, b + count, c + count)]
        P = np.array(V)[np.array(F)]
        if np.einsum("ij,ij->", P[:, 0], np.cross(P[:, 1], P[:, 2])) < 0:
            F = [f[::-1] for f in F]
        part = T.cut(BOX, (V, F, []))
        for width in (0.3, 0.5, 1.0):
            for refs in (EDGES, [{"kind": "outline"}]):
                self.make([part], vbit(90, 6, 1.0), "chamfer", refs, width=width)
                self.assertTrue(self.path["moves"])
                self.assertNotIn("error", [severity for severity, _ in self.codes()], (width, self.found))

    def test_letters_beside_a_boss_that_gets_thinner_upwards(self):
        """the end of the cone, and not its rim at the surface, comes nearest to a wall that leans away"""
        turns = [math.tau * i / 48 for i in range(48)]
        for low, high in ((9.0, 6.0), (9.0, 7.5)):
            V = [(30 + r * math.cos(t), 30 + r * math.sin(t), z) for r, z in ((low, 19.0), (high, 25.0)) for t in turns]
            F = [f for i in range(48) for f in ((i, (i + 1) % 48, (i + 1) % 48 + 48), (i, (i + 1) % 48 + 48, i + 48))]
            F += [f for i in range(1, 47) for f in ((0, i + 1, i), (48, 48 + i, 49 + i))]
            part = cad.csg_subtract(BOX, [(V, F, [])], union=True)
            for tool in (vbit(60, 6, 0.1), vbit(90, 12, 0.2)):
                self.make([part], tool, "engrave", SKETCH, sketch=text("Ab8", 20, 12, 16), mode="carve", surface="value",
                          level=5.0)
                self.assertTrue(self.path["moves"])
                self.assertIn("left out", self.said("blocked"))
                self.assertNotIn("gouge", [code for _, code in self.codes()], (high, tool["tip_angle"]))

    # ── outlines with arcs ───────────────────────────────────────────────────
    def test_straight_sides_that_end_at_hollow_arcs(self):
        """at the corner between a line and a hollow arc there is no room at all; the walk along the line must not take the
        arc for one that bends away there"""
        notch = curved(((15, 15), None), ((45, 15), None), ((45, 25), None), ((32, 25), ((30, 25), False)),
                       ((28, 25), None), ((15, 25), None))
        for diameter, angle, tip in LIBRARY[:3] + LIBRARY[5:]:
            for most in (0.2, 0.3, 0.5, 1.0):
                for name, sketch in (("plaque", plaque(10, 10, 50, 30, 4)), ("small", plaque(20, 15, 32, 21, 1.5)),
                                     ("notch", notch)):
                    self.make([BOX], vbit(angle, diameter, tip), "engrave", SKETCH, sketch=sketch, mode="carve",
                              max_depth=most)
                    what = name, diameter, angle, most
                    self.assertEqual(self.codes("rest", "stepdown"), [("warning", "solid")], what)
                    less, beside = self.walls(20.0, most)
                    self.assertLess(less, 0.3, what)
                    self.assertLess(beside, 0.012, what)

    def test_arcs_that_meet_in_points(self):
        """inwards and outwards: at such a corner the way ended beside its arc, went into the drawing or stayed off it"""
        for corners, centres, tool in (
                (((26.17, 30.0), (19.28, 31.99), (19.62, 28.4)),
                 ((26.76, 44.96, False), (20.29, 30.28, True), (22.05, 32.64, True)), vbit(20, 3, 0.1)),
                (((54.28, 30.0), (51.34, 32.4), (46.33, 31.42), (46.51, 28.81), (51.34, 28.24)),
                 (None, (48.09, 35.7, False), (44.44, 29.98, False), (48.92, 28.53, True), (51.85, 30.74, True)),
                 vbit(60, 6, 0.0)),
                (((26.38, 30.86), (17.89, 29.12), (24.25, 28.32)),
                 ((20.82, 36.43, False), (21.09, 28.88, True), (23.98, 30.71, True)), vbit(90, 12, 0.2))):
            items = []
            for p, q, centre in zip(corners, corners[1:] + corners[:1], centres):
                if centre is None:
                    items.append((p, None))
                    continue
                (x0, y0), (x1, y1), (x, y, ccw) = p, q, centre
                x2, y2 = (x0 + x1) / 2, (y0 + y1) / 2       # (put on the middle line of the two points: rounded numbers)
                f = ((x - x2) * (y1 - y0) - (y - y2) * (x1 - x0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2)
                items.append((p, ((x2 + f * (y1 - y0), y2 - f * (x1 - x0)), ccw)))
            for most in (0.4, 0.2, 0.0):
                self.make([BOX], tool, "engrave", SKETCH, sketch=curved(*items), mode="carve", max_depth=most)
                self.assertEqual(self.codes("rest", "stepdown"), [("warning", "solid")], (corners[0], most))
                less, beside = self.walls(20.0, most or math.inf)
                self.assertLess(less, 0.3, (corners[0], most))
                self.assertLess(beside, 0.012, (corners[0], most))

    def test_islands_beside_a_large_round_rim(self):
        """dial, coin: between two points of the walk along a large circle stands a dot; and text in a round ground"""
        plate = T.prism(0, 20, ("rect", 0, 0, 120, 120))
        for rim, count, r, gap, tool, most in (
                (35, 12, 1.0, 1.0, vbit(90, 12, 0.2), 1.0), (50, 12, 0.5, 0.8, vbit(60, 6, 0.1), 0.0),
                (50, 7, 1.0, 0.7, vbit(30, 3, 0.1), 2.0), (20, 60, 0.5, 1.5, vbit(90, 6, 0.1), 0.5)):
            turns = [math.tau * i / count + 0.1 for i in range(count)]
            dots = [(60 + (rim - gap - r) * math.cos(t), 60 + (rim - gap - r) * math.sin(t), r) for t in turns]
            self.make([plate], tool, "engrave", SKETCH, sketch=add_circles(cad.Sketch("XY"), (60, 60, rim), *dots),
                      mode="carve", max_depth=most)
            self.assertEqual(self.codes("rest", "stepdown"), [("warning", "solid")], (rim, most))
            less, beside = self.walls(20.0, most or math.inf)
            self.assertLess(beside, 0.012, (rim, most))
            self.assertLess(less, 0.3, (rim, most))
        style = {"font_family": "Arial", "font_size": 30, "align": "center", "bold": True}
        letters = np.vstack([np.array(p) for p in cad.text_contours("OK", **style)])
        sketch = add_circles(cad.Sketch("XY"), (60, 60, np.hypot(*letters.T).max() + 1.2))
        sketch.add_text_label((60, 60), "OK", style)
        for tool, most in ((vbit(90, 12, 0.2), 1.0), (vbit(90, 6, 0.1), 1.5)):
            self.make([plate], tool, "engrave", SKETCH, sketch=sketch, mode="carve", max_depth=most)
            self.assertEqual(self.codes("rest", "stepdown", "letters"), [("warning", "solid")])
            self.assertLess(self.walls(20.0, most)[1], 0.012)

    def test_an_arc_over_an_island_becomes_straight_moves(self):
        """the second look at the ways: an arc that goes over a dot keeps its ends and goes around on straight moves"""
        circle = [{"kind": "circle", "c": (0.0, 0.0), "r": 20.0, "ccw": True, "a": (20.0, 0.0), "b": (20.0, 0.0)}]
        dot = [{"kind": "circle", "c": (0.0, 18.0), "r": 0.5, "ccw": False, "a": (0.5, 18.0), "b": (0.5, 18.0)}]
        sites = cone._Sites([circle, dot])
        chain = cone._guarded([((19.0, 0.0, 1.0), None), ((-19.0, 0.0, 1.0), (0.0, 0.0, True))], sites)
        self.assertEqual(chain[0][0], (19.0, 0.0, 1.0))
        self.assertLess(math.dist(chain[-1][0], (-19.0, 0.0, 1.0)), 1e-9)
        Q = np.vstack([cone._sampled(a[0], b, 0.02) for a, b in zip(chain, chain[1:])])
        self.assertLess(float((Q[:, 2] - sites.distance(Q[:, :2], Q[:, 2] + 0.1)).max()), 0.005)
        self.assertGreater(float(Q[np.hypot(*(Q[:, :2] - (0.0, 18.5)).T) > 3, 2].min()), 0.99)

    # ── what the check says about the outline ────────────────────────────────
    def test_shallow_and_slender_grooves_reach_their_outline(self):
        """a groove of a few hundredths touches the drawn line all the same"""
        bar, thin = polygons(rect(10, 10, 50, 30)), polygons(rect(10, 20, 50, 20.12))
        for sketch, angle, tip, most in ((bar, 60, 0.0, 0.08), (bar, 60, 0.02, 0.05), (bar, 30, 0.05, 0.08),
                                         (bar, 30, 0.0, 0.15), (bar, 20, 0.02, 0.3), (thin, 90, 0.0, 0.0)):
            self.make([BOX], vbit(angle, 6, tip), "engrave", SKETCH, sketch=sketch, mode="carve", max_depth=most)
            self.assertTrue(self.path["moves"])
            self.assertEqual(self.codes("rest", "stepdown", "outline-tip"), [("warning", "solid")], (angle, tip, most))
            # the same path a little too high reaches nothing of it
            self.path["moves"] = [m if m[0] == "rapid" else (*m[:3], max(m[3], 19.995), *m[4:])
                                  for m in self.path["moves"]]
            self.found = gcode.check(self.job, [self.path], self.g)
            self.assertTrue({c for _, c in self.codes()} & {"outline", "air"}, (angle, tip, most))

    def test_very_small_chamfers_are_no_narrow_ones(self):
        for width in (0.01, 0.02, 0.05):
            self.make([BOX], vbit(90, 6, 1.0), "chamfer", EDGES, width=width)
            self.assertEqual(self.codes(), [("warning", "solid")], width)

    def test_lines_deeper_than_the_cutting_edges(self):
        """the path says it: nothing stands above that another operation could take away"""
        self.make([BOX], vbit(30, 3, 0.1, flute_length=0.9), "engrave", SKETCH, sketch=polygons(rect(20, 10, 40, 30)),
                  depth=2.0)
        self.assertEqual(self.path["moves"], [])
        self.assertIn("The cutting edges of this tool are only 0.9 mm long: it cannot engrave 2 mm deep",
                      " ".join(text for _, _, text in self.path["messages"]))

    def test_a_ramp_of_45_degrees_is_no_plunge(self):
        """the steepest one the field allows, with a tool that does not cut in its centre: not a matter of rounding"""
        for diameter, tip, depth, above in ((6, 1.5, 0.1, 0.5), (6, 1.0, 0.2, 1.0), (10, 2.0, 0.3, 0.5)):
            for stepdown in (0, 1.0, 0.3):
                self.make([BOX], vbit(90, diameter, tip, centre_cutting=False, ramp_angle=45.0), "engrave", SKETCH,
                          sketch=text("Ab", 14, 22, 19), margin=(3, 3, 3, 3, 0, above), depth=depth, stepdown=stepdown)
                self.assertTrue(self.path["moves"])
                self.assertNotIn("plunge", [code for _, code in self.codes()], (diameter, stepdown))

    def test_a_forged_region_of_lines(self):
        """as for a V-carve: way and region moved together do not open the part"""
        for shift in (0.3, 1.0, 3.0):
            self.make([BOX], vbit(60, 6, 0.1), "engrave", SKETCH, sketch=polygons(rect(20, 10, 40, 30)), depth=0.5)
            self.assertEqual(self.codes("stepdown"), [("warning", "solid")])
            self.path["moves"] = [(m[0], m[1] + shift, m[2] + shift, *m[3:]) for m in self.path["moves"] if m[0] != "arc"]
            for item in self.path["allowed"]:
                item["region"] = [rect(-5, -5, 65, 45)]
            self.found = gcode.check(self.job, [self.path], self.g)
            self.assertIn(("error", "gouge"), self.codes(), shift)

    def test_cancel(self):
        """within one outline of a letter and between two chamfers, not only at the end of them"""
        wave = [(x, 20 + 8 * math.sin(x / 2)) for x in np.linspace(5, 55, 200).tolist()]
        holes = [T.prism(-1, 21, ("circle", 8 + 11 * k, 20, 3)) for k in range(5)]
        for part, tool, kind, refs, more in (
                (BOX, vbit(60, 6, 0.1), "engrave", SKETCH, {"mode": "carve"}), (BOX, vbit(), "engrave", SKETCH, {}),
                (T.cut(BOX, *holes), vbit(), "chamfer", EDGES, {"width": 0.5})):
            job = T.make_job([part], [tool], sketches=[("S", polygons(wave + [(55, 38), (5, 38)]))],
                             margin=(5, 5, 5, 5, 0, 0))
            job["material"], g, asked = "Hardwood", paths.PartGeometry(job), []
            op = T.operation(job, kind, refs, **more)
            self.assertTrue(paths.generate(job, op, g, cancelled=lambda: asked.append(1))["moves"])
            for turn in {1, 2, len(asked) // 2, len(asked)}:
                left = iter([False] * (turn - 1) + [True])
                with self.assertRaises(paths.Cancelled):
                    paths.generate(job, op, g, cancelled=lambda: next(left))
            if more.get("mode") == "carve":
                self.assertGreater(len(asked), 10)


if __name__ == "__main__":
    unittest.main()
