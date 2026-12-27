"""Thread milling of the CAM add-on (simplecad_cam_thread.py).

Run from the repository folder:   python -m unittest discover -s tests -p "test_cam_thread.py" -v

The threads are measured without the module under test: the G-code text is read line by line, the shape of the tooth is swept
along it, and what is left is compared with the ISO standard."""
import copy
import math
import os
import random
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from test_cam_paths import cad, cut, drill_tool, flat_tool, gcode, make_job, operation, paths, prism  # noqa: E402
import simplecad_cam_thread as threads  # noqa: E402

PLATE = ("rect", 0, 0, 80, 50)


def mill(d, neck, tooth, tip, reach=25.0, shank=6.0, **more):
    return dict({"uid": f"tm{d:g}", "number": 9, "name": f"Thread mill {d:g}", "kind": "thread", "diameter": float(d), "neck": neck,
                 "flute_length": tooth, "tip_width": tip, "reach": reach, "shank": shank, "length": reach + 20.0, "flutes": 3,
                 "pitch": 0.0, "tip_angle": 60.0, "centre_cutting": False, "ramp_angle": 3.0,
                 "data": {"Aluminium": {"vc": 100.0, "fz": 0.02}}}, **more)


SMALL, SLIM = mill(4.7, 3.0, 1.3, 0.1), mill(8.0, 4.6, 1.8, 0.12, shank=8.0)


def modelled(mesh, x, y, r, z, length, pitch, kind, hand="right", whole=False, down=True, standard="ISO"):
    return cad.apply_thread_feature(tuple(mesh[:3]), {
        "type": "thread", "visible": True, "kind": kind, "axis": (0, 0, -1.0 if down else 1.0), "point": (x, y, z), "radius": r,
        "pitch": pitch, "fit": "6", "standard": standard, "length": length, "whole": whole, "hand": hand})


def holed(*holes, thick=12.0):
    """a plate with holes (x, y, radius, floor)"""
    return tuple(cut(prism(0, thick, PLATE), *[prism(z, thick + 1, ("circle", x, y, r)) for x, y, r, z in holes])[:3])


def bossed(r, x=40.0, y=25.0, base=5.0, top=20.0):
    return tuple(cad.csg_subtract(prism(0, base, PLATE), [prism(base - 1, top, ("circle", x, y, r))], union=True)[:3])


def job_of(mesh, *tools, margin=(5, 5, 5, 5, 0, 1), **setup):
    job = make_job([mesh], tools, margin=margin)
    job["setup"].update(setup)
    return job, paths.PartGeometry(job)


def run(job, g=None):
    g = g or paths.PartGeometry(job)
    made = [paths.generate(job, op, g) for op in job["operations"]]
    return made, gcode.check(job, made, g)


def texts(items, severity="error"):
    return [item["text"] if isinstance(item, dict) else item[2] for item in items
            if (item["severity"] if isinstance(item, dict) else item[0]) == severity]


# ── the machinist's view: the text, the tooth, a gauge ────────────────────────
def positions(text, step=0.02):
    """(n, 3) where the tip of the tool is, in the coordinates of the program, along all feed moves"""
    at, out, mode = np.array([math.nan, math.nan, math.nan]), [], None
    for line in text.splitlines():
        line = re.sub(r"\(.*?\)", "", line)
        words = dict((w[0], float(w[1:])) for w in re.findall(r"[GXYZIJ]-?\d*\.?\d+", line))
        found = re.search(r"\bG([0123])\b", line)
        mode = int(found.group(1)) if found else mode
        if not {"X", "Y", "Z"} & set(words):
            continue
        to = np.array([words.get(axis, at[k]) for k, axis in enumerate("XYZ")])
        if mode == 1:
            n = max(1, int(np.linalg.norm(to - at) / step))
            out.append(at + (to - at) * (np.arange(1, n + 1) / n)[:, None])
        elif mode in (2, 3):
            centre = at[:2] + (words.get("I", 0.0), words.get("J", 0.0))
            a, b = (math.atan2(*(p[:2] - centre)[::-1]) for p in (at, to))
            sweep = (b - a) % math.tau if mode == 3 else -((a - b) % math.tau)
            r = math.dist(at[:2], centre)
            n = max(8, int(abs(sweep) * max(r, 1.0) / step))
            t = np.arange(1, n + 1) / n
            out.append(np.column_stack((centre[0] + r * np.cos(a + sweep * t), centre[1] + r * np.sin(a + sweep * t),
                                        at[2] + (to[2] - at[2]) * t)))
        at = to
    return np.concatenate(out)


class Gauge:
    """The wall of the thread along a line parallel to its axis, at the angle phi around it"""

    def __init__(self, text, tool, c, internal, phi=0.0, step=0.01):
        P = positions(text)
        P = P[np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 30.0]
        n = max(1, int(round(tool["flute_length"] / tool["pitch"]))) if tool["pitch"] else 1
        high = tool["flute_length"] / n
        u = np.array([math.cos(phi), math.sin(phi)])
        along, across = (P[:, :2] - c) @ u, (P[:, :2] - c) @ np.array([-u[1], u[0]])
        self.z = np.arange(P[:, 2].min(), P[:, 2].max() + tool["flute_length"], step)
        self.r = np.full(len(self.z), 0.0 if internal else 99.0)
        slope = math.tan(math.radians(tool["tip_angle"] / 2))
        for s in np.arange(-high / 2, high / 2 + step / 2, step):
            size = tool["diameter"] / 2 - max(0.0, abs(s) - tool["tip_width"] / 2) / slope
            inside = np.abs(across) < size
            reach = along[inside] + (1 if internal else -1) * np.sqrt(size ** 2 - across[inside] ** 2)
            if not internal:
                use = along[inside] > 0
                reach, z = reach[use], P[inside, 2][use]
            else:
                z = P[inside, 2]
            for k in range(n):
                cell = np.rint((z + (k + 0.5) * high + s - self.z[0]) / step).astype(int)
                good = (cell >= 0) & (cell < len(self.z))
                (np.maximum if internal else np.minimum).at(self.r, cell[good], reach[good])
        self.internal = internal

    def part(self, low, high):
        use = (self.z > low) & (self.z < high)
        return self.z[use], self.r[use]

    def grooves(self, low, high, radius):
        """[(from, to)] where the wall is cut beyond the radius"""
        z, r = self.part(low, high)
        cut_ = (r > radius) if self.internal else (r < radius)
        edges = np.flatnonzero(np.diff(cut_.astype(int)))
        spans = [(z[a], z[b]) for a, b in zip(edges[:-1], edges[1:]) if cut_[a + 1]]
        return spans

    def pitch_diameter(self, low, high, pitch):
        """Diameter of the cylinder on which the grooves are half a pitch wide"""
        a, b = (float(f(self.part(low, high)[1])) for f in (np.min, np.max))
        a = max(a, 0.5)
        for _ in range(40):
            middle = (a + b) / 2
            spans = self.grooves(low, high, middle)
            wide = np.mean([q - p for p, q in spans]) if spans else (0.0 if self.internal else pitch)
            if (wide > pitch / 2) == self.internal:
                a = middle
            else:
                b = middle
        return a + b


class Threads(unittest.TestCase):
    maxDiff = None

    def gauge(self, mesh, tool, op_values=(), ref=0, size=("M8 × 1.25", 8.0, 1.25), internal=True, hand="right", low=2.0, high=11.0,
              extra=(), wide=0.0, margin=(5, 5, 5, 5, 0, 1)):
        """cuts one thread of a part and measures it in the G-code"""
        job, g = job_of(mesh, tool, *extra, margin=margin)
        refs = ([dict(h) for h in g.holes()] if internal else threads.bosses(g))
        op = operation(job, "thread", [refs[ref]], tool=tool["uid"], **dict(op_values))
        made = paths.generate(job, op, g)
        self.assertEqual(texts(made["messages"]), [])
        self.assertEqual(threads.problems(made, job, g), [])
        text = gcode.programs(job, [made], g)[-1]["text"]
        origin = gcode.stock_origin(job, g.stock_low, g.stock_high)
        c = np.asarray(refs[ref]["c"]) - origin[:2]
        low, high = low - origin[2], high - origin[2]
        label, major, pitch = size
        first = None
        for phi in (0.0, math.pi / 2, 2.5):
            gauge = Gauge(text, tool, c, internal, phi)
            spans = gauge.grooves(low, high, (major - 0.6495 * pitch) / 2)
            middles = [(a + b) / 2 for a, b in spans]
            self.assertGreater(len(middles), 1)
            self.assertLess(np.abs(np.diff(middles) - pitch).max(), 0.025, "pitch")
            d2, basic = gauge.pitch_diameter(low, high, pitch), major - 0.649519 * pitch
            least, most = threads.tolerance(threads.SIZES[label])[0 if internal else 1]
            sign = 1 if internal else -1
            room = sign * (d2 - basic)
            self.assertGreater(room, least - 0.012 + wide, f"{label} pitch diameter {d2:.3f}")
            self.assertLess(room, most + 0.012 + wide, f"{label} pitch diameter {d2:.3f}")
            z, r = gauge.part(low, high)
            if internal:
                self.assertGreater(2 * r.max(), major - 0.012)
                self.assertLess(2 * r.max(), major + 0.32 * pitch)
            else:
                self.assertLess(2 * r.min(), major - 2 * 0.5412 * pitch + 0.02)
            shift = middles[0] / pitch
            if first is None:
                first = shift
            turn = 1 if hand == "right" else -1
            off = (shift - first - turn * phi / math.tau + 0.5) % 1 - 0.5
            self.assertLess(abs(off), 0.03, f"{hand}-hand thread at {phi:.2f}")
        return made

    def test_hole_with_a_modelled_thread(self):
        mesh = modelled(holed((20, 25, 4, -1)), 20, 25, 4.0, 12, 12, 1.25, "internal", whole=True)
        made = self.gauge(mesh, SMALL)
        self.assertEqual(made["thread"][0]["label"], "M8 × 1.25")
        self.assertEqual(made["thread"][0]["hand"], 1)

    def test_left_hand_and_conventional(self):
        mesh = modelled(holed((20, 25, 4, -1)), 20, 25, 4.0, 12, 12, 1.25, "internal", whole=True, hand="left")
        for direction in ("climb", "conventional"):
            made = self.gauge(mesh, SMALL, {"direction": direction}, hand="left")
            inside = next(m for m in made["moves"] if m[0] == "arc" and m[-1] == "cut")
            self.assertEqual(inside[6], direction == "climb")     # counter-clockwise inside is climb milling

    def test_sizes_in_plain_holes(self):
        """every usual size with a tool that suits it, all inside the tolerance 6H"""
        for label, d, tool in (("M3 × 0.5", 2.5, mill(1.9, 1.2, 0.5, 0.04)), ("M4 × 0.7", 3.3, mill(2.4, 1.5, 0.7, 0.06)),
                               ("M5 × 0.8", 4.2, mill(3.1, 2.0, 0.85, 0.08)), ("M6 × 1", 5.0, mill(3.8, 2.5, 1.0, 0.1)),
                               ("M8 × 1", 7.0, SMALL), ("M10 × 1.5", 8.5, mill(6.0, 3.9, 1.6, 0.15)), ("M20 × 2.5", 17.5, mill(12, 8.0, 2.6, 0.2))):
            with self.subTest(label):
                size = threads.SIZES[label]
                self.gauge(holed((20, 25, d / 2, -1)), tool, {"size": label}, size=(label, size["major"], size["pitch"]),
                           low=1.5, high=11.5)

    def test_mill_with_several_teeth(self):
        """one turn for the height of its teeth; a longer thread in steps, all in the same groove"""
        for height, turns in ((3.75, None), (7.5, None), (15.0, 1)):
            tool = mill(5.0, 3.4, height, 0.15, pitch=1.25)
            for direction in ("climb", "conventional"):
                with self.subTest(height=height, direction=direction):
                    made = self.gauge(holed((20, 25, 3.4, -1)), tool, {"size": "M8 × 1.25", "passes": 1, "spring": False,
                                                                       "direction": direction})
                    if turns:
                        self.assertLess(sum(m[0] == "arc" and m[-1] == "cut" for m in made["moves"]), 5)

    def test_boss(self):
        for hand in ("right", "left"):
            mesh = modelled(bossed(6.0), 40, 25, 6.0, 20, 11, 1.75, "external", hand=hand)
            for direction in ("climb", "conventional"):
                with self.subTest(hand=hand, direction=direction):
                    made = self.gauge(mesh, SLIM, {"direction": direction}, ref=-1, size=("M12 × 1.75", 12.0, 1.75), internal=False,
                                      hand=hand, low=11.5, high=19.5)
                    turning = next(m for m in made["moves"] if m[0] == "arc" and m[-1] == "cut")
                    self.assertEqual(turning[6], direction != "climb")

    def test_plain_boss_with_a_size(self):
        self.gauge(bossed(6.0), SLIM, {"size": "M12 × 1.75", "length": 9.0}, ref=-1, size=("M12 × 1.75", 12.0, 1.75), internal=False,
                   low=11.8, high=19.5)

    def test_extra_room(self):
        mesh = holed((20, 25, 3.4, -1))
        narrow = self.gauge(mesh, SMALL, {"size": "M8 × 1.25", "allowance": 0.0})
        wide = self.gauge(mesh, SMALL, {"size": "M8 × 1.25", "allowance": 0.3}, wide=0.3 - 0.05)
        self.assertAlmostEqual(wide["thread"][0]["contact"] - narrow["thread"][0]["contact"], 0.15, 6)

    def test_passes(self):
        mesh = holed((20, 25, 3.4, -1))
        def levels(**values):
            job, g = job_of(mesh, SMALL)
            made = paths.generate(job, operation(job, "thread", g.holes(), size="M8 × 1.25", **values), g)
            c = g.holes()[0]["c"]
            return [round(math.dist(m[1:3], c), 4) for m in made["moves"] if m[0] == "arc" and m[-1] == "cut"]
        one = sorted(set(levels(passes=1, spring=False)))
        self.assertEqual(len(one), 1)
        three = sorted(set(levels(passes=3, spring=False)))
        self.assertEqual(len(three), 3)
        steps = np.diff([SMALL["diameter"] / 2 * 0 + 3.4 - SMALL["diameter"] / 2] + three)
        self.assertTrue((np.diff(steps) < 0).all())       # thinner every time
        self.assertAlmostEqual(three[-1], one[0], 4)
        self.assertEqual(len(levels(passes=1, spring=True)), 2 * len(levels(passes=1, spring=False)))
        self.assertGreater(len(set(levels(passes=0))), 1)  # aluminium

    def test_feed_of_the_middle(self):
        """inside a hole the middle of the tool is slower than the teeth; a feed of the user is taken as it is"""
        job, g = job_of(holed((20, 25, 3.4, -1)), SMALL)
        op = operation(job, "thread", g.holes(), size="M8 × 1.25")
        made = paths.generate(job, op, g)
        t = made["thread"][0]
        speed = 100.0 * 1000 / (math.pi * 4.7)
        first = 3.4 + t["depth"] / math.sqrt(t["cuts"])        # the first pass is nearest to the axis: slowest there
        self.assertAlmostEqual(made["feeds"]["cut"], 0.02 * 3 * speed * (first - 2.35) / first, 3)
        self.assertLessEqual(made["feeds"]["plunge"], job["machine"]["max_plunge"])
        op["feed"] = 77.0
        self.assertEqual(paths.generate(job, op, g)["feeds"]["cut"], 77.0)


class Whole(unittest.TestCase):
    """complete jobs through all checks"""

    def drilled(self, floor=-1.0, depth_op=(), **values):
        job, g = job_of(holed((20, 25, 3.4, floor), (50, 25, 3.4, floor)), drill_tool(6.8), SMALL)
        operation(job, "drill", g.holes(), **dict(depth_op))
        op = operation(job, "thread", g.holes(), size="M8 × 1.25", **values)
        return job, g, op

    def test_drilled_and_threaded(self):
        for floor in (-1.0, 2.0):
            with self.subTest(floor=floor):
                job, g, _ = self.drilled(floor)
                made, found = run(job, g)
                self.assertEqual(texts(found), [])
                if floor > 0:                      # above the cone the drill leaves
                    tip = 3.4 / math.tan(math.radians(59))
                    self.assertGreater(min(m[3] for m in made[1]["moves"]), floor + tip)
                    self.assertTrue(any(m[1] == "short" for m in made[1]["messages"]))

    def test_threaded_model(self):
        """the drill goes through although the crest of the modelled thread ends before the hole does"""
        mesh = modelled(holed((20, 25, 5, -1)), 20, 25, 5.0, 12, 12, 1.5, "internal", whole=True)
        job, g = job_of(mesh, drill_tool(8.5), mill(6.0, 3.9, 1.6, 0.15))
        operation(job, "drill", g.holes(), breakthrough=0.2)
        operation(job, "thread", g.holes())
        made, found = run(job, g)
        self.assertEqual(texts(found), [])
        self.assertLess(made[0]["moves"][0][3], -0.2 - 4.25 / math.tan(math.radians(59)) + 0.01)

    def test_not_drilled(self):
        job, g, op = self.drilled()
        job["operations"] = [op]
        found = texts(run(job, g)[1])
        self.assertTrue(any("not drilled deep enough" in text and "6.8 mm" in text for text in found), found)
        # after the thread is as bad as not at all
        job, g, op = self.drilled()
        job["operations"].reverse()
        self.assertTrue(any("not drilled" in text for text in texts(run(job, g)[1])))

    def test_boss_needs_room(self):
        mesh = modelled(bossed(6.0), 40, 25, 6.0, 20, 11, 1.75, "external")
        job, g = job_of(mesh, flat_tool(6, flute_length=20.0), SLIM, margin=(0, 0, 0, 0, 0, 0))
        thread = operation(job, "thread", [threads.bosses(g)[-1]])
        self.assertTrue(any("still material" in text for text in texts(run(job, g)[1])))
        # the material around it is cleared first
        face = next(dict(g.face_ref("Part", 0, n)) for n in range(len(job["components"][0]["bodies"][0]["faces"]))
                    if abs(g.face_ref("Part", 0, n)["signature"][2] - 5.0) < 1e-6 and g.face_ref("Part", 0, n)["signature"][5] > 0.9)
        pocket = operation(job, "pocket", [face], stepdown=2.0)
        job["operations"] = [pocket, thread]
        self.assertEqual(texts(run(job, g)[1]), [])

    def test_clamped_and_outdated(self):
        """changing the drill before it changes the thread"""
        job, g, op = self.drilled(2.0)
        before = paths.operation_key(job, op)
        job["tools"][0]["tip_angle"] = 140.0
        self.assertNotEqual(paths.operation_key(job, op), before)

    def test_tool_changed_afterwards(self):
        job, g, op = self.drilled()
        made, _ = run(job, g)
        for key, value in (("neck", 2.0), ("reach", 5.0), ("shank", 9.0), ("tip_width", 0.02), ("pitch", 1.25)):
            other = copy.deepcopy(job)
            other["tools"][1][key] = value
            self.assertTrue(any("tool was changed" in text for text in texts(gcode.check(other, made, g))), key)


class Refused(unittest.TestCase):
    """what cannot be made is an error with a way out, never a toolpath"""

    def message(self, mesh, tool, internal=True, ref=0, **values):
        job, g = job_of(mesh, tool)
        refs = g.holes() if internal else threads.bosses(g)
        made = paths.generate(job, operation(job, "thread", [refs[ref]], tool=tool["uid"], **values), g)
        errors = texts(made["messages"])
        self.assertTrue(errors)
        self.assertEqual(made["moves"], [])
        return " ".join(errors)

    def test_messages(self):
        plain = holed((20, 25, 3.4, -1))
        self.assertIn("core hole of M8 × 1.25", self.message(plain, SMALL))
        self.assertIn("too wide", self.message(holed((20, 25, 4, -1)), SMALL, size="M8 × 1.25"))
        self.assertIn("too narrow", self.message(holed((20, 25, 3, -1)), SMALL, size="M8 × 1.25"))
        self.assertIn("does not fit into the hole", self.message(plain, mill(7.0, 5.0, 1.3, 0.1), size="M8 × 1.25"))
        self.assertIn("neck", self.message(plain, mill(4.7, 4.5, 1.3, 0.1), size="M8 × 1.25"))
        self.assertIn("too small", self.message(plain, mill(4.7, 3.0, 0.7, 0.1), size="M8 × 1.25"))
        self.assertIn("coarser", self.message(plain, mill(4.7, 3.0, 1.3, 0.3), size="M8 × 1.25"))
        self.assertIn("pitch of 1 mm", self.message(plain, mill(4.7, 3.0, 3.0, 0.1, pitch=1.0), size="M8 × 1.25"))
        self.assertIn("55°", self.message(holed((20, 25, 4.4, -1)), SMALL, size="G1/8"))
        self.assertIn("reaches only", self.message(plain, mill(4.7, 3.0, 1.3, 0.1, reach=8.0), size="M8 × 1.25"))
        self.assertIn("too thin", self.message(bossed(4.0), SLIM, False, -1, size="M12 × 1.75"))
        self.assertIn("thread mill", self.message(plain, flat_tool(4), size="M8 × 1.25"))
        taper = modelled(holed((20, 25, 10.287 / 2, -1)), 20, 25, 10.287 / 2, 12, 12, 25.4 / 27, "internal", whole=True, standard="NPT")
        self.assertIn("tapered", self.message(taper, SMALL))

    def test_other_operations_refuse_the_tool(self):
        job, g = job_of(holed((20, 25, 6, -1)), SMALL)
        for kind in ("face", "profile", "pocket", "drill", "chamfer"):
            made = paths.generate(job, operation(job, kind, g.holes() if kind != "face" else (), tool=SMALL["uid"]), g)
            self.assertTrue(any("only cuts threads" in text for text in texts(made["messages"])), kind)


class Around(unittest.TestCase):
    """what is beside, above and below the thread"""
    WALLED = mill(8.0, 4.6, 1.8, 0.12, reach=30.0, shank=8.0)

    def boss(self, *more, size="M12 × 1.75", tool=None, **values):
        """a boss of 12 mm on a base, with other bodies on it"""
        mesh = tuple(cad.csg_subtract(prism(0, 5, PLATE), [prism(4, 16, ("circle", 40, 25, 6))] + [prism(4, 30, m) for m in more],
                                      union=True)[:3])
        job, g = job_of(mesh, tool or self.WALLED, margin=(0, 0, 0, 0, 0, 0))
        ref = next(b for b in threads.bosses(g) if abs(b["d"] - 12.0) < 0.1)
        return job, g, paths.generate(job, operation(job, "thread", [ref], size=size, **values), g)

    def test_wall_beside_a_boss(self):
        """neither the first pass, which is the farthest out, nor the way out touches it, wherever the turns end"""
        for wall in (("rect", 54.8, 0, 80, 50), ("rect", 0, 39.8, 80, 50), ("rect", 0, 0, 25.2, 50)):
            for length in (4.0, 6.5, 0.0):
                with self.subTest(wall=wall, length=length):
                    job, g, made = self.boss(wall, length=length)
                    self.assertEqual(texts(made["messages"]), [])
                    at = np.array([m[1:4] for m in made["moves"] if m[0] != "dwell"])
                    at = at[at[:, 2] < 29.0]
                    out = [np.maximum(np.maximum(wall[n + 1] - at[:, n], at[:, n] - wall[n + 3]), 0.0) for n in (0, 1)]
                    self.assertGreater(np.hypot(*out).min(), 4.0 + 0.02)
                    self.assertEqual(threads.problems(made, job, g), [])

    def test_no_room_beside_a_boss(self):
        made = self.boss(("rect", 51.0, 0, 80, 50))[2]
        self.assertEqual(made["moves"], [])
        self.assertTrue(texts(made["messages"]))

    def test_the_check_sees_every_way_down(self):
        """one plunge that is moved into a wall is enough"""
        job, g, made = self.boss(("rect", 56.0, 0, 80, 50))
        down = [k for k, m in enumerate(made["moves"]) if m[0] == "line" and m[-1] == "plunge"]
        for k in down[:3] + down[-1:]:
            path = copy.deepcopy(made)
            path["moves"][k] = ("line", 53.0, 25.0, *path["moves"][k][3:])
            path["moves"].insert(k, ("rapid", 53.0, 25.0, 40.0))
            path["thread"][0]["moves"][1] += 1
            self.assertTrue(texts(threads.problems(path, job, g)), k)

    def test_room_that_is_cleared_around_a_boss(self):
        """the stock is compared with where the tool really goes: also beside the boss, on its way down and up"""
        job, g, made = self.boss()
        far = max(math.dist(m[1:3], (40, 25)) for m in made["moves"] if m[0] != "dwell" and m[3] < 15.9) + 4.0
        x, y = np.arange(0.05, 80, 0.1), np.arange(0.05, 50, 0.1)
        away = np.hypot(x - 40, y[:, None] - 25)
        for cleared, good in ((far - 1.5, False), (far - 0.4, False), (far + 0.1, True)):
            found = threads.drilled(made, x, y, np.where((away < cleared) & (away > 6), 5.0, 16.0), 0.0)
            self.assertEqual(found == [], good, cleared)
            if not good:                           # and the width it asks for is enough
                wide = float(re.search(r"([\d.]+) mm wide or more", found[0]["text"]).group(1))
                self.assertTrue(far - 0.05 <= 6.0 + wide <= far + 0.7, (wide, far))

    def test_hole_in_a_counterbore(self):
        """the thread and its Length begin at the hole, not at the top of the wide part above it"""
        mesh = tuple(cut(holed((20, 25, 3.4, -1), thick=20.0), prism(12, 21, ("circle", 20, 25, 7)))[:3])
        for length, low in ((6.0, 6.0), (0.0, 0.0)):
            job, g = job_of(mesh, drill_tool(6.8), SMALL)
            hole = next(h for h in g.holes())
            operation(job, "drill", [hole])
            operation(job, "thread", [hole], size="M8 × 1.25", length=length)
            made, found = run(job, g)
            self.assertEqual(texts(found), [])
            self.assertAlmostEqual(made[1]["thread"][0]["high"], 12.0, 6)
            self.assertAlmostEqual(made[1]["thread"][0]["low"], low, 6)
            path = copy.deepcopy(made[1])          # moved up into the counterbore it cuts nothing
            path["moves"] = [m if m[0] in ("rapid", "dwell") else (*m[:3], m[3] + 13.0, *m[4:]) for m in path["moves"]]
            self.assertIn("cuts no thread", " ".join(texts(threads.problems(path, job, g))))

    def test_wide_step_narrower_than_the_thread(self):
        """the thread goes on into it, and that is no fault"""
        mesh = tuple(cut(holed((20, 25, 3.4, -1)), prism(8, 13, ("circle", 20, 25, 3.75)))[:3])
        job, g = job_of(mesh, SMALL)
        made = paths.generate(job, operation(job, "thread", g.holes(), size="M8 × 1.25"), g)
        self.assertEqual((made["thread"][0]["low"], made["thread"][0]["high"]), (0.0, 12.0))
        self.assertEqual(threads.problems(made, job, g), [])

    def test_modelled_thread_shorter_than_its_hole(self):
        """the hole ends where it really does, so that it is drilled through"""
        for r, pitch, length in ((2.0, 0.7, 4.43), (2.5, 0.8, 6.47), (4.0, 1.25, 5.28), (4.0, 1.25, 10.55)):
            for hand in ("left", "right"):
                for floor in (-1.0, 1.0):
                    with self.subTest(r=r, length=length, hand=hand, floor=floor):
                        g = job_of(modelled(holed((20, 25, r, floor)), 20, 25, r, 12, length, pitch, "internal", hand=hand))[1]
                        hole, = g.holes()
                        self.assertAlmostEqual(hole["bottom"], max(floor, 0.0), 2)
                        self.assertEqual(hole["through"], floor < 0)

    def test_pilot_drill(self):
        """the cone of a thinner drill that goes ahead does not count"""
        job, g = job_of(holed((20, 25, 3.4, 2.0)), drill_tool(5.0), drill_tool(6.8), SMALL)
        operation(job, "drill", g.holes(), tool="drill5")
        operation(job, "drill", g.holes(), tool="drill6.8")
        operation(job, "thread", g.holes(), size="M8 × 1.25")
        self.assertEqual(texts(run(job, g)[1]), [])

    def test_stock_below_a_through_hole(self):
        """the hole ends in it with the cone of the drill"""
        job, g = job_of(holed((20, 25, 3.4, -1)), drill_tool(6.8), SMALL, margin=(5, 5, 5, 5, 4, 1))
        for more in (0.2, 1.0, 3.0):
            job["operations"] = []
            operation(job, "drill", g.holes(), breakthrough=more)
            operation(job, "thread", g.holes(), size="M8 × 1.25")
            made, found = run(job, g)
            self.assertEqual(texts(found), [], more)
            short = [m for m in made[1]["messages"] if m[1] == "short"]
            self.assertTrue(all("Break-through" in m[2] for m in short))
        self.assertEqual(short, [])

    def test_two_threads_in_one_hole(self):
        mesh = tuple(cut(holed((20, 25, 3.0, -1), thick=20.0), prism(11, 21, ("circle", 20, 25, 5)))[:3])
        mesh = modelled(modelled(mesh, 20, 25, 3.0, 11, 11, 1.0, "internal"), 20, 25, 5.0, 20, 8, 1.5, "internal")
        g = job_of(mesh)[1]
        found = sorted((t["major"], t["pitch"]) for t in (threads.of_ref(g, h) for h in threads.thread_holes(g)) if t)
        self.assertEqual([(round(a, 1), round(b, 2)) for a, b in found], [(6.0, 1.0), (10.0, 1.5)])

    def test_tube(self):
        """a thread of the same pitch inside and outside"""
        mesh = tuple(cut(bossed(10.0), prism(-1, 21, ("circle", 40, 25, 5)))[:3])
        mesh = modelled(modelled(mesh, 40, 25, 5.0, 20, 12, 1.5, "internal"), 40, 25, 10.0, 20, 12, 1.5, "external")
        found = threads.part_threads(job_of(mesh)[1])
        self.assertEqual(sorted((t["internal"], round(t["major"], 1)) for t in found), [(False, 20.0), (True, 10.0)])

    def test_boss_and_hole_side_by_side(self):
        """the moves of one are not measured with the other"""
        mesh = tuple(cut(tuple(cad.csg_subtract(prism(0, 12, PLATE), [prism(11, 24, ("circle", 25, 25, 6))], union=True)[:3]),
                         prism(-1, 13, ("circle", 39, 25, 5.1)))[:3])
        job, g = job_of(mesh, self.WALLED)
        refs = [dict(h, kind="hole") for h in g.holes()] + [b for b in threads.bosses(g) if b["d"] < 13.0]
        made = paths.generate(job, operation(job, "thread", refs, size="M12 × 1.75"), g)
        self.assertEqual((len(made["thread"]), texts(made["messages"])), (2, []))
        self.assertEqual(threads.problems(made, job, g), [])


class Watched(unittest.TestCase):
    """the check finds what a wrong toolpath would do; it does not trust what the toolpath says of itself"""

    def setUp(self):
        self.job, self.g = job_of(holed((20, 25, 3.4, 2.0), (50, 25, 3.4, 2.0)), SMALL)
        self.op = operation(self.job, "thread", self.g.holes(), size="M8 × 1.25")
        self.made = paths.generate(self.job, self.op, self.g)
        self.assertEqual(threads.problems(self.made, self.job, self.g), [])

    def found(self, change, **more):
        path = copy.deepcopy(self.made)
        path["moves"] = [change(k, m) for k, m in enumerate(path["moves"])]
        path.update(more)
        return " ".join(p["text"] for p in threads.problems(path, self.job, self.g))

    def test_wrong_moves(self):
        arcs = [k for k, m in enumerate(self.made["moves"]) if m[0] == "arc" and m[-1] == "cut"]
        last = arcs[len(arcs) // 2 - 3]
        sideways = lambda dx: lambda k, m: (m[0], m[1] + dx, *m[2:4], m[4] + dx, *m[5:]) if m[0] == "arc" else (m[0], m[1] + dx, *m[2:])
        self.assertIn("deeper than", self.found(sideways(0.05)))
        self.assertIn("floor", self.found(lambda k, m: (*m[:3], m[3] - 3.0, *m[4:]) if m[0] != "rapid" else m))
        self.assertIn("leaves its groove", self.found(lambda k, m: (*m[:3], m[3] + 0.3, *m[4:]) if k in (last, last + 1) else m))
        squeezed = lambda k, m: (*m[:3], 12.0 - (12.0 - m[3]) * 0.8, *m[4:]) if m[0] != "rapid" else m
        self.assertIn("leaves its groove", self.found(squeezed))

    def test_lies(self):
        same = lambda k, m: m
        thread = copy.deepcopy(self.made["thread"])
        self.assertIn("nothing to cut", self.found(same, thread=[dict(t, c=[t["c"][0] + 1.0, t["c"][1]]) for t in thread]))
        self.assertIn("nothing to cut", self.found(same, thread=[dict(t, d=12.0, major=14.0) for t in thread]))
        self.assertIn("does not tell", self.found(same, thread=[]))
        long = dict(self.made["tool"], reach=4.0)
        self.assertIn("shank", self.found(same, tool=long))
        self.assertIn("neck", self.found(same, tool=dict(self.made["tool"], neck=6.5)))

    def test_random_changes(self):
        """a tool that is moved anywhere it should not be is always found"""
        rng = random.Random(4)
        moves = self.made["moves"]
        turning = [k for k, m in enumerate(moves) if m[0] == "arc" and m[-1] == "cut"]
        most = max(math.dist(moves[k][1:3], moves[k][4:6]) for k in turning)
        turning = [k for k in turning if math.dist(moves[k][1:3], moves[k][4:6]) > most - 1e-3]     # of the last pass
        for _ in range(25):
            k = rng.choice(turning)
            off = rng.uniform(0.12, 1.0) * rng.choice((-1, 1))
            if rng.random() < 0.5:
                text = self.found(lambda n, m: (*m[:3], m[3] + off, *m[4:]) if n == k else m)
            else:
                centre = np.array(self.made["moves"][k][4:6])
                def push(n, m):
                    if n != k:
                        return m
                    out = centre + (np.array(m[1:3]) - centre) * (1 + abs(off))
                    return (m[0], *map(float, out), *m[3:])
                text = self.found(push)
            self.assertNotEqual(text, "")

    def test_high_stock_beside_several_holes(self):
        """the ways between the holes, high above them, are no way of the tool through the stock"""
        job, g = job_of(holed((20, 25, 3.4, -1), (60, 25, 3.4, -1)), mill(4.7, 3.0, 1.3, 0.1, reach=14.0), drill_tool(6.8), margin=(5, 5, 5, 5, 0, 12))
        holes = [{"kind": "hole", **hole} for hole in g.holes()]
        operation(job, "drill", holes)
        operation(job, "thread", holes, size="M8 × 1.25")
        made, found = run(job, g)
        self.assertTrue([t for t in texts(found) if "shank" in t], texts(found))          # 24 mm of stock, a neck of 14
        x = np.arange(-4.95, 85.0, 0.1)
        y = np.arange(-4.95, 55.0, 0.1)
        heights = np.where((np.hypot(x - 20, y[:, None] - 25) < 9) | (np.hypot(x - 60, y[:, None] - 25) < 9), 0.0, 24.0)
        self.assertEqual(threads.drilled(made[1], x, y, heights, 0.0), [])                # room round every hole is enough


class Parts(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual([threads.core_drill(threads.SIZES[k]) for k in ("M3 × 0.5", "M4 × 0.7", "M5 × 0.8", "M6 × 1", "M8 × 1.25",
                                                                         "M10 × 1.5", "M12 × 1.75")], [2.5, 3.3, 4.2, 5.0, 6.8, 8.5, 10.2])
        # ISO 965-1, table values of the pitch diameter
        for label, hole, shaft in (("M3 × 0.5", 0.100, (0.020, 0.095)), ("M8 × 1.25", 0.160, (0.028, 0.146)),
                                   ("M12 × 1.75", 0.200, (0.034, 0.184))):
            inner, outer = threads.tolerance(threads.SIZES[label])
            self.assertAlmostEqual(inner[1], hole, delta=0.01)
            self.assertAlmostEqual(outer[0], shaft[0], delta=0.002)
            self.assertAlmostEqual(outer[1], shaft[1], delta=0.008)
        self.assertEqual(threads.matching_size(7.99, 1.249)["label"], "M8 × 1.25")
        self.assertEqual(threads.matching_size(8.0, 1.0)["label"], "M8 × 1")
        self.assertEqual(threads.matching_size(9.728, 0.907)["label"], "G1/8")
        self.assertEqual(threads.matching_size(4.826, 0.794)["family"], "UNF")
        self.assertEqual(threads.matching_size(11.3, 1.25)["family"], "Custom")

    def test_hands_on_the_mesh(self):
        """the helix of a left-hand thread goes on along the rim of the hole: it was not found, in drawings neither"""
        for hand in ("right", "left"):
            for whole in (True, False):
                hole = modelled(holed((20, 25, 4, -1)), 20, 25, 4.0, 12, 9, 1.25, "internal", whole=whole, hand=hand)
                boss = modelled(bossed(6.0), 40, 25, 6.0, 20, 9, 1.75, "external", whole=whole, hand=hand)
                for mesh, major, pitch, internal in ((hole, 8.0, 1.25, True), (boss, 12.0, 1.75, False)):
                    found = cad._drawing_topology(np.asarray(mesh[0], float), np.asarray(mesh[1]).reshape(-1, 3))["threads"]
                    self.assertEqual([(t["hand"], t["internal"], round(2 * t["major"], 2), round(t["pitch"], 2)) for t in found],
                                     [(hand, internal, major, pitch)])

    def test_turned_part(self):
        """found along the spindle whatever side is up"""
        mesh = modelled(holed((20, 25, 4, -1)), 20, 25, 4.0, 12, 12, 1.25, "internal", whole=True)
        for up in ("+Z", "-Z"):
            job = make_job([mesh], [SMALL], up=up)
            found = threads.part_threads(paths.PartGeometry(job))
            self.assertEqual([(t["internal"], t["hand"], round(t["major"], 2), round(t["pitch"], 2)) for t in found], [(True, "right", 8.0, 1.25)])
        self.assertEqual(threads.part_threads(paths.PartGeometry(make_job([mesh], [SMALL], up="+X"))), [])

    def test_bosses(self):
        found = threads.bosses(job_of(bossed(6.0), SLIM)[1])
        self.assertEqual([(round(b["d"], 2), round(b["top"], 2), round(b["bottom"], 2)) for b in found], [(12.0, 20.0, 5.0)])
        self.assertEqual(threads.bosses(job_of(holed((20, 25, 4, -1)), SLIM)[1]), [])


if __name__ == "__main__":
    unittest.main()
