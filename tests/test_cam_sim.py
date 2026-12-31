"""Tests of the playback engine of the CAM add-on (simplecad_cam_sim.py): the stock at any time of a job, and the
quads it is drawn with.

Run from the repository folder:   python -m unittest tests.test_cam_sim -v
(or:  python tests/test_cam_sim.py).  Takes about half a minute.

The end of a job is compared with simulate(), which the check of the G-code uses; what lies in between with a
slow cutter of this file that knows only the places of the tool: it stands there every few hundredths of a
millimetre, and every cell gets the lowest height.
"""
import math
import os
import sys
import time
import types
import unittest
from unittest import mock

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
import SimpleCAD as cad  # noqa: E402
import simplecad_cam as cam  # noqa: E402
import simplecad_cam_gcode as gcode  # noqa: E402
import simplecad_cam_paths as paths  # noqa: E402
import simplecad_cam_sim as sim  # noqa: E402

MACHINE = {"uid": "m", "name": "Router", "travel": [400.0, 400.0, 100.0], "max_speed": 24000, "min_speed": 1000,
           "max_feed": 2000, "max_plunge": 400, "rapid": 3000, "rapid_z": 1000, "acceleration": 150, "spinup": 3}


def flat(d, **more):
    return dict({"uid": f"f{d:g}", "number": int(d), "name": "", "kind": "flat", "diameter": float(d), "flutes": 2,
                 "flute_length": 5.0*d, "length": 8.0*d, "tip_angle": 118.0, "centre_cutting": True, "ramp_angle": 3.0,
                 "data": {"Aluminium": {"vc": 150.0, "fz": 0.02}}}, **more)


def drill(d, **more):
    return dict(flat(d, uid=f"d{d:g}", number=10 + int(d), kind="drill", data={"Aluminium": {"vc": 40.0, "fz": 0.05}}), **more)


def box(x0, x1, y0, y1, z0, z1):
    return m3.Manifold.cube((x1-x0, y1-y0, z1-z0)).translate((x0, y0, z0))


def rounded(x0, x1, y0, y1, z0, z1, r):
    return m3.Manifold.batch_hull([hole(x, y, r, z0, z1) for x in (x0+r, x1-r) for y in (y0+r, y1-r)])


def hole(x, y, r, z0=-50, z1=50):
    return m3.Manifold.cylinder(z1-z0, r, r, 128).translate((x, y, z0))


def job_of(solid, tools, margin=(5, 5, 5, 5, 0, 1), sketches=()):
    """(job without operations, its geometry)"""
    mesh = solid.to_mesh()
    V, T = np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, int)
    bodies = [cad.assembly_body("Body", V, T, cam.segment_faces(V, T))]
    job = {"version": 1, "units": "mm", "material": "Aluminium",
           "components": [{"name": "Part", "kind": "project", "visible": True, "source_name": "Part",
                           "source_piece": 0, "signature": [], "bodies": bodies}],
           "sketches": list(sketches),
           "setup": {"up": "+Z", "turn": 0, "stock": {"margin": list(margin)}, "clearance": 10.0, "retract": 2.0,
                     "origin": {"x": "left", "y": "front", "z": "top", "point": [0, 0, 0], "wcs": "G54"}},
           "machine": dict(MACHINE), "tools": list(tools), "operations": [],
           "output": {"split": "tool", "tool_change": None, "comments": True}}
    return job, paths.PartGeometry(job)


def operation(job, kind, geometry=(), **values):
    op = paths.default_operation(kind, job, geometry)
    op.update(values)
    job["operations"].append(op)
    return op


def floors(job, geometry, z=None):
    """references of the faces that look up, all below the top of the part or those at z"""
    body, out = job["components"][0]["bodies"][0], []
    for k, face in enumerate(body["faces"]):
        at = cam.face_signature(body, k)
        if face["planar"] and at[5] > 0.999 and at[6] > 1.0 and \
                (at[2] < geometry.high[2] - 0.1 if z is None else abs(at[2] - z) < 1e-3):
            out.append(geometry.face_ref("Part", 0, k))
    return out


def made(job, geometry):
    return [paths.generate(job, op, geometry) for op in job["operations"]]


def by_hand(tool, start, moves, uid="a", speed=10000):
    """a toolpath whose moves are written down"""
    return {"op": uid, "name": uid, "kind": "pocket", "tool": dict(tool), "speed": speed, "coolant": False,
            "feeds": {"cut": 600.0, "ramp": 300.0, "plunge": 200.0, "lead": 600.0}, "start": tuple(map(float, start)),
            "moves": moves, "messages": [], "key": ""}


def timeline(job, toolpaths, geometry):
    return cam.build_timeline(toolpaths, float(geometry.stock_high[2]) + job["setup"]["clearance"])


def playback(job, toolpaths, geometry, cell=None, **more):
    return sim.Playback(job, toolpaths, geometry, timeline(job, toolpaths, geometry), cell, **more)


def plate_job(margin=9, tabs=3):
    """a plate with a pocket, holes and an outline with tabs, three tools"""
    tip = 1.5/math.tan(math.radians(59))
    solid = box(0, 60, 0, 40, -10, 0) - rounded(20, 42, 10, 30, -4, 1, 4) - hole(10, 20, 2.5) - hole(52, 20, 5) - \
        hole(10, 32, 1.5, -5) - m3.Manifold.cylinder(tip, 0.0, 1.5, 128).translate((10, 32, -5-tip))
    job, g = job_of(solid, [flat(6), drill(5), drill(3)], (margin, margin, margin, margin, 0, 1))
    operation(job, "face")
    operation(job, "pocket", floors(job, g, -4.0))
    holes = {round(h["d"]): dict(h) for h in g.holes()}
    operation(job, "drill", [holes[5]], tool="d5", cycle="chip", dwell=0.4)
    operation(job, "drill", [holes[3]], tool="d3", cycle="peck", peck=2.0)
    operation(job, "pocket", [holes[10]])
    operation(job, "profile", tabs={"count": tabs, "width": 5.0, "height": 1.5})
    return job, g


def random_job(seed):
    R = np.random.default_rng(seed)
    W, D, Z = R.uniform(40, 60), R.uniform(35, 50), R.uniform(7, 11)
    solid = box(0, W, 0, D, 0, Z)
    for _ in range(R.integers(1, 4)):
        w, h, r = R.uniform(12, 25), R.uniform(12, 25), R.uniform(3.2, 5)
        pocket = rounded(0, w, 0, h, Z - R.uniform(1.5, Z-2), Z+1, r).rotate((0, 0, R.uniform(0, 60)))
        solid -= pocket.translate((R.uniform(0, W-10), R.uniform(0, D-12), 0))
    for r in (1.5, 2.5, 6.0):
        solid -= hole(R.uniform(8, W-8), R.uniform(8, D-8), r)
    job, g = job_of(solid.translate(R.uniform(-90, 90, 3).round(3).tolist()), [flat(6), drill(3), drill(5), flat(2)],
                    (9, 9, 9, 9, 0, 1))
    operation(job, "face")
    if floors(job, g):
        operation(job, "pocket", floors(job, g), pattern=("offset", "zigzag")[seed % 2])
    for d in (3, 5):
        found = [dict(h) for h in g.holes() if round(h["d"], 2) == d]
        if found:
            operation(job, "drill", found, tool=f"d{d}", dwell=0.2*(seed % 2))
    found = [dict(h) for h in g.holes() if h["d"] > 6.5]
    if found:
        operation(job, "profile" if seed % 2 else "pocket", found, **({"side": "inside"} if seed % 2 else {}))
    operation(job, "profile", tabs={"count": 3, "width": 5.0, "height": 1.5})
    return job, g


def slow_cut(play, line, t0, t1, heights, grow, rapids):
    """lowers `heights` by the tools standing at many places of the way between two times; grow: tools so much larger"""
    points, (p0, k0, _), (p1, k1, _) = line["points"], play.position(t0), play.position(t1)
    x0, y0, cell, (ny, nx) = play.x[0], play.y[0], play.cell, heights.shape
    for k in range(k0, k1+1):
        a, b = p0 if k == k0 else points[k], p1 if k == k1 else points[k+1]
        rapid = line["codes"][k] == 0
        if rapid and not rapids or min(a[2], b[2]) >= play.high[2]:
            continue
        tool = play.toolpaths[line["ops"][k]]["tool"]
        r = tool["diameter"]/2 + grow - (0.1 + 0.25*cell if rapid and grow < 0 else 0.0)
        cone = 1/math.tan(math.radians(tool["tip_angle"]/2)) if tool["kind"] == "drill" else 0.0
        way = a + (b - a)*np.linspace(0, 1, max(int(math.dist(a, b)/0.05), 1) + 1)[:, None]
        way, n = way[way[:, 2] < play.high[2]], int(r/cell) + 1
        i, j = (m.ravel() for m in np.meshgrid(np.arange(-n, n+1), np.arange(-n, n+1)))
        for q in np.split(way, range(1500, len(way), 1500)):
            row = np.rint((q[:, 1] - y0)/cell).astype(int)[:, None] + i
            column = np.rint((q[:, 0] - x0)/cell).astype(int)[:, None] + j
            away = np.hypot(x0 + column*cell - q[:, :1], y0 + row*cell - q[:, 1:2])
            ok = (away <= r) & (row >= 0) & (row < ny) & (column >= 0) & (column < nx)
            np.minimum.at(heights, (row[ok], column[ok]), (q[:, 2:3] + away*cone)[ok])


class Time(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job, cls.g = plate_job()
        cls.paths = made(cls.job, cls.g)
        cls.line = timeline(cls.job, cls.paths, cls.g)
        cls.play = playback(cls.job, cls.paths, cls.g, 0.5)

    def same_time(self, job, toolpaths, play, line):
        total, single = gcode.run_time(job, [p for p in toolpaths if p["moves"]], self.g)
        self.assertAlmostEqual(play.duration, total, delta=1e-6)
        took = np.diff(play.times, prepend=0.0)
        self.assertGreaterEqual(took.min(), 0.0)
        # (the way up at the very end is in the time of the program, not in that of the operation)
        end = len(took) - 1 if line["moves"][-1] < 0 else len(took)
        spent = np.bincount(line["ops"][:end], weights=took[:end], minlength=len(toolpaths))
        for place, path in enumerate(toolpaths):
            self.assertAlmostEqual(spent[place], single.get(path["op"], 0.0), delta=1e-6)

    def test_it_takes_the_shown_run_time(self):
        self.same_time(self.job, self.paths, self.play, self.line)
        for change in ({"acceleration": 0}, {"acceleration": 2000, "spinup": 0}, {"rapid_z": 0, "max_feed": 300}):
            job = dict(self.job, machine=dict(MACHINE, **change))
            self.same_time(job, self.paths, playback(job, self.paths, self.g, 1.0), self.line)

    def test_a_new_speed_waits_and_operations_without_moves_do_not_count(self):
        a = by_hand(flat(6), (10, 10, 3), [("rapid", 10., 10., 1.), ("line", 10., 10., -1., "plunge"), ("rapid", 10., 10., 3.)])
        none = by_hand(flat(3), (0, 0, 3), [], "b")
        c = dict(a, op="c", speed=5000, start=(20., 10., 3.))
        c["moves"] = [("rapid", 20., 10., 3.), *(("line", 20., 10., -2., "plunge"), ("dwell", 1.5), ("rapid", 20., 10., 3.))]
        job = dict(self.job, operations=[{"uid": u, "kind": "pocket", "enabled": True} for u in "abc"])
        play, line = playback(job, [a, none, c], self.g, 1.0), timeline(job, [a, none, c], self.g)
        self.same_time(job, [a, none, c], play, line)
        self.assertEqual([place for place, _, _ in play.operations], [0, 2])
        self.assertEqual(play.changes, [])
        self.assertEqual(set(play.tools.tolist()), {0, 2})
        low = int(np.flatnonzero(line["points"][1:, 2] == -2.0)[0])
        at = play.time_of(low)
        self.assertAlmostEqual(play.waiting(at + 0.5), 1.0, places=6)
        for t in (at, at + 0.5, at + 1.4999):
            self.assertAlmostEqual(play.position(t)[0][2], -2.0)
        self.assertGreater(play.position(at + 1.7)[0][2], -2.0)

    def test_the_end_of_every_piece(self):
        for k in range(len(self.play.times)):
            point, piece, part = self.play.position(self.play.time_of(k))
            np.testing.assert_allclose(point, self.line["points"][piece + 1], atol=1e-9)
            self.assertEqual(part, 1.0)
            self.assertGreaterEqual(piece, k)
            self.assertEqual(self.play.times[piece], self.play.times[k])
        np.testing.assert_allclose(self.play.position(-5)[0], self.line["points"][0])
        np.testing.assert_allclose(self.play.position(1e9)[0], self.line["points"][-1])

    def test_the_tool_moves_smoothly_and_as_fast_as_the_machine(self):
        """the way driven in short times against feed, rapid speed and acceleration"""
        dt, places = 0.004, np.concatenate([[t for _, t, _ in self.play.operations],
                                            np.random.default_rng(1).uniform(0, self.play.duration, 60)])
        changed = [t for t, _, _ in self.play.changes]
        for t in places:
            if any(abs(t - c) < 0.5 for c in changed):              # (there the tool is somewhere else at once)
                continue
            q = [self.play.position(t + k*dt) for k in range(60)]
            p = np.array([a for a, _, _ in q])
            v = np.linalg.norm(np.diff(p, axis=0), axis=1)/dt
            path = self.paths[self.line["ops"][q[0][1]]]
            if all(self.line["codes"][k] != 0 for _, k, _ in q):
                self.assertLess(v.max(), min(max(path["feeds"].values()), MACHINE["max_feed"])/60*1.001)
            self.assertLess(v.max(), MACHINE["rapid"]*math.sqrt(2)/60*1.001)
            self.assertLess(np.abs(np.diff(v)).max(), MACHINE["acceleration"]*dt*1.05 + 0.5*v.max())

    def test_tool_changes(self):
        self.assertEqual([(old, new) for _, old, new in self.play.changes], [(1, 2), (2, 3), (3, 4)])
        for t, old, new in self.play.changes:
            before, after = self.play.position(t - 1e-3)[1], self.play.position(t)[1]
            self.assertEqual((self.play.tools[before], self.play.tools[after]), (old, new))
            clear = self.g.stock_high[2] + 10.0
            self.assertAlmostEqual(self.play.position(t)[0][2], clear)
            np.testing.assert_allclose(self.play.position(t)[0][:2], self.paths[new]["start"][:2])
            self.assertAlmostEqual(self.play.waiting(t), 3.0, places=6)
        starts = [t for _, t, _ in self.play.operations]
        self.assertEqual(starts, sorted(starts))
        for place, start, end in self.play.operations:
            self.assertLess(start, end)
            self.assertEqual(self.line["ops"][self.play.position(start)[1]], place)
            self.assertEqual(self.line["ops"][self.play.position(end)[1]], place)


class Stock(unittest.TestCase):
    def test_the_end_is_that_of_the_check(self):
        """simulate() watches the table around the stock as well: its grid begins a whole number of cells earlier"""
        job, g = plate_job(5, 0)
        job["operations"][-1]["lead"] = 0.0
        toolpaths = made(job, g)[1:]                                # (the first leaves the stock by any distance)
        for cell in (0.25, 0.1):
            play = playback(job, toolpaths, g, cell)
            play.seek(play.duration)
            want = gcode.simulate(job, toolpaths, g, cell)
            i, j = round((play.y[0] - want.y[0])/cell), round((play.x[0] - want.x[0])/cell)
            self.assertGreater(i, 0)
            self.assertAlmostEqual(want.x[j], play.x[0], places=6)
            self.assertAlmostEqual(want.y[i], play.y[0], places=6)
            ny, nx = play.heights.shape
            np.testing.assert_allclose(play.heights, want.heights[i:i+ny, j:j+nx], atol=2e-6)
            self.assertEqual(play.crashes, [])
            self.assertLess(play.heights.min(), g.low[2])

    def test_the_end_of_tiny_moves(self):
        """a drawn curve of thousands of moves, level and going down like a surface"""
        job, g = job_of(box(0, 40, 0, 40, -10, 0), [flat(3)])
        a = np.linspace(0, 6*math.pi, 9000)
        x, y = 20 + 0.6*a*np.cos(a), 20 + 0.6*a*np.sin(a)
        level = [("line", *map(float, p), "cut") for p in np.column_stack((x, y, np.full(len(a), -1.0)))]
        wave = [("line", *map(float, p), "cut") for p in np.column_stack((x, y, -1.5 - 0.5*np.sin(7*a)))]
        path = by_hand(flat(3), (20, 20, 3), [("line", 20., 20., -1., "plunge"), *level, *wave[::-1], ("rapid", 20., 20., 3.)])
        play, want = playback(job, [path], g, 0.2), gcode.simulate(job, [path], g, 0.2)
        play.seek(play.duration)
        self.assertEqual(play.heights.shape, want.heights.shape)
        np.testing.assert_allclose(play.heights, want.heights, atol=2e-6)

    def test_random_jobs_against_a_slow_cutter(self):
        for seed in range(5):
            job, g = random_job(seed)
            toolpaths, R, crash = made(job, g), np.random.default_rng(seed), seed == 4
            if crash:                                               # all of an operation 4 mm too deep
                path = toolpaths[1]
                path["start"] = (*path["start"][:2], path["start"][2] - 4.0)
                path["moves"] = [m if m[0] == "dwell" else (*m[:3], m[3] - 4.0, *m[4:]) for m in path["moves"]]
            line, play = timeline(job, toolpaths, g), playback(job, toolpaths, g, 0.4)
            low, high, last = (np.full(play.heights.shape, play.high[2]) for _ in range(2)), None, 0.0
            low, high = low
            for t in [*np.sort(R.uniform(0, play.duration, 8)), play.duration]:
                slow_cut(play, line, last, t, low, 0.06, crash)     # a little too much
                slow_cut(play, line, last, t, high, -0.06, crash)   # a little too little
                play.seek(t)
                self.assertLess((low - play.heights).max(), 0.01, f"job {seed} at {t} s: too much is cut")
                self.assertLess((play.heights - high).max(), 0.08, f"job {seed} at {t} s: too little is cut")
                last = t
            self.assertLess((high - low > 0.1).mean(), 0.05)        # so the two really hold it
            self.assertEqual(bool(play.crashes), crash)

    def test_any_way_leads_to_the_same_state(self):
        job, g = plate_job()
        toolpaths = made(job, g)
        with mock.patch.object(sim, "KEEP_WORK", 2e5):
            play = playback(job, toolpaths, g, 0.15)
        with mock.patch.object(sim, "KEEP_WORK", 2e4), mock.patch.object(sim, "KEEP_BYTES", 2_000_000):
            small = playback(job, toolpaths, g, 0.15)
        self.assertGreater(len(play._at), 10)
        self.assertLessEqual(small.kept_bytes, 2_000_000)
        R = np.random.default_rng(3)
        times = np.sort(R.uniform(0, play.duration, 16))
        want = {}
        for t in times:                                             # forwards, in one go each
            play.seek(t)
            want[t] = play.heights.copy(), play.owner.copy()
        for play in (play, small):
            for _ in range(90):
                t = times[R.integers(len(times))]
                for k in range(R.integers(0, 4)):                   # some steps to it, from either side
                    play.seek(t + R.uniform(-1, 1)*R.choice([0.05, 1.0, 40.0]))
                before = play.heights.copy(), play.owner.copy()
                tiles = play.seek(t)
                self.assertEqual(play.time, t)
                np.testing.assert_array_equal(play.heights, want[t][0])
                np.testing.assert_array_equal(play.owner, want[t][1])
                changed = (before[0] != play.heights) | (before[1] != play.owner)
                for tile in tiles:
                    changed[play.area(tile)] = False
                self.assertFalse(changed.any())                     # nothing outside of the tiles it tells
                self.assertEqual(len(play.seek(t)), 0)
        play.seek(0.0)
        self.assertTrue((play.heights == np.float32(play.high[2])).all() and (play.owner == sim.RAW).all())

    def test_the_middle_of_a_move(self):
        job, g = job_of(box(0, 60, 0, 20, -10, 0), [flat(6)], margin=(0, 0, 0, 0, 0, 0))
        path = by_hand(flat(6), (10, 10, 3), [("rapid", 10., 10., 1.), ("line", 10., 10., -2., "plunge"),
                                              ("line", 50., 10., -2., "cut"), ("rapid", 50., 10., 3.)])
        play, row = playback(job, [path], g, 0.1), 100
        # (piece 0 comes down from the clearance height)
        for t in np.linspace(play.time_of(1), play.time_of(2), 9):
            play.seek(t)
            self.assertAlmostEqual(float(play.heights[row, 100]), min(play.position(t)[0][2], 0.0), places=5)
        for part in (0.1, 0.5, 0.93):
            t = play.time_of(2) + part*(play.time_of(3) - play.time_of(2))
            tiles = play.seek(t)
            x = play.position(t)[0][0]
            cut = play.x[np.flatnonzero(play.heights[row] < -1)]
            self.assertAlmostEqual(cut.min(), 7.0, delta=0.1)
            self.assertAlmostEqual(cut.max(), x + 3.0, delta=0.1)   # the front of the tool, not of the move
            self.assertTrue(len(tiles))
        self.assertAlmostEqual(play.position(play.time_of(2) + (play.time_of(3) - play.time_of(2))/2)[0][0], 30.0, places=6)
        play.seek(play.time_of(3) + 0.05)
        self.assertEqual(len(play.seek(play.time_of(3) + 0.1)), 0)  # going up cuts nothing

    def test_drill_tip_and_open_hole(self):
        job, g = job_of(box(0, 20, 0, 20, -6, 0), [drill(5)], margin=(0, 0, 0, 0, 0, 0))
        path = by_hand(drill(5), (10, 10, 3), [("line", 10., 10., -4., "plunge"), ("line", 10., 10., -8., "plunge"),
                                               ("rapid", 10., 10., 3.)])
        play = playback(job, [path], g, 0.1)
        away = np.hypot(play.x[None, :] - 10, play.y[:, None] - 10)
        for piece, z in ((1, -4.0), (2, -8.0)):
            play.seek(play.time_of(piece))
            want = np.where(away <= 2.5, z + away/math.tan(math.radians(59)), 0.0)
            np.testing.assert_allclose(play.heights[np.abs(away - 2.5) > 1e-6], want[np.abs(away - 2.5) > 1e-6], atol=1e-5)
        self.assertTrue((play.heights[away < 0.5] < play.low[2]).all())

    def test_rapid_moves_through_material_are_marked(self):
        job, g = job_of(box(0, 60, 0, 20, -10, 0), [flat(6)], margin=(0, 0, 0, 0, 0, 0))
        path = by_hand(flat(6), (10, 10, 3), [
            ("line", 10., 10., -2., "plunge"), ("line", 30., 10., -2., "cut"), ("rapid", 50., 10., -2.),
            ("rapid", 50., 10., 3.), ("rapid", 10., 10., 3.), ("rapid", 10., 10., -1.9), ("rapid", 10., 10., 3.)])
        play = playback(job, [path], g, 0.1)
        self.assertEqual([piece for piece, _ in play.crashes], [3])        # (piece 0 comes down from the clearance)
        self.assertAlmostEqual(play.crashes[0][1], 2.0, places=4)
        play.seek(play.time_of(2))
        self.assertGreaterEqual(play.owner.min(), sim.RAW)
        play.seek((play.time_of(2) + play.time_of(3))/2)
        x = play.position(play.time)[0][0]
        red = play.x[np.flatnonzero(play.owner[100] <= sim.CRASH)]
        self.assertAlmostEqual(red.min(), 32.8, delta=0.4)
        self.assertAlmostEqual(red.max(), x + 2.8, delta=0.4)
        self.assertEqual(sim.CRASH - int(play.owner.min()), 0)      # the place of the toolpath
        play.seek(play.duration)
        self.assertAlmostEqual(float(play.heights[100, 450]), -2.0)

    def test_thin_tools_and_cell_size(self):
        job, g = job_of(box(0, 400, 0, 300, -5, 0), [flat(0.3)], margin=(0, 0, 0, 0, 0, 0))
        path = by_hand(flat(0.3), (20.03, 20.03, 3), [("line", 20.03, 20.03, -1., "plunge"), ("line", 300., 200., -1., "cut"),
                                                      ("rapid", 300., 200., 3.)])
        play = playback(job, [path], g)
        self.assertLessEqual(play.heights.size, 1.01*sim.MAX_CELLS)
        play.seek(play.duration)
        cut = play.heights < -0.5
        between = (play.x > 21) & (play.x < 299)
        self.assertTrue(cut[:, between].any(0).all())               # a line without gaps
        job, g = job_of(box(0, 100, 0, 80, -5, 0), [flat(6)])
        play = playback(job, [by_hand(flat(6), (9, 9, 3), [("line", 9., 9., -1., "plunge"), ("rapid", 9., 9., 3.)])], g)
        self.assertLessEqual(play.heights.size, 1.01*sim.CELLS)
        self.assertAlmostEqual(play.heights.shape[1]*play.cell, 110.0, places=6)

    def test_speed(self):
        """a normal frame at 20 times the speed of the machine on a million cells, and a jump"""
        solid = box(0, 200, 0, 200, -20, 0) - rounded(8, 192, 8, 192, -10, 1, 6)
        job, g = job_of(solid, [flat(6)], margin=(0, 0, 0, 0, 0, 1))
        operation(job, "face")
        operation(job, "pocket", floors(job, g, -10.0))
        began = time.perf_counter()
        play = playback(job, made(job, g), g, 0.2)
        ready = time.perf_counter() - began
        self.assertEqual(play.heights.size, 1_000_000)
        self.assertLess(play.kept_bytes, sim.KEEP_BYTES)
        steps, jumps = [], []
        for start in np.linspace(0.05, 0.9, 12)*play.duration:
            for k in range(12):
                began = time.perf_counter()
                play.seek(start + k*20/30)
                (steps if k else jumps).append(time.perf_counter() - began)
        self.assertLess(ready, 10.0)                                # (all with much room for a busy machine)
        self.assertLess(np.median(steps), 0.1)                      # (1 ms on a quiet machine)
        self.assertLess(np.median(jumps), 1.0)

    def test_a_tool_change_has_two_places_at_one_time(self):
        job, g = plate_job()
        toolpaths = made(job, g)
        play, line = playback(job, toolpaths, g, 0.5), timeline(job, toolpaths, g)
        told = 0
        for piece in range(-1, len(play.times)):
            (tip, at, _), t = play.position(play.moment(piece)), play.time_of(piece)
            self.assertLessEqual(abs(play.moment(piece) - t), 1.1e-5)
            if any(t == when for when, _old, _new in play.changes) and at + 1 < len(play.tools) and \
                    play.tools[at] != play.tools[at + 1]:
                told += 1                                           # up there with the old tool
                self.assertEqual(at, piece)
                np.testing.assert_allclose(tip, line["points"][piece + 1], atol=1e-3)
                self.assertGreater(np.hypot(*(play.position(t)[0] - tip)[:2]), 1.0)
            else:
                self.assertEqual(play.moment(piece), t)
        self.assertEqual(told, len(play.changes))

    def test_nothing_to_play_and_cancel(self):
        job, g = plate_job()
        with self.assertRaises(ValueError):
            sim.Playback(job, [], g, None)
        with self.assertRaises(ValueError):
            playback(job, [by_hand(flat(6), (0, 0, 3), [])], g)
        toolpaths, told = made(job, g), []
        with self.assertRaises(gcode.Cancelled):
            playback(job, toolpaths, g, 0.1, progress=lambda percent, text: told.append(percent),
                     cancelled=lambda: len(told) > 2)
        told = []
        playback(job, toolpaths, g, 0.2, progress=lambda percent, text: told.append((percent, text)))
        self.assertEqual(told, sorted(told, key=lambda item: item[0]))
        self.assertEqual((told[0][0], told[-1][0]), (0, 100))


class Comparison(unittest.TestCase):
    """what is left over, what is too much, and what is neither"""

    def at(self, play, x, y):
        what, difference = play.comparison()
        i, j = int(np.argmin(np.abs(play.y - y))), int(np.argmin(np.abs(play.x - x)))
        return int(what[i, j]), float(difference[i, j])

    def shares(self, play):
        return np.bincount(play.comparison()[0].ravel(), minlength=8)

    def test_a_correct_job(self):
        job, g = plate_job()
        play = playback(job, made(job, g), g)
        play.prepare_comparison()
        self.assertEqual(play.time, 0.0)                            # it leaves the state as it was
        self.assertEqual(self.at(play, 5, 5), (sim.REMAINING, 1.0))
        self.assertEqual(self.at(play, 30, 20), (sim.REMAINING, 5.0))
        self.assertEqual(self.at(play, 10, 20), (sim.REMAINING, 11.0))
        self.assertEqual(self.at(play, 68.5, -8.5)[0], sim.STOCK)
        self.assertEqual(self.shares(play)[sim.OVERCUT], 0)
        for t in np.linspace(0, play.duration, 9):
            play.seek(t)
            self.assertEqual(self.shares(play)[sim.OVERCUT], 0)
        found = self.shares(play)
        self.assertEqual(found[sim.REMAINING], 0)
        self.assertEqual(found[sim.ALLOWED] + found[sim.HIDDEN], 0)
        self.assertGreater(found[sim.TAB]*play.cell**2, 3*5*5)
        for x, y, what in ((5, 5, sim.FITS), (30, 20, sim.FITS), (10, 20, sim.GONE), (-3, 5, sim.GONE), (68.7, 48.7, sim.STOCK)):
            self.assertEqual(self.at(play, x, y)[0], what, (x, y))
        rows, columns = slice(20, 90), slice(40, 200)               # a window shows the same
        for whole, part in zip(play.comparison(), play.comparison(rows, columns)):
            np.testing.assert_array_equal(whole[rows, columns], part)

    def test_faults(self):
        """a hole nobody drills, a wall and a floor that keep something, and a gouge"""
        solid = box(0, 60, 0, 40, -10, 0) - rounded(20, 42, 10, 30, -4, 1, 4) - hole(10, 20, 2.5)
        job, g = job_of(solid, [flat(6)], margin=(9, 9, 9, 9, 0, 0))
        operation(job, "pocket", floors(job, g, -4.0), floor_allowance=0.3, stock_to_leave=0.5)
        operation(job, "profile", stock_to_leave=0.6)
        toolpaths = made(job, g)
        toolpaths.append(by_hand(flat(6), (52, 8, 3), [("line", 52., 8., -0.4, "plunge"), ("line", 52., 30., -0.4, "cut"),
                                                       ("rapid", 52., 30., 3.)], "c"))
        play = playback(job, toolpaths, g, 0.1)
        play.seek(play.duration)
        for x, y, what, value in ((10, 20, sim.REMAINING, 10.0), (30, 20, sim.REMAINING, 0.3), (20.25, 20, sim.REMAINING, 4.0),
                                  (-0.3, 20, sim.REMAINING, 10.0), (52, 20, sim.OVERCUT, -0.4), (5, 5, sim.FITS, 0.0),
                                  (-8, -8, sim.STOCK, 0.0)):
            found = self.at(play, x, y)
            self.assertEqual(found[0], what, (x, y))
            self.assertAlmostEqual(found[1], value, places=4)

    def left(self, solid, margin, *operations):
        """playback at the end of a job with the margins left, right, front, back; what sticks to the part in mm2"""
        job, g = job_of(solid, [flat(6)], margin=(*margin, 0, 1))
        operation(job, "face")
        for kind, values in operations:
            operation(job, kind, **values)
        play = playback(job, made(job, g), g, 0.1)
        play.seek(play.duration)
        return play, self.shares(play)[sim.REMAINING]*play.cell**2

    def test_a_leftover_at_the_edge_of_the_stock_is_a_leftover(self):
        """the same skin, the same full gap, whether or not they reach the edge of the stock"""
        plate = box(0, 60, 0, 40, -10, 0)
        gap = plate - box(28, 32, -1, 15, -20, 5)
        skin = {"stock_to_leave": 0.5}
        for name, solid, values, points in (("skin", plate, skin, ((-0.3, 20), (60.3, 20), (30, 40.3))),
                                            ("gap", gap, {}, ((30, 3), (30, 10), (29, 14)))):
            areas = {}
            for margin in ((9, 9, 9, 9), (9, 9, 0, 9), (9, 0, 9, 9), (0, 9, 0, 9), (0, 0, 0, 0), (4, 4, 4, 4)):
                play, areas[margin] = self.left(solid, margin, ("profile", values))
                for x, y in points:
                    if x < play.low[0] or x > play.high[0] or y > play.high[1]:
                        continue
                    self.assertEqual(self.at(play, x, y), (sim.REMAINING, 10.0), (name, margin, x, y))
                self.assertEqual(self.at(play, 5, 5)[0], sim.FITS)
                if margin[0] == margin[1] == 9:
                    self.assertEqual(self.at(play, -8, 20)[0], sim.STOCK)            # behind the cut
                    self.assertEqual(self.at(play, -4, 20)[0], sim.GONE)
            if name == "gap":                                       # (nothing of it depends on the stock around)
                self.assertGreater(areas[9, 9, 9, 9], 50.0)
                for margin, area in areas.items():
                    self.assertAlmostEqual(area, areas[9, 9, 9, 9], delta=0.5, msg=margin)
            else:                                                   # the skin (less one cell at the wall) of three sides
                self.assertAlmostEqual(areas[9, 9, 9, 9], 200*0.4, delta=2.0)
                self.assertAlmostEqual(areas[9, 9, 0, 9], 140*0.4, delta=2.0)
        # the correct cut leaves nothing, wherever the edge of the stock is
        for margin in ((9, 9, 0, 9), (0, 9, 0, 9), (4, 4, 4, 4), (0, 0, 0, 0)):
            self.assertEqual(self.left(plate, margin, ("profile", {}))[1], 0.0, margin)

    def test_a_cut_that_is_not_deep_enough_leaves_the_part_in_the_stock(self):
        plate = box(0, 60, 0, 40, -10, 0)
        # the cut is 6 mm wide, round at the corners; its first and its last cell do not count
        for margin, cut in (((9, 9, 9, 9), 200*6 + math.pi*36), ((9, 9, 0, 9), 140*6 + math.pi*18)):
            play, area = self.left(plate, margin, ("profile", {"bottom": "value", "depth": 8.0}))
            self.assertEqual(self.at(play, -3, 20), (sim.REMAINING, 2.0))
            self.assertEqual(self.at(play, 30, 45), (sim.REMAINING, 2.0))
            self.assertEqual(self.at(play, -8, 20)[0], sim.STOCK)
            self.assertLess(area, cut)
            self.assertGreater(area, 0.94*cut)
        play, area = self.left(plate, margin, ("profile", {"bottom": "value", "depth": 8.0}), ("profile", {}))
        self.assertEqual(area, 0.0)                                 # (the second one goes through)

    def test_every_part_of_the_job_is_judged_by_its_own_cut(self):
        """two plates: the same stock is left whether one Profile goes around both or each has its own"""
        solid = box(0, 30, 0, 40, -10, 0) + box(60, 90, 0, 40, -10, 0)
        def left(solid, *depths):                                   # of one Profile, or of that of either plate; None: through
            job, g = job_of(solid, [flat(6)], margin=(9, 9, 9, 9, 0, 1))
            operation(job, "face")
            for k, depth in enumerate(depths):
                tops = [ref for ref in floors(job, g, 0.0) if (ref["signature"][0] > 45) == k] if len(depths) > 1 else ()
                self.assertEqual(len(tops), len(depths) - 1)
                operation(job, "profile", tops, **({} if depth is None else {"bottom": "value", "depth": depth}))
            play = playback(job, made(job, g), g, 0.1)
            play.seek(play.duration)
            return play, play.comparison(), self.shares(play)[sim.REMAINING]*play.cell**2
        for depth in (8.0, 9.5):
            one, two = left(solid, depth), left(solid, depth, depth)
            np.testing.assert_array_equal(one[0].heights, two[0].heights)
            for a, b in zip(one[1], two[1]):
                np.testing.assert_array_equal(a, b)
            for x in (-3, 33, 57, 93):
                self.assertEqual(self.at(two[0], x, 20), (sim.REMAINING, 10.0 - depth), x)
            self.assertEqual(self.at(two[0], 45, 20)[0], sim.STOCK)
        play, _, area = left(solid, None, 8.0)                      # only the right one is not free
        self.assertAlmostEqual(area, two[2]/2, delta=1.0)
        self.assertEqual([self.at(play, x, 20)[0] for x in (-3, 33, 57, 93)], [sim.GONE]*2 + [sim.REMAINING]*2)
        self.assertEqual(left(solid, None, None)[2], 0.0)
        # the right one is a boss on a flange now: its contour is a step, and nobody cuts around the flange
        flange = box(0, 30, 0, 40, -10, 0) + box(60, 90, 0, 40, -10, -5) + box(65, 85, 5, 35, -10, 0)
        play, (what, _), area = left(flange, 8.0, 5.0)              # (the round tool leaves the corners of the flange)
        self.assertEqual(((what == sim.REMAINING) & (play.x > 45) & ((play.x < 60) | (play.x > 90))).sum(), 0)
        self.assertAlmostEqual(area - (what[:, play.x > 45] == sim.REMAINING).sum()*play.cell**2, two[2]/2, delta=1.0)
        self.assertEqual([self.at(play, x, 20)[0] for x in (-3, 33, 57, 62)], [sim.REMAINING]*2 + [sim.STOCK, sim.FITS])
        # one Profile for the plate and the boss: only what goes around the plate counts
        job, g = job_of(flange, [flat(4)], margin=(9, 9, 9, 9, 0, 1))
        operation(job, "face")
        operation(job, "profile", floors(job, g, 0.0), bottom="value", depth=5.0)
        play = playback(job, made(job, g), g, 0.1)
        play.seek(play.duration)
        self.assertEqual([self.at(play, x, 20)[0] for x in (-2, 32, 58, 62)], [sim.REMAINING]*2 + [sim.STOCK, sim.FITS])

    def test_stock_nobody_cuts(self):
        gap = box(0, 60, 0, 40, -10, 0) - box(25, 35, -1, 15, -20, 5)
        play, area = self.left(gap, (0, 0, 0, 0))                   # no larger than the part: the gap is a fault
        self.assertEqual(self.at(play, 30, 5), (sim.REMAINING, 10.0))
        self.assertAlmostEqual(area, 150.0, delta=6.0)
        play, area = self.left(gap, (5, 5, 5, 5))                   # nothing cuts the outline: that is meant to stay
        self.assertEqual((self.at(play, 30, 5)[0], self.at(play, -2, 20)[0], area), (sim.STOCK, sim.STOCK, 0.0))
        play, area = self.left(gap, (5, 5, 0, 5))                   # nothing beside the part in front of the gap
        self.assertEqual((self.at(play, 30, 5)[0], self.at(play, -2, 20)[0]), (sim.REMAINING, sim.STOCK))

    def test_the_rim_of_a_tab_is_no_leftover(self):
        """the stock behind a tab begins on a curve"""
        job, g = job_of(hole(0, 0, 18, -8, 0), [flat(6)], margin=(9, 9, 9, 9, 0, 0))
        operation(job, "profile", tabs={"count": 4, "width": 6.0, "height": 1.5})
        play = playback(job, made(job, g), g, 0.05)
        play.seek(play.duration)
        found = self.shares(play)
        self.assertGreater(found[sim.TAB]*play.cell**2, 4*6*5)
        self.assertEqual(found[sim.REMAINING], 0)

    def test_allowed_cuts_and_overhangs(self):
        solid = box(0, 60, 0, 40, -10, 0) - hole(0, 0, 2, -1, 25).rotate((0, 90, 0)).translate((40, 10, -5))
        sk = cad.Sketch("XY")
        corners = [cad.Vertex(*p) for p in ((8, 20), (30, 20), (30, 34), (8, 34))]
        sk.vertices += corners
        sk.segments += [cad.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
        job, g = job_of(solid, [flat(4)], sketches=[paths.sketch_snapshot({"name": "s", "sketch": sk})])
        operation(job, "face")
        op = operation(job, "pocket", [{"kind": "sketch", "name": "s", "loop": None}], bottom="value", depth=3.0)
        operation(job, "profile")
        toolpaths = made(job, g)
        self.assertTrue(toolpaths[1].get("allowed"))
        deeper = by_hand(flat(4), (12, 27, 3), [("line", 12., 27., -3.5, "plunge"), ("rapid", 12., 27., 3.)], "x")
        play = playback(job, toolpaths + [deeper], g, 0.1)
        play.seek(play.operations[2][2])
        self.assertEqual(self.at(play, 20, 27), (sim.ALLOWED, 0.0))
        self.assertEqual(self.at(play, 12, 27), (sim.ALLOWED, 0.0))
        self.assertEqual(self.at(play, 50, 10), (sim.HIDDEN, 0.0))
        self.assertEqual(self.at(play, 50, 20), (sim.FITS, 0.0))
        found = self.shares(play)
        self.assertEqual(found[sim.OVERCUT] + found[sim.REMAINING], 0)
        play.seek(play.duration)
        what, value = self.at(play, 12, 27)                         # deeper than the user allowed
        self.assertEqual(what, sim.OVERCUT)
        self.assertAlmostEqual(value, -0.5, places=4)
        op["bottom"] = "auto"                                       # without a depth of the user nothing is allowed
        play = playback(job, toolpaths, g, 0.2)
        play.seek(play.duration)
        self.assertEqual(self.at(play, 20, 27)[0], sim.OVERCUT)

    def test_a_cut_out_piece_and_the_floor_of_the_stock_are_no_faults(self):
        solid = box(0, 60, 0, 50, -6, 0) - rounded(15, 45, 10, 40, -20, 1, 5)
        job, g = job_of(solid, [flat(4)], margin=(6, 6, 6, 6, 1, 0))
        inside = [{"kind": "outline"}]
        operation(job, "profile", inside)
        toolpaths = made(job, g)
        ring = [(18., 13.), (42., 13.), (42., 37.), (18., 37.), (18., 13.)]
        moves = [("line", 18., 13., -7., "plunge"), *(("line", x, y, -7., "cut") for x, y in ring[1:]), ("rapid", 18., 13., 3.)]
        toolpaths.append(by_hand(flat(6), (18, 13, 3), moves, "w"))
        play = playback(job, toolpaths, g, 0.1)
        self.assertEqual(self.at(play, 30, 25)[0], sim.STOCK)       # it falls out at the end
        self.assertEqual(self.at(play, 18, 25)[0], sim.REMAINING)
        play.seek(play.duration)
        self.assertEqual(self.at(play, 30, 25)[0], sim.STOCK)
        self.assertEqual(self.at(play, 18, 25)[0], sim.GONE)
        self.assertEqual(self.at(play, -2, 25)[0], sim.STOCK)       # the slot ends in the stock under the part
        self.assertLess(self.shares(play)[sim.REMAINING]*play.cell**2, 25*(1 - math.pi/4)*4)


class Picture(unittest.TestCase):
    """the quads the window draws"""

    KINDS = {sim.MATERIAL: 3, sim.OPERATION: 12, sim.COMPARED: sim.COMPARED_CLASSES}

    def colors(self, kind):
        """a red of its own for every class"""
        return np.column_stack((0.1 + 0.8*np.arange(self.KINDS[kind])/self.KINDS[kind], *[np.zeros(self.KINDS[kind])]*2))

    def corners(self, surface):
        """(n, 4, 3): column and row of the edges of the cells, height"""
        data, play = surface.data[:surface.size], surface.play
        P = np.stack([data["p"][:, :, k] for k in range(3)], axis=2).astype(float)
        P = P[(P != 0).any((1, 2))]                                 # (without the places nobody uses)
        for k, (edges, size) in enumerate(((play.x, play.heights.shape[1]), (play.y, play.heights.shape[0]))):
            at = (P[:, :, k] - (edges[0] - play.cell/2))/play.cell
            self.assertLess(np.abs(at - np.round(at))[at < size - 1].max(), 0.02)      # (the last cell may be wider)
            P[:, :, k] = np.minimum(np.round(at), size)
        return P

    def test_it_is_the_closed_body_of_the_height_map(self):
        """Every cell has one top at its height and one underside, open cells none; the walls close the body: all
        faces look outwards, so their sizes cancel and the volume is that of the cells."""
        for seed in (1, 4, 6):
            job, g = random_job(seed)
            toolpaths = made(job, g)
            play = playback(job, toolpaths, g, 0.4)
            surface = sim.Surface(play)
            surface.paint(sim.OPERATION, self.colors(sim.OPERATION))
            for part in (0.0, 0.31, 0.78, 1.0):
                with self.subTest(seed=seed, part=part):
                    surface.update(play.seek(part*play.duration))
                    P, low = self.corners(surface), float(play.low[2])
                    z = np.where(play.heights <= low + 1e-3, low, np.maximum(play.heights, low)).astype(float)
                    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                    tops, under, count = np.full(z.shape, low), np.zeros(z.shape), np.zeros(z.shape)
                    for quad in P[normal[:, 2] != 0]:
                        (x0, y0), (x1, y1) = quad[:, :2].min(0).astype(int), quad[:, :2].max(0).astype(int)
                        up = np.cross(quad[1] - quad[0], quad[2] - quad[0])[2] > 0
                        (count if up else under)[y0:y1, x0:x1] += 1
                        if up:
                            tops[y0:y1, x0:x1] = quad[0, 2]
                    np.testing.assert_allclose(tops, z, atol=1e-5)
                    np.testing.assert_array_equal(count, z > low)
                    np.testing.assert_array_equal(under, z > low)
                    np.testing.assert_allclose(normal.sum(0), 0.0, atol=0.02)
                    volume = (P[:, 0]*normal).sum()/3
                    self.assertAlmostEqual(volume, float((z - low).sum()), delta=0.02)
                    walls = P[normal[:, 2] == 0]
                    self.assertTrue(((walls[:, :, 0] == walls[:, :1, 0]).all(1) | (walls[:, :, 1] == walls[:, :1, 1]).all(1)).all())
                    edge = np.pad(z, 1, constant_values=low)
                    self.assertAlmostEqual(np.abs(normal[normal[:, 2] == 0]).sum(), delta=0.02, second=float(
                        np.abs(np.diff(edge, axis=0)).sum() + np.abs(np.diff(edge, axis=1)).sum()))

    def test_changed_tiles_are_enough(self):
        """after any jumps it is the same picture as a new one, and changes() leads a copy there"""
        job, g = random_job(3)
        toolpaths = made(job, g)
        play, R = playback(job, toolpaths, g, 0.25), np.random.default_rng(5)
        for kind in self.KINDS:
            surface, copy, at = sim.Surface(play), None, 0.3*play.duration
            play.seek(at)
            surface.paint(kind, self.colors(kind))
            parts = 0
            for step in range(24):
                at = R.uniform(0, play.duration) if step % 6 == 0 else at + R.uniform(-3, 9)
                surface.update(play.seek(at))
                new = surface.changes()
                if new is None:
                    copy = surface.data.copy()
                else:
                    parts += 1
                    for first, end in new:
                        copy[first:end] = surface.data[first:end]
                self.assertEqual(copy[:surface.size].tobytes(), surface.data[:surface.size].tobytes())
                self.assertEqual(surface.changes(), [])
            self.assertGreater(parts, 12)
            again = sim.Surface(play)
            again.paint(kind, self.colors(kind))
            quads = [sorted(row.tobytes() for row in one.data[:one.size] if row["c"].any()) for one in (surface, again)]
            self.assertEqual(*quads)

    def test_colours_tell_what_happened(self):
        job, g = job_of(box(0, 60, 0, 40, -10, 0), [flat(6), flat(4)], margin=(5, 5, 5, 5, 0, 1))
        toolpaths = [by_hand(flat(6), (10, 10, 3), [("line", 10., 10., -2., "plunge"), ("line", 30., 10., -2., "cut"),
                                                    ("rapid", 30., 10., 3.)]),
                     by_hand(flat(4), (10, 30, 3), [("rapid", 10., 30., -1.), ("rapid", 30., 30., -1.),
                                                    ("rapid", 30., 30., 3.)], uid="b")]
        play = playback(job, toolpaths, g, 0.5)
        play.seek(play.duration)
        for kind in self.KINDS:
            surface = sim.Surface(play)
            colors = np.zeros((self.KINDS[kind], 3))
            seen = {}
            for name, (x, y, z) in {"raw": (50.2, 35.2, None), "cut": (20.2, 10.2, None), "rapid": (20.2, 30.2, None),
                                    "wall": (20.2, 32.0, -0.5), "side": (20.2, -5.0, -0.5)}.items():
                hits = []
                for k in range(len(colors)):                        # one class after the other is lit
                    colors[:] = 0
                    colors[k] = 1
                    surface.paint(kind, colors)
                    data = surface.data[:surface.size]
                    P = data["p"]
                    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                    use = (P[:, :, 0].min(1) <= x) & (P[:, :, 0].max(1) >= x) & (P[:, :, 1].min(1) <= y + 0.1) & \
                        (P[:, :, 1].max(1) >= y - 0.1)
                    use &= n[:, 2] > 0 if z is None else (n[:, 2] == 0) & (P[:, :, 2].min(1) < z) & (P[:, :, 2].max(1) > z)
                    self.assertTrue(use.any())
                    if data["c"][use][:, :, 0].any():
                        hits.append(k)
                seen[name] = hits
            less, more = sim.FIRST_LESS, sim.FIRST_MORE
            self.assertEqual(seen, {
                sim.MATERIAL: {"raw": [0], "cut": [2], "rapid": [1], "wall": [1], "side": [0]},
                sim.OPERATION: {"raw": [0], "cut": [2], "rapid": [1], "wall": [1], "side": [0]},
                # 1 mm above the part; 2 mm too deep; beside the part the stock may stay
                sim.COMPARED: {"raw": [more + 2], "cut": [less + 2], "rapid": [1], "wall": [1], "side": [sim.FIRST]}}[kind])

    def test_speed(self):
        solid = box(0, 200, 0, 200, -20, 0) - rounded(8, 192, 8, 192, -10, 1, 6)
        job, g = job_of(solid, [flat(6)], margin=(0, 0, 0, 0, 0, 1))
        operation(job, "pocket", floors(job, g, -10.0))
        play = playback(job, made(job, g), g, 0.2)
        surface, times = sim.Surface(play), []
        surface.paint(sim.MATERIAL, self.colors(sim.MATERIAL))
        for start in np.linspace(0.05, 0.9, 6)*play.duration:
            for k in range(12):
                tiles = play.seek(start + k*20/30)
                began = time.perf_counter()
                surface.update(tiles)
                times.append(time.perf_counter() - began)
        self.assertLess(np.median(times), 0.1)                     # (3 ms on a quiet machine)
        self.assertLess(surface.size, 100_000)


if __name__ == "__main__":
    unittest.main()
