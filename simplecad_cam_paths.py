"""
SimpleCAD CAM - geometry and toolpaths (belongs to the CAM add-on, simplecad_cam.py).

No windows here: the module reads the snapshot of a part and the settings of an operation and
makes the path of the tool centre (those of cone tools, for chamfers, engravings and V-carves, are in
simplecad_cam_cone.py). The result is neutral (straight and circular moves with feed
names); simplecad_cam_gcode.py turns it into a program and checks it.

  * Everything is in setup coordinates: x, y in the table plane, z along the spindle, the tool
    comes from above. setup_axes() gives the axes for the side of the part that looks up.
    The work zero is unknown here, so moving it never makes a toolpath outdated.
  * A flat region is an exact outline (lines and arcs) together with a fine polygon of it.
    Offsets and booleans run on the polygon (Clipper2 inside manifold3d); the result is put back
    on the circles it must consist of: an outline with corners of radius r, offset by R, has
    corners of exactly r + R. So the machine gets lines and arcs, not thousands of chords.
  * What the tool may touch comes from the part itself: section_above(z) is everything of the part
    higher than z seen from the spindle. The tool centre stays out of that region grown by the
    tool radius at every level, whatever outline was picked. What is lost by that is said in a
    message.
  * Only a cut the user has drawn himself, in a sketch and with a depth of his own, may go into the
    solid part. Its toolpath says where ("allowed", made from the sketch and the depth, never from
    the path), so that the checks can hold the path to exactly that.
  * Climb milling with a clockwise spindle: the wall is on the right of the direction of travel.
  * Something that cannot be cut safely is left out of the path and reported ("error" when an
    operation or a region is missing, "warning" when material stays). Nothing is guessed.

Toolpath and geometry reference formats: see generate() and PartGeometry.resolve().
"""
import copy
import hashlib
import json
import math
import traceback
from collections import OrderedDict

import numpy as np

import SimpleCAD as cad        # the running application (SimpleCAD.load_addon registers it)

PATH_VERSION = 6               # part of every key: a changed algorithm makes stored paths outdated
TEXT = "text"                  # "loop" of a reference to all the letters of a sketch and nothing else of it
CHORD = 0.002                  # mm, largest chord error of the polygons offsets are made with
SNAP = 0.0035                  # mm, distance of an offset polygon from the circle it belongs to
SLACK = 0.006                  # mm, the part may come this much closer than the tool radius
WALL = 0.05                    # mm of material beside a contour that have to stay, else its wall is gone
WALL_SEEN = 0.3                # mm beside a contour the checks look at, see _keep
TRACED = 0.041                 # mm, a wall this close to a drawn contour is the one it was drawn along
                               # (the checks report what goes more than 0.05 mm into the part; they walk an
                               # arc in chords, 0.005 mm, and its path may be SNAP off: that has to fit in)
MOST_PASSES = 2000             # more passes than this are a slip of the pen, not a job
ON_EDGE = 0.1                  # mm, a line may run this far inside the part and is still on its edge
MAX_SAG = 0.2                  # mm, a bore whose facets reach in farther is no bore
REST_AREA = 0.05               # mm2, uncut patches smaller than this are not worth a message
CONE_ROOM = 0.02               # mm, the cone goes on this much above a chamfer when the program sets the height
KNOWN_GAP = 1.0                # mm, rapid moves end this much above material the operation cut
# Deepest hole (x diameter) without pulling the drill out: chips jam sooner in metal.
PLAIN_DRILLING, PLAIN_DRILLING_METAL = 5.0, 3.0
METALS = ("Aluminium", "Steel", "Brass")
PECK_GAP = 0.5                 # mm, and this much above the last depth of a drilled hole
HOLE_TOL = 0.05                # mm, difference between hole and drill that needs no message
TAB_HOLD = 1.0                 # mm, the stock behind a tab has to be at least this wide
TOOL_SIZES = (12.0, 10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5)     # for proposals


class CamError(ValueError):
    """Something the user has to change; the text says what."""


class Cancelled(Exception):
    pass


class _NoEntry(Exception):
    """No safe way into the material for this tool here."""


# ── setup ─────────────────────────────────────────────────────────────────────
_UP = {"+Z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "-Z": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
       "+X": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "-X": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
       "+Y": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), "-Y": ((1, 0, 0), (0, 0, 1), (0, -1, 0))}


def setup_axes(up="+Z", turn=0):
    """Rows u, v, w of the setup in world coordinates (right-handed): `up` is the side of the part
    that looks to the spindle, `turn` turns the part on the table (0 / 90 / 180 / 270 degrees)."""
    if up not in _UP:
        raise CamError(f"Unknown setup direction '{up}'.")
    u, v, w = (np.array(axis, float) for axis in _UP[up])
    for _ in range(int(round(float(turn or 0) / 90.0)) % 4):
        u, v = v, -u
    return np.array((u, v, w)) + 0.0            # (+ 0.0: no negative zeros)


# ── segments ──────────────────────────────────────────────────────────────────
# {"kind": "line", "a", "b"} | {"kind": "arc" | "circle", "a", "b", "c", "r", "ccw"}. Arcs made here
# also carry "sweep" (signed angle), so an arc with nearly equal ends cannot turn into a circle.
def _sweep(seg):
    if "sweep" in seg:
        return seg["sweep"]
    sign = 1.0 if seg["ccw"] else -1.0
    if seg["kind"] == "circle":
        return sign * math.tau
    c = seg["c"]
    turn = math.atan2(seg["b"][1] - c[1], seg["b"][0] - c[0]) - \
        math.atan2(seg["a"][1] - c[1], seg["a"][0] - c[0])
    return sign * ((sign * turn) % math.tau)


def _length(seg):
    return math.dist(seg["a"], seg["b"]) if seg["kind"] == "line" else abs(_sweep(seg)) * seg["r"]


def _reversed(segs):
    out = []
    for seg in reversed(segs):
        new = dict(seg, a=seg["b"], b=seg["a"])
        if seg["kind"] != "line":
            new["ccw"] = not seg["ccw"]
            new["sweep"] = -_sweep(seg)
        out.append(new)
    return out


def _arc(c, r, start, sweep):
    """Arc about c from the angle `start` over the signed angle `sweep`."""
    end = start + sweep
    return {"kind": "arc", "c": (float(c[0]), float(c[1])), "r": float(r), "ccw": sweep > 0,
            "sweep": float(sweep), "a": (c[0] + r * math.cos(start), c[1] + r * math.sin(start)),
            "b": (c[0] + r * math.cos(end), c[1] + r * math.sin(end))}


def _part(seg, s0, s1, length):
    """The piece of a segment between two distances from its start."""
    if s0 <= 1e-9 and s1 >= length - 1e-9:
        return seg
    if seg["kind"] == "line":
        (x0, y0), (x1, y1) = seg["a"], seg["b"]
        f, g = s0 / length, s1 / length
        return {"kind": "line", "a": seg["a"] if s0 <= 1e-9 else (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f),
                "b": seg["b"] if s1 >= length - 1e-9 else (x0 + (x1 - x0) * g, y0 + (y1 - y0) * g)}
    c, r = seg["c"], seg["r"]
    sign = math.copysign(1.0, _sweep(seg))
    start = math.atan2(seg["a"][1] - c[1], seg["a"][0] - c[0])
    out = _arc(c, r, start + sign * s0 / r, sign * (s1 - s0) / r)
    if s0 <= 1e-9:
        out["a"] = seg["a"]
    if s1 >= length - 1e-9:
        out["b"] = seg["b"]
    return out


def _sample(seg, chord=CHORD, least=1):
    """Points of the segment without its last one."""
    a = seg["a"]
    if seg["kind"] == "line":
        return [(float(a[0]), float(a[1]))]
    c, r, sweep = seg["c"], seg["r"], _sweep(seg)
    step = 2.0 * math.acos(max(0.0, 1.0 - chord / r)) if r > chord else 1.0
    n = max(least, 3 if seg["kind"] == "circle" else 1, int(math.ceil(abs(sweep) / step - 1e-9)))
    angle = math.atan2(a[1] - c[1], a[0] - c[0]) + sweep * np.arange(1, n) / n
    return [(float(a[0]), float(a[1]))] + \
        list(zip((c[0] + r * np.cos(angle)).tolist(), (c[1] + r * np.sin(angle)).tolist()))


def _polygon(segs, chord=CHORD):
    return np.array([p for seg in segs for p in _sample(seg, chord)], float)


def _signed_area(points):
    x, y = points[:, 0], points[:, 1]
    x, y = x - x.mean(), y - y.mean()
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


class _Path:
    """A chain of segments measured by its length. Distances of a closed path may run over its
    end (they are taken modulo the length)."""

    def __init__(self, segs, closed):
        self.segs, self.closed = list(segs), closed
        self.lens = [_length(seg) for seg in self.segs]
        self.starts = [0.0]
        for value in self.lens:
            self.starts.append(self.starts[-1] + value)
        self.length = self.starts[-1]
        ends = np.array([p for seg in self.segs for p in _sample(seg, 0.1, 4)] + [self.segs[-1]["b"]])
        self.extent = float(np.hypot(*np.ptp(ends, axis=0)))

    def _find(self, s):
        if self.closed:
            s = s % self.length
        s = min(max(s, 0.0), self.length)
        low, high = 0, len(self.segs) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self.starts[middle] <= s + 1e-9:
                low = middle
            else:
                high = middle - 1
        return low, min(max(s - self.starts[low], 0.0), self.lens[low])

    def cut(self, s0, s1):
        """Segments from s0 to s1 > s0."""
        out = []
        rest = s1 - s0
        k, at = self._find(s0)
        while rest > 1e-9:
            take = min(self.lens[k] - at, rest)
            if take > 1e-9:
                out.append(_part(self.segs[k], at, at + take, self.lens[k]))
                rest -= take
            k, at = k + 1, 0.0
            if k == len(self.segs):
                if not self.closed:
                    break
                k = 0
        return out

    def point(self, s):
        k, at = self._find(s)
        seg = self.segs[k]
        if at >= self.lens[k] - 1e-9:
            return seg["b"]
        return _part(seg, at, self.lens[k], self.lens[k])["a"]

    def tangent(self, s, before=False):
        """Direction of travel at s (behind s, or before it at a corner)."""
        k, at = self._find(s)
        if before and at < 1e-9 and (k or self.closed):
            k = (k - 1) % len(self.segs); at = self.lens[k]
        seg = self.segs[k]
        if seg["kind"] == "line":
            f = max(self.lens[k], 1e-12)
            return ((seg["b"][0] - seg["a"][0]) / f, (seg["b"][1] - seg["a"][1]) / f)
        x, y = _part(seg, 0.0, at, self.lens[k])["b"] if at > 1e-9 else seg["a"]
        sign = math.copysign(1.0, _sweep(seg))
        dx, dy = x - seg["c"][0], y - seg["c"][1]
        f = max(math.hypot(dx, dy), 1e-12)
        return (-sign * dy / f, sign * dx / f)

    def nearest(self, p):
        """(distance, s) of the nearest point of the path."""
        best = (float("inf"), 0.0)
        for seg, start, length in zip(self.segs, self.starts, self.lens):
            if length < 1e-9:
                continue
            (x0, y0), (x1, y1) = seg["a"], seg["b"]
            if seg["kind"] == "line":
                at = ((p[0] - x0) * (x1 - x0) + (p[1] - y0) * (y1 - y0)) / length
            else:
                c, sweep = seg["c"], _sweep(seg)
                sign = math.copysign(1.0, sweep)
                turn = (sign * (math.atan2(p[1] - c[1], p[0] - c[0]) -
                                math.atan2(y0 - c[1], x0 - c[0]))) % math.tau
                if turn > abs(sweep):
                    turn = 0.0 if turn - abs(sweep) > math.tau - turn else abs(sweep)
                at = turn * seg["r"]
            at = min(max(at, 0.0), length)
            q = _part(seg, at, length, length)["a"] if at < length - 1e-9 else seg["b"]
            distance = math.dist(p, q)
            if distance < best[0] - 1e-12:
                best = (distance, start + at)
        return best


# ── polygon -> lines and arcs ─────────────────────────────────────────────────
def _circle(points):
    """Least squares circle (centre, radius, largest deviation) or None."""
    middle = points.mean(0)
    q = points - middle
    c, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * q, np.ones(len(q)))), (q ** 2).sum(1), rcond=None)
    if rank < 3:
        return None
    r = math.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))
    return (float(c[0] + middle[0]), float(c[1] + middle[1])), float(r), \
        float(np.abs(np.hypot(*(q - c[:2]).T) - r).max())


def _sagitta(r, chord):
    return r - math.sqrt(max(r * r - chord * chord / 4.0, 0.0))


def _is_curve(r, chord, sag=0.04):
    """Whether a chord of this length can belong to a tessellated circle: either the difference
    does not matter, or the steps are as fine as only an importer makes them (a drawn polygon
    with 55 sides is unlikely; STEP files come with steps of 0.1 rad)."""
    if r <= 0.0 or chord >= 2.0 * r:
        return False
    s = _sagitta(r, chord)
    return s <= sag or (s <= 0.35 and 2.0 * math.asin(chord / (2.0 * r)) <= math.radians(6.5))


def fit_loop(points, tol=0.002, max_turn=math.radians(37), ratio=1.6, rmax=5000.0):
    """Segments of a closed polygon of the part: lines, arcs (three chords or more) or one full
    circle. The corners of a tessellated curve lie on the curve, so the radius comes out exactly.
    tol: distance of the corners from the arc; ratio: how unequal the chords of one arc may be."""
    P = np.asarray(points, float)
    P = P[np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 1e-6]
    while len(P) > 3:                                          # points inside straight runs
        a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
        s = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(np.linalg.norm(a + b, axis=1), 1e-12)
        flat = np.flatnonzero((s < min(tol, 1e-4)) & ((a * b).sum(1) > 0))
        if not len(flat):
            break
        # the flattest of neighbours goes: just below a corner of the mesh the diagonal of a side gives a point a hair
        # beside the true corner, and that one must not be left in place of the corner
        drop = np.zeros(len(P), bool)
        for k in flat[np.argsort(np.round(s[flat], 7), kind="stable")].tolist():
            if not drop[k - 1] and not drop[(k + 1) % len(P)]:
                drop[k] = True
        P = P[~drop]
    n = len(P)
    if n < 3:
        return []
    d = np.roll(P, -1, 0) - P
    L = np.linalg.norm(d, axis=1)                              # edge i: P[i] -> P[i + 1]
    h = np.arctan2(d[:, 1], d[:, 0])
    turn = (h - np.roll(h, 1) + math.pi) % math.tau - math.pi  # at P[i]
    ccw = bool(turn.sum() > 0)
    if n >= 8 and np.abs(turn).max() < max_turn and ((turn > 0) == ccw).all():
        f = _circle(P)
        if f and f[2] <= tol and f[1] <= rmax and _is_curve(f[1], L.max()):
            p = (float(P[0][0]), float(P[0][1]))
            return [{"kind": "circle", "c": f[0], "r": f[1], "ccw": ccw, "a": p, "b": p,
                     "sweep": math.tau if ccw else -math.tau}]
    # start where no arc can run through
    corner = np.flatnonzero(np.abs(turn) > max_turn)
    start = int(corner[0]) if len(corner) else \
        int(np.argmax(np.maximum(L, np.roll(L, 1)) / np.minimum(L, np.roll(L, 1))))
    P = np.roll(P, -start, 0); turn = np.roll(turn, -start); L = np.roll(L, -start)
    Q = np.vstack((P, P[:1]))
    turns, lengths = turn.tolist(), L.tolist()
    segs, i = [], 0

    def arc(i, j):
        """Circle of the corners i..j, or None. A boolean cuts the first / last chord short: such
        an end lies on the chord, up to its sagitta inside the true circle."""
        t, inner = turn[i + 1:j], L[i + 1:j - 1]
        if np.abs(t).max() > max_turn or not ((t > 0) == (t[0] > 0)).all():
            return None
        if inner.max() > ratio * inner.min() or max(L[i], L[j - 1]) > ratio * inner.max():
            return None
        if len(inner) == 1 and min(L[i], L[j - 1]) * ratio < inner[0]:
            return None                                       # a straight side between two short ones
        f = _circle(Q[i:j + 1])
        if f and f[2] <= tol:
            pass
        elif j - i >= 4:
            f = _circle(Q[i + 1:j])
            if f is None or f[2] > tol:
                return None
            depth = f[1] - np.hypot(*(Q[[i, j]] - f[0]).T)
            if depth.min() < -tol or depth.max() > _sagitta(f[1], inner.max()) + tol:
                return None
        else:
            return None
        chord = max(inner.max(), L[i], L[j - 1])
        if f[1] > rmax or not _is_curve(f[1], chord):
            return None
        # the coarser the steps, the more of them have to be there, and the more alike
        s = _sagitta(f[1], chord)
        if s > 0.01 and (len(inner) < (4 if s > 0.04 else 2) or inner.max() > 1.05 * inner.min()):
            return None
        return f

    while i < n:
        best, j = None, i + 3
        if j <= n and abs(turns[i + 1]) <= max_turn and abs(turns[i + 2]) <= max_turn and \
                turns[i + 1] * turns[i + 2] > 0.0:
            while j <= n:
                f = arc(i, j)
                if f is None and (best is not None or j - i >= 8):
                    break
                if f is not None:
                    best = (j, f)
                j += 1
        a = (float(Q[i][0]), float(Q[i][1]))
        if best:
            j, f = best
            segs.append({"kind": "arc", "c": f[0], "r": f[1], "a": a, "b": (float(Q[j][0]), float(Q[j][1])),
                         "ccw": bool(turns[i + 1] > 0)})
            segs[-1]["sweep"] = math.copysign(sum(2.0 * math.asin(min(1.0, x / (2.0 * f[1])))
                                                  for x in lengths[i:j]), turns[i + 1])
            i = j
        else:
            segs.append({"kind": "line", "a": a, "b": (float(Q[i + 1][0]), float(Q[i + 1][1]))}); i += 1
    if len(segs) > 1 and segs[0]["kind"] == segs[-1]["kind"] == "arc":     # arc across the seam
        s, e = segs[0], segs[-1]
        if s["ccw"] == e["ccw"] and abs(s["r"] - e["r"]) < tol * 5 and math.dist(s["c"], e["c"]) < tol * 5:
            segs[0] = dict(s, a=e["a"], sweep=s["sweep"] + e["sweep"]); segs.pop()
    return _join(segs)


def _join(segs):
    """Put the common points of neighbours on both of them (arcs must begin and end on their
    circle) and set the sweeps; pieces shorter than a micron go. Where two circles come close to
    each other and have no common point a tiny line goes from one to the other."""
    n = len(segs)
    if n < 2:
        return segs
    for k in range(n):
        one, two = segs[k], segs[(k + 1) % n]
        circles = [s for s in (one, two) if s["kind"] != "line"]
        # (where two arcs turn back in a point they are no smooth line, however near they are to touching each other)
        (ax, ay), (bx, by) = _end_tangent(one), _start_tangent(two)
        back = _crossing_point(one, two, one["b"]) if len(circles) == 2 and ax * bx + ay * by < -0.5 else None
        p = _tangent_point(one, two) if circles and back is None else None
        smooth = p is not None
        if p is None and circles:
            p = _crossing_point(one, two, one["b"]) if len(circles) == 2 else \
                _line_crossing(one if two is circles[0] else two, circles[0], one["b"])
        p = p or one["b"]
        for _ in range(12 if len(circles) == 2 and not smooth else len(circles)):
            q = p
            for s in circles:
                rho = math.dist(p, s["c"])
                if rho > 1e-9:
                    p = tuple(c + (x - c) * s["r"] / rho for x, c in zip(p, s["c"]))
            if math.dist(p, q) < 1e-10:
                break
        one["b"] = p
        two["a"] = p
    out = []
    for seg in segs:
        if seg["kind"] == "arc":
            wanted, plain = seg.get("sweep"), dict(seg)
            if not _centre_arc(plain):
                for end in "ab":
                    rho = math.dist(seg[end], seg["c"])
                    plain[end] = tuple(c + (x - c) * seg["r"] / rho for x, c in zip(seg[end], seg["c"]))
            plain.pop("sweep", None)
            sweep = _sweep(plain)
            if wanted is not None:             # the same angle, not a full turn more or less
                sweep += math.tau * round((wanted - sweep) / math.tau)
            seg = dict(plain, sweep=sweep)
            if abs(sweep) * seg["r"] < 1e-6:
                continue
        elif math.dist(seg["a"], seg["b"]) < 1e-6:
            continue
        out.append(seg)
    gaps = [k for k, seg in enumerate(out) if math.dist(out[k - 1]["b"], seg["a"]) > 1e-5]
    for k in reversed(gaps):
        out.insert(k, {"kind": "line", "a": out[k - 1]["b"], "b": out[k]["a"]})
    return out


def _centre_arc(arc):
    """Move the centre by the last micron that makes both ends equally far from it. False when it is not moved because
    that would be more: with ends close to each other a hair between them moves the centre far."""
    (ax, ay), (bx, by), (cx, cy) = arc["a"], arc["b"], arc["c"]
    dx, dy = bx - ax, by - ay
    chord = math.hypot(dx, dy)
    off = math.dist(arc["a"], arc["c"]) - math.dist(arc["b"], arc["c"])
    if abs(off) > 1e-5 and chord <= 4.0 * abs(off):
        return False
    if abs(off) > 1e-9 and chord > 4.0 * abs(off):
        shift = ((ax + bx) / 2.0 - cx) * dx / chord + ((ay + by) / 2.0 - cy) * dy / chord
        if abs(shift) > SNAP:
            return False
        arc["c"] = (cx + shift * dx / chord, cy + shift * dy / chord)
    arc["r"] = math.dist(arc["a"], arc["c"])
    return True


def _crossing_point(one, two, near):
    """The crossing of two circles next to a point, None when it is not where the point is."""
    (x0, y0), r0, (x1, y1), r1 = one["c"], one["r"], two["c"], two["r"]
    d = math.dist(one["c"], two["c"])
    if d < 1e-9:
        return None
    along = (d * d + r0 * r0 - r1 * r1) / (2.0 * d)
    height = r0 * r0 - along * along
    if height <= 0.0:
        return None
    height = math.sqrt(height)
    ex, ey = (x1 - x0) / d, (y1 - y0) / d
    p = min(((x0 + along * ex - f * height * ey, y0 + along * ey + f * height * ex) for f in (1.0, -1.0)),
            key=lambda q: math.dist(q, near))
    return p if math.dist(p, near) < 0.02 else None


def _line_crossing(line, arc, near):
    """The crossing of the line of a segment and a circle next to a point, None when there is none."""
    (ax, ay), (bx, by), (cx, cy) = line["a"], line["b"], arc["c"]
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-6:
        return None
    tx, ty = (bx - ax) / length, (by - ay) / length
    along = (cx - ax) * tx + (cy - ay) * ty
    x, y = ax + along * tx, ay + along * ty
    half = arc["r"] ** 2 - (x - cx) ** 2 - (y - cy) ** 2
    if half <= 0.0:
        return None
    half = math.sqrt(half)
    p = min(((x + f * half * tx, y + f * half * ty) for f in (1.0, -1.0)), key=lambda q: math.dist(q, near))
    return p if math.dist(p, near) < min(0.05, 0.25 * length) else None


def _tangent_point(one, two):
    """Where two neighbours touch when they are meant to go over into each other smoothly, else
    None: the polygon knows that place only to a fraction of a chord."""
    p = one["b"]
    if one["kind"] == "line" or two["kind"] == "line":
        line, arc = (one, two) if one["kind"] == "line" else (two, one)
        if arc["kind"] == "line":
            return None
        c, r = arc["c"], arc["r"]
        length = math.dist(line["a"], line["b"])
        if length < 1e-6:
            return None
        t = ((line["b"][0] - line["a"][0]) / length, (line["b"][1] - line["a"][1]) / length)
        along = (c[0] - p[0]) * t[0] + (c[1] - p[1]) * t[1]
        q = (p[0] + along * t[0], p[1] + along * t[1])
        room = min(length, r * abs(_sweep(arc)))
    else:
        (c, r), (c2, r2) = (one["c"], one["r"]), (two["c"], two["r"])
        length = math.dist(c, c2)
        if length < 1e-6:
            return None
        q = min(((c[0] + f * r * (c2[0] - c[0]) / length, c[1] + f * r * (c2[1] - c[1]) / length)
                 for f in (1.0, -1.0)), key=lambda q: math.dist(q, p))
        if abs(math.dist(q, c2) - r2) > 5e-4:
            return None
        room = min(r * abs(_sweep(one)), r2 * abs(_sweep(two)))
    if abs(math.dist(q, c) - r) > 5e-4 or math.dist(p, q) > 0.25 * room:
        return None
    return q


def _straight_runs(P, tol=0.001):
    """Indices of the corners that are needed to keep an open polyline within tol. Stretches a
    straight line stands for only when it goes on, never back."""
    keep, i, n = [0], 0, len(P)
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            d = P[j + 1] - P[i]
            length = math.hypot(*d)
            if length < 1e-9:
                break
            q = P[i + 1:j + 1] - P[i]
            along = (q @ d) / length
            if np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]).max() / length > tol or \
                    (np.diff(np.r_[0.0, along, length]) < -1e-9).any():
                break
            j += 1
        keep.append(j); i = j
    return keep


def _snap_loop(P, circles):
    """Exact segments of a polygon that came out of an offset or a boolean. Its curved stretches
    can only lie on the given circles (m, 3: x, y, r), all other edges are straight."""
    P = np.asarray(P, float)
    P = P[np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 2e-4]
    n = len(P)
    if n < 3:
        return []
    on = None
    if len(circles):
        low, high = P.min(0) - 0.01, P.max(0) + 0.01
        c, r = circles[:, :2], circles[:, 2]
        near = np.hypot(np.maximum(np.maximum(low[0] - c[:, 0], c[:, 0] - high[0]), 0.0),
                        np.maximum(np.maximum(low[1] - c[:, 1], c[:, 1] - high[1]), 0.0)) <= r
        circles = circles[near]
    if len(circles):
        M = (P + np.roll(P, -1, 0)) / 2.0
        def close(Q):
            out = np.zeros((len(Q), len(circles)), bool)
            for k in range(0, len(circles), 4096):
                part = circles[k:k + 4096]
                out[:, k:k + 4096] = np.abs(np.hypot(Q[:, :1] - part[:, 0], Q[:, 1:] - part[:, 1]) - part[:, 2]) < SNAP
            return out
        at = close(P)
        use = at.any(0)
        circles, at = circles[use], at[:, use]
        on = at & np.roll(at, -1, 0) & close(M) if len(circles) else None
        if on is not None:
            use = on.any(0)
            circles, on = circles[use], on[:, use]
            if not len(circles):
                on = None
    if on is not None:
        nxt = np.roll(P, -1, 0)
        side = np.sign((P[:, :1] - circles[:, 0]) * (nxt[:, 1:] - circles[:, 1]) -
                       (P[:, 1:] - circles[:, 1]) * (nxt[:, :1] - circles[:, 0]))
        for sign in (1.0, -1.0):                                # one circle all around
            full = np.flatnonzero((on & (side == sign)).all(0))
            if len(full):
                x, y, r = circles[full[0]].tolist()
                a = math.atan2(P[0][1] - y, P[0][0] - x)
                p = (x + r * math.cos(a), y + r * math.sin(a))
                return [{"kind": "circle", "c": (x, y), "r": r, "ccw": sign > 0, "a": p, "b": p,
                         "sweep": sign * math.tau}]
        go = ((on & np.roll(on, 1, 0)) & (side == np.roll(side, 1, 0))).any(1)   # an arc may run over P[i]
        start = int(np.argmin(go))
        P, on, side = np.roll(P, -start, 0), np.roll(on, -start, 0), np.roll(side, -start, 0)
        # run[i, j]: number of edges from i on that stay on circle j with the same sense
        run = np.zeros((n + 1, len(circles)), np.int32)
        for i in range(n - 1, -1, -1):
            same = on[i + 1] & (side[i + 1] == side[i]) if i + 1 < n else False
            run[i] = np.where(on[i], np.where(same, run[i + 1] + 1, 1), 0)
        best = run.argmax(1)
        length = run[np.arange(n + 1), best]
    Q = np.vstack((P, P[:1]))
    segs, i, open_from = [], 0, 0

    def lines(i, j):
        if j > i:
            keep = _straight_runs(Q[i:j + 1])
            for a, b in zip(keep, keep[1:]):
                segs.append({"kind": "line", "a": tuple(Q[i + a].tolist()), "b": tuple(Q[i + b].tolist())})

    while i < n:
        if on is not None and length[i] >= 2:
            j = i + int(length[i])
            x, y, r = circles[best[i]].tolist()
            sign = float(side[i, best[i]])
            steps = np.linalg.norm(Q[i + 1:j + 1] - Q[i:j], axis=1)
            sweep = sign * float((2.0 * np.arcsin(np.minimum(1.0, steps / (2.0 * r)))).sum())
            if abs(sweep) * r > 0.01:
                lines(open_from, i)
                segs.append({"kind": "arc", "c": (x, y), "r": r, "ccw": sign > 0, "sweep": sweep,
                             "a": tuple(Q[i].tolist()), "b": tuple(Q[j].tolist())})
                i = open_from = j
                continue
        i += 1
    lines(open_from, n)
    if len(segs) > 2 and segs[0]["kind"] == segs[-1]["kind"] == "line":    # a line over the seam
        a, b, c = np.array(segs[-1]["a"]), np.array(segs[0]["a"]), np.array(segs[0]["b"])
        if len(_straight_runs(np.array((a, b, c)))) == 2:
            segs[0]["a"] = segs[-1]["a"]; segs.pop()
    return _join(segs)


# ── regions ───────────────────────────────────────────────────────────────────
def _m3():
    try:
        import manifold3d
    except ImportError:
        raise CamError("The package manifold3d is missing: install it with  pip install manifold3d")
    return manifold3d


def _cross_section(polygons):
    m3 = _m3()
    polygons = [np.ascontiguousarray(p, dtype=np.float64) for p in polygons if len(p) >= 3]
    return m3.CrossSection(polygons) if polygons else m3.CrossSection()


def _edges(cs):
    """(n, 4) edges x0, y0, x1, y1 of the outlines of a CrossSection."""
    parts = [np.hstack((p, np.roll(p, -1, 0))) for p in (np.asarray(q, float) for q in cs.to_polygons())]
    return np.vstack(parts) if parts else np.zeros((0, 4))


def _inside(points, edges):
    """Which points lie in the region with these outlines (even-odd rule)."""
    points = np.asarray(points, float).reshape(-1, 2)
    out = np.zeros(len(points), bool)
    if not len(edges):
        return out
    x0, y0, x1, y1 = edges.T
    dy = y1 - y0
    slope = (x1 - x0) / np.where(dy == 0.0, 1.0, dy)
    # points of about the same height together: only the edges that pass them count
    order, low, high = np.argsort(points[:, 1], kind="stable"), np.minimum(y0, y1), np.maximum(y0, y1)
    for k in range(0, len(points), 512):
        some = order[k:k + 512]
        x, y = points[some, :1], points[some, 1:]
        e = np.flatnonzero((low <= y[-1]) & (high >= y[0]))
        out[some] = (((y0[e] > y) != (y1[e] > y)) & (x < x0[e] + (y - y0[e]) * slope[e])).sum(1) % 2 == 1
    return out


class Region:
    """A flat region: the CrossSection, the circles its outline may consist of and - made when
    they are needed - its exact outlines (outer ones counter-clockwise, holes clockwise)."""

    def __init__(self, cs, circles=None, loops=None):
        self.cs = cs
        self.circles = np.zeros((0, 3)) if circles is None else circles
        self._loops = loops
        self._edge_array = None

    @classmethod
    def from_loops(cls, loops):
        """Of lists of segments, oriented as above."""
        loops = [segs for segs in loops if segs]
        return cls(_cross_section([_polygon(segs) for segs in loops]), _loop_circles(loops))

    @classmethod
    def from_circles(cls, circles):
        """Of circles (x, y, r)."""
        return cls.from_loops([[{"kind": "circle", "c": (x, y), "r": r, "ccw": True, "a": (x + r, y),
                                 "b": (x + r, y)}] for x, y, r in circles])

    @classmethod
    def from_mesh_polygons(cls, polygons):
        """Of outlines with the chords of a mesh: curves get their true shape back."""
        kept = []
        for p in polygons:
            p = np.asarray(p, float)
            around = float(np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum())
            if abs(_signed_area(p)) > max(1e-5, 2e-4 * around):          # no slits
                kept.append(p)
        loops = [fit_loop(p) for p in kept]
        return cls.from_loops([segs if segs and (len(segs) > 1 or segs[0]["kind"] == "circle")
                               else [{"kind": "line", "a": tuple(a), "b": tuple(b)}
                                     for a, b in zip(p.tolist(), np.roll(p, -1, 0).tolist())]
                               for segs, p in zip(loops, kept)])

    @property
    def area(self):
        return float(self.cs.area())

    @property
    def empty(self):
        return self.cs.is_empty() or self.area < 1e-7

    @property
    def edges(self):
        if self._edge_array is None:
            self._edge_array = _edges(self.cs)
        return self._edge_array

    @property
    def loops(self):
        if self._loops is None:
            found = (_snap_loop(p, self.circles) for p in self.cs.to_polygons())
            self._loops = [segs for segs in found if segs]
        return self._loops

    def paths(self):
        out = [_Path(segs, True) for segs in self.loops]
        return [path for path in out if path.length > 1e-3]

    def offset(self, distance, exact=True):
        """Grown (positive) or shrunk by a distance, corners rounded. exact=False: for a region that is only looked at
        and not cut along: up to CHORD more off, but many times faster, because its outline is not put back on lines and
        arcs and has no tiny notches, which the offset goes around one by one."""
        if self.empty or abs(distance) < 1e-9:
            return self
        m3 = _m3()
        source = _cross_section([_polygon(segs) for segs in self.loops]) if exact else self.cs.simplify(CHORD / 2.0)
        size = abs(distance)
        n = int(math.ceil(math.pi / math.acos(max(0.0, 1.0 - 0.5 * CHORD / size)))) if size > CHORD else 8
        n = 4 * max(4, min(256, (n + 3) // 4))
        grown = source.offset(float(distance), m3.JoinType.Round, 2.0, n)
        return Region(grown, _loop_circles(self.loops, distance) if exact else None)

    def minus(self, other):
        if self.empty or other.empty:
            return self
        return Region(self.cs - other.cs, _merge_circles(self.circles, other.circles))

    def without_slivers(self, width):
        """Without what is thinner than `width`. For a region that is only looked at: along a curved edge two outlines that
        are the same have other corners, and what is left between them is no material."""
        if self.empty:
            return self
        join = _m3().JoinType.Miter
        core = self.cs.offset(-width / 2.0, join, 2.0, 16)
        return Region(self.cs ^ core.offset(1.5 * width, join, 4.0, 16), self.circles)

    def plus(self, other):
        return other if self.empty else self if other.empty else \
            Region(self.cs + other.cs, _merge_circles(self.circles, other.circles))

    @classmethod
    def union(cls, regions):
        """Of any number of regions that are only looked at (without the circles of their outlines)."""
        regions = [region.cs for region in regions if not region.empty]
        return cls(_m3().CrossSection.batch_boolean(regions, _m3().OpType.Add) if regions else _cross_section([]))

    def meet(self, other):
        return Region(self.cs ^ other.cs, _merge_circles(self.circles, other.circles))

    def polygons(self):
        """Outlines as [[(x, y), ...], ...], outer ones counter-clockwise, holes clockwise."""
        return [[(float(x), float(y)) for x, y in p] for p in self.cs.to_polygons()]

    def pieces(self, least=1e-6):
        """The separate pieces, each with its holes."""
        return [Region(cs, self.circles) for cs in self.cs.decompose() if cs.area() > least]

    def filled(self):
        """Without its holes."""
        polygons = [np.asarray(p, float) for p in self.cs.to_polygons()]
        return Region(_cross_section([p for p in polygons if _signed_area(p) > 0]), self.circles)

    def contains(self, points):
        return _inside(points, self.edges)


def _merge_circles(a, b):
    if a is b or not len(b):
        return a
    if not len(a):
        return b
    return np.unique(np.vstack((a, b)), axis=0)


def _loop_circles(loops, distance=0.0):
    """Circles the outline can lie on after an offset (0: the arcs of the loops themselves): arcs
    with the changed radius, and one about every corner the offset goes around."""
    out = []
    for segs in loops:
        for k, seg in enumerate(segs):
            if seg["kind"] != "line":
                r = seg["r"] + (distance if _sweep(seg) > 0 else -distance)
                if r > 1e-6:
                    out.append((*seg["c"], r))
            if distance and seg["kind"] != "circle":
                before = segs[k - 1]
                (ax, ay), (bx, by) = _end_tangent(before), _start_tangent(seg)
                turn = ax * by - ay * bx
                if turn * distance > 1e-3 * abs(distance) or ax * bx + ay * by < -0.999:
                    out.append((*seg["a"], abs(distance)))
    return np.unique(np.array(out, float).reshape(-1, 3), axis=0)


def _start_tangent(seg):
    if seg["kind"] == "line":
        dx, dy = seg["b"][0] - seg["a"][0], seg["b"][1] - seg["a"][1]
    else:
        sign = math.copysign(1.0, _sweep(seg))
        dx, dy = -sign * (seg["a"][1] - seg["c"][1]), sign * (seg["a"][0] - seg["c"][0])
    f = max(math.hypot(dx, dy), 1e-12)
    return dx / f, dy / f


def _end_tangent(seg):
    if seg["kind"] == "line":
        return _start_tangent(seg)
    sign = math.copysign(1.0, _sweep(seg))
    dx, dy = -sign * (seg["b"][1] - seg["c"][1]), sign * (seg["b"][0] - seg["c"][0])
    f = max(math.hypot(dx, dy), 1e-12)
    return dx / f, dy / f


def _patches(region, least=REST_AREA, width=0.04):
    """Pieces of a region that are more than the noise of the polygons: [Region]."""
    if region.empty:
        return []
    m3 = _m3()
    thin = region.cs.offset(-width / 2.0, m3.JoinType.Miter, 2.0, 16)
    if thin.is_empty():
        return []
    core = thin.offset(width / 2.0 * 1.01, m3.JoinType.Miter, 4.0, 16) ^ region.cs
    return [Region(cs) for cs in core.decompose() if cs.area() > least]


def nest_loops(loops):
    """Adds "depth" (even = material or island, odd = hole) and "parent" (the loop directly
    around it, None for the outermost)."""
    for i, loop in enumerate(loops):
        a, b = loop["pts"][0], loop["pts"][1]
        p = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        around = [j for j, other in enumerate(loops) if j != i and abs(other["area"]) > abs(loop["area"])
                  and cad._pt_in_poly(p, other["pts"])]
        loop["depth"] = len(around)
        loop["parent"] = min(around, key=lambda j: abs(loops[j]["area"]), default=None)
    return loops


def whole_sketch(ref):
    """Does a reference mean all of a sketch, its open lines and points as well?"""
    return ref.get("loop") is None and ref.get("loops") is None


def _chosen_loops(snapshot, ref):
    """Numbers of the loops a sketch reference means. "loops": several of them at once, made by a V-carve for the
    contours that belong together."""
    if ref.get("loops") is not None:
        return list(ref["loops"])
    numbers = loop_numbers(snapshot, ref.get("loop"))
    if numbers is None:
        raise CamError(f"The sketch '{ref['name']}' has no text any more." if ref.get("loop") == TEXT else
                       f"The sketch '{ref['name']}' has changed: the chosen loop is gone.")
    return numbers


def region_loops(region):
    """Loop dictionaries {"segs", "pts", "area", "depth", "parent"} of a region."""
    loops = []
    for segs in region.loops:
        pts = _polygon(segs)
        if len(pts) >= 3:
            loops.append({"segs": segs, "pts": [tuple(p) for p in pts.tolist()], "area": _signed_area(pts)})
    return nest_loops(loops)


# ── sketches ──────────────────────────────────────────────────────────────────
def sketch_loops(sketch):
    """All closed loops of a sketch in its own u, v, counter-clockwise. "text": it is the outline of a letter."""
    loops = []
    letters = {frozenset((id(segment.v0), id(segment.v1))) for group in getattr(sketch, "text_groups", ())
               for segment in group.segments}
    for edges in sketch.profile_loop_edges():
        if edges[0]["kind"] == "line" and "a" not in edges[0]:              # an ellipse
            segs = fit_loop([e["pts"][0] for e in edges], 0.005)
            if len(segs) == 1 and segs[0]["kind"] == "arc":     # one arc all around: it is nearly a circle
                c, r, _ = _circle(np.array([e["pts"][0] for e in edges], float))
                a = (c[0] + r, c[1])
                segs = [{"kind": "circle", "c": c, "r": r, "ccw": True, "a": a, "b": a}]
        else:
            segs = []
            for e in edges:
                a, b = tuple(map(float, e["pts"][0])), tuple(map(float, e["pts"][-1]))
                if e["kind"] == "line":
                    if math.dist(a, b) > 1e-9:
                        segs.append({"kind": "line", "a": a, "b": b})
                elif e["kind"] == "circle":
                    segs.append({"kind": "circle", "c": tuple(map(float, e["center"])),
                                 "r": float(e["radius"]), "ccw": True, "a": a, "b": a})
                else:       # an arc is stored counter-clockwise; its points run along the loop
                    segs.append({"kind": "arc", "c": tuple(map(float, e["center"])),
                                 "r": math.dist(e["center"], e["start"]), "a": a, "b": b,
                                 "ccw": math.dist(a, e["start"]) <= math.dist(a, e["end"])})
        if not segs:
            continue
        pts = _polygon(segs, cad.CURVE_CHORD_TOL)
        if len(pts) < 3 or abs(_signed_area(pts)) < 1e-9:
            continue
        if _signed_area(pts) < 0:
            segs = _reversed(segs)
            pts = _polygon(segs, cad.CURVE_CHORD_TOL)
        for seg in segs:
            seg.pop("sweep", None)
        text = all("a" in e and frozenset((id(e["a"]), id(e["b"]))) in letters for e in edges)
        loops.append({"segs": segs, "pts": [tuple(p) for p in pts.tolist()], "area": _signed_area(pts), "text": text})
    return nest_loops(loops)


def loop_numbers(snapshot, loop):
    """The loops of a sketch in the job a reference stands for: all (None), those of its texts (TEXT) or the one with
    the number; None when there is no such loop (any more)."""
    loops = snapshot["loops"]
    if loop is None:
        return list(range(len(loops)))
    if loop == TEXT:
        return [k for k in snapshot.get("text_loops") or () if 0 <= k < len(loops)] or None
    return [int(loop)] if 0 <= int(loop) < len(loops) else None


def sketch_chains(sketch):
    """The lines and arcs of a sketch that lie on no closed loop, joined to runs: [{"segs", "pts", "closed"}].
    Ends that lie on each other belong together, even when they are two points for the sketch. At a crossing a
    run goes on with the straightest piece, so there are few of them and the tool is seldom lifted."""
    def name(e):
        return e["kind"], frozenset((id(e["a"]), id(e["b"]))), e.get("center")

    def heading(seg, back=False):
        """Direction in which a segment begins, or ends."""
        points = _sample(seg, 0.01) + [seg["b"]]
        (x0, y0), (x1, y1) = points[-2:] if back else points[:2]
        return math.atan2(y1 - y0, x1 - x0)

    in_loops = {name(e) for loop in sketch.profile_loop_edges() for e in loop if "a" in e}
    edges, at = [], {}
    for e in sketch._edge_records():
        a, b = tuple(map(float, e["pts"][0])), tuple(map(float, e["pts"][-1]))
        if name(e) in in_loops or math.dist(a, b) < 1e-6:
            continue
        seg = {"kind": "line", "a": a, "b": b}
        if e["kind"] == "arc":                     # (stored counter-clockwise)
            seg.update(kind="arc", c=tuple(map(float, e["center"])), r=math.dist(e["center"], e["start"]), ccw=True)
        ends = [(round(p[0], 4) + 0.0, round(p[1], 4) + 0.0) for p in (a, b)]
        for p in ends:
            at.setdefault(p, []).append(len(edges))
        edges.append((seg, ends))
    free, chains = set(range(len(edges))), []
    starts = [p for p, there in at.items() if len(there) % 2] + list(at)       # (loose ends first)
    for start in starts:
        while any(k in free for k in at[start]):
            here, segs = start, []
            while True:
                ways = []
                for k in at[here]:
                    if k in free:
                        seg, ends = edges[k]
                        if ends[0] != here:
                            seg, ends = _reversed([seg])[0], ends[::-1]
                        turn = 0.0 if not segs else abs((heading(seg) - heading(segs[-1], True) + math.pi) %
                                                        math.tau - math.pi)
                        ways.append((round(turn, 6), k, seg, ends[1]))
                if not ways:
                    break
                _, k, seg, here = min(ways, key=lambda way: way[:2])
                free.discard(k)
                seg.pop("sweep", None)
                segs.append(seg)
            pts = [p for seg in segs for p in _sample(seg, cad.CURVE_CHORD_TOL)] + [segs[-1]["b"]]
            chains.append({"segs": segs, "pts": [tuple(map(float, p)) for p in pts], "closed": here == start})
    return chains


def _chain_signature(chains, text_loops=()):
    """What only an engraving knows of a sketch: its open lines, and which of its loops are letters."""
    return [_snapshot_signature([], chains, [])[1], [int(k) for k in text_loops]]


def _text_loops(loops):
    """Numbers of the loops that are outlines of letters; takes their mark "text" out of them."""
    return [k for k, loop in enumerate(loops) if loop.pop("text", False)]


def _plain_sketch(sketch):
    """(frame, loops, points, signature) of a live sketch."""
    frame = [[float(x) for x in vector] for vector in sketch.frame]
    loops = sketch_loops(sketch)                   # (with "text", see sketch_snapshot)
    points = [[float(v.x), float(v.y)] for v in getattr(sketch, "points_free", ())
              if not getattr(v, "locked", False)]
    return frame, loops, points, _snapshot_signature(frame, loops, points)


def _snapshot_signature(frame, loops, points):
    r = lambda p: [round(float(x), 6) + 0.0 for x in p]
    return [[r(vector) for vector in frame],
            [[[seg["kind"], r(seg["a"]), r(seg["b"])] +
              ([r(seg["c"]), round(float(seg["r"]), 6), bool(seg["ccw"])] if seg["kind"] != "line" else [])
              for seg in loop["segs"]] for loop in loops], [r(p) for p in points]]


def sketch_snapshot(entry):
    """What a job keeps of a sketch entry of the project (plain JSON types)."""
    frame, loops, points, signature = _plain_sketch(entry["sketch"])
    chains, letters = sketch_chains(entry["sketch"]), _text_loops(loops)
    # (a signature of their own: an older version compares "signature" and knows nothing of open lines)
    return {"name": entry["name"], "frame": frame, "loops": loops, "points": points, "chains": chains,
            "text_loops": letters, "signature": signature, "chain_signature": _chain_signature(chains, letters)}


def snapshot_damage(snapshot):
    """What is wrong with a sketch snapshot from a file, "" when it is what sketch_snapshot has made. It
    must not be milled when it is not: a scaled frame or a moved corner looks like any other sketch."""
    frame, loops = np.asarray(snapshot["frame"], float), snapshot["loops"]
    if frame.shape != (4, 3) or not np.isfinite(frame).all():
        return "its plane is not valid"
    if np.abs(frame[1:] @ frame[1:].T - np.eye(3)).max() > 1e-6:
        return "the axes of its plane are not at right angles or not of the length 1"
    plain = lambda value: json.loads(json.dumps(value, default=cad._json_default))
    if plain(snapshot.get("signature")) != plain(_snapshot_signature(snapshot["frame"], loops, snapshot["points"])):
        return "its contours are not those that were stored"
    fresh = []
    for loop in loops:
        pts = _polygon(loop["segs"], cad.CURVE_CHORD_TOL)
        fresh.append({"pts": [tuple(p) for p in pts.tolist()], "area": _signed_area(pts)})
        known = np.asarray(loop["pts"], float).reshape(-1, 2)
        if known.shape != pts.shape or not np.allclose(known, pts, atol=1e-5) or \
                not math.isclose(float(loop["area"]), fresh[-1]["area"], rel_tol=1e-5, abs_tol=1e-5):
            return "its contours are not those that were stored"
    if [(loop.get("depth"), loop.get("parent")) for loop in loops] != \
            [(loop["depth"], loop["parent"]) for loop in nest_loops(fresh)]:
        return "which of its contours are islands is not what was stored"
    chains = snapshot.get("chains") or []
    if plain(snapshot.get("chain_signature") or []) != plain(
            _chain_signature(chains, snapshot.get("text_loops") or ()) if "chains" in snapshot else []):
        return "its open lines are not those that were stored"
    for chain in chains:
        if any(math.dist(one["b"], two["a"]) > 2e-4 for one, two in zip(chain["segs"], chain["segs"][1:])):
            return "its open lines are not those that were stored"
    return ""


def sketch_signature(entry):
    """Compare with snapshot["signature"] to see whether the sketch has changed."""
    return _plain_sketch(entry["sketch"])[3]


def chain_signature(entry):
    """The same for its open lines: compare with snapshot["chain_signature"]."""
    return _chain_signature(sketch_chains(entry["sketch"]), _text_loops(sketch_loops(entry["sketch"])))


# ── the part ──────────────────────────────────────────────────────────────────
def _visible_bodies(job):
    """[(component, body index, body)] of everything that is part of the workpiece."""
    out = []
    for component in job.get("components", ()):
        if component.get("visible", True):
            for index, body in enumerate(component.get("bodies", ())):
                if not body.get("fused") and len(body.get("triangles", ())):
                    out.append((component, index, body))
    return out


_DIGESTS = OrderedDict()        # id of the vertices -> (vertices, triangles, digest); meshes are never edited


def _mesh_digest(body):
    vertices, triangles = body["vertices"], body["triangles"]
    known = _DIGESTS.get(id(vertices))
    if known is not None and known[0] is vertices and known[1] is triangles:
        return known[2]
    V = np.round(np.asarray(vertices, float), 6) + 0.0
    T = np.asarray(triangles, np.int64)
    digest = hashlib.sha1(V.tobytes() + b"|" + T.tobytes()).hexdigest()
    _DIGESTS[id(vertices)] = (vertices, triangles, digest)
    while len(_DIGESTS) > 128:
        try:
            _DIGESTS.popitem(last=False)
        except KeyError:                # (another thread was quicker)
            break
    return digest


def _digest(data):
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=cad._json_default).encode()).hexdigest()


def geometry_key(job):
    """Changes when anything a PartGeometry is made of changes."""
    setup = job["setup"]
    return _digest([PATH_VERSION, [_mesh_digest(body) for _, _, body in _visible_bodies(job)],
                    setup.get("up", "+Z"), int(setup.get("turn") or 0),
                    [float(x) for x in setup["stock"]["margin"]]])


def face_signatures(vertices, triangles, faces):
    """(n, 7) centre, unit normal and area of the faces of a body, in the coordinates it has."""
    P = np.asarray(vertices, float).reshape(-1, 3)[np.asarray(triangles, np.int64).reshape(-1, 3)]
    cross = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    middle = P.mean(1)
    out = np.zeros((len(faces), 7))
    for k, face in enumerate(faces):
        tris = np.asarray(face["tris"], np.int64)
        if not len(tris):
            continue
        total = float(area[tris].sum())
        normal = cross[tris].sum(0)
        out[k, :3] = (middle[tris] * area[tris][:, None]).sum(0) / max(total, 1e-12)
        out[k, 3:6] = normal / max(float(np.linalg.norm(normal)), 1e-12)
        out[k, 6] = total
    return out


def find_face(signatures, ref):
    """(body index, face index) of the face that fits the signature of a face reference best, or
    None when there is none like it. `signatures`: {body index: face_signatures of the body}."""
    wanted = np.array([float(x) for x in ref.get("signature", ())])
    if len(wanted) != 7:
        return None
    best, found = max(0.5, 0.25 * math.sqrt(max(wanted[6], 1e-12))), None
    for index, table in signatures.items():
        if not len(table):
            continue
        size = np.sqrt(np.maximum(table[:, 6], 0.0))
        score = np.linalg.norm(table[:, :3] - wanted[:3], axis=1) + \
            0.05 * np.abs(size - math.sqrt(max(wanted[6], 0.0)))
        # (the top of the part is not the floor of a pocket that is gone, however near its centre is)
        alike = (table[:, 6] < 2.0 * wanted[6]) & (table[:, 6] > 0.5 * wanted[6])
        score = np.where((table[:, 3:6] @ wanted[3:6] > 0.999) & (size > 0) & alike, score, np.inf)
        if index == ref.get("body") and 0 <= int(ref.get("face", -1)) < len(score):
            score[int(ref["face"])] -= 1e-6                    # equal faces: the one with the number
        k = int(np.argmin(score))
        if score[k] < best:
            best, found = float(score[k]), (index, k)
    return found


class PartGeometry:
    """The visible components of a job in setup coordinates, prepared for toolpaths.

    .low, .high              bounds of the part
    .stock_low, .stock_high  the part and the margins around it
    .V, .T                   one closed mesh of all bodies

    Everything else is made at the first use and kept."""

    def __init__(self, job):
        self.axes = setup_axes(job["setup"].get("up", "+Z"), job["setup"].get("turn", 0))
        self.key = geometry_key(job)
        self.components = [component for component in job.get("components", ())
                           if component.get("visible", True)]
        self.sketches = list(job.get("sketches", ()))
        self.up = str(job["setup"].get("up", "+Z"))
        meshes = []
        for _, _, body in _visible_bodies(job):
            vertices = np.asarray(body["vertices"], float).reshape(-1, 3) @ self.axes.T
            try:
                meshes.append(_prepared_mesh(vertices, body["triangles"]))
            except ValueError as ex:
                raise CamError(f"The body '{body.get('name', '')}' cannot be used: {ex}")
        self.V, self.T = _fuse(meshes)
        if len(self.V):
            used = self.V[np.unique(self.T)]
            self.low, self.high = used.min(0), used.max(0)
        else:
            self.low, self.high = np.zeros(3), np.zeros(3)
        margin = [float(x) for x in job["setup"]["stock"]["margin"]]
        self.stock_low = self.low - np.array(margin[0::2])
        self.stock_high = self.high + np.array(margin[1::2])
        P = self.V[self.T] if len(self.T) else np.zeros((0, 3, 3))
        cross = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        self._area = np.linalg.norm(cross, axis=1) / 2.0
        self._normal = cross / np.maximum(2.0 * self._area, 1e-30)[:, None]
        # the faces looking up cover everything there is below them; when a mesh has gaps its
        # inside and outside are not certain, so all faces count
        edges = np.sort(np.concatenate((self.T[:, [0, 1]], self.T[:, [1, 2]], self.T[:, [2, 0]])), 1) \
            if len(self.T) else np.zeros((0, 2), np.int64)
        count = np.unique(edges[:, 0] * max(len(self.V), 1) + edges[:, 1], return_counts=True)[1]
        self.closed = bool((count % 2 == 0).all())
        up = self._normal[:, 2] if self.closed else np.abs(self._normal[:, 2])
        self._seen = np.flatnonzero(up > 1e-9)                    # triangles a view from above needs
        self._span = (P[self._seen, :, 2].min(1), P[self._seen, :, 2].max(1))
        self._covered = None                       # see covered
        self._above, self._rounded, self._grown, self._signatures = OrderedDict(), OrderedDict(), OrderedDict(), {}
        self._levels = self._holes = None
        self._from_below = None                    # see ceiling_heights
        self.cone_edges = self.cone_chamfers = None        # see simplecad_cam_cone.upper_edges, modelled_chamfers

    @property
    def empty(self):
        return not len(self.T)

    # -- seen from the spindle
    def region_above(self, z):
        """Region of everything of the part above the height z, seen from the spindle. Walls,
        undercuts and overhangs are all in it: the tool reaches z only outside of it. The bores are
        round in it, also where the mesh has only a few flat facets for them."""
        mesh = self._mesh_above(z)
        known = self._rounded.get(id(mesh))
        if known is None or known[0] is not mesh:
            known = self._rounded[id(mesh)] = (mesh, self._round_bores(mesh, float(z)))
            while len(self._rounded) > 400:
                self._rounded.popitem(last=False)
        return known[1]

    def _round_bores(self, region, z):
        bores = []
        for hole in self.holes():
            narrowest = math.inf
            for number, (d, high, low) in enumerate(hole["steps"]):
                if d > narrowest + 1e-6:
                    break                                       # hidden below a narrower one
                narrowest = d
                if hole["through"] and number == len(hole["steps"]) - 1:
                    low = -math.inf if hole["below"] is None else hole["below"]
                if low - 1e-6 <= z < high:
                    bores.append((*hole["c"], d / 2.0))
                    break
        def inside(circles, less):
            return region.meet(Region.from_circles([(x, y, r - less) for x, y, r in circles if r > 2 * less]))
        if not bores or inside(bores, SLACK).area < 1e-9:
            return region
        # facets reach in by less than MAX_SAG; what reaches in farther is something else and stays
        bores = [bore for bore in bores if inside([bore], MAX_SAG).empty]
        return region.minus(Region.from_circles(bores)) if bores else region

    def _mesh_above(self, z):
        """region_above as the mesh has it."""
        z = float(z)
        low, high = self._span
        # between the faces, where all walls are upright, nothing changes with the height
        key = round(z, 7) if ((low < z) & (high > z)).any() else (int((low >= z).sum()),)
        known = self._above.get(key)
        if known is None:
            known = self._above[key] = self._project(self._seen, z) if len(self._seen) else \
                Region(_cross_section([]))
            while len(self._above) > 400:
                self._above.popitem(last=False)
        return known

    def section_above(self, z):
        """CrossSection of everything of the part above z, seen from the spindle."""
        return self.region_above(z).cs

    def region_grown(self, z, distance):
        """region_above(z) offset by a distance, kept for the other levels."""
        region = self.region_above(z)
        key = (id(region), round(distance, 6))
        known = self._grown.get(key)
        if known is None or known[0] is not region:
            known = self._grown[key] = (region, region.offset(distance))
            while len(self._grown) > 100:
                self._grown.popitem(last=False)
        return known[1]

    def _project(self, ids, z=None):
        """Region the triangles (looking up) cover, of the parts above z only."""
        P, T = self.V[self.T[ids]], self.T[ids]
        flat = []
        if z is None:
            flat = [P[:, :, :2]]
        else:
            above = P[:, :, 2] > z
            count = above.sum(1)
            flat = [P[count == 3][:, :, :2]]
            for k in np.flatnonzero((count == 1) | (count == 2)).tolist():
                polygon = []
                for i in range(3):
                    j = (i + 1) % 3
                    if above[k, i]:
                        polygon.append(P[k, i, :2])
                    if above[k, i] != above[k, j]:
                        # from the lower index: both triangles of an edge get the same point
                        p, q = (P[k, i], P[k, j]) if T[k, i] < T[k, j] else (P[k, j], P[k, i])
                        polygon.append(p[:2] + (q[:2] - p[:2]) * ((z - p[2]) / (q[2] - p[2])))
                flat.append(np.array(polygon)[None])
        polygons = []
        for group in flat:
            x, y = group[:, :, 0], group[:, :, 1]
            twice = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)
            polygons.extend(group[twice > 1e-12])
            polygons.extend(group[twice < -1e-12][:, ::-1])
        return Region.from_mesh_polygons(_cross_section(polygons).to_polygons())

    def _face_groups(self):
        """[(z, triangle ids)] of the flat faces looking up, highest first."""
        ids = np.flatnonzero((self._normal[:, 2] > 1 - 1e-6) & (self._area > 1e-9))
        if not len(ids):
            return []
        z = self.V[self.T[ids]][:, :, 2].mean(1)
        order = np.argsort(-z, kind="stable")
        ids, z = ids[order], z[order]
        cuts = np.flatnonzero(-np.diff(z) > 1e-4) + 1
        return [(float(level.mean()), group) for level, group in zip(np.split(z, cuts), np.split(ids, cuts))]

    def level_regions(self):
        """[(z, Region)] of the flat faces looking up, highest first."""
        if self._levels is None:
            self._levels = [(z, self._project(ids)) for z, ids in self._face_groups()]
        return self._levels

    def silhouette(self):
        """Region of the whole part seen from the spindle."""
        return self.region_above(self.low[2] - 1.0)

    def covered(self):
        """The silhouette without its holes: everything inside of the outline of the part."""
        region = self.silhouette()
        if self._covered is None or self._covered[0] is not region:
            self._covered = region, region.filled()
        return self._covered[1]

    def outline(self):
        """Loops of the silhouette (through holes are loops of depth 1)."""
        return region_loops(self.silhouette())

    def top_heights(self, x, y):
        """Height of the part's surface seen from the spindle at the points x, y (arrays of any
        equal shape), -inf where there is no part."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        shape, x, y = x.shape, x.ravel(), y.ravel()
        top = np.full(len(x), -np.inf)
        ids = self._seen
        if not len(ids) or not len(x):
            return top.reshape(shape)
        P = self.V[self.T[ids]]
        # rows of points with the same y, in each row sorted by x: a triangle covers one stretch
        rows, row = np.unique(y, return_inverse=True)
        row = row.reshape(-1)
        base = min(float(x.min()), float(P[:, :, 0].min())) - 1.0
        width = max(float(x.max()), float(P[:, :, 0].max())) - base + 1.0
        key = row * width + (x - base)
        order = np.argsort(key, kind="stable")
        key = key[order]
        found = np.full(len(x), -np.inf)
        first = np.searchsorted(rows, P[:, :, 1].min(1) - 1e-9)
        count = np.searchsorted(rows, P[:, :, 1].max(1) + 1e-9, "right") - first
        used = np.flatnonzero(count > 0)
        ends = np.cumsum(count[used])
        start = 0
        while start < len(used):                              # in portions of about a million rows
            done = ends[start - 1] if start else 0
            stop = max(start + 1, int(np.searchsorted(ends, done + 1000000, "right")))
            k = used[start:stop]
            tri = np.repeat(k, count[k])
            r = first[tri] + _ranges(count[k])
            self._scan(P, tri, r, rows[r], base, width, key, found)
            start = stop
        top[order] = found
        return top.reshape(shape)

    def ceiling_heights(self, x, y):
        """Height of the highest surface looking down over the points: the bottom of the part, a pocket from below or a
        hollow in between. What lies between it and a face above is the material there; -inf where there is no part."""
        if self._from_below is None:
            self._from_below = copy.copy(self)
            self._from_below._seen = np.flatnonzero(self._normal[:, 2] < -1e-9)
        return self._from_below.top_heights(x, y)

    @staticmethod
    def _scan(P, tri, row, y, base, width, key, found):
        Q = P[tri]
        low, high = np.full(len(tri), np.inf), np.full(len(tri), -np.inf)
        for i in range(3):
            a, b = Q[:, i], Q[:, (i + 1) % 3]
            swap = (a[:, 1] > b[:, 1])[:, None]
            a, b = np.where(swap, b, a), np.where(swap, a, b)
            dy = b[:, 1] - a[:, 1]
            hit = (y >= a[:, 1] - 1e-9) & (y <= b[:, 1] + 1e-9)
            flat = dy < 1e-12
            f = np.clip((y - a[:, 1]) / np.where(flat, 1.0, dy), 0.0, 1.0)
            at = a[:, 0] + f * (b[:, 0] - a[:, 0])
            low = np.where(hit, np.minimum(low, np.where(flat, np.minimum(a[:, 0], b[:, 0]), at)), low)
            high = np.where(hit, np.maximum(high, np.where(flat, np.maximum(a[:, 0], b[:, 0]), at)), high)
        ok = np.flatnonzero(low <= high)
        if not len(ok):
            return
        row, y, low, high, Q = row[ok], y[ok], low[ok], high[ok], Q[ok]
        i0 = np.searchsorted(key, row * width + (low - base) - 1e-7)
        n = np.searchsorted(key, row * width + (high - base) + 1e-7, "right") - i0
        ok = np.flatnonzero(n > 0)
        # plane of the triangle: z = z0 + gx (x - x0) + gy (y - y0)
        N = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
        gx, gy = -N[:, 0] / N[:, 2], -N[:, 1] / N[:, 2]
        portion = np.cumsum(n[ok])
        start = 0
        while start < len(ok):
            done = portion[start - 1] if start else 0
            stop = max(start + 1, int(np.searchsorted(portion, done + 4000000, "right")))
            k = np.repeat(ok[start:stop], n[ok[start:stop]])
            point = i0[k] + _ranges(n[ok[start:stop]])
            px = key[point] - row[k] * width + base
            z = Q[k, 0, 2] + gx[k] * (px - Q[k, 0, 0]) + gy[k] * (y[k] - Q[k, 0, 1])
            z = np.minimum(np.maximum(z, Q[k, :, 2].min(1)), Q[k, :, 2].max(1))
            np.maximum.at(found, point, z)
            start = stop

    # -- holes
    def holes(self):
        """Round holes along the spindle that can be reached from above:
        {"kind": "hole", "c": [x, y], "d": smallest diameter, "top": height of the surface it starts
        in, "bottom": end of the cylinder (or the shoulder where it goes on in another shape),
        "through", "tip": floor on the axis (None: through),
        "below": next material under a through hole (None: nothing), "steps": [[d, high, low], ...]
        from the top (counterbore)}."""
        if self._holes is None:
            self._holes = self._find_holes()
        return self._holes

    def _axis_heights(self, x, y):
        """Heights at which the vertical line through x, y enters / leaves the part, ascending."""
        P = self.V[self.T]
        q = (x + 1.3e-4, y + 0.7e-4)                          # off the corners and edges
        a, b, c = P[:, 0], P[:, 1], P[:, 2]
        side = lambda p, r: (r[:, 0] - p[:, 0]) * (q[1] - p[:, 1]) - (r[:, 1] - p[:, 1]) * (q[0] - p[:, 0])
        s1, s2, s3 = side(a, b), side(b, c), side(c, a)
        hit = ((s1 > 0) & (s2 > 0) & (s3 > 0)) | ((s1 < 0) & (s2 < 0) & (s3 < 0))
        total = (s1 + s2 + s3)[hit]
        return np.sort((s2[hit] * a[hit, 2] + s3[hit] * b[hit, 2] + s1[hit] * c[hit, 2]) / total)

    def _cylinders(self, max_facet=math.radians(37), sag=MAX_SAG, outside=False):
        """Full bores along the spindle, or the round bosses: [(x, y, r, low, high)]."""
        V, T, N, A = self.V, self.T, self._normal, self._area
        wall = np.flatnonzero((np.abs(N[:, 2]) < 0.01) & (A > 1e-10)) if len(T) else np.zeros(0, int)
        if not len(wall):
            return []
        W = T[wall]
        e = np.sort(np.concatenate((W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]])), 1)
        own = np.tile(np.arange(len(wall)), 3)
        key = e[:, 0].astype(np.int64) * len(V) + e[:, 1]
        order = np.argsort(key, kind="stable")
        key, own = key[order], own[order]
        same = np.flatnonzero(key[1:] == key[:-1])
        a, b = own[same], own[same + 1]
        smooth = (N[wall[a]] * N[wall[b]]).sum(1) > math.cos(max_facet)
        label = connected_labels(len(wall), a[smooth], b[smooth])
        order = np.argsort(label, kind="stable")
        out = []
        for group in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
            ids = wall[group]
            if len(ids) < 16:
                continue
            P = V[np.unique(T[ids])]
            xy = np.unique(np.round(P[:, :2], 6), axis=0)
            f = _circle(xy) if len(xy) >= 8 else None
            if f is None:
                continue
            c, r, _ = f
            rho = np.hypot(*(xy - c).T)
            f = _circle(xy[rho > r - max(0.002, 0.002 * r)])    # a boolean leaves points on the chords
            if f is None or f[2] > max(0.005, 0.002 * f[1]):
                continue
            c, r, _ = f
            angle = np.sort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))
            gap = float(np.diff(np.r_[angle, angle[0] + math.tau]).max())
            if gap > max_facet or r * (1.0 - math.cos(gap / 2.0)) > sag:
                continue                                       # part of a cylinder, or a polygon
            out_of_axis = V[T[ids]].mean(1)[:, :2] - c
            if (float((N[ids, :2] * out_of_axis).sum(1) @ A[ids]) > 0) == outside:
                out.append((c[0], c[1], r, float(P[:, 2].min()), float(P[:, 2].max())))
        return out

    def _find_holes(self, tol=0.01):
        groups, crossings = [], {}
        import simplecad_cam_thread                # (it needs this module itself)
        bores = simplecad_cam_thread.with_core_holes(self, self._cylinders())
        for x, y, r, low, high in sorted(bores, key=lambda b: (-b[4], -b[2])):
            for group in groups:
                x0, y0, _, end, _ = group[-1]
                if math.dist((x0, y0), (x, y)) > max(tol, 0.002 * r):
                    continue
                z = crossings.setdefault(id(group), self._axis_heights(x0, y0))
                if not ((z > min(high, end) - 1e-6) & (z < max(high, end) + 1e-6)).any():
                    group.append((x, y, r, low, high)); break     # the axis runs in air between them
            else:
                groups.append([(x, y, r, low, high)])
        rims = [(z, loop[0]) for z, region in (self.level_regions() if groups else ())
                for loop in region.loops if len(loop) == 1 and loop[0]["kind"] == "circle"
                and not loop[0]["ccw"]]
        out, inner = [], self._bore_heights(groups)
        for number, group in enumerate(groups):
            x, y, _, _, high = group[0]
            low, r = min(b[3] for b in group), min(b[2] for b in group)
            z = crossings.get(id(group))
            if z is None:
                z = self._axis_heights(x, y)
            # what covers a step from above (not only over its axis) keeps the tool out of it
            steps, narrowest = [], math.inf
            for b, highest in zip(group, inner[number]):
                if highest <= b[4] + tol or b[2] > narrowest + 1e-6:
                    steps.append(b)
                narrowest = min(narrowest, b[2])
            if (z >= high - 1e-6).any() or not any(b[2] <= r + 1e-9 for b in steps):
                continue                                       # material above: not from this side
            below = z[z < high - 1e-6]
            floor = float(below.max()) if len(below) else None
            through = floor is None or floor < low - 1.2 * r - tol    # a drill tip is at most ~r deep
            tip = None if through else floor
            if through:
                # nothing on the axis does not mean that all of it goes on: below a round counterbore
                # there may be a slot or a square, and its shoulder is the floor of the bore
                highest = max(top for b, top in zip(group, inner[number]) if b[2] <= r + 1e-9)
                if highest > low - 0.02:
                    through, tip = False, low
                else:
                    floor = highest if highest > -math.inf else None
            # the flat face it starts in, above a countersink or a rounded edge
            mouth = min((h for h, s in rims if math.dist(s["c"], (x, y)) < tol and h >= high - tol),
                        default=high)
            out.append({"kind": "hole", "c": [float(x), float(y)], "d": 2.0 * float(r), "top": float(max(mouth, high)),
                        "bottom": float(low), "through": bool(through),
                        "tip": None if tip is None else float(tip), "below": floor if through else None,
                        "steps": [[2.0 * b[2], b[4], b[3]] for b in steps]})
        out.sort(key=lambda h: (round(h["d"], 3), round(h["c"][1], 3), round(h["c"][0], 3)))
        return out

    def _bore_heights(self, groups):
        """[[highest surface of the part inside each bore of the group]], -inf where it is open. The
        facets of the wall itself, which reach in a little, do not count."""
        bores = [b for group in groups for b in group]
        if not bores:
            return []
        angle = np.linspace(0.0, math.tau, 72, endpoint=False)
        share = np.repeat(np.linspace(1.0, 0.1, 10), len(angle))
        dx, dy = share * np.tile(np.cos(angle), 10), share * np.tile(np.sin(angle), 10)
        found = []
        for x, y, r, _, _ in bores:
            # (a coarse mesh of a bore shows how far its facets reach in: up to MAX_SAG)
            size = max(r - 0.02, 0.5 * r) if r < 2.0 * MAX_SAG else r - MAX_SAG - 0.02
            found.append((x + size * dx, y + size * dy))
        tops = np.concatenate([self.top_heights(np.array([p[0] for p in found[k:k + 200]]),
                                                np.array([p[1] for p in found[k:k + 200]])).max(1)
                               for k in range(0, len(found), 200)]).tolist()
        out = []
        for group in groups:
            out.append(tops[:len(group)]); del tops[:len(group)]
        return out

    # -- references
    def _component(self, component):
        if isinstance(component, dict):
            return component
        if isinstance(component, (int, np.integer)) and not isinstance(component, bool):
            return self.components[component]
        return next((c for c in self.components if c["name"] == component), None)

    def _body_signatures(self, body):
        known = self._signatures.get(id(body))
        if known is None or known[0] is not body:
            V = np.asarray(body["vertices"], float).reshape(-1, 3)
            T = np.asarray(body["triangles"], np.int64).reshape(-1, 3)
            known = self._signatures[id(body)] = (body, V, T, face_signatures(V, T, body.get("faces") or []))
        return known[1:]

    def face_ref(self, component, body, face):
        """Reference of a face of a body (component: its name, index or dictionary)."""
        owner = self._component(component)
        if owner is None:
            raise CamError(f"The part '{component}' is not in the job.")
        signature = self._body_signatures(owner["bodies"][body])[2][face]
        return {"kind": "face", "component": owner["name"], "body": int(body), "face": int(face),
                "signature": [float(x) for x in signature]}

    def _find_face(self, ref):
        """(V, triangles) of a referenced face in setup coordinates, found again by its shape when
        the numbers have changed."""
        owner = self._component(ref.get("component"))
        if owner is None:
            raise CamError(f"The part '{ref.get('component')}' of a picked face is not in the job or not visible.")
        found = find_face({index: self._body_signatures(body)[2] for index, body in enumerate(owner["bodies"])
                           if not body.get("fused") and len(body.get("triangles", ()))}, ref)
        if found is None:
            raise CamError("A picked face is gone: the part has changed. Pick it again.")
        body = owner["bodies"][found[0]]
        V, T, _ = self._body_signatures(body)
        return V @ self.axes.T, T[np.asarray(body["faces"][found[1]]["tris"], np.int64)]

    def _resolve_face(self, ref):
        V, T = self._find_face(ref)
        P = V[T]
        cross = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        normal = cross.sum(0)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        if abs(normal[2]) < 1 - 1e-6 or float(np.ptp(P[:, :, 2])) > 0.01:
            raise CamError("A picked face is not parallel to the table: only flat faces across the "
                           "spindle can be milled here.")
        up = normal[2] > 0
        flat = P[:, :, :2] if up else P[:, ::-1, :2]
        x, y = flat[:, :, 0], flat[:, :, 1]
        twice = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)
        region = Region.from_mesh_polygons(_cross_section(list(flat[twice > 1e-12])).to_polygons())
        if region.empty:
            raise CamError("A picked face has no area: pick it again.")
        return {"kind": "face", "z": float(P[:, :, 2].mean()), "up": bool(up), "region": region}

    def _resolve_hole(self, ref):
        """The hole as the part has it now; a step of a counterbore is a hole of its own."""
        if ref.get("setup"):                   # picked while another side was on top: see turn_setup
            raise CamError(f"A picked hole of {float(ref['d']):.2f} mm stands across the spindle since the part was "
                           f"turned: it can be reached with {ref['setup'][0]} on top. Take it out, or turn the part.")
        c, d = [float(x) for x in ref["c"]], float(ref["d"])
        best = None
        for hole in self.holes():
            distance = math.dist(hole["c"], c)
            if distance > 0.05:
                continue
            for step in hole["steps"]:
                if abs(step[0] - d) <= 0.05 and (best is None or distance < best[0]):
                    best = (distance, hole, step)
        if best is None:
            raise CamError(f"The hole of {d:.2f} mm at x {c[0]:.2f} y {c[1]:.2f} is not in the part "
                           "(any more) or cannot be reached from this side.")
        _, hole, step = best
        if step[0] <= hole["d"] + 1e-9:
            return dict(hole)
        if any(s[0] < step[0] - 0.05 and s[2] >= step[1] - 0.01 for s in hole["steps"]):
            raise CamError(f"The hole of {d:.2f} mm at x {c[0]:.2f} y {c[1]:.2f} lies below a narrower one: it "
                           "cannot be reached from this side.")
        deeper = [s for s in hole["steps"] if s[1] <= step[2] + 0.01 and s is not step]
        first = step is hole["steps"][0]
        return {"kind": "hole", "c": list(hole["c"]), "d": step[0], "top": hole["top"] if first else step[1],
                "bottom": step[2], "through": bool(hole["through"] and not deeper), "tip": step[2],
                "below": hole["below"], "steps": [list(step)]}

    def seen_from_behind(self, snapshot):
        """Does the spindle look at a sketch from the side on which its letters are mirrored?"""
        return float(np.asarray(snapshot["frame"][3], float) @ self.axes[2]) < 0

    def _sketch_copy(self, ref, job=None):
        """The copy of the sketch a reference means and how it lies in the setup: (copy, function for points, for
        segments, whether it is seen mirrored); CamError when it cannot be used."""
        sketches = job.get("sketches", ()) if job is not None else self.sketches
        snapshot = next((s for s in sketches if s["name"] == ref["name"]), None)
        if snapshot is None:
            raise CamError(f"The sketch '{ref['name']}' is not in the job.")
        if snapshot.get("damaged"):
            raise CamError(f"The copy of the sketch '{ref['name']}' in this job is damaged ({snapshot['damaged']}): "
                           "press Update to read it again. If the project does not have the sketch any more, take it "
                           "out of the operation and choose another one.")
        O, u, v, w = (np.asarray(vector, float) for vector in snapshot["frame"])
        if abs(float(w @ self.axes[2])) < 1 - 1e-6:
            raise CamError(f"The sketch '{ref['name']}' is not parallel to the table: it cannot be used "
                           "in this setup.")
        origin, turn = self.axes[:2] @ O, self.axes[:2] @ np.column_stack((u, v))
        mirrored = float(np.linalg.det(turn)) < 0

        def place(p):
            return tuple((origin + turn @ np.asarray(p, float)).tolist())

        def segment(seg):
            new = {"kind": seg["kind"], "a": place(seg["a"]), "b": place(seg["b"])}
            if seg["kind"] != "line":
                new.update(c=place(seg["c"]), r=float(seg["r"]), ccw=bool(seg["ccw"]) != mirrored)
            return new

        return snapshot, place, segment, mirrored

    def _resolve_sketch(self, ref, job=None):
        snapshot, place, segment, mirrored = self._sketch_copy(ref, job)
        loops = []
        numbers = _chosen_loops(snapshot, ref)
        for loop in (snapshot["loops"][number] for number in numbers):
            segs = [segment(seg) for seg in loop["segs"]]
            if mirrored:
                segs = _reversed(segs)
            # (an island only in what is chosen as well)
            depth, around = (0, loop.get("parent")) if not whole_sketch(ref) else (loop.get("depth", 0), None)
            while around is not None:
                depth, around = depth + (around in numbers), snapshot["loops"][around].get("parent")
            loops.append((depth, segs))
        points = [list(place(p)) for p in snapshot.get("points", ())] if whole_sketch(ref) else []
        region = Region.from_loops([segs if depth % 2 == 0 else _reversed(segs) for depth, segs in loops])
        plain = sum((-1) ** depth * abs(_signed_area(_polygon(segs))) for depth, segs in loops)
        if loops and abs(region.area - plain) > max(0.01, 1e-4 * abs(plain)):
            if ref.get("crossing"):               # (a V-carve joins them)
                region = None
            else:
                raise CamError(f"The outlines of the sketch '{ref['name']}' cross each other.")
        circles = [{"c": list(segs[0]["c"]), "d": 2.0 * segs[0]["r"]} for _, segs in loops
                   if len(segs) == 1 and segs[0]["kind"] == "circle"]
        return {"kind": "sketch", "name": ref["name"], "region": region, "points": points,
                "circles": circles, "loops": loops}

    def upper_edges(self):
        """For the picture of a chamfer: (n, 2, 3) pieces of every edge a chamfer can be cut on and of the upper rims
        of the chamfers the part has."""
        import simplecad_cam_cone
        return simplecad_cam_cone.edge_lines(self)

    def sketch_lines(self, ref, job):
        """What an engraving follows: [segments] of the contours and, with the whole sketch, of the open lines.
        Unlike the contours of a pocket they may cross each other."""
        snapshot, _, segment, _ = self._sketch_copy(ref, job)
        chains = [snapshot["loops"][number] for number in _chosen_loops(snapshot, ref)]
        if whole_sketch(ref):
            if "chains" not in snapshot:
                raise CamError(f"The copy of the sketch '{ref['name']}' in this job is from an older version and does "
                               "not know its open lines: press Update.")
            chains += snapshot["chains"]
        return [[segment(seg) for seg in chain["segs"]] for chain in chains]

    def line_band(self, ref, job):
        """A narrow Region along these lines: the checks compare an engraving with it."""
        return _ribbon(self.sketch_lines(ref, job), 0.02)

    def resolve(self, ref, job=None):
        """What a geometry reference stands for in the present part; CamError(text) when it is
        gone. face: {"kind", "z", "up", "region"}; hole: as holes(); sketch: {"kind", "name",
        "region", "circles", "points"}; outline: {"kind", "region"}. `job` gives the sketches when
        they may have changed since this object was made."""
        kind = ref.get("kind")
        if kind == "face":
            return self._resolve_face(ref)
        if kind == "hole":
            return self._resolve_hole(ref)
        if kind == "sketch":
            return self._resolve_sketch(ref, job)
        if kind == "outline":
            region = self.silhouette()
            if region.empty:
                raise CamError("There is no part in the job.")
            return {"kind": "outline", "region": region}
        raise CamError(f"Unknown kind of geometry '{kind}'.")


def _ranges(counts):
    """0 .. n-1 for every n of counts, one after the other."""
    total = int(counts.sum())
    out = np.ones(total, np.int64)
    if total:
        ends = np.cumsum(counts)[:-1]
        out[0] = 0
        np.add.at(out, ends[ends < total], -counts[:-1][ends < total])
    return np.cumsum(out)


def connected_labels(count, a, b):
    """Label (its smallest member) of the connected component of each of `count` things joined by the pairs a, b."""
    labels = np.arange(count)
    while len(a):
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, labels[a], low)
        np.minimum.at(new, labels[b], low)
        new = new[new]
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def _prepared_mesh(vertices, triangles):
    """(V, T) of a body, its faces looking out of the material. The drawing turns every closed shell so that it looks
    outwards; the one around a hollow has to look into the hollow, or the roof of the hollow would count as a face
    looking up and nobody would know that the part is thin above it."""
    V, T = cad._drawing_prepare_mesh(vertices, triangles)
    edges = np.sort(np.concatenate((T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]])), 1)
    code, own = edges[:, 0] * len(V) + edges[:, 1], np.tile(np.arange(len(T)), 3)
    order = np.argsort(code, kind="stable")
    code, own = code[order], own[order]
    # (like the drawing: where more than two faces meet at an edge two shells touch each other)
    first, count = np.unique(code, return_index=True, return_counts=True)[1:]
    pair = first[count == 2]
    label = connected_labels(len(T), own[pair], own[pair + 1])
    shells = np.unique(label)
    if len(shells) == 1:
        return V, T
    P = V[T]
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    members = [np.flatnonzero(label == shell) for shell in shells]
    low = np.array([P[ids].min((0, 1)) for ids in members])
    high = np.array([P[ids].max((0, 1)) for ids in members])
    turned = T.copy()
    for number, ids in enumerate(members):
        around = 0
        for other in np.flatnonzero((low <= low[number]).all(1) & (high >= high[number]).all(1)).tolist():
            if other != number:                              # (its largest face stands for a shell)
                around += _winds_around(P[ids[np.argmax(area[ids])]].mean(0), P[members[other]])
        if around % 2:                                       # (a body inside of a hollow looks outwards again)
            turned[ids] = T[ids][:, [0, 2, 1]]
    return V, turned


def _winds_around(point, P):
    """Does a shell of triangles P (n, 3, 3) that looks outwards run around the point? Its faces fill all directions
    then: the sum of the solid angles they are seen under."""
    a, b, c = (P[:, k] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c))
    below = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + \
        np.einsum("ij,ij->i", c, a) * lb
    return float(np.arctan2(volume, below).sum()) > math.pi  # (half of what all directions are, 2 pi here)


def _fuse(meshes):
    """One mesh of all bodies: touching bodies become one. When a body is not closed the meshes
    are only put together (sections and heights are right all the same)."""
    if not meshes:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    if len(meshes) == 1:
        return meshes[0]
    try:
        m3 = _m3()
        solids = []
        for V, T in meshes:
            mesh = m3.Mesh64(np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.uint64))
            mesh.merge()
            solid = m3.Manifold(mesh)
            if solid.status() != m3.Error.NoError or solid.is_empty():
                raise ValueError("open body")
            solids.append(solid)
        joined = m3.Manifold.batch_boolean(solids, m3.OpType.Add)
        if joined.status() != m3.Error.NoError or joined.is_empty():
            raise ValueError("boolean failed")
        result = joined.to_mesh64()
        return _prepared_mesh(np.asarray(result.vert_properties, float)[:, :3],
                              np.asarray(result.tri_verts, np.int64).reshape(-1, 3))
    except CamError:
        raise
    except Exception as ex:
        cad._dbg(f"CAM: bodies were not fused ({ex})")
    start, vertices, triangles = 0, [], []
    for V, T in meshes:
        vertices.append(V); triangles.append(T + start); start += len(V)
    return np.vstack(vertices), np.vstack(triangles)


# ── cutting data ──────────────────────────────────────────────────────────────
def _value(data, key, default=0.0):
    """data[key] as a finite float, the default when it is missing or no number."""
    try:
        value = float(data.get(key))
    except (TypeError, ValueError, AttributeError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def cone_slope(tool):
    """Radius a cone tool ("vbit") gains per mm of height."""
    return math.tan(math.radians(min(max(_value(tool, "tip_angle", 90.0), 5.0), 170.0)) / 2.0)


def cone_height(tool):
    """Height of the cone: from the tip to where the tool has its full diameter."""
    return max(0.0, 0.5 * (_value(tool, "diameter") - _value(tool, "tip_width"))) / cone_slope(tool)


def groove_width(tool, depth):
    """Width at its top of what a tool cuts that goes `depth` deep."""
    if tool.get("kind") != "vbit":
        return _value(tool, "diameter")
    return min(_value(tool, "diameter"), _value(tool, "tip_width") + 2.0 * max(0.0, depth) * cone_slope(tool))


def automatic_stepdown(tool):
    """Depth of one pass when the user gives none."""
    step = 0.5 * _value(tool, "diameter")
    if tool.get("kind") == "vbit":
        step = min(1.5 * cone_slope(tool), 0.5 * step)
    flute = _value(tool, "flute_length")
    return min(step, flute) if flute > 0.0 else step


def automatic_tip_below(op, tool):
    """How far the tip goes below a chamfer: 0.3 mm, less when the cone ends before (near a floor the toolpath takes
    less still)."""
    height = _value(op, "width", 0.5) / cone_slope(tool)
    cone = min(cone_height(tool), _value(tool, "flute_length") or math.inf)
    return round(max(0.0, min(0.3, cone - height - CONE_ROOM)), 3)


def cutting_width(op, tool):
    """Largest width an operation with a cone tool cuts with, as far as its settings tell it: what its speed is reckoned
    from until the toolpath knows the real one ("width" of generate)."""
    if op.get("kind") == "chamfer":
        below = _value(op, "tip_below") or automatic_tip_below(op, tool)
        return groove_width(tool, _value(op, "width", 0.5) / cone_slope(tool) + below)
    if op.get("kind") == "engrave":
        depth = _value(op, "depth", 0.2) if op.get("mode") != "carve" else _value(op, "max_depth")
        if depth > 0.0:
            return groove_width(tool, depth)
    return _value(tool, "diameter")


def cutting_data(op, tool, material, machine, width=None, pace=1.0):
    """{"speed": rpm, "feed", "plunge", "ramp": mm/min, "notes": [text]} of an operation: its own
    values where they are set, else from the cutting speed and tooth load of the tool in this
    material, never more than the machine can do. 0 where there is nothing to go by.
    width: what a cone tool really cuts with, when its toolpath is known. pace: of a thread mill: how much faster (or
    slower) its middle goes than its teeth; a feed of the user is that of the middle, as in the G-code."""
    notes = []
    tool, machine = tool or {}, machine or {}
    data = (tool.get("data") or {}).get(material) or {}
    diameter, flutes = _value(tool, "diameter"), max(1.0, _value(tool, "flutes", 1.0))
    drill, cone = tool.get("kind") == "drill", tool.get("kind") == "vbit"
    if cone:
        diameter = width or cutting_width(op, tool)

    def capped(value, key, what, unit):
        limit = _value(machine, key)
        if limit > 0.0 and value > limit * (1 + 1e-9):
            if cone and key == "max_speed" and not _value(op, "speed"):
                return limit                   # (the tip of a cone is never fast enough: nothing to tell)
            notes.append(f"{what} {value:.0f} {unit} reduced to {limit:.0f} {unit} (limit of the machine)")
            return limit
        return value

    speed = max(0.0, _value(op, "speed"))
    if not speed and diameter > 0.0:
        speed = _value(data, "vc") * 1000.0 / (math.pi * diameter)
    speed = capped(speed, "max_speed", "Speed", "rpm")
    slowest = _value(machine, "min_speed")
    if 0.0 < speed < slowest:
        if _value(op, "speed") > 0.0:
            notes.append(f"Speed {speed:.0f} rpm is below the slowest speed of the spindle ({slowest:.0f} rpm)")
        else:                                  # the spindle does not turn slower: reckon with what it does
            # (how wide a V-carve gets shows its toolpath: before that nobody can say)
            guess = cone and width is None and op.get("kind") == "engrave" and op.get("mode") == "carve" and \
                not _value(op, "max_depth")
            if slowest > 1.5 * speed and not guess:
                notes.append(f"The spindle does not turn slower than {slowest:.0f} rpm, this "
                             f"{'drill' if drill else 'tool'} should have {speed:.0f} rpm in {material}: it gets too "
                             f"hot and wears out quickly. Use a smaller {'drill or mill the hole' if drill else 'tool'}")
            speed = slowest
    load = _value(data, "fz") * flutes * speed * pace
    feed = max(0.0, _value(op, "feed")) or load
    feed = capped(feed, "max_plunge" if drill else "max_feed", "Feed", "mm/min")
    plunge = max(0.0, _value(op, "plunge")) or (feed if drill else 0.3 * feed)
    plunge = capped(plunge, "max_plunge", "Plunge feed", "mm/min")
    if not data and not (_value(op, "speed") > 0.0 and
                         (_value(op, "feed") > 0.0 or drill and _value(op, "plunge") > 0.0)):
        notes.append(f"The tool has no cutting data for {material}: enter speed and feed")
    # a ramp goes along with half the feed; its vertical part stays below the plunge feed
    ramp = 0.5 * feed
    angle = math.radians(min(max(_value(tool, "ramp_angle", 3.0), 0.0), 45.0))
    if plunge > 0.0 and angle > 0.0:
        ramp = min(ramp, plunge / math.sin(angle))
    if tool.get("kind") == "thread":           # (straight down it goes in an empty hole only)
        ramp = feed
        plunge = max(0.0, _value(op, "plunge"))    # (as it comes out it is not told that the machine is slower)
        plunge = capped(plunge, "max_plunge", "Plunge feed", "mm/min") if plunge else \
            min(feed / pace, _value(machine, "max_plunge") or math.inf)
    if cone:
        ramp = min(feed, plunge / math.cos(math.atan(cone_slope(tool))))
    return {"speed": float(speed), "feed": float(feed), "plunge": float(plunge), "ramp": float(ramp),
            "notes": notes}


# ── operations ────────────────────────────────────────────────────────────────
_OPERATION_NAMES = {"face": "Face", "profile": "Profile", "pocket": "Pocket", "drill": "Drill",
                    "chamfer": "Chamfer", "engrave": "Engrave", "thread": "Thread", "lasercut": "Laser cut",
                    "laserengrave": "Laser engrave"}
LASER_KINDS = ("lasercut", "laserengrave")       # made by simplecad_cam_laser
# the tools an operation can work with, the best one first
OPERATION_TOOLS = {"face": ("flat",), "profile": ("flat",), "pocket": ("flat",), "drill": ("drill",),
                   "chamfer": ("vbit",), "engrave": ("vbit", "flat"), "thread": ("thread",), "lasercut": ("laser",), "laserengrave": ("laser",)}


def tool_fits(op, tool):
    """Can an operation (or a kind of operation) work with this tool?"""
    op = op if isinstance(op, dict) else {"kind": op}
    if op["kind"] == "engrave" and op.get("mode") == "carve":      # its tip goes straight down
        return tool.get("kind") == "vbit" and bool(tool.get("centre_cutting", True))
    return tool.get("kind") in OPERATION_TOOLS[op["kind"]]


def _job_tool(job, uid):
    return next((tool for tool in job.get("tools", ()) if tool.get("uid") == uid), None)


def default_operation(kind, job, geometry=()):
    """A new operation with a name that is not in use and a tool of the job that suits."""
    if kind not in _OPERATION_NAMES:
        raise CamError(f"Unknown kind of operation '{kind}'.")
    names, number = {op.get("name") for op in job.get("operations", ())}, 1
    while f"{_OPERATION_NAMES[kind]} {number}" in names:
        number += 1
    geometry = [json.loads(json.dumps(ref, default=cad._json_default)) for ref in geometry]
    tools = [tool for tool in job.get("tools", ()) if tool_fits(kind, tool)]
    tools.sort(key=lambda tool: _value(tool, "diameter"))
    tool = None
    if tools and kind == "drill":
        d = next((float(ref["d"]) for ref in geometry if ref.get("kind") == "hole"), None)
        tool = tools[0] if d is None else min(tools, key=lambda t: abs(_value(t, "diameter") - d))
    elif tools and kind == "face":
        tool = tools[-1]
    elif kind in ("chamfer", "engrave"):
        # 45 degrees and a blunt tip for an edge; 60 degrees and a tip that goes straight down for letters
        angle, blunt = (90.0, -1.0) if kind == "chamfer" else (60.0, 1.0)
        cones = [t for t in tools if t["kind"] == "vbit" and (kind == "chamfer" or t.get("centre_cutting", True))]
        tool = min(cones or tools, default=None, key=lambda t: (
            abs(_value(t, "tip_angle", 90.0) - angle), abs(_value(t, "diameter") - 6.0),
            blunt * _value(t, "tip_width")))
    elif tools:
        holes = [float(ref["d"]) for ref in geometry if ref.get("kind") == "hole"]
        limit = min([6.0] + [0.8 * d for d in holes])
        tool = next((t for t in reversed(tools) if _value(t, "diameter") <= limit), tools[0])
    diameter = _value(tool, "diameter", 6.0) if tool else 6.0
    op = {"uid": hashlib.sha1(cad.os.urandom(16)).hexdigest()[:16], "kind": kind,
          "name": f"{_OPERATION_NAMES[kind]} {number}", "enabled": True,
          "tool": tool["uid"] if tool else None, "geometry": geometry, "speed": 0.0, "feed": 0.0,
          "plunge": 0.0, "top": "auto", "stepdown": 0.0}
    if kind == "face":
        op.update(stepover=0.7, angle=0, pattern="zigzag", depth=None)
    elif kind == "profile":
        op.update(side="outside", bottom="auto", depth=1.0, extra=0.2, direction="climb", finish=0.0,
                  stock_to_leave=0.0, entry="ramp", lead=0.25 * diameter,
                  tabs={"count": 0, "width": 6.0, "height": 1.5})
        if geometry and all(ref.get("kind") == "hole" for ref in geometry):
            op["side"] = "inside"
    elif kind == "pocket":
        op.update(pattern="offset", stepover=0.45, finish=0.2, floor_allowance=0.0, stock_to_leave=0.0,
                  direction="climb", entry="helix", bottom="auto", depth=1.0, extra=0.2)
    elif kind == "chamfer":
        op.update(width=0.5, tip_below=0.0, direction="climb")
        op["geometry"] = geometry or [{"kind": "edges"}]
    elif kind == "thread":
        del op["top"], op["stepdown"]
        op.update(size="auto", major=8.0, pitch=1.25, hand="auto", length=0.0, passes=0, spring=job.get("material") in METALS,
                  direction="climb", allowance=None)
    elif kind == "engrave":
        op.update(mode="line", surface="auto", level=0.0, depth=0.2, max_depth=0.0)
    elif kind in LASER_KINDS:
        for key in ("speed", "plunge", "top", "stepdown"):
            del op[key]
        op.update(power=0.0, passes=0, air=False)
        if kind == "lasercut":
            op.update(side="outside", tabs={"count": 0, "width": 1.0, "height": 1.0})
            if geometry and all(ref.get("kind") == "hole" for ref in geometry):
                op["side"] = "inside"
        else:
            op.update(mode="line", step=0.0, angle=0, overscan=2.0)
    else:
        op.update(cycle="plain", peck=0.0, dwell=0.0, breakthrough=0.5, bottom="auto", depth=1.0)
    return op


def _faces_before(job, op):
    """Enabled Face operations that stand before this one."""
    out = []
    for other in job.get("operations", ()):
        if other is op or other.get("uid") == op.get("uid"):
            break
        if other.get("kind") == "face" and other.get("enabled", True):
            out.append(other)
    return out


def drills_before(job, op):
    """[(drill operation, its drill)]: the enabled ones before this one"""
    out = []
    for other in job.get("operations", ()):
        if other is op or other.get("uid") == op.get("uid"):
            break
        tool = _job_tool(job, other.get("tool")) if other.get("kind") == "drill" and other.get("enabled", True) else None
        if tool is not None and _value(tool, "diameter") > 0.0:
            out.append((other, tool))
    return out


def pockets_before(job, op):
    """[(pocket operation, its tool)]: the enabled ones before this one, which may have cleared what is above it."""
    out = []
    for other in job.get("operations", ()):
        if other is op or other.get("uid") == op.get("uid"):
            break
        if other.get("kind") == "pocket" and other.get("enabled", True):
            tool = _job_tool(job, other.get("tool"))
            if tool is not None:
                out.append((other, tool))
    return out


def operation_top(job, op, geometry, log=None):
    """Height at which the material begins for an operation. "part" is no more than a wish: where
    nothing has faced the stock down to the part, the cut has to begin at the real surface, or the
    first pass would go through everything above in one step."""
    stock, part = float(geometry.stock_high[2]), float(geometry.high[2])
    choice = op.get("top", "auto")
    if choice not in ("part", "auto"):
        return stock
    real = min([stock] + [_face_bottom(other, geometry) for other in _faces_before(job, op)])
    if choice == "part" and real > part + 1e-6 and log is not None:
        log.add("warning", "top", f"{real - part:.2f} mm of stock are still above the part: this operation begins at "
                                  "the top of the stock and cuts it as well. Put a Face operation before it.")
    return real


def _face_bottom(op, geometry):
    stock, part = float(geometry.stock_high[2]), float(geometry.high[2])
    depth = op.get("depth")
    return part if depth is None else max(part, stock - max(0.0, _value(op, "depth")))


def operation_key(job, op):
    """Hash of everything the toolpath of an operation depends on. Not in it: names, the work zero
    and how the program is written."""
    tool = _job_tool(job, op.get("tool"))
    setup = job["setup"]
    names = {ref.get("name") for ref in op.get("geometry", ()) if ref.get("kind") == "sketch"}
    sketches = [[s["name"], bool(s.get("damaged")),
                 s.get("signature") or _snapshot_signature(s["frame"], s["loops"], s.get("points", ()))]
                for s in job.get("sketches", ()) if s["name"] in names]
    machine = job.get("machine")
    if op.get("kind") in LASER_KINDS:
        import simplecad_cam_laser
        data = simplecad_cam_laser.key_of(job, op, tool)
    else:
        data = cutting_data(op, tool, job.get("material"), machine)
    faces = [_value(other, "depth") if other.get("depth") is not None else None
             for other in _faces_before(job, op)] if op.get("top", "auto") in ("auto", "part") else []
    # (a chamfer and an engraving begin at the floor of the pocket they stand on: see simplecad_cam_cone._Start)
    more = []
    if op.get("kind") in ("chamfer", "engrave"):
        more += [[operation_key(job, other)] for other, _ in pockets_before(job, op)]
    if op.get("kind") == "thread":             # (it ends above the cone a drill leaves)
        more += [[operation_key(job, other)] for other, _ in drills_before(job, op)]
    if op.get("kind") in ("engrave", *LASER_KINDS):
        more.append([[s["name"], s.get("chain_signature")] for s in job.get("sketches", ()) if s["name"] in names])
    return _digest([PATH_VERSION, geometry_key(job), *more,
                    {k: v for k, v in op.items() if k not in ("uid", "name", "enabled", "moved", "confirmed") and
                     not k.startswith("_")},
                    {k: v for k, v in (tool or {}).items() if k not in ("data",) and not k.startswith("_")},
                    data, sketches, faces, job.get("material") in METALS, _value(setup, "clearance", 10.0),
                    _value(setup, "retract", 2.0)])


class _Log:
    """The messages of a toolpath, each text once."""

    def __init__(self):
        self.items = []

    def add(self, severity, code, text):
        if not any(item[2] == text for item in self.items):
            self.items.append((severity, code, text))


class _Builder:
    """Collects the moves of the tool centre and keeps to the rules for rapid moves."""

    def __init__(self, retract, cancelled=None):
        self.retract, self.cancelled = float(retract), cancelled
        self.allowed, self.tabs, self.keeps = [], [], []       # see _allow, _tab_place, _keep
        self.width = None              # largest width a cone tool has cut with, see cutting_width
        self.thread, self.pace = None, None          # see simplecad_cam_thread.generate_thread
        self.lines = []                # like allowed: what a contour cut on its line takes of the part
        self.moves, self.start, self.pos = [], None, None

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise Cancelled()

    def mark(self):
        return len(self.moves), self.pos, self.start

    def back_to(self, mark):
        del self.moves[mark[0]:]
        self.pos, self.start = mark[1], mark[2]

    def _to(self, x, y, z):
        self.pos = (float(x), float(y), float(z))
        return self.pos

    def lift(self):
        if self.pos is not None and self.pos[2] < self.retract - 1e-9:
            self.moves.append(("rapid", *self._to(self.pos[0], self.pos[1], self.retract)))

    def go(self, x, y):
        """To x, y at the retract height."""
        if self.pos is None:
            self.start = self._to(x, y, self.retract)
            return
        self.lift()
        if math.dist(self.pos[:2], (x, y)) < 1e-6:
            return
        self.moves.append(("rapid", *self._to(x, y, self.retract)))

    def down(self, z, known=None, gap=KNOWN_GAP):
        """Straight down to z. `known`: height down to which this operation has cut here."""
        x, y, now = self.pos
        if known is not None and max(known, z) + gap < now - 1e-6:
            self.moves.append(("rapid", *self._to(x, y, max(known, z) + gap)))
        self.line(x, y, z, "plunge")

    def line(self, x, y, z, feed):
        if math.dist(self.pos, (x, y, z)) < 1e-6:
            return
        self.moves.append(("line", *self._to(x, y, z), feed))

    def follow(self, segs, z0, z1, feed):
        """Along segments with the height going evenly from z0 to z1."""
        # a gap would become a straight cut from where the tool is to where the path goes on
        for a, b in zip([self.pos[:2]] + [seg["b"] for seg in segs], [seg["a"] for seg in segs]):
            if math.dist(a, b) > 0.01:
                raise RuntimeError(f"the path jumps by {math.dist(a, b):.2f} mm at x {a[0]:.2f} y {a[1]:.2f}")
        lengths = [_length(seg) for seg in segs]
        total, done = sum(lengths), 0.0
        if total < 1e-6:
            if segs:
                self.line(*segs[-1]["b"], z1, feed)
            return
        for seg, length in zip(segs, lengths):
            if seg["kind"] == "line" or length < 0.005:
                done += length
                self.line(*seg["b"], z0 + (z1 - z0) * done / total, feed)
                continue
            c, sweep = seg["c"], _sweep(seg)
            n = max(1, int(math.ceil(abs(sweep) / math.radians(179.0))))
            a = math.atan2(seg["a"][1] - c[1], seg["a"][0] - c[0])
            for k in range(1, n + 1):
                angle = a + sweep * k / n
                x, y = seg["b"] if k == n else (c[0] + seg["r"] * math.cos(angle), c[1] + seg["r"] * math.sin(angle))
                z = z0 + (z1 - z0) * (done + length * k / n) / total
                self.moves.append(("arc", *self._to(x, y, z), float(c[0]), float(c[1]), bool(sweep > 0), feed))
            done += length


def _left(t):
    return (-t[1], t[0])


def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _tab_stretches(length, stretches, gap):
    """The stretches [(s0, s1)] of a closed path that belong to tabs, without overlaps: neighbours
    closer than `gap` are one, also over the end of the path. 0 <= s0 < length, s1 may lie beyond it."""
    out = _merge([(a % length, a % length + e - a) for a, e in stretches])
    joined = True
    while joined and out:
        joined = False
        for k, (a, e) in enumerate(out):
            if e - a >= length - gap:
                return [(0.0, length)]
            after, turn = out[(k + 1) % len(out)], length if k + 1 == len(out) else 0.0
            if len(out) > 1 and after[0] + turn <= e + gap:
                out[k] = [a, max(e, after[1] + turn)]
                out.remove(after)
                joined = True
                break
    return [tuple(piece) for piece in out]


def _crossings(path, edges):
    """Distances along the path at which it crosses the outlines."""
    out = []
    x0, y0, x1, y1 = edges.T
    ex, ey = x1 - x0, y1 - y0
    for seg, start, length in zip(path.segs, path.starts, path.lens):
        if length < 1e-9:
            continue
        if seg["kind"] == "line":
            (ax, ay), (bx, by) = seg["a"], seg["b"]
            dx, dy = bx - ax, by - ay
            cross = dx * ey - dy * ex
            ok = np.abs(cross) > 1e-14
            f = np.where(ok, cross, 1.0)
            t = ((x0 - ax) * ey - (y0 - ay) * ex) / f
            u = ((x0 - ax) * dy - (y0 - ay) * dx) / f
            hit = ok & (t >= -1e-9) & (t <= 1 + 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
            out.extend((start + np.clip(t[hit], 0.0, 1.0) * length).tolist())
            continue
        (cx, cy), r = seg["c"], seg["r"]
        fx, fy = x0 - cx, y0 - cy
        a = np.maximum(ex * ex + ey * ey, 1e-30)
        b, c = fx * ex + fy * ey, fx * fx + fy * fy - r * r
        root = b * b - a * c
        ok = root >= 0.0
        root = np.sqrt(np.maximum(root, 0.0))
        sweep = _sweep(seg)
        sign = math.copysign(1.0, sweep)
        begin = math.atan2(seg["a"][1] - cy, seg["a"][0] - cx)
        for u in ((-b - root) / a, (-b + root) / a):
            hit = ok & (u >= -1e-9) & (u <= 1 + 1e-9)
            angle = np.arctan2(fy[hit] + u[hit] * ey[hit], fx[hit] + u[hit] * ex[hit])
            turn = (sign * (angle - begin)) % math.tau
            turn = turn[turn <= abs(sweep) + 1e-9]
            out.extend((start + np.minimum(turn * r, length)).tolist())
    return out


def _blocked(path, region, least=1e-4):
    """[[s0, s1], ...] stretches of a path inside a region."""
    edges = region.edges
    if not len(edges):
        return []
    pts = np.array([p for seg in path.segs for p in _sample(seg, 0.2)] + [path.segs[-1]["b"]])
    low, high = pts.min(0) - 0.3, pts.max(0) + 0.3
    if (edges[:, [0, 2]].max() < low[0] or edges[:, [0, 2]].min() > high[0] or
            edges[:, [1, 3]].max() < low[1] or edges[:, [1, 3]].min() > high[1]):
        return []
    cuts = np.unique(np.clip([0.0, path.length] + _crossings(path, edges), 0.0, path.length))
    a, b = cuts[:-1], cuts[1:]
    use = b - a > 1e-6
    a, b = a[use], b[use]
    if not len(a):
        return []
    inside = _inside([path.point(s) for s in ((a + b) / 2.0).tolist()], edges)
    return [piece for piece in _merge(zip(a[inside].tolist(), b[inside].tolist()))
            if piece[1] - piece[0] > least]


class _Reach:
    """Answers whether a straight move between two points stays inside a region."""

    def __init__(self, region):
        self.region = region.offset(2.0 * CHORD)       # (points on the outline count as inside)
        self.known = {}

    def straight(self, p, q):
        key = (round(p[0], 4), round(p[1], 4), round(q[0], 4), round(q[1], 4))
        known = self.known.get(key)
        if known is None:
            edges = self.region.edges
            if math.dist(p, q) < 1e-9:
                known = bool(self.region.contains([p])[0])
            elif not len(edges):
                known = False
            else:
                path = _Path([{"kind": "line", "a": tuple(p), "b": tuple(q)}], False)
                known = not _crossings(path, edges) and bool(self.region.contains([p])[0])
            self.known[key] = known
        return known

    def points(self, points):
        return bool(self.region.contains(points).all())


class _Way:
    """How a tool goes into the material and along a path at one level after the other."""

    def __init__(self, tool, op, log):
        self.d = float(tool["diameter"])
        self.centre = bool(tool.get("centre_cutting", True)) and tool.get("kind") != "drill"
        self.slope = math.tan(math.radians(min(max(_value(tool, "ramp_angle", 3.0), 0.1), 45.0)))
        self.plunge = op.get("entry") == "plunge"
        if self.plunge and not self.centre:
            self.plunge = False
            log.add("warning", "entry", "The tool does not cut in its centre and cannot go straight down: "
                                        "it ramps in instead.")
        self.log = log

    def _straight_down(self, b, z):
        if not self.centre:
            raise _NoEntry()
        if not self.plunge:
            self.log.add("info", "plunge", "There is no room for a ramp in some places: the tool goes "
                                           "straight down there with the plunge feed.")
        b.line(b.pos[0], b.pos[1], z, "plunge")

    def descend(self, b, path, s, room, z0, z1):
        """From z0 at the point s of the path down to z1 at the same point, to and fro over at most
        `room` of the path ahead."""
        if z0 - z1 < 1e-9:
            return
        if self.plunge:
            b.line(b.pos[0], b.pos[1], z1, "plunge")
            return
        if room < (0.15 if self.centre else 0.5) * self.d:
            self._straight_down(b, z1)
            return
        run = (z0 - z1) / self.slope
        turns = max(1, int(math.ceil(run / (2.0 * room) - 1e-9)))
        reach = max(run / (2.0 * turns), min(room, 0.5 * self.d))      # (never a short stitch)
        there = path.cut(s, s + reach)
        back = _reversed(there)
        for k in range(turns):
            a, c = z0 + (z1 - z0) * k / turns, z0 + (z1 - z0) * (k + 1) / turns
            b.follow(there, a, (a + c) / 2.0, "ramp")
            b.follow(back, (a + c) / 2.0, c, "ramp")

    def spiral(self, b, path, s, z0, z1):
        """Down along a closed path while it goes on; returns the new distance."""
        if z0 - z1 < 1e-9:
            return s
        if self.plunge:
            b.line(b.pos[0], b.pos[1], z1, "plunge")
            return s
        if path.extent < (0.15 if self.centre else 0.5) * self.d:
            self._straight_down(b, z1)
            return s
        run = (z0 - z1) / self.slope
        b.follow(path.cut(s, s + run), z0, z1, "ramp")
        return s + run

    def along(self, b, path, s0, s1, z, before, tabs=(), tab_top=0.0):
        """Along the path at height z, over the tabs. `before`: height the path was cut to."""
        s = s0
        for t0, t1 in tabs:
            if t1 <= s + 1e-9 or t0 >= s1 - 1e-9:
                continue
            if t0 > s + 1e-9:
                b.follow(path.cut(s, t0), z, z, "cut")
                s = t0
            b.line(b.pos[0], b.pos[1], tab_top, "plunge")
            b.follow(path.cut(s, min(t1, s1)), tab_top, tab_top, "cut")
            s = min(t1, s1)
            if t1 >= s1 - 1e-9:
                return
            limit = min([a for a, _ in tabs if a > t1 + 1e-9] + [s1])
            now = tab_top
            if before < tab_top - 1e-9:
                now = max(before, z)
                b.line(b.pos[0], b.pos[1], now, "plunge")
            self.descend(b, path, s, limit - s, now, z)
        if s1 > s + 1e-9:
            b.follow(path.cut(s, s1), z, z, "cut")


def _levels(top, bottom, stepdown):
    """Heights of the passes: equal steps, the last one exactly at the bottom."""
    n = (top - bottom) / stepdown
    if not n <= MOST_PASSES:
        raise CamError(f"{top - bottom:g} mm in steps of {stepdown:g} mm are {n:.4g} passes, more than the "
                       f"{MOST_PASSES} that can be made: check the depth and the step.")
    n = max(1, int(math.ceil(n - 1e-6)))
    return [top - (top - bottom) * k / n for k in range(1, n)] + [bottom]


class _Lead:
    """An arc that meets the path tangentially at s, one that leaves it there. `lateral` limits
    how far beside the path it begins (None: a full quarter circle)."""

    def __init__(self, path, s, side, r, lateral=None):
        self.s = s
        p, t = path.point(s), path.tangent(s)
        n = tuple(side * x for x in _left(t))
        c = (p[0] + n[0] * r, p[1] + n[1] * r)
        turn = math.pi / 2.0 if lateral is None or lateral >= r else math.acos(1.0 - lateral / r)
        at = math.atan2(-n[1], -n[0])
        self.into = _arc(c, r, at - side * turn, side * turn)
        self.out = _arc(c, r, at, side * turn)
        self.into["b"] = self.out["a"] = p
        self.first, self.last = self.into["a"], self.out["b"]

    def points(self):
        line = [(self.last[0] + (self.first[0] - self.last[0]) * f, self.last[1] + (self.first[1] - self.last[1]) * f)
                for f in np.linspace(0.0, 1.0, 12)]
        # (not the point on the path itself: it is right on the limit)
        return _sample(self.into, 0.01, 8)[:-1] + _sample(self.out, 0.01, 8)[2:] + [self.last] + line


def _start_points(path, tabs, clear):
    """Good places to begin a closed path, best first: the beginning of a long line (the corner
    before it is then complete), its middle, then the arcs. None inside a tab."""
    order = sorted(range(len(path.segs)), key=lambda k: (path.segs[k]["kind"] != "line", -path.lens[k]))[:12]
    found = [path.starts[k] for k in order[:4]] + [path.starts[k] + path.lens[k] / 2.0 for k in order] + \
        [path.starts[k] + path.lens[k] * f for k in order[:4] for f in (0.25, 0.75, 0.1, 0.9)]
    def free(s):
        return all(not (t0 - clear < s + turn * path.length < t1 + clear)
                   for t0, t1 in tabs for turn in (-1, 0, 1))
    good = [s for s in found if free(s)]
    if not good and tabs:                    # the middle of the longest stretch between the tabs
        ends = sorted(tabs)
        gaps = [(ends[(k + 1) % len(ends)][0] + (path.length if k + 1 == len(ends) else 0.0) - t1, t1)
                for k, (_, t1) in enumerate(ends)]
        gap, t1 = max(gaps)
        good = [t1 + min(0.25 * gap, clear)]
    return good or [0.0]


class _Loop:
    """Cuts one closed path (or what is left of it) at all levels.

    side: +1 when the free side is on the left of the direction of travel (climb), -1 on the right.
    blocked: a list of stretches per level the tool has to stay out of.
    slot: _Reach of the places the operation has already cut to the full depth (for a finishing
    pass), None for a pass into full material. beside: how far that slot is beside the path."""

    def __init__(self, way, path, side, levels, top, blocked, tabs=(), tab_top=0.0, lead=0.0, allowed=None,
                 slot=None, beside=0.0):
        self.way, self.path, self.side = way, path, side
        self.levels, self.top, self.blocked = levels, top, blocked
        self.tabs, self.tab_top = _tab_stretches(path.length, tabs, 0.5 * way.d), tab_top
        if self.tabs and self.tabs[0][1] - self.tabs[0][0] > path.length - 1e-6:
            # tabs all the way round: nothing is cut below their top
            use = [k for k, z in enumerate(levels) if z > tab_top + 1e-9]
            use += [k for k in range(len(levels)) if k not in use][:1]
            self.levels = levels = [max(levels[k], tab_top) for k in use]
            self.blocked = blocked = [blocked[k] for k in use]
        self.slot, self.beside = slot, beside
        self.lead, self.cut_any, self.lost = None, False, 0.0
        starts = _start_points(path, self.tabs, max(0.5 * way.d, lead))
        self.s0 = starts[0]
        self.open = any(blocked)
        if lead > 0.0 and not self.open:
            for size in (1.0, 0.5, 0.25):
                for s in starts:
                    # a corner is no place to begin: the arc would run into the other wall
                    a, b = path.tangent(s, True), path.tangent(s)
                    if a[0] * b[0] + a[1] * b[1] < 0.9998:
                        continue
                    arcs = _Lead(path, s, side, lead * size, beside if slot is not None else None)
                    if (allowed is None or allowed(arcs.points())) and \
                            (slot is None or slot.points([arcs.first, arcs.last])):
                        self.lead, self.s0 = arcs, s
                        break
                if self.lead:
                    break
        self.shift = None                    # start beside the wall in the finished slot
        if slot is not None and self.lead is None and not self.open:
            for s in starts:
                p, n = path.point(s), _left(path.tangent(s))
                q = (p[0] + side * beside * n[0], p[1] + side * beside * n[1])
                if slot.straight(q, q):
                    self.shift, self.s0 = q, s
                    break

    def run(self, b):
        way, path, L = self.way, self.path, self.path.length
        z0, at, s, begun = self.top, None, self.s0, []
        for z, blocked in zip(self.levels, self.blocked):
            b.check()
            tabs = [(t0 + k * L, t1 + k * L) for t0, t1 in self.tabs for k in (-1, 0, 1, 2)
                    if t1 + k * L > self.s0 and t0 + k * L < self.s0 + L] if z < self.tab_top - 1e-9 else []
            tabs.sort()
            room = (tabs[0][0] if tabs else self.s0 + L) - self.s0
            known = z0 if z0 < self.top - 1e-9 else None
            if self.open:
                begun = self._pieces(b, z, z0, blocked, begun)
            elif self.slot is not None and (self.lead or self.shift):
                first = self.lead.first if self.lead else self.shift
                if at is None:
                    b.go(*first); b.down(z, z)
                else:
                    b.line(b.pos[0], b.pos[1], z, "plunge"); b.line(*first, z, "lead")
                if self.lead:
                    b.follow([self.lead.into], z, z, "lead")
                else:
                    b.line(*path.point(self.s0), z, "lead")
                way.along(b, path, self.s0, self.s0 + L, z, z0, tabs, self.tab_top)
                if self.lead:
                    b.follow([self.lead.out], z, z, "lead")
                else:
                    b.line(*first, z, "lead")
                at = "beside"
            elif self.lead:
                if at is None:
                    b.go(*self.lead.first); b.down(z0, known)
                b.follow([self.lead.into], z0, z0, "lead")
                way.descend(b, path, self.s0, room, z0, z)
                way.along(b, path, self.s0, self.s0 + L, z, z0, tabs, self.tab_top)
                b.follow([self.lead.out], z, z, "lead")
                b.line(*self.lead.first, z, "cut")       # the next level comes in here
                at = "beside"
            else:
                if at is None:
                    b.go(*path.point(s)); b.down(z0, known)
                    at = "on"
                if tabs:
                    ahead = (self.s0 - s) % L
                    if 1e-6 < ahead < L - 1e-6:
                        b.follow(path.cut(s, s + ahead), z0, z0, "cut")
                    s = self.s0
                    way.descend(b, path, s, room, z0, z)
                    way.along(b, path, s, s + L, z, z0, tabs, self.tab_top)
                else:
                    s = way.spiral(b, path, s, z0, z)
                    b.follow(path.cut(s, s + L), z, z, "cut")
            self.cut_any = self.cut_any or not self.open or bool(begun)
            z0 = z
        self.reached = begun if self.open else [(self.s0, self.s0 + L)]

    def deep_parts(self):
        """Pieces of the path that are cut down to the last level."""
        out = []
        for a, e in self.reached:
            holes = _merge([(t0 + k * self.path.length - 0.01, t1 + k * self.path.length + 0.01)
                            for t0, t1 in self.tabs for k in (-1, 0, 1, 2)])
            for t0, t1 in holes:
                if t1 > a and t0 < e:
                    if t0 > a + 1e-3:
                        out.append(self.path.cut(a, t0))
                    a = t1
            if e > a + 1e-3:
                out.append(self.path.cut(a, e))
        return [piece for piece in out if piece]

    def _pieces(self, b, z, z0, blocked, before):
        """The free stretches at one level; returns those that were cut."""
        way, path, L = self.way, self.path, self.path.length
        if not blocked:
            free = [(self.s0, self.s0 + L)]
        else:
            free = [(e, blocked[(k + 1) % len(blocked)][0] + (L if k + 1 == len(blocked) else 0.0))
                    for k, (_, e) in enumerate(blocked)]
        done = []
        for a, e in free:
            if e - a < 1e-3:
                continue
            tabs = sorted((t0 + k * L, t1 + k * L) for t0, t1 in self.tabs for k in (-1, 0, 1, 2)
                          if t1 + k * L > a and t0 + k * L < e) if z < self.tab_top - 1e-9 else []
            for t0, t1 in tabs:                       # not in the middle of a tab
                a = t1 if t0 <= a < t1 else a
                e = t0 if t0 < e <= t1 else e
            tabs = [t for t in tabs if t[0] > a - 1e-9 and t[1] < e + 1e-9]
            if e - a < 1e-3:
                continue
            was = any(p + 1e-6 >= 0 and any(p <= a + k * L + 1e-6 and a + k * L <= q + 1e-6 for k in (-1, 0, 1))
                      for p, q in before)
            mark = b.mark()
            try:
                b.go(*path.point(a))
                if was:
                    b.down(z0, z0)
                    begin = z0
                else:                                  # nothing is known about the material above
                    b.down(self.top)
                    begin = self.top
                way.descend(b, path, a, (tabs[0][0] if tabs else e) - a, begin, z)
                way.along(b, path, a, e, z, z0, tabs, self.tab_top)
                done.append((a, e))
            except _NoEntry:
                b.back_to(mark)
                self.lost += e - a
        return done


# ── face ──────────────────────────────────────────────────────────────────────
def _generate_face(job, op, g, tool, b, log, stepdown, progress):
    top, bottom = float(g.stock_high[2]), _face_bottom(op, g)
    if top - g.high[2] < 1e-6:
        raise CamError("There is no stock above the part: nothing to face. Set a margin at the top of the stock.")
    if top - bottom < 1e-6:
        raise CamError("The depth is zero: nothing to face.")
    d = float(tool["diameter"])
    r = d / 2.0
    across = int(round(_value(op, "angle"))) % 180 == 90       # rows along y
    low, high = g.stock_low[:2], g.stock_high[:2]
    if across:
        low, high = low[::-1], high[::-1]
    place = (lambda x, y: (y, x)) if across else (lambda x, y: (x, y))
    step = min(max(_value(op, "stepover", 0.7), 0.05), 0.95) * d
    # the first row is as wide as the others; the last one reaches a little over the edge
    first, last = low[1] + step - r, high[1] - r + min(0.5, 0.1 * d)
    if last <= first:
        rows = [(low[1] + high[1]) / 2.0] if high[1] - low[1] <= d - 0.02 else [first, last]
        rows = sorted(rows)
    else:
        n = int(math.ceil((last - first) / step - 1e-9))
        rows = [first + (last - first) * k / n for k in range(n + 1)]
    ends = (low[0] - r - 1.0, high[0] + r + 1.0)               # beside the stock: no ramp needed
    oneway = op.get("pattern") == "oneway"
    levels = _levels(top, bottom, stepdown)
    if oneway:
        # what is still to be cut must be on the right of the direction of travel (climb); the
        # rows mirrored for the other angle run the other way
        flip = across
        for i, z in enumerate(levels):
            for y in (rows if flip else rows[::-1]):
                b.check()
                b.go(*place(ends[0], y)); b.line(b.pos[0], b.pos[1], z, "plunge")
                b.line(*place(ends[1], y), z, "cut")
            progress((i + 1) / len(levels))
        return
    x = 0
    for i, z in enumerate(levels):
        b.check()
        if i == 0:
            b.go(*place(ends[0], rows[0]))
        b.line(b.pos[0], b.pos[1], z, "plunge")
        for k, y in enumerate(rows):
            if k:
                b.line(*place(ends[x], y), z, "cut")
            x = 1 - x
            b.line(*place(ends[x], y), z, "cut")
        rows = rows[::-1]
        progress((i + 1) / len(levels))


# ── cuts into the solid part ──────────────────────────────────────────────────
def _is_solid(region, bottom, g):
    """Does the part stand in the region above the height `bottom`?"""
    return bool(_patches(g.region_above(bottom + 1e-3).meet(region.offset(-0.02))))


def _to_edges(points, edges, far=None):
    """Distance of every point from the nearest edge of an outline. far: what is farther away than this is not looked
    at, inf when there is nothing nearer (much faster for points in a row beside a long outline)."""
    if far is not None:
        out = np.full(len(points), np.inf)
        low, high = np.minimum(edges[:, :2], edges[:, 2:]) - far, np.maximum(edges[:, :2], edges[:, 2:]) + far
        for k in range(0, len(points), 128):
            some = points[k:k + 128]
            near = (high >= some.min(0)).all(1) & (low <= some.max(0)).all(1)
            if near.any():
                out[k:k + 128] = _to_edges(some, edges[near])
        return out
    p, d = edges[:, :2], edges[:, 2:] - edges[:, :2]
    long, out = np.maximum((d * d).sum(1), 1e-30), np.zeros(len(points))
    step = max(1, int(2e6 // max(len(edges), 1)))
    for k in range(0, len(points), step):
        w = points[k:k + step, None] - p
        t = np.clip((w * d).sum(2) / long, 0.0, 1.0)
        out[k:k + step] = np.sqrt(((w - d * t[:, :, None]) ** 2).sum(2).min(1))
    return out


def _gap(a, b):
    """Distance of two regions that do not overlap: one end of it is always a corner."""
    return min(float(_to_edges(a.edges[:, :2], b.edges).min()), float(_to_edges(b.edges[:, :2], a.edges).min()))


def _off_part(cut, g, drawn=None):
    """(distance from the part, whether some of it is in the stock) when what a sketch cuts lies completely
    beside the part, seen from the spindle; None when it touches the part or runs around a body of it (and in a
    window of the part, which is inside of its outline). drawn: the region of the sketch itself."""
    outline, drawn = g.covered(), cut if drawn is None else drawn
    if cut.empty or outline.empty:
        return None
    least = min(REST_AREA, 0.25 * cut.area)
    around = cut.filled()
    if _patches(cut.meet(outline), least) or any(
            body.minus(around).area < max(least, 1e-3 * body.area) for body in outline.pieces(least) or [outline]):
        return None
    (x0, y0), (x1, y1) = g.stock_low[:2], g.stock_high[:2]
    stock = Region(_cross_section([np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)]))
    return _gap(drawn, outline) if drawn.meet(outline).empty else 0.0, bool(_patches(cut.meet(stock), least))


def _off_message(log, what, distance, in_stock, error=None, where=""):
    """Says that something drawn is not on the part. error: whether it is one, by default outside of the stock.
    where: the place, for messages"""
    far = f"{distance:.2f} mm away from it" if distance > 0.005 else "directly at its edge"
    place = "in the stock: only stock is cut there, nothing of the part" if in_stock else \
        "and outside of the stock: there is nothing to cut"
    log.add("error" if (not in_stock if error is None else error) else "warning", "beside",
            f"{what} completely beside the part, {far}{where}, {place}. Check whether it is in the right place: an "
            "imported file can have other coordinates than the sketch, or the sketch or the part was moved.")


def _allow(b, log, region, bottom, g, sketch, deep=None, tip=None, note=""):
    """The user's sketch and depth say that the solid part is cut in this region down to `bottom`:
    the toolpath carries it for the checks, and a warning tells it. The region has to come from the
    sketch, never from the path. deep: how deep that is in the part; tip: (centre, height of the tip
    of a drill per mm of radius); note: what else the warning says."""
    if deep is None:
        deep = _region_floor(region, g) - max(bottom, float(g.low[2]))
        if deep < 1e-3:                                    # (only a narrow strip of it is in the part)
            deep = _region_floor(region.meet(g.region_above(bottom + 1e-3)), g) - max(bottom, float(g.low[2]))
    log.add("warning", "solid", f"cuts {deep:.2f} mm deep into the solid part where the sketch '{sketch}' says so" +
            (" (through the part)" if bottom < g.low[2] + 1e-3 else "") + f", from the side {g.up}.{note}")
    item = {"region": region.polygons(), "bottom": float(bottom)}
    if tip is not None:
        item["tip"] = {"c": [float(x) for x in tip[0]], "slope": float(tip[1])}
    b.allowed.append(item)


def _keep(b, region, side, label, bottom, drawn=True):
    """What stands beside a contour or the outline of a pocket when it is cut, as a narrow strip along it:
    the check looks whether another operation takes it away. bottom: how deep the cut beside it goes;
    drawn: whether it comes from a sketch, not from the part."""
    polygons = lambda area: [[(float(x), float(y)) for x, y in p] for p in area.cs.to_polygons()]
    strip = region.minus(region.offset(-WALL_SEEN)) if side == "outside" else region.offset(WALL_SEEN).minus(region)
    if not strip.empty:
        b.keeps.append({"region": polygons(strip), "contour": polygons(region), "label": label, "side": side,
                        "bottom": float(bottom), "drawn": bool(drawn)})


def _swath(region, side, r, leave, finish):
    """What a tool of the radius r takes away along a contour, all passes together."""
    if side == "on":
        return region.offset(r).minus(region.offset(-r))
    if side == "outside":
        return region.offset(2.0 * r + leave + finish).minus(region.offset(leave))
    return region.offset(-leave).minus(region.offset(-(2.0 * r + leave + finish)))


_ENTER_DEPTH = "choose Depth and enter how deep to cut, or cut it into the part first."


# ── profile ───────────────────────────────────────────────────────────────────
class _Contour:
    """Material region of a profile with what belongs to it. sketch: name of the sketch it is from;
    own: region the user cuts into the solid part with it, None when the part must stay as it is;
    keep: what the other contours of the operation leave standing, see _beside; label: for messages."""

    def __init__(self, region, side, bottom=None, name="", sketch=None, label=""):
        self.region, self.side, self.bottom, self.name = region, side, bottom, name
        self.sketch, self.own, self.keep, self.leave = sketch, None, Region(_cross_section([])), 0.0
        self.label, self.near = label or name or "the outline", []
        self.traced, self._barriers = False, {}

    def barrier(self, g, z, size):
        """Where the centre of the tool may not go for the part above z, `size` its distance from the part.
        A sketch drawn along a wall of the part may be a little off: with .traced set, what stands not more
        than TRACED into the cut belongs to the wall."""
        if not self.traced:
            return g.region_grown(z, size)
        part = g.region_above(z)
        known = self._barriers.get((id(part), size))
        if known is None or known[0] is not part:
            known = self._barriers[id(part), size] = (part, self.others(part).offset(size))
        return known[1]

    def others(self, part):
        """The part without the wall the contour was drawn along."""
        edge = self.leave + TRACED
        return part.minus(self.region.offset(edge)) if self.side == "outside" else \
            part.meet(self.region.offset(-edge))

    def wall_past(self, part, path, size):
        """Of what stops the tool on the path of a .traced contour: (how far the wall it was drawn along stands
        past it, 0 when that does not stop it, whether anything else does). size: as for barrier()."""
        past, rest = 0.0, Region(_cross_section([]))
        for piece in self.others(part).pieces(0.0):
            far = float(_to_edges(piece.edges[:, :2], self.region.edges).max())
            if far > WALL_SEEN + self.leave:
                rest = rest.plus(piece)
            elif far > past and _blocked(path, piece.offset(size)):
                past = far
        return past, bool(_blocked(path, rest.offset(size)))


def _sketch_label(ref):
    return f"the sketch '{ref.get('name')}'" if ref.get("loop") is None else \
        f"the text of the sketch '{ref.get('name')}'" if ref["loop"] == TEXT else \
        f"contour {int(ref['loop']) + 1} of the sketch '{ref.get('name')}'"


def _beside(contours, reach, leave):
    """Contours of sketches chosen one by one are cut one by one, but the cut along one must not take
    away what the others leave standing: sets .keep and .near (the labels of those others) of every
    contour. reach: how wide a cut is. Returns the pairs of labels whose cuts run into each other
    where nothing is kept (openings drawn over each other)."""
    crossing, drawn = [], [c for c in contours if c.sketch is not None and c.side != "on" and not c.region.empty]
    boxes = [c.region.cs.bounds() for c in drawn]
    for i, contour in enumerate(drawn):
        M, (x0, y0, x1, y1) = contour.region, boxes[i]
        for k, other in enumerate(drawn):
            a0, b0, a1, b1 = boxes[k]
            far = reach + leave + 1.0
            if k == i or a0 > x1 + far or a1 < x0 - far or b0 > y1 + far or b1 < y0 - far:
                continue
            for piece in other.region.pieces():
                if contour.side == "outside":
                    keep = piece.offset(leave)
                    if not _patches(M.minus(piece)):        # a slot inside of the other piece: its wall stays
                        keep = keep.minus(piece.offset(-WALL))
                elif not _patches(piece.minus(M)):          # an opening inside of this one
                    keep = piece.offset(WALL).minus(piece.offset(-leave))
                else:                                       # openings over each other are one opening
                    if _swath(M, "inside", reach / 2.0, leave, 0.0).meet(
                            piece.offset(WALL).minus(piece)).area > REST_AREA:
                        crossing.append((contour.label, other.label))
                    continue
                contour.keep = contour.keep.plus(keep)
                if other.label not in contour.near:
                    contour.near.append(other.label)
    return crossing


def _allowance(op, key):
    return max(0.0, _value(op, key))


def _value_bottom(op, g):
    depth = _value(op, "depth", math.nan)
    if math.isnan(depth):
        raise CamError("The depth is not a number: enter it again.")
    if depth <= 0.0:
        raise CamError("The depth is zero: nothing to cut.")
    return float(g.high[2]) - depth


def _profile_contours(job, op, g, log):
    side = op.get("side", "outside")
    if side not in ("outside", "inside", "on"):
        raise CamError(f"Unknown side '{side}'.")
    out = []
    for ref in op.get("geometry") or [{"kind": "outline"}]:
        try:
            found = g.resolve(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if found["kind"] == "outline":
            out.append(_Contour(found["region"].filled(), side, float(g.low[2]) - _allowance(op, "extra")))
        elif found["kind"] == "hole":
            c, r = found["c"], found["d"] / 2.0
            region = Region.from_circles([(c[0], c[1], r)])
            bottom = found["bottom"]
            if found["through"]:
                bottom -= _allowance(op, "extra")
                if found["below"] is not None:
                    bottom = max(bottom, found["below"])
            out.append(_Contour(region, "on" if side == "on" else "inside", bottom,
                                name=f"the hole of {found['d']:.2f} mm at x {c[0]:.2f} y {c[1]:.2f}"))
        elif found["region"].empty:
            log.add("error", "geometry", f"The sketch '{ref.get('name')}' has no closed outline.")
        else:
            drawn = found["kind"] == "sketch"
            out.append(_Contour(found["region"], side, sketch=ref.get("name") if drawn else None,
                                label=_sketch_label(ref) if drawn else "the edges of the picked face"))
    return out


def _wall_foot(path, side, distance, g):
    """Highest surface of the part directly beside a wall the path runs along at `distance`,
    looking down from the edge of the wall; -inf when there is nothing."""
    n = max(24, min(2000, int(path.length / 0.5)))
    points = []
    for s in (np.arange(n) + 0.5) * path.length / n:
        (x, y), (tx, ty) = path.point(s), path.tangent(s)
        points.append((x + side * ty * distance, y - side * tx * distance))
    x, y = np.array(points).T
    heights = g.top_heights(x, y)
    heights = heights[heights < g.high[2] - 1e-3]
    return float(heights.max()) if len(heights) else -math.inf


def _solid_along(path, contour, bottom, g, r, leave):
    """Does the tool have to go through solid part along a contour, so that only the user can tell how
    deep? On the line one stretch with material on both sides is enough (nothing stops the tool there);
    beside the line it stays out of the part, and only a contour with no free place at all counts."""
    if contour.side == "on":
        solid = g.region_above(bottom + 1e-3).offset(-ON_EDGE)
        return not solid.empty and sum(e - a for a, e in _blocked(path, solid)) > ON_EDGE
    blocked = _blocked(path, contour.barrier(g, bottom + 1e-3, r + leave - SLACK))
    return sum(e - a for a, e in blocked) > 0.99 * path.length


def _loop_region(segs):
    """Region inside of a closed chain of segments."""
    points = _polygon(segs)
    return Region(_cross_section([points if _signed_area(points) > 0 else points[::-1]]))


class _TabStock:
    """Knows where a tab of a profile holds something: behind it there has to be stock that no
    path of the operation cuts away. `order`: the paths as _generate_profile has them."""

    def __init__(self, order, g, r):
        self.r = r
        self.low, self.high = [float(x) for x in g.stock_low[:2]], [float(x) for x in g.stock_high[:2]]
        self.swept = []
        for item in order:
            region = Region(_cross_section([]))
            for path in [item["path"]] + item["rough"]:
                inside = _loop_region(path.segs)
                region = region.plus(inside.offset(r).minus(inside.offset(-r)))
            self.swept.append(region)
        (x0, y0), (x1, y1) = self.low, self.high
        rest = Region(_cross_section([np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])]))
        for region in self.swept + [c.region for c in {id(i["contour"]): i["contour"] for i in order}.values()
                                    if c.side == "outside"]:
            rest = rest.minus(region)
        # narrow strips and the corners a path leaves in the stock hold nothing
        pieces = rest.offset(-0.5 * TAB_HOLD).offset(0.5 * TAB_HOLD).pieces(max(5.0, math.pi * r * r))
        self.pieces = [(piece, self._at_the_edge(piece)) for piece in pieces]

    def _at_the_edge(self, piece):
        x0, y0, x1, y1 = piece.cs.bounds()
        return x0 < self.low[0] + 0.1 or y0 < self.low[1] + 0.1 or x1 > self.high[0] - 0.1 or y1 > self.high[1] - 0.1

    def holds(self, number, item, free, width):
        """f(s): whether a tab in the middle of s holds. The stock behind it has to reach the edge
        of the stock when the path goes around the part (what is clamped is there)."""
        path, side = item["path"], item["contour"].side
        around = side != "inside" and item["outer"]
        regions = [piece for piece, edge in self.pieces if edge or not around]
        others = [region for k, region in enumerate(self.swept) if k != number]
        reach = self.r + (item["finish"] if item["rough"] else 0.0)
        ways = ((free, regions),) if side != "on" else ((free, regions), (-free, [piece for piece, _ in self.pieces]))

        def good(s):
            (x, y), (tx, ty) = path.point(s), path.tangent(s)
            for sign, solid in ways:
                place = lambda along, u: (x + tx * along - sign * ty * u, y + ty * along + sign * tx * u)
                across = (-0.45 * width, 0.0, 0.45 * width)
                behind = [place(a, reach + u) for a in across for u in (0.05, 0.5 * TAB_HOLD, TAB_HOLD - 0.05)]
                if not any(region.contains(behind).all() for region in solid):
                    return False
                bridge = [place(a, reach * f) for a in across for f in (-0.9, -0.4, 0.1, 0.6, 1.0)]
                if any(region.contains(bridge).any() for region in others):
                    return False
            return True
        return good


def _tab_places(path, count, width, d, holds=None):
    """[(s0, s1)] of the tabs of a closed path: evenly spaced, moved a little onto straight or
    gently curved stretches. Each is (width + d) long measured straight, so `width` remains.
    holds(s) tells whether a tab there reaches anything; only such places are used."""
    need = width + d
    count = min(int(count), int(path.length / (need + 1.5 * d)))
    if count < 1 or path.extent < need:
        return []
    each = path.length / count
    known = {}
    def good(s):
        if holds is None:
            return True
        key = round(s % path.length, 3)
        if key not in known:
            known[key] = holds(s)
        return known[key]
    def cost(s):
        a, c = path.tangent(s - need / 2.0), path.tangent(s + need / 2.0)
        m = path.tangent(s)
        turn = max(math.acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))) for u, v in ((a, m), (m, c), (a, c)))
        return (0.0 if turn < 1e-3 else 0.5 + turn) + (0.0 if good(s) else 100.0)
    grid = np.linspace(0.0, each, 25)[:-1]
    costs = {round(float(p), 9): sum(cost(p + k * each) for k in range(count)) for p in grid}
    phase = min(costs, key=lambda p: (round(costs[p], 6), p))
    spare = max(0.0, min(each / 6.0, (each - need - 1.5 * d) / 2.0))
    middles = []
    for k in range(count):
        nominal = phase + k * each
        moves = sorted(np.linspace(-spare, spare, 21).tolist(), key=abs)
        middles.append(nominal + min(moves, key=lambda m: (round(cost(nominal + m), 3), abs(m))))
    if not all(good(s) for s in middles):
        # not everywhere: as far from each other as the places that hold allow
        n = min(400, max(60, int(path.length / 1.0)))
        spots = [s for s in (np.arange(n) * path.length / n).tolist() if good(s)]
        middles = []
        while spots and len(middles) < count:
            def value(s):
                way = min([min((s - m) % path.length, (m - s) % path.length) for m in middles] or [0.0])
                return way - 0.2 * need * min(cost(s), 3.0)
            s = max(spots, key=value)
            middles.append(s)
            spots = [q for q in spots
                     if min((q - s) % path.length, (s - q) % path.length) >= need + 1.5 * d]
    out = []
    for s in sorted(middles):
        half = need / 2.0
        while math.dist(path.point(s - half), path.point(s + half)) < need - 1e-6 and 2.0 * half < 0.8 * each:
            half *= 1.02
        out.append((s - half, s + half))
    # distances in 0 .. length, the tab over the end keeps an end beyond it
    return [(a % path.length, a % path.length + e - a) for a, e in out]


def _tab_body(path, place, r, width, free, more):
    """Region of the material a tab keeps: across the slot, `width` wide. `more`: how much farther
    than the path itself the slot goes on its free side."""
    s = (place[0] + place[1]) / 2.0
    (x, y), (tx, ty) = path.point(s), path.tangent(s)
    corners = [(x + tx * a - free * ty * u, y + ty * a + free * tx * u)
               for a, u in ((-0.5, -r), (0.5, -r), (0.5, r + more), (-0.5, r + more)) for a in (a * width,)]
    points = np.array(corners)
    return Region(_cross_section([points if _signed_area(points) > 0 else points[::-1]]))


def _tab_place(path, place, r, width, free, more, top, height):
    """A tab for the check whether another operation cuts into it: its middle on the path, the
    directions along and across the slot, from where to where it goes there, width, top, height."""
    s = (place[0] + place[1]) / 2.0
    (x, y), (tx, ty) = path.point(s), path.tangent(s)
    return {"c": (float(x), float(y)), "along": (float(tx), float(ty)), "across": (float(-free * ty), float(free * tx)),
            "from": -float(r), "to": float(r + more), "width": float(width), "top": float(top), "height": float(height)}


def _rest_message(log, rest, d, reachable, what="rest"):
    """Warns about places the tool does not reach, with the tool that would. reachable(D): area
    that stays with the diameter D."""
    area = sum(piece.area for piece in rest)
    if area <= REST_AREA:
        return
    x0, y0, x1, y1 = max(rest, key=lambda piece: piece.area).cs.bounds()
    text = f"The tool ({d:g} mm) does not reach {area:.2f} mm² in inside corners or narrow places, the " \
           f"largest at x {(x0 + x1) / 2:.1f} y {(y0 + y1) / 2:.1f}. "
    for size in TOOL_SIZES:
        if size < d - 1e-6:
            stays = reachable(size)
            if stays <= REST_AREA:
                text += f"A tool of {size:g} mm (corner radius {size / 2:g} mm) reaches everything."
                break
            if stays <= 0.2 * area:
                text += f"A tool of {size:g} mm would leave {stays:.2f} mm²; sharp inside corners always keep " \
                        "the radius of the tool."
                break
    else:
        text += "Sharp inside corners always keep the radius of the tool."
    log.add("warning", what, text)


def _tab_message(log, item, room, found, count, r, leave):
    """Says when fewer tabs hold than were asked for. room: how many the outline has place for."""
    path = item["path"]
    if found >= count:
        return
    if room < count and found == room:
        log.add("warning", "tabs", f"An outline of {path.length:.1f} mm has room for {room} of {count} tabs only.")
        return
    around = item["contour"].side != "inside" and item["outer"]
    x, y = path.point(0.0)
    if not around:                                          # a piece that falls out of the part
        slug = _loop_region(path.segs).offset(-(r + item["finish"] + 0.05))
        if slug.area < 0.05:
            log.add("info", "tabs", "Tabs are left out inside an outline: the cut leaves nothing there to hold.")
        elif found:
            log.add("warning", "tabs", f"Only {found} of {count} tabs hold the piece inside the outline at x {x:.1f} "
                                       f"y {y:.1f}: the cut leaves too little of it at the other places.")
        else:
            log.add("warning", "tabs", f"The piece inside the outline at x {x:.1f} y {y:.1f} is too small for tabs: it "
                                       "comes loose in the last pass.")
        return
    slot = 2.0 * r + leave + (item["finish"] if item["rough"] else 0.0)
    text = f"the cut is {slot:g} mm wide and there has to be stock behind it. Make the stock at least {slot + 2.0:g} mm " \
           "larger than the part at the sides (or use a smaller tool); parts next to each other need " \
           f"{2.0 * slot + 2.0:g} mm between them."
    if found:
        log.add("warning", "tabs", f"Only {found} of {count} tabs hold the part at x {x:.1f} y {y:.1f}: {text}")
    else:
        log.add("error", "tabs", f"The tabs would hold nothing, the part at x {x:.1f} y {y:.1f} would come loose: "
                                 f"{text} If the part is held in another way, set the tabs to 0.")


def _generate_profile(job, op, g, tool, b, log, stepdown, progress):
    d = float(tool["diameter"])
    r, leave, finish = d / 2.0, _allowance(op, "stock_to_leave"), _allowance(op, "finish")
    top = operation_top(job, op, g, log)
    climb = op.get("direction", "climb") != "conventional"
    free = 1 if climb else -1
    way = _Way(tool, op, log)
    lead = _allowance(op, "lead")
    tabs = op.get("tabs") or {}
    count, width, height = int(_value(tabs, "count")), _allowance(tabs, "width"), _allowance(tabs, "height")
    contours = _profile_contours(job, op, g, log)
    if not contours:
        return
    value = _value_bottom(op, g) if op.get("bottom") == "value" else None
    for one, two in _beside(contours, d + finish, leave):
        log.add("warning", "neighbour", f"The cut inside {one} goes through the wall of {two}: the openings run into "
                                        "each other.")
    jobs = []                                   # (outer path?, path of the wall, contour, ...)
    for contour in contours:
        M, side = contour.region, contour.side
        contour.leave = leave
        if contour.sketch is not None:
            cut = M if side == "inside" else M.plus(_swath(M, side, r, leave, finish if side == "outside" else 0.0))
            off = _off_part(cut, g, M)
            if off is not None:
                _off_message(log, f"{contour.label[0].upper() + contour.label[1:]} lies", *off)
        if side == "on":
            wall, rough, finish_here = M, None, 0.0
        else:
            sign = 1.0 if side == "outside" else -1.0
            wall = M.offset(sign * (r + leave))
            if side == "inside":                # an opening exactly as wide as the tool
                tight = [piece for piece in M.offset(-(r + leave - 2 * CHORD)).pieces()
                         if piece.meet(wall).empty]
                for piece in tight:
                    wall = wall.plus(piece)
            finish_here = finish
            rough = M.offset(sign * (r + leave + finish)) if finish > 0.0 else None
            if side == "outside":
                left = lambda size, M=M: M.offset(size / 2.0).offset(-size / 2.0).minus(M)
            else:
                left = lambda size, M=M: M.minus(M.offset(-size / 2.0).offset(size / 2.0))
            rest = _patches(left(d))
            if wall.empty:
                log.add("error", "fit", f"The tool ({d:g} mm) does not fit into {contour.name or 'the outline'}.")
                continue
            _rest_message(log, rest, d, lambda size: sum(p.area for p in _patches(left(size))))
        if value is not None and contour.sketch is not None:
            swath = _swath(M, side, r, leave, finish_here).minus(contour.keep)
            # (all of the part in there that is not the wall the contour was drawn along)
            # (on the line there is none: a narrow strip counts as soon as the checks could call it a cut)
            # (a groove as wide as the tool: the film the polygons of its arcs leave there does not count, and it
            # does not stop the tool either, as it is thinner than SLACK, see barrier; with stock to leave, which
            # the barrier keeps on every wall, it would)
            film = 0.8 * SLACK if leave <= 0.0 else 0.0
            solid = _is_solid(swath, value, g) or not g.region_above(value + 1e-3).meet(
                swath.offset(-TRACED)).empty if side == "on" else \
                not contour.others(g.region_above(value + 1e-3)).meet(swath.offset(-film)).empty
            contour.own = swath if solid else None
        # the material is on the right for climb: outlines run clockwise when it is inside of them
        turn_round = (side != "inside") == climb
        def oriented(region):
            return [(_signed_area(_polygon(segs, 0.05)) > 0, _Path(_reversed(segs) if turn_round else segs, True))
                    for segs in region.loops]
        for outer, path in oriented(wall):
            if path.length > 0.01:
                jobs.append({"outer": outer == (side != "inside"), "path": path, "contour": contour,
                             "wall": wall, "rough": [], "finish": finish_here})
        if rough is not None and not rough.empty:
            mine = [j for j in jobs if j["contour"] is contour]
            for _, path in oriented(rough):
                if path.length > 0.01:
                    middle = path.point(path.length / 2.0)
                    min(mine, key=lambda j: j["path"].nearest(middle)[0])["rough"].append(path)
    if not jobs:
        if not log.items:
            log.add("error", "fit", f"The tool ({d:g} mm) does not fit anywhere along the outline.")
        return
    # what is inside first: the last cut sets the part free
    order, here = [], (float(g.stock_low[0]), float(g.stock_low[1]))
    for outer in (False, True):
        group = [j for j in jobs if j["outer"] == outer]
        while group:
            best = min(group, key=lambda j: j["path"].nearest(here)[0])
            group.remove(best); order.append(best)
            here = best["path"].point(0.0)
    lost = lost_entry = lost_near = 0.0
    past, other_places = {}, False              # sketches a little inside of their wall, see _Contour.wall_past
    near, missed, kept = [], [], []             # contours in each other's way, those not cut at all for it
    done, limits, stock, told = 0, {}, None, []
    for number, item in enumerate(order):
        b.check()
        path, contour, side = item["path"], item["contour"], item["contour"].side
        bottom = value if value is not None else contour.bottom
        if bottom is None:
            foot = _wall_foot(path, free, (0.0 if side == "on" else r + leave) - 0.05, g) if side != "on" else -math.inf
            bottom = float(g.low[2]) - _allowance(op, "extra") if foot < g.low[2] else foot
            if foot >= g.low[2]:
                log.add("info", "foot", f"The outline ends on a face of the part {g.high[2] - foot:.3f} mm below "
                                        "its top: cut down to there.")
        if bottom > top - 1e-6:
            log.add("error", "depth", "The bottom of the cut is not below the top of the material: nothing to cut.")
            continue
        levels, grow = _levels(top, bottom, stepdown), r + leave - SLACK
        if contour.sketch is not None and side != "on" and contour.own is None and not contour.traced:
            contour.traced = any(_blocked(p, g.region_grown(levels[-1] + 1e-3, grow)) for p in [path] + item["rough"])
        if value is None and (contour.sketch is not None or side == "on") and \
                _solid_along(path, contour, bottom, g, r, leave):
            where = f"the sketch '{contour.sketch}'" if contour.sketch is not None else contour.label
            log.add("error", "depth", f"The part is solid along {where}: {_ENTER_DEPTH}")
            continue
        places, tab_top = [], bottom
        if count <= 0 and side != "inside" and bottom < g.stock_low[2] + 0.05:
            log.add("warning", "loose", "This cut sets the part free and there are no tabs: the part must be held in "
                                        "another way (tape, screws), or it comes loose in the last pass, jams and can "
                                        "be thrown out. Put this operation last: whatever is cut after it, a chamfer "
                                        "or an engraving as well, works on a loose part.")
        if count > 0:
            if bottom > g.low[2] + 1e-3:
                log.add("info", "tabs", "Tabs are left out where the cut does not go through the part.")
            else:
                tab_top = min(top, max(bottom, float(g.stock_low[2])) + height)
                stock = stock or _TabStock(order, g, r)
                room = _tab_stretches(path.length, _tab_places(path, count, width, d), 0.5 * d)
                places = _tab_stretches(path.length, _tab_places(path, count, width, d, stock.holds(
                    number, item, free, width)), 0.5 * d)
                _tab_message(log, item, len(room), len(places), count, r, leave)
        others = contour.keep.offset(r - SLACK)
        def stop_at(path):
            beside = _blocked(path, others)
            if side == "on" or contour.own is not None:      # (all of it is what the user wants cut)
                return [beside for _ in levels]
            out, before = [], None
            for z in levels:
                region = contour.barrier(g, z + 1e-3, grow)
                if region is not before:             # (the part is mostly the same at all levels)
                    found, before = _merge(_blocked(path, region) + beside), region
                out.append(found)
            return out
        if side == "on" and contour.own is None and _blocked(path, g.region_grown(levels[-1] + 1e-3, r - SLACK)):
            log.add("warning", "on", "The tool centre runs on the outline: it cuts into the part by up to its radius.")
            if contour.sketch is None or value is None:
                b.lines.append({"region": [[(float(x), float(y)) for x, y in p] for p in
                                           _swath(contour.region, side, r, 0.0, 0.0).cs.to_polygons()],
                                "bottom": float(bottom)})
        keep_out = None
        if contour.own is not None:                # the arcs to the wall stay in the cut as well
            keep_out = g.region_above(levels[-1] + 1e-3).minus(contour.own).offset(r - SLACK)
        elif side != "on":
            keep_out = contour.barrier(g, levels[-1] + 1e-3, grow)
        if keep_out is not None:
            keep_out = keep_out.plus(others)
        wall = item["wall"]
        if id(wall) not in limits:
            limits[id(wall)] = wall.offset(2 * CHORD if side == "inside" else -2 * CHORD)
        limit = limits[id(wall)]
        def allowed(points):
            if side == "on" or keep_out.contains(points).any():
                return False
            inside = limit.contains(points)
            return bool(inside.all()) if side == "inside" else not inside.any()
        loops = []
        bodies = [_tab_body(path, place, r, width, free, item["finish"]).offset(r) for place in places] \
            if item["rough"] else []
        for rough in item["rough"]:
            # (what stays is the same body of material for both passes: found on the path itself, so
            # tabs that come together in a corner of the shorter path are one)
            own = [stretch for body in bodies for stretch in _blocked(rough, body)]
            loops.append(_Loop(way, rough, free, levels, top, stop_at(rough), own, tab_top))
        mark = b.mark()
        try:
            for loop in loops:
                loop.run(b)
                progress((number + 0.5) / len(order))
            slot = [piece for loop in loops for piece in loop.deep_parts()]
            last = _Loop(way, path, free, levels, top, stop_at(path), places, tab_top,
                         0.0 if side == "on" else lead, allowed, _Reach(_ribbon(slot, 0.02)) if slot else None,
                         item["finish"])
            last.run(b)
            progress((number + 1) / len(order))
        except _NoEntry:
            b.back_to(mark)
            log.add("error", "entry", "There is no room to ramp into an outline and the tool does not cut in its "
                                      f"centre: the outline near x {path.point(0)[0]:.1f} "
                                      f"y {path.point(0)[1]:.1f} is left out.")
            continue
        beside = sum(e - a for a, e in _blocked(path, others))
        stopped = sum(e - a for a, e in _merge([p for level in last.blocked for p in level])) - beside
        if stopped > 0.05:
            far, other = 0.0, True
            if contour.traced:
                far, other = contour.wall_past(g.region_above(levels[-1] + 1e-3), path, grow)
            other_places |= other or not far
            if far:
                past[contour.sketch] = max(far, past.get(contour.sketch, 0.0))
        lost = max(lost, stopped)
        lost_entry = max(lost_entry, last.lost)
        if beside > 0.05:
            lost_near += beside
            near += [label for label in [contour.label] + contour.near if label not in near]
            if not last.cut_any and contour.label not in missed:
                missed.append(contour.label)
        done += last.cut_any
        if last.cut_any and side != "on" and contour not in kept:
            kept.append(contour)
            _keep(b, contour.region, side, contour.label, bottom, contour.sketch is not None)
        if last.cut_any:
            b.tabs += [_tab_place(path, place, r, width, free, item["finish"] if item["rough"] else 0.0, tab_top, height)
                       for place in places]
            if contour.own is not None and contour not in told:
                told.append(contour)
                _allow(b, log, contour.own, bottom, g, contour.sketch)
    if lost_near > 0.05:
        what = f"{lost_near:.1f} mm of the outlines are left out" if not missed else \
            f"{' and '.join(missed)} cannot be cut" if len(missed) < 4 else f"{len(missed)} contours cannot be cut"
        names = ", ".join(near[:4]) + (f" and {len(near) - 4} more" if len(near) > 4 else "")
        log.add("error" if missed else "warning", "neighbour",
                f"{what}: the cut along one contour would go into what another one leaves standing ({names}). The tool "
                f"cuts {d + leave:g} mm wide there. Take a smaller tool, or draw the contours farther apart.")
    if lost > 0.05:
        why = ["other places of the part are in the way of the tool."] if other_places else []
        why += [f"the sketch '{sketch}' runs up to {far:.2f} mm inside the wall of the part it was drawn along, and "
                f"the tool stops where the wall stands more than about {leave + TRACED:.2f} mm past it. Move the "
                "sketch onto the wall, or choose Depth and enter how deep to cut." for sketch, far in past.items()]
        text = f"{lost:.1f} mm of the outline are left out: {' Also, '.join(why)}"
        log.add("warning" if done else "error", "blocked", text)
    if lost_entry > 0.05:
        log.add("warning", "entry", f"{lost_entry:.1f} mm of the outline are left out: pieces too short to ramp "
                                    "in with a tool that does not cut in its centre.")
    if not done and not any(item[0] == "error" for item in log.items):
        log.add("error", "empty", "Nothing of the outline can be cut.")


def _ribbon(chains, width):
    """Region of the points closer than about `width` to chains of segments."""
    quads = []
    for segs in chains:
        P = np.array([p for seg in segs for p in _sample(seg, 0.005)] + [segs[-1]["b"]])
        d = np.diff(P, axis=0)
        length = np.hypot(*d.T)
        keep = length > 1e-6
        a, e, t = P[:-1][keep], P[1:][keep], d[keep] / length[keep][:, None] * width
        n = np.column_stack((-t[:, 1], t[:, 0]))
        quads.extend(np.stack((a - t / 2 - n, e + t / 2 - n, e + t / 2 + n, a - t / 2 + n), axis=1))
    return Region(_cross_section(quads))


# ── pocket ────────────────────────────────────────────────────────────────────
class _Stroke:
    """One path of a pocket with where the tool may begin."""

    def __init__(self, path):
        self.path = path

    def starts(self, p):
        """[(distance, s)] places to begin, nearest first."""
        path = self.path
        found = [path.nearest(p)]
        if path.closed:
            more = [s for start, length in zip(path.starts, path.lens) for s in (start, start + length / 2.0)]
            step = max(1, len(more) // 40)
            found += sorted((math.dist(p, path.point(s)), s) for s in more[::step])[:16]
        else:
            found = sorted([(math.dist(p, path.point(0.0)), 0.0), (math.dist(p, path.point(path.length)), path.length)])
        return found


class _PocketArea:
    """One connected place of the tool centre: how it is cleared (the same at every level)."""

    def __init__(self, area, step, d, climb, entry, rows):
        self.area = area
        self.reach = _Reach(area)
        self.climb = climb
        self.helix = None
        self.strokes = []
        if rows:
            self._rows(step)
        else:
            self._rings(step, d / 2.0)
        if entry == "helix":
            self._find_helix(d)

    def _path(self, segs):
        return _Path(segs if self.climb else _reversed(segs), True)

    def _rings(self, step, r):
        """Offsets of the outline, the innermost first, neighbours after each other."""
        rings = [[(self.area, None)]]
        while len(rings) < 5000:
            inner = self.area.offset(-step * len(rings))
            pieces = inner.pieces()
            if not pieces:
                break
            level = []
            for piece in pieces:
                p = piece.edges[:1, :2]
                parent = next((k for k, (above, _) in enumerate(rings[-1]) if above.contains(p)[0]), 0)
                level.append((piece, parent))
            rings.append(level)
        self.deepest = max((piece for piece, _ in rings[-1]), key=lambda piece: piece.area)
        self.margin = step * (len(rings) - 1)

        def collect(k, index):
            piece, _ = rings[k][index]
            children = [i for i, (_, parent) in enumerate(rings[k + 1]) if parent == index] \
                if k + 1 < len(rings) else []
            for i in children:
                collect(k + 1, i)
            if step > r * 0.999:                 # a wide step leaves something between the rings
                gap = piece.offset(-r)
                for i in children:
                    gap = gap.minus(rings[k + 1][i][0].offset(r))
                for patch in gap.pieces(1e-3):
                    self.strokes += [_Stroke(self._path(segs)) for segs in patch.loops]
            self.strokes += [_Stroke(path) for path in (self._path(segs) for segs in piece.loops)
                             if path.length > 1e-3]
        # (recursion is as deep as there are rings: walk down iteratively for huge pockets)
        if len(rings) > 400:
            for level in reversed(rings):
                for piece, _ in level:
                    self.strokes += [_Stroke(path) for path in (self._path(segs) for segs in piece.loops)
                                     if path.length > 1e-3]
        else:
            collect(0, 0)

    def _rows(self, step):
        """Parallel rows along the longer side, then once around the outline."""
        x0, y0, x1, y1 = self.area.cs.bounds()
        turned = y1 - y0 > x1 - x0
        edges = self.area.edges
        if turned:
            edges = edges[:, [1, 0, 3, 2]]
            x0, y0, x1, y1 = y0, x0, y1, x1
        n = max(1, int(math.ceil((y1 - y0) / step - 1e-9)))
        rows = []
        for k in range(1, n):
            y = y0 + (y1 - y0) * k / n + 1.7e-6              # (not through the corners)
            hit = (edges[:, 1] > y) != (edges[:, 3] > y)
            e = edges[hit]
            x = np.sort(e[:, 0] + (y - e[:, 1]) * (e[:, 2] - e[:, 0]) / (e[:, 3] - e[:, 1]))
            rows.append([(a, c, y) for a, c in zip(x[0::2].tolist(), x[1::2].tolist()) if c - a > 1e-3])
        place = (lambda x, y: (float(y), float(x))) if turned else (lambda x, y: (float(x), float(y)))
        here = None
        left = [(k, *row) for k, level in enumerate(rows) for row in level]
        while left:
            if here is None:
                best = left[0]
            else:                                              # the next row beside this one, else the nearest
                near = [row for row in left if abs(row[0] - here[0]) == 1] or left
                best = min(near, key=lambda row: min(math.dist(here[1:], (row[1], row[3])),
                                                     math.dist(here[1:], (row[2], row[3]))))
            left.remove(best)
            k, a, c, y = best
            if here is not None and math.dist(here[1:], (c, y)) < math.dist(here[1:], (a, y)):
                a, c = c, a
            self.strokes.append(_Stroke(_Path([{"kind": "line", "a": place(a, y), "b": place(c, y)}], False)))
            here = (k, c, y)
        self.strokes += [_Stroke(path) for path in self.area_paths()]
        self.deepest, self.margin = self.area, 0.0

    def area_paths(self):
        return [path for path in (self._path(segs) for segs in self.area.loops) if path.length > 1e-3]

    def _find_helix(self, d):
        """Room for a helix of 0.25 .. 0.45 d: narrower leaves no core, wider would."""
        low, high, inner = 0.0, 0.5 * d, self.deepest
        if self.margin < 0.45 * d:
            for _ in range(12):
                middle = (low + high) / 2.0
                shrunk = self.deepest.offset(-middle)
                if shrunk.empty:
                    high = middle
                else:
                    low, inner = middle, shrunk
        room = self.margin + low
        if room < 0.25 * d:
            return
        x0, y0, x1, y1 = inner.cs.bounds()
        centre = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        if not inner.contains([centre])[0]:
            points = inner.edges[:, :2]
            centre = tuple(points[int(np.argmin(np.hypot(*(points - centre).T)))].tolist())
        for r in (min(0.45 * d, room), 0.25 * d):
            circle = _Path([_arc(centre, r, 0.0, math.tau if self.climb else -math.tau)], True)
            circle.segs[0]["b"] = circle.segs[0]["a"]
            if self.reach.points(_polygon(circle.segs, 0.005)):
                self.helix = circle
                return

    def clear(self, b, way, z0, z, known):
        """All strokes at the height z; z0 is the height it is cut down to."""
        if self.helix is not None:
            start = self.helix.point(0.0)
            if b.pos is not None and abs(b.pos[2] - z0) < 1e-9 and self.reach.straight(b.pos[:2], start):
                b.line(*start, z0, "cut")
            else:
                b.go(*start); b.down(z0, known)
            b.follow(self.helix.cut(0.0, max((z0 - z) / way.slope, 1e-3)), z0, z, "ramp")
            s = max((z0 - z) / way.slope, 1e-3)
            b.follow(self.helix.cut(s, s + self.helix.length), z, z, "cut")
        late, last = [], self.helix             # (last: path that has just been cut at this height)
        small = 0.5 * way.d

        def cut(stroke, s):
            nonlocal last
            path = stroke.path
            if path.closed:
                b.follow(path.cut(s, s + path.length), z, z, "cut")
            else:
                b.follow(path.segs if s <= 0.0 else _reversed(path.segs), z, z, "cut")
            last = path

        def reach(stroke):
            """Goes to the stroke through what is cut, or straight on; None when that is not possible."""
            if last is None:
                return None
            at, path = b.pos[:2], stroke.path
            found = stroke.starts(at)
            for _, s in found:
                if self.reach.straight(at, path.point(s)):
                    b.line(*path.point(s), z, "cut")
                    return s
            # back along the path that was cut last to where the new one is near
            places = sorted((*last.nearest(path.point(s)), s) for _, s in found)
            now = last.nearest(at)[1]
            for _, leave, s in places:
                if self.reach.straight(last.point(leave), path.point(s)):
                    ahead = leave - now
                    if last.closed:
                        ahead = (ahead + last.length / 2.0) % last.length - last.length / 2.0
                    if ahead > 1e-6:
                        b.follow(last.cut(now, now + ahead), z, z, "cut")
                    elif ahead < -1e-6:
                        b.follow(_reversed(last.cut(now + ahead, now)), z, z, "cut")
                    b.line(*path.point(s), z, "cut")
                    return s
            return None

        def enter(stroke):
            """Into the full material at the stroke."""
            path = stroke.path
            at = b.pos[:2] if b.pos is not None else path.point(0.0)
            s = stroke.starts(at)[0][1]
            if b.pos is not None and abs(b.pos[2] - z0) < 1e-9 and self.reach.straight(at, path.point(s)):
                b.line(*path.point(s), z0, "cut")                  # from where the level above ended
            else:
                b.go(*path.point(s)); b.down(z0, known)
            if path.closed:
                return way.spiral(b, path, s, z0, z)
            way.descend(b, path if s <= 0.0 else _Path(_reversed(path.segs), False), 0.0, path.length, z0, z)
            return s

        for stroke in self.strokes:
            b.check()
            s = reach(stroke)
            if s is None:
                if stroke.path.extent < small:                     # too small to go in: later from the side
                    late.append(stroke)
                    continue
                s = enter(stroke)
            cut(stroke, s)
            for other in list(late):
                s = reach(other)
                if s is not None:
                    late.remove(other); cut(other, s)
        for stroke in late:
            s = reach(stroke)
            cut(stroke, enter(stroke) if s is None else s)


class _WallPass:
    """The finishing pass of a pocket along its walls: closed, or a piece between open sides."""

    def __init__(self, path, area_reach, cleared, beside, lead, side):
        self.path, self.reach, self.cleared, self.lead = path, area_reach, cleared, None
        starts = _start_points(path, (), 0.0) if path.closed else [0.0]
        if path.closed and lead > 0.0:
            for size in (1.0, 0.5, 0.25):
                for s in starts:
                    a, c = path.tangent(s, True), path.tangent(s)
                    if a[0] * c[0] + a[1] * c[1] < 0.9998:
                        continue
                    arcs = _Lead(path, s, side, lead * size, beside)
                    if area_reach.points(arcs.points()) and cleared.points([arcs.first, arcs.last]):
                        self.lead, self.s0 = arcs, s
                        self.first, self.last = arcs.first, arcs.last
                        return
        self.first = self.last = None
        for s in starts:                       # straight to the wall from the cleared side
            p, n = path.point(s), _left(path.tangent(s))
            q = (p[0] + side * beside * n[0], p[1] + side * beside * n[1])
            if cleared.straight(q, q):
                self.s0, self.first = s, q
                break
        else:
            self.s0 = starts[0]
        if path.closed:
            self.last = self.first
        else:
            p, n = path.point(path.length), _left(path.tangent(path.length))
            q = (p[0] + side * beside * n[0], p[1] + side * beside * n[1])
            self.last = q if cleared.straight(q, q) else None

    def run(self, b, way, z0, z, known):
        path, first = self.path, self.first
        if first is None:                      # not cleared here: like any other path
            b.go(*path.point(self.s0)); b.down(z0, known)
            s = way.spiral(b, path, self.s0, z0, z) if path.closed else self.s0
            if not path.closed:
                way.descend(b, path, 0.0, path.length, z0, z)
            b.follow(path.cut(s, s + path.length), z, z, "cut")
            return
        if b.pos is not None and abs(b.pos[2] - z) < 1e-9 and self.reach.straight(b.pos[:2], first):
            b.line(*first, z, "cut")
        else:
            b.go(*first); b.down(z, z)
        if self.lead:
            b.follow([self.lead.into], z, z, "lead")
        else:
            b.line(*path.point(self.s0), z, "lead")
        b.follow(path.cut(self.s0, self.s0 + path.length), z, z, "cut")
        if self.lead:
            b.follow([self.lead.out], z, z, "lead")
        elif self.last is not None:
            b.line(*self.last, z, "lead")


def _region_floor(region, g):
    """Highest surface of the part seen inside a region; -inf when the region is open."""
    inner = region.offset(-0.05)
    if inner.empty:
        inner = region
    least = min(1e-3, 0.25 * inner.area)        # (a very small piece has a height as well)
    covered = lambda z: g.region_above(z).meet(inner).area > least
    low, high = float(g.low[2]) - 1.0, float(g.high[2]) + 1.0
    if not covered(low):
        return -math.inf
    for z, _ in g.level_regions():              # nearly always a flat face
        if covered(z - 1e-3) and not covered(z + 1e-3):
            return z
    while high - low > 1e-4:
        middle = (low + high) / 2.0
        if covered(middle):
            low = middle
        else:
            high = middle
    return high


class _PocketPlan:
    """What a pocket reference asks for: `floor` region to clear, `open`: that region with its
    islands filled (a floor of the part, whose walls come from the part; else None), `bottom`, and
    `sketch`: name of the sketch when it is cut to a depth of the user, also into the solid part;
    `drawn`: whether the region is that of a sketch."""

    sketch, drawn = None, False


def _pocket_plans(job, op, g, log):
    out = []
    extra = _allowance(op, "extra")
    value = _value_bottom(op, g) if op.get("bottom") == "value" else None
    if not op.get("geometry"):
        raise CamError("Nothing is picked: pick the floor of a pocket, a hole or a sketch.")
    faces = {}
    for ref in op["geometry"]:
        try:
            found = g.resolve(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if found["kind"] == "face":
            if not found["up"]:
                log.add("error", "geometry", "A picked face looks away from the spindle: pick the floor of the pocket.")
                continue
            faces.setdefault(round(found["z"], 4), []).append(found)    # one floor of several faces
            continue
        plan = _PocketPlan()
        if found["kind"] == "outline":
            log.add("error", "geometry", "The outline of the part is no pocket: pick a floor, a hole or a sketch.")
            continue
        if found["kind"] == "hole":
            c, radius = found["c"], found["d"] / 2.0
            region = Region.from_circles([(c[0], c[1], radius)])
            bottom = found["bottom"]
            if found["through"]:
                bottom -= extra
                if found["below"] is not None:
                    bottom = max(bottom, found["below"])
            plan.name = f"the hole of {found['d']:.2f} mm at x {c[0]:.2f} y {c[1]:.2f}"
        else:
            region = found["region"]
            plan.name, plan.drawn = _sketch_label(ref), True
            plan.sketch = ref.get("name") if value is not None else None
            if region.empty:
                log.add("error", "geometry", f"The sketch '{ref.get('name')}' has no closed outline.")
                continue
            bottom = value
            if value is None:
                bottom = _region_floor(region, g)
                if bottom > g.high[2] - 1e-3:
                    log.add("error", "depth", f"The part is solid inside {plan.name}, there is no floor to go down to: "
                                              f"{_ENTER_DEPTH}")
                    continue
                bottom = float(g.low[2]) - extra if bottom < g.low[2] else bottom
        plan.bottom = bottom if value is None else value
        if found["kind"] == "hole" and value is not None:
            plan.bottom = max(value, bottom)
        plan.floor, plan.open = region, None
        out.append(plan)
    for z, found in faces.items():
        plan = _PocketPlan()
        depth = g.high[2] - z
        plan.name = f"the pocket {depth:.3f} mm below the top of the part" if depth > 1e-3 else \
            "the picked face, the top of the part"
        region = found[0]["region"]
        for other in found[1:]:
            region = region.plus(other["region"])
        plan.bottom = z = found[0]["z"]
        if value is not None:
            if value < z - 1e-6:
                log.add("warning", "depth", f"The depth goes below the floor of {plan.name}: it is cut to the floor.")
            plan.bottom = max(z, value)
        plan.floor = region
        plan.open = region.filled()
        out.append(plan)
    return out


def _generate_pocket(job, op, g, tool, b, log, stepdown, progress):
    d = float(tool["diameter"])
    r, leave, finish = d / 2.0, _allowance(op, "stock_to_leave"), _allowance(op, "finish")
    top = operation_top(job, op, g, log)
    climb = op.get("direction", "climb") != "conventional"
    side = 1 if climb else -1
    way = _Way(tool, op, log)
    entry = "plunge" if way.plunge else "ramp" if op.get("entry") in ("ramp", "plunge") else "helix"
    step = min(max(_value(op, "stepover", 0.45), 0.02), 0.95) * d
    rows = op.get("pattern") == "zigzag"
    lead = _value(op, "lead", 0.25 * d)
    plans = _pocket_plans(job, op, g, log)
    here, done = None, 0
    for number, plan in enumerate(plans):
        b.check()
        off = _off_part(plan.floor, g) if plan.drawn else None
        if off is not None:
            _off_message(log, f"{plan.name[0].upper() + plan.name[1:]} lies", *off)
        bottom = plan.bottom + _allowance(op, "floor_allowance")
        if bottom > top - 1e-6:
            log.add("error", "depth", f"Nothing to cut: {plan.name}, is not below the top of the material. Pick the "
                                      "floor of a pocket, or check where the operation starts.")
            continue
        # everything of the part above the floor, whatever was picked
        part, own, before = g.region_above(plan.bottom + 1e-3), None, done
        if plan.open is not None:
            floor = plan.open.minus(part)
            reach_out = floor.offset(r)            # open sides are cut over the edge
            def centres(allowance, part=part, reach_out=reach_out):
                return reach_out.minus(part.offset(r + allowance))
        else:
            floor = plan.floor
            solid = _is_solid(floor, plan.bottom, g)
            if solid and plan.sketch is not None:      # the user wants it cut there: the outline is the wall
                own = floor.offset(-leave)
                def centres(allowance, floor=plan.floor):
                    return floor.offset(-(r + allowance))
            elif solid:
                log.add("warning", "blocked", f"Places of the part stand inside {plan.name} above its bottom: they "
                                              "are left standing.")
                floor = floor.minus(part)
                def centres(allowance, floor=plan.floor, part=part):
                    return floor.offset(-(r + allowance)).minus(part.offset(r + allowance))
            else:
                # the outline is the wall; the part may come closer only by what its mesh is off
                def centres(allowance, floor=plan.floor, part=part):
                    inside = floor.offset(-(r + allowance))
                    near = part.offset(r + allowance - SLACK)
                    return inside if inside.meet(near).area < 1e-9 else inside.minus(near)
        wall = centres(leave)
        # a slot exactly as wide as the tool has no area for its centre: allow a few microns there
        for piece in centres(leave - 2 * CHORD).pieces(1e-5):
            if piece.meet(wall).empty:
                wall = wall.plus(piece)
        reachable = wall.offset(r)
        target = plan.floor.minus(part.offset(leave)) if plan.open is not None else floor.offset(-leave)
        rest = _patches(target.minus(reachable))
        if plan.open is not None:                 # (floor under an overhang)
            hidden = _patches(plan.floor.meet(part))
            if hidden:
                log.add("warning", "rest", f"{sum(p.area for p in hidden):.2f} mm² of the floor of {plan.name} lie "
                                           "under other places of the part and cannot be reached from above.")
        wall_pieces = [piece for piece in wall.pieces(1e-5) if piece.offset(r).meet(target).area > REST_AREA]
        if not wall_pieces:
            log.add("error", "fit", f"The tool ({d:g} mm) does not fit into {plan.name}.")
            continue
        _rest_message(log, rest, d, lambda size: sum(p.area for p in _patches(
            target.minus(centres(leave + (size - d) / 2.0).offset(size / 2.0)))) if plan.open is None else
            sum(p.area for p in _patches(target.minus(
                target.offset(size / 2.0).minus(part.offset(size / 2.0 + leave)).offset(size / 2.0)))))
        rough = centres(leave + finish) if finish > 0.0 else wall
        levels = _levels(top, bottom, stepdown)
        while wall_pieces:                         # the nearest first
            b.check()
            if here is None:
                piece = wall_pieces.pop(0)
            else:
                k = min(range(len(wall_pieces)), key=lambda k: float(np.hypot(
                    *(wall_pieces[k].edges[:, :2] - here).T).min()))
                piece = wall_pieces.pop(k)
            inner = rough.meet(piece).pieces(1e-4) if finish > 0.0 else []
            areas = [_PocketArea(a, step, d, climb, entry, rows) for a in (inner or [piece])]
            walls = []
            if inner:
                walls = _pocket_walls(piece, inner, finish, lead, side, climb,
                                      None if plan.open is None else reach_out)
            mark, z0 = b.mark(), top
            try:
                for i, z in enumerate(levels):
                    known = z0 if i else None
                    for area in areas:
                        area.clear(b, way, z0, z, known)
                    for wall_pass in walls:
                        wall_pass.run(b, way, z0, z, known)
                    z0 = z
                    progress((number + (i + 1) / len(levels) * 0.9) / len(plans))
                done += 1
                here = b.pos[:2]
            except _NoEntry:
                b.back_to(mark)
                x0, y0, x1, y1 = piece.cs.bounds()
                log.add("error", "entry", "There is no room for a helix or a ramp and the tool does not cut in its "
                                          f"centre: the place at x {(x0 + x1) / 2:.1f} "
                                          f"y {(y0 + y1) / 2:.1f} is left out.")
        if own is not None and done > before:
            _allow(b, log, own, bottom, g, plan.sketch)
        if plan.drawn and done > before:
            _keep(b, plan.floor, "inside", plan.name, bottom)
    if not done and not any(item[0] == "error" for item in log.items):
        log.add("error", "empty", "Nothing can be cut.")


def _pocket_walls(piece, inner, finish, lead, side, climb, reach_out):
    """The finishing passes of one place: its outline without the open sides."""
    cleared = inner[0]
    for area in inner[1:]:
        cleared = cleared.plus(area)
    reach, cleared = _Reach(piece), _Reach(cleared.offset(0.01))
    paths = [_Path(segs if climb else _reversed(segs), True) for segs in piece.loops]
    paths = [path for path in paths if path.length > 1e-3]
    out = []
    if reach_out is not None:
        # on an open side the outline of the piece is that of the widened floor: no wall there
        walls = reach_out.offset(-2.5 * CHORD)
        for path in paths:
            keep = _blocked(path, walls)
            if not keep:
                continue
            if len(keep) == 1 and keep[0][1] - keep[0][0] > path.length - 1e-3:
                out.append(path)
                continue
            if keep[0][0] < 1e-6 and keep[-1][1] > path.length - 1e-6:         # over the seam
                first = keep.pop(0)
                keep[-1] = [keep[-1][0], first[1] + path.length]
            out += [_Path(path.cut(a, e), False) for a, e in keep if e - a > 0.01]
    else:
        out = paths
    return [_WallPass(path, reach, cleared, finish, lead, side) for path in out]


# ── drill ─────────────────────────────────────────────────────────────────────
def _tip_length(tool):
    if tool.get("kind") != "drill":
        return 0.0
    angle = min(max(_value(tool, "tip_angle", 118.0), 30.0), 180.0)
    return 0.5 * float(tool["diameter"]) / math.tan(math.radians(angle) / 2.0) if angle < 179.9 else 0.0


def _drill_targets(job, op, g, tool, log, b):
    """[(x, y, z of the tip)]"""
    d, tip, over = float(tool["diameter"]), _tip_length(tool), max(0.0, _value(op, "breakthrough", 0.5))
    depth = _value_bottom(op, g) if op.get("bottom") == "value" else None
    out, wrong, deeper, less = [], {}, [], []

    def hole(found):
        c = found["c"]
        if abs(found["d"] - d) > HOLE_TOL:
            wrong.setdefault(round(found["d"], 2), []).append(c)
        if found["through"]:
            z = found["bottom"] - over - tip
            if found["below"] is not None:             # another face further down
                z = max(z, found["below"])
        else:
            # the tip stays above the floor of the hole, its edge above the cone of the floor
            floor = found["tip"] if found["tip"] is not None else found["bottom"]
            z = max(floor, floor + (found["bottom"] - floor) * min(1.0, d / found["d"]) - tip)
        if depth is not None and abs(z - depth) > HOLE_TOL:      # the part tells the depth, not the entered value
            (deeper if z < depth else less).append((c[0], c[1], z))
        out.append((c[0], c[1], z))

    if not op.get("geometry"):
        raise CamError("No holes are picked: pick holes, or a sketch with circles or points.")
    for ref in op["geometry"]:
        try:
            found = g.resolve(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if found["kind"] == "hole":
            hole(found)
            continue
        if found["kind"] != "sketch":
            log.add("error", "geometry", "Only holes and sketches can be drilled: a picked face or outline is skipped.")
            continue
        solid, off, on, opened = [], [], 0, {}
        name = f"the sketch '{ref.get('name')}'"
        spots = [(circle["c"], circle["d"]) for circle in found["circles"]] + [(p, None) for p in found["points"]]
        if not spots:
            log.add("error", "geometry", f"The sketch '{ref.get('name')}' has no circles or points.")
        for c, size in spots:
            near, note = [h for h in g.holes() if math.dist(h["c"], c) < 0.05], ""
            if near:
                wide = d if size is None else size           # (a point: as wide as the drill makes it)
                near.sort(key=lambda h: abs(h["d"] - wide))
                # wider than the hole of the part, with a depth: it is to be drilled open
                if depth is not None and min(wide, d) > near[0]["d"] + HOLE_TOL:
                    if near[0]["bottom"] < depth - HOLE_TOL:
                        note = f" The hole of {near[0]['d']:.4g} mm that is there goes deeper: it is opened only down " \
                               "to the entered depth."
                    near = []
            if near:
                on += 1
                hole(near[0])
                continue
            x, y = float(c[0]), float(c[1])
            beside = None if g.covered().contains([(x, y)])[0] else _off_part(Region.from_circles([(x, y, d / 2.0)]), g)
            if beside is None:
                on += 1
            else:
                off.append((*beside, x, y))
            ring = np.linspace(0.0, math.tau, 24, endpoint=False)
            under = g.top_heights(np.r_[x, x + d / 2.0 * np.cos(ring)], np.r_[y, y + d / 2.0 * np.sin(ring)])
            if size is not None and abs(size - d) > HOLE_TOL:
                wrong.setdefault(round(size, 2), []).append(c)
            if depth is not None:
                if (under > depth + 1e-3).any():
                    solid.append((x, y, float(under.max()) - max(depth, float(g.low[2]))))
                    opened[note] = opened.get(note, 0) + 1
                else:
                    post = _post(g, x, y, d / 2.0, depth, 2.0 * tip / d)
                    if post is not None:
                        area, px, py, high, rim = post
                        what, advice = ("an edge of the part reaches a little into the hole from the side",
                                        "Move the hole, or take a smaller drill.") if rim else \
                            ("a small piece of the part stands beside its centre",
                             "Move the hole, or mill the piece away with a Pocket.")
                        log.add("error", "post", f"Under the {d:g} mm drill at x {x:.2f} y {y:.2f} {what}: "
                                                 f"{max(area, 0.01):.2f} mm² near x {px:.2f} y {py:.2f}, {high:.2f} mm above the "
                                                 f"depth. A drill runs off its centre there: the hole is left out. {advice}")
                        continue
                out.append((x, y, depth))
            elif not np.isfinite(under).any():         # beside the part, through the stock
                out.append((x, y, float(g.stock_low[2]) - over - tip))
            else:
                log.add("error", "no-hole", f"The part has no hole at x {x:.2f} y {y:.2f}, so the depth is not known: "
                                            f"{_ENTER_DEPTH}")
        for in_stock in (True, False):
            some = sorted(item for item in off if item[1] == in_stock)
            if some:
                far, _, x, y = some[-1]
                what = f"{name[0].upper() + name[1:]} lies" if len(spots) == 1 else \
                    f"{len(some)} of {len(spots)} places of {name} {'lies' if len(some) == 1 else 'lie'}"
                # (with others on the part the sketch is where it belongs: then it is a question only)
                _off_message(log, what, far, in_stock, not in_stock and not on,
                             f" ({'the farthest at ' if len(some) > 1 else ''}x {x:.2f} y {y:.2f})")
        opened.pop("", None)
        note = "" if not opened else next(iter(opened)) if sum(opened.values()) == 1 else \
            f" {sum(opened.values())} smaller holes that are there go deeper: they are opened only down to the entered depth."
        for x, y, _ in solid:
            _allow(b, log, Region.from_circles([(x, y, d / 2.0)]), depth, g, ref.get("name"),
                   max(deep for _, _, deep in solid), ((x, y), 2.0 * tip / d), note)
    for places, what in ((deeper, "deeper"), (less, "less deep")):
        if places:
            top = float(g.high[2])
            x, y, z = max(places, key=lambda p: abs(p[2] - depth))
            many = len({round(p[2], 2) for p in places}) > 1
            log.add("warning" if what == "deeper" else "info", "hole-depth",
                    f"The part has {'a hole' if len(places) == 1 else f'{len(places)} holes'} where it is drilled, and the "
                    f"depth of the part counts there, not the entered one: the tip goes {top - z:.2f} mm deep"
                    f"{' at most' if many and what == 'deeper' else ''} (x {x:.2f} y {y:.2f}), {what} than the entered "
                    f"{top - depth:.2f} mm.")
    for size, places in sorted(wrong.items()):
        log.add("warning", "diameter", f"{len(places)} hole{'s' if len(places) > 1 else ''} of {size:g} mm "
                                       f"{'are' if len(places) > 1 else 'is'} drilled with {d:g} mm (the first at "
                                       f"x {places[0][0]:.2f} y {places[0][1]:.2f}).")
    unique = []
    for target in out:                                  # the same place picked twice
        same = next((k for k, other in enumerate(unique) if math.dist(other[:2], target[:2]) < 0.01), None)
        if same is None:
            unique.append(target)
        else:
            unique[same] = min(unique[same], target, key=lambda t: t[2])
    return unique


def _post(g, x, y, r, depth, slope):
    """(area, x, y, height above the depth, whether it comes in over the rim) of what stands in the way of a drill
    beside its centre, None when nothing does. slope: how much higher the cone of the tip is per mm."""
    before, found = None, []
    if g.region_above(depth + HOLE_TOL).meet(Region.from_circles([(x, y, r)])).empty:
        return None
    for k in range(8):                              # the cone in steps, each as high as its rim
        ring = Region.from_circles([(x, y, (r - HOLE_TOL) * (k + 1) / 8.0)])
        here = ring if before is None else ring.minus(before)
        before = ring
        found += g.region_above(depth + slope * r * (k + 1) / 8.0 + HOLE_TOL).meet(here).pieces(1e-3)
    if not found:
        return None
    piece = found[0]
    for other in found[1:]:
        piece = piece.plus(other)
    largest = max(piece.pieces(0.0), key=lambda p: p.area)
    x0, y0, x1, y1 = largest.cs.bounds()
    rim = not largest.minus(Region.from_circles([(x, y, r - HOLE_TOL - 0.02)])).empty
    return piece.area, (x0 + x1) / 2.0, (y0 + y1) / 2.0, _region_floor(largest, g) - depth, rim


def _short_tour(points, start):
    """Order of the points for a short way: nearest neighbour, then 2-opt."""
    P = np.array(points, float).reshape(-1, 2)
    n = len(P)
    left, tour, here = np.ones(n, bool), [], np.asarray(start, float)
    for _ in range(n):
        distance = np.where(left, np.hypot(*(P - here).T), np.inf)
        k = int(np.argmin(distance))
        tour.append(k); left[k] = False; here = P[k]
    if n > 3:
        for _ in range(30):
            changed = False
            for i in range(n - 1):                      # turn round the stretch i + 1 .. j
                Q = P[tour]
                a, b = Q[i], Q[i + 1]
                c = Q[i + 2:]
                if not len(c):
                    break
                after = np.vstack((Q[i + 3:], Q[-1:]))
                gain = np.hypot(*(b - a)) + np.hypot(*(after - c).T) - \
                    np.hypot(*(c - a).T) - np.where(np.arange(len(c)) == len(c) - 1, 0.0, np.hypot(*(after - b).T))
                j = int(np.argmax(gain))
                if gain[j] > 1e-9:
                    tour[i + 1:i + 3 + j] = tour[i + 1:i + 3 + j][::-1]
                    changed = True
            if not changed:
                break
    return tour


def _generate_drill(job, op, g, tool, b, log, stepdown, progress):
    d = float(tool["diameter"])
    if tool.get("kind") != "drill":
        if not tool.get("centre_cutting", True):
            raise CamError("This end mill does not cut in its centre: it cannot drill. Choose a drill.")
        log.add("info", "tool", "An end mill is used as a drill.")
    top = operation_top(job, op, g, log)
    targets = _drill_targets(job, op, g, tool, log, b)
    good = [t for t in targets if t[2] < top - 1e-6]
    if len(good) < len(targets):
        log.add("error", "depth", "The bottom of a hole is not below the top of the material: it is left out.")
    if not good:
        if not any(item[0] == "error" for item in log.items):
            log.add("error", "empty", "There is nothing to drill.")
        return
    cycle, dwell = op.get("cycle", "plain"), max(0.0, _value(op, "dwell"))
    peck = _value(op, "peck") if _value(op, "peck") > 0.0 else d
    peck = max(peck, 0.05 * d)
    most = PLAIN_DRILLING_METAL if job.get("material") in METALS else PLAIN_DRILLING
    deepest = top - min(t[2] for t in good)
    if cycle == "plain" and deepest > most * d + 1e-6:
        log.add("warning", "deep", f"{deepest:.1f} mm in one go is deep for a {d:g} mm drill in "
                                   f"{job.get('material') or 'this material'} (more than {most:g} x its diameter): chips "
                                   "jam and the drill breaks. Set Drilling to 'Pull out fully'.")
    order = _short_tour([t[:2] for t in good], g.stock_low[:2])
    for number, k in enumerate(order):
        b.check()
        x, y, z = good[k]
        b.go(x, y)
        depths = _levels(top, z, peck) if cycle in ("peck", "chip") else [z]
        for i, depth in enumerate(depths):
            if i and cycle == "peck":
                b.lift()
                b.moves.append(("rapid", *b._to(x, y, depths[i - 1] + min(PECK_GAP, 0.5 * peck))))
            elif i:                                      # break the chip, stay in the hole
                b.moves.append(("rapid", *b._to(x, y, depths[i - 1] + min(PECK_GAP, 0.5 * peck))))
            b.line(x, y, depth, "plunge")
        if dwell:
            b.moves.append(("dwell", dwell))
        b.lift()
        progress((number + 1) / len(order))


# ── toolpaths ─────────────────────────────────────────────────────────────────
def _name_open_lines(job, op, log):
    """Says which lines of whole sketches this operation leaves alone because they belong to no closed contour."""
    if op["kind"] in ("drill", "thread") or op["kind"] == "engrave" and op.get("mode") != "carve":
        return                                 # (it takes circles and points only, or the lines as well)
    for ref in op.get("geometry") or ():
        sketch = next((s for s in job.get("sketches") or () if s["name"] == ref.get("name")), None)
        if ref.get("kind") != "sketch" or not whole_sketch(ref) or not sketch or not sketch.get("chains"):
            continue
        length = sum(math.dist(p, q) for chain in sketch["chains"] for p, q in zip(chain["pts"], chain["pts"][1:]))
        log.add("warning", "open", f"{length:.1f} mm of the sketch '{ref['name']}' are left out: these lines lie on no "
                                   "closed contour. Close them in the sketch, or cut them with Engrave along the lines.")


def _generate_chamfer(*args):
    import simplecad_cam_cone                  # (it needs this module itself)
    simplecad_cam_cone.generate_chamfer(*args)


def _generate_engrave(*args):
    import simplecad_cam_cone
    simplecad_cam_cone.generate_engrave(*args)


def _generate_thread(*args):
    import simplecad_cam_thread                # (it needs this module itself)
    simplecad_cam_thread.generate_thread(*args)


_GENERATORS = {"face": _generate_face, "profile": _generate_profile, "pocket": _generate_pocket,
               "drill": _generate_drill, "chamfer": _generate_chamfer, "engrave": _generate_engrave, "thread": _generate_thread}


def generate(job, op, geometry, progress=None, cancelled=None):
    """The toolpath of an operation:

        {"op": uid, "name", "kind", "tool": copy of the tool, "speed": rpm, "coolant": False,
         "feeds": {"cut", "ramp", "plunge", "lead"} mm/min, "start": (x, y, z),
         "moves": [("rapid", x, y, z) | ("line", x, y, z, feed) | ("arc", x, y, z, cx, cy, ccw, feed) |
                   ("dwell", seconds)], "messages": [(severity, code, text)], "key": operation_key,
         "allowed": [{"region": [[(x, y), ...], ...], "bottom": z, "tip": {"c", "slope"} of a drill}],
         "tabs": [see _tab_place], "keeps": [see _keep], "lines": [{"region", "bottom"}],
         "width": of a cone tool: the largest width it cuts with; the speed is reckoned from it,
         "thread": [{"c", "d", "major", "pitch", ...}] the threads it cuts, "pace": see cutting_data}

    "allowed" is there only when a sketch with a depth of the user goes into the solid part: outlines
    (counter-clockwise, holes clockwise) and the height down to which the tool may cut there. "lines" is
    the same for contours of the part that are cut on their line: the tool goes into the part there by
    definition, which is a warning; anywhere else it is an error.

    Raises Cancelled only; whatever cannot be made is a message, "error" when something is missing.
    progress(0 .. 1, text)."""
    if op.get("kind") in LASER_KINDS:
        import simplecad_cam_laser             # (it needs this module itself)
        return simplecad_cam_laser.toolpath(job, op, geometry, progress, cancelled)
    log = _Log()
    tool = _job_tool(job, op.get("tool"))
    data = cutting_data(op, tool, job.get("material"), job.get("machine"))
    toolpath = {"op": op.get("uid"), "name": op.get("name", ""), "kind": op.get("kind"),
                "tool": json.loads(json.dumps(tool, default=cad._json_default)) if tool else None,
                "speed": data["speed"], "coolant": False,
                "feeds": {"cut": data["feed"], "ramp": data["ramp"], "plunge": data["plunge"], "lead": data["feed"]},
                "start": (0.0, 0.0, 0.0), "moves": [], "messages": log.items, "key": operation_key(job, op)}
    setup = job["setup"]
    high = max(float(geometry.stock_high[2]), float(geometry.high[2]))
    retract = high + max(0.0, _value(setup, "retract", 2.0))
    toolpath["start"] = (float(geometry.stock_low[0]), float(geometry.stock_low[1]), retract)
    b = _Builder(retract, cancelled)
    text = op.get("name", "")
    report = (lambda value: progress(min(1.0, max(0.0, float(value))), text)) if progress is not None else \
        (lambda value: None)
    try:
        b.check()
        if geometry.empty:
            raise CamError("There is no visible part in the job.")
        if not geometry.closed:
            log.add("error", "mesh", "The mesh of the part has gaps: places where faces are missing count as empty and "
                                     "the tool could cut into the part there. No G-code is written for it. Close the "
                                     "gaps in the program the part comes from (or use a STEP file), import the part "
                                     "again and press Update here.")
        if op.get("kind") not in _GENERATORS:
            raise CamError(f"Unknown kind of operation '{op.get('kind')}'.")
        if tool is None:
            raise CamError("The operation has no tool: choose one.")
        d = _value(tool, "diameter")
        if d < 0.01:
            raise CamError("The tool has no diameter.")
        if not tool_fits(op, tool):
            if "thread" in (op["kind"], tool.get("kind")):
                raise CamError("Threads need a thread mill: choose one." if op["kind"] == "thread" else
                               "A thread mill only cuts threads: choose another tool.")
            raise CamError("A drill cannot mill sideways: choose an end mill."
                           if tool.get("kind") == "drill" and op["kind"] not in ("chamfer", "engrave") else {
                "chamfer": "A chamfer needs a V-bit or a chamfer mill: choose one.",
                "engrave": "V-carve needs a V-bit or an engraving cutter with a tip that cuts: choose one."
                           if op.get("mode") == "carve" else "A drill cannot engrave lines: choose a V-bit or an end mill."}.get(
                    op["kind"], "This operation cannot be made with a V-bit: it would leave slanted walls. Choose "
                    f"{'a drill' if op['kind'] == 'drill' else 'an end mill'}."))
        flute = _value(tool, "flute_length")
        stepdown = _value(op, "stepdown") if _value(op, "stepdown") > 0.0 else automatic_stepdown(tool)
        if flute > 0.0 and stepdown > flute + 1e-9:
            if _value(op, "stepdown") > 0.0:
                log.add("warning", "stepdown", f"The step of {stepdown:g} mm is longer than the flutes: "
                                               f"{flute:g} mm are used.")
            stepdown = flute
        stepdown = max(stepdown, 0.01)
        if not (data["speed"] > 0.0 and data["feed"] > 0.0 and data["plunge"] > 0.0):
            log.add("error", "feed", f"Speed or feed is zero: the tool has no cutting data for {job.get('material')}. "
                                     "Enter speed and feed.")
        _GENERATORS[op["kind"]](job, op, geometry, tool, b, log, stepdown, report)
        _name_open_lines(job, op, log)
        b.lift()
        if b.width is not None:
            data = cutting_data(op, tool, job.get("material"), job.get("machine"), b.width)
            toolpath.update(speed=data["speed"], width=float(b.width), feeds={
                "cut": data["feed"], "ramp": data["ramp"], "plunge": data["plunge"], "lead": data["feed"]})
        if b.pace is not None:
            data = cutting_data(op, tool, job.get("material"), job.get("machine"), None, b.pace)
            toolpath.update(pace=float(b.pace), feeds={
                "cut": data["feed"], "ramp": data["ramp"], "plunge": data["plunge"], "lead": data["feed"]})
        for note in data["notes"]:
            log.add("warning", "limit", note + ".")
    except Cancelled:
        raise
    except CamError as ex:
        log.add("error", "failed", str(ex))
        b.moves = []
    except _NoEntry:
        log.add("error", "entry", "There is no room for the tool to ramp in.")
        b.moves = []
    except Exception as ex:
        cad._trace(f"CAM toolpath {op.get('name')}:\n" + traceback.format_exc())
        log.add("error", "failed", f"The toolpath could not be made ({type(ex).__name__}: {ex}).")
        b.moves = []
    if b.moves:
        toolpath["moves"], toolpath["start"] = b.moves, b.start
        for key, items in (("allowed", b.allowed), ("tabs", b.tabs), ("keeps", b.keeps), ("lines", b.lines), ("thread", b.thread)):
            if items:
                toolpath[key] = items
    elif not any(item[0] == "error" for item in log.items):
        log.add("error", "empty", "The operation cuts nothing.")
    report(1.0)
    return toolpath


_CODES = {"cut": 1, "ramp": 2, "plunge": 2, "lead": 3}


def _code(name):
    """the code of a feed; those of a file that was read have their value behind the name ("cut 600")"""
    code = _CODES.get(name)
    return _CODES[name.partition(" ")[0]] if code is None else code


def move_points(toolpath, chord=0.02):
    """Polyline of a toolpath for drawing: (n, 3) points, and for each of the n - 1 pieces between
    them its code (0 rapid, 1 cut, 2 ramp / plunge, 3 lead) and the index of its move."""
    x, y, z = toolpath["start"]
    points, codes, owners = [(x, y, z)], [], []
    for number, move in enumerate(toolpath["moves"]):
        if move[0] == "dwell":
            continue
        end = move[1:4]
        if move[0] == "arc":
            cx, cy, ccw = move[4:7]
            r = math.hypot(x - cx, y - cy)
            a = math.atan2(y - cy, x - cx)
            sign = 1.0 if ccw else -1.0
            sweep = sign * ((sign * (math.atan2(end[1] - cy, end[0] - cx) - a)) % math.tau)
            step = 2.0 * math.acos(max(0.0, 1.0 - chord / r)) if r > chord else 1.0
            n = max(1, int(math.ceil(abs(sweep) / max(step, 1e-3))))
            for k in range(1, n):
                angle = a + sweep * k / n
                points.append((cx + r * math.cos(angle), cy + r * math.sin(angle), z + (end[2] - z) * k / n))
            codes += [_code(move[7])] * n
            owners += [number] * n
        else:
            codes.append(0 if move[0] == "rapid" else _code(move[4]))
            owners.append(number)
        points.append(end)
        x, y, z = end
    return np.array(points, float).reshape(-1, 3), np.array(codes, np.int64), np.array(owners, np.int64)
