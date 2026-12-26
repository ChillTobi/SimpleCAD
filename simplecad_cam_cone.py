"""
SimpleCAD CAM - toolpaths of the cone tools: chamfer, engraving and V-carve (belongs to the CAM
add-on, simplecad_cam.py).

No windows here. simplecad_cam_paths.generate() calls generate_chamfer() and generate_engrave(); regions,
paths, the way into the material and the messages are those of simplecad_cam_paths.py.

  * The height of a move is the height of the flat tip. The radius of the cone grows from there with
    paths.cone_slope() per mm; what it is higher up decides how near the tool may come to the part.
  * A chamfer runs beside its edge at one height: outline of the part at that height, offset by the radius the
    cone has there. So the side is right by itself for an outline, a hole, a pocket and an island, and arcs
    stay arcs. The edges always come from the part, a pick only says which of them are meant.
  * A V-carve walks along the outlines of the drawing. At every point it looks for the largest circle that
    touches the outline there and stays inside; the tool goes to its centre, as deep as the cone is that
    wide. In a wide place the circle ends at the greatest depth: the walk is the offset outline by itself.
  * keep_out() is the part at every height without what is meant to go, grown by the radius of the cone there.
    What lies in it is left out of the path and named in a message. A stretch that is left out is not in
    "allowed" either, so the checks go on guarding it.
"""
import math

import numpy as np

import simplecad_cam_paths as paths
from simplecad_cam_paths import CHORD, SLACK, CamError, Region, _Loop, _Path, _Way, _blocked, _levels, _merge, _value

# ── chamfer
EDGE_STEP, EDGE_BESIDE = 0.5, 0.03       # mm, an edge is looked at in stretches of this length, this far beside it
NEAR = 0.05                    # mm, a picked contour this close to an edge of the part means that edge
ACROSS = 0.05                  # mm, distance of the places across an edge at which is looked what lies below it
SPOTS = 0.25                   # mm, distance of the places at which is looked how much of an edge was cut
TIP_BELOW = 0.3                # mm the tip goes below a chamfer by itself, less where a floor comes ...
FLOOR_GAP = 0.05               # ... which stays this far away
SAME_PLANE, SAME_SLOPE = math.radians(0.1), math.radians(2.5)      # triangles of one plane, planes of one chamfer
MOST_TURN = math.radians(37)   # between two facets of a round chamfer
HIGHEST = 12.0                 # mm, a slope higher than this is a sloping side of the part and no chamfer
ANGLE_TOL, ANGLE_WIDTH = 1.5, 0.05       # degrees, mm of width: a tool this near fits a chamfer the part has
EDGE_REST = 0.1                # mm of the part that have to stay below a chamfer, and of the level face beside it
OPPOSITE = -0.9                # cosine between the normals of the two sides of a wall
LEAD = 1.0                     # mm, radius of the arc that leads to a chamfer and away from it
SHORT_END = 0.3                # mm, what stays uncut at the end of a chamfer is named from this length on
ONLY_SOME = "pick only the edges you want (holes, contours of a sketch, faces without it) instead of all"
ROUNDS = 8                     # after so many turns stretches that take from each other get shorter faster
STRIP_SLACK = 0.012            # mm, a chamfer may take this much more than its width (polygons, SNAP) ...
FACET_SLACK = 0.025            # ... and one the part has this much: its mesh has facets
FILM = 0.002                   # mm, or a film of rounding along a wall counts as material ...
SLIVER = 0.005                 # ... and so would a sliver thinner than this beside what is taken away
SLOPE_BELOW = 0.01             # mm below its upper rim a slope beside a chamfer is wide enough to be seen
SLOPE_STEP = 0.05              # mm of radius: beside a slope a chamfer is looked at in steps of this
CHECK_STEP = 0.1               # mm, the heights at which the check looks between sloping faces (_cone_levels there)
# ── engraving
THROUGH = 0.3                  # mm of the part that have to stay below an engraving
LINE_SLACK = 0.005             # mm, an engraved line may be this much wider on both sides
WALK_TOL = 0.003               # mm, largest error of the straight moves of a V-carve
KNOWN_TOL = 0.012              # mm, a way this near to one that was cut is the same one
CORNER = 0.01                  # mm, a run into a corner that takes less than this away is not worth it
HOP = 15.0                     # mm in a finished groove instead of lifting the tool
TOUCH = 1e-5                   # mm, a point nearer than this lies on the outline itself
PORTION = 128                  # points that are looked at together: they lie in a row, so only what is near counts
# ── both
RIBBON = 0.02                  # mm, half the width of the bands made of lines (what is wanted of them is grown by less)
SHANK_GAP = 0.2                # mm that stay between the part and the tool above its flutes
MOST_HEIGHTS = 150             # a part with more heights than this is curved: it is looked at in even steps


def _radius(tool, up):
    """Radius of the tool `up` mm above its tip."""
    return 0.5 * paths.groove_width(tool, up)


def _flutes(tool, default):
    """Length of the cutting edges, `default` when the tool does not say it."""
    return _value(tool, "flute_length") or default


def _nothing():
    return Region(paths._cross_section([]))


def _rest_of(stretches, length):
    """What a list of stretches leaves of a path, as stretches."""
    out, at = [], 0.0
    for a, e in stretches:
        if a > at + 1e-9:
            out.append([at, a])
        at = max(at, e)
    if at < length - 1e-9:
        out.append([at, length])
    return out


def _sum(stretches):
    return sum(e - a for a, e in stretches)


def _way(tool, op, log):
    """How a cone goes into the material: what must not stay uncut below it is its flat tip, not its full diameter."""
    way = _Way(tool, dict(op, entry="ramp"), log)
    if tool["kind"] == "vbit":
        way.d = max(2.0 * _value(tool, "tip_width"), 0.5)
    return way


# ── largest circles inside of an outline ──────────────────────────────────────
class _Outline:
    """An outline as a row of pieces: its segments, and a fan at every corner that sticks into the region (there the
    direction to the inside turns while the point stays). A place on it is a piece and a fraction 0 .. 1 of it."""

    def __init__(self, segs):
        straight, data, lengths = [], [], []
        # straight: x0, y0, dx, dy, normal; curved: centre, radius, start, sweep, normal (1 away from the centre)
        def add(line, numbers, length):
            straight.append(line)
            data.append(numbers)
            lengths.append(length)
        self.corners = []                          # pieces that begin with a corner of the region
        for k, seg in enumerate(segs):
            (x0, y0), length = seg["a"], math.dist(seg["a"], seg["b"])
            if seg["kind"] == "line":
                if length < 1e-7:
                    continue
                dx, dy = seg["b"][0] - x0, seg["b"][1] - y0
                add(True, (x0, y0, dx, dy, -dy / length, dx / length), length)
            else:
                (cx, cy), r, sweep = seg["c"], seg["r"], paths._sweep(seg)
                add(False, (cx, cy, r, math.atan2(y0 - cy, x0 - cx), sweep, -1.0 if sweep > 0 else 1.0), abs(sweep) * r)
            after = segs[(k + 1) % len(segs)]
            if "circle" in (seg["kind"], after["kind"]):
                continue
            heading = self._heading(seg, "b")
            turn = (self._heading(after, "a") - heading + math.pi) % math.tau - math.pi
            if abs(turn) > math.pi - 1e-3:                 # (back the way it came: only what lies beside it says more)
                turn = math.copysign(turn, 1.0 if self._is_horn(seg, after, heading) else -1.0)
            if turn < -1e-6:
                add(False, (*seg["b"], 0.0, heading + math.pi / 2, turn, 1.0), 0.0)
            elif turn > math.radians(20):
                self.corners.append(len(data))
        self.straight, self.data, self.lengths = np.array(straight), np.array(data, float), np.array(lengths)
        self.corners = [corner % len(data) for corner in self.corners]

    @staticmethod
    def _heading(seg, end):
        """Direction of travel at one end of a segment, as an angle."""
        if seg["kind"] == "line":
            return math.atan2(seg["b"][1] - seg["a"][1], seg["b"][0] - seg["a"][0])
        (x, y), (cx, cy) = seg[end], seg["c"]
        return math.atan2(y - cy, x - cx) + math.copysign(math.pi / 2, paths._sweep(seg))

    @staticmethod
    def _is_horn(seg, after, heading):
        """Two pieces end tangentially in one point: is it a horn of the region, that gets thinner than anything there,
        or the spike of an island, around which the region goes? The angle is the same half turn up to the sign, so it
        is looked at on which side of the first one the second one lies a little before the point."""
        lengths = paths._length(seg), paths._length(after)
        s = min([0.5, *(0.5 * length for length in lengths),
                 *(0.25 * piece["r"] for piece in (seg, after) if piece["kind"] != "line")])
        (xa, ya), (xb, yb) = (_on_segment(piece, np.array([f]))[0][0] for piece, f in (
            (seg, 1.0 - s / lengths[0]), (after, s / lengths[1])))
        return (yb - ya) * math.cos(heading) - (xb - xa) * math.sin(heading) >= 0.0

    def points(self, piece, f):
        """Points and directions to the inside, for arrays of pieces and fractions."""
        data, line = self.data[piece], self.straight[piece]
        P, N = np.empty((len(piece), 2)), np.empty((len(piece), 2))
        P[line] = data[line, :2] + data[line, 2:4] * f[line, None]
        N[line] = data[line, 4:6]
        data, f, curved = data[~line], f[~line], ~line
        angle = data[:, 3] + data[:, 4] * f
        outwards = np.column_stack((np.cos(angle), np.sin(angle)))
        P[curved] = data[:, :2] + data[:, 2:3] * outwards
        N[curved] = outwards * data[:, 5:6]
        return P, N


class _Sites:
    """All segments of the outlines of a region as arrays, exact: what the circles must not cut.

    lines: x0, y0, x1, y1 (the ends of arcs count as very short lines); arcs: centre, radius, start, sweep, and
    1 when the region is inside of the arc, -1 when it is outside. check() raises when the user has cancelled."""

    def __init__(self, loops, check=lambda: None):
        segs = [seg for loop in loops for seg in loop]
        lines = [(*seg["a"], *seg["b"]) for seg in segs
                 if seg["kind"] == "line" and math.dist(seg["a"], seg["b"]) > 1e-7]
        lines += [(*p, *p) for seg in segs if seg["kind"] == "arc" for p in (seg["a"], seg["b"])]
        arcs = []
        for seg in segs:
            if seg["kind"] != "line":
                (cx, cy), sweep = seg["c"], paths._sweep(seg)
                start = math.atan2(seg["a"][1] - cy, seg["a"][0] - cx)
                arcs.append((cx, cy, seg["r"], start if sweep > 0 else start + sweep, abs(sweep),
                             1.0 if sweep > 0 else -1.0))
        self.lines, self.arcs = np.array(lines, float).reshape(-1, 4), np.array(arcs, float).reshape(-1, 6)
        self.check = check

    def near(self, points, far):
        """Those that come into the box around some points, grown by `far`."""
        low, high = points.min(0) - far, points.max(0) + far
        out, a, b = _Sites([], self.check), self.lines[:, :2], self.lines[:, 2:]
        out.lines = self.lines[(np.maximum(a, b) >= low).all(1) & (np.minimum(a, b) <= high).all(1)]
        c, r = self.arcs[:, :2], self.arcs[:, 2:3]
        out.arcs = self.arcs[(c + r >= low).all(1) & (c - r <= high).all(1)]
        return out

    def distance(self, points, most):
        """Distance of points from the outlines. most: none of them is farther away than its number here says."""
        out = np.full(len(points), np.inf)
        for k in range(0, len(points), PORTION):
            self.check()
            p = points[k:k + PORTION]
            here, found = self.near(p, float(most[k:k + PORTION].max()) + 1e-6), out[k:k + PORTION]
            if len(here.lines):
                a, d = here.lines[:, :2], here.lines[:, 2:] - here.lines[:, :2]
                w = p[:, None] - a
                t = np.clip((w * d).sum(2) / np.maximum((d * d).sum(1), 1e-30), 0, 1)
                np.minimum(found, np.sqrt(((w - d * t[:, :, None]) ** 2).sum(2).min(1)), out=found)
            if len(here.arcs):
                v = p[:, None] - here.arcs[:, :2]
                turn = (np.arctan2(v[:, :, 1], v[:, :, 0]) - here.arcs[:, 3]) % math.tau
                gap = np.abs(np.hypot(v[:, :, 0], v[:, :, 1]) - here.arcs[:, 2])
                np.minimum(found, np.where(turn <= here.arcs[:, 4] + 1e-9, gap, np.inf).min(1), out=found)
        return out

    def largest_circles(self, P, N, cap):
        """Radius, at most `cap`, of the largest circle through each point P of the outline that has its centre in the
        direction N and no segment inside."""
        out = np.full(len(P), float(cap))
        with np.errstate(divide="ignore", invalid="ignore"):
            for k in range(0, len(P), PORTION):
                self.check()
                p, n = P[k:k + PORTION], N[k:k + PORTION]
                here = self.near(p, 2 * cap + 1e-6)
                r = np.minimum(here._beside_lines(p, n), here._beside_arcs(p, n))
                # what lies as near as TOUCH counts as the outline of the point itself. In a horn that is the other side
                # of the region: there is no room at all when the direction N leads out of the region at once
                doubt = np.flatnonzero(here._opposed(p, n))
                if len(doubt):
                    r[doubt] = np.where(self.holds(p[doubt] + 2 * TOUCH * n[doubt], n[doubt]), r[doubt], 0.0)
                out[k:k + PORTION] = np.minimum(r, cap)
        return np.maximum(out, 0.0)

    def _opposed(self, P, N, far=3 * TOUCH):
        """At which points of the outline does a segment pass whose inside lies in the other direction than N?"""
        out = np.zeros(len(P), bool)
        if len(self.lines):
            a, d = self.lines[:, :2], self.lines[:, 2:] - self.lines[:, :2]
            w = P[:, None] - a
            t = np.clip((w * d).sum(2) / np.maximum((d * d).sum(1), 1e-30), 0.0, 1.0)
            i, j = np.nonzero(((w - d * t[:, :, None]) ** 2).sum(2) < far * far)
            out[i[N[i, 1] * d[j, 0] - N[i, 0] * d[j, 1] < 0.0]] = True         # (the inside is on the left)
        if len(self.arcs):
            v = P[:, None] - self.arcs[:, :2]
            i, j = np.nonzero(np.abs(np.hypot(v[:, :, 0], v[:, :, 1]) - self.arcs[:, 2]) < far)
            v, (r, start, sweep, sign) = v[i, j], self.arcs[j, 2:].T
            small = far / r
            on = (np.arctan2(v[:, 1], v[:, 0]) - start + small) % math.tau <= sweep + 2 * small
            out[i[on & ((v * N[i]).sum(1) * sign > 0.0)]] = True
        return out

    def holds(self, points, along):
        """Which points lie in the region? Counts the segments that a ray crosses. along: a direction for each point,
        the ray goes askew to it: the point lies beside an outline, and the ray must not run along that or through a
        corner of it."""
        turn = 0.7321
        D = along @ np.array(((math.cos(turn), math.sin(turn)), (-math.sin(turn), math.cos(turn))))
        out = np.zeros(len(points), int)
        with np.errstate(divide="ignore", invalid="ignore"):
            for k in range(0, len(points), PORTION):
                p, u = points[k:k + PORTION], D[k:k + PORTION]
                a, d = self.lines[:, :2], self.lines[:, 2:] - self.lines[:, :2]
                w = a - p[:, None]
                first = u[:, None, 0] * w[:, :, 1] - u[:, None, 1] * w[:, :, 0]
                cross = u[:, None, 0] * d[:, 1] - u[:, None, 1] * d[:, 0]
                ahead = (w[:, :, 0] * d[:, 1] - w[:, :, 1] * d[:, 0]) / cross
                count = (((first > 0) != (first + cross > 0)) & (ahead > 0)).sum(1)
                v, (r, start, sweep) = self.arcs[:, :2] - p[:, None], self.arcs[:, 2:5].T
                middle = np.einsum("ijk,ik->ij", v, u)
                half = np.sqrt(r * r - (v * v).sum(2) + middle ** 2)            # (nan: the ray misses the circle)
                for t in (middle - half, middle + half):
                    q = t[:, :, None] * u[:, None] - v
                    count += ((t > 0) & ((np.arctan2(q[:, :, 1], q[:, :, 0]) - start) % math.tau <= sweep)).sum(1)
                out[k:k + PORTION] = count
        return out % 2 == 1

    def _beside_lines(self, P, N):
        # a circle through p with its centre at p + r n reaches a point q at r = |q - p|^2 / (2 n (q - p)). Along a
        # segment q = a + u d that is least at an end or where the derivative is zero
        if not len(self.lines):
            return np.full(len(P), np.inf)
        a, d = self.lines[:, :2], self.lines[:, 2:] - self.lines[:, :2]
        dd = np.maximum((d * d).sum(1), 1e-30)
        w = a[None] - P[:, None]
        f = np.einsum("ijk,ik->ij", w, N) - TOUCH          # n (q - p) = f + e u, |q - p|^2 = c + b u + dd u^2
        e = N @ d.T
        b, c = 2.0 * np.einsum("ijk,jk->ij", w, d), np.einsum("ijk,ijk->ij", w, w)
        root = np.sqrt(np.maximum((f / e) ** 2 - (b * f - e * c) / (dd * e), 0.0))
        u = np.where(np.abs(e) < 1e-12, -b / (2 * dd), -f / e + np.sign(e) * root)
        best = np.full(f.shape, np.inf)
        for at in (0.0, 1.0, np.clip(np.nan_to_num(u, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)):
            ahead = f + e * at
            best = np.minimum(best, np.where(ahead > 0, (c + at * (b + at * dd)) / (2 * ahead), np.inf))
        return best.min(1)

    def _beside_arcs(self, P, N):
        # two circles touch when the distance of their centres is the difference (region inside of the arc) or the sum
        # of the radii
        if not len(self.arcs):
            return np.full(len(P), np.inf)
        R, start, sweep, inside = self.arcs[:, 2], self.arcs[:, 3], self.arcs[:, 4], self.arcs[:, 5] > 0
        v = P[:, None] - self.arcs[:, :2]
        nv, vv = np.einsum("ijk,ik->ij", v, N), np.einsum("ijk,ijk->ij", v, v)
        within, beside = (R * R - vv) / (2 * (nv + R)), (vv - R * R) / (2 * (R - nv))
        r = np.where(inside, np.where(within >= 0, within, np.inf), np.where((beside > 0) & (nv < R), beside, np.inf))
        q = v + r[:, :, None] * N[:, None]                   # from the centre of the arc to that of the circle
        q = np.where(np.isfinite(q), q, 0.0)
        turn = (np.arctan2(q[:, :, 1], q[:, :, 0]) - start + 1e-7) % math.tau
        r = np.where(turn <= sweep + 2e-7, r, np.inf)
        i, j = np.nonzero(np.abs(np.sqrt(vv) - R) < TOUCH)   # the point lies on the circle of the arc
        r[i, j] = self._along_arc(j, v[i, j], N[i], nv[i, j])
        return r.min(1)

    def _along_arc(self, number, v, N, nv):
        """Room at points on the circle of an arc: the arc is their own piece, or it begins or ends there. For each the
        number of the arc, the way v from its centre, the direction N to the inside, and nv = N v. The arc is in the way
        where it bends into the circle, so it depends on the direction in which it goes on from there."""
        R, start, sweep = self.arcs[number, 2], self.arcs[number, 3], self.arcs[number, 4]
        small = 2 * TOUCH / R
        at = (np.arctan2(v[:, 1], v[:, 0]) - start + small) % math.tau - small
        full = sweep > math.tau - 1e-6
        onwards, back = (at < sweep - small) | full, (at > small) & (at <= sweep + small) | full
        # Around the point the arc is q = p + s t - s^2 / 2R (v / R), t its direction. The circle through p reaches it
        # with the radius s^2 / 2 (n (q - p) - TOUCH): this is least at s = 2 TOUCH / n t
        nt = (v[:, 0] * N[:, 1] - v[:, 1] * N[:, 0]) / R
        steep = np.maximum(np.where(onwards, nt, -1.0), np.where(back, -nt, -1.0))
        least = np.maximum(steep, 0.0) ** 2 - 2 * TOUCH * nv / (R * R)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((steep > -1e-6) & (least > 1e-15), 2 * TOUCH / least, np.inf)

    def narrow_places(self, outline, cap, bound):
        """(piece, fraction, radius) of the places on an outline that are nearest to an end or a bend of something else:
        between two of them the largest circle gets no smaller than at both. Only where it is smaller than `cap` and
        than bound(piece, fraction) says."""
        ends = np.unique(np.concatenate((self.lines[:, :2], self.lines[:, 2:])), axis=0) if len(self.lines) else \
            np.zeros((0, 2))
        found = [(np.zeros(0, int), np.zeros(0), np.zeros(0))]

        def keep(piece, f, r, good):
            """Of a table pieces x sites."""
            i, j = np.nonzero(good & (r > TOUCH) & (r < cap) & (f > 0) & (f < 1))
            piece, f, r = piece[i], f[i, j], r[i, j]
            less = r < bound(piece, f)
            found.append((piece[less], f[less], r[less]))

        C, R, start, sweep = self.arcs[:, :2], self.arcs[:, 2], self.arcs[:, 3], self.arcs[:, 4]
        sign = self.arcs[:, 5]

        def keep_arcs(piece, f, ahead, angle):
            """ahead: how far the centre of an arc lies in the direction to the inside, angle: this direction."""
            r = np.where(sign > 0, R + ahead, ahead - R) / 2
            turn = (angle + np.where(sign > 0, 0.0, math.pi) - start + 1e-6) % math.tau
            keep(piece, f, r, turn <= sweep + 2e-6)

        a, d = self.lines[:, :2], self.lines[:, 2:] - self.lines[:, :2]
        for k in range(0, len(outline.data), PORTION):
            self.check()
            some = np.arange(k, min(k + PORTION, len(outline.data)))
            piece = some[outline.straight[some]]
            if len(piece):
                x0, along, normal = (outline.data[piece, c:c + 2] for c in (0, 2, 4))
                size, base, high = (part.sum(1)[:, None] for part in (along ** 2, x0 * along, x0 * normal))
                keep(piece, (along @ ends.T - base) / size, (normal @ ends.T - high) / 2, True)
                angle = np.arctan2(normal[:, 1], normal[:, 0])[:, None]
                keep_arcs(piece, (along @ C.T - base) / size, normal @ C.T - high, angle)
            piece = some[~outline.straight[some]]
            if not len(piece):
                continue
            c, (r0, begin, turn, side) = outline.data[piece, :2], outline.data[piece, 2:].T[:, :, None]

            def fraction(angle):
                return ((angle - begin) * np.sign(turn)) % math.tau / np.abs(turn)

            def polar(points):
                w = points - c[:, None]
                return np.hypot(w[:, :, 0], w[:, :, 1]), np.arctan2(w[:, :, 1], w[:, :, 0])

            far, angle = polar(ends[None])
            keep(piece, fraction(angle), side * (far - r0) / 2, far > 1e-9)
            far, angle = polar(C[None])
            for sense in (1, -1):
                at = angle + (0.0 if sense > 0 else math.pi)
                keep_arcs(piece, np.where(far > 1e-9, fraction(at), -1.0), side * (sense * far - r0),
                          at + np.where(side > 0, 0.0, math.pi))
            u = ((c[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-30)
            far, angle = polar(a[None] + u[:, :, None] * d[None])       # (the nearest point of a line)
            keep(piece, fraction(angle), side * (far - r0) / 2, (u > 0) & (u < 1) & (side > 0) & (far > 1e-9))
        return tuple(np.concatenate(part) for part in zip(*found))


# ── the walk along an outline ─────────────────────────────────────────────────
# A chain is a list of moves ((x, y, r) end, None | (cx, cy, ccw)); the first one is only the start point. r is the
# radius of the circle there: the deeper the tool, the larger.
class _Walk:
    """The centres of the largest circles along one outline of a region. The last point is the first one again."""

    def __init__(self, segs, sites, cap):
        self.outline, self.sites, self.cap = _Outline(segs), sites, cap
        self._refine()
        self._begin()
        self._leave_out_flat_corners()

    def _solve(self, piece, f):
        P, N = self.outline.points(piece, f)
        r = self.sites.largest_circles(P, N, self.cap)
        return P, P + N * r[:, None], r

    def _refine(self):
        """Points so close together that straight moves between them are good enough. The even ones only find what gets
        wide or narrow slowly; a small island or a corner beside a long arc shows in the narrow places."""
        outline, cap = self.outline, self.cap
        lengths, sweeps, radii = outline.lengths, outline.data[:, 4], outline.data[:, 2]
        numbers = np.maximum(np.ceil(lengths / 0.5), np.where(outline.straight, 1, np.ceil(np.abs(sweeps) / 0.35)))
        numbers = np.maximum(numbers, 1).astype(int)
        piece = np.repeat(np.arange(len(numbers)), numbers + 1)
        f = np.concatenate([np.linspace(0, 1, n + 1) for n in numbers.tolist()])
        P, C, R = self._solve(piece, f)

        def before(some, at):
            """Number of the point before a place."""
            return np.searchsorted(2.0 * piece + f, 2.0 * some + at, side="right") - 1

        def bound(some, at):
            k = before(some, at)
            return np.minimum(R[k], R[np.minimum(k + 1, len(R) - 1)]) - TOUCH

        places = self.sites.narrow_places(outline, cap, bound)
        while len(places[0]):                                # (ends: every turn at least one of them is used up)
            order = np.lexsort((places[2], before(*places[:2])))       # in every gap the narrowest one
            k = before(places[0][order], places[1][order])
            first = np.r_[True, k[1:] != k[:-1]]
            k, some, at = k[first] + 1, places[0][order[first]], places[1][order[first]]
            P1, C1, R1 = self._solve(some, at)
            piece, f = np.insert(piece, k, some), np.insert(f, k, at)
            P, C, R = np.insert(P, k, P1, 0), np.insert(C, k, C1, 0), np.insert(R, k, R1)
            rest = order[~first]
            rest = rest[places[2][rest] < bound(places[0][rest], places[1][rest])]
            places = tuple(part[rest] for part in places)
        size = np.where(outline.straight, lengths,
                        np.maximum(np.abs(sweeps) * np.maximum(radii, min(cap, 5.0)), 1e-9))
        open_ = np.ones(len(f), bool)                        # the stretch from here to the next point needs a look
        for _ in range(18):
            same = np.append(piece[1:] == piece[:-1], False)
            wide = np.append(np.diff(f), 0) * size[piece] > 4e-4
            capped = R >= cap - 1e-9
            after = np.roll(capped, -1)
            k = np.flatnonzero(open_ & same & wide)
            if not len(k):
                break
            middle = (f[k] + f[k + 1]) / 2
            P1, C1, R1 = self._solve(piece[k], middle)
            off = np.hypot(np.hypot(*(C1 - (C[k] + C[k + 1]) / 2).T), R1 - (R[k] + R[k + 1]) / 2)
            # (at the limit all along it is a line or an arc of its own: no points needed)
            bad = (off > 0.4 * WALK_TOL) & ~(capped[k] & after[k] & (R1 >= cap - 1e-9)) | (capped[k] != after[k])
            open_[k[~bad]] = False
            k = k[bad]
            if not len(k):
                break
            at, middle = k + 1, middle[bad]
            piece, f, open_ = np.insert(piece, at, piece[k]), np.insert(f, at, middle), np.insert(open_, at, True)
            P, C, R = np.insert(P, at, P1[bad], 0), np.insert(C, at, C1[bad], 0), np.insert(R, at, R1[bad])
        self.P, self.C, self.R, self.piece, self.f = P, C, R, piece, f

    def _begin(self):
        """In a corner of the region when it has one, else where the groove is shallowest."""
        corners = self.outline.corners
        first = int(np.flatnonzero(self.piece == corners[0])[0]) if corners else int(np.argmin(self.R))
        order = np.r_[first:len(self.R), 0:first + 1]
        for name in ("P", "C", "R", "piece", "f"):
            setattr(self, name, getattr(self, name)[order])
        self.R = np.minimum(self.R, self.sites.distance(self.C, self.R))
        self.capped = self.R >= self.cap - 3 * TOUCH         # (only now: the circle may be smaller than it seemed)

    def _leave_out_flat_corners(self):
        """Without the runs into corners so blunt that nothing worth it stays there: all of the outline between two
        points of the walk is within CORNER of the circle at the first one, and the walk comes back to it."""
        C, R, P, n = self.C, self.R, self.P, len(self.R)
        keep, i = [0], 0
        while i < n - 1:
            j, stop = i + 1, min(n, i + 400)
            away = np.hypot(*(P[i + 1:stop] - C[i]).T) - R[i] > CORNER
            end = i + 1 + (int(np.argmax(away)) if away.any() else stop - i - 1)      # the first one too far away
            if end - 1 > j:
                gap = np.hypot(np.hypot(*(C[i + 1:end] - C[i]).T), R[i + 1:end] - R[i])
                back = np.flatnonzero(gap < max(0.3 * CORNER, 0.2 * WALK_TOL))
                if len(back) and back[-1] > 0:
                    j = i + 1 + int(back[-1])
            keep.append(j)
            i = j
        for name in ("P", "C", "R", "piece", "f", "capped"):
            setattr(self, name, getattr(self, name)[keep])

    def chain(self):
        """The walk as moves: at the limit exact lines and arcs of the offset outline, else straight within WALK_TOL."""
        C, R, capped, n = self.C, self.R, self.capped, len(self.R)
        out, i = [((*C[0], R[0]), None)], 0
        while i < n - 1:
            j = i + 1
            if capped[i] and capped[j]:
                while j + 1 < n and capped[j + 1] and self.piece[j + 1] == self.piece[i] and self.f[j + 1] >= self.f[j]:
                    j += 1
                out += self._arc(i, j) or [((*C[j], R[j]), None)]
            else:
                while j + 1 < n and not (capped[j] and capped[j + 1]):
                    j += 1
                Q = np.column_stack((C[i:j + 1], R[i:j + 1]))
                out += [(tuple(Q[k]), None) for k in _simplify(Q, WALK_TOL)[1:]]
            i = j
        clean = [out[0]]
        for move in out[1:]:
            if math.dist(move[0], clean[-1][0]) > 1e-4:
                clean.append(move)
        return clean

    def _arc(self, i, j):
        """Moves around the centre of the piece on which the points i .. j lie; [] when that is no arc."""
        C, R, k = self.C, self.R, self.piece[i]
        x, y, _, _, whole, _ = self.outline.data[k]
        if self.piece[j] != k or self.outline.straight[k]:
            return []
        r = math.dist(C[i], (x, y))
        if r <= 0.01 or abs(math.dist(C[j], (x, y)) - r) > 1e-4:
            return []
        part = self.f[j] - self.f[i]
        sweep = whole * (part if part >= 0 else part + 1.0)
        n = max(1, int(math.ceil(abs(sweep) / math.radians(179))))
        start = math.atan2(C[i][1] - y, C[i][0] - x)
        ends = [(x + r * math.cos(start + sweep * q / n), y + r * math.sin(start + sweep * q / n)) for q in range(1, n)]
        return [((*end, R[j]), (x, y, sweep > 0)) for end in ends + [C[j]]]


def _simplify(Q, tol):
    """Numbers of the points of a polyline that are needed to stay within tol (Douglas-Peucker)."""
    keep = np.zeros(len(Q), bool)
    keep[[0, -1]] = True
    stack = [(0, len(Q) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, w = Q[b] - Q[a], Q[a + 1:b] - Q[a]
        length = float(d @ d)
        t = np.clip(w @ d / length, 0, 1) if length > 1e-18 else np.zeros(len(w))
        off = np.sqrt(((w - t[:, None] * d) ** 2).sum(1))
        k = int(np.argmax(off))
        if off[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.flatnonzero(keep)


def _guarded(chain, sites, slack=0.004):
    """A move between two good points can come too close to the outline in between (near a corner the true way is a
    parabola): puts points in where the circle would reach over it by more than `slack`. An arc that does is made of
    straight moves first."""
    done = [False] * len(chain)                              # (moves that are good, the first one is none)
    done[0] = True
    for _ in range(40):
        rows = [_sampled(chain[k - 1][0], chain[k], 0.25, 8) for k in range(1, len(chain)) if not done[k]]
        if not rows:
            break
        Q = np.vstack(rows)
        room = np.minimum(sites.distance(Q[:, :2], Q[:, 2] + 0.05), Q[:, 2] + 0.05)
        out, good, at = chain[:1], [True], 0
        for k in range(1, len(chain)):
            if not done[k]:
                q = rows.pop(0)
                free = room[at:at + len(q)]
                at += len(q)
                over = (q[:, 2] - free)[:-1]                 # (its end is a point of the walk)
                worst = int(over.argmax())
                if over[worst] > slack and chain[k][1] is None:
                    out.append(((*q[worst, :2].tolist(), float(free[worst])), None))
                    good.append(False)
                elif over[worst] > slack:
                    start, radius = chain[k - 1][0], math.dist(chain[k][0][:2], chain[k][1][:2])
                    q = np.vstack((start, _sampled(start, chain[k], math.sqrt(8 * radius * 1e-3))))
                    q[1:-1, 2] = np.minimum(q[1:-1, 2], sites.distance(q[1:-1, :2], q[1:-1, 2]))
                    more = [(tuple(p), None) for p in q[1:].tolist()]
                    out, good = out + more, good + [False] * len(more)
                    continue
                done[k] = over[worst] <= slack
            out.append(chain[k])
            good.append(done[k])
        chain, done = out, good
    return chain


def _sampled(start, move, step=0.1, least=1):
    """Points along a move of a chain, without its start: not farther from each other than step, `least` at least."""
    (x, y, r), arc = move
    if arc is None:
        n = max(least, int(math.ceil(math.dist(start[:2], (x, y)) / step)))
        return np.array(start) + (np.array((x, y, r)) - np.array(start)) * (np.arange(1, n + 1)[:, None] / n)
    cx, cy, ccw = arc
    sign, radius = 1 if ccw else -1, math.hypot(x - cx, y - cy)
    a = math.atan2(start[1] - cy, start[0] - cx)
    sweep = sign * ((sign * (math.atan2(y - cy, x - cx) - a)) % math.tau)
    n = max(least, int(math.ceil(abs(sweep) * radius / step)), int(math.ceil(abs(sweep) / 0.2)))
    turn = a + sweep * np.arange(1, n + 1) / n
    return np.column_stack((cx + radius * np.cos(turn), cy + radius * np.sin(turn), np.full(n, r)))


def _length(chain):
    return sum(math.dist(p[0][:2], q[0][:2]) for p, q in zip(chain, chain[1:]))


def _once(chains, check=lambda: None):
    """Every groove is walked along both of its sides: takes the second time out. Moves that are cut already stay as a
    link when they are shorter than HOP, else the chain ends there and a new one begins behind it. check() raises when
    the user has cancelled."""
    done, count, out = np.zeros((1024, 6)), 0, []            # done: straight pieces cut so far, x y r of both ends

    def is_known(q):
        low, high = q.min(0) - KNOWN_TOL, q.max(0) + KNOWN_TOL
        E = done[:count]
        E = E[(np.maximum(E[:, 0], E[:, 3]) >= low[0]) & (np.minimum(E[:, 0], E[:, 3]) <= high[0]) &
              (np.maximum(E[:, 1], E[:, 4]) >= low[1]) & (np.minimum(E[:, 1], E[:, 4]) <= high[1])]
        if not len(E):
            return False
        q = q[1:-1] if len(q) > 2 else (q[:1] + q[1:]) / 2
        p, d = E[:, :3], E[:, 3:] - E[:, :3]
        w = q[:, None] - p
        t = np.clip((w[:, :, :2] * d[:, :2]).sum(2) / np.maximum((d[:, :2] ** 2).sum(1), 1e-18), 0, 1)
        off = w - t[:, :, None] * d                          # (cut deeper there is just as good)
        return bool(((np.hypot(off[:, :, 0], off[:, :, 1]) < KNOWN_TOL) & (off[:, :, 2] < KNOWN_TOL)).any(1).all())

    for chain in chains:
        check()
        if len(chain) == 1:                                  # a dot: straight down
            chain = chain * 2
        known = []
        for a, move in zip(chain, chain[1:]):
            q = np.vstack((np.array([a[0]]), _sampled(a[0], move)))
            known.append(is_known(q))
            if not known[-1]:
                pieces = np.hstack((q[:-1], q[1:]))
                while count + len(pieces) > len(done):
                    done = np.vstack((done, np.zeros_like(done)))
                done[count:count + len(pieces)] = pieces
                count += len(pieces)
        run, k, n = None, 0, len(known)
        while k < n:
            j = k
            while j < n and known[j] == known[k]:
                j += 1
            if not known[k]:
                run = (run or [(chain[k][0], None)]) + chain[k + 1:j + 1]
            elif run is not None and j < n and _length(chain[k:j + 1]) < HOP:
                run += chain[k + 1:j + 1]
            elif run is not None:
                out.append(run)
                run = None
            k = j
        if run is not None:
            out.append(run)
    return out


# ── edges and chamfers of the part ────────────────────────────────────────────
def _edges_of(chains):
    """(n, 4) straight pieces of chains of segments."""
    out = []
    for segs in chains:
        P = np.array([p for seg in segs for p in paths._sample(seg)] + [segs[-1]["b"]], float)
        out.append(np.hstack((P[:-1], P[1:])))
    return np.vstack(out) if out else np.zeros((0, 4))


def _near(points, edges):
    """Which of the points lie on the edges?"""
    return paths._to_edges(points, edges, NEAR) <= NEAR


def _on_segment(seg, f):
    """Points and directions of travel at the fractions f of a segment."""
    if seg["kind"] == "line":
        a, d = np.array(seg["a"], float), np.array(seg["b"], float) - seg["a"]
        return a + f[:, None] * d, np.tile(d / max(math.hypot(*d), 1e-12), (len(f), 1))
    (cx, cy), sweep = seg["c"], paths._sweep(seg)
    angle = math.atan2(seg["a"][1] - cy, seg["a"][0] - cx) + sweep * f
    x, y = np.cos(angle), np.sin(angle)
    return np.column_stack((cx + seg["r"] * x, cy + seg["r"] * y)), np.column_stack((-y, x)) * math.copysign(1.0, sweep)


class _Edge:
    """One rim of a level face of the part, in stretches of at most EDGE_STEP.

    z, path: its height and its line, material on the left; s: ends of the stretches along it, points: there; for every
    stretch middle: a point, into: direction into the part, wall (see upper_edges): how far the part goes down upright
    beside it (0: it does not go down there, a wall stands on it)."""

    def __init__(self, z, path):
        self.z, self.path = float(z), path
        s, points, middle, along = [0.0], [], [], []
        for seg, start, length in zip(path.segs, path.starts, path.lens):
            if length > 1e-9:
                n = max(1, int(math.ceil(length / EDGE_STEP)))
                ends = np.arange(n + 1) / n
                p, t = _on_segment(seg, (ends[1:] + ends[:-1]) / 2)
                middle.append(p)
                along.append(t)
                points.append(_on_segment(seg, ends)[0][:-1])
                s += (start + length * ends[1:]).tolist()
        self.s, self.middle, along = np.array(s), np.vstack(middle), np.vstack(along)
        self.points = np.vstack(points + [points[0][:1]])
        self.into = np.column_stack((-along[:, 1], along[:, 0]))
        self.lengths, self.wall = np.diff(self.s), None

    def runs(self, mask):
        """[[s0, s1], ...] of the marked stretches; one over the end of the path begins below 0."""
        change = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
        out = [[float(self.s[a]), float(self.s[b])] for a, b in zip(change[0::2], change[1::2])]
        if len(out) > 1 and out[0][0] < 1e-9 and out[-1][1] > self.path.length - 1e-9:
            out[0][0] = out.pop()[0] - self.path.length
        return out

    def spread(self, mask, reach):
        """A mask of stretches, wider by `reach` on both sides of every marked one. Those are only looked at in places:
        what is wrong there can go on to the next place, all of a stretch farther."""
        if not mask.any() or mask.all():
            return mask
        middle, length = (self.s[1:] + self.s[:-1]) / 2, self.s[-1]
        at = middle[mask]
        at = np.sort(np.concatenate((at - length, at, at + length)))
        k = np.clip(np.searchsorted(at, middle), 1, len(at) - 1)
        near = np.minimum(np.abs(at[k] - middle), np.abs(middle - at[k - 1]))
        return mask | (near <= reach + 1.5 * EDGE_STEP)


def upper_edges(g):
    """[_Edge]: the rims of all faces of the part that are level and look up, highest first. Kept in g."""
    if g.cone_edges is None:
        edges = [_Edge(z, path) for z, region in g.level_regions() for path in region.paths()]
        if edges:                                            # (all at once: that is much faster)
            H = g.top_heights(*np.vstack([edge.middle - EDGE_BESIDE * edge.into for edge in edges]).T)
            H = np.where(np.isfinite(H), H, float(g.low[2]))
            for edge, beside in zip(edges, np.split(H, np.cumsum([len(edge.middle) for edge in edges])[:-1])):
                edge.wall = np.where(edge.z - beside < 1e-3, 0.0, edge.z - beside)
        g.cone_edges = edges
    return g.cone_edges


def modelled_chamfers(g):
    """[{"low", "high": heights of the rims, "tan": width per height, "lower", "upper": (n, 4) straight pieces of the
    rims, "faces": (n, 3, 2) its triangles seen from above, "ends": (n, 4) their outer edges that belong to no rim, the
    chamfer to the left}]: the chamfers the part has. Kept in g."""
    if g.cone_chamfers is None:
        g.cone_chamfers = _find_chamfers(g)
    return g.cone_chamfers


def _find_chamfers(g, least=math.radians(8)):
    """Sloping triangles that belong together (_strips), have one slope and their corners on two heights, a level face
    above and an upright wall below: so a strip of a rounded edge is none, nor is a side of the part that slopes all the
    way down to its bottom or is higher than a cone can be. Works on the mesh alone and finds the same in a solid of the
    project, a STEP file and an STL file."""
    V, T, N, area = g.V, g.T, g._normal, g._area
    steep = np.arccos(np.clip(N[:, 2], -1, 1))                # 0 = level, 90 degrees = a wall
    ids = np.flatnonzero((steep > least) & (steep < math.pi / 2 - least) & (area > 1e-10))
    if not len(ids):
        return []

    def edges_of(triangles):
        """Edges of triangles (three rows one after the other) and a number for each that is the same in both of its
        directions."""
        E = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        return E, E.min(1).astype(np.int64) * len(V) + E.max(1)

    _, every = edges_of(T)
    order = np.argsort(every, kind="stable")
    every, owner = every[order], np.tile(np.arange(len(T)), 3)[order]

    def beside(code, triangle):
        """The triangles on the other side of edges, -1 where there is none."""
        first = np.searchsorted(every, code)
        second = np.minimum(first + 1, len(every) - 1)
        out = np.where(owner[first] != triangle, owner[first], owner[second])
        return np.where((every[first] == code) & (every[second] == code) & (out != triangle), out, -1)

    E, code = edges_of(T[ids])
    other = beside(code, np.tile(ids, 3))
    label = _strips(g, ids, E, other, steep, least)
    out = []
    for number in np.unique(label):
        tri = ids[label == number]
        z = V[T[tri]][:, :, 2]
        low, high = float(z.min()), float(z.max())
        if not 0.02 <= high - low <= HIGHEST:
            continue
        mean = float((steep[tri] * area[tri]).sum() / area[tri].sum())
        if (area[tri] * (np.abs(steep[tri] - mean) > math.radians(10))).sum() > 0.02 * area[tri].sum():
            continue                                         # a rounded edge
        E, code = edges_of(T[tri])
        _, first, count = np.unique(code, return_index=True, return_counts=True)
        lone = first[count == 1]
        rim, z = V[E[lone]], V[E[lone]][:, :, 2]
        # (where strips meet or end there are a few corners in between: most of the rim has to be at the two heights)
        size, tol = np.linalg.norm(rim[:, 1] - rim[:, 0], axis=1), max(2e-3, 0.02 * (high - low))
        lower, upper = ((np.abs(z - height) < tol).all(1) for height in (low, high))
        if min(size[lower].sum(), size[upper].sum()) < 0.25 * size.sum():
            continue
        other = beside(code[lone], np.tile(tri, 3)[lone])
        tilt = np.where(other >= 0, steep[other], np.nan)
        # (a chamfer can run on beyond the corner of a pocket: there it lies in a notch, and the wall at its foot goes up)
        inner, outer = upper & (tilt < least), \
            lower & (np.abs(tilt - math.pi / 2) < least) & (V[T[other]][:, :, 2].min(1) < low - tol)
        if size[inner].sum() < 0.5 * size[upper].sum() or size[outer].sum() < 0.5 * size[lower].sum():
            continue
        # width per height from the area of the strip seen from above and from the side
        flat, wall = (float((area[tri] * f).sum()) for f in (N[tri, 2], np.sin(steep[tri])))
        foot = rim[outer][:, :, :2].reshape(-1, 4)
        out.append({"low": low, "high": high, "tan": flat / wall, "lower": foot,
                    "upper": _over_the_foot(rim[inner][:, :, :2].reshape(-1, 4), foot, (high - low) * flat / wall),
                    "faces": V[T[tri]][:, :, :2], "ends": rim[~inner & ~outer][:, :, :2].reshape(-1, 4)})
    return out


def _over_the_foot(rim, foot, width):
    """The pieces of the upper rim of a chamfer that have its lower rim `width` beside them: only there it is cut, what is
    left of the rim is an edge without a chamfer. (Where two chamfers meet in the corner of a pocket the upper rim is
    longer, and no tool comes into the corner.)"""
    out, far = [], 1.45 * width + 0.02
    for x0, y0, x1, y1 in rim.tolist():
        count = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / EDGE_STEP)))
        P = np.array((x0, y0)) + np.outer(np.arange(count + 1) / count, (x1 - x0, y1 - y0))
        here = paths._to_edges((P[1:] + P[:-1]) / 2, foot, far) <= far
        if here.all():                                       # (as it is: its ends lie on the true curve)
            out.append((x0, y0, x1, y1))
        else:
            out += np.hstack((P[:-1], P[1:]))[here].tolist()
    return np.array(out, float).reshape(-1, 4)


def _strips(g, ids, E, other, steep, least, jump=math.radians(15)):
    """Number of the strip for each of the sloping triangles `ids`. E: their edges, other: the triangle beside each of
    them (-1: none), steep: the slope of all triangles.
    Two chamfers that meet at a corner share a line there. They are one only when they begin and end at the same heights:
    of a narrow one beside a wide one the tool has to cut its own depth. So first the triangles of one plane belong
    together, then planes with the same rims. A plane that has no rim of its own over a wall is a remnant that something
    cut out of a chamfer: it belongs to its neighbour when it does not reach beyond the rims of that."""
    place = np.full(len(g.T), -1)
    place[ids] = np.arange(len(ids))
    a, b = np.tile(np.arange(len(ids)), 3), np.where(other >= 0, place[other], -1)
    normal, z = g._normal[ids], g.V[:, 2]
    size = np.linalg.norm(g.V[E[:, 1]] - g.V[E[:, 0]], axis=1)
    alike = np.flatnonzero(b >= 0)
    flat = alike[(normal[a[alike]] * normal[b[alike]]).sum(1) > math.cos(SAME_PLANE)]
    plane = paths.connected_labels(len(ids), a[flat], b[flat])
    plane = np.unique(plane, return_inverse=True)[1].reshape(-1)
    count = int(plane.max()) + 1
    low, high, area = np.full(count, np.inf), np.full(count, -np.inf), np.zeros(count)
    np.minimum.at(low, plane, z[g.T[ids]].min(1))
    np.maximum.at(high, plane, z[g.T[ids]].max(1))
    np.add.at(area, plane, g._area[ids])
    lean = np.zeros(count)
    np.add.at(lean, plane, steep[ids] * g._area[ids])
    lean /= area
    # the rim over the wall: level edges at the lowest height of the plane, the wall goes down from there
    own, tol = plane[a], np.maximum(2e-3, 0.02 * (high - low))
    over = (other >= 0) & (np.abs(steep[other] - math.pi / 2) < least) & \
        (np.abs(z[E] - low[own][:, None]) < tol[own][:, None]).all(1) & (z[g.T[other]].min(1) < low[own] - tol[own])
    rim = np.bincount(own[over], size[over], count) > 0.01
    middle = np.zeros((count, 2))
    np.add.at(middle, plane, normal[:, :2] * g._area[ids][:, None])
    middle /= np.maximum(np.hypot(*middle.T), 1e-12)[:, None]          # (in which direction it leans)
    p, q, shared = own[alike], plane[b[alike]], size[alike]
    p, q, shared = p[p != q], q[p != q], shared[p != q]
    # (the facets of a round one may lean a little more or less, when its two rims have different corners)
    smooth = (middle[p] * middle[q]).sum(1) > math.cos(MOST_TURN)
    like, near = np.abs(lean[p] - lean[q]) < np.where(smooth, jump, SAME_SLOPE), np.maximum(tol[p], tol[q])
    # the remnants, one after the other: every one gets the heights of the neighbour with the longest line in common
    fits = ~rim[p] & smooth & like
    order = np.flatnonzero(fits)[np.argsort(-shared[fits], kind="stable")].tolist()
    before = -1
    while rim.sum() != before:
        before = rim.sum()
        for k in order:
            i, j = p[k], q[k]
            if not rim[i] and rim[j] and low[i] > low[j] - near[k] and high[i] < high[j] + near[k]:
                low[i], high[i], rim[i] = low[j], high[j], True
    same = like & rim[p] & rim[q] & (np.abs(low[p] - low[q]) < near) & (np.abs(high[p] - high[q]) < near)
    return paths.connected_labels(count, p[same], q[same])[plane]


def edge_lines(g):
    """[(n, 2, 3)] for the picture: the stretches of upper_edges() beside which the part goes down, and the upper rims
    of the chamfers the part has."""
    out = []
    for edge in upper_edges(g):
        P = np.column_stack((edge.points, np.full(len(edge.points), edge.z)))
        lines = np.stack((P[:-1], P[1:]), axis=1)[edge.wall > 0]
        if len(lines):
            out.append(lines)
    for chamfer in modelled_chamfers(g):
        rim = chamfer["upper"].reshape(-1, 2, 2)
        out.append(np.concatenate((rim, np.full((len(rim), 2, 1), chamfer["high"])), axis=2))
    return out


# ── where the tool must not go, where the material begins ─────────────────────
def _heights(g, low, up, tool):
    """(heights to compare the cone with the part at, what to add to them for its radius). Between two heights of its
    corners the outline of the part runs straight and so does the cone: just below each of them is the worst place. A
    curved part has too many: even steps, each with the radius of its upper end."""
    z = np.unique(np.round(g.V[:, 2], 3))
    z = z[(z > low + 2e-3) & (z <= up + 1e-3)]
    if len(z) <= MOST_HEIGHTS:
        return sorted({low + 1e-3, *(z - 1e-3).tolist()}), 0.0
    step = 0.1 / paths.cone_slope(tool) if tool["kind"] == "vbit" else 0.1
    flats = [v - 1e-3 for v, _ in g.level_regions() if low + 2e-3 < v <= up + 1e-3]
    return sorted({low + 1e-3, *np.arange(low + step, up, step).tolist(), *flats}), step


def keep_out(g, tip_z, tool, own, also=(), zone=None, known=None):
    """Region in which the centre of a tool with its tip at tip_z may not be: the part at every height v without own(v),
    grown by the radius of the tool there. own(v): what this operation takes away; also: heights to look at because of
    it (above and below it the part is full again).
    zone: only this region is of interest. known: a dictionary that keeps what does not change from call to call (as
    long as own(v) gives the same object)."""
    full, known = 0.5 * float(tool["diameter"]), {} if known is None else known
    flutes = _flutes(tool, paths.cone_height(tool))
    reach = paths.cone_height(tool) if tool["kind"] == "vbit" else _flutes(tool, full)
    up = min(tip_z + reach, float(g.high[2]) + 1.0)
    z, more = _heights(g, tip_z, up, tool)
    # (the shank begins just above the end of the flutes: a part that ends right there does not touch it)
    z = [*z, up + 5e-4, tip_z + min(flutes, reach) + 5e-4, *(v for v in also if tip_z < v < up)]
    out = []
    for v in sorted({round(float(v), 6) for v in z if v > tip_z}):
        size = min(_radius(tool, v + more - tip_z), full) - SLACK
        if v - tip_z > flutes - 4e-4:                        # (just below the end of the flutes they still cut)
            size = full + SHANK_GAP
        if size <= 0:
            continue
        part, taken, key = g.region_above(v), own(v), (v, size)
        if key not in known or known[key][0] is not part or known[key][1] is not taken:
            rest = part if taken.empty else part.minus(taken).without_slivers(SLIVER)
            known[key] = part, taken, (rest if zone is None else rest.meet(zone)).offset(size, exact=False)
        out.append(known[key][2])
    return Region.union(out)


class _Start:
    """Knows where the material begins for an operation: at the height that counts for every operation, or at the
    floor of a Pocket before this one when it has cleared all of the region the tool covers."""

    def __init__(self, job, op, g, log):
        self.top, self.floors = paths.operation_top(job, op, g, log), []       # floors: [(height, region cleared)]
        for pocket, tool in paths.pockets_before(job, op):
            try:
                plans = paths._pocket_plans(job, pocket, g, paths._Log())
            except CamError:
                continue
            r, leave = 0.5 * float(tool["diameter"]), paths._allowance(pocket, "stock_to_leave")
            for plan in plans:
                if plan.open is None:
                    cleared = plan.floor.offset(-(r + leave)).offset(r)
                else:
                    cleared = plan.open.minus(g.region_above(plan.bottom + 1e-3)).offset(r)
                self.floors.append((plan.bottom + paths._allowance(pocket, "floor_allowance"), cleared))

    def height(self, swath, level):
        """Above the region swath(), never below `level`."""
        top = self.top
        for floor, cleared in self.floors:
            if max(floor, level) < top - 1e-6 and swath().minus(cleared).area < 1e-4:
                top = max(floor, level)
        return top


def _slopes_between(g, low, high):
    """Has the part a sloping face that looks up between two heights? Beside a chamfer it begins as narrow as a hair:
    what the cone would take of it is seen at none of the heights of its corners."""
    z, up = g.V[:, 2][g.T], g._normal[:, 2]
    return bool(((up > 0.01) & (up < 0.9999) & (z.min(1) < high - 1e-3) & (z.max(1) > low + 1e-3)).any())


def _stock_in_the_way(log, over, deep, flutes):
    """Is there so much stock over the part that a cone cannot do it, whose tip goes `deep` below the top of the stock?
    Then it says so."""
    if over < 0.005 or deep <= flutes + 0.01:
        return False
    log.add("error", "stock", f"{over:.3g} mm of stock lies above it, so the tip goes {deep:.2f} mm deep into the "
                              f"material: the cutting edges of this tool are only {flutes:.3g} mm long. Put a Face "
                              "operation before this one, or set Above Z+ under Stock to 0 when your material is as "
                              "thick as the part.")
    return True


# ── chamfer ───────────────────────────────────────────────────────────────────
def _picked(job, op, g, log):
    """What the references mean: ([_Edge], for each of them the mask of its picked stretches, chamfers of the part)."""
    edges, chamfers = upper_edges(g), modelled_chamfers(g)
    masks, own = [np.zeros(len(edge.wall), bool) for edge in edges], set()

    def on(rim, line):
        """Which pieces of a rim lie on the line? (A mesh has facets: their corners lie on a circle, their middles do
        not.)"""
        return _near(rim[:, :2], line) & _near(rim[:, 2:], line)

    for ref in op.get("geometry") or ():
        if ref.get("kind") == "edges":
            masks, own = [np.ones(len(mask), bool) for mask in masks], set(range(len(chamfers)))
            continue
        try:
            found = g.resolve(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        kind, hit = found["kind"], False
        region = found["region"] if kind != "hole" else Region.from_circles([(*found["c"], found["d"] / 2.0)])
        if kind == "outline":                                # (around the part, as for a Profile: not the holes in it)
            region = region.filled()
        line = _edges_of(region.loops)

        def along(wanted):
            """Picks the edges on this line whose height is wanted."""
            some = False
            for edge, mask in zip(edges, masks):
                if wanted(edge.z):
                    here = _near(edge.middle, line) & (edge.wall > 0)
                    mask |= here
                    some |= bool(here.any())
            return some

        if kind == "face":                                   # its own rims, where the part goes down there
            hit = along(lambda z: abs(z - found["z"]) < 0.01)
            for k, chamfer in enumerate(chamfers):
                if abs(chamfer["high"] - found["z"]) < 0.01 and on(chamfer["upper"], line).any():
                    own.add(k)
                    hit = True
        if not hit:                                          # a contour, or the walls around the floor of a pocket
            def above(z):
                return kind != "face" or z > found["z"] + 0.01
            hit = along(above)
            for k, chamfer in enumerate(chamfers):
                if above(chamfer["high"]) and any(
                        on(chamfer[rim], line).mean() > 0.5 for rim in ("lower", "upper")):
                    own.add(k)
                    hit = True
        if not hit:
            what = {"sketch": lambda: paths._sketch_label(ref), "face": lambda: "the picked face",
                    "hole": lambda: f"the hole at x {found['c'][0]:.2f} y {found['c'][1]:.2f}",
                    "outline": lambda: "the outline of the part"}[kind]()
            log.add("error", "geometry", f"No upper edge of the part runs along {what}: there is nothing to chamfer.")
    return edges, masks, [chamfers[k] for k in sorted(own)]


def _across(points, into, edges, far):
    """Thickness of a wall at points of its edge: the way along `into` to an edge that looks to the other side, inf
    where there is none nearer than `far`."""
    out = np.full(len(points), np.inf)
    if not len(edges):
        return out
    a, d = edges[:, :2], edges[:, 2:] - edges[:, :2]
    normal = np.column_stack((-d[:, 1], d[:, 0])) / np.maximum(np.hypot(*d.T), 1e-12)[:, None]     # into the part
    low, high = np.minimum(a, a + d), np.maximum(a, a + d)
    for k in range(0, len(points), 256):
        p, n = points[k:k + 256], into[k:k + 256]
        near = np.flatnonzero((high >= p.min(0) - far).all(1) & (low <= p.max(0) + far).all(1))
        if not len(near):
            continue
        w, e = a[near][None] - p[:, None], d[near][None]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = n[:, None, 0] * e[:, :, 1] - n[:, None, 1] * e[:, :, 0]
            t = (w[:, :, 0] * e[:, :, 1] - w[:, :, 1] * e[:, :, 0]) / cross
            u = (w[:, :, 0] * n[:, None, 1] - w[:, :, 1] * n[:, None, 0]) / cross
        good = (np.abs(cross) > 1e-12) & (t > 0.01) & (t < far) & (u >= -1e-6) & (u <= 1 + 1e-6) & \
            (n @ normal[near].T < OPPOSITE)
        out[k:k + 256] = np.where(good, t, np.inf).min(1)
    return out


def _onto(lines, outline, far=paths.MAX_SAG):
    """Lines along the facets of a mesh (chains of one straight segment) put on the outline of the part, which has the
    true curves again: with facets as wide as those of a coarse file they are some tenths of a millimetre beside it."""
    E = _edges_of(lines)
    length = np.hypot(*(E[:, 2:] - E[:, :2]).T)
    f = np.arange(9)[:, None] / 8
    P = (E[:, None, :2] + (E[:, None, 2:] - E[:, None, :2]) * f).reshape(-1, 2)
    a, d = outline[:, :2], outline[:, 2:] - outline[:, :2]
    low, high = np.minimum(a, a + d) - far, np.maximum(a, a + d) + far
    Q = P.copy()
    for k in range(0, len(P), 128):
        p = P[k:k + 128]
        near = np.flatnonzero((high >= p.min(0)).all(1) & (low <= p.max(0)).all(1))
        if not len(near):
            continue
        w = p[:, None] - a[near]
        t = np.clip((w * d[near]).sum(2) / np.maximum((d[near] ** 2).sum(1), 1e-30), 0.0, 1.0)
        foot = a[near] + d[near] * t[:, :, None]
        off = np.hypot(*(p[:, None] - foot).transpose(2, 0, 1))
        best = off.argmin(1)
        good = off[np.arange(len(p)), best] <= np.minimum(far, 0.2 * np.repeat(length, 9)[k:k + 128])
        Q[k:k + 128][good] = foot[np.arange(len(p)), best][good]
    Q = Q.reshape(-1, 9, 2)
    out = []
    for line, q, p in zip(lines, Q, P.reshape(-1, 9, 2)):
        if np.abs(q - p).max() < 2e-3:
            out.append(line)
        else:
            out.append([{"kind": "line", "a": tuple(u), "b": tuple(v)} for u, v in zip(q.tolist(), q[1:].tolist())
                        if math.dist(u, v) > 1e-6] or line)
    return out


def _groups(P, size):
    """Number of the group for every point: points in neighbouring squares of this size belong together."""
    cell = np.floor(P / size).astype(np.int64)
    cell -= cell.min(0) - 1
    row = int(cell[:, 1].max()) + 2
    square, number = np.unique(cell[:, 0] * row + cell[:, 1], return_inverse=True)
    a, b = [], []
    for step in (1, row - 1, row, row + 1):
        k = np.searchsorted(square, square + step)
        same = np.flatnonzero(square[np.minimum(k, len(square) - 1)] == square + step)
        a.append(same)
        b.append(k[same])
    label = paths.connected_labels(len(square), np.concatenate(a), np.concatenate(b))
    return np.unique(label, return_inverse=True)[1][number.reshape(-1)]


def _any_near(P, Q, limit):
    """Which of the points P have one of the points Q nearer than limit?"""
    out = np.zeros(len(P), bool)
    for k in range(0, len(P), 256):
        p = P[k:k + 256]
        q = Q[(Q > p.min(0) - limit).all(1) & (Q < p.max(0) + limit).all(1)]
        if len(q):
            out[k:k + 256] = np.sqrt(((p[:, None] - q[None]) ** 2).sum(2).min(1)) < limit
    return out


def _sharp_stretches(g, edges, masks, chamfers, width, slope, reach, log):
    """[(edge, mask)]: the picked stretches that are sharp and may get a chamfer. What is left out is said. chamfers:
    those the part has, beside them there is no edge; reach: how far along the edge the cone cuts beyond the end of
    its way."""
    high, left = width / slope, {}                           # left: {reason: [mm, first place]}

    def leave_out(reason, edge, bad):
        if bad.any():
            entry = left.setdefault(reason, [0.0, edge.middle[int(np.argmax(bad))]])
            entry[0] += float(edge.lengths[bad].sum())

    found, plain = [], []
    for edge, mask in zip(edges, masks):
        mask = mask & (edge.wall > 0)
        low = mask & (edge.wall < high - 1e-3)
        if low.any():
            beside = np.zeros(len(mask), bool)
            for chamfer in chamfers:
                beside |= (abs(chamfer["high"] - edge.z) < 0.01) & _near(edge.middle, chamfer["upper"])
            plain.append((edge, low & ~beside))
            mask = mask & ~low
        if mask.any():
            found.append([edge, mask])
    if any(low.any() for _, low in plain):                   # a low step beside it, or does it go on down there?
        P = np.vstack([(edge.middle - 2 * EDGE_BESIDE * edge.into)[low] for edge, low in plain])
        H = np.split(g.top_heights(*P.T), np.cumsum([int(low.sum()) for _, low in plain])[:-1])
        for (edge, low), beside in zip(plain, H):
            leans = low.copy()
            leans[low] = edge.z - beside > 1.3 * edge.wall[low]
            leave_out("slope", edge, leans)
            leave_out("low", edge, low & ~leans)
    # below every place of the strip the part has to go on: over a hollow the cone would come out below. A hollow that
    # begins somewhere between two places is seen at the second one only, and the cone is deeper at the first one:
    # that depth counts
    into = np.linspace(0.02, width - 1e-3, min(max(4, int(math.ceil(width / ACROSS)) + 1), 41)).clip(0.0, width)
    P = []
    for edge, mask in found:                                 # (at the middle of a stretch and at both of its ends)
        a, b, side = edge.points[:-1][mask], edge.points[1:][mask], edge.into[mask]
        along = np.stack((edge.middle[mask], a + 0.02 * (b - a), b - 0.02 * (b - a)), axis=1)
        P.append((along[:, :, None] + side[:, None, None] * into[None, None, :, None]).reshape(len(a), -1, 2))
    below = g.ceiling_heights(*np.vstack(P).transpose(2, 0, 1)) if P else np.zeros((0, 3 * len(into)))
    deep = np.tile((width - np.append(0.0, into[:-1])) / slope, 3) + EDGE_REST
    for item, part in zip(found, np.split(below, np.cumsum([len(some) for some in P])[:-1])):
        edge, mask = item
        lip, roof = np.zeros(len(mask), bool), np.zeros(len(mask), bool)
        lip[mask], roof[mask] = (part > edge.z - deep + 1e-6).any(1), (part > edge.z + 1e-3).any(1)
        lip = edge.spread(lip, reach) & mask
        roof = edge.spread(roof, reach) & lip
        leave_out("roof", edge, roof)
        leave_out("lip", edge, lip & ~roof)
        item[1] = mask & ~lip
    # a wall whose top the chamfers of its two sides would take away altogether
    levels, thickness = {}, math.inf
    for item in found:
        levels.setdefault(round(item[0].z, 4), []).append(item)
    for z, items in levels.items():
        outline = g.region_above(z - 1e-3).edges
        cut = np.concatenate([edge.middle[mask] for edge, mask in items])
        for item in items:
            edge, mask = item
            across = _across(edge.middle, edge.into, outline, 2 * width + EDGE_REST)
            opposite = edge.middle + edge.into * np.where(np.isfinite(across), across, 0.0)[:, None]
            both = np.isfinite(across) & _any_near(opposite, cut, 1.1 * EDGE_STEP)
            thin = edge.spread(((across < width + EDGE_REST) | both) & mask, reach) & mask
            if thin.any():
                thickness = min(thickness, float(across[thin].min()))
                leave_out("thin", edge, thin)
                item[1] = mask & ~thin
    what = f"a chamfer of {width:g} mm" if thickness < width + EDGE_REST else f"chamfers of {width:g} mm on both sides"
    for reason, text in (
            ("slope", "they are rounded or sloping, and that is no chamfer the program recognises (a countersink has its "
                      "bevel already)"),
            ("low", f"the wall below them is lower than the chamfer ({high:.3g} mm)"),
            ("roof", "another place of the part lies over them"),
            ("lip", f"the part is too thin below them for a chamfer {high:.3g} mm high"),
            ("thin", f"the wall is only {thickness:.2f} mm thick there, {what} would make it lower")):
        length, place = left.get(reason, (0.0, None))
        if length > 0.05:
            log.add("warning", "blocked", f"{length:.1f} mm of the edges are left out: {text}, first near x "
                                          f"{place[0]:.1f} y {place[1]:.1f}.")
    return [(edge, mask) for edge, mask in found if mask.any()]


class _Chamfer:
    """One chamfer to cut: along an edge of the part, or one that the part has.

    low, high   heights of its lower and upper rim
    tan         width per height
    wall        how far the part goes down upright below `high`
    sharp       the edge is sharp in the part: only the user says that it gets a chamfer
    lines       chains of segments it runs along, length: mm of them
    faces, ends of a chamfer the part has (see modelled_chamfers), else None

    Made later: tip (height of the tip), rho (distance of the tool centre from the edge or the lower rim), need (radius
    of the cone at `high`), top (where the material begins), band (narrow region along the lines), material (the part at
    its height, seen from above) and higher (what stands on it and has to stay), ways ([_ChamferWay]), ribbon (narrow
    region along what is cut of them), inner (the way must not begin in it), stop (where the centre must not be)."""

    def __init__(self, low, high, tan, wall, sharp, lines, length, faces=None, ends=None):
        self.low, self.high, self.tan, self.wall, self.sharp = low, high, tan, wall, sharp
        self.faces, self.ends = faces, ends
        self.lines, self.length, self.height = lines, length, high - low
        self.slack, self.place = STRIP_SLACK if sharp else FACET_SLACK, None
        self.ways, self.ribbon, self.lines_before, self.stop = [], None, [], None

    def set_up(self, g, tool, tip_below):
        """Height of the tip and distance of the way. tip_below: that of the user, 0 when it is automatic."""
        slope, tip = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
        cone = min(paths.cone_height(tool), _flutes(tool, math.inf))
        self.entered = tip_below > 0
        self.below = tip_below if tip_below > 0 else max(0.0, min(
            TIP_BELOW, cone - self.height - paths.CONE_ROOM, self.wall - self.height - FLOOR_GAP,
            self.low - float(g.stock_low[2])))
        self.tip = self.low - self.below
        self.need = tip + (self.height + self.below) * slope
        self.rho = tip + self.below * slope + max(0.0, self.height * (slope - self.tan))
        # the outline of the material at the height of the lines. What stands higher on it stays, also when it is flush
        self.material = g.region_above(self.high - 1e-3 if self.sharp else self.low + 1e-3)
        self.higher = g.region_above(self.high + 1e-3 if self.sharp else float(g.high[2]) + 1.0)
        if not self.sharp:
            before, self.lines = _edges_of(self.lines), _onto(self.lines, self.material.edges)
            # (the true curve is as far beside the facets as the middles of the lines have moved)
            self.place = self._own_place(self.slack + 2 * float(paths._to_edges(
                _edges_of(self.lines)[:, :2], before, paths.MAX_SAG).max(initial=0.0)))
        self.band = paths._ribbon(self.lines, RIBBON)

    def _own_place(self, more):
        """Region of the faces of a chamfer the part has, grown by `more`, but not over its ends: there it meets a wall
        that has to stay, and what is cut must not count as its own around that corner."""
        own = Region.union([Region(paths._cross_section([face])) for face in self.faces])
        place = own.offset(more, exact=False)
        a, d = self.ends[:, :2], self.ends[:, 2:] - self.ends[:, :2]
        length = np.hypot(*d.T)
        a, along = a[length > 1e-6], (d / np.maximum(length, 1e-12)[:, None])[length > 1e-6]
        if not len(a):
            return place
        side = 2 * more
        b, out = a + along * length[length > 1e-6][:, None], np.column_stack((along[:, 1], -along[:, 0])) * side
        a, b = a - along * side, b + along * side
        beyond = Region.union([Region(paths._cross_section([quad]))
                               for quad in np.stack((a, a + out, b + out, b), axis=1)])
        return Region.union([place.minus(beyond), own])

    def fits(self, g, tool, log):
        """Is the cone high enough, and does the tip stay above the table?"""
        def least(room):
            return math.floor(room * 100 + 1e-6) / 100       # (never rounded up)

        table, cone = float(g.stock_low[2]), min(paths.cone_height(tool), _flutes(tool, math.inf))
        possible = least(max(self.low - table, 0.0))
        if self.need > 0.5 * float(tool["diameter"]) + 1e-6 or self.height + self.below > cone + 1e-6:
            if self.entered and self.height <= cone - paths.CONE_ROOM:       # (without that value it would fit)
                room = min(least(cone - self.height), possible)
                advice = f"Enter {room:g} or less for 'Tip below it', or 0 for automatic" if room >= 0.01 else \
                    "Set 'Tip below it' to 0 for automatic"
            else:
                advice = "Take a larger tool" + (" or a smaller Width" if self.sharp else "")
            what = "The chamfer"
            if not self.sharp:
                x, y = self.lines[0][0]["a"]
                what = f"The chamfer the part has near x {x:.1f} y {y:.1f}"
                advice += f", or {ONLY_SOME}"
            log.add("error", "tool", f"{what} is {self.height:.3g} mm high and the tip goes {self.below:.3g} mm "
                                     f"below it: the cone of this tool is only {cone:.3g} mm high. {advice}.")
            return False
        if self.tip < table - 1e-6:
            log.add("error", "tool", f"'Tip below it' of {self.below:g} mm brings the tip "
                                     f"{math.ceil((table - self.tip) * 100 - 1e-6) / 100:.2f} mm below the stock, into the "
                                     f"table: {possible:.2f} mm are possible here.")
            return False
        return True

    def box(self, more):
        """Rectangle around its lines, `more` larger on all sides."""
        x0, y0, x1, y1 = self.band.cs.bounds()
        x0, y0, x1, y1 = x0 - more, y0 - more, x1 + more, y1 + more
        return Region(paths._cross_section([np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)]))

    def find_ways(self, climb, known):
        """Around the material at the distance rho; what of it is asked for runs along the lines. known: a dictionary
        for what chamfers at the same height have in common."""
        key = id(self.material), round(self.rho, 7)
        if key not in known:
            away = self.material.offset(max(self.rho, 1e-3))
            ways = [_Path(paths._reversed(segs) if climb else segs, True) for segs in away.loops]
            ways = [(path, paths._polygon(path.segs, 0.1)) for path in ways if path.length >= 1e-3]
            ways = [(path, P.min(0) - 0.2, P.max(0) + 0.2) for path, P in ways]
            known[key] = away.offset(-2 * CHORD, exact=False), ways
        self.inner, ways = known[key]
        near = self.band.offset(self.rho + 0.005, exact=False)
        x0, y0, x1, y1 = near.cs.bounds()
        for path, low, high in ways:
            if low[0] < x1 and low[1] < y1 and high[0] > x0 and high[1] > y0:
                wanted = _blocked(path, near)
                if wanted:
                    self.ways.append(_ChamferWay(path, wanted))

    def lines_cut(self):
        return [line for way in self.ways for line in way.lines()]

    def strip(self, tool, v, known):
        """Region beside its lines at the height v, where the tool really comes: what it takes of the part there, and
        more beside the part. known: a dictionary that keeps the parts of it."""
        if ("band", v) not in known:
            band = self.band.offset((v - self.low) * self.tan - RIBBON + self.slack, exact=False)
            known["band", v] = band if self.place is None else band.meet(self.place)
        reach = known.get(("reach", v))
        if reach is None or reach[0] is not self.ribbon:
            reach = known["reach", v] = self.ribbon, self.ribbon.offset(_radius(tool, v - self.tip) + 0.01, exact=False)
        return known["band", v].meet(reach[1])

    def allowed(self, width):
        """The item of "allowed" for the checks."""
        region = self.band.offset(width - RIBBON + STRIP_SLACK, exact=False)
        region = region.meet(paths._ribbon(self.lines_cut(), RIBBON).offset(self.need + STRIP_SLACK, exact=False))
        region = region.meet(self.material).minus(self.higher)
        return {"region": region.polygons(), "bottom": float(self.low), "top": float(self.high)}

    def losses(self):
        """{reason: [mm of the edge, first place]}: where the edge gets no chamfer. It is asked for along the edge itself and
        not along the way: in a gap that is too narrow there is no way at all. Reasons: "way" (something is in the way),
        "gap" (no way), "short" (nor for a piece this short), "entry" (the tool cannot go in there), "end" (a chamfer of
        the part ends at a wall)."""
        edges = _edges_of(self.lines)
        along = edges[:, 2:] - edges[:, :2]
        size = np.hypot(*along.T)
        edges, along, size = edges[size > 1e-9], along[size > 1e-9], size[size > 1e-9]
        count = np.maximum(np.ceil(size / SPOTS), 1).astype(int)
        piece, part = np.repeat(np.arange(len(count)), count), paths._ranges(count)
        P, each = edges[piece, :2] + along[piece] * ((part + 0.5) / count[piece])[:, None], (size / count)[piece] * self.length / size.sum()
        far = (self.rho + self.need) / 2                     # (the chamfer has half of its width there)

        def beside(lines):
            return paths._to_edges(P, _edges_of(lines), far) <= far if lines else np.zeros(len(P), bool)

        # places that belong together. A corner of a pocket stays round, and at the end of an edge the cone would go
        # around the corner: as long as that is shorter than the tool is wide there nothing is lost, unless something
        # is in the way in the middle of an edge or nothing of it is cut at all
        ends, number = np.unique(np.round(edges.reshape(-1, 2), 3), axis=0, return_counts=True)
        ends, out, told = ends[number % 2 == 1], {}, np.zeros(len(P), bool)
        lost = np.flatnonzero(~beside(self.lines_cut()))
        if not len(lost):
            return {} if self.sharp else self._short_ends(P, each, ends, told)
        shut, bad = (beside([way.path.cut(a, e) for way in self.ways for a, e in stretches(way) if e - a > 1e-3])[lost]
                     for stretches in (lambda way: way.shut, lambda way: way.bad))
        at_end = _any_near(P[lost], ends, 1.5 * SPOTS)
        label = _groups(P[lost], 1.5 * SPOTS)
        for k in range(label.max() + 1):
            own = label == k
            length = float(each[lost[own]].sum())
            middle = bool((bad | shut)[own].any()) and not at_end[own].any()
            if length <= self.need + 0.02 and not middle and len(lost) < len(P):
                continue
            told[lost[own]] = True
            share = {"entry": float(each[lost[own & shut]].sum()), "way": float(each[lost[own & bad & ~shut]].sum())}
            share["gap"] = length - sum(share.values())
            reason = max(share, key=share.get)
            if reason == "gap" and length <= self.need + 0.02 and at_end[own].any():
                reason = "short"                             # (between two chamfers of the part for example)
            entry = out.setdefault(reason, [0.0, P[lost[own][0]]])
            entry[0] += length
        return out if self.sharp else {**out, **self._short_ends(P, each, ends, told)}

    def _short_ends(self, P, each, ends, told):
        """The loss "end" of losses(): the part has this chamfer up to the wall, and what the tool leaves of it there is
        named. From the place on where it does not get its full width. told: places that are named already."""
        near = self.rho + RIBBON
        cut = self.lines_cut()
        short = ~told & (paths._to_edges(P, _edges_of(cut), 2 * near) > near) if cut else np.zeros(len(P), bool)
        if not len(ends) or not short.any():
            return {}
        short = np.flatnonzero(short)
        at_end, label = _any_near(P[short], ends, 1.5 * SPOTS), _groups(P[short], 1.5 * SPOTS)
        length = np.bincount(label, each[short])
        named = np.flatnonzero((length > SHORT_END) & (np.bincount(label, at_end) > 0))
        if not len(named):
            return {}
        return {"end": [float(length[named].sum()), P[short[np.isin(label, named)][0]]]}


def _entry_losses(loop):
    """[[s0, s1]] of a _Loop that was run: what it had to leave out because the tool could not go in there."""
    if not loop.lost:
        return []
    done, length = _merge(loop.blocked[-1]), loop.path.length
    for a, e in loop.reached:                                # (a stretch may run over the end of the path)
        done += [[a, min(e, length)]] + ([[0.0, e - length]] if e > length else [])
    return _rest_of(_merge(done), length)


class _ChamferWay:
    """A closed way of the tool centre and stretches of it: wanted (along the picked edges), off (the others), bad
    (wanted, but something is in the way), shut (the tool cannot go into the material there) and cut (what is left)."""

    def __init__(self, path, wanted):
        self.path, self.wanted = path, wanted
        self.off, self.bad, self.shut = _rest_of(wanted, path.length), [], []
        self.cut = [list(stretch) for stretch in wanted]

    def blocked(self):
        return _merge(self.off + self.bad + self.shut)

    def lines(self):
        """The segments that are cut, as chains."""
        if not self.blocked():
            return [list(self.path.segs)]
        return [self.path.cut(a, e) for a, e in self.cut if e - a > 1e-3]

    def stop_at(self, region, more):
        """Takes out what lies in the region, `more` mm longer than it is; returns whether that was news."""
        length, before = self.path.length, _sum(self.cut)
        fresh = _blocked(self.path, region)
        if more:
            fresh = [[max(a - more, 0.0), min(e + more, length)] for a, e in fresh
                     if any(min(e, e1) - max(a, a1) > 0.001 for a1, e1 in self.cut)]
        self.bad = _merge(self.bad + fresh)
        self.cut = _rest_of(self.blocked(), length)
        return before - _sum(self.cut) > 0.001


def _modelled(g, tool, chamfers, log):
    """[_Chamfer] for chamfers the part has. The cone has to have their angle."""
    out, slope = [], paths.cone_slope(tool)
    for chamfer in chamfers:
        low, high, tan = chamfer["low"], chamfer["high"], chamfer["tan"]
        angle, own = math.atan(tan), math.atan(slope)
        if abs(angle - own) > math.radians(ANGLE_TOL) and (high - low) * abs(tan - slope) > ANGLE_WIDTH:
            angle, own, (x, y) = 2 * math.degrees(angle), 2 * math.degrees(own), chamfer["lower"][0, :2]
            log.add("error", "angle", f"The part has a chamfer of {angle:.0f}° (full angle) near x {x:.1f} y {y:.1f}, the "
                                      f"tool makes {own:.0f}°: take a tool of {angle:.0f}°, or {ONLY_SOME}.")
            continue
        rim = chamfer["lower"]
        along, middle = rim[:, 2:] - rim[:, :2], (rim[:, :2] + rim[:, 2:]) / 2
        length = np.hypot(*along.T)
        beside = np.column_stack((along[:, 1], -along[:, 0])) / np.maximum(length, 1e-12)[:, None] * EDGE_BESIDE
        H = np.minimum(g.top_heights(*(middle + beside).T), g.top_heights(*(middle - beside).T))
        floor = float(np.where(np.isfinite(H), H, float(g.low[2])).max())
        lines = [[{"kind": "line", "a": tuple(q[:2]), "b": tuple(q[2:])}] for q in rim.tolist()]
        out.append(_Chamfer(low, high, tan, high - floor, False, lines, float(length.sum()),
                            chamfer["faces"], chamfer["ends"]))
    return out


class _Taken:
    """What all chamfers together take of the part at a height; the same object again as long as nothing has changed."""

    def __init__(self, tool, chamfers, check):
        self.tool, self.chamfers, self.check = tool, chamfers, check
        self.nothing, self.known, self.parts = _nothing(), {}, {id(chamfer): {} for chamfer in chamfers}

    def update(self):
        """After a change of what is cut."""
        for chamfer in self.chamfers:
            lines = chamfer.lines_cut()
            if lines != chamfer.lines_before:
                chamfer.ribbon, chamfer.lines_before = paths._ribbon(lines, RIBBON) if lines else None, lines

    def at(self, v):
        self.check()
        here = [chamfer for chamfer in self.chamfers
                if chamfer.low < v < chamfer.high + 1e-6 and chamfer.ribbon is not None]
        if not here:
            return self.nothing
        key = [(chamfer, chamfer.ribbon) for chamfer in here]
        if v not in self.known or self.known[v][0] != key:
            groups = {}                                      # (chamfers of one height on the same material together)
            for chamfer in here:
                groups.setdefault((id(chamfer.material), id(chamfer.higher)), []).append(chamfer)
            out = [Region.union([chamfer.strip(self.tool, v, self.parts[id(chamfer)]) for chamfer in group])
                   .meet(group[0].material).minus(group[0].higher) for group in groups.values()]
            # (grown a little, or a film of rounding stays along the wall)
            self.known[v] = key, Region.union(out).offset(FILM, exact=False)
        return self.known[v][1]


def _agree(g, tool, chamfers, b, progress):
    """Takes the stretches out that cannot be cut. What one of them takes away is not in the way of another one, but
    only when it is really cut: begins with all of them and goes on until nothing changes any more."""
    also = {round(z, 5) + side for chamfer in chamfers for z in (chamfer.low, chamfer.high) for side in (-1e-3, 1e-3)}
    # (a slope that is a chamfer of the part is hidden as far as its slack goes)
    hidden = max([(FACET_SLACK + FILM) / chamfer.tan for chamfer in chamfers if not chamfer.sharp], default=0.0)
    for chamfer in chamfers:
        if _slopes_between(g, chamfer.low, chamfer.high):
            also |= {chamfer.high - SLOPE_BELOW, chamfer.high - SLOPE_BELOW - hidden}
            # where a chamfer ends at a side that is not quite upright, the cone takes a film of that side which gets
            # thicker downwards, while the cone gets narrower: the worst height is somewhere in between. (Those of the
            # check as well, or it could see there what the path does not know)
            step = max(SLOPE_STEP / paths.cone_slope(tool), chamfer.height / 30)
            grid = np.arange(math.ceil(chamfer.low / CHECK_STEP), math.floor(chamfer.high / CHECK_STEP) + 1) * CHECK_STEP
            also |= {round(float(v), 5) for v in (*np.arange(chamfer.low + step, chamfer.high, step), *grid)
                     if chamfer.low < v < chamfer.high}
    taken, known, zones = _Taken(tool, chamfers, b.check), {}, {}
    for chamfer in chamfers:                                 # chamfers with the same height of the tip belong together
        margin = chamfer.rho + 0.5 * float(tool["diameter"]) + SHANK_GAP + 3 * LEAD
        zones.setdefault(round(chamfer.tip, 5), []).append(chamfer.box(margin))
    zones = {tip: Region.union(boxes) for tip, boxes in zones.items()}
    for turn in range(1000):                                 # (ends long before: stretches only get shorter)
        # two of them can take little by little from each other: then they are made shorter faster and faster
        more, changed = 0.25 * max(turn - ROUNDS, 0), False
        taken.update()
        stops = {tip: keep_out(g, tip, tool, taken.at, also, zone, known.setdefault(tip, {}))
                 for tip, zone in zones.items()}
        for chamfer in chamfers:
            chamfer.stop = stops[round(chamfer.tip, 5)]
            for way in chamfer.ways:
                changed |= way.stop_at(chamfer.stop, more)
        progress(min(1.0, (turn + 1) / ROUNDS))
        if not changed:
            break


def generate_chamfer(job, op, g, tool, b, log, stepdown, progress):
    """Chamfers along the picked edges of the part, see paths.generate() for the arguments."""
    if not op.get("geometry"):                               # (an empty list never means all of the part)
        raise CamError("Nothing picked yet: press Pick faces / holes and click them, choose a contour with From a "
                       "sketch, or press All edges.")
    slope, width = paths.cone_slope(tool), max(_value(op, "width", 0.5), 0.01)
    edges, masks, own = _picked(job, op, g, log)
    chamfers = _modelled(g, tool, own, log)
    # (distance of the tool centre from the edge, the largest it can get)
    beside = 0.5 * _value(tool, "tip_width") + max(TIP_BELOW, _value(op, "tip_below")) * slope
    reach = math.sqrt(max((beside + width) ** 2 - beside ** 2, 0.0))
    for edge, mask in _sharp_stretches(g, edges, masks, modelled_chamfers(g), width, slope, reach, log):
        lines = [list(edge.path.segs)] if mask.all() else [edge.path.cut(a, e) for a, e in edge.runs(mask)]
        chamfers.append(_Chamfer(edge.z - width / slope, edge.z, slope, float(edge.wall[mask].min()), True, lines,
                                 float(edge.lengths[mask].sum())))
    if not chamfers:
        if not any(item[0] == "error" for item in log.items):
            log.add("error", "empty", "The part has no upper edge here that a chamfer could be cut on.")
        return
    full, flutes, kept = 0.5 * float(tool["diameter"]), _flutes(tool, paths.cone_height(tool)), []
    start = _Start(job, op, g, log)
    for chamfer in chamfers:
        chamfer.set_up(g, tool, _value(op, "tip_below"))
        if not chamfer.fits(g, tool, log):
            continue
        chamfer.top = start.height(lambda: chamfer.band.offset(chamfer.rho + full).minus(chamfer.material),
                                   chamfer.high)
        if chamfer.high > g.high[2] - 0.01 and _stock_in_the_way(
                log, chamfer.top - chamfer.high, chamfer.top - chamfer.tip, flutes):
            continue
        kept.append(chamfer)
    if not kept:
        return
    climb, known = op.get("direction", "climb") != "conventional", {}
    for chamfer in kept:
        chamfer.find_ways(climb, known)
    mark = b.mark()
    while True:                                              # (ends: every turn there is less to cut)
        _agree(g, tool, kept, b, lambda value: progress(0.6 * value))
        cut, complete = _cut_chamfers(g, tool, op, kept, climb, b, log, stepdown,
                                      lambda value: progress(0.6 + 0.4 * value))
        if complete:
            break
        b.back_to(mark)
    total, left = sum(chamfer.length for chamfer in kept), {}         # left: {reason: [mm, first place]}
    done, widest = {}, 0.0                                   # done: {chamfer: mm}
    for chamfer in kept:
        losses = chamfer.losses()
        for reason, (length, place) in losses.items():
            left.setdefault(reason, [0.0, place])[0] += length
        if "gap" in losses:
            widest = max(widest, 2 * chamfer.rho)
        done[id(chamfer)] = chamfer.length - sum(length for length, _ in losses.values())
    if cut:
        b.width = 2 * max(chamfer.need for chamfer in cut)
    severity = "warning" if total - sum(length for length, _ in left.values()) > 0.05 else "error"
    below = "smaller or automatic" if _value(op, "tip_below") > 0 else "smaller"
    for reason, code, text in (
            ("way", "blocked", "a wall, a sloping side, a floor, an island or the other side of a slot is in the way of "
                               "the tool, first near {}. A smaller tool, a smaller Width or a " + below +
                               " 'Tip below it' may fit."),
            ("gap", "blocked", f"the slot or the hole beside them is too narrow, the tool is {widest:.2f} mm wide there, "
                               "first near {}. A tool with a smaller tip or a " + below + " 'Tip below it' may fit."),
            ("short", "blocked", "these pieces are shorter than the tool is wide there, first near {}. Finish them by "
                                 "hand."),
            ("entry", "entry", "there is no room to ramp in there and the tool does not cut in its centre, first near {}. "
                               "Take a V-bit with a tip that cuts for them.")):
        length, place = left.get(reason, (0.0, (0.0, 0.0)))
        if length > (SHORT_END if reason == "short" and cut else 0.05):
            log.add(severity, code, f"{length:.1f} of {total:.1f} mm of the edges are left out: " +
                    text.format(f"x {place[0]:.1f} y {place[1]:.1f}"))
    length, place = left.get("end", (0.0, None))
    if length > 0.05:
        log.add("warning", "blocked", f"{length:.1f} mm of the edges get a narrower chamfer than the part has, or none: "
                                      "it ends at a wall there, and a round tool does not come into the corner, first "
                                      f"near x {place[0]:.1f} y {place[1]:.1f}. Finish it by hand.")
    sharp = [chamfer for chamfer in cut if chamfer.sharp]
    b.allowed += [chamfer.allowed(width) for chamfer in sharp]
    if sharp:
        length = sum(done[id(chamfer)] for chamfer in sharp)
        log.add("warning", "solid", f"cuts a chamfer of {width:g} mm into edges that are sharp in the part "
                                    f"({length:.0f} mm). Is that meant?")
    sizes = {f"{round(20 * chamfer.height * chamfer.tan) / 20:g} mm wide, {round(chamfer.height, 2):g} mm high"
             for chamfer in cut if not chamfer.sharp}
    if sizes:
        log.add("info", "modelled", f"The chamfer of the part is used: {' and '.join(sorted(sizes))}. Width does not "
                                    "count there.")


def _cut_chamfers(g, tool, op, chamfers, climb, b, log, stepdown, progress):
    """Cuts all ways, the nearest one next. Returns the chamfers of which something was cut, and whether the tool
    could go in everywhere: if not the ways know it now ("shut"), and all of it has to be made again, because a
    chamfer that is not cut can be in the way of another one."""
    way_in, cut, done, complete = _way(tool, op, log), [], 0, True
    here = (float(g.stock_low[0]), float(g.stock_low[1]))
    jobs = [(chamfer, way) for chamfer in chamfers for way in chamfer.ways if way.cut]
    count = max(len(jobs), 1)
    while jobs:
        best = min(jobs, key=lambda item: item[1].path.nearest(here)[0])
        jobs.remove(best)
        chamfer, way = best

        def free(points):
            return not chamfer.stop.contains(points).any() and not chamfer.inner.contains(points).any()

        levels = _levels(chamfer.top, chamfer.tip, stepdown)
        loop = _Loop(way_in, way.path, 1 if climb else -1, levels, chamfer.top, [way.blocked()] * len(levels),
                     lead=LEAD, allowed=free)
        mark = b.mark()
        try:
            loop.run(b)
            shut = _entry_losses(loop)
        except paths._NoEntry:
            b.back_to(mark)
            shut = [[0.0, way.path.length]]
        way.shut = _merge(way.shut + shut)
        complete = complete and not shut
        if loop.cut_any and chamfer not in cut:
            cut.append(chamfer)
        here = b.pos[:2] if b.pos else here
        done += 1
        progress(done / count)
    return [chamfer for chamfer in chamfers if chamfer in cut], complete


# ── engraving ─────────────────────────────────────────────────────────────────
def generate_engrave(job, op, g, tool, b, log, stepdown, progress):
    """Engraving of sketches along their lines or as a V-carve, see paths.generate() for the arguments."""
    refs = [ref for ref in op.get("geometry") or () if ref.get("kind") == "sketch"]
    if not refs:
        raise CamError("No sketch chosen yet: press From a sketch.")
    engrave = _carve if op.get("mode") == "carve" else _engrave_lines
    engrave(job, op, g, tool, b, log, stepdown, progress, refs)


def _snapshot(job, name):
    return next((sketch for sketch in job.get("sketches", ()) if sketch["name"] == name), None)


def _surface(job, op, g, name, region, log):
    """Height of the surface a sketch is engraved into. region: what is cut of it."""
    snapshot = _snapshot(job, name)
    if g.seen_from_behind(snapshot):
        log.add("warning", "mirrored", f"The sketch '{name}' is seen from behind from the side {g.up}: letters come "
                                       "out mirrored. Turn the part, or draw the sketch on the face that is engraved.")
    if op.get("surface") == "part":
        return float(g.high[2])
    if op.get("surface") == "value":
        return float(g.high[2]) - _value(op, "level")
    z = float(g.axes[2] @ np.asarray(snapshot["frame"][0], float))
    for level, face in g.level_regions():
        if abs(level - z) < 0.01 and not face.meet(region).empty:
            return float(level)
    log.add("info", "surface", f"Engraved on the top of the part: the sketch '{name}' lies on no face that is up now.")
    return float(g.high[2])


def _face_at(g, level):
    """The level face of the part at this height."""
    return g.region_above(level - 1e-3).minus(g.region_above(level + 1e-3))


def _lower_faces(g, level, deep):
    """[(height, Region)] of the level faces less than `deep` below the engraved one that can be seen from above: a drawing
    that hangs over the edge of its face must not cut into them."""
    return [(z, region.minus(g.region_above(z + 1e-3))) for z, region in g.level_regions()
            if level - deep < z < level - 0.01]


def _without_lower(region, faces, z=-math.inf):
    """A region without those of the _lower_faces() that lie above the height z."""
    for height, face in faces:
        if height > z:
            region = region.minus(face)
    return region


def _hollow_rims(g, level, low, high, step=0.1, most=20000):
    """Points (n, 2) on the edges of all faces below `level` that look down, without the bottom of the part, in the
    rectangle low - high: where a hollow begins, and its corners."""
    T = g.T[g._normal[:, 2] < -1e-9]
    edges = np.sort(np.concatenate((T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]])), 1)
    a, b = g.V[np.unique(edges, axis=0)].transpose(1, 0, 2)
    top = np.maximum(a[:, 2], b[:, 2])
    near = (top < level) & (top > g.low[2] + 1e-3) & (np.maximum(a, b)[:, :2] >= low).all(1) & \
        (np.minimum(a, b)[:, :2] <= high).all(1)
    a, d = a[near, :2], (b - a)[near, :2]
    length = np.hypot(*d.T)
    count = np.ceil(length / max(step, float(length.sum()) / most)).astype(int) + 1
    piece, part = np.repeat(np.arange(len(count)), count), paths._ranges(count)
    points = a[piece] + d[piece] * (part / np.maximum(count[piece] - 1, 1))[:, None]
    return points[(points >= low).all(1) & (points <= high).all(1)]


def _too_thin(g, region, level, most, depths):
    """Where the part below an engraved region is too thin for the depth `most`: (depths that are possible there, depths
    the drawing asks for there). It looks at places all over the region and not only below the middle of the groove.
    depths(points): how deep the tool cuts when nothing limits it."""
    if region.empty:
        return np.zeros(0), np.zeros(0)
    x0, y0, x1, y1 = region.cs.bounds()
    step = max(0.2, math.sqrt((x1 - x0) * (y1 - y0) / 60000))
    X, Y = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    # a hollow begins at its rim, and its highest place is a corner of it: these points as well, and a hair around them
    rims = _hollow_rims(g, level, (x0, y0), (x1, y1))
    P = np.vstack([np.column_stack((X.ravel(), Y.ravel()))] +
                  [rims + shift for shift in ((0, 0), (0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01))])
    a, b = region.edges[:, :2], region.edges[:, 2:]
    P = np.vstack((P[region.contains(P)], a, (a + b) / 2))
    room = level - g.ceiling_heights(*P.T) - THROUGH
    thin = np.isfinite(room) & (room < most)
    return room[thin], depths(P[thin])


# ── along the lines ───────────────────────────────────────────────────────────
class _Line:
    """A line to engrave: its path, the stretches to leave out of it, height of the tip, where the material begins.
    After cut(): done, the chains of segments that were engraved, and shut, mm where the tool could not go in."""

    def __init__(self, path, blocked, tip_z, top):
        self.path, self.blocked, self.tip_z, self.top = path, blocked, tip_z, top
        self.done, self.shut = [], 0.0

    def distance(self, p):
        """Of the point where the cut can begin."""
        if self.path.closed:
            return self.path.nearest(p)[0]
        return min(math.dist(p, self.path.point(0.0)), math.dist(p, self.path.point(self.path.length)))

    def cut(self, b, way, stepdown, here):
        levels, length, mark = _levels(self.top, self.tip_z, stepdown), self.path.length, b.mark()
        if self.path.closed:
            loop = _Loop(way, self.path, 1, levels, self.top, [self.blocked] * len(levels))
            try:
                loop.run(b)
                shut = _entry_losses(loop)
            except paths._NoEntry:
                b.back_to(mark)
                shut = [[0.0, length]]
        else:
            shut = self._to_and_fro(b, way, levels, here)
        self.shut, blocked = _sum(shut), _merge(self.blocked + shut)
        self.done = [self.path.cut(a, e) for a, e in _rest_of(blocked, length) if e - a > 1e-3] if blocked else \
            [list(self.path.segs)]

    def _to_and_fro(self, b, way, levels, here):
        """An open line, each pass from the end of the one before; returns the stretches where the tool cannot go in."""
        path, length, shut = self.path, self.path.length, []
        ways, free = (path, _Path(paths._reversed(path.segs), False)), _rest_of(self.blocked, length)
        turned = math.dist(here, path.point(length)) < math.dist(here, path.point(0.0))
        for a, e in free[::-1] if turned else free:
            if e - a < 1e-3:
                continue
            mark, before = b.mark(), self.top
            try:
                for number, z in enumerate(levels):
                    back = (number % 2 == 1) != turned
                    now, s0, s1 = ways[back], length - e if back else a, length - a if back else e
                    if not number:
                        b.go(*now.point(s0))
                        b.down(self.top)
                    way.descend(b, now, s0, s1 - s0, before, z)
                    b.follow(now.cut(s0, s1), z, z, "cut")
                    before = z
            except paths._NoEntry:
                b.back_to(mark)
                shut.append([a, e])
        return sorted(shut)


def _engrave_lines(job, op, g, tool, b, log, stepdown, progress, refs):
    """Grooves of one depth along lines and contours; arcs stay arcs."""
    depth, cone = max(_value(op, "depth", 0.2), 0.01), tool["kind"] == "vbit"
    if cone and depth > paths.cone_height(tool) + 1e-9:
        raise CamError(f"The cone of this tool ends {paths.cone_height(tool):.3g} mm above its tip: it cannot engrave "
                       f"{depth:g} mm deep.")
    if depth > _flutes(tool, math.inf) + 0.01:
        raise CamError(f"The cutting edges of this tool are only {_flutes(tool, math.inf):.3g} mm long: it cannot "
                       f"engrave {depth:g} mm deep. Enter less depth or take a tool with longer ones.")
    way, half, tip = _way(tool, op, log), _radius(tool, depth), _radius(tool, 0.0)
    left = whole = 0.0
    plans, start = [], _Start(job, op, g, log)               # plans: [(name, level, tip_z, [_Line])]
    for ref in refs:
        name = ref["name"]
        try:
            chains = g.sketch_lines(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if not chains:
            log.add("error", "geometry", f"The sketch '{name}' has nothing to engrave.")
            continue
        band = paths._ribbon(chains, RIBBON)
        swath = band.offset(half - RIBBON + LINE_SLACK)
        level = _surface(job, op, g, name, swath, log)
        tip_z, face, middle = level - depth, _face_at(g, level), _edges_of(chains)

        def depths(points):                                  # the cone is deep in the middle and nothing at its rim
            if not cone:
                return np.full(len(points), depth)
            up = np.maximum(paths._to_edges(points, middle, half) - tip, 0.0) / paths.cone_slope(tool)
            return depth - np.minimum(up, 1e6)

        room, need = _too_thin(g, swath.meet(face), level, depth, depths)
        thin = need > room + 0.01
        if thin.any():
            enter = math.floor((depth - float((need - room)[thin].max())) * 100 + 1e-6) / 100       # (never rounded up)
            advice = f"enter {enter:g} or less for the depth." if enter >= 0.01 else "it is too thin for an engraving."
            log.add("error", "through", f"The sketch '{name}' is engraved {depth:g} mm deep, the part is only "
                                        f"{float(room[thin].min()) + THROUGH:.2f} mm thick there. {THROUGH:g} mm of it "
                                        f"have to stay: {advice}")
            continue
        top = start.height(lambda: band.offset(0.5 * float(tool["diameter"])).minus(g.region_above(level + 1e-3)),
                           level)
        if level > g.high[2] - 0.01 and _stock_in_the_way(log, top - level, top - tip_z, _flutes(tool, depth)):
            continue
        nothing, lower = _nothing(), _lower_faces(g, level, depth)
        stop = keep_out(g, tip_z, tool, lambda v: _without_lower(swath, lower, v) if v < level + 5e-4 else nothing,
                        (level - 1e-3, level + 1e-3))
        ground, lines = face.offset(half), []
        for segs in chains:
            path = _Path([dict(seg) for seg in segs], math.dist(segs[0]["a"], segs[-1]["b"]) < 2e-4)
            if path.length < 1e-3:
                continue
            blocked = _merge(_blocked(path, stop) + _rest_of(_blocked(path, ground), path.length))
            whole += path.length
            left += _sum(blocked)
            if _sum(blocked) < path.length - 1e-3:
                lines.append(_Line(path, blocked, tip_z, top))
        plans.append((name, level, tip_z, lines))
    here, lines = (float(g.stock_low[0]), float(g.stock_low[1])), [line for *_, some in plans for line in some]
    count = max(len(lines), 1)
    while lines:
        b.check()
        line = min(lines, key=lambda line: line.distance(here))
        lines.remove(line)
        line.cut(b, way, stepdown, here)
        here = b.pos[:2] if b.pos else here
        progress(1 - len(lines) / count)
    shut = 0.0
    for name, level, tip_z, lines in plans:
        shut += sum(line.shut for line in lines)
        done = [chain for line in lines for chain in line.done]
        if done:
            region = paths._ribbon(done, RIBBON).offset(half - RIBBON + LINE_SLACK)
            b.allowed.append({"region": region.polygons(), "bottom": float(tip_z), "top": float(level)})
            log.add("warning", "solid", f"cuts {depth:g} mm deep into the solid part along the lines of the sketch "
                                        f"'{name}', {2 * half:.3g} mm wide, from the side {g.up}.")
            b.width = 2 * half
    severity = "warning" if left + shut < whole - 0.05 else "error"
    if left > 0.05:
        log.add(severity, "blocked", f"{left:.1f} of {whole:.1f} mm of the lines are left out: they lie beside the "
                                     "engraved face or too near to a lower one, or a wall stands in the way.")
    if shut > 0.05:
        log.add(severity, "entry", f"{shut:.1f} of {whole:.1f} mm of the lines are left out: they are too short to "
                                   "ramp in with a tool that does not cut in its centre.")


# ── V-carve ───────────────────────────────────────────────────────────────────
def _with_islands(loops, picked, bringing):
    """Numbers of the contours that bound what is carved: the picked ones, and for those of `bringing` that are filled
    the contours directly inside them, their islands. A contour that is an island itself brings nothing: what lies in
    it belongs to nothing that was picked. Whether one is filled shows from the outside to the inside."""
    chosen, filled = set(), set()
    for k in sorted(range(len(loops)), key=lambda k: loops[k].get("depth", 0)):
        parent, around = loops[k].get("parent"), []
        while parent is not None:
            around.append(parent)
            parent = loops[parent].get("parent")
        if k in picked or around and around[0] in bringing & filled:
            chosen.add(k)
            if sum(number in chosen for number in around) % 2 == 0:
                filled.add(k)
    return sorted(chosen)


def _carved_references(job, refs):
    """The picked contours of one sketch are one area, so one reference each. A contour brings its islands along: an O
    keeps its middle, also when only its outer line was picked. (The text has them already.)"""
    groups, out = {}, []
    for ref in refs:
        groups.setdefault(ref["name"], []).append(ref)
    for name, group in groups.items():
        snapshot = _snapshot(job, name)
        if snapshot is None or len(group) == 1 and group[0].get("loop") is None:
            out.append(group[0])
            continue
        found = [paths.loop_numbers(snapshot, ref.get("loop")) for ref in group]
        if None in found:                                    # (resolve() says what is wrong with it)
            out.append(group[found.index(None)])
            continue
        picked = {number for some in found for number in some}
        bringing = {number for ref, some in zip(group, found) if ref.get("loop") != paths.TEXT for number in some}
        out.append({"kind": "sketch", "name": name, "loops": _with_islands(snapshot["loops"], picked, bringing)})
    return out


def _letters_stand(snapshot, ref):
    """Is what is carved the ground around a text?"""
    loops, letters = snapshot["loops"], set(snapshot.get("text_loops") or ())
    chosen = set(paths._chosen_loops(snapshot, ref))
    return any(loops[k].get("parent") in chosen - letters for k in letters & chosen)


def _joined_region(loops):
    """Area of contours that cross each other (an underline and its letters): one is an island in another one only when
    all of it lies inside."""
    parts = [paths._cross_section([p if paths._signed_area(p) > 0 else p[::-1]])
             for p in (paths._polygon(segs) for _, segs in loops)]
    area = [part.area() for part in parts]
    depth = [sum(1 for j, other in enumerate(parts) if j != i and area[j] > area[i] and
                 (part - other).area() < 1e-3 * area[i]) for i, part in enumerate(parts)]
    out = paths._cross_section([])
    for level in range(max(depth, default=-1) + 1):
        for part, own in zip(parts, depth):
            if own == level:
                out = out - part if level % 2 else out + part
    return Region(out, paths._loop_circles([segs for _, segs in loops]))


class _Carving:
    """One sketch to V-carve: name, region, level (height of the surface), most (greatest depth), limit (what sets it),
    lower (see _lower_faces), chains (the ways) and lost (mm of them that are left out)."""

    def __init__(self, name, region, level, most, limit):
        self.name, self.region, self.level, self.most, self.limit = name, region, level, most, limit
        self.lower, self.chains, self.lost = [], [], 0.0

    def make_chains(self, g, tool, b, progress):
        """The ways along all outlines, piece by piece, without what is not on the face or too near to a wall."""
        slope, tip = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
        self.cap = min(tip + self.most * slope, 0.5 * float(tool["diameter"]))
        ground, level = _face_at(g, self.level).offset(self.cap), self.level
        self.lower = _lower_faces(g, level, self.most)

        def free(points):
            place, r = points[:, :2], np.maximum(points[:, 2], tip) - 1e-9     # (the flat tip is never narrower)
            return (_wall_room(g, level, tool, place) >= r) & (_floor_room(self.lower, level, tool, place) >= r) & \
                ground.contains(place)

        pieces, here = self.region.pieces(), (float(g.stock_low[0]), float(g.stock_low[1]))
        count = max(len(pieces), 1)
        while pieces:
            k = min(range(len(pieces)), key=lambda k: float(np.hypot(*(pieces[k].edges[:, :2] - here).T).min()))
            loops = pieces.pop(k).loops
            sites = _Sites(loops, b.check)
            loops = sorted(loops, key=lambda segs: -abs(paths._signed_area(paths._polygon(segs, 0.05))))
            for chain in _once([_guarded(_Walk(segs, sites, self.cap).chain(), sites) for segs in loops], b.check):
                good = _parts_where(chain, free)
                self.lost += _length(chain) - sum(map(_length, good))
                self.chains += good
                if good:
                    here = good[-1][-1][0][:2]
            progress(1 - len(pieces) / count)
        deepest = max((move[0][2] for chain in self.chains for move in chain), default=0.0)
        self.deep = max(deepest - tip, 0.0) / slope

    def allowed(self):
        region = self.region
        if self.lost > 0.05:                                 # (what is left out stays guarded)
            lines = []
            for chain in self.chains:
                x, y, r = chain[0][0]                        # (the second point: a dot has a region as well)
                P = np.vstack([(x, y, r), (x + 1e-3, y, r)] +
                              [_sampled(a[0], move) for a, move in zip(chain, chain[1:])])
                lines.append([{"kind": "line", "a": tuple(p), "b": tuple(q)} for p, q in zip(P[:, :2], P[1:, :2])
                              if math.dist(p, q) > 1e-6])
            region = region.meet(paths._ribbon(lines, RIBBON).offset(self.cap + 0.01))
        return {"region": region.polygons(), "bottom": float(self.level - self.deep), "top": float(self.level),
                "groove": True}

    def report_rest(self, tool, log):
        """Says what stays uncut in places too wide for the depth."""
        slope, tip = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
        wide = paths._patches(self.region.offset(-(self.cap + max(tip, 0.02))))
        if not wide:
            return
        x0, _, x1, _ = self.region.cs.bounds()
        low, high = self.cap, max(x1 - x0, 1.0)
        while high - low > 0.002:                            # radius of the largest circle in the region
            middle = (low + high) / 2
            if self.region.offset(-middle).empty:
                high = middle
            else:
                low = middle
        # the groove along the outline is twice as wide as the circle: what lies farther in is not touched at all
        rest = self.region.offset(-2 * self.cap)
        stays = "a ridge stays in the middle, lower than the surface"
        if rest.area >= 0.05:
            # (elsewhere the grooves of both sides meet, and what stands between them is not in this number)
            ridge = Region.union(wide).minus(rest.offset(1.05 * self.cap, exact=False)).area >= 0.5
            stays = f"{rest.area:.1f} mm² stay uncut in the middle" + (
                ", and in other places a ridge lower than the surface" if ridge else "")
        limit = {"depth": "Largest depth allows", "tool": "this tool reaches",
                 "part": "the thickness of the part allows"}
        log.add("warning", "rest", f"In {len(wide)} place(s) the drawing is wider than {2 * self.cap:.2f} mm: {stays}. "
                                   f"The widest place is {2 * high:.2f} mm and needs a depth of "
                                   f"{(high - tip) / slope:.2f} mm; {limit[self.limit]} {self.most:.2f} mm.")


def _wall_room(g, level, tool, points):
    """Largest radius the cone may have at the surface at each of the points, because of what stands higher than it."""
    slope, tip = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
    full, high = 0.5 * float(tool["diameter"]), float(g.high[2])
    out = np.full(len(points), np.inf)
    if high < level + 1e-3 or not len(points):
        return out
    flutes = _flutes(tool, paths.cone_height(tool))
    end = min(high, level + max(full / slope, flutes))
    z, more = _heights(g, level, end, tool)
    # (height of the wall, height the radius of the cone is taken at)
    pairs, corners = [(v, v + more) for v in [*z, end - 1e-3]], sorted({*z, end - 1e-3})
    if not more:
        # beside a wall that leans away the cone goes straight up only to its end, and where that is depends on how deep
        # it is here: in steps, each with the radius of its upper end
        for low, top in zip(corners, corners[1:]):
            if top - low > 2e-3 and _slopes_between(g, low, top):
                count = min(int(math.ceil((top - low) * slope / SLOPE_STEP)), 100)
                steps = np.linspace(low, top, count + 1).tolist()
                pairs += zip(steps, steps[1:])
    for v, upper in pairs:
        wall = g.region_above(v)
        if wall.empty:
            continue
        gap = paths._to_edges(points, wall.edges, full + 2 * SHANK_GAP)
        gap = np.where(wall.contains(points), -gap, gap) + SLACK
        out = np.minimum(out, np.where(gap >= full, np.inf, gap - (upper - level) * slope))
        # beside the shank nothing may stand: the flutes end `flutes` above a tip (r - tip) / slope below the level
        out = np.minimum(out, np.where(gap >= full + SHANK_GAP, np.inf, tip + (level + flutes - upper) * slope))
    return out


def _floor_room(lower, level, tool, points):
    """Largest radius the cone may have at the surface at each of the points, because of the faces of _lower_faces(): as wide
    as the tool is at their height it must not come to them."""
    slope, tip, full = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width"), 0.5 * float(tool["diameter"])
    out = np.full(len(points), np.inf)
    for z, face in lower:
        if face.empty:
            continue
        gap = np.where(face.contains(points), 0.0, paths._to_edges(points, face.edges, full))
        out = np.minimum(out, np.maximum(gap + SLACK, tip) + (level - z) * slope)
    return out


def _parts_where(chain, free):
    """The parts of a chain where free(points (n, 3)) is true all along, as chains."""
    if len(chain) == 1:
        chain = chain * 2
    rows = [np.vstack((np.array([a[0]]), _sampled(a[0], move, 0.2))) for a, move in zip(chain, chain[1:])]
    good = np.split(free(np.vstack(rows)), np.cumsum([len(row) for row in rows])[:-1])
    out, run = [], None
    for move, row, free_ in zip(chain[1:], rows, good):
        ok = free_[1:] & free_[:-1]
        if ok.all():                                         # (the move as it is: an arc stays an arc)
            run = (run or [(tuple(row[0]), None)]) + [move]
            continue
        for k, fine in enumerate(ok.tolist()):
            if fine:
                run = (run or [(tuple(row[k]), None)]) + [(tuple(row[k + 1]), move[1])]
            elif run:
                out.append(run)
                run = None
    return out + [run] if run else out


def _carving_of(job, op, g, tool, log, ref):
    """_Carving of a sketch reference, None when it cannot be made: then it was said why."""
    name, slope, tip = ref["name"], paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
    try:
        found = g.resolve(dict(ref, crossing=True), job)
    except CamError as ex:
        log.add("error", "geometry", str(ex))
        return None
    region = found["region"]
    if region is None:
        region = _joined_region(found["loops"])
        log.add("info", "joined", f"Outlines of the sketch '{name}' cross each other: they are cut as one area.")
    if region.empty:
        log.add("error", "geometry", f"The sketch '{name}' has no closed contour to V-carve. Along the lines works "
                                     "with open ones.")
        return None
    if _letters_stand(_snapshot(job, name), ref):
        log.add("warning", "letters", f"The sketch '{name}' has a frame around its text: the area between them is "
                                      "carved and the letters stay. To carve the letters choose 'Only the text' under "
                                      "From a sketch.")
    level = _surface(job, op, g, name, region, log)
    face = _face_at(g, level).meet(region)
    if face.empty:
        off = paths._off_part(region, g)
        if off:
            paths._off_message(log, f"The sketch '{name}' lies", *off, error=True)
        else:
            log.add("error", "air", f"There is no face of the part at the engraved height below the sketch '{name}'. "
                                    "Choose the height of the face it lies on.")
        return None
    reach = min(paths.cone_height(tool), _flutes(tool, math.inf))
    # where the part is thin, but only where the letter would be deeper than that
    room, need = _too_thin(g, face, level, reach, lambda points: np.minimum(np.maximum(
        paths._to_edges(points, region.edges, tip + reach * slope) - tip, 0.0), 1e6) / slope)
    thick = float(room[need > room].min(initial=math.inf))
    limits = [(reach, "tool"), (thick, "part")]
    if _value(op, "max_depth") > 0:
        limits.append((_value(op, "max_depth"), "depth"))
    most, limit = min(limits)
    if most < 0.02 and limit == "part":
        log.add("error", "through", f"The part is only {thick + THROUGH:.2f} mm thick below the sketch '{name}': "
                                    "there is no room for a V-carve.")
        return None
    return _Carving(name, region, level, most, limit)


def _carve(job, op, g, tool, b, log, stepdown, progress, refs):
    """V-carve: grooves as wide as the drawing is, so deep as the cone needs for it."""
    plans = [_carving_of(job, op, g, tool, log, ref) for ref in _carved_references(job, refs)]
    plans, ready = [plan for plan in plans if plan is not None], []
    full, flutes = 0.5 * float(tool["diameter"]), _flutes(tool, paths.cone_height(tool))
    start = _Start(job, op, g, log)
    for number, plan in enumerate(plans):
        name, level = plan.name, plan.level
        plan.make_chains(g, tool, b, lambda value: progress((number + 0.7 * value) / len(plans)))
        if not plan.chains:
            log.add("error", "blocked", f"Nothing of the sketch '{name}' can be cut: walls of the part are in the way.")
            continue
        if plan.deep < min(0.02, 0.5 * plan.most):           # (the program would only rub over the surface)
            log.add("error", "tool", f"The flat tip of this tool is {_value(tool, 'tip_width'):.3g} mm wide, and what can be "
                                     f"cut of the sketch '{name}' is not wider than that: nothing would be engraved. Take a "
                                     "tool with a smaller tip.")
            continue
        plan.top = start.height(lambda: plan.region.offset(full).minus(g.region_above(level + 1e-3)), level)
        if level > g.high[2] - 0.01 and _stock_in_the_way(log, plan.top - level, plan.top - level + plan.deep, flutes):
            continue
        ready.append(plan)
        b.allowed.append(plan.allowed())
        log.add("warning", "solid", f"cuts up to {plan.deep:.2f} mm deep into the solid part where the sketch "
                                    f"'{name}' says so, from the side {g.up}.")
        if plan.lost > 0.05:
            log.add("warning", "blocked", f"{plan.lost:.1f} mm of the V-carve of the sketch '{name}' are left out: "
                                          "they lie beside the engraved face or too near to a lower one, or a wall "
                                          "stands in the way.")
        plan.report_rest(tool, log)
    if not ready:
        return
    deepest = max(plan.deep for plan in ready)               # (now the speed can follow what is really cut)
    b.width = paths.groove_width(tool, max(deepest, 0.05))
    feeds = paths.cutting_data(op, tool, job.get("material"), job.get("machine"), b.width)
    for plan in ready:
        _Groove(b, tool, plan.level, plan.top, feeds).cut(plan.chains, plan.deep, stepdown)
    log.add("info", "deepest", f"Deepest place of the V-carve: {deepest:.2f} mm.")


class _Groove:
    """Makes moves of the chains of a V-carve: passes, entry and feeds."""

    def __init__(self, b, tool, level, top, feeds):
        self.b, self.level, self.top, self.feeds = b, level, top, feeds
        self.slope, self.tip = paths.cone_slope(tool), 0.5 * _value(tool, "tip_width")
        self.ramp = math.tan(math.radians(min(max(_value(tool, "ramp_angle", 10.0), 0.1), 45.0)))

    def height(self, r, floor=-math.inf):
        """Of the tip where the circle has the radius r, not below the floor of the pass."""
        return max(self.level - max(r - self.tip, 0.0) / self.slope, floor)

    def radius(self, z):
        return self.tip + (self.level - z) * self.slope

    def _feed(self, p, q):
        """Name of the feed: as fast as possible, but never down faster than the plunge feed."""
        length = math.dist(p, q)
        fall = (p[2] - q[2]) / length if length > 1e-9 else 0.0
        if fall <= 0.98:
            for name, feed in (("cut", self.feeds["feed"]), ("ramp", self.feeds["ramp"])):
                if fall * feed <= self.feeds["plunge"] * 1.001:
                    return name
        return "plunge"

    def _to(self, x, y, z, arc=None):
        b, end = self.b, (float(x), float(y), float(z))
        if math.dist(b.pos, end) < 1e-5:
            return
        if arc is None:
            b.line(*end, self._feed(b.pos, end))
        else:
            b.moves.append(("arc", *b._to(*end), float(arc[0]), float(arc[1]), bool(arc[2]), "cut"))

    def cut(self, chains, deep, stepdown):
        chains = [_with_points_at(chain * 2 if len(chain) == 1 else chain, self.tip) for chain in chains]
        before = self.top
        for z in _levels(self.top, self.level - deep, stepdown):
            self.b.check()
            for chain in chains:
                runs = [chain] if before >= self.level - 1e-9 else _deeper(chain, self.radius(before))
                for run in runs:
                    self._cut_run(_with_points_at(run, self.radius(z)), z, before)
            before = z

    def _cut_run(self, run, z, before):
        """Along a chain down to z. before: height of the pass before this one."""
        b, first = self.b, before >= self.top - 1e-9
        x, y, r = run[0][0]
        if b.pos is None or math.dist(b.pos[:2], (x, y)) > 1e-4:
            now = self.top if first else self.height(r, before)
            b.go(x, y)
            b.down(now, None if first else now)
        if b.pos[2] - self.height(r, z) > 0.05:
            self._enter(run, z)
        self._to(x, y, self.height(r, z))
        for (x, y, r), arc in run[1:]:
            self._to(x, y, self.height(r, z), arc)

    def _enter(self, run, z):
        """To and fro over the beginning of the chain down to its first point, never deeper than the groove."""
        b, start = self.b, self.b.pos[2]
        fall = start - self.height(run[0][0][2], z)
        need, there, have = fall / self.ramp / 2, [run[0][0]], 0.0
        for q in (q for a, move in zip(run, run[1:]) for q in _sampled(a[0], move, 0.3).tolist()):
            have += math.dist(there[-1][:2], q[:2])
            there.append(q)
            if have >= need:
                break
        if have <= 0.3:                                      # a dot: straight down
            return
        turns, done = max(1, math.ceil(need / have)), 0.0
        for _ in range(turns):
            for x, y, r in there[1:] + there[-2::-1]:
                done += math.dist(b.pos[:2], (x, y))
                self._to(x, y, max(self.height(r, z), start - fall * done / (2 * have * turns)))


def _between(p, q, r):
    """Point of the straight move from p to q where the radius is r."""
    f = (r - p[2]) / (q[2] - p[2])
    return tuple(p[i] + (q[i] - p[i]) * f for i in range(3))


def _with_points_at(chain, r):
    """The height of a chain bends where the flat tip begins to sink in and where a pass has its floor: there it needs
    a point, or the straight move between its neighbours would cut beside the drawing."""
    out = chain[:1]
    for (a, _), (q, arc) in zip(chain, chain[1:]):
        if arc is None and (a[2] - r) * (q[2] - r) < -1e-12:
            out.append((_between(a, q, r), None))
        out.append((q, arc))
    return out


def _deeper(chain, r):
    """The parts of a chain deeper than the radius r says. Parts closer to each other than HOP are joined by the way
    between them."""
    parts, run, link, gap = [], None, [], 0.0
    for (p, _), move in zip(chain, chain[1:]):
        q = move[0]
        if p[2] <= r + 1e-9 and q[2] <= r + 1e-9:
            if run is not None:
                link.append(move)
                gap += math.dist(p[:2], q[:2])
            continue
        start = p if p[2] >= r - 1e-9 else _between(p, q, r)
        if run is None:
            run = [(start, None)]
        elif link or start is not p:
            gap += math.dist(p[:2], start[:2])
            if gap > HOP:
                parts.append(run)
                run = [(start, None)]
            else:
                run += link + ([(start, None)] if start is not p else [])
        link, gap = [], 0.0
        if q[2] < r - 1e-9:
            end = _between(p, q, r)
            run.append((end, None))
            link, gap = [(q, None)], math.dist(end[:2], q[:2])
        else:
            run.append(move)
    return parts + [run] if run is not None else parts
