"""
SimpleCAD CAM - diode laser (belongs to the CAM add-on, simplecad_cam.py; no windows here).

  * generate_cut() goes around contours with half the width of the beam beside them, generate_engrave() along
    the lines of a sketch or over its areas line by line. The beam has no height: all moves of such a toolpath lie on the
    top of the stock, and "depths" says for every move how deep it burns (for the picture only: what the laser
    really does depends on the material, and only a test shows it).
  * Moves with the feed name "cut" burn, "lead" is the same speed with the laser off, rapid moves are always dark.
  * LaserPost writes GRBL 1.1 for the laser mode ($32=1): M4, so that the power follows the speed and is zero while
    the machine stands. Before every dark move the power goes to S0 as well: on a machine without laser mode it stays dark too.
    There is no Z in the program. The laser is put into its focus by hand.
  * check_text() reads the finished text with the reader for files of other programs, which knows nothing of the post,
    and compares every move and its power with the toolpath.
  * A laser beside the spindle of a mill: the machine profile has the way from the spindle to the beam. The program is
    shifted by it, so that the zero point set with the spindle holds for both.

Units: mm, mm/min, W (optical power of the laser), percent of it.
"""
import json
import math
import re
import traceback

import numpy as np

import SimpleCAD as cad
import simplecad_cam_gcode as gcode
import simplecad_cam_import as importer
import simplecad_cam_paths as paths
from simplecad_cam_paths import CamError, _Path, _value

KINDS = ("lasercut", "laserengrave")
BURNT = 0.1                    # mm an engraving goes deep in the picture
MOST_LINES = 300000            # pieces of an area that is filled
INTO_PART = 0.05               # mm a cut may take of the part beside its contour
FLAT = 0.02                    # part of the area by which a plate may differ between its top and its bottom
SLOWEST = 60.0                 # mm/min

# Careful starting values of blue diode lasers: energy for one mm2 of cut wall (J), depth of one pass for each watt (mm);
# energy for one mm2 of engraved area (J). Without the first two it cannot be cut.
STARTING = {
    "Plywood": (0.9, 0.28, 1.0), "Softwood": (0.8, 0.30, 0.9), "Hardwood": (1.3, 0.20, 1.2), "MDF": (1.4, 0.20, 0.9),
    "Cardboard": (0.45, 0.5, 0.4), "Acrylic": (1.6, 0.20, 0.8), "POM": (1.6, 0.18, 0.8)}
METALS = ("Aluminium", "Steel", "Brass")


def is_laser(thing):
    """Is an operation or a toolpath one for the laser?"""
    return bool(thing) and thing.get("kind") in KINDS


def has_laser(machine):
    machine = machine or {}
    return machine.get("kind") == "laser" or bool(machine.get("laser"))


def offset_of(machine):
    """(x, y) from the spindle to the beam; a machine that is only a laser has none"""
    machine = machine or {}
    if machine.get("kind") == "laser":
        return 0.0, 0.0
    offset = machine.get("laser_offset") or (0.0, 0.0)
    return float(offset[0]), float(offset[1])


# ── power and speed ───────────────────────────────────────────────────────────
def settings(op, tool, material, machine, thickness):
    """{"power": percent, "feed": mm/min, "passes", "notes": [(severity, code, text)]}: what the operation says, and for
    what it leaves open a careful starting value for this laser, material and thickness."""
    notes, tool = [], tool or {}
    watts, beam = max(_value(tool, "power", 5.0), 0.1), max(_value(tool, "diameter", 0.1), 0.01)
    limit = _value(machine, "max_feed") or 3000.0
    power, feed, passes = _value(op, "power"), _value(op, "feed"), int(_value(op, "passes"))
    values = STARTING.get(material)
    if op.get("kind") == "lasercut":
        if values is None and not (feed > 0 and passes > 0):
            notes.append(("error", "material", f"There are no values for cutting {material} with a diode laser: "
                          "enter speed and passes."))
        energy, deep, _ = values or (1.5, 0.15, 1.0)
        power = min(power, 100.0) if power > 0 else 100.0
        real = watts*power/100.0
        passes = passes if passes > 0 else max(1, min(50, int(math.ceil(thickness/(deep*real) - 1e-6))))
        wanted = 60.0*real/(energy*max(thickness, 0.1)/passes)
        if feed <= 0 and wanted < 0.9*SLOWEST:
            notes.append(("warning", "weak", f"{passes} pass{'es' * (passes > 1)} of this laser will hardly go through {thickness:.3g} mm: "
                          f"that would need {wanted:.0f} mm/min, which burns the edges. Take more passes."))
        if feed <= 0 and _value(op, "power") <= 0 and wanted > limit:
            power = max(5.0, power*limit/wanted)   # the machine is too slow for full power
            wanted = min(wanted, limit)
    else:
        energy = (values or (0, 0, 1.0))[2]
        passes = max(passes, 1)
        step = min(line_step(op, beam), beam)      # (lines far apart are burnt no deeper than close ones)
        wanted = 60.0*watts*(power if power > 0 else 100.0)/100.0/(energy*step)
        if power <= 0:                             # as fast as the machine likes it, and only so much power
            quick = feed if feed > 0 else min(limit, 3000.0)
            power = min(100.0, max(5.0, 100.0*energy*step*quick/60.0/watts))
            wanted = min(quick, wanted)
    feed = feed if feed > 0 else float(min(max(5.0*round(wanted/5.0), SLOWEST), 6000.0))
    if feed > limit > 0:
        notes.append(("warning", "limit", f"The speed of {feed:.0f} mm/min is reduced to {limit:.0f} mm/min, the machine does "
                      "not go faster: it burns more than wanted. Take less power."))
        feed = limit
    return {"power": float(min(round(power, 1), 100.0)), "feed": float(feed), "passes": passes, "notes": notes}


def line_step(op, beam):
    step = _value(op, "step")
    return step if step > 0 and op.get("mode") == "fill" else beam


def _warnings(op, material, log):
    cut = op["kind"] == "lasercut"
    if material in METALS:
        if cut:
            raise CamError(f"A diode laser does not cut {material.lower()}: it is reflected and the heat is led away. Mill it.")
        log.add("warning", "metal", f"Bare {material.lower()} is not marked by a diode laser, only a coating on it (anodised, "
                                    "painted, marking spray). It throws the beam back: cover the machine.")
    elif material == "FR-4":
        if cut:
            raise CamError("A diode laser does not cut FR-4: it chars, the fumes are poisonous. Mill it.")
        log.add("warning", "fumes", "FR-4 gives off poisonous fumes under the laser.")
    elif material == "Acrylic":
        log.add("warning", "clear", "Clear and blue acrylic lets the beam of a blue diode laser through: only dark, opaque "
                                    "acrylic can be " + ("cut." if cut else "engraved."))
    elif material == "POM":
        log.add("warning", "fumes", "POM gives off formaldehyde and burns with a flame that is hardly seen: extract the fumes and "
                                    "do not leave it alone.")


# ── toolpaths ─────────────────────────────────────────────────────────────────
class _Beam:
    """Collects the moves of the beam at one height"""

    def __init__(self, z, cancelled=None):
        self.z, self.cancelled = float(z), cancelled
        self.moves, self.depths, self.start, self.pos = [], [], None, None
        self.loose = []                            # outlines of what is cut free, without a tab

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise paths.Cancelled()

    def _add(self, move, x, y, depth):
        self.moves.append(move)
        self.depths.append(float(depth))
        self.pos = (float(x), float(y))

    def go(self, x, y):
        if self.pos is None:
            self.start, self.pos = (float(x), float(y), self.z), (float(x), float(y))
        elif math.dist(self.pos, (x, y)) > 1e-6:
            self._add(("rapid", float(x), float(y), self.z), x, y, self.z)

    def line(self, x, y, depth, feed="cut"):
        if math.dist(self.pos, (x, y)) > 1e-6:
            self._add(("line", float(x), float(y), self.z, feed), x, y, depth)

    def follow(self, segs, depth):
        for seg in segs:
            if math.dist(self.pos, seg["a"]) > 0.01:
                raise RuntimeError("the path jumps")
            if seg["kind"] == "line" or paths._length(seg) < 0.005:
                self.line(*seg["b"], depth)
                continue
            c, sweep = seg["c"], paths._sweep(seg)
            n = max(1, int(math.ceil(abs(sweep)/math.radians(179.0))))
            a = math.atan2(seg["a"][1] - c[1], seg["a"][0] - c[0])
            for k in range(1, n + 1):
                angle = a + sweep*k/n
                x, y = seg["b"] if k == n else (c[0] + seg["r"]*math.cos(angle), c[1] + seg["r"]*math.sin(angle))
                self._add(("arc", float(x), float(y), self.z, float(c[0]), float(c[1]), bool(sweep > 0), "cut"), x, y, depth)


class _Outline:
    """A path to cut. of_part: it runs along the part and must not cut into it"""

    def __init__(self, path, of_part, label):
        self.path, self.of_part, self.label = path, of_part, label
        self.tabs = True                           # (what falls out of a hole is waste)
        self.frees = path.closed                   # what lies inside is loose when it is cut
        pts = np.array([p for seg in path.segs for p in paths._sample(seg, 0.05)], float)
        self.pts = pts
        self.area = abs(paths._signed_area(pts)) if path.closed and len(pts) > 2 else 0.0


def _contours(job, op, g, log, half):
    """[_Outline] of a cut in no order"""
    side = op.get("side", "outside")
    out, seen = [], set()
    for ref in op.get("geometry") or [{"kind": "outline"}]:
        lines = None
        try:
            found = g.resolve(ref, job)
            if side == "on" and ref["kind"] == "sketch":
                lines = g.sketch_lines(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        kind, own = found["kind"], side
        if kind == "hole":
            c, r = found["c"], found["d"]/2.0
            region, own = paths.Region.from_circles([(c[0], c[1], r)]), "on" if side == "on" else "inside"
            label = f"the hole of {found['d']:.2f} mm at x {c[0]:.2f} y {c[1]:.2f}"
            if not found["through"]:
                log.add("warning", "blind", f"{label[0].upper() + label[1:]} is not a through hole: the laser cuts all the way "
                                            "through.")
        else:
            region = found["region"]
            label = {"outline": "the outline of the part", "face": "the edges of the picked face"}.get(kind) or \
                paths._sketch_label(ref)
        if lines is not None:
            chains = [([dict(seg) for seg in segs], math.dist(segs[0]["a"], segs[-1]["b"]) < 2e-4) for segs in lines]
            new = [_Path(segs, closed) for segs, closed in chains]
        else:
            if region.empty:
                log.add("error", "geometry", f"There is no closed contour in {label}.")
                continue
            cut = region if own == "on" else region.offset(half if own == "outside" else -half)
            new = [] if cut.empty else cut.paths()
            if not new:
                log.add("error", "narrow", f"The beam is wider than {label}: nothing of it can be cut.")
                continue
        for path in new:
            if path.length < 1e-3:
                continue
            x, y = np.mean([p for seg in path.segs for p in (seg["a"], seg["b"])], axis=0)
            mark = (round(path.length, 2), round(float(x), 2), round(float(y), 2), path.closed)
            if mark not in seen:                   # (picked twice)
                seen.add(mark)
                out.append(_Outline(path, kind != "sketch", label))
                if kind == "hole" or own == "outside" and path.closed and paths._signed_area(out[-1].pts) < 0:
                    out[-1].tabs = out[-1].frees = False
                elif own == "inside" and kind != "sketch":
                    out[-1].frees = False
    if side == "on":                               # (such lines have no direction: every second one is an opening)
        for one, level in zip(out, _levels(out)):
            if level % 2 and one.path.closed:
                one.tabs = one.frees = False
    return out


def _levels(outlines):
    """in how many of the others each one lies"""
    out = []
    for one in outlines:
        p = one.pts[0]
        out.append(sum(1 for other in outlines if other is not one and other.area > max(one.area, 1e-9) and
                       bool(cad._pt_in_poly((float(p[0]), float(p[1])), other.pts.tolist()))))
    return out


def _in_order(outlines, start):
    """What lies inside of another one first: once the outer one is cut the piece can move. The nearest next."""
    depth = _levels(outlines)
    here, out = start, []
    for level in sorted(set(depth), reverse=True):
        rest = [one for one, d in zip(outlines, depth) if d == level]
        while rest:
            one = min(rest, key=lambda one: float(np.hypot(*(one.pts - here).T).min()))
            rest.remove(one)
            out.append(one)
            here = np.array(one.path.point(0.0))
    return out


def _cuts_part(one, part, half):
    """mm of an outline on which it takes more than INTO_PART of the part"""
    path = one.path
    n = max(8, min(4000, int(path.length/0.25)))
    points = np.array([path.point((k + 0.5)*path.length/n) for k in range(n)])
    return float(part.contains(points).sum())*path.length/n


def generate_cut(job, op, g, tool, b, log, values, progress):
    half, low, top = _value(tool, "diameter", 0.1)/2.0, float(g.stock_low[2]), b.z
    side, passes = op.get("side", "outside"), values["passes"]
    outlines = _contours(job, op, g, log, half)
    if not outlines:
        return
    silhouette = g.silhouette()
    solid = silhouette.offset((0.0 if side == "on" else half) - INTO_PART, exact=False)
    _is_plate(g, log)
    into = {}
    for one in outlines:
        length = 0.0 if solid.empty else _cuts_part(one, solid, half)
        if length > 0.3 and not (side == "on" and one.of_part):
            into[one.label, one.of_part] = into.get((one.label, one.of_part), 0.0) + length
    for (label, of_part), length in into.items():
        log.add("error" if of_part else "warning", "solid",
                f"{label[0].upper() + label[1:]}: the laser cuts through the part on {length:.1f} mm." +
                ("" if of_part else " If that is not meant, choose the other side or move the drawing."))
    if side == "on" and any(one.of_part for one in outlines):
        log.add("warning", "on", f"The contour is cut on its line: the part gets {half:.3g} mm smaller all around, holes get as "
                                 "much larger.")
    tabs = op.get("tabs") or {}
    count, width = int(_value(tabs, "count")), _value(tabs, "width", 0.5)
    ordered, missing = _in_order(outlines, np.asarray(g.stock_low[:2], float)), 0
    for number, one in enumerate(ordered):
        b.check()
        path, places = one.path, []
        if count and path.closed and one.tabs:
            places = paths._tab_places(path, count, width, 2*half)
            missing += not places
        if one.frees and not places:
            b.loose.append(one.pts[::max(1, len(one.pts)//400)].tolist())
        if path.closed:
            free = paths._start_points(path, places, 0.2)
            if places:                             # begin behind a tab: the cut has no other joint then
                begin = places[0][1]
            else:
                here = b.pos or (float(g.stock_low[0]), float(g.stock_low[1]))
                corners = [s for s in free if any(abs(s - at) < 1e-9 for at in path.starts)] or free
                begin = min(corners, key=lambda s: math.dist(path.point(s), here))
            dark = sorted(((a - begin) % path.length, (a - begin) % path.length + e - a) for a, e in places)
        else:
            begin, dark = 0.0, []
        stretches, at = [], 0.0
        for a, e in dark:
            if a - at > 1e-3:
                stretches.append((at, a))
            at = max(at, e)
        if path.length - at > 1e-3:
            stretches.append((at, path.length))
        for turn in range(passes):
            depth = low - 0.1 if turn == passes - 1 else top - (top - low)*(turn + 1)/passes
            back = not path.closed and turn % 2 == 1     # an open line to and fro
            way = _Path(paths._reversed(path.segs), False) if back else path
            for s0, s1 in stretches:
                b.go(*way.point(begin + s0))
                b.follow(way.cut(begin + s0, begin + s1), depth)
        progress((number + 1)/len(ordered))
    points = _burnt_points(b)
    beside = _beyond_stock(g, points)
    if beside > half + INTO_PART:                  # (around a part as large as the stock the beam runs on its edge)
        log.add("warning", "beside", f"The cut goes {beside:.1f} mm beyond the stock and burns what lies there.")
    if missing:
        log.add("warning", "tabs", f"{missing} contour(s) are too small for the holding tabs and are cut without.")
    if any(one.path.closed for one in ordered) and not count:
        log.add("info", "loose", "What is cut out lies loose and can tip up under the head: holding tabs keep it in its place.")


def _is_plate(g, log):
    """The laser cuts everything through: pockets and slanted sides of the part are not made"""
    high, low = float(g.high[2]), float(g.low[2])
    whole = g.silhouette().area
    for z in (high - 0.02*(high - low), low + 0.02*(high - low)):
        at = _section_area(g, z)
        if whole > 0 and at is not None and whole - at > max(FLAT*whole, 1.0):
            log.add("warning", "flat", "The part is not a plate with upright sides: the laser cuts it as its outline seen from "
                                       "above. Pockets, steps and chamfers are not made.")
            return


def _section_area(g, z):
    try:
        return float(paths.Region.from_mesh_polygons(g_section(g, z)).area)
    except (ValueError, RuntimeError, AttributeError):
        return None


def g_section(g, z):
    """Outlines of the cut through the part at the height z"""
    m3 = paths._m3()
    mesh = m3.Mesh64(np.ascontiguousarray(g.V, np.float64), np.ascontiguousarray(g.T, np.uint64))
    mesh.merge()
    solid = m3.Manifold(mesh)
    if solid.status() != m3.Error.NoError or solid.is_empty():
        raise ValueError("open body")
    return solid.slice(float(z)).to_polygons()


def generate_engrave(job, op, g, tool, b, log, values, progress):
    refs = [ref for ref in op.get("geometry") or () if ref.get("kind") == "sketch"]
    if not refs:
        raise CamError("No sketch chosen yet: press From a sketch.")
    half, depth = _value(tool, "diameter", 0.1)/2.0, b.z - BURNT
    for name in dict.fromkeys(ref["name"] for ref in refs):
        snapshot = next((s for s in job.get("sketches", ()) if s["name"] == name), None)
        if snapshot is not None and g.seen_from_behind(snapshot):
            log.add("warning", "mirrored", f"The sketch '{name}' is seen from behind from the side {g.up}: letters come out "
                                           "mirrored. Turn the part, or draw the sketch on the face that is engraved.")
    if op.get("mode") == "fill":
        _fill(job, op, g, b, log, values, progress, refs, half, depth)
    else:
        _along(job, g, b, log, values, progress, refs, depth)
    if not b.moves:
        return
    points = _burnt_points(b)
    beside = _beyond_stock(g, points)
    if beside > 0.05:
        log.add("warning", "beside", f"The engraving goes {beside:.1f} mm beyond the stock and burns what lies there.")
    elif not g.silhouette().offset(half + INTO_PART, exact=False).contains(points).all():
        log.add("warning", "beside", "Some of the engraving lies beside the part.")
    step = float(g.high[2]) - _lowest_under(g, points)
    if step > 1.0:
        log.add("warning", "focus", f"Some of the engraving lies {step:.1f} mm lower than the top of the part: the beam is not in "
                                    "its focus there and the lines get wide and pale.")


def _burnt_points(b, most=40000):
    """Points along everything that is burnt, close enough to find a hole of the part under a long line"""
    a, moves = np.array(b.start[:2] if b.start else (0.0, 0.0), float), []
    for move, depth in zip(b.moves, b.depths):
        if depth < b.z - 1e-6:
            moves.append((a[0], a[1], move[1], move[2], *(move[4:7] if move[0] == "arc" else (0.0, 0.0, -1))))
        a = move[1:3]
    if not moves:
        return np.zeros((0, 2))
    m = np.array(moves, float)
    size = np.hypot(m[:, 2] - m[:, 0], m[:, 3] - m[:, 1])
    arcs = m[:, 6] >= 0
    r = np.hypot(m[:, 0] - m[:, 4], m[:, 1] - m[:, 5])
    first = np.arctan2(m[:, 1] - m[:, 5], m[:, 0] - m[:, 4])
    sweep = (np.arctan2(m[:, 3] - m[:, 5], m[:, 2] - m[:, 4]) - first) % (2*math.pi)
    sweep = np.where(m[:, 6] > 0, sweep, sweep - 2*math.pi)
    size[arcs] = (r*abs(sweep))[arcs]
    n = np.maximum(1, np.ceil(size/max(0.25, float(size.sum())/most))).astype(int)
    which = np.repeat(np.arange(len(m)), n)
    t = (np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n) + 1)/n[which]
    out = m[which, :2] + (m[which, 2:4] - m[which, :2])*t[:, None]
    curved = arcs[which]
    angle = first[which] + sweep[which]*t
    out[curved] = (m[which, 4:6] + r[which, None]*np.column_stack((np.cos(angle), np.sin(angle))))[curved]
    return np.vstack((m[:, :2], out))


def _beyond_stock(g, points):
    """mm that points lie outside of the stock"""
    return float(np.maximum(g.stock_low[:2] - points.min(0), points.max(0) - g.stock_high[:2]).max()) if len(points) else 0.0


def _lowest_under(g, points):
    heights = g.top_heights(*points[::max(1, len(points)//2000)].T)
    heights = heights[np.isfinite(heights) & (heights > g.low[2] + 1e-3)]
    return float(heights.min()) if len(heights) else float(g.high[2])


def _along(job, g, b, log, values, progress, refs, depth):
    chains = []
    for ref in refs:
        try:
            found = g.sketch_lines(ref, job)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if not found:
            log.add("error", "geometry", f"The sketch '{ref['name']}' has nothing to engrave.")
        chains += [_Path([dict(seg) for seg in segs], math.dist(segs[0]["a"], segs[-1]["b"]) < 2e-4) for segs in found]
    chains = [path for path in chains if path.length > 1e-3]
    here, total = (float(g.stock_low[0]), float(g.stock_low[1])), max(len(chains), 1)
    while chains:
        b.check()
        def ends(path):
            return min((math.dist(here, path.point(0.0)), 0), (math.dist(here, path.point(path.length)), 1))
        path = min(chains, key=lambda path: ends(path)[0])
        chains.remove(path)
        if not path.closed and ends(path)[1]:
            path = _Path(paths._reversed(path.segs), False)
        for turn in range(values["passes"]):
            way = path if path.closed or turn % 2 == 0 else _Path(paths._reversed(path.segs), False)
            b.go(*way.point(0.0))
            b.follow(way.cut(0.0, way.length), depth)
        here = b.pos
        progress(1 - len(chains)/total)


def _fill(job, op, g, b, log, values, progress, refs, half, depth):
    regions = []
    for ref in refs:
        try:
            region = g.resolve(ref, job)["region"]
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        if region.empty:
            log.add("error", "geometry", f"There is no closed contour in {paths._sketch_label(ref)}: engrave along its lines.")
            continue
        regions.append(region)
    if not regions:
        return
    whole = paths.Region.union(regions)
    inner = whole.offset(-half, exact=False)
    lost = whole.minus(inner.offset(1.05*half, exact=False)).without_slivers(0.02) if not inner.empty else whole
    if lost.area > max(0.02*whole.area, 0.05):
        log.add("warning", "narrow", f"{lost.area:.2f} mm2 are left out: they are narrower than the beam. Engrave along the lines "
                                     "as well.")
    if inner.empty:
        return
    step, upright = line_step(op, 2*half), op.get("angle") == 90
    edges = inner.edges
    if upright:
        edges = edges[:, [1, 0, 3, 2]]
    y0, y1 = float(edges[:, [1, 3]].min()), float(edges[:, [1, 3]].max())
    count = max(1, int(math.ceil((y1 - y0)/step - 1e-6)))
    rows = (y0 + y1)/2.0 + (np.arange(count) - (count - 1)/2.0)*step
    low, high = np.minimum(edges[:, 1], edges[:, 3]), np.maximum(edges[:, 1], edges[:, 3])
    plan, pieces = [], 0
    for number, y in enumerate(rows.tolist()):
        if number % 200 == 0:
            b.check()
        some = edges[(low <= y) & (high > y)]
        x = np.sort(some[:, 0] + (y - some[:, 1])*(some[:, 2] - some[:, 0])/(some[:, 3] - some[:, 1]))
        spans = [(p, q) for p, q in zip(x[::2].tolist(), x[1::2].tolist()) if q - p > 0.01]
        pieces += len(spans)*values["passes"]
        if pieces > MOST_LINES:
            raise CamError(f"The area needs more than {MOST_LINES} lines at a distance of {step:g} mm: enter a larger one.")
        if spans:
            plan.append((y, spans))
    beyond = max(_value(op, "overscan"), 0.0)
    place = (lambda x, y: (y, x)) if upright else (lambda x, y: (x, y))
    for _ in range(values["passes"]):
        for number, (y, spans) in enumerate(plan):
            if number % 200 == 0:
                b.check()
                progress(number/len(plan))
            back = number % 2 == 1
            line = [(q, p) for p, q in reversed(spans)] if back else spans
            sign = -1.0 if back else 1.0
            b.go(*place(line[0][0] - sign*beyond, y))
            for p, q in line:                      # at full speed over the whole line, dark between its pieces
                b.line(*place(p, y), b.z, "lead")
                b.line(*place(q, y), depth)
            b.line(*place(line[-1][1] + sign*beyond, y), b.z, "lead")


def _generate(job, op, g, tool, log, progress, cancelled):
    """(_Beam with the moves, power and speed)"""
    if tool is None:
        raise CamError("The operation has no laser: choose one as its tool.")
    if tool.get("kind") != "laser":
        raise CamError("This operation needs a laser: choose one as its tool.")
    machine = job.get("machine") or {}
    if not has_laser(machine):
        raise CamError(f"The machine '{machine.get('name', '')}' has no laser. Choose a laser machine under Machine, or enter under "
                       "Edit machines where the laser sits beside the spindle of this one.")
    if g.empty:
        raise CamError("There is no visible part in the job.")
    if not g.closed:
        log.add("warning", "mesh", "The mesh of the part has gaps: its outline may be wrong. Look at the toolpath.")
    _warnings(op, job.get("material"), log)
    b = _Beam(paths.operation_top(job, op, g), cancelled)
    values = settings(op, tool, job.get("material"), machine, b.z - float(g.stock_low[2]))
    for note in values["notes"]:
        log.add(*note)
    (generate_cut if op["kind"] == "lasercut" else generate_engrave)(job, op, g, tool, b, log, values, progress)
    return b, values


def toolpath(job, op, geometry, progress=None, cancelled=None):
    """The toolpath of a laser operation, as paths.generate makes it for the others, with "power" (percent), "passes",
    "air" (air assist on) and "depths": for every move the height it burns down to."""
    log, tool, text = paths._Log(), paths._job_tool(job, op.get("tool")), op.get("name", "")
    out = {"op": op.get("uid"), "name": text, "kind": op.get("kind"),
           "tool": json.loads(json.dumps(tool, default=cad._json_default)) if tool else None, "speed": 0.0, "coolant": False,
           "feeds": {}, "start": (float(geometry.stock_low[0]), float(geometry.stock_low[1]), float(geometry.stock_high[2])),
           "moves": [], "depths": [], "loose": [], "power": 0.0, "passes": 0, "air": bool(op.get("air")), "messages": log.items,
           "key": paths.operation_key(job, op)}
    report = (lambda value: progress(min(1.0, max(0.0, float(value))), text)) if progress is not None else (lambda value: None)
    try:
        b, values = _generate(job, op, geometry, tool, log, report, cancelled)
        out.update(moves=b.moves, depths=b.depths, loose=b.loose, start=b.start or out["start"], power=values["power"], passes=values["passes"],
                   feeds={"cut": values["feed"], "lead": values["feed"]})
        if not b.moves and not any(item[0] == "error" for item in log.items):
            log.add("error", "empty", "The operation burns nothing.")
    except paths.Cancelled:
        raise
    except CamError as ex:
        log.add("error", "failed", str(ex))
    except Exception as ex:
        cad._trace(f"CAM laser toolpath {text}:\n" + traceback.format_exc())
        log.add("error", "failed", f"The toolpath could not be made ({type(ex).__name__}: {ex}).")
    report(1.0)
    return out


def key_of(job, op, tool):
    """What the toolpath depends on besides the operation, the part and the tool"""
    machine = job.get("machine") or {}
    return [has_laser(machine), machine.get("name"), _value(machine, "max_feed"), job.get("material")]


# ── G-code ────────────────────────────────────────────────────────────────────
def power_word(percent, machine):
    """the S of a power: a part of the S that means full power, $30 of the machine; with decimals when that is small"""
    full = _value(machine, "laser_s") or 1000.0
    power = percent/100.0*full
    if full >= 200.0:
        return max(1, int(round(power)))
    return max(0.01, round(power, 2))


def tool_text(tool):
    return f"T{tool.get('number', 0)} {gcode._heading(str(tool.get('name') or 'Laser'))}, {_value(tool, 'power', 5.0):g} W, beam " \
           f"{_value(tool, 'diameter', 0.1):g} mm"


class LaserPost(gcode.GrblPost):
    """writes laser toolpaths for GRBL 1.1 in laser mode"""

    def program(self, job, toolpaths, origin, box, date="", with_mill=False):
        machine, output = job.get("machine") or {}, job.get("output") or {}
        self.lines, self.marks, self.mark = [], [], None
        self.pos, self.feed, self.power = [None, None, None], None, None
        self.offset = offset_of(machine)
        # (the program tells the place of the spindle: the beam is `offset` beside it)
        self.origin = [float(origin[0]) + self.offset[0], float(origin[1]) + self.offset[1], float(origin[2])]
        self.comments, self.max_feed = output.get("comments", True), machine.get("max_feed")
        full, low, high = _value(machine, "laser_s") or 1000.0, *(np.asarray(c, float) for c in box)
        self._note("SimpleCAD, " + ", ".join(str(part) for part in (job.get("name") or "CAM job", date) if part))
        self._note("LASER " + gcode._heading(tool_text(toolpaths[0]["tool"])), True)
        self._note(f"Laser mode has to be ON: GRBL settings 32=1 and 30={full:.7g}", True)
        self._note("Laser glasses on. Stay beside the machine: it can catch fire", True)
        self._note(f"Material {job.get('material', '')}, " + " x ".join(f"{c:.4g}" for c in high - low) + " mm")
        self._note(self._zero_text(job).split(", Z ")[0])
        if machine.get("kind") != "laser":
            self._note("Spindle off, cutter out", True)
            if any(self.offset):
                self._note("X Y zero of the SPINDLE, the same as for milling", True)
                self._note(f"Its beam is {self.offset[0]:g} mm in X and {self.offset[1]:g} mm in Y beside it", True)
        self._note("Put the laser in focus on the top of the material by hand", True)
        self._note("The program does not move in Z", True)
        self._line("G90 G21 G17 G94")
        self._line(gcode._work_offset(job))
        self._line("M5")
        air = False
        for number, path in enumerate(toolpaths):
            self.mark = (number, 0)
            self._note(f"{path.get('name') or 'Laser'}: {path['power']:g} percent, {path['feeds']['cut']:.0f} mm/min")
            self._dark(path["start"])
            if bool(path.get("air")) != air:
                air = bool(path.get("air"))
                self._line("M8" if air else "M9")
            if not number:
                self._line("M4 S0")
                self.power = 0
            self._beam(number, path, power_word(path["power"], machine))
        self.mark = None
        self._line("M5")
        if air:
            self._line("M9")
        self._line("M30")
        return "\n".join(self.lines) + "\n", self.marks

    def _power(self, value):
        if value == self.power:
            return ""
        self.power = value
        return f" S{value:.7g}"

    def _dark(self, point):
        """a rapid move, always with S0"""
        x, y, _z = self._round(point)
        if [x, y] != self.pos[:2]:
            words = "".join(f" {axis}{gcode._number(v)}" for axis, v, old in zip("XY", (x, y), self.pos) if v != old)
            self._line("G0" + words + (self._power(0) if self.power is not None else ""))
            self.pos[:2] = [x, y]
        elif self.power:                           # (it stands there already)
            self._line("S0")
            self.power = 0

    def _beam(self, number, path, full):
        for k, move in enumerate(path["moves"]):
            self.mark = (number, k)
            if move[0] == "rapid":
                self._dark(move[1:4])
                continue
            feed_name = move[-1]
            x, y, _z = self._round(move[1:4])
            power, feed = full if feed_name == "cut" else 0, path["feeds"][feed_name]
            old = self.pos[:2]
            if [x, y] == old:
                continue
            words = "".join(f" {axis}{gcode._number(v)}" for axis, v, was in zip("XY", (x, y), old) if v != was)
            if move[0] == "line":
                self._line("G1" + words + self._power(power) + self._feed_word(feed))
            else:
                self._curve(move, old, (x, y), power, feed)
            self.pos[:2] = [x, y]

    def _curve(self, move, old, new, power, feed):
        """an arc whose centre fits both rounded ends, or straight pieces when it is too small for that"""
        cx, cy = ((float(c) - o)*1000 for c, o in zip(move[4:6], self.origin))
        dx, dy = new[0] - old[0], new[1] - old[1]
        chord = math.hypot(dx, dy)
        # onto the line through the middle between the two ends
        mx, my = (old[0] + new[0])/2, (old[1] + new[1])/2
        off = ((cx - mx)*dx + (cy - my)*dy)/chord**2
        cx, cy = cx - off*dx, cy - off*dy
        i, j = int(round(cx - old[0])), int(round(cy - old[1]))
        r0, r1 = math.hypot(i, j), math.hypot(old[0] + i - new[0], old[1] + j - new[1])
        if chord < 20 or abs(r0 - r1) > max(2.0, 0.0008*r0) or r0 < 10:
            self._line(f"G1 X{gcode._number(new[0])} Y{gcode._number(new[1])}" + self._power(power) + self._feed_word(feed))
            return
        self._line(f"{'G3' if move[6] else 'G2'} X{gcode._number(new[0])} Y{gcode._number(new[1])} "
                   f"I{gcode._number(i)} J{gcode._number(j)}" + self._power(power) + self._feed_word(feed))


# ── check of the finished text ────────────────────────────────────────────────
def _problem(severity, code, text, op=None, move=None):
    return gcode._problem(severity, code, text, op, move)


def check_text(job, program, origin):
    """([problem], the program as gcode.interpret reads it): is what stands in the text what the toolpaths say, and is the
    laser off wherever it has to be?"""
    machine, out = job.get("machine") or {}, []
    full, offset = _value(machine, "laser_s") or 1000.0, offset_of(machine)
    lines = program["text"].split("\n")
    if max(map(len, lines)) > gcode.LINE_LENGTH:
        out.append(_problem("error", "program", "A line of the G-code is too long"))
    done = gcode.interpret(program["text"])          # (the rules of GRBL)
    for number, text in done.errors[:3]:
        out.append(_problem("error", "program", f"Line {number}: {text}"))
    if done.wcs != gcode._work_offset(job):
        out.append(_problem("error", "program", f"The program uses {done.wcs or 'no work offset'} instead of {gcode._work_offset(job)}"))
    if done.ended is None:
        out.append(_problem("error", "program", "The program has no end"))
    try:
        read = importer.read(program["text"])
    except importer.Unreadable as ex:
        return out + [_problem("error", "program", str(ex))], done
    bare = [importer._clean(raw)[0] for raw in lines]
    if any("Z" in line for line in bare):
        out.append(_problem("error", "program", "The program of the laser moves in Z"))
    spindle, power = None, 0.0
    for number, line in enumerate(bare, 1):        # the laser, read once more line by line
        if not line.strip():
            continue
        for found in re.finditer(r"([GMS])\s*(\d+(?:\.\d+)?)", line):
            letter, value = found.group(1), float(found.group(2))
            if letter == "M" and value in (3, 4, 5):
                spindle = int(value)
            elif letter == "S":
                power = value
        dark = re.match(r"G0(?!\d)", line)
        if spindle == 3:
            out.append(_problem("error", "laser", f"Line {number}: M3 would burn while the machine stands"))
            break
        if spindle == 4 and power > 0 and (dark or not re.search("[XY]", line)):
            out.append(_problem("error", "laser", f"Line {number}: the laser is on " + ("in a rapid move" if dark else "without a move")))
            break
        if power > full + 0.01:
            out.append(_problem("error", "laser", f"Line {number}: S{power:g} is more than full power ({full:g})"))
            break
    if spindle != 5:
        out.append(_problem("error", "laser", "The laser is not switched off at the end"))
    return out + _compare(program, read, origin, offset, full, machine), done


def _compare(program, read, origin, offset, full, machine):
    """every burning move of the text against the toolpaths, in their order"""
    shift = np.array([float(origin[0]) + offset[0], float(origin[1]) + offset[1]])
    limit = _value(machine, "max_feed")
    want = []
    for number, path in enumerate(program["toolpaths"]):
        m = gcode._Moves(path)
        burns = np.array([path["moves"][k][0] != "rapid" and path["moves"][k][-1] == "cut" for k in m.index.tolist()], bool)
        want.append((number, path, m, burns))
    got = [(move, None if program["lines"][move[6] - 1] is None else program["lines"][move[6] - 1]) for move in read.moves]
    done = {number: np.zeros(len(m.kind), dtype=bool) for number, _p, m, _b in want}
    places = {number: {int(k): n for n, k in enumerate(m.index)} for number, _p, m, _b in want}
    for move, mark in got:
        if mark is None:
            return [_problem("error", "program", f"Line {move[6]} moves and belongs to no operation")]
        path, m, burns = next((p, m, b) for n, p, m, b in want if n == mark[0])
        n = places[mark[0]][mark[1]]
        first = mark[1] == 0 and move[0] == 0 and m.kind[n] != gcode.RAPID        # (the way to the operation)
        start = np.asarray(path["start"][:2]) if first else m.b[n, :2]
        where = np.asarray(move[2][:2]) + shift
        fault = None
        if np.hypot(*(where - start)) > 0.003:
            fault = "ends somewhere else than its toolpath"
        elif first:
            fault = "burns on the way to the operation" if move[5] > 0 else None
        else:
            power = power_word(path["power"], machine) if burns[n] else 0
            feed = min(m.feed[n], limit) if limit > 0 else m.feed[n]
            if abs(move[5] - power) > 0.004:
                fault = f"has the power S{move[5]:g} instead of S{power:g}"
            elif move[0] and abs(move[4] - max(round(feed), 1)) > 0.6:
                fault = f"has the speed {move[4]:g} instead of {feed:.0f} mm/min"
            elif bool(move[0]) == (m.kind[n] == gcode.RAPID):
                fault = "is a rapid move in only one of text and toolpath"
            elif _apart(move, m, n, shift) > 0.02:
                fault = "takes another way than its toolpath"
            done[mark[0]][n] = True
        if fault:
            return [_problem("error", "program", f"Line {move[6]} {fault}", path.get("op"), mark[1])]
    out = []
    for number, path, m, burns in want:
        length = np.hypot(*(m.b - m.a)[:, :2].T)
        length[m.arcs] = m.r0[m.arcs]*m.sweep[m.arcs]
        lost = burns & ~done[number] & (length > 0.003)
        if lost.any():
            out.append(_problem("error", "program", f"{path.get('name')}: {int(lost.sum())} move(s) are missing in the G-code",
                                path.get("op"), int(m.index[int(np.argmax(lost))])))
    return out


def _apart(move, m, n, shift):
    """distance of the middle of a move of the text from that of its toolpath"""
    _code, a, b, arc = move[:4]
    if arc is None:
        middle = (np.asarray(a[:2]) + np.asarray(b[:2]))/2
    else:
        cx, cy, ccw, sweep = arc
        r, angle = math.hypot(a[0] - cx, a[1] - cy), math.atan2(a[1] - cy, a[0] - cx) + (0.5 if ccw else -0.5)*sweep
        middle = np.array([cx + r*math.cos(angle), cy + r*math.sin(angle)])
    return float(np.hypot(*(middle + shift - m.at(np.array([n]), np.array([0.5]))[0, :2])))


def faults(path):
    """problems of a laser toolpath itself: gaps, wrong names, a height that changes"""
    out, op, name = [], path.get("op"), path.get("name") or "Laser"
    if len(path.get("depths") or ()) != len(path["moves"]):
        out.append(_problem("error", "toolpath", f"{name}: the toolpath is not complete", op))
    if not all(math.isfinite(c) for move in path["moves"] for c in move[1:4]):
        return out + [_problem("error", "toolpath", f"{name}: a position is no number", op)]
    if not (_value(path, "power") > 0 and path["feeds"].get("cut", 0) > 0):
        out.append(_problem("error", "feed", f"{name}: power or speed is zero", op))
    if any(move[0] not in ("rapid", "line", "arc") or move[0] != "rapid" and move[-1] not in ("cut", "lead") for move in path["moves"]):
        out.append(_problem("error", "toolpath", f"{name}: an unknown move", op))
    z = np.array([move[3] for move in path["moves"]] + [path["start"][2]], float)
    if np.ptp(z) > 1e-6:
        out.append(_problem("error", "toolpath", f"{name}: the beam changes its height", op))
    return out


def order_problems(operations, toolpaths):
    """Something that is done to a piece after it was cut free: it may have moved. operations: the enabled ones in their order"""
    ways = {path.get("op"): path for path in toolpaths}
    out, cuts = [], []
    for op in operations:
        path = ways.get(op.get("uid"))
        if path is None or not path.get("moves"):
            continue
        first = next((name for name, loose in cuts if not is_laser(op) or _works_in(path, loose)), None)
        if first is not None:
            out.append(_problem("warning", "order", f"comes after {first}, which cuts the piece out: it may have moved by then. Put "
                                "this operation before the cut.", op.get("uid")))
        if path.get("loose"):
            cuts.append((op["name"], path["loose"]))
    return out


def _works_in(path, outlines):
    """Does a laser operation burn inside of one of these outlines (and not along it, as the same cut once more)?"""
    points = np.array([m[1:3] for m in path["moves"] if m[0] != "rapid" and m[-1] == "cut"], float).reshape(-1, 2)
    points = points[::max(1, len(points)//2000)]
    for outline in outlines:
        p = np.array(outline, float)
        q = np.roll(p, -1, axis=0)
        some = points[paths._inside(points, np.hstack((p, q)))]
        if not len(some):
            continue
        length = np.maximum(((q - p)**2).sum(1), 1e-12)
        for k in range(0, len(some), 256):
            part = some[k:k + 256, None]
            t = np.clip(((part - p)*(q - p)).sum(2)/length, 0.0, 1.0)
            if (np.hypot(*np.moveaxis(part - p - t[..., None]*(q - p), 2, 0)).min(1) > 0.5).any():
                return True
    return False


def machine_problems(machine):
    """A laser that is said to sit exactly where the spindle is"""
    if machine.get("kind") == "laser" or not has_laser(machine) or any(offset_of(machine)):
        return []
    return [_problem("warning", "offset", "The machine says that the beam is exactly where the spindle is (0 / 0 mm). When the laser sits "
                     "beside it, enter the way from the spindle to the beam under Edit machines, else everything is burnt in the wrong "
                     "place.")]
