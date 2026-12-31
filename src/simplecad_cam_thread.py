"""Thread milling of the CAM add-on: threads in holes and on round bosses.

The tool has teeth with the angle of the thread at its end and a thinner neck above them. It goes along a helix with the pitch
of the thread, so one tool makes any diameter and, with a single tooth, any pitch. Every pass follows the same groove, a
little deeper each time; the tool comes to the wall and leaves it on an arc.

Size, pitch and hand are read from the threads modelled in the part (also in a STEP file: they are found on the mesh), or the
user chooses a size for a plain hole or boss. The diameters are those of the thread standards (ISO 68-1, ISO 228-1), not those
of the modelled thread, which has room for 3-D printing.

`generate_thread` makes the moves. `problems` and `drilled` check them again from the moves alone: that the teeth cut nothing
but the groove of the thread, all passes the same one, that neck and shank stay clear, and that the hole is there by then.
The height map of the stock and the test against the part cannot look under a tooth: for them `seen` gives a tool without
the part of the teeth that is in the groove."""
import math

import numpy as np

import simplecad_cam_gcode as gcode
import simplecad_cam_paths as paths
from simplecad_cam_paths import CamError, Region, _value

cad = paths.cad

AUTO, CUSTOM = "auto", "custom"
FLOOR_GAP = 0.3                    # mm between the tool and the floor of a blind hole: chips lie there
BOSS_GAP = 0.5                     # between a boss and the tool that comes down beside it
SIDE_GAP = 0.05                    # least room of the neck beside the crest of the thread, and of the tool in the hole
# Largest radial cut of a pass (mm); the others stand all of a thread up to a pitch of 2 mm
PASS_DEPTH = {"Aluminium": 0.40, "Brass": 0.40, "Steel": 0.20, "FR-4": 0.70}
SOFT_PASS = 1.1
FAMILIES = ("ISO", "ISO fine", "G")            # offered in the list; a modelled UNC or UNF thread is made as well
OTHERS = {"NPT": "NPT threads are tapered", "Tr": "trapezoidal threads need a tool of their own",
          "ST": "this is the hole of a self-tapping screw"}


# ── sizes ─────────────────────────────────────────────────────────────────────
def _size(label, major, pitch, family):
    return {"label": label.replace(" (fine)", ""), "major": float(major), "pitch": float(pitch), "family": family,
            "angle": 55.0 if family == "G" else 60.0}


SIZES = {}                         # label: size, in the order of the list
for _label, _major, _pitch, _family in cad.THREAD_SIZES:
    if _family in FAMILIES:
        _item = _size(_label, _major, _pitch, _family)
        SIZES[_item["label"]] = _item
SIZE_KEYS = (AUTO, *SIZES, CUSTOM)


def matching_size(major, pitch):
    """The standard thread a modelled one is, or one of its own numbers. A family that cannot be milled is told by its name."""
    best = None
    for label, nominal, p, family in cad.THREAD_SIZES:
        off = abs(nominal - major) / nominal + abs(p - pitch) / p
        if abs(nominal - major) <= max(0.01 * nominal, 0.05) and abs(p - pitch) <= 0.02 * p and (best is None or off < best[0] - 1e-9):
            best = off, _size(label, nominal, p, family)
    if best is not None:
        return best[1]
    # (measured on a mesh: a round value that is as near as that is the one that was drawn)
    major, pitch = (round(value, 1) if abs(round(value, 1) - value) <= 0.004 * value else round(value, 2) for value in (major, pitch))
    pitch = next((p for p in cad_pitches() if abs(p - pitch) <= 0.005 * p), pitch)
    return _size(f"Ø{major:g} × {pitch:g}", major, pitch, "Custom")


def cad_pitches():
    """The pitches of the standard threads"""
    return sorted({p for _label, _major, p, _family in cad.THREAD_SIZES})


def depth_of(size):
    """Radial depth of the basic profile, from the nominal diameter to that of the core hole"""
    return (0.640327 if size["angle"] == 55.0 else 0.541266) * size["pitch"]


def core_drill(size):
    """Usual drill for the core hole"""
    d = size["major"] - size["pitch"]
    return round(d, 1 if d > 3.0 else 2)


def tolerance(size):
    """(least room, most room) on the pitch diameter of a hole (6H) and of a boss (6g), ISO 965-1; G: ISO 228-1, class A"""
    p, d = size["pitch"], size["major"]
    if size["angle"] == 55.0:
        wide = 0.107 if p < 1.0 else 0.125 if p < 1.5 else 0.142 if p < 2.0 else 0.180
        return (0.0, wide), (0.0, wide)
    shaft = 0.090 * p ** 0.4 * d ** 0.1
    return (0.0, 1.32 * shaft), (0.001 * (15.0 + 11.0 * p), 0.001 * (15.0 + 11.0 * p) + shaft)


# ── the tool ──────────────────────────────────────────────────────────────────
def rows(tool):
    """Teeth above each other; 1: a single one, for any pitch it is large enough for"""
    pitch = _value(tool, "pitch")
    return max(1, int(round(_value(tool, "flute_length") / pitch))) if pitch > 0.0 else 1


def _slope(tool):
    return math.tan(math.radians(min(max(_value(tool, "tip_angle", 60.0), 20.0), 90.0)) / 2.0)


def _flat(tool):
    """Width of the tooth at its tip"""
    return _value(tool, "tip_width") or 0.125 * _value(tool, "pitch")


def _first_tooth(tool):
    """Height of the middle of the lowest tooth above the end of the tool"""
    return 0.5 * _value(tool, "flute_length") / rows(tool)


def largest_pitch(tool):
    """What a tool can cut: its own pitch, or for a single tooth the one its flanks are just long enough for"""
    if _value(tool, "pitch") > 0.0:
        return _value(tool, "pitch")
    deep = min(0.5 * (_value(tool, "flute_length") - _flat(tool)) / _slope(tool),
               0.5 * (_value(tool, "diameter") - _value(tool, "neck")) - SIDE_GAP)
    # (from the core to the tip of the tooth: see _Fit)
    share, half = 0.541266 - 0.324760, 0.5 / (2.0 * math.tan(math.radians(30.0)))
    return max(0.0, deep + 0.5 * _flat(tool) / math.tan(math.radians(30.0))) / (share + half)


def best_tool(tools, wanted):
    """The thread mill for [(size, internal, diameter of the hole or boss, how deep the thread goes)]: the thickest that does
    not make the thread loose, one that reaches deep enough first. None when none can cut the first of them."""
    rated = []
    for tool in tools:
        if tool.get("kind") != "thread":
            continue
        fits = []
        for size, internal, d, deep in wanted:
            try:
                fit = _Fit(tool, size, internal, d, None)
            except CamError:
                fits.append((0, 0, 0))
                continue
            fits.append((1, _value(tool, "reach") >= deep, fit.room + fit.loose <= 1.05 * fit.limits[1]))
        if fits and fits[0][0]:
            rated.append((tuple(sum(f[k] for f in fits) for k in range(3)), _value(tool, "diameter"), len(rated), tool))
    return max(rated, key=lambda item: item[:3])[3] if rated else None


class _Fit:
    """A tool in a thread. .contact: radius (from the axis of the thread) the tip of a tooth reaches, .centre: radius of the
    way of the tool, .room: what the pitch diameter gets more (hole) or less (boss) than the basic size, .loose: mm the thread
    gets wider by itself, because the tool is round and goes on a helix."""

    def __init__(self, tool, size, internal, d, allowance):
        """d: diameter of the hole or boss before the thread is cut; allowance: None = automatic"""
        name, label, p, half = tool.get("name") or "The tool", size["label"], size["pitch"], _slope(tool)
        self.r, self.neck = 0.5 * _value(tool, "diameter"), 0.5 * _value(tool, "neck")
        self.shank, self.reach = 0.5 * _value(tool, "shank"), _value(tool, "reach")
        self.size, self.internal, self.first, self.rows = size, internal, _first_tooth(tool), rows(tool)
        if size["family"] in OTHERS:
            raise CamError(f"{label} cannot be milled here: {OTHERS[size['family']]}.")
        if abs(_value(tool, "tip_angle", 60.0) - size["angle"]) > 0.6:
            raise CamError(f"{label} needs teeth of {size['angle']:g}°, those of the tool have {_value(tool, 'tip_angle', 60.0):g}°.")
        own = _value(tool, "pitch")
        if own > 0.0 and abs(own - p) > 0.003 * p:
            raise CamError(f"The teeth of the tool have a pitch of {own:g} mm, {label} has {p:g} mm. Choose a tool with this pitch, "
                           "or one with a single tooth.")
        flat, most = _flat(tool), (0.125 if internal else 0.25) * p
        if flat > 1.1 * most + 0.01:
            raise CamError(f"The tip of the tooth is {flat:g} mm wide, {label} has room for {most:.2g} mm: the tool is made for a "
                           "coarser thread.")
        # where the thread is as wide as its gap (the pitch diameter) the tooth has to be half a pitch wide
        above = (0.5 * p - flat) / (2.0 * half)
        middle = 0.5 * size["major"] - (0.320164 if size["angle"] == 55.0 else 0.324760) * p
        sign, before = (1.0 if internal else -1.0), 0.5 * d
        def place(room):
            self.room = room
            self.contact = middle + sign * (0.5 * room + above)
            self.centre = self.contact - sign * self.r
            self.depth = sign * (self.contact - before)
        limits = tolerance(size)[0 if internal else 1]
        wanted = 0.5 * sum(limits) if allowance is None else float(allowance)
        place(wanted)
        if internal and self.r > before - SIDE_GAP:
            raise CamError(f"The tool of {2 * self.r:g} mm does not fit into the hole of {d:.4g} mm: {label} needs a thinner one.")
        self.loose = self._widening(half, flat, sign) / half * 2.0
        if allowance is None:
            place(max(wanted - self.loose, 0.0))
        self.limits = limits
        if internal and self.centre < 0.02:
            raise CamError(f"The tool of {2 * self.r:g} mm is too thick for {label}.")
        if self.depth > 0.0:
            if own <= 0.0 and 0.5 * (_value(tool, "flute_length") - flat) / half < self.depth - 0.02:
                raise CamError(f"The tooth of the tool is too small for {label}: it cuts pitches up to about "
                               f"{largest_pitch(tool):.2g} mm.")
            free = (before - (self.centre + self.neck)) if internal else (self.centre - self.neck) - before
            if free < SIDE_GAP - 1e-6:
                raise CamError(f"The neck of the tool ({2 * self.neck:g} mm) touches the thread of {label}: it needs a tool with "
                               "larger teeth or a thinner neck.")

    def _widening(self, half, flat, sign):
        """How much wider (mm along the axis, on one flank) the groove gets than the tooth: beside the point where it is
        deepest the round tool is still, or already, in the wall, and at another height than the thread there"""
        turn = np.radians(np.linspace(0.0, 90.0, 181))[:, None]
        far = np.linspace(0.0, 1.0, 21) * depth_of(self.size)
        rho = self.r - far[None, :]
        x, y = self.centre + sign * rho * np.cos(turn), rho * np.sin(turn)
        away, angle = np.hypot(x, y), np.arctan2(y, x)
        tooth = 0.5 * flat + far * half
        thread = 0.5 * flat + sign * (self.contact - away) * half
        inside = sign * (self.contact - away) <= depth_of(self.size)
        return float(np.where(inside, tooth + self.size["pitch"] * np.abs(angle) / math.tau - thread, 0.0).max(initial=0.0))


# ── threads, holes and bosses of the part ─────────────────────────────────────
def part_threads(g):
    """Threads modelled along the spindle: {"c", "minor", "major" (diameters), "pitch", "low", "high", "internal", "hand"}"""
    known = getattr(g, "_modelled_threads", None)
    if known is None:
        known = []
        # (a thread has many faces that lean by about half of its angle; without them there is nothing to look for)
        lean = np.abs(g._normal[:, 2]) if len(g.T) else np.zeros(0)
        if np.count_nonzero((lean > 0.5) & (lean < 0.99)) > 60:
            try:
                found = cad._drawing_topology(g.V, g.T)["threads"]
            except Exception as ex:                # (an odd mesh: then nothing is known of its threads)
                cad._dbg(f"CAM threads: {ex}")
                found = []
            for item in found:
                if abs(float(item["axis"][2])) > 1.0 - 1e-6:
                    known.append({"c": [float(item["point"][0]), float(item["point"][1])], "minor": 2.0 * item["minor"],
                                  "major": 2.0 * item["major"], "pitch": float(item["pitch"]), "low": float(item["low"]),
                                  "high": float(item["high"]), "internal": bool(item["internal"]), "hand": item["hand"]})
        g._modelled_threads = known
    return known


def thread_at(g, c, internal, low=-math.inf, high=math.inf, d=None):
    """The highest modelled thread on the axis c between two heights, or None. d: of the hole or boss it has to belong to"""
    found = [t for t in part_threads(g) if t["internal"] == internal and math.dist(t["c"], c) < 0.05 and
             t["high"] > low + 0.01 and t["low"] < high - 0.01 and
             (d is None or abs(t["minor" if internal else "major"] - d) < 0.1)]
    return max(found, key=lambda t: t["high"], default=None)


def with_core_holes(g, bores):
    """The bores [(x, y, r, low, high)] of a part; where a thread is modelled its core hole, as long as the thread is. (Its crest
    is cut into a narrow band, which may be found only in part or not at all.)"""
    for t in part_threads(g):
        if not t["internal"]:
            continue
        left = []
        for x, y, r, low, high in bores:
            if math.dist((x, y), t["c"]) > 0.05 or not 0.5 * t["minor"] - 0.02 < r < 0.5 * t["major"] + 0.02 or \
                    low > t["high"] or high < t["low"]:
                left.append((x, y, r, low, high))
                continue
            left += [(x, y, r, a, b) for a, b in ((low, t["low"]), (t["high"], high)) if b - a > 0.05]
        bores = left + [(*t["c"], 0.5 * t["minor"], t["low"], t["high"])]
        for up in (False, True):                   # the plain hole goes on there, but its wall was not found as one
            end = t["high"] if up else t["low"]
            if not any(math.dist(b[:2], t["c"]) < 0.05 and b[2] > 0.5 * t["minor"] + 0.02 and
                       (b[4] > end + 0.05 and b[3] < end + 0.5 * t["pitch"] if up else b[3] < end - 0.05 and b[4] > end - 0.5 * t["pitch"])
                       for b in left):
                rim = _rim(g, t, end, up)
                if rim is not None:
                    bores.append((*t["c"], 0.5 * t["major"], *((end, rim) if up else (rim, end))))
    return bores


def _rim(g, t, end, up):
    """Height at which a plain hole as wide as the thread ends beyond it: the next full ring of corners of the mesh. None when
    there is none, or something lies between."""
    V, r = g.V, 0.5 * t["major"]
    away = V[:, :2] - np.asarray(t["c"])
    on = (np.abs(np.hypot(away[:, 0], away[:, 1]) - r) < max(0.004, 0.004 * r)) & (V[:, 2] > end + 0.05 if up else V[:, 2] < end - 0.05)
    levels = np.unique(np.round(V[on, 2], 4))
    for z in levels if up else levels[::-1]:
        ring = away[on & (np.abs(V[:, 2] - z) < 2e-4)]
        angle = np.sort(np.arctan2(ring[:, 1], ring[:, 0]))
        if len(angle) >= 8 and np.diff(np.r_[angle, angle[0] + math.tau]).max() < math.radians(37.0):
            crossed = g._axis_heights(*t["c"])
            low, high = (end, z) if up else (z, end)
            return None if ((crossed > low + 0.01) & (crossed < high - 0.01)).any() else float(z)
    return None


def span(hole, d, major=0.0):
    """(lowest, highest height of the wall of the diameter d in a hole of the part, does it go on wider or not at all below that).
    Wider steps next to it that are still narrower than the thread, major, get the thread as well."""
    steps = sorted(hole["steps"], key=lambda s: -s[1])
    first = min(range(len(steps)), key=lambda k: abs(steps[k][0] - d))
    if abs(steps[first][0] - d) > 0.05:
        return hole["bottom"], hole["top"], hole["through"]
    same = lambda s: d - 0.05 < s[0] < major - 0.02
    last = first
    while first > 0 and same(steps[first - 1]):
        first -= 1
    while last + 1 < len(steps) and same(steps[last + 1]):
        last += 1
    low, high = steps[last][2], hole["top"] if first == 0 else steps[first][1]
    wider = last + 1 < len(steps) and steps[last + 1][0] > steps[last][0]
    return low, high, bool(wider or hole["through"] and low <= hole["bottom"] + 0.01)


def thread_holes(g):
    """The holes of the part, and the wider steps in them that have a thread of their own"""
    out = [dict(hole, kind="hole") for hole in g.holes()]
    for hole in list(out):
        for d, high, low in hole["steps"]:
            if d > hole["d"] + 0.05 and thread_at(g, hole["c"], True, low, high, d) is not None:
                try:
                    out.append(dict(g.resolve({"kind": "hole", "c": hole["c"], "d": d}), kind="hole"))
                except CamError:                   # below a narrower one
                    pass
    return out


def of_ref(g, ref):
    """The thread that is modelled in a picked hole or boss, or None"""
    return thread_at(g, ref["c"], ref["kind"] == "hole", ref["bottom"], ref["top"], ref["d"])


def wrong_core(size, d):
    """What is wrong with a hole of the diameter d for a thread, "" when nothing is"""
    share = 0.5 * (size["major"] - d) / depth_of(size)
    if share < 0.3:
        return f"that is too wide for {size['label']}, nothing would be left for the thread"
    if share > 1.12:
        return f"that is too narrow for {size['label']}, no screw would go in"
    return ""


def bosses(g):
    """Round bosses along the spindle with nothing above them: {"kind": "boss", "c", "d", "top", "bottom"}, the largest last"""
    known = getattr(g, "_round_bosses", None)
    if known is None:
        items = [(x, y, 2.0 * r, low, high) for x, y, r, low, high in g._cylinders(outside=True)]
        for t in part_threads(g):
            if not t["internal"]:                  # (its crest may be too narrow to be found as a cylinder)
                items = [i for i in items if math.dist(i[:2], t["c"]) > 0.05 or i[4] <= t["low"] + 0.01 or i[3] >= t["high"] - 0.01]
                items.append((*t["c"], t["major"], t["low"], t["high"]))
        known = []
        for x, y, d, low, high in items:
            if g.region_above(high + 0.01).meet(Region.from_circles([(x, y, 0.5 * d - 0.05)])).empty:
                known.append({"kind": "boss", "c": [float(x), float(y)], "d": float(d), "top": float(high), "bottom": float(low)})
        known.sort(key=lambda b: (round(b["d"], 3), round(b["c"][1], 3), round(b["c"][0], 3)))
        g._round_bosses = known
    return known


def resolve_boss(g, ref):
    c, d = [float(x) for x in ref["c"]], float(ref["d"])
    if ref.get("setup"):
        raise CamError(f"A picked boss of {d:.2f} mm lies across the spindle since the part was turned: it can be reached with "
                       f"{ref['setup'][0]} on top. Take it out, or turn the part.")
    near = [b for b in bosses(g) if math.dist(b["c"], c) < 0.05 and abs(b["d"] - d) < 0.05]
    if not near:
        raise CamError(f"The boss of {d:.2f} mm at x {c[0]:.2f} y {c[1]:.2f} is not in the part (any more) or cannot be reached "
                       "from this side.")
    return dict(min(near, key=lambda b: abs(b["top"] - float(ref.get("top", b["top"])))))


def wanted_size(op, thread):
    """The size an operation makes where the part has this thread (or none); None when that is not known"""
    if op.get("size", AUTO) == CUSTOM:
        major, pitch = max(_value(op, "major", 8.0), 0.1), max(_value(op, "pitch", 1.25), 0.05)
        return _size(f"Ø{major:g} × {pitch:g}", major, pitch, "Custom")
    if op.get("size", AUTO) != AUTO:
        return SIZES.get(op["size"])
    return matching_size(thread["major"], thread["pitch"]) if thread is not None else None


def guess(d, internal=True):
    """Words for the thread a plain hole or boss of the diameter d may be meant for: the coarse metric one"""
    for size in SIZES.values():
        if size["family"] == "ISO" and abs((core_drill(size) if internal else size["major"]) - d) < 0.06:
            return size["label"]
    return None


def places(job, op, g, tool, log):
    """[{"c", "size", "internal", "hand": 1 right, -1 left, "d", "low", "high" of the thread, "open": nothing is above it, "floor":
    lowest height of the tool, "fit"}] of an operation. What cannot be made is a message."""
    if not op.get("geometry"):
        raise CamError("No hole is picked: pick holes or round bosses, or take all threads of the part.")
    out, unknown = [], {}
    allowance = op.get("allowance")
    for ref in op["geometry"]:
        internal = ref.get("kind") == "hole"
        if not internal and ref.get("kind") != "boss":
            log.add("error", "geometry", "A thread can only be cut in a hole or on a round boss: another pick is skipped.")
            continue
        try:
            found = g.resolve(ref, job) if internal else resolve_boss(g, ref)
        except CamError as ex:
            log.add("error", "geometry", str(ex))
            continue
        c, d = found["c"], float(found["d"])
        spot = f"{'hole' if internal else 'boss'} at x {c[0]:.2f} y {c[1]:.2f}"
        low, high, free = span(found, d) if internal else (found["bottom"], found["top"], False)
        thread = thread_at(g, c, internal, low, high, d)
        size = wanted_size(op, thread)
        if size is None:
            unknown.setdefault((internal, round(d, 2)), []).append(c)
            continue
        if thread is not None and op.get("size", AUTO) != AUTO:
            drawn = matching_size(thread["major"], thread["pitch"])
            if abs(drawn["major"] - size["major"]) > 0.02 or abs(drawn["pitch"] - size["pitch"]) > 0.01:
                log.add("warning", "other-thread", f"The part has {drawn['label']} there and {size['label']} is chosen under Thread "
                                                   f"(the {spot}).")
        share = (0.5 * (size["major"] - d) if internal else 0.0) / depth_of(size)
        if internal and wrong_core(size, d):
            log.add("error", "core", f"The {spot} is {d:.4g} mm wide: {wrong_core(size, d)}. The core hole has {core_drill(size):g} mm" + (
                ": draw it that wide, or use the Thread tool on the hole." if share < 0.3 else "."))
            continue
        if internal and share < 0.6:
            log.add("warning", "core", f"The {spot} is {d:.4g} mm wide: the thread {size['label']} gets only {100 * share:.0f} % of its "
                                       f"depth. The usual core hole has {core_drill(size):g} mm.")
        if not internal and abs(d - size["major"]) > max(0.25 * size["pitch"], 0.1):
            what = "thin" if d < size["major"] else "thick"
            log.add("error", "core", f"The {spot} is {d:.4g} mm thick: too {what} for {size['label']}.")
            continue
        try:
            fit = _Fit(tool, size, internal, d, None if allowance is None else _value(op, "allowance"))
        except CamError as ex:
            log.add("error", "tool", str(ex))
            continue
        if fit.depth < 0.05 * size["pitch"]:
            log.add("error", "core", f"The {spot}: with this Extra room the tool does not reach the wall.")
            continue
        most = fit.room + fit.loose
        if most > 1.6 * fit.limits[1] + 0.01:
            log.add("warning", "loose", f"{size['label']} gets loose: about {most:.2f} mm of play, usual are up to {fit.limits[1]:.2f} mm. " + (
                f"The tool of {2 * fit.r:g} mm is thick for this thread: take a thinner one." if fit.loose > fit.room else
                "Take less Extra room."))
        if internal:
            low, high, free = span(found, d, size["major"])
        wall = low, high
        if thread is not None:
            low, high = thread["low"] if thread["low"] > low + 0.3 * size["pitch"] else low, min(high, thread["high"])
            if high > wall[1] - 0.6 * size["pitch"]:
                high = wall[1]
        length = _value(op, "length")
        if length > 0.0:
            low = max(low, high - length)
        hand = op.get("hand", AUTO)
        if hand == AUTO:
            hand = thread["hand"] if thread is not None else "right"
        out.append({"c": (float(c[0]), float(c[1])), "size": size, "internal": internal, "hand": -1 if hand == "left" else 1, "d": d,
                    "low": float(low), "high": float(high), "spot": spot, "fit": fit, "found": found, "wall": wall, "free": free,
                    "open": g.region_above(high + 0.02).meet(Region.from_circles(
                        [(c[0], c[1], max(fit.contact, 0.5 * d) - 0.02)])).empty})
    for (internal, d), spots in unknown.items():
        word = "hole" if internal else "boss"
        idea = guess(d, internal)
        log.add("error", "size", f"{len(spots)} {word}{'s' if len(spots) > 1 else ''} of {d:g} mm {'have' if len(spots) > 1 else 'has'} no "
                                 f"thread in the part (the first at x {spots[0][0]:.2f} y {spots[0][1]:.2f}): choose the size under Thread" +
                (f". {d:g} mm is the {'core hole' if internal else 'size'} of {idea}." if idea else "."))
    unique = []
    for item in out:
        if not any(math.dist(item["c"], other["c"]) < 0.01 and item["internal"] == other["internal"] and
                   abs(item["high"] - other["high"]) < 0.01 for other in unique):
            unique.append(item)
    return unique


# ── toolpaths ─────────────────────────────────────────────────────────────────
def passes_of(op, depth, material):
    """Radial cuts the thread is made in; 0 in the operation = automatic"""
    if _value(op, "passes") >= 1:
        return int(min(_value(op, "passes"), 50))
    # (the cut gets thinner with every pass: the first one takes the most, its chip is a triangle)
    return max(1, int(math.ceil((depth / PASS_DEPTH.get(material, SOFT_PASS)) ** 2 - 1e-6)) if depth > PASS_DEPTH.get(
        material, SOFT_PASS) else 1)


def _surfaces(g, c, inner, outer):
    """Highest surface of the part in a ring around c"""
    n = max(4, int(math.ceil((outer - inner) / 0.25)))
    radii = np.linspace(inner, outer, n + 1)
    angle = np.linspace(0.0, math.tau, 72, endpoint=False)
    r, a = (v.ravel() for v in np.meshgrid(radii, angle))
    return float(np.asarray(g.top_heights(c[0] + r * np.cos(a), c[1] + r * np.sin(a))).max())


def _cone(job, op, g, place):
    """Height at which the hole has its full width, or None: the drill that makes it before leaves a cone below that. (A thinner
    one that goes ahead does not count.)"""
    made = []
    for other, tool in paths.drills_before(job, op):
        for x, y, z in paths._drill_targets(job, other, g, tool, paths._Log(), paths._Builder(0.0)):
            if math.dist((x, y), place["c"]) < 0.05:
                made.append((_value(tool, "diameter"), z + paths._tip_length(tool)))
    widest = max((d for d, _z in made), default=0.0)
    return min((z for d, z in made if d > widest - 0.01), default=None)


def _heights(place, job, op, g, tool, log):
    """(lowest, highest) height of the tooth on its way"""
    fit, found, p = place["fit"], place["found"], place["size"]["pitch"]
    low, high = place["low"], place["high"]
    at_end = low < place["wall"][0] + 0.01
    drill = False
    if place["internal"]:
        through = place["free"] and at_end
        if found["through"]:
            floor = found["below"] if found["below"] is not None else -math.inf
            if float(g.stock_low[2]) < found["bottom"] - 1e-3:     # stock below the part: the hole ends in it
                cone = _cone(job, op, g, place)
                drill = cone is not None
                floor = max(floor, cone if drill else -math.inf)
        else:
            cone = _cone(job, op, g, place)
            floor = found["bottom"] if place["free"] else place["wall"][0]
            floor = floor if cone is None else max(floor, cone)
        floor += FLOOR_GAP
    else:
        floor = _surfaces(g, place["c"], 0.5 * place["d"] + 0.05, math.hypot(*_beside(place)) + fit.r)
        through, floor = not math.isfinite(floor), floor + FLOOR_GAP
    first = low - 0.5 * p if through else low + (0.25 * p if place["internal"] and at_end else 0.0)
    first = max(first, floor + fit.first + _dip(place))
    last = high + 0.5 * p if place["open"] else high
    if last - first < 0.9 * p:
        raise CamError(f"The {place['spot']} is not deep enough for {place['size']['label']} with this tool.")
    if first > low + 0.75 * p:
        log.add("warning" if first - low > 2.0 * p else "info", "short",
                f"{place['size']['label']}: the lowest {first - low:.1f} mm of the {place['spot']} stay without a full thread, the "
                f"tool ends {fit.first:.1f} mm below its tooth" + (
                    ". Enter a larger Break-through in the Drill operation before it if the screw needs them." if drill else
                    ". Drill deeper if the screw needs them." if place["internal"] else "."))
    return first, last


def _dip(place):
    """How far below the thread the tool gets on its way in or out: it follows the helix there as well"""
    if place["internal"]:
        return 0.25 * place["size"]["pitch"]
    radius, side = _beside(place)
    return math.atan2(side, radius) / math.tau * place["size"]["pitch"]


def generate_thread(job, op, g, tool, b, log, stepdown, progress):
    if tool.get("kind") != "thread":
        raise CamError("Threads need a thread mill: choose one.")
    found = places(job, op, g, tool, log)
    if not found:
        return
    material = job.get("material")
    made = []
    order = paths._short_tour([p["c"] for p in found], g.stock_low[:2])
    for number, k in enumerate(order):
        b.check()
        place = found[k]
        mark, begun = b.mark(), len(b.moves)
        try:
            _mill(place, job, op, g, tool, b, log, material)
        except CamError as ex:
            b.back_to(mark)
            log.add("error", "thread", str(ex))
            continue
        place["moves"] = begun, len(b.moves)
        made.append(place)
        progress((number + 1) / len(order))
    if not made:
        return
    fits = [p["fit"] for p in made]
    # The feed holds where the teeth cut. The middle of the tool is slower inside a hole and faster around a boss
    # one; that differs most in the first pass, which is the nearest to the axis (hole) or the farthest from it (boss)
    begin = [0.5 * p["d"] + (1.0 if p["internal"] else -1.0) * p["fit"].depth / math.sqrt(p["cuts"]) for p in made]
    b.pace = min(1.0 + (-1.0 if p["internal"] else 1.0) * p["fit"].r / c for p, c in zip(made, begin))
    b.thread = [{"c": list(p["c"]), "d": p["d"], "label": p["size"]["label"], "major": p["size"]["major"], "pitch": p["size"]["pitch"],
                 "angle": p["size"]["angle"], "internal": p["internal"], "hand": p["hand"], "contact": p["fit"].contact,
                 "low": p["low"], "high": p["high"], "moves": list(p["moves"]), "cuts": p["cuts"], "room": p["fit"].room, "depth": p["fit"].depth}
                for p in made]


def _mill(place, job, op, g, tool, b, log, material):
    fit, size, (x, y) = place["fit"], place["size"], place["c"]
    p, internal, hand = size["pitch"], place["internal"], place["hand"]
    first, last = _heights(place, job, op, g, tool, log)
    lowest = first - fit.first - _dip(place)
    # what is above the reach of the neck
    if internal:
        above = _surfaces(g, place["c"], 0.0, fit.centre + max(fit.shank, fit.r)) if fit.shank > fit.neck else -math.inf
        above = max(above, place["wall"][1])
    else:
        above = max(_surfaces(g, place["c"], max(0.0, fit.centre - max(fit.shank, fit.r)),
                              math.hypot(*_beside(place)) + max(fit.shank, fit.r)), place["high"])
    if above - lowest > fit.reach + 1e-6:
        raise CamError(f"{size['label']}, {place['spot']}: the tool goes {above - lowest:.1f} mm deep, its neck reaches only "
                       f"{fit.reach:g} mm. Choose a longer one, or enter a shorter Length.")
    cuts = passes_of(op, fit.depth, material)
    sign = 1.0 if internal else -1.0
    contacts = [0.5 * place["d"] + sign * fit.depth * math.sqrt((n + 1) / cuts) for n in range(cuts)]
    if op.get("spring", False):
        contacts.append(contacts[-1])
    place["cuts"] = cuts
    if not internal:
        around = g.region_above(lowest + 0.05).minus(Region.from_circles([(x, y, 0.5 * place["d"] + 0.03)]))
        outer = Region.from_circles([(x, y, contacts[0] + 2.0 * fit.r)])
        if not around.meet(outer).without_slivers(0.02).empty:
            raise CamError(f"{size['label']}, {place['spot']}: the part stands too close beside it for this tool.")
    # climb milling: the tool goes counter-clockwise inside, clockwise outside
    ccw = internal == (op.get("direction", "climb") == "climb")
    turn, rise = (1.0 if ccw else -1.0), p / math.tau * hand      # height per angle, counter-clockwise
    up = turn * rise > 0
    # the heights of the lowest tooth where a run of the helix begins, and its turns
    if fit.rows < 2:
        runs = [(first if up else last, (last - first) / p)]
    else:
        whole, step = 1.0 + 1.0 / 24.0, fit.rows * p
        count = max(1, int(math.ceil((last - first) / step - 1e-6)))
        starts = [first + n * step for n in range(count)]
        if not place["open"]:                      # the highest tooth must not go above the thread
            most = last - (fit.rows - 1) * p - p
            if most < first - 1e-6:
                raise CamError(f"The {fit.rows} teeth of the tool are higher than the thread of the {place['spot']}: take a tool with a "
                               "single tooth.")
            starts[-1] = min(starts[-1], first + p * math.floor((most - first) / p + 1e-6))
        runs = [(z if up else z + p * whole, whole) for z in (starts if up else starts[::-1])]
    begin = 0.0
    if not internal:
        begin, runs = _free_side(place, g, lowest, contacts, turn, [(*item, up) for item in runs])
        runs = [item[:2] for item in runs]
    quarter = math.pi / 2.0
    for contact in contacts:
        centre = contact - sign * fit.r
        for z, turns in runs:
            b.check()
            z = z - fit.first
            angle = turn * turns * math.tau
            if internal:
                # half a circle from the middle of the hole: seen from there it turns by a quarter
                half = 0.5 * centre
                middle = (x + half * math.cos(begin), y + half * math.sin(begin))
                enter = paths._arc(middle, half, begin - turn * math.pi, turn * math.pi)
                away = begin + angle
                back = (x + half * math.cos(away), y + half * math.sin(away))
                leave = paths._arc(back, half, away, turn * math.pi)
                share = quarter
            else:
                # a quarter circle from outside; every pass comes down at the same distance from the boss
                side = _beside(place)[0] - centre
                share = math.atan2(side, centre + side)
                middle = (x + (centre + side) * math.cos(begin), y + (centre + side) * math.sin(begin))
                enter = paths._arc(middle, side, begin + math.pi + turn * quarter, -turn * quarter)
                away = begin + angle
                back = (x + (centre + side) * math.cos(away), y + (centre + side) * math.sin(away))
                leave = paths._arc(back, side, away + math.pi, -turn * quarter)
            z0, z1 = z - turn * rise * share, z + rise * angle
            z2 = z1 + turn * rise * share
            _come(b, enter["a"], z0, internal)
            b.follow([enter], z0, z, "lead")
            b.follow([paths._arc((x, y), centre, begin, angle)], z, z1, "cut")
            b.follow([leave], z1, z2, "lead")
            if not internal:
                b.lift()
    b.lift()


def _come(b, spot, z, internal):
    """To the start of a run: straight down from above, or inside the hole up or down in its middle"""
    if b.pos is None or not internal or math.dist(b.pos[:2], spot) > 1e-4 or b.pos[2] > b.retract - 1e-6:
        b.go(*spot)
        b.line(spot[0], spot[1], z, "plunge")
    elif z > b.pos[2] + 1e-6:
        b.moves.append(("rapid", *b._to(spot[0], spot[1], z)))
    else:
        b.line(spot[0], spot[1], z, "plunge")


def _beside(place):
    """(radius, largest side) of the places beside a boss where the tool comes down: they are at (radius, ± side)"""
    fit = place["fit"]
    return 0.5 * place["d"] + fit.r + BOSS_GAP, fit.depth + BOSS_GAP


def _free_side(place, g, lowest, contacts, turn, runs):
    """(direction in which the part leaves room to come to a boss from outside, the runs). The tool leaves it in another
    direction when it does not make whole turns; both are looked at, with the first cut and the last."""
    fit, (x, y), p = place["fit"], place["c"], place["size"]["pitch"]
    around = g.region_above(lowest + 0.05).minus(Region.from_circles([(x, y, 0.5 * place["d"] + 0.03)]))
    whole = [(z if runs[0][2] else z + p * (math.ceil(turns - 1e-9) - turns), math.ceil(turns - 1e-9), up) for z, turns, up in runs]
    radius = _beside(place)[0]
    def spots(at, way):
        """a quarter circle beside the boss at the angle at; way: on which side of it"""
        out = []
        for contact in {contacts[0], contacts[-1]}:
            side = radius - contact - fit.r
            for t in np.linspace(0.0, 1.0, 7):
                a = at + math.pi + way * t * math.pi / 2.0
                out.append((x + radius * math.cos(at) + side * math.cos(a), y + radius * math.sin(at) + side * math.sin(a), fit.r))
        return out
    for some in (runs, whole) if place["open"] else (runs,):
        ends = {round(turn * turns * math.tau % math.tau, 6) for _z, turns, _up in some}
        for n in range(24):
            angle = math.tau * n / 24
            all_ = spots(angle, turn) + [spot for end in ends for spot in spots(angle + end, -turn)]
            if around.empty or around.meet(Region.union([Region.from_circles([spot]) for spot in all_])).without_slivers(0.02).empty:
                return angle, some
    raise CamError(f"{place['size']['label']}, {place['spot']}: there is no room beside it for the tool to come down.")


# ── checks ────────────────────────────────────────────────────────────────────
def seen(path):
    """The toolpath as the height map and the test against the part have to see it: with a flat tool so thin that it goes just
    along the crest of the thread, and with the neck for flutes. Any other toolpath is itself."""
    if path.get("kind") != "thread" or not path.get("thread") or (path.get("tool") or {}).get("kind") != "thread":
        return path
    tool, radius = path["tool"], 0.5 * _value(path["tool"], "diameter")
    thin = min((_crest(t) - t["contact"]) if t["internal"] else (t["contact"] - _crest(t)) for t in path["thread"])
    return dict(path, tool=dict(tool, kind="flat", diameter=2.0 * max(radius + thin - 0.03, 0.2 * radius),
                                flute_length=_value(tool, "reach"), centre_cutting=False))


def _crest(t):
    """Radius of the crest of a thread: what stays of the hole or the boss"""
    if not t["internal"]:
        return 0.5 * t["d"]
    return min(0.5 * t["d"], 0.5 * t["major"] - depth_of(t))


def _samples(path):
    """(index of the move, points) along the moves, close enough for a hundredth of a millimetre"""
    m = gcode._Moves(path)
    kind, own, a, b = m.pieces(0.002)
    long = np.sqrt(((b - a) ** 2).sum(1))
    count = np.maximum(np.ceil(long / 0.25), 1).astype(np.int64)
    piece, part = gcode._spread(count)
    points = a[piece] + (b[piece] - a[piece]) * ((part + 1) / count[piece])[:, None]
    return m.index[own[piece]], points


def _owners(given, index, points):
    """(number of the thread each point belongs to, -1 for none, distance of each point from the axes of all threads)"""
    away = np.array([np.hypot(points[:, 0] - t["c"][0], points[:, 1] - t["c"][1]) for t in given])
    owner = np.full(len(points), -1)
    for n, t in enumerate(given):
        first, behind = t.get("moves") or (0, 0)
        owner[(index >= first) & (index < behind)] = n
    return owner, away


def problems(path, job, geometry):
    """What is wrong with a thread, from the moves alone and the part as it is: the teeth in anything but the groove, passes in
    another groove, neck or shank at the wall, the floor of the hole."""
    op, name = path.get("op"), path.get("name") or "Thread"
    given, tool = path.get("thread") or (), path["tool"]
    out = []
    def wrong(code, text, k=None, severity="error"):
        if not any(p["code"] == code for p in out):
            out.append(gcode._problem(severity, code, f"{name}: {text}", op, None if k is None else int(index[k]),
                                      None if k is None else tuple(points[k])))
    index, points = _samples(path)
    if not given or tool.get("kind") != "thread":
        wrong("gouge", "the toolpath does not tell which thread it cuts")
        return out
    r, teeth, neck = 0.5 * _value(tool, "diameter"), _value(tool, "flute_length"), 0.5 * _value(tool, "neck")
    shank, reach = 0.5 * _value(tool, "shank"), _value(tool, "reach")
    below = points[:, 2] < float(geometry.high[2]) + 0.5 * max(t["pitch"] for t in given) - 1e-6
    owner, away = _owners(given, index, points)
    cuts_there = np.array([m[-1] == "cut" for m in path["moves"]])[index]
    settings = next((o for o in job.get("operations") or () if o.get("uid") == op), {})
    for n, t in enumerate(given):
        use = np.flatnonzero(below & (owner == n))
        if not len(use):
            wrong("empty", f"cuts no thread at x {t['c'][0]:.1f} y {t['c'][1]:.1f}")
            continue
        internal, p, c = bool(t["internal"]), t["pitch"], t["c"]
        spot = f"the {'hole' if internal else 'boss'} at x {c[0]:.1f} y {c[1]:.1f}"
        # the hole or boss of the part, not what the toolpath says of it
        if internal:
            real = min((dict(h, d=s[0], **dict(zip(("bottom", "top"), span(h, s[0], t["major"])))) for h in geometry.holes() if math.dist(h["c"], c) < 0.05
                        for s in h["steps"]), key=lambda h: abs(h["d"] - t["d"]), default=None)
        else:
            real = min((h for h in bosses(geometry) if math.dist(h["c"], c) < 0.05), key=lambda h: abs(h["d"] - t["d"]), default=None)
        if real is None or abs(real["d"] - t["d"]) > 0.05:
            wrong("gouge", f"the part has nothing to cut a thread on at x {c[0]:.1f} y {c[1]:.1f}", use[0])
            continue
        size = _size(t["label"], t["major"], p, "G" if t["angle"] == 55.0 else "ISO")
        try:
            allowance = settings.get("allowance")
            fit = _Fit(tool, size, internal, real["d"], None if allowance is None else _value(settings, "allowance"))
        except CamError as ex:
            wrong("tool", str(ex), use[0])
            continue
        wall, sign = 0.5 * real["d"], 1.0 if internal else -1.0
        out_of, z = away[n][use], points[use, 2]
        tip = out_of + r if internal else out_of - r              # where the teeth reach
        deep = sign * (tip - fit.contact)
        at = lambda mask: use[np.flatnonzero(mask)[0]]
        in_part = z < real["top"] - 1e-6
        if (deep > 0.012).any():
            k = int(np.argmax(deep))
            wrong("gouge", f"cuts {deep[k]:.2f} mm deeper than {t['label']} at {spot}", use[k])
        floor = -math.inf
        if internal:                               # what is seen of the part inside of the crest
            floor = _surfaces(geometry, c, 0.0, 0.9 * wall)
        if (z < floor - 1e-3).any():
            wrong("gouge", f"goes into the floor of {spot}", at(z < floor - 1e-3))
        necked = (z + teeth < real["top"] - 1e-6) & (sign * ((out_of + neck if internal else out_of - neck) - wall) > -0.01)
        if necked.any():
            wrong("gouge", f"the neck of the tool rubs on {spot}", at(necked))
        wide = max(shank, neck)
        stuck = (z + reach < real["top"] - 1e-3) & (sign * ((out_of + wide if internal else out_of - wide) - wall) > -0.01)
        if stuck.any():
            wrong("flute_length", f"the shank of the tool hits the part at {spot}: its neck is only {reach:g} mm long", at(stuck))
        cutting = sign * (tip - wall) > 0.01
        first = _first_tooth(tool)                 # (the teeth have to meet the wall, not the air of a counterbore)
        high = first + (rows(tool) - 1) * p
        if not (cutting & (z + first < real["top"] - 0.4 * p) & (z + high > real["bottom"] + 0.4 * p)).any():
            wrong("empty", f"cuts no thread at {spot}", use[0])
        # the whole tool above and beside the thread, against everything else of the part
        lowest = float(z.min())
        beside = np.unique(np.round(points[use][~cuts_there[use]][:, :2], 2), axis=0)      # every place it comes down or leaves at
        around = float(out_of[cuts_there[use]].max(initial=0.0))
        own = Region.from_circles([(c[0], c[1], (max(fit.contact, wall) if internal else wall) + 0.03)])
        level = real["top"] + 0.02 if internal else lowest + 0.02
        if internal and not cutting[z + teeth > level].any():
            level = math.inf                                      # (it does not cut above the hole)
        rest = Region.from_circles([]) if math.isinf(level) else geometry.region_above(level)
        rest = rest if internal else rest.minus(own)
        if not rest.empty:
            tools = Region.from_circles([(c[0], c[1], fit.contact - 0.02)]) if internal else Region.union(
                [Region.from_circles([(c[0], c[1], around + r - 0.02)])] +
                [Region.from_circles([(q[0], q[1], r - 0.02)]) for q in beside])
            hit = rest.meet(tools).without_slivers(0.02)
            if not hit.empty:
                wrong("gouge", f"the teeth touch the part beside {spot}", use[0])
        # all passes in one groove: the height goes with the angle
        if cutting.any():
            q = points[use][cutting]
            phase = (q[:, 2] - t["hand"] * p * np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]) / math.tau) / p * math.tau
            mean = math.atan2(np.sin(phase).mean(), np.cos(phase).mean())
            off = np.abs((phase - mean + math.pi) % math.tau - math.pi) * p / math.tau
            if off.max() > 0.03 + 0.02 * p:
                wrong("gouge", f"leaves its groove by {off.max():.2f} mm at {spot}", at(cutting))
    lost = below & (owner < 0)
    if lost.any():
        wrong("gouge", "goes down beside the threads", int(np.flatnonzero(lost)[0]))
    return out


def drilled(path, x, y, heights, table):
    """Is the hole there, and the room around a boss, when the thread is cut? heights: the stock before it at the cells x, y;
    they end at the table"""
    out, name, op = [], path.get("name") or "Thread", path.get("op")
    given, tool = path.get("thread") or (), path["tool"]
    index, points = _samples(path)
    owner, away = _owners(given, index, points)
    cuts_there = np.array([m[-1] == "cut" for m in path["moves"]])[index]
    low = points[:, 2] < float(heights.max()) - 1e-6              # (not the ways from one to the next)
    r, shank, reach = 0.5 * _value(tool, "diameter"), 0.5 * _value(tool, "shank"), _value(tool, "reach")
    cell = x[1] - x[0] if len(x) > 1 else 0.1
    solid, narrow, tall = [], [], []
    for n, t in enumerate(given):
        use = (owner == n) & low
        if not use.any():
            continue
        lowest, far, c = float(points[use, 2].min()), float(away[n][use & cuts_there].max(initial=0.0)), t["c"]
        places = np.zeros((0, 3))
        if not t["internal"]:                      # beside a boss: every place it comes down or leaves at, with the lowest height
            some = points[use & ~cuts_there]
            keys, number = np.unique(np.round(some[:, :2], 1), axis=0, return_inverse=True)
            deep = np.full(len(keys), math.inf)
            np.minimum.at(deep, number.ravel(), some[:, 2])
            places = np.c_[keys, deep]
        around = max(far, float(np.hypot(places[:, 0] - c[0], places[:, 1] - c[1]).max(initial=0.0))) + max(r, shank) + cell
        around = max(around, 0.5 * t["d"])
        i0, i1 = np.searchsorted(y, (c[1] - around, c[1] + around))
        j0, j1 = np.searchsorted(x, (c[0] - around, c[0] + around))
        if i1 <= i0 or j1 <= j0:
            continue
        gx, gy = x[None, j0:j1], y[i0:i1, None]
        from_axis = np.hypot(gx - c[0], gy - c[1])
        stock = heights[i0:i1, j0:j1]
        def meets(radius, up, ring):
            """height of the stock above the part of the tool that is as thick as this, and begins so far above its end"""
            most = float(np.where(ring, stock - max(lowest + up, table), 0.0).max())
            for px, py, pz in places:              # (only the cells round the place)
                a0, a1 = np.searchsorted(y[i0:i1], (py - radius, py + radius))
                b0, b1 = np.searchsorted(x[j0:j1], (px - radius, px + radius))
                if a1 <= a0 or b1 <= b0:
                    continue
                here = np.hypot(gx[:, b0:b1] - px, gy[a0:a1] - py) < radius - 0.75 * cell - 0.05
                here &= from_axis[a0:a1, b0:b1] > 0.5 * t["d"] + 0.75 * cell + 0.02
                most = max(most, float(np.where(here, stock[a0:a1, b0:b1] - max(pz + up, table), 0.0).max()))
            return most
        ring = from_axis < max(_crest(t) - 0.75 * cell - 0.02, 0.3 * _crest(t)) if t["internal"] else \
            (from_axis > 0.5 * t["d"] + 0.75 * cell + 0.02) & (from_axis < far + r - 0.75 * cell)
        deep = meets(r, 0.0, ring)
        if deep > 0.02:
            (solid if t["internal"] else narrow).append((deep, t, around - cell - max(r, shank) + r - 0.5 * t["d"]))
        closest = float(away[n][use & cuts_there].min(initial=math.inf)) if not t["internal"] else 0.0
        ring = from_axis < far + shank if t["internal"] else (from_axis < far + shank) & (from_axis > closest - shank)
        high = meets(shank, reach, ring) if shank > 0.5 * _value(tool, "neck") else 0.0
        if high > 0.02:
            tall.append((high + reach, t, 0.0))
    def add(items, code, text):
        if items:
            deep, t, wide = max(items, key=lambda item: item[0])
            out.append(gcode._problem("error", code, f"{name}: " + text(len(items), deep, t, wide), op, None, (*t["c"], t["high"])))
    many = lambda n, word: f"{n} {word}{'s' if n > 1 else ''}"
    add(solid, "undrilled", lambda n, deep, t, wide: f"{many(n, 'hole')} {'are' if n > 1 else 'is'} not drilled deep enough before the thread is "
        f"cut: {deep:.1f} mm of material are still in the way at x {t['c'][0]:.1f} y {t['c'][1]:.1f}. Put a Drill operation of about "
        f"{core_drill(_size('', t['major'], t['pitch'], 'G' if t['angle'] == 55.0 else 'ISO')):g} mm before it")
    add(narrow, "undrilled", lambda n, deep, t, wide: f"around {many(n, 'boss') if n == 1 else f'{n} bosses'} there is still material where the tool "
        f"goes ({deep:.1f} mm high at x {t['c'][0]:.1f} y {t['c'][1]:.1f}). Clear it first with a Profile or a Pocket, "
        f"{wide + 0.3:.1f} mm wide or more")
    add(tall, "flute_length", lambda n, deep, t, wide: f"the shank of the tool hits material at x {t['c'][0]:.1f} y {t['c'][1]:.1f}: it goes "
        f"{deep:.1f} mm deep and its neck is {reach:g} mm long. Take off what stands above the part with a Face operation first, or "
        "choose a longer tool")
    return out
