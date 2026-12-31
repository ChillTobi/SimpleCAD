"""
SimpleCAD CAM: clamps and screws that hold the stock on the table, and the check that no tool hits one.

A clamp (an entry of job["setup"]["clamps"]) is everything from the table up to its top:
    {"uid", "name", "shape": "box" | "round", "x", "y", "width", "depth", "height", "enabled"}
Its place counts from the left front corner of the stock, so it stays there when the work zero moves: x, y are the left and
the front edge of a box, or the middle of a round one, whose diameter is "width". height is that of its top above the top
of the raw stock, negative for one that is lower.

check() goes along every move of the toolpaths, those between two operations included: the tool, and above its stick-out
the holder, must pass beside a clamp or over it. A laser has a head of unknown shape that never goes up.
Clamps that are not entered are not known to anybody: the texts of the window and of the setup sheet say so.

Units: mm. It needs numpy and the G-code module, no Qt.
"""
import math

import numpy as np

import simplecad_cam_gcode as gcode

SHAPES = ("box", "round")
LIMITS = {"x": (-10000.0, 10000.0), "y": (-10000.0, 10000.0), "width": (1.0, 2000.0), "depth": (1.0, 2000.0),
          "height": (-1000.0, 500.0)}
NEAR = 2.0                       # mm: a tool that passes nearer than this is a warning
OVER = 1.0                       # mm: so is one that passes less than this above a clamp
HEAD_RADIUS = 25.0               # around the beam of a laser: about a common diode module
CHORD = 0.02                     # arcs are looked at as lines that are off by this much at most
STEP = 0.5                       # mm: slanted moves are looked at in steps of this height


def known(job):
    """the clamps that count"""
    return [clamp for clamp in (job.get("setup") or {}).get("clamps") or () if clamp.get("enabled", True)]


def new_clamp(job, size, shape="box"):
    """A clamp at the next side of a stock of this size (X, Y, Z), 8 mm on it; the first one is at the left. Or a screw in
    the next corner. Without a uid."""
    clamps = job["setup"]["clamps"]
    names = {clamp["name"] for clamp in clamps}
    word = "Clamp" if shape == "box" else "Screw"
    name = next(f"{word} {n}" for n in range(1, len(names) + 2) if f"{word} {n}" not in names)
    place = sum(clamp["shape"] == shape for clamp in clamps) % 4
    sx, sy = float(size[0]), float(size[1])
    if shape == "round":
        x, y = ((5.0, 5.0), (sx - 5.0, sy - 5.0), (sx - 5.0, 5.0), (5.0, sy - 5.0))[place]
        width, depth, height = 8.0, 8.0, 5.0
    else:
        width, depth, height = (60.0, 25.0, 15.0) if place < 2 else (25.0, 60.0, 15.0)
        x = (8.0 - width, sx - 8.0, (sx - width)/2, (sx - width)/2)[place]
        y = ((sy - depth)/2, (sy - depth)/2, 8.0 - depth, sy - 8.0)[place]
    return {"name": name, "shape": shape, "x": round(x, 2), "y": round(y, 2), "width": width, "depth": depth,
            "height": height, "enabled": True}


def read(data):
    """(clamps, how many could not be read) of saved data; a clamp must not get lost or smaller without a word"""
    out, lost = [], 0
    for item in data if isinstance(data, (list, tuple)) else [None]*(data is not None):
        try:
            clamp = {key: float(item[key]) for key in LIMITS}
            if item["shape"] not in SHAPES or not all(low <= clamp[key] <= high for key, (low, high) in LIMITS.items()):
                raise ValueError("not a clamp")
            clamp.update(name=str(item.get("name") or "Clamp"), shape=item["shape"], enabled=item.get("enabled", True) is not False)
            if item.get("uid"):
                clamp["uid"] = str(item["uid"])
            out.append(clamp)
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            lost += 1
    return out, lost


def set_shape(clamp, shape):
    """The other shape about the same middle"""
    if shape == clamp["shape"]:
        return
    if shape == "round":
        clamp["x"], clamp["y"] = clamp["x"] + clamp["width"]/2, clamp["y"] + clamp["depth"]/2
        clamp["width"] = clamp["depth"] = max(clamp["width"], clamp["depth"])
    else:
        clamp["depth"] = clamp["width"]
        clamp["x"], clamp["y"] = clamp["x"] - clamp["width"]/2, clamp["y"] - clamp["width"]/2
    clamp["shape"] = shape


def solid(clamp, low, high):
    """(low, high) of the box around a clamp in setup coordinates; low, high: the stock. It stands on the table."""
    x, y = float(low[0]) + clamp["x"], float(low[1]) + clamp["y"]
    top = float(high[2]) + clamp["height"]
    size = clamp["width"], clamp["width"] if clamp["shape"] == "round" else clamp["depth"]
    if clamp["shape"] == "round":
        x, y = x - size[0]/2, y - size[1]/2
    return np.array([x, y, min(float(low[2]), top - 1.0)]), np.array([x + size[0], y + size[1], top])


def outline(clamp, low, high, count=32):
    """its corners from above, counterclockwise (n, 2)"""
    a, b = solid(clamp, low, high)
    if clamp["shape"] == "round":
        angles = np.linspace(0.0, 2*math.pi, count, endpoint=False)
        return (a[:2] + b[:2])/2 + (b[0] - a[0])/2*np.column_stack((np.cos(angles), np.sin(angles)))
    return np.array([a[:2], (b[0], a[1]), b[:2], (a[0], b[1])])


def places(job):
    """One line for each clamp, for the person at the machine"""
    out = []
    for clamp in known(job):
        x, y = clamp["x"], clamp["y"]
        if clamp["shape"] == "round":
            where = f"middle at X {x:g}, Y {y:g}, Ø {clamp['width']:g}"
        else:
            where = f"X {x:g} to {x + clamp['width']:g}, Y {y:g} to {y + clamp['depth']:g}"
        height = clamp["height"]
        out.append(f"{clamp['name']}: {where}, top {abs(height):g} mm {'above' if height >= 0 else 'below'} that of the stock")
    return out


def highest(job):
    """mm the highest clamp stands above the top of the stock, None without clamps"""
    return max((clamp["height"] for clamp in known(job)), default=None)


def needed_clearance(job):
    """The clearance height that clears all clamps when the one of the job does not, else None"""
    top = highest(job)
    setup = job["setup"]
    if top is None or top + OVER <= max(setup["clearance"], setup["retract"]) + 1e-9:
        return None
    return float(math.ceil(top + 2.0))


# ── the check ─────────────────────────────────────────────────────────────────
def _distance(clamp, box, a, b):
    """mm from the lines a - b (n, 2) to the clamp seen from above, 0 where they cross it"""
    low, high = box[0][:2], box[1][:2]
    d = b - a
    square = np.maximum((d*d).sum(1), 1e-18)

    def to_point(p):
        t = np.clip(((p - a)*d).sum(1)/square, 0.0, 1.0)
        return np.hypot(*(a + d*t[:, None] - p).T)
    if clamp["shape"] == "round":
        return np.maximum(to_point((low + high)/2) - (high[0] - low[0])/2, 0.0)
    corners = [np.array(p) for p in ((low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1]))]
    out = np.minimum.reduce([to_point(p) for p in corners])
    for p in (a, b):                               # from an end of the line to the box
        out = np.minimum(out, np.hypot(*np.maximum(np.maximum(low - p, p - high), 0.0).T))
    enter, leave = np.zeros(len(a)), np.ones(len(a))
    for k in range(2):                             # does the line go through it?
        level = np.abs(d[:, k]) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (low[k] - a[:, k])/d[:, k], (high[k] - a[:, k])/d[:, k]
        inside = (a[:, k] >= low[k]) & (a[:, k] <= high[k])
        enter = np.maximum(enter, np.where(level, np.where(inside, 0.0, 2.0), np.minimum(t0, t1)))
        leave = np.minimum(leave, np.where(level, np.where(inside, 1.0, -1.0), np.maximum(t0, t1)))
    return np.where(enter <= leave, 0.0, out)


def _steps(kind, own, a, b):
    """slanted pieces cut into steps, so that the lowest end of each tells how deep the tool is there"""
    drop = np.abs(b[:, 2] - a[:, 2])
    flat = np.hypot(*(b[:, :2] - a[:, :2]).T) < 1e-9
    count = np.where(flat, 1, np.minimum(np.maximum(np.ceil(drop/STEP), 1), 400)).astype(np.int64)
    if (count == 1).all():
        return kind, own, a, b
    which = np.repeat(np.arange(len(a)), count)
    part = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    d = (b - a)[which]
    return kind[which], own[which], a[which] + d*(part/count[which])[:, None], a[which] + d*((part + 1)/count[which])[:, None]


def _end(path):
    ends = [move[1:4] for move in path["moves"] if move[0] != "dwell"]
    return np.array(ends[-1] if ends else path["start"], float)


def _change_place(job, before, path, clearance, origin):
    """(from, to) of the way to the place of the tool change, which the tool of the operation before makes; None without one"""
    output = job.get("output") or {}
    if before is None or not output.get("tool_change") or output.get("split") != "pause" or \
            gcode._same_tool(before["tool"], path["tool"]):
        return None
    end, (x, y) = _end(before), (float(c) + o for c, o in zip(output["tool_change"][:2], origin))
    height = max(clearance, end[2])
    return np.array([end[0], end[1], height]), np.array([x, y, height])


def check(job, toolpaths, geometry, between=True):
    """The problems the clamps make, in the form of gcode.check, with the uid of the "clamp". between: the ways between the
    operations are made here (a file of another program has them in its moves)."""
    clamps = known(job)
    given = [path for path in gcode._active(job, toolpaths) if path.get("moves")]
    if not clamps or not given:
        return []
    low, high = np.asarray(geometry.stock_low, float), np.asarray(geometry.stock_high, float)
    clearance, retract = gcode._heights(job, high[2])
    boxes = [solid(clamp, low, high) for clamp in clamps]
    origin = gcode.stock_origin(job, low, high)
    beams = [gcode._laser(path) for path in given]
    out, burnt = [], None
    for number, path in enumerate(given):
        moves = gcode._Moves(path)
        kind, own, a, b = moves.pieces(CHORD)
        if beams[number] is not None:
            out += _check_laser(path, burnt, clamps, boxes, high[2], moves, own, a, b)
            burnt = path
            continue
        aloft = np.isin(moves.index[own], path.get("aloft") or ())      # (at the top of the machine, over everything)
        kind, own, a, b = _steps(kind[~aloft], own[~aloft], a[~aloft], b[~aloft])
        change = None
        if between:                                # the tool of this operation comes over from where the machine stands
            start = np.array(path["start"], float)
            over, ways = np.array([start[0], start[1], max(clearance, start[2])]), []
            if number and beams[number - 1] is None:         # (up from there: over where the tool before has just been)
                change = _change_place(job, given[number - 1], path, clearance, origin)
                stand = change[1] if change else _end(given[number - 1])
                ways.append((np.array([stand[0], stand[1], max(clearance, stand[2])]), over))
            elif number:                                     # the spindle stands beside the end of the beam
                x, y = _end(given[number - 1])[:2] - beams[number - 1].offset_of(job.get("machine"))
                ways.append((np.array([x, y, over[2]]), over))
            ways.append((over, start))                       # (own -1: on the way to the operation)
            a, b = np.vstack([[way[0] for way in ways], a]), np.vstack([[way[1] for way in ways], b])
            kind = np.concatenate((np.full(len(ways), gcode.RAPID), kind))
            own = np.concatenate((np.full(len(ways), -1), own))
        for clamp, box in zip(clamps, boxes):
            if change:
                out += _meets(given[number - 1], clamp, box, None, np.array([gcode.RAPID]), np.array([-1]), change[0][None], change[1][None],
                              high[2], retract, between, "on the way to the tool change")
            out += _meets(path, clamp, box, moves, kind, own, a, b, high[2], retract, between)
    for clamp in clamps if between else ():         # nobody knows where the machine stands before the first move
        if None in beams and high[2] + clamp["height"] > clearance - OVER:
            out.append(_problem(clamp, "warning", f"{clamp['name']} is {clamp['height']:g} mm higher than the stock, the ways to and between the "
                                f"operations run only {clearance - high[2]:g} mm above it: also the way from where the machine stands to the first "
                                f"cut can hit it. Set Clearance to {math.ceil(clamp['height'] + 2.0):g} mm"))
        if any(beam is not None for beam in beams) and clamp["height"] > 1e-6:
            out.append(_problem(clamp, "warning", f"{clamp['name']} is {clamp['height']:g} mm higher than the stock, and the laser head never goes "
                                "up: also the way from where it stands to the first cut can hit it. Start it from a place with a free way"))
    return out


def _problem(clamp, severity, text, op=None, move=None, point=None):
    return dict(gcode._problem(severity, "clamp", text, op, move, point), clamp=clamp.get("uid"))


def _nearest(clamp, box, a, b):
    """The point of the line a - b that is nearest to the clamp, the first one where it crosses it"""
    points = a + (b - a)*np.linspace(0.0, 1.0, 65)[:, None]
    return points[int(np.argmin(_distance(clamp, box, points[:, :2], points[:, :2])))]


def _meets(path, clamp, box, moves, kind, own, a, b, top, retract, between, way_name="on the way to this operation"):
    """own: numbers in moves, -1 for a way that is not in the toolpath. between: see check"""
    tool, op = path["tool"], path.get("op")
    size, stick = gcode._float(tool.get("diameter"))/2, gcode._float(tool.get("length"))
    holder = max(gcode.HOLDER_RADIUS, size)
    under = box[1][2] - np.minimum(a[:, 2], b[:, 2])          # how far the clamp reaches up beside the tool
    reach = holder + NEAR
    close = (under > -OVER) & (np.maximum(a[:, :2], b[:, :2]) > box[0][:2] - reach).all(1) & \
        (np.minimum(a[:, :2], b[:, :2]) < box[1][:2] + reach).all(1)
    if not close.any():
        return []
    kind, own, a, b, under = kind[close], own[close], a[close], b[close], under[close]
    if tool.get("kind") == "vbit":
        wide = gcode._wide(tool, np.maximum(under, 0.0))
    else:
        wide = np.full(len(under), size)
        if tool.get("kind") == "thread":           # (the shank can be thicker than the teeth)
            wide = np.where(under > gcode._float(tool.get("reach")), np.maximum(wide, gcode._float(tool.get("shank"))/2), wide)
    held = (stick > 0) & (under > stick)
    wide = np.where(held, holder, wide)
    gap = _distance(clamp, box, a[:, :2], b[:, :2]) - wide
    hit = (gap < CHORD) & (under > 1e-6)
    place = lambda p: f"near x {p[0]:.2f} y {p[1]:.2f}"
    spot = lambda k: _nearest(clamp, box, a[k], b[k])
    if hit.any():
        first = int(np.argmax(hit))
        p, way, rapid = spot(first), own[first] < 0, kind[first] == gcode.RAPID
        what = "the holder of the tool hits" if held[first] else "the tool hits"
        when = way_name if way else "in a rapid move" if rapid else "while it cuts"
        deep = float(under[first]) - (stick if held[first] else 0.0)
        level = np.hypot(*(b[first] - a[first])[:2]) > 1e-6
        if not between:                            # (nothing of a file can be set here)
            advice = "Move the clamp, or change it in the program the file comes from"
        elif way and level:
            advice = f"Set Clearance to more than {box[1][2] - top:g} mm, or take a lower clamp"
        elif rapid and not way and level and min(a[first][2], b[first][2]) >= retract - 1e-6:
            advice = f"Set Retract to more than {box[1][2] - top:g} mm, or move the clamp"
        elif held[first]:
            advice = "Let the tool stick out further, or move the clamp"
        else:
            advice = "Move the clamp"
        count = len(np.unique(own[hit & (own >= 0)]))
        more = f" ({count} moves in all)" if count > 1 else ""
        return [_problem(clamp, "error", f"{what} {clamp['name']} {when}, {deep:.1f} mm below its top, {place(p)}{more}. {advice}",
                         op, _index(path, moves, own[first]), p)]
    out, beside = [], (gap < NEAR) & (under > 1e-6)
    if beside.any():
        k = int(np.argmin(np.where(beside, gap, np.inf)))
        out.append((k, f"{'the holder of the tool' if held[k] else 'the tool'} passes only {max(float(gap[k]), 0.0):.1f} mm beside"))
    away = _distance(clamp, box, a[:, :2], b[:, :2])
    for name, radius, over in (("the tool", size if tool.get("kind") != "vbit" else 0.0, under), ("the holder of the tool", holder, under - stick)):
        above = (over > -OVER) & (over <= 1e-6) & (away < radius + CHORD) & (stick > 0 or name == "the tool")
        if above.any():
            k = int(np.argmax(np.where(above, over, -np.inf)))
            out.append((k, f"{name} passes only {abs(float(over[k])):.1f} mm above"))
    return [_problem(clamp, "warning", f"{text} {clamp['name']}, {place(spot(k))}. Measure where it really stands", op, _index(path, moves, own[k]),
                     spot(k)) for k, text in out]


def _index(path, moves, own):
    """number in path["moves"]; a way that is not in it: the first one, or the last one behind the operation"""
    return moves.index[own] if own >= 0 else 0 if moves is not None else len(path["moves"]) - 1


def _check_laser(path, before, clamps, boxes, top, moves, own, a, b):
    """before: the laser operation before this one; the head goes from its end straight to the start of this one"""
    out, op, half = [], path.get("op"), gcode._float(path["tool"].get("diameter"))/2
    burns = np.array(path["depths"], float)[moves.index[own]] < b[:, 2] - 1e-6
    if before is not None:
        a, b = np.vstack((_end(before), a)), np.vstack((np.array(path["start"], float), b))
        own, burns = np.concatenate(([0], own)), np.concatenate(([False], burns))
    for clamp, box in zip(clamps, boxes):
        gap = _distance(clamp, box, a[:, :2], b[:, :2])
        burnt = burns & (gap < half + CHORD)
        if burnt.any():
            k = int(np.argmax(burnt))
            p = _nearest(clamp, box, a[k], b[k])
            out.append(_problem(clamp, "error", f"the laser burns {clamp['name']}, near x {p[0]:.2f} y {p[1]:.2f}. Move the clamp",
                                op, moves.index[own[k]], p))
        elif box[1][2] > top + 1e-6 and (gap < HEAD_RADIUS).any():
            k = int(np.argmin(gap))
            p = _nearest(clamp, box, a[k], b[k])
            out.append(_problem(
                clamp, "warning", f"the beam passes {f'{gap[k]:.0f} mm beside' if gap[k] > 0 else 'over'} {clamp['name']}, which is "
                f"{box[1][2] - top:g} mm higher than the stock, near x {p[0]:.2f} y {p[1]:.2f}. The laser head never goes up: look whether "
                "it has room there", op, moves.index[own[k]], p))
    return out
