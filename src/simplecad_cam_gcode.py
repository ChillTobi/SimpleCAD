"""
SimpleCAD CAM, part 2 — G-code for GRBL 1.1 and the checks of the program (no widgets; used by
simplecad_cam.py, not an add-on of its own).

  * GrblPost writes the toolpaths of simplecad_cam_paths as a GRBL program, programs() splits them
    into one program per tool (or one with pauses).
  * interpret() runs a program the way GRBL 1.1 does. It is written from the rules of GRBL (modal
    groups, unused words, arc radius check, full circle when an arc ends where it starts) and knows
    nothing of GrblPost, so it finds the faults of the post.
  * simulate() cuts the stock on a height map and watches the rapid moves, plunges, the depth of every
    pass, flute length and stick-out of the tool, and whether the tabs hold the part; check() adds
    the rules of a toolpath, the comparison of the written text with the toolpaths, the travel of the
    machine and an exact test of the tool against the walls.
  * A toolpath may say that the user lets it cut into the solid part, and where ("allowed", see
    paths.generate). It is held to exactly that; for the operations after it the part is what is
    really gone then, not what was allowed to go. A chamfer is held to a strip of its own width along
    an edge of the part, an engraving to its own depth.
  * A V-bit (also chamfer mills and engraving cutters) is a cone with a flat tip: its cut is reckoned
    exactly at every cell, and the exact test looks at it height by height.
  * run_time() estimates the machining time with the acceleration of the machine.

Coordinates: toolpaths, stock and problems are in setup coordinates, G-code in work coordinates
(setup - origin). Units: mm, mm/min, rpm, seconds.

Codes of the problems check() reports
  errors:   nothing, missing, outdated, toolpath, clearance, feed, speed, arc, program, travel, rapid,
            gouge, plunge, sideways, flute_length, stick_out, pass_depth, loose, through (an engraving or
            a chamfer goes through the part), beside, air (an engraving that lies beside the part or above
            its surface) (and the errors of a toolpath's messages)
  warnings: empty, feed_capped, speed_capped, speed_low, spinup, retract, travel_unknown, tool_data,
            plunge, table, origin, tabs (cut by another operation), neighbour (a contour of another
            operation loses its wall), gouge (only for a contour of the part cut "on" the line), through
            (little is left below an engraving), beside, air (some of it), outline (a V-carve does not reach
            the drawn lines, a chamfer gets narrower than asked for), thin (chamfers on both sides of a wall
            make it lower)
"""
import copy, math, re, unicodedata
from collections import defaultdict

import numpy as np

import SimpleCAD as cad  # noqa: F401  (the add-on modules load only with the program itself)

LINE_LENGTH = 70                  # characters of a line, comments included
SPIN_CHORD = 0.001                # chord error of an arc that has to be written as lines
COMPARE_TOL = 0.002               # program against toolpath
GOUGE_TOL = 0.05                  # cut into the part that is still accepted
AT_EDGE = 0.02                    # what is drawn this close to an outline is drawn on it, see _unmeant
OPEN_REACH = 3.0                  # a wedge beside the place where a pocket is open, not a wall
WALL_FAR = 0.31                   # a little more than WALL_SEEN of the paths
RAPID_GAP = 0.05                  # a rapid move stays at least this far above the material
PLUNGE_LIMIT = 0.5                # straight down with a tool that does not cut at its centre
TABLE_LIMIT = 0.5                 # below the stock without a warning
CONE_STEP = 0.25                  # heights at which the cut of a V-bit counts for later operations
STRAIGHT = 0.002                  # runs of tiny moves of a V-bit as straight as this are one
FILM = 0.005                      # what is left of the part beside an allowed cut and thinner than this is rounding
SCRATCH = 0.1                     # a V-carve that stays above this and does not reach its outline is none
EDGE_FILM = 0.02                  # mm beside an edge where a wall that leans a hair under it is no roof
AROUND = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (0.71, 0.71), (-0.71, -0.71), (0.71, -0.71), (-0.71, 0.71)])
INTO_LOWER = 0.25                 # deeper than this into what lies lower than the engraved face: is that meant?
LEFT_BELOW = 0.3                  # so much of the part should stay below a cut of a cone, THROUGH of the paths
SPOTS = 0.25                      # distance of the points at which engravings and chamfers are looked at
HOLDER_RADIUS = 20.0              # collet nut above the tool: must not meet the material
CELLS, MAX_CELLS = 1.5e6, 6e6     # of the height map: usual number / most, for thin tools
JUNCTION = 0.01                   # junction deviation of GRBL ($11)
RAPID, LINE, ARC, DWELL = 0, 1, 2, 3


class Cancelled(Exception):
    """raised when the caller's cancelled() returns True"""


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise Cancelled()


def _float(value, default=0.0):
    """a finite number, or the default"""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _problem(severity, code, text, op=None, move=None, point=None):
    return {"severity": severity, "code": code, "text": text, "op": op,
            "move": None if move is None else int(move),
            "point": None if point is None else tuple(float(c) for c in point)}


# ── job settings ──────────────────────────────────────────────────────────────
def stock_origin(job, low, high):
    """setup coordinates of the work zero, from setup.origin and the stock box low .. high"""
    origin = (job.get("setup") or {}).get("origin") or {}
    point = list(origin.get("point") or (0.0, 0.0, 0.0))
    names = (("x", {"left": 0.0, "centre": 0.5, "right": 1.0}, "left"),
             ("y", {"front": 0.0, "centre": 0.5, "back": 1.0}, "front"),
             ("z", {"bottom": 0.0, "top": 1.0}, "top"))
    out = []
    for axis, (key, places, default) in enumerate(names):
        choice = origin.get(key, default)
        if choice == "point":
            out.append(float(point[axis]))
        else:
            part = places.get(choice, places[default])
            out.append(float(low[axis]) + part*(float(high[axis]) - float(low[axis])))
    return np.array(out)


def _work_offset(job):
    name = str(((job.get("setup") or {}).get("origin") or {}).get("wcs") or "G54").upper()
    return name if name in ("G54", "G55", "G56", "G57", "G58", "G59") else "G54"


def _heights(job, top):
    """(height of the rapid moves between operations, lowest height of those inside an operation)"""
    setup = job.get("setup") or {}
    clearance, retract = _float(setup.get("clearance"), 10.0), _float(setup.get("retract"), 2.0)
    return float(top) + max(clearance, retract), float(top) + retract


def _capped(value, limit):
    """feed or speed as it is written: a whole number, at most what the machine allows"""
    limit = _float(limit)
    value = min(value, limit) if limit > 0 else value
    return max(int(round(value)), 1)


def _same_tool(a, b):
    a, b = a or {}, b or {}
    if a.get("uid") or b.get("uid"):
        return a.get("uid") == b.get("uid")
    return a.get("number") == b.get("number") and a.get("diameter") == b.get("diameter")


def _laser(path):
    """the module for the laser when this is a toolpath (or operation) for it, else None"""
    if path is None or path.get("kind") not in ("lasercut", "laserengrave"):
        return None
    import simplecad_cam_laser                     # (it needs this module itself)
    return simplecad_cam_laser


def _active(job, toolpaths):
    """the toolpaths that are cut, in the order of the operations: those of disabled operations and
    empty places are left out"""
    order = {op.get("uid"): (k, op.get("enabled", True)) for k, op in enumerate(job.get("operations") or [])}
    found = [t for t in toolpaths or [] if t is not None and order.get(t.get("op"), (0, True))[1]]
    return sorted(found, key=lambda t: order.get(t.get("op"), (len(order), True))[0])


# ── toolpaths as arrays ───────────────────────────────────────────────────────
def _feed_of(toolpath, name):
    """mm/min of a feed name of a move ("cut", "ramp", "plunge", "lead"), 0.0 when it is missing"""
    return max(_float((toolpath.get("feeds") or {}).get(name)), 0.0)


class _Moves:
    """moves of a toolpath as arrays (dwells left out, their seconds in .dwells {next move: s}):
    kind, index in toolpath["moves"], start a, end b, centre c, ccw, feed, and of the arcs radius at
    the start r0 and at the end r1, start angle and sweep (radians, always positive)"""

    def __init__(self, toolpath):
        kinds, index, ends, centres, ccws, feeds, self.dwells = [], [], [], [], [], [], defaultdict(float)
        rates = {name: _feed_of(toolpath, name) for name in ("cut", "ramp", "plunge", "lead", *(toolpath.get("feeds") or ()))}
        for k, move in enumerate(toolpath.get("moves") or ()):
            what = move[0]
            if what == "line":
                kinds.append(LINE); ends.append(move[1:4]); feeds.append(rates.get(move[4], 0.0))
                centres.append((0.0, 0.0)); ccws.append(False)
            elif what == "rapid":
                kinds.append(RAPID); ends.append(move[1:4]); feeds.append(0.0)
                centres.append((0.0, 0.0)); ccws.append(False)
            elif what == "arc":
                kinds.append(ARC); ends.append(move[1:4]); feeds.append(rates.get(move[7], 0.0))
                centres.append(move[4:6]); ccws.append(bool(move[6]))
            else:
                self.dwells[len(kinds)] += float(move[1])
                continue
            index.append(k)
        n = len(kinds)
        self.kind = np.array(kinds, dtype=np.int8)
        self.index = np.array(index, dtype=np.int64)
        self.b = np.array(ends, dtype=float).reshape(n, 3)
        self.a = np.vstack((np.array([toolpath["start"]], dtype=float), self.b))[:n]
        self.c = np.array(centres, dtype=float).reshape(n, 2)
        self.ccw = np.array(ccws, dtype=bool)
        self.feed = np.array(feeds, dtype=float)
        self.arcs = np.flatnonzero(self.kind == ARC)
        self.angle, self.sweep, self.r0, self.r1 = (np.zeros(n) for _ in range(4))
        if len(self.arcs):
            k = self.arcs
            p, q = self.a[k, :2] - self.c[k], self.b[k, :2] - self.c[k]
            self.r0[k], self.r1[k] = np.hypot(p[:, 0], p[:, 1]), np.hypot(q[:, 0], q[:, 1])
            self.angle[k] = np.arctan2(p[:, 1], p[:, 0])
            turn = np.arctan2(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0], (p*q).sum(1))
            self.sweep[k] = np.where(self.ccw[k], turn, -turn) % (2*math.pi)
            # an arc that rounding has turned back by a hair is a point, not a full circle
            back = 2*math.pi - self.sweep[k]
            self.sweep[k] = np.where(back*self.r0[k] < 1e-6, 0.0, self.sweep[k])

    def pieces(self, chord):
        """the moves as straight pieces: (kind, position of the move in these arrays, start, end)"""
        n = len(self.kind)
        if not len(self.arcs):
            return self.kind, np.arange(n), self.a, self.b
        count = np.ones(n, dtype=np.int64)
        k = self.arcs
        r = np.maximum(np.maximum(self.r0[k], self.r1[k]), 1e-9)
        step = 2*np.arccos(np.clip(1 - chord/r, 0.0, 1.0))         # at most a quarter turn or so
        count[k] = np.maximum(np.ceil(self.sweep[k]/np.maximum(step, 1e-9)), 1)
        own = np.repeat(np.arange(n), count)
        part = np.arange(len(own)) - np.repeat(np.cumsum(count) - count, count)
        a, b = self.at(own, part/count[own]), self.at(own, (part + 1)/count[own])
        first, last = part == 0, part + 1 == count[own]
        a[first], b[last] = self.a[own[first]], self.b[own[last]]    # joints without rounding
        return self.kind[own], own, a, b

    def at(self, own, t):
        """points at the part t (0 .. 1) of the moves own"""
        out = self.a[own] + (self.b[own] - self.a[own])*t[:, None]
        arc = self.kind[own] == ARC
        if arc.any():
            k, t = own[arc], t[arc]
            angle = self.angle[k] + np.where(self.ccw[k], 1.0, -1.0)*self.sweep[k]*t
            r = self.r0[k] + (self.r1[k] - self.r0[k])*t
            out[arc, 0] = self.c[k, 0] + r*np.cos(angle)
            out[arc, 1] = self.c[k, 1] + r*np.sin(angle)
        return out


def _toolpath_faults(toolpath, retract_z):
    """(problems, usable): rules a toolpath has to keep; not usable = no program can be made of it"""
    op, out = toolpath.get("op"), []
    name = toolpath.get("name") or "Operation"

    def fault(code, text, move=None, point=None):
        if sum(p["code"] == code for p in out) < 3:
            out.append(_problem("error", code, f"{name}: {text}", op, move, point))

    numbers = {"line": 5, "rapid": 4, "arc": 8, "dwell": 2}
    start = toolpath.get("start")
    try:
        good = len(start) == 3 and all(math.isfinite(c) for c in start)
    except TypeError:
        good = False
    if not good:
        fault("toolpath", "the toolpath has no valid start point")
        return out, False
    for k, move in enumerate(toolpath["moves"]):
        try:
            size = numbers.get(move[0])
            good = size == len(move) and all(math.isfinite(c) for c in (move[1:-1] if size in (5, 8) else move[1:]))
        except (TypeError, IndexError, KeyError):
            good = False
        if not good:
            fault("toolpath", f"move {k + 1} is not valid", k)
            return out, False
        if move[0] == "dwell" and not 0 <= move[1] <= 3600:
            fault("toolpath", f"move {k + 1} waits {move[1]:g} s", k)
    tool = toolpath.get("tool") or {}
    if _float(tool.get("diameter")) <= 0:
        fault("toolpath", "the tool has no diameter")
        return out, False
    if _float(toolpath.get("speed")) <= 0:
        fault("speed", "the spindle speed is missing")
    m = _Moves(toolpath)
    if not len(m.kind):
        fault("toolpath", "the toolpath has no moves")
        return out, True
    feed = m.kind != RAPID
    for k in np.flatnonzero(feed & ~(m.feed > 0))[:1]:
        fault("feed", f"the feed rate {toolpath['moves'][m.index[k]][-1]!r} is missing", m.index[k], m.b[k])
    # arcs
    for k in m.arcs:
        if min(m.r0[k], m.r1[k]) < 0.0005:
            fault("arc", "an arc has no radius", m.index[k], m.b[k])
        elif abs(m.r0[k] - m.r1[k]) > 0.01:
            fault("arc", f"an arc misses its end point by {abs(m.r0[k] - m.r1[k]):.3f} mm", m.index[k], m.b[k])
        elif m.sweep[k] > math.pi + 0.02 and (2*math.pi - m.sweep[k])*m.r0[k] > COMPARE_TOL:
            fault("arc", "an arc is longer than half a circle", m.index[k], m.b[k])
        elif m.sweep[k] == 0.0 and m.r0[k] > COMPARE_TOL:
            fault("arc", "an arc ends where it starts", m.index[k], m.b[k])
    # heights: start, end, rapid moves
    flat = np.hypot(*(m.b[:, :2] - m.a[:, :2]).T)
    if m.a[0, 2] < retract_z - 1e-4:
        fault("clearance", "the toolpath starts below the retract height", m.index[0], m.a[0])
    if m.b[-1, 2] < retract_z - 1e-4:
        fault("clearance", "the toolpath ends below the retract height", m.index[-1], m.b[-1])
    for k, text in ((0, "first"), (-1, "last")):
        if flat[k] > 1e-6 or m.kind[k] == ARC:
            fault("clearance", f"the {text} move is not vertical", m.index[k], m.b[k])
    side = (m.kind == RAPID) & (flat > 1e-6)
    for k in np.flatnonzero(side & (np.abs(m.b[:, 2] - m.a[:, 2]) > 1e-6))[:3]:
        fault("clearance", "a rapid move goes down and sideways at the same time", m.index[k], m.b[k])
    for k in np.flatnonzero(side & (np.minimum(m.a[:, 2], m.b[:, 2]) < retract_z - 1e-4))[:3]:
        fault("clearance", "a sideways rapid move is below the retract height", m.index[k], m.b[k])
    return out, True


# ── GRBL post ─────────────────────────────────────────────────────────────────
_SPELLING = {"Ø": "dia ", "ø": "dia ", "⌀": "dia ", "ß": "ss", "×": "x", "°": " deg", "–": "-", "—": "-",
             "ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "µ": "u", "²": "2", "³": "3"}


def _comment(text):
    """( text ) with characters no controller or sender reacts to. GRBL picks ! ? ~ out of the stream
    even inside a comment (feed hold, status, resume), so only harmless ones are kept."""
    text = "".join(_SPELLING.get(c, c) for c in str(text))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9 .,:+\-=/_*#]", " ", text)
    text = " ".join(text.split())
    return "(" + text[:LINE_LENGTH - 2].rstrip() + ")"


def _number(microns):
    """millimetres with up to 3 decimals from whole microns (so there is no -0)"""
    return f"{microns/1000:.3f}".rstrip("0").rstrip(".")


def _tool_text(tool):
    kind = {"flat": "flat end mill", "drill": "drill", "thread": "thread mill"}.get(tool.get("kind"), str(tool.get("kind") or "tool"))
    size, name = f"{_float(tool.get('diameter')):g} mm", str(tool.get("name") or "").strip()
    if tool.get("kind") == "vbit":
        angle, tip = _float(tool.get("tip_angle"), 90.0), _float(tool.get("tip_width"))
        kind = f"{angle:g} deg V-bit" + (f", tip {tip:g} mm" if tip > 0 else "")
        numbers = {float(number) for number in re.findall(r"\d+(?:\.\d+)?", name)}
        if {round(angle, 6), round(_float(tool.get("diameter")), 6)} <= numbers:     # (the name says it already)
            size, kind = "", kind.partition(", ")[2]
    size = f"{size} {kind}".strip()
    text = ", ".join(dict.fromkeys(part for part in (name, size) if part))
    return f"tool {tool['number']}: {text}" if tool.get("number") is not None else text


def _short_tool(tool):
    return f"tool {tool['number']}" if tool.get("number") is not None else "the first tool"


def zero_place(job):
    """where the Z zero of a job is, in words; the same place for every tool"""
    z = str(((job.get("setup") or {}).get("origin") or {}).get("z") or "top")
    return {"top": "the top of the raw stock, before any milling",
            "bottom": "the underside of the stock, where it lies on the table"}.get(z, "the height of the set point")


def _heading(text):
    return text[:1].upper() + text[1:]


class GrblPost:
    """writes toolpaths as a program for GRBL 1.1"""
    name = "GRBL"

    def program(self, job, toolpaths, origin, box, date="", surface=None, first=None, several=False):
        """(text, for every line (toolpath number, move number) or None) of one program with the
        toolpaths; origin: setup coordinates of the work zero, box: (low, high) of the stock,
        surface: setup height of its top when the program starts, lower than the stock where an
        earlier program has faced it; first: tool of the first program when this is a later one,
        several: other programs with other tools follow"""
        machine, output = job.get("machine") or {}, job.get("output") or {}
        self.lines, self.marks, self.mark = [], [], None
        self.pos = [None, None, None]              # where the tool is, whole microns; None: not known
        self.feed = None
        self.origin = [float(c) for c in origin]
        self.comments = output.get("comments", True)
        self.max_feed = machine.get("max_feed")
        low, high = (np.asarray(c, float) for c in box)
        clearance = _heights(job, high[2])[0]
        self.top = int(round((clearance - self.origin[2])*1000))
        spinup = max(_float(machine.get("spinup")), 0.0)
        change = output.get("tool_change")
        toolpaths = [t for t in toolpaths if t.get("moves")]

        self._note("SimpleCAD, " + ", ".join(str(part) for part in (job.get("name") or "CAM job", date) if part))
        for k, path in enumerate(toolpaths):
            if k == 0 or not _same_tool(path["tool"], toolpaths[k-1]["tool"]):
                self._note(_heading(_tool_text(path["tool"])))
        self._note("Stock " + " x ".join(f"{c:.4g}" if c < 1000 else f"{c:.0f}" for c in high - low) + " mm")
        self._note(self._zero_text(job))
        if first is not None:                      # (always: a Z zero set anywhere else cuts too deep)
            self._note(f"Set Z zero again: the SAME height as for {_short_tool(first)}", True)
            self._note(f"That is {zero_place(job)}", True)
        elif several:
            self._note("This and all other tools have the SAME Z zero")
            self._note(f"That is {zero_place(job)}")
        if machine.get("laser"):                   # (in laser mode GRBL stops the spindle in every rapid move)
            self._note("Milling: laser mode has to be OFF, GRBL setting 32=0", True)
        surface = high[2] if surface is None else surface
        self._surface_note(surface, high[2], "at the start")
        wcs = _work_offset(job)
        self._line("G90 G21 G17 G94")
        self._line(wcs)
        self._rapid(z=self.top)
        speed, tool = None, None
        for k, path in enumerate(toolpaths):
            self.mark = (k, 0)
            wanted = _capped(path["speed"], machine.get("max_speed"))
            self._rapid(z=self.top)
            if tool is not None and not _same_tool(path["tool"], tool):
                self._line("M5")
                if change:
                    self._rapid(*(int(round(float(c)*1000)) for c in change[:2]))
                self._note("The Z zero must be right for the new tool before resuming", True)
                self._note(f"It is the SAME height as for {_short_tool(toolpaths[0]['tool'])}", True)
                self._note(f"That is {zero_place(job)}", True)
                self._surface_note(surface, high[2], "now")
                self._note("Insert " + _tool_text(path["tool"]), True)
                self._line("M0")
                self.pos, self.feed, speed = [None, None, None], None, None   # everything is said again
                # the tool may still touch the plate or the stock it was measured on: up before it turns
                self._rapid(z=self.top)
            self._note(path.get("name") or "Operation")
            if speed != wanted:
                self._line(f"M3 S{wanted}")
                if spinup > 0:
                    self._line(f"G4 P{_number(max(int(round(spinup*1000)), 1))}")
                speed = wanted
            tool = path["tool"]
            self._rapid(z=self.top)
            x, y, z = self._round(path["start"])
            self._rapid(x, y)
            self._rapid(z=z)
            self._moves(k, path)
            surface = _faced(path, surface)
            self.mark = (k, max(len(path["moves"]) - 1, 0))
        self.mark = None
        self._rapid(z=self.top)
        self._line("M5")
        self._line("M30")
        return "\n".join(self.lines) + "\n", self.marks

    def _zero_text(self, job):
        origin = (job.get("setup") or {}).get("origin") or {}
        names = [str(origin.get(key, default)) for key, default in (("x", "left"), ("y", "front"), ("z", "top"))]
        where = "set point" if names == ["point"]*3 else "stock " + ", ".join(
            f"{axis} {n}" for axis, n in zip("XYZ", names))
        return f"Zero {_work_offset(job)}: {where}"

    def _surface_note(self, surface, top, when):
        """where the top of the material is: somebody who touches it and sets Z to 0 there cuts too
        deep by what a face operation has taken off, so this is written even without comments"""
        lower = surface < top - 0.0005
        self._note(f"Material top {when}: Z {_number(int(round((surface - self.origin[2])*1000)))}" +
                   (" - faced, do not set it to 0" if lower and top - self.origin[2] < 0.0005 else ""), lower)

    def _line(self, text):
        self.lines.append(text)
        self.marks.append(self.mark)

    def _note(self, text, always=False):
        if (self.comments or always) and str(text).strip():
            self._line(_comment(text))

    def _round(self, point):
        return [int(round((float(c) - o)*1000)) for c, o in zip(point, self.origin)]

    def _rapid(self, x=None, y=None, z=None):
        self._straight("G0", (x, y, z))

    def _straight(self, word, target, feed=None):
        """a straight move; only coordinates that change after rounding are written"""
        text = word
        for axis, value in enumerate(target):
            if value is not None and value != self.pos[axis]:
                text += f" {'XYZ'[axis]}{_number(value)}"
                self.pos[axis] = value
        if text != word:
            self._line(text + self._feed_word(feed))

    def _feed_word(self, feed):
        if feed is None:
            return ""
        feed = _capped(feed, self.max_feed)
        if feed == self.feed:
            return ""
        self.feed = feed
        return f" F{feed}"

    def _moves(self, number, path):
        exact = path["start"]
        feeds = {name: _feed_of(path, name) for name in ("cut", "ramp", "plunge", "lead")}
        for k, move in enumerate(path["moves"]):
            self.mark = (number, k)
            what = move[0]
            if what == "line":
                self._straight("G1", self._round(move[1:4]), feeds.get(move[4], 0.0))
            elif what == "rapid":
                self._straight("G0", self._round(move[1:4]))
            elif what == "arc":
                self._arc(exact, move[1:7], feeds.get(move[7], 0.0))
            elif what == "dwell":
                if move[1] > 0:
                    self._line(f"G4 P{_number(max(int(round(move[1]*1000)), 1))}")
                continue
            else:
                raise ValueError(f"unknown move {what!r}")
            exact = move[1:4]

    def _arc(self, start, arc, feed):
        """G2 / G3 with I J from the written start point, or lines where the rounded numbers do not
        give the same arc (GRBL cuts a full circle when an arc ends where it starts)"""
        x, y, z, cx, cy, ccw = arc
        ax, ay, bx, by = start[0] - cx, start[1] - cy, x - cx, y - cy
        r0, r1 = math.hypot(ax, ay), math.hypot(bx, by)
        turn = math.atan2(ax*by - ay*bx, ax*bx + ay*by)
        sweep = (turn if ccw else -turn) % (2*math.pi)
        r = max(r0, r1)
        if sweep*r < 0.001 or (2*math.pi - sweep)*r < 0.001:      # a point, or turned back by rounding
            self._straight("G1", self._round((x, y, z)), feed)
            return
        if sweep < 1.5 and r*(1 - math.cos(sweep/2)) < 0.0005 and abs(r0 - r1) < 0.0005:
            self._straight("G1", self._round((x, y, z)), feed)    # not distinguishable from a line
            return
        end = self._round((x, y, z))
        centre = ((cx - self.origin[0])*1000, (cy - self.origin[1])*1000)
        offset = self._centre(centre, end, ccw, sweep, r0*1000, r1*1000)
        if offset is not None:
            text = f"G{3 if ccw else 2} X{_number(end[0])} Y{_number(end[1])}"
            if end[2] != self.pos[2]:
                text += f" Z{_number(end[2])}"
            text += f" I{_number(offset[0])} J{_number(offset[1])}"
            self.pos = end
            self._line(text + self._feed_word(feed))
            return
        step = 2*math.acos(max(1 - SPIN_CHORD/r, 0.0)) if r > SPIN_CHORD else math.pi/2
        count = max(int(math.ceil(sweep/step)), 1)
        angle, sign = math.atan2(ay, ax), 1.0 if ccw else -1.0
        for i in range(1, count):
            t = i/count
            radius, a = r0 + (r1 - r0)*t, angle + sign*sweep*t
            self._straight("G1", self._round((cx + radius*math.cos(a), cy + radius*math.sin(a),
                                              start[2] + (z - start[2])*t)), feed)
        self._straight("G1", end, feed)

    def _centre(self, centre, end, ccw, sweep, r0, r1):
        """I, J in whole microns for the arc from the written position to end, or None if no rounding
        of the centre gives the arc that is meant (all lengths in microns)"""
        sx, sy, ex, ey = self.pos[0], self.pos[1], end[0], end[1]
        if (sx, sy) == (ex, ey):
            return None
        i0, j0 = int(round(centre[0] - sx)), int(round(centre[1] - sy))
        best = None
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            i, j = i0 + di, j0 + dj
            px, py, qx, qy = -i, -j, ex - sx - i, ey - sy - j
            rs, re = math.hypot(px, py), math.hypot(qx, qy)
            if rs == 0 or re == 0:
                continue
            turn = math.atan2(px*qy - py*qx, px*qx + py*qy)
            turn = (turn if ccw else -turn) % (2*math.pi)
            # the arc GRBL runs has the radius rs about (sx + i, sy + j): compare its middle
            half = math.atan2(py, px) + (0.5 if ccw else -0.5)*turn
            mx, my = sx + i + rs*math.cos(half) - centre[0], sy + j + rs*math.sin(half) - centre[1]
            error = max(abs(rs - re), abs(math.hypot(mx, my) - (r0 + r1)/2))
            if abs(turn - sweep)*max(rs, re) > 3.0 + error:
                continue
            if best is None or error < best[0]:
                best = (error, i, j)
            if error <= 0.9:
                break
        return best[1:] if best is not None and best[0] <= 1.6 else None


def _faced(path, surface):
    """height of the top of the material after a toolpath: only a face operation takes it all off"""
    if path.get("kind") != "face":
        return surface
    return min([surface] + [m[3] for m in path["moves"] if m[0] in ("line", "arc")])


def programs(job, toolpaths, geometry, date=""):
    """the programs of a job: [{"title", "tool", "text", "toolpaths", "lines", "surface", "faced", "stops"}], one
    per run of the same tool or a single one with pauses (job["output"]["split"]). "lines" has for every
    line of the text (number in "toolpaths", number of the move) or None; "surface" is the top of the
    material when the program starts, in work coordinates, "faced" whether that is a milled surface; "stops"
    has {"tool", "surface", "faced"} for every pause in which another tool is put in. The laser always has files of
    its own ("laser": True): it is no tool of the spindle."""
    box = (geometry.stock_low, geometry.stock_high)
    origin = stock_origin(job, *box)
    todo = [t for t in _active(job, toolpaths) if t.get("moves")]
    one, runs = (job.get("output") or {}).get("split") == "pause", []
    for path in todo:
        beam = _laser(path) is not None
        if runs and (_laser(runs[-1][-1]) is not None) == beam and \
                (one and not beam or _same_tool(runs[-1][-1]["tool"], path["tool"])):
            runs[-1].append(path)
        else:
            runs.append([path])
    out, surface = [], box[1][2]
    milled = [run for run in runs if _laser(run[0]) is None]
    for number, run in enumerate(runs, 1):
        beam = _laser(run[0])
        if beam is not None:
            text, marks = beam.LaserPost().program(job, run, origin, box, date)
            title = "Laser " + beam.tool_text(run[0]["tool"])
            out.append({"title": title if len(runs) == 1 else f"{number} - {title}", "tool": run[0]["tool"], "text": text,
                        "toolpaths": run, "lines": marks, "surface": float(surface - origin[2]),
                        "faced": bool(surface < box[1][2] - 0.0005), "stops": [], "laser": True})
            continue
        text, marks = GrblPost().program(job, run, origin, box, date, surface,
                                         None if run is milled[0] else milled[0][0]["tool"], len(milled) > 1)
        title = _heading(_tool_text(run[0]["tool"]))
        if len({(p["tool"].get("uid"), p["tool"].get("number"), p["tool"].get("diameter")) for p in run}) > 1:
            title = "All tools"
        out.append({"title": title if len(runs) == 1 else f"{number} - {title}", "tool": run[0]["tool"],
                    "text": text, "toolpaths": run, "lines": marks,
                    "surface": float(surface - origin[2]), "faced": bool(surface < box[1][2] - 0.0005), "stops": []})
        for k, path in enumerate(run):
            if k and not _same_tool(run[k - 1]["tool"], path["tool"]):
                out[-1]["stops"].append({"tool": path["tool"], "surface": float(surface - origin[2]),
                                         "faced": bool(surface < box[1][2] - 0.0005)})
            surface = _faced(path, surface)
    return out


# ── GRBL 1.1 interpreter ──────────────────────────────────────────────────────
class Program:
    """what GRBL does with a program (work coordinates, mm):
    moves   [(code 0-3, start, end, arc, feed, speed, line number)], arc = (cx, cy, ccw, sweep in radians)
            or None, speed 0 = spindle off
    known   for every move: which of X Y Z had a known position at its start. A program starts at an
            unknown place, and after a pause (tool change) the old position is not taken for granted
    errors  [(line number, text)]
    pauses  [(line number, number of moves before it, last comment before it)]
    dwells  [(line number, number of moves before it, seconds)]
    spindle [(line number, number of moves before it, 3 | 4 | 5, speed)]
    assumed settings used by a move before the program has set them: "units", "distance", "plane",
            "feed mode", "work offset"
    wcs     work offset (G54 ..) of the moves; ended: line of M30 / M2 or None; lines: how many"""

    def __init__(self):
        self.moves, self.known, self.errors, self.pauses, self.dwells, self.spindle = [], [], [], [], [], []
        self.assumed, self.wcs, self.ended, self.lines = set(), None, None, 0


_ERRORS = {1: "a letter is expected", 2: "a number is not valid", 4: "a negative value is not allowed",
           11: "the line is too long", 20: "not supported by GRBL", 21: "two words of the same modal group",
           22: "the feed rate is not set", 23: "a whole number is expected", 24: "two commands use the axis words",
           25: "a word is repeated", 26: "no axis words", 27: "no axis words in the plane of the arc",
           28: "a value is missing", 31: "axis words without a motion mode", 33: "the arc is not valid",
           35: "I J are missing", 36: "unused words"}
_WORD = re.compile(r"([A-Z])([-+]?(?:\d+\.?\d*|\.\d+))")
_MODAL = {0: "motion", 1: "motion", 2: "motion", 3: "motion", 38.2: "motion", 38.3: "motion", 38.4: "motion",
          38.5: "motion", 80: "motion", 4: "once", 10: "once", 28: "once", 28.1: "once", 30: "once", 30.1: "once",
          53: "once", 92: "once", 92.1: "once", 17: "plane", 18: "plane", 19: "plane", 90: "distance",
          91: "distance", 91.1: "arc distance", 93: "feed mode", 94: "feed mode", 20: "units", 21: "units",
          40: "cutter", 43.1: "length", 49: "length", 54: "work offset", 55: "work offset", 56: "work offset",
          57: "work offset", 58: "work offset", 59: "work offset", 61: "control"}
# words GRBL knows, but after which the position is not in the program any more
_BEYOND = (10, 28, 28.1, 30, 30.1, 38.2, 38.3, 38.4, 38.5, 43.1, 53, 92, 92.1, 93)
_FLOW = {0: "flow", 1: "flow", 2: "flow", 30: "flow", 3: "spindle", 4: "spindle", 5: "spindle",
         8: "coolant", 9: "coolant"}


class _Fault(Exception):
    def __init__(self, number, text=None):
        super().__init__(f"error {number}: {text or _ERRORS[number]}")


def interpret(text):
    """runs a program by the rules of GRBL 1.1 -> Program. A line with an error does nothing, as on the
    machine; everything GRBL would do outside of the program (homing, probing, offsets) is an error."""
    program = Program()
    modal = {"motion": 0, "plane": 17, "distance": 90, "units": 21, "feed mode": 94, "work offset": 54}
    said = set()                                    # modal groups the program has set itself
    pos, sure = [0.0, 0.0, 0.0], [False]*3
    state = {"feed": 0.0, "speed": 0.0, "spindle": 5, "comment": ""}
    needed = {"units", "distance", "plane", "feed mode", "work offset"}
    moves, known, errors = program.moves, program.known, program.errors
    first = [None]*3                                # (move, value) that first sets an axis

    def run(line, number):
        words, gs, ms, used = {}, {}, {}, 0
        for match in _WORD.finditer(line):
            if match.start() != used:
                break
            used = match.end()
            letter, digits = match.groups()
            value = float(digits)
            if letter == "G" or letter == "M":
                value = round(value, 2)
                table = _MODAL if letter == "G" else _FLOW
                group = table.get(value)
                if group is None:
                    raise _Fault(23 if value % 1 and letter == "M" else 20,
                                 f"{letter}{digits} is not supported by GRBL")
                found = gs if letter == "G" else ms
                if group in found:
                    raise _Fault(21)
                found[group] = int(value) if value == int(value) else value
                if letter == "G" and value in _BEYOND:
                    raise _Fault(20, f"G{digits} is not allowed here: the position would not be known")
            else:
                if letter not in "FIJKLNPRSTXYZ":
                    raise _Fault(20, f"{letter} is not supported by GRBL")
                if letter in words:
                    raise _Fault(25)
                if value < 0 and letter in "FNPST":
                    raise _Fault(4)
                words[letter] = value
        if used != len(line):
            raise _Fault(2 if line[used].isalpha() else 1)
        axes = [c for c in "XYZ" if c in words]
        once = gs.get("once")
        motion = gs.get("motion", modal["motion"])
        moving = "motion" in gs or bool(axes)       # G4 uses no axis words
        if once == 4 and "P" not in words:
            raise _Fault(28, "G4 without P")
        scale = 25.4 if gs.get("units", modal["units"]) == 20 else 1.0
        feed = words["F"]*scale if "F" in words else state["feed"]
        plane = gs.get("plane", modal["plane"])
        target, arc = list(pos), None
        for c in axes:
            k = "XYZ".index(c)
            relative = gs.get("distance", modal["distance"]) == 91
            if relative and not sure[k]:
                raise _Fault(20, "an incremental move from an unknown position")
            target[k] = words[c]*scale + (pos[k] if relative else 0.0)
        rest = set(words) - {"F", "N", "S", "T"}
        if once == 4:
            rest.discard("P")
        if moving:
            rest -= set(axes)
        if motion == 80:
            if axes:
                raise _Fault(31)
            moving = False
        elif moving:
            if motion == 0:
                moving = bool(axes)
            else:
                if feed == 0:
                    raise _Fault(22)
                if motion == 1:
                    moving = bool(axes)
                else:
                    if not axes:
                        raise _Fault(26)
                    if plane != 17:
                        raise _Fault(20, "arcs are only allowed in the XY plane")
                    if not ("X" in axes or "Y" in axes):
                        raise _Fault(27)
                    if "R" in words:
                        raise _Fault(20, "arcs with R are not allowed here")
                    if not ("I" in words or "J" in words):
                        raise _Fault(35)
                    if not (sure[0] and sure[1]):   # (a laser program never says a Z)
                        raise _Fault(33, "an arc from an unknown position")
                    arc = arc_of(target, words.get("I", 0.0)*scale, words.get("J", 0.0)*scale, motion == 3)
                    rest -= {"I", "J"}
        if rest:
            raise _Fault(36, f"unused word {sorted(rest)[0]}")
        # the line is valid: carry it out in the order of GRBL
        state["feed"] = feed
        if "S" in words:
            state["speed"] = words["S"]
        if "spindle" in ms:
            state["spindle"] = ms["spindle"]
        if "spindle" in ms or "S" in words:
            program.spindle.append((number, len(moves), state["spindle"], state["speed"]))
        if once == 4:
            program.dwells.append((number, len(moves), words["P"]))
        for group, value in gs.items():
            if group in modal:
                if group == "work offset" and moves and value != modal[group]:
                    sure[:] = [False]*3             # another zero: the old numbers mean nothing
                modal[group] = value
                said.add(group)
        if moving:
            missing = needed - said
            if missing:
                program.assumed |= missing
            program.wcs = f"G{modal['work offset']}"
            speed = state["speed"] if state["spindle"] != 5 else 0.0
            moves.append((motion, tuple(pos), tuple(target), arc, feed if motion else 0.0, speed, number))
            known.append(tuple(sure))
            pos[:] = target
            for c in axes:
                k = "XYZ".index(c)
                sure[k] = True
                if first[k] is None:
                    first[k] = (len(moves) - 1, target[k])
        flow = ms.get("flow")
        if flow == 0:
            program.pauses.append((number, len(moves), state["comment"]))
            sure[:] = [False]*3
        elif flow in (2, 30):
            program.ended = number
            state["spindle"] = 5

    def arc_of(target, i, j, ccw):
        """centre, direction and sweep like mc_arc / gc_execute_line (error 33)"""
        cx, cy = pos[0] + i, pos[1] + j
        px, py, qx, qy = -i, -j, target[0] - cx, target[1] - cy
        radius, end = math.hypot(px, py), math.hypot(qx, qy)
        off = abs(end - radius)
        if off > 0.005 and (off > 0.5 or off > 0.001*radius):
            raise _Fault(33, f"the arc misses its end point by {off:.3f} mm")
        turn = math.atan2(px*qy - py*qx, px*qx + py*qy)
        if ccw:
            turn = turn + 2*math.pi if turn <= 5e-7 else turn
        else:
            turn = -(turn - 2*math.pi if turn >= -5e-7 else turn)
        return cx, cy, ccw, turn

    lines = text.split("\n")
    if lines and not lines[-1]:
        lines.pop()
    program.lines = len(lines)
    for number, raw in enumerate(lines, 1):
        raw = raw.rstrip("\r")
        try:
            if len(raw) > 80:
                raise _Fault(11)
            line = raw
            if not raw.isascii() or "!" in raw or "?" in raw or "~" in raw:
                raise _Fault(1, "a character that GRBL takes as a command (! ? ~ or not ASCII)")
            if "(" in line or ";" in line or ")" in line:
                line = _without_comments(raw, state)
            line = line.replace(" ", "").replace("\t", "").replace("/", "").upper()
            if not line:
                continue
            if program.ended is not None:
                raise _Fault(20, "text after the end of the program")
            if line[0] == "$" or line[0] == "[":
                raise _Fault(20, "a system command, not G-code")
            run(line, number)
        except _Fault as fault:
            errors.append((number, str(fault)))
    # where the tool stands at the beginning is not known: show it where the program sends it first
    for k, found in enumerate(first):
        if found is not None:
            for n in range(found[0] + 1):
                start, end = list(moves[n][1]), list(moves[n][2])
                start[k] = end[k] = found[1]
                moves[n] = (moves[n][0], tuple(start), tuple(end)) + moves[n][3:]
    return program


def _without_comments(raw, state):
    out, inside = [], None
    for c in raw:
        if inside is not None:
            if c == ")":
                state["comment"], inside = "".join(inside), None
            elif c == "(":
                raise _Fault(1, "a bracket inside a comment")
            else:
                inside.append(c)
        elif c == "(":
            inside = []
        elif c == ";":
            return "".join(out)
        else:
            out.append(c)
    if inside is not None:
        raise _Fault(1, "a comment is not closed")
    return "".join(out)


# ── program against toolpaths ─────────────────────────────────────────────────
class _Difference(Exception):
    def __init__(self, text, line=None, op=None, move=None, point=None):
        super().__init__(text)
        self.line, self.op, self.move, self.point = line, op, move, point


def compare(job, program, toolpaths, origin, top):
    """problems where a program (from interpret) does not do what the toolpaths say. origin: setup
    coordinates of the zero, top: height of the stock (setup). Everything around the operations is
    held against the rules: up to the clearance height first, spindle running, XY only up there."""
    out = [_problem("error", "program", f"G-code line {n}: {text}") for n, text in program.errors[:10]]
    if program.assumed:
        out.append(_problem("error", "program", "The program does not set: " + ", ".join(sorted(program.assumed))))
    if program.wcs is not None and program.wcs != _work_offset(job):
        out.append(_problem("error", "program", f"The program uses {program.wcs} instead of {_work_offset(job)}"))
    if program.ended is None:
        out.append(_problem("error", "program", "The program has no end (M30)"))
    if out:
        return out
    try:
        _follow(job, program, toolpaths, np.asarray(origin, float), top)
    except _Difference as ex:
        where = f"G-code line {ex.line}: " if ex.line is not None else "G-code: "
        out.append(_problem("error", "program", where + str(ex), ex.op, ex.move, ex.point))
    return out


def _follow(job, program, toolpaths, origin, top):
    machine = job.get("machine") or {}
    moves, known = program.moves, program.known
    clearance = _heights(job, top)[0] - origin[2] - 0.0006
    near = 0.0005 + 1e-8                            # half of the last digit
    waits = defaultdict(float)
    for _, n, seconds in program.dwells:
        waits[n] += seconds
    pauses = {n for _, n, _ in program.pauses}
    total, at = len(moves), 0
    tool = None
    for path in toolpaths:
        m, op = _Moves(path), path.get("op")
        if not len(m.kind):
            continue
        speed = _capped(path["speed"], machine.get("max_speed"))
        fail = lambda text, line=None, k=None: _Difference(
            text, line, op, None if k is None else int(m.index[k]), None if k is None else tuple(m.b[k]))
        # to the start: up, across at the clearance height, down
        start = [float(c) for c in m.a[0] - origin]
        if tool is not None and not _same_tool(tool, path["tool"]):
            if not any(n in pauses for n in range(at, min(at + 3, total) + 1)):
                raise fail("the tool changes without a pause")
        reached = at > 0 and at not in pauses and moves[at-1][2][2] >= clearance and _close(moves[at-1][2], start, near)
        while not reached:
            if at >= total:
                raise fail("the program ends before the operation")
            code, a, b, _, _, turning, line = moves[at]
            after = known[at+1] if at + 1 < total else (True,)*3
            across = a[:2] != b[:2] or any(after[c] and not known[at][c] for c in (0, 1))
            if code != 0:
                raise fail("a feed move before the start of the operation", line)
            if across and not known[at][2]:
                raise fail("a sideways move before the clearance height is reached", line)
            if across and min(a[2], b[2]) < clearance:
                raise fail("a sideways move to the operation below the clearance height", line)
            if b[2] < clearance and turning != speed:
                raise fail(f"the spindle runs with {turning:g} instead of {speed} rpm on the way down", line)
            at += 1
            reached = all(after) and _close(b, start, near)
        at = _follow_moves(program, m, at, origin, speed, machine, waits, near, fail)
        tool = path["tool"]
    # the way out: up, and only there across
    for n in range(at, total):
        code, a, b, _, _, _, line = moves[n]
        if code != 0 or b[2] < clearance or min(a[2], b[2]) < clearance and (a[0] != b[0] or a[1] != b[1]):
            raise _Difference("a move after the last operation", line)
    if toolpaths and (not total or moves[-1][2][2] < clearance):
        raise _Difference("the tool is not lifted to the clearance height at the end")
    spinning = [s for s in program.spindle if s[1] <= total]
    if spinning and spinning[-1][2] != 5:
        raise _Difference("the spindle is not switched off at the end")
    if any(s[2] == 4 for s in program.spindle):
        raise _Difference("the spindle turns the wrong way (M4)")
    _follow_spindle(program, clearance, max(_float(machine.get("spinup")), 0.0))
    for line, n, _ in program.pauses:
        before = [s for s in program.spindle if s[0] < line]
        if before and before[-1][2] != 5:
            raise _Difference("the spindle is not switched off for the tool change", line)
        if n and moves[n-1][2][2] < clearance:
            raise _Difference("the tool is not lifted for the tool change", line)


def _follow_spindle(program, clearance, spinup):
    """The spindle starts only when the tool is up at the clearance height (after a pause it may stand on
    the plate it was measured on), and it gets its time to run up before the tool goes down."""
    lines = [move[6] for move in program.moves]
    for number, (line, n, code, speed) in enumerate(program.spindle):
        if code == 5:
            continue
        pause = max([p[0] for p in program.pauses if p[0] < line], default=0)
        if not n or lines[n-1] < pause or program.moves[n-1][2][2] < clearance:
            raise _Difference("the spindle starts before the tool is at the clearance height", line)
        end = next((later[0] for later in program.spindle[number+1:]), math.inf)
        down = next((k for k in range(n, len(lines)) if program.moves[k][2][2] < clearance), None)
        if down is None or lines[down] > end:
            continue
        waited = sum(seconds for at, _, seconds in program.dwells if line < at < lines[down])
        if waited < spinup - 0.002:
            raise _Difference(f"the spindle has {waited:g} s to run up instead of {spinup:g} s before the tool goes down",
                              line)


def _close(a, b, tol):
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol and abs(a[2] - b[2]) <= tol


def _follow_moves(program, m, at, origin, speed, machine, waits, near, fail):
    """walks along the moves of one toolpath and of the program together; returns the next move of the
    program. Several short lines may stand for one arc, and a move that rounds to nothing for none."""
    moves, total = program.moves, len(program.moves)
    ends, begins = (m.b - origin).tolist(), (m.a - origin).tolist()
    kinds, feeds = m.kind.tolist(), m.feed.tolist()
    limit = machine.get("max_feed")
    for n in range(at + 1):                         # (the run-up of the spindle)
        waits.pop(n, None)
    here = moves[at-1][2]
    waited = at

    def dwell(k):
        nonlocal waited
        if at != waited and waits.get(waited, 0.0) > 0.0021:
            raise fail("a dwell that is not in the toolpath", moves[waited][6], min(k, len(kinds) - 1))
        waited = at
        if m.dwells.get(k, 0.0) > 0:
            waits[at] = waits.get(at, 0.0) - m.dwells[k]
            if waits[at] < -0.0021:
                raise fail("a dwell of the toolpath is missing", moves[at-1][6], min(k, len(kinds) - 1))

    for k in range(len(kinds)):
        dwell(k)
        end, kind = ends[k], kinds[k]
        feed = _capped(feeds[k], limit) if kind else 0
        curve = None
        first = True
        while True:
            arrived = _close(here, end, near)
            if arrived and (not first or at >= total or not _crumb(moves[at], end, near, kind, feed)):
                break
            if first and _close(here, end, 0.0011) and (at >= total or not _close(moves[at][2], end, near)):
                break                               # a move of one digit that rounding has taken away
            if at >= total:
                raise fail("the program ends too early", moves[-1][6], k)
            code, a, b, arc, f, turning, line = moves[at]
            if (code == 0) != (kind == RAPID):
                raise fail("a rapid move instead of a feed move" if code == 0 else
                           "a feed move instead of a rapid move", line, k)
            if kind and f != feed:
                raise fail(f"the feed is {f:g} instead of {feed} mm/min", line, k)
            if turning != speed:
                raise fail(f"the spindle runs with {turning:g} instead of {speed} rpm", line, k)
            if not all(program.known[at]):
                raise fail("a cut from a position that is not known", line, k)
            if kind != ARC and arc is None:
                if not _close(b, end, near):
                    raise fail(f"the move ends {math.dist(b, end):.3f} mm beside its target", line, k)
            else:
                if curve is None:
                    curve = _Curve(m, k, begins[k], end, origin)
                for p in _probe(a, b, arc):
                    off = curve.distance(p)
                    if off > COMPARE_TOL:
                        raise fail(f"the path is {off:.3f} mm off the toolpath", line, k)
            here, at, first = b, at + 1, False
        if at - waited > 1 and any(waits.get(n, 0.0) > 0.0021 for n in range(waited + 1, at)):
            raise fail("a dwell inside a move", moves[at-1][6], k)
    dwell(len(kinds))
    return at


def _crumb(move, end, near, kind, feed):
    """a move of one digit that still belongs to this target (the target is on the edge of rounding)"""
    return (move[0] == 0) == (kind == RAPID) and _close(move[2], end, near) and move[4] == feed and \
        math.dist(move[1], move[2]) < 0.002


def _probe(a, b, arc):
    """points that show whether a move of the program is on a curve"""
    if arc is None:
        return (((a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2), b)
    cx, cy, ccw, sweep = arc
    r, angle, sign = math.hypot(a[0]-cx, a[1]-cy), math.atan2(a[1]-cy, a[0]-cx), 1.0 if ccw else -1.0
    # GRBL keeps the radius of the start, so the point just before the end counts as well
    return [(cx + r*math.cos(angle + sign*sweep*t), cy + r*math.sin(angle + sign*sweep*t), a[2] + (b[2]-a[2])*t)
            for t in (0.25, 0.5, 0.75, 1.0)] + [b]


class _Curve:
    """a move of a toolpath in work coordinates"""
    def __init__(self, m, k, a, b, origin):
        self.a, self.b = a, b
        self.arc = m.kind[k] == ARC and m.sweep[k] > 0
        if self.arc:
            self.c = (float(m.c[k, 0] - origin[0]), float(m.c[k, 1] - origin[1]))
            self.r0, self.r1, self.angle = float(m.r0[k]), float(m.r1[k]), float(m.angle[k])
            self.sweep, self.sign = float(m.sweep[k]), 1.0 if m.ccw[k] else -1.0

    def distance(self, p):
        a, b = self.a, self.b
        if self.arc:
            turn = self.sign*(math.atan2(p[1]-self.c[1], p[0]-self.c[0]) - self.angle)
            turn = (turn + math.pi - self.sweep/2) % (2*math.pi) - math.pi + self.sweep/2
            t = min(max(turn/self.sweep, 0.0), 1.0)
            r, angle = self.r0 + (self.r1 - self.r0)*t, self.angle + self.sign*self.sweep*t
            q = (self.c[0] + r*math.cos(angle), self.c[1] + r*math.sin(angle), a[2] + (b[2]-a[2])*t)
        else:
            d = [q - p_ for p_, q in zip(a, b)]
            length = sum(c*c for c in d)
            t = min(max(sum((x - y)*c for x, y, c in zip(p, a, d))/length, 0.0), 1.0) if length else 0.0
            q = [y + c*t for y, c in zip(a, d)]
        return math.dist(p, q)


# ── stock simulation ──────────────────────────────────────────────────────────
class Simulation:
    """heights[row, column]: lowest height the tools leave at the points y[row], x[column] (setup
    coordinates; outside of the stock the table = bottom of the stock); cell: distance of the points;
    problems: as from check(); gone {operation uid: heights the solid part was cut down to before it by
    the cuts the user allowed, inf elsewhere} (only for operations after such a cut)"""
    def __init__(self, heights, x, y, cell):
        self.heights, self.x, self.y, self.cell, self.problems = heights, x, y, cell, []
        self.gone = {}


class _Grid:
    """cells whose centre a round tool passes over"""
    def __init__(self, x0, y0, nx, ny, cell):
        self.x0, self.y0, self.nx, self.ny, self.cell = x0, y0, nx, ny, cell     # x0, y0: first centre

    def rows(self, a, b, radius):
        """the tool moving straight from a to b (n, 2) covers in every row one run of cells:
        (piece, row, first column, end column). radius: one, or one for every piece"""
        h = self.cell
        low = np.ceil((np.minimum(a[:, 1], b[:, 1]) - radius - self.y0)/h - 1e-9)
        high = np.floor((np.maximum(a[:, 1], b[:, 1]) + radius - self.y0)/h + 1e-9)
        low, high = np.clip(low, 0, self.ny).astype(np.int64), np.clip(high, -1, self.ny - 1).astype(np.int64)
        count = np.maximum(high - low + 1, 0)
        own = np.repeat(np.arange(len(a)), count)
        if not len(own):
            return own, own, own, own
        row = np.arange(len(own)) - np.repeat(np.cumsum(count) - count, count) + low[own]
        y = self.y0 + row*h
        radius = radius if np.ndim(radius) == 0 else radius[own]
        left, right = np.full(len(own), np.inf), np.full(len(own), -np.inf)
        for p in (a, b):                            # round ends
            px, dy = p[own, 0], y - p[own, 1]
            half = radius*radius - dy*dy
            inside = half >= -1e-9*radius
            half = np.sqrt(np.maximum(half, 0.0))
            np.minimum(left, np.where(inside, px - half, np.inf), out=left)
            np.maximum(right, np.where(inside, px + half, -np.inf), out=right)
        d = b - a
        length = np.hypot(d[:, 0], d[:, 1])
        if (length > 1e-9).any():                   # the band between them: 0 <= p.d <= L, |p.n| <= r
            unit = d/np.maximum(length, 1e-12)[:, None]
            ux, uy, size, dy = unit[own, 0], unit[own, 1], length[own], y - a[own, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                s, t = (0 - dy*uy)/ux, (size - dy*uy)/ux
                lo, hi = np.minimum(s, t), np.maximum(s, t)
                along = dy*uy
                level = np.abs(ux) < 1e-9
                ok = (along >= -1e-9) & (along <= size + 1e-9)
                lo = np.where(level, np.where(ok, -np.inf, np.inf), lo)
                hi = np.where(level, np.where(ok, np.inf, -np.inf), hi)
                s, t = (-radius - dy*ux)/-uy, (radius - dy*ux)/-uy
                level = np.abs(uy) < 1e-9
                ok = np.abs(dy*ux) <= radius + 1e-9
                lo = np.maximum(lo, np.where(level, np.where(ok, -np.inf, np.inf), np.minimum(s, t)))
                hi = np.minimum(hi, np.where(level, np.where(ok, np.inf, -np.inf), np.maximum(s, t)))
            band = (lo <= hi) & (size > 1e-9)
            np.minimum(left, np.where(band, a[own, 0] + lo, np.inf), out=left)
            np.maximum(right, np.where(band, a[own, 0] + hi, -np.inf), out=right)
        good = left <= right
        own, row, left, right = own[good], row[good], left[good], right[good]
        first = np.clip(np.ceil((left - self.x0)/h - 1e-9), 0, self.nx).astype(np.int64)
        end = np.clip(np.floor((right - self.x0)/h + 1e-9) + 1, 0, self.nx).astype(np.int64)
        good = first < end
        return own[good], row[good], first[good], end[good]

    def cells(self, a, b, radius):
        """(piece, flat cell number) of every cell covered, in the order of the pieces"""
        own, row, first, end = self.rows(a, b, radius)
        count = end - first
        total = int(count.sum())
        flat = np.arange(total) - np.repeat(np.cumsum(count) - count, count) + np.repeat(row*self.nx + first, count)
        return np.repeat(own, count), flat

    def chunks(self, a, b, radius, most=4_000_000):
        """slices of the pieces whose covered cells fit into memory"""
        size = (np.hypot(*(b - a).T)*2*radius + math.pi*radius*radius)/self.cell**2 + 4*radius/self.cell + 4
        cuts = np.flatnonzero(np.diff(np.floor(np.cumsum(size)/most))) + 1
        edges = [0, *cuts.tolist(), len(a)]
        return [slice(i, j) for i, j in zip(edges[:-1], edges[1:]) if j > i]

    def cover(self, a, b, radius):
        """flat numbers of the cells covered by any of the pieces"""
        size = float(((np.hypot(*(b - a).T)*2*radius + math.pi*radius*radius)/self.cell**2).sum())
        low = np.minimum(a, b).min(0) - radius
        high = np.maximum(a, b).max(0) + radius
        corner = np.array((self.x0, self.y0))
        x0, y0 = np.clip((low - corner)//self.cell, 0, (self.nx, self.ny)).astype(int).tolist()
        x1, y1 = np.clip((high - corner)//self.cell + 2, 0, (self.nx, self.ny)).astype(int).tolist()
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            return np.empty(0, dtype=np.int64)
        if size < 0.5*nx*ny:
            return self.cells(a, b, radius)[1]
        steps = np.zeros(ny*(nx + 1), dtype=np.int64)
        pairs = int(2*radius/self.cell + 2) + int(np.abs(b - a)[:, 1].max()/self.cell)
        block = max(1_000_000//pairs, 1)
        for i in range(0, len(a), block):
            _, row, first, end = self.rows(a[i:i+block], b[i:i+block], radius)
            base = (row - y0)*(nx + 1) - x0
            steps += np.bincount(base + first, minlength=len(steps))
            steps -= np.bincount(base + end, minlength=len(steps))
        inside = np.cumsum(steps.reshape(ny, nx + 1), axis=1)[:, :nx] > 0
        row, column = np.nonzero(inside)
        return (row + y0)*self.nx + column + x0


def _joined(a, b, step):
    """(first, last) piece of every stroke when runs of pieces much shorter than a cell are made one (thousands
    of tiny moves of a drawn curve), or None: every piece is a stroke of its own"""
    if len(a) < 2000:
        return None
    d = b - a
    s = np.cumsum(np.sqrt((d*d).sum(1)))
    apart = np.zeros(len(a), dtype=bool)
    apart[1:] = np.abs(a[1:] - b[:-1]).max(1) > 1e-9
    group = np.floor(s/step) + np.cumsum(apart)*(s[-1]/step + 2)
    last = np.flatnonzero(np.r_[group[1:] != group[:-1], True])
    return np.r_[0, last[:-1] + 1], last


def _thin(a, b, own, step):
    """the strokes of _joined"""
    found = _joined(a, b, step)
    return (a, b, own) if found is None else (a[found[0]], b[found[1]], own[found[0]])


def _runs(kind, a, b, drill, top, vbit=False, steep=False):
    """What the pieces a - b do to stock that ends at the height top, as runs that are cut together:
    (class of a piece, pieces that matter, first of these of every run and the end). Classes: 0 does not
    matter, 1 rapid to check, 2 level cut, 3 ramp, 4 straight down. For a V-bit level, up and down is all
    the same (3); steep: what goes down steeper than 45 degrees stays by itself (4)"""
    flat, dz = np.hypot(*(b[:, :2] - a[:, :2]).T), b[:, 2] - a[:, 2]
    lowest, rapid, still = np.minimum(a[:, 2], b[:, 2]), kind == RAPID, flat < 1e-6
    what = np.where(np.abs(dz) < 1e-6, 2, 3)
    what[(still | (np.abs(dz) > flat + 1e-9)) & (dz < 0)] = 4       # (a ramp of 45 degrees is one, not a matter of rounding)
    if vbit and steep:
        what[what == 2] = 3
    elif drill or vbit:
        what[~still & (what != 3)] = 3
    what[rapid] = 1
    what[rapid & (still & (dz >= 0) | (lowest >= top + RAPID_GAP))] = 0
    what[~rapid & ((lowest >= top) | (still & (dz >= 0)))] = 0
    keep = np.flatnonzero(what)
    if not len(keep):
        return what, keep, []
    some, low = what[keep], lowest[keep]
    single = (some == 1) | (some == 4)
    new = np.r_[True, (some[1:] != some[:-1]) | single[1:] | single[:-1] |
                ((some[1:] == 2) & (np.abs(low[1:] - low[:-1]) > 1e-6))]
    return what, keep, [*np.flatnonzero(new).tolist(), len(keep)]


def _turns(a, b, step):
    """where the turns of a helix (pieces a - b that go down) begin, and the end: what the turns before have
    taken away is not there any more"""
    group, high = np.zeros(len(a), dtype=np.int64), float(a[0, 2])
    for k, low in enumerate(b[:, 2].tolist()):
        if high - low > max(0.15*step, 0.05) and k:
            group[k], high = 1, float(a[k, 2])
    return [0, *np.flatnonzero(group).tolist(), len(a)]


def _stairs(a, b, lift=0.0):
    """Ramps as short level steps, each at its higher end: never more is taken away than the tool does.
    (start, end, height of the steps, piece they belong to, number in it, number of steps of the piece, their
    height in steps of 0.02 mm when that is what counts: a surface of tiny moves is cut height by height)"""
    count = np.maximum(np.ceil(np.abs(b[:, 2] - a[:, 2])/0.05), 1).astype(np.int64)
    piece = np.repeat(np.arange(len(a)), count)
    part = np.arange(len(piece)) - np.repeat(np.cumsum(count) - count, count)
    d, n = (b - a)[piece], count[piece][:, None]
    a = a[piece]
    a, b = a + d*part[:, None]/n, a + d*(part[:, None] + 1)/n
    z = np.maximum(a[:, 2], b[:, 2]) + lift
    steps = np.ceil(z/0.02 - 1e-6)
    return a, b, z, piece, part, n[:, 0], steps if len(a) > 40*len(np.unique(steps)) else None


def _reach(radius, cell):
    """(wide, narrow) radius of a tool on the grid: one thinner than a cell still has to meet at least one of
    them; the narrow one leaves out the rim, which touches the walls beside the cut"""
    return max(radius, 0.75*cell), max(radius - min(0.1 + 0.25*cell, 0.25*radius), 0.72*cell)


def _cone(tool):
    """height of the tip of a drill or V-bit per mm of radius, 0 for a flat tool"""
    if tool.get("kind") == "vbit":
        return 1.0/math.tan(math.radians(min(max(_float(tool.get("tip_angle"), 90.0), 5.0), 175.0)/2))
    if tool.get("kind") != "drill":
        return 0.0
    angle = _float(tool.get("tip_angle"), 118.0)
    return 1.0/math.tan(math.radians(min(max(angle if angle > 0 else 118.0, 30.0), 179.9)/2))


def _tip(tool):
    """radius of the flat tip of a V-bit"""
    if tool.get("kind") != "vbit":
        return 0.0
    return min(max(_float(tool.get("tip_width")), 0.0), _float(tool.get("diameter")))/2


def _wide(tool, height):
    """radius of the tool at this height above its tip (one or an array); only a V-bit is not as wide everywhere"""
    radius = _float(tool.get("diameter"))/2
    if tool.get("kind") != "vbit":
        return np.full(np.shape(height), radius)
    return np.minimum(_tip(tool) + np.maximum(height, 0.0)/_cone(tool), radius)


def _under_cone(px, py, a, b, tip, cone, radius):
    """Height the lowest point of a V-bit has over the points p while its tip goes straight from a to b (n, 3) - or one
    way (1, 3) for all points -, up, down or level: exact. inf where the tool does not come. tip: radius of its flat
    end, cone: see _cone"""
    d = b - a
    long = np.hypot(d[:, 0], d[:, 1])
    moves, unit = long > 1e-9, np.maximum(long, 1e-12)
    ux, uy, m = (np.where(moves, d[:, k]/unit, 0.0) for k in range(3))
    x, y = px - a[:, 0], py - a[:, 1]
    u, off = x*ux + y*uy, np.where(moves, (x*uy - y*ux)**2, x*x + y*y)
    half = radius*radius - off                      # the tool is over p from u - half to u + half of the way
    here = half >= -1e-9*radius
    half = np.sqrt(np.maximum(half, 0.0))
    low, high = np.maximum(u - half, 0.0), np.minimum(u + half, long)
    here &= low <= high + 1e-9
    # it is lowest where the height falls as fast as the cone rises; within the flat end at its rim
    steep = cone*cone - m*m
    w = np.where(steep > 1e-12, np.abs(m)*np.sqrt(off/np.maximum(steep, 1e-12)), 1e9)
    w = np.maximum(w, np.sqrt(np.maximum(tip*tip - off, 0.0)))
    s = np.clip(u - np.sign(m)*w, low, np.maximum(low, high))
    z = np.where(moves, a[:, 2], np.minimum(a[:, 2], b[:, 2])) + m*s
    return np.where(here, z + np.maximum(np.sqrt((s - u)**2 + off) - tip, 0.0)*cone, np.inf)


def simulate(job, toolpaths, geometry, cell=None, progress=None, cancelled=None):
    """cuts the stock with the toolpaths on a height map -> Simulation. Its problems: rapid moves that
    meet material (or the table), straight plunges of tools that do not cut at the centre, drills that
    move sideways, walls higher than the flutes, holder in the material, and a coarse gouge test."""
    given = [t for t in _active(job, toolpaths) if t.get("moves")]
    toolpaths = [_thread().seen(t) if t.get("kind") == "thread" else t for t in given]
    low, high = np.asarray(geometry.stock_low, float), np.asarray(geometry.stock_high, float)
    top, table = float(high[2]), float(low[2])
    radii = [_float(t["tool"].get("diameter"))/2 for t in toolpaths] or [3.0]
    moves = [_Moves(t) for t in toolpaths]
    reach = 2*max(radii) + 20.0
    box = np.array([low[:2], high[:2]])
    for m, r in zip(moves, radii):                  # outside of the stock the table is watched
        down = np.minimum(m.a[:, 2], m.b[:, 2]) < top
        if down.any():
            points = np.concatenate((m.a[down, :2], m.b[down, :2]))
            box = np.array([np.minimum(box[0], points.min(0) - r - 1), np.maximum(box[1], points.max(0) + r + 1)])
    box = np.array([np.maximum(box[0], low[:2] - reach), np.minimum(box[1], high[:2] + reach)])
    size = np.maximum(box[1] - box[0], 1e-3)
    if cell is None:
        # (a V-bit is only as wide as what it cuts)
        thin = min([float(_wide(t["tool"], top - m.b[:, 2].min(initial=top))) for t, m in zip(toolpaths, moves)],
                   default=3.0)
        cell = max(math.sqrt(size[0]*size[1]/CELLS), 0.05, thin/20)
        cell = max(min(cell, thin/1.5), math.sqrt(size[0]*size[1]/MAX_CELLS), 0.02)
    nx, ny = max(int(math.ceil(size[0]/cell)), 1), max(int(math.ceil(size[1]/cell)), 1)
    grid = _Grid(box[0, 0] + cell/2, box[0, 1] + cell/2, nx, ny, cell)
    x, y = grid.x0 + np.arange(nx)*cell, grid.y0 + np.arange(ny)*cell
    heights = np.full((ny, nx), table, dtype=np.float32)
    heights[np.ix_((y >= low[1]) & (y <= high[1]), (x >= low[0]) & (x <= high[0]))] = top
    result = Simulation(heights, x, y, cell)
    cut = _Cut(result, grid, top, table, box, cancelled)
    steps = {op.get("uid"): op for op in job.get("operations") or []}
    part, tabs = _PartHeights(geometry, x, y), _TabWatch(toolpaths, result, low, high)
    for number, (path, m, r) in enumerate(zip(toolpaths, moves, radii)):
        if progress is not None:
            progress(int(100*number/len(toolpaths)), f"Simulating {path.get('name') or 'operation'}")
        before = heights.copy()
        told = path.get("kind") == "thread" and _thread().drilled(given[number], x, y, before, table)
        so_far = len(result.problems)
        cut.run(path, m, r, _pass_depth(steps.get(path.get("op")), path["tool"]))
        if told:                                   # (the same again, of the height map)
            result.problems[so_far:] = [p for p in result.problems[so_far:] if p["code"] not in ("flute_length", "plunge")]
            result.problems += told
        if path.get("kind") in ("engrave", "chamfer"):
            result.problems += _through(path, result, before, geometry)
        tabs.look(number, before, heights)
        own = _allowed(job, path, geometry)
        if path.get("kind") == "engrave":
            result.problems += _into_lower(path, result, before, geometry, own)
        if part.gone is not None:
            result.gone[path.get("op")] = part.gone.copy()
        found, severity = part.gouges(heights, before, own), "error"
        if found is not None and _lined(job, path) is not None:       # beyond the lines it cuts on?
            beyond = part.gouges(heights, before, _lined(job, path))
            found, severity = (found, "warning") if beyond is None else (beyond, "error")
        if own is not None:
            part.take(heights, before, own)
        if found is not None:
            depth, count, point = found
            result.problems.append(_problem(
                severity, "gouge",
                f"{path.get('name') or 'Operation'}: cuts {depth:.2f} mm into the part near x {point[0]:.1f} "
                f"y {point[1]:.1f}", path.get("op"), None, point))
    result.problems += tabs.problems(heights)
    if progress is not None:
        progress(100, "Simulated")
    return result


def _pass_depth(op, tool):
    """how deep the tool may go into the material at once by the settings of the operation; 0: no limit"""
    if not op or op.get("stepdown") is None and op.get("peck") is None:
        return 0.0
    diameter, flutes = _float(tool.get("diameter")), _float(tool.get("flute_length"))
    if op.get("kind") == "drill":
        if op.get("cycle") not in ("peck", "chip"):
            return 0.0
        return max(_float(op.get("peck")) or diameter, 0.05*diameter)
    step = _float(op.get("stepdown"))
    if not step > 0:
        step = min(1.5/_cone(tool), 0.25*diameter) if tool.get("kind") == "vbit" else 0.5*diameter
    return min(step, flutes) if flutes > 0 else step


def _thread():
    """the module of the thread mills; it needs this one itself"""
    import simplecad_cam_thread
    return simplecad_cam_thread


def _operation(job, path):
    return next((o for o in job.get("operations") or [] if o.get("uid") == path.get("op")), None) or {}


def _lined(job, path):
    """a contour of the part that is cut on its line goes into the part by definition: _Allowed with the way
    of the tool along these contours ("lines" of the toolpath) and with what the user allows, None when the
    toolpath has no such contour. A cut in there is a warning, anywhere else it is an error"""
    op = _operation(job, path)
    if op.get("kind") != "profile" or op.get("side") != "on" or not path.get("lines"):
        return None
    own = _allowed(job, path)
    return _Allowed(list(path["lines"]) + (_whole_items(path["allowed"]) if own is not None else []))


# ── cuts the user allows in the solid part ────────────────────────────────────
def _allowed(job, path, geometry=None):
    """_Allowed of a toolpath, or None. Only an operation with a sketch and a depth of the user, an engraving
    of a sketch or a chamfer can have one, whatever the toolpath says. geometry: needed for a chamfer"""
    op, items = _operation(job, path), _whole_items(path.get("allowed"))
    kind = op.get("kind")
    if not items:
        return None
    if kind == "chamfer":
        known = {}
        strips = [_strip(item, op, path["tool"], geometry, known) for item in items]
        own = _Allowed([strip for strip in strips if strip is not None], True)
        return own if own.items else None
    if not any(ref.get("kind") == "sketch" for ref in op.get("geometry") or ()):
        return None
    if kind == "engrave":                           # not deeper than its settings say (0: automatic)
        most = _float(op.get("depth" if op.get("mode") == "line" else "max_depth"))
        items = [_on_its_face(item, geometry) for item in items if most <= 0 or
                 _float(item.get("top"), math.inf) - _float(item.get("bottom"), -math.inf) <= most + 0.01]
        if op.get("mode") == "carve":
            drawn = _drawn(op, job, geometry)
        else:
            drawn = _drawn_lines(op, job, geometry, float(_wide(path["tool"], _float(op.get("depth"), 0.2))))
        if drawn is not None:
            items = [dict(item, region=(_section(item["region"]) ^ drawn).to_polygons()) for item in items]
        own = _Allowed(items, True)
        return own if own.items else None
    return _Allowed(items) if kind in ("profile", "pocket", "drill") and op.get("bottom") == "value" else None


def _whole_items(items):
    """The items of "allowed" that say all they have to; of anything else nothing may be cut."""
    if not isinstance(items, (list, tuple)):
        return []
    return [item for item in items if isinstance(item, dict) and isinstance(item.get("region"), (list, tuple)) and
            all(isinstance(loop, (list, tuple, np.ndarray)) for loop in item["region"])]


def _drawn(op, job, geometry):
    """CrossSection a V-carve must stay in, from the copy of the sketch in the job and not from the toolpath. None when
    the sketch does not tell it."""
    import manifold3d as m3
    picks, parts = defaultdict(list), []
    for ref in op.get("geometry") or ():
        if ref.get("kind") == "sketch":
            picks[ref.get("name")].append(ref)
    try:
        for name, refs in picks.items():
            loops = next(sketch for sketch in job.get("sketches") or () if sketch["name"] == name)
            meant = _meant(loops, refs)
            region = geometry.resolve({"kind": "sketch", "name": name, "loops": meant, "crossing": True}, job)["region"]
            # (contours that cross each other are cut as one area: at least it stays inside of them)
            parts += [region.cs] if region is not None else [
                geometry.resolve({"kind": "sketch", "name": name, "loops": [number]}, job)["region"].cs
                for number in meant]
    except (ValueError, LookupError, StopIteration):        # (the path has said what is wrong with it)
        return None
    return m3.CrossSection.batch_boolean(parts, m3.OpType.Add).offset(0.01, m3.JoinType.Round, 2.0, 16)


def _meant(sketch, refs):
    """Numbers of the contours that bound what the references of a V-carve to one sketch stand for. A contour leaves those directly inside it standing when it is carved itself; what was picked inside of these counts again.
    (Made anew here on purpose: an area nobody has picked must not pass because the toolpath thinks it was.)"""
    loops, own, text = sketch["loops"], set(), set()
    for ref in refs:
        loop = ref.get("loop")
        if loop == "text":
            text.update(sketch.get("text_loops") or ())
        else:
            own.update(range(len(loops)) if loop is None else [int(loop)])
    known = {}

    def look(number):
        """(does the contour bound what is carved, is the place just inside of it carved)"""
        if number not in known:
            parent = loops[number].get("parent")
            _, inside = (False, False) if parent is None else look(parent)
            bounds = number in own or number in text or inside and parent in own
            known[number] = bounds, inside != bounds
        return known[number]

    return [number for number in range(len(loops)) if look(number)[0]]


def _drawn_lines(op, job, geometry, half):
    """CrossSection of the grooves an engraving along the lines may cut, `half` mm to both sides of the lines of the
    sketches in the job; None when they do not tell it"""
    import manifold3d as m3
    bands, known = [], {sketch["name"] for sketch in job.get("sketches") or ()}
    for ref in op.get("geometry") or ():
        if ref.get("kind") == "sketch" and ref.get("name") in known:
            try:
                bands.append(geometry.line_band(ref, job).cs)
            except (ValueError, LookupError):       # (the path has said what is wrong with it and cuts nothing of it)
                continue
    if not bands:
        return None
    return m3.CrossSection.batch_boolean(bands, m3.OpType.Add).offset(half + 0.01, m3.JoinType.Round, 2.0, 64)


def _on_its_face(item, geometry):
    """The item of an engraving without the level faces that lie lower than the engraved one: a drawing that hangs over the
    edge of its face does not mean the floor of the recess beside it. "drawn" keeps the whole region."""
    top, bottom = _float(item.get("top"), math.inf), _float(item.get("bottom"), -math.inf)
    P = np.asarray(geometry.V, float)[np.asarray(geometry.T, np.int64)]
    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    level = normal[:, 2] > (1 - 1e-6)*np.maximum(np.linalg.norm(normal, axis=1), 1e-9)
    heights = np.unique(np.round(P[level][:, :, 2].mean(1), 3))
    region = _section(item["region"])
    for z in heights[(heights > bottom) & (heights < top - 0.01)].tolist():
        # (what ends within these 0.002 mm; the wider offset leaves the slivers of slopes out)
        face = geometry.section_above(z - 1e-3) - geometry.section_above(z + 1e-3)
        region = region - _thick(face, 0.02)
    return dict(item, region=region.to_polygons(), drawn=item["region"])


def _strip(item, op, tool, geometry, known):
    """A chamfer may take a strip of its own width along an upper edge of the part and no more, whatever the
    toolpath says: the item with its region held to that, None when nothing of it is left. known: a dictionary for what
    chamfers of one height have in common"""
    import manifold3d as m3
    width, top = _float(op.get("width")), _float(item.get("top"), math.inf)
    bottom = _float(item.get("bottom"), -math.inf)
    if width <= 0 or not math.isfinite(top) or bottom < top - width*_cone(tool) - 0.01:
        return None
    if top not in known:
        part = geometry.section_above(top - 1e-3)
        inner = part.offset(-width - 0.02, m3.JoinType.Round, 2.0, 64)
        # (a wall that stands on the edge is no edge)
        known[top] = part - inner - geometry.section_above(top + 2e-3)
    region = _section(item["region"]) ^ known[top]
    return None if region.is_empty() else dict(item, region=region.to_polygons())


class _Allowed:
    """Where an operation may cut into the solid part: outlines with the height it may go down to there. topped: only
    from the height "top" of the item down; what of the part stands higher there is not meant. (A pocket or a contour
    of a sketch goes through everything above it.) drawn: for every item the outlines the user has drawn"""
    def __init__(self, items, topped=False):
        self.items, self.drawn, self.topped = [], [], topped
        for item in items:
            loops, drawn = ([np.asarray(p, float).reshape(-1, 2) for p in region if len(p) >= 3]
                            for region in (item["region"], item.get("drawn", item["region"])))
            if loops:
                self.drawn.append(drawn)
                self.items.append((loops, np.concatenate(loops), np.concatenate([np.roll(p, -1, 0) for p in loops]),
                                   _float(item.get("bottom"), math.inf), item.get("tip"),
                                   _float(item.get("top"), -math.inf) if topped else math.inf))
        tops = [top for *_, top in self.items if math.isfinite(top)]
        self.levels, self.high = [bottom for _, _, _, bottom, _, _ in self.items] + tops, max(tops, default=-math.inf)

    def heights(self, x, y, surface=-math.inf):
        """lowest height allowed at the points, inf where nothing is. surface: heights of the part there, one for
        every point or one for all"""
        points, out = np.column_stack((np.ravel(x), np.ravel(y))), np.full(np.size(x), np.inf)
        surface = np.broadcast_to(np.ravel(surface), len(points))
        for _, a, b, bottom, tip, top in self.items:
            near = (points >= a.min(0)).all(1) & (points <= a.max(0)).all(1) & (surface <= top + 0.01)
            near = np.flatnonzero(near)
            near = near[_inside(points[near], a, b)] if len(near) else near
            floor = bottom
            if tip:                                 # the cone a drill leaves
                floor = bottom + np.hypot(*(points[near] - np.asarray(tip["c"], float)).T)*_float(tip.get("slope"))
            out[near] = np.minimum(out[near], floor)
        return out

    def section(self, z):
        """CrossSection of everything that may go at the height z (the tip of a drill: see _tip_depth)"""
        import manifold3d as m3                     # (the program needs it anyway)
        out = m3.CrossSection()
        for loops, _, _, bottom, _, top in self.items:
            if bottom <= z + 1e-3 and z <= top + 1e-3:
                out = out + m3.CrossSection([np.ascontiguousarray(p) for p in loops])
        if self.topped and not out.is_empty():      # (its edge is the outline of the part with other corners: a film
            out = out.offset(0.002, m3.JoinType.Miter, 2.0, 16)                    # of rounding would stay there)
        return out

    def enclosed(self, x, y):
        """which points an outline of the region runs around without being in it: what a contour cuts out"""
        points, out = np.column_stack((np.ravel(x), np.ravel(y))), np.zeros(np.size(x), dtype=bool)
        for loops, *_ in self.items:
            area = [float((p[:, 0]*np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1)*p[:, 1]).sum()) for p in loops]
            holes = [p for p, size in zip(loops, area) if size < 0]
            if holes:
                out |= _inside(points, np.concatenate(holes), np.concatenate([np.roll(p, -1, 0) for p in holes]))
        return out


class _Cleared:
    """What the operations before have really cut out of the solid part, inside of what they were
    allowed: the area under their tools, height by height. Only level moves and drilled holes count, and
    all moves of a V-bit, with the width its cone has at a height."""
    def __init__(self, earlier):
        self.earlier, levels = [], []               # (allowed, way, height, tool of a V-bit or None, radius)
        for own, m, tool in earlier:
            radius = _float(tool.get("diameter"))/2
            kind, _, a, b = m.pieces(0.005)
            if tool.get("kind") == "vbit":
                a, b, _ = _straightened(a[kind != RAPID], b[kind != RAPID])
                way, z = np.hstack((a[:, :2], b[:, :2])), np.maximum(a[:, 2], b[:, 2])
                self.earlier.append((own, way, z, tool, radius))
                if len(z):                          # its outline changes all the way up: in steps
                    low, high = math.ceil(float(z.min())/CONE_STEP), math.ceil(max(own.high, float(z.max()))/CONE_STEP)
                    levels += (np.arange(low, high + 1)*CONE_STEP).tolist() + own.levels
                continue
            flat = np.hypot(*(b[:, :2] - a[:, :2]).T)
            use = (kind != RAPID) & (np.where(flat < 1e-6, 0.0, np.abs(b[:, 2] - a[:, 2])) < 1e-6)
            z = np.minimum(a[use, 2], b[use, 2]) + (radius*_cone(tool) if tool.get("kind") == "drill" else 0.0)
            # the same way at several heights: the lowest one tells all
            way, z = np.round(np.hstack((a[use, :2], b[use, :2])), 4), np.round(z, 3)
            order = np.lexsort((z, *way.T[::-1]))
            way, z = way[order], z[order]
            first = np.r_[True, (way[1:] != way[:-1]).any(1)] if len(way) else np.zeros(0, dtype=bool)
            self.earlier.append((own, way[first], z[first], None, radius))
            levels += np.unique(z[first]).tolist() + own.levels
        self.levels = levels

    def section(self, z):
        import manifold3d as m3
        out = m3.CrossSection()
        for own, way, height, tool, radius in self.earlier:
            use, wide, side = height <= z + 1e-4, np.full(len(way), radius), np.linspace(-math.pi/2, math.pi/2, 33)
            if tool is not None:                    # as wide as at the step below: never too large
                level = math.floor(z/CONE_STEP + 1e-6)*CONE_STEP
                wide = _wide(tool, level - height)
                use, side = (height <= level + 1e-4) & (wide > 0.02), np.linspace(-math.pi/2, math.pi/2, 9)
            shapes = []
            for (ax, ay, bx, by), r in zip(way[use].tolist(), wide[use].tolist()):
                turn = side + math.atan2(by - ay, bx - ax)
                ring = r*np.column_stack((np.cos(turn), np.sin(turn)))
                shapes.append(m3.CrossSection([np.concatenate((ring + (bx, by), -ring + (ax, ay)))]))
            if shapes:
                out = out + (m3.CrossSection.batch_boolean(shapes, m3.OpType.Add) ^ own.section(z))
        return out


def _neighbours(cutting, geometry):
    """What the user lets an operation cut into the solid part - the slot beside the contour of a Profile, a
    Pocket, a hole or an engraving of a sketch - can take away what stands beside a contour of another
    operation ("keeps", see paths.generate) or, with a Profile, beside one of its own where the toolpath has
    not kept off: warns."""
    import manifold3d as m3
    out, pairs = [], set()
    for path, own in cutting:
        kind = path.get("kind")
        if own is None or kind not in ("profile", "pocket", "drill", "engrave"):
            continue
        told = kind != "profile" or any(message[1] == "neighbour" for message in path.get("messages") or ())
        others = [(other, item) for other, _ in cutting if other is not path or not told
                  for item in other.get("keeps") or ()]
        if not others:
            continue
        top = float(np.asarray(geometry.high, float)[2]) - GOUGE_TOL
        if kind == "engrave":                       # all of the drawing, at the height of the engraved face
            top = min(top, own.high - GOUGE_TOL)
            cut = own.section(top)
        else:
            cut = _Cleared([(own, _Moves(path), path["tool"])]).section(top)
        cut = cut ^ geometry.section_above(min(own.levels) + 1e-3)
        for other, item in others:
            strip = _section(item["region"])
            hit = (cut ^ strip).offset(-0.02, m3.JoinType.Miter, 2.0, 16)
            if hit.area() < 0.05:                   # (along a wall both have there is a film of rounding)
                continue
            if kind != "profile":                   # (two that run into each other are told once)
                pair = frozenset((path.get("op"), other.get("op")))
                if pair in pairs:
                    continue
                hit = _unmeant(hit, kind, own, item, strip, geometry, top)
                if hit.area() < 0.05:
                    continue
                pairs.add(pair)
            x0, y0, x1, y1 = max(hit.decompose(), key=lambda piece: piece.area()).bounds()
            x, y = (x0 + x1)/2, (y0 + y1)/2
            what, advice = {
                "profile": ("the slot beside its contour goes",
                            "Take a smaller tool, or draw the contours farther apart."),
                "pocket": ("the pocket goes",
                           "If that is not meant, draw the outline of the pocket farther away from it, or make "
                           "it smaller."),
                "drill": ("the hole goes", "If that is not meant, move the hole or take a smaller drill."),
                "engrave": ("the engraving goes", "If that is not meant, move the drawing or make it smaller.")}[kind]
            out.append(_problem(
                "warning", "neighbour", f"{path.get('name') or 'Operation'}: {what} into what "
                f"{'it' if other is path else repr(other.get('name') or 'Operation')} leaves standing beside "
                f"{item['label']}, near x {x:.1f} y {y:.1f}. {advice}", path.get("op"), None, (x, y, top)))
    return out


def _unmeant(hit, kind, own, item, strip, geometry, top):
    """The part of `hit` (what a drawn pocket or hole takes of the strip beside a contour of another operation)
    that is no step, no hole in a floor and no open side. Every opening, and every place of an outline, is
    judged by itself."""
    import manifold3d as m3
    region = own.section(top)
    grown = region.offset(AT_EDGE)
    # what stands inside of a contour may be lowered all around, as long as something of it is left: the cut has
    # to end above the floor beside it, and above the bottom of the part when that floor lies below it
    above = min(own.levels) >= max(_float(item.get("bottom"), math.inf), float(geometry.low[2])) + GOUGE_TOL
    def inside(shape):
        return not shape.is_empty() and (shape - grown).area() < 0.01*shape.area()
    if item.get("side") == "outside":
        # a pocket that comes to the outline of the part is open there; a wall it leaves beside the outline is not
        body = _filled(strip)
        rim = (region ^ body).offset(AT_EDGE) - body
        if item.get("drawn", True):                 # (a drawn outline: where the part ends there)
            rim = rim - geometry.section_above(min(own.levels) + 1e-3).offset(-AT_EDGE)
        if kind == "pocket" and not rim.is_empty():
            hit = hit - rim.offset(OPEN_REACH, m3.JoinType.Round, 2.0, 32)
        return m3.CrossSection() if above and inside(strip) else hit
    outline, out = _filled(geometry.section_above(float(geometry.low[2]) - 1.0)), m3.CrossSection()
    for opening in _section(item["contour"]).decompose():
        whole = _filled(opening)
        around = strip - whole                      # its wall, and beyond it what belongs to others
        mine = opening ^ outline
        within = not mine.is_empty() and (mine - grown).offset(-AT_EDGE).area() < 0.01     # (a step in the wider one)
        if not within and not inside(around ^ opening.offset(WALL_FAR)):
            out = out + (hit ^ around ^ whole.offset(WALL_FAR))
        for island in (whole - opening).decompose():
            if not (above and inside(strip ^ island)):
                out = out + (hit ^ island)
    return out


def _section(region):
    """CrossSection of a region of a toolpath"""
    import manifold3d as m3
    return m3.CrossSection([np.ascontiguousarray(np.asarray(p, float).reshape(-1, 2)) for p in region if len(p) >= 3])


def _thick(section, width):
    """a CrossSection without what is thinner than this; the rest keeps its true outline"""
    import manifold3d as m3
    core = section.offset(-width/2, m3.JoinType.Miter, 2.0, 16)
    return section ^ core.offset(1.5*width, m3.JoinType.Miter, 4.0, 16)


def _filled(section):
    """a CrossSection without its holes"""
    import manifold3d as m3
    loops = [np.ascontiguousarray(p) for p in section.to_polygons()]
    return m3.CrossSection([p for p in loops
                            if (p[:, 0]*np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1)*p[:, 1]).sum() > 0])


class _Eased:
    """The part without what an operation is allowed to cut and what has been cut out of it before;
    everywhere else it is the part (see PartGeometry). gone: (heights, x, y) of the simulation."""
    def __init__(self, geometry, own=None, cleared=None, gone=None):
        self.geometry, self.low, self.high = geometry, geometry.low, geometry.high
        self.parts, self.own, self.gone = [p for p in (own, cleared) if p is not None], own, gone
        self.levels = [z for p in self.parts for z in p.levels]

    def section_above(self, z):
        whole = out = self.geometry.section_above(z)
        for part in self.parts:
            out = out - part.section(z)
        if out.is_empty() or out.area() > whole.area() - 1e-9:
            return out
        # along a curved edge the outlines of the part and of the cut have other corners: slivers of a thousandth of a
        # millimetre stay between them, which no tool could leave standing
        return _thick(out, FILM)

    def top_heights(self, x, y):
        out = np.asarray(self.geometry.top_heights(x, y), float)
        if self.own is not None:
            out = np.minimum(out, self.own.heights(x, y, out).reshape(out.shape))
        if self.gone is not None:
            out = np.minimum(out, _nearest(*self.gone, np.asarray(x, float), np.asarray(y, float)))
        return out


def _nearest(heights, x, y, px, py):
    """heights of the grid at the cells nearest to the points, inf outside of it"""
    cell = x[1] - x[0] if len(x) > 1 else y[1] - y[0] if len(y) > 1 else 1.0
    j, i = np.rint((px - x[0])/cell).astype(np.int64), np.rint((py - y[0])/cell).astype(np.int64)
    good = (i >= 0) & (i < len(y)) & (j >= 0) & (j < len(x))
    return np.where(good, heights[np.where(good, i, 0), np.where(good, j, 0)], np.inf)


class _TabWatch:
    """Looks whether other operations cut into the tabs a profile leaves standing."""
    def __init__(self, toolpaths, result, low, high):
        self.result, self.names, self.tabs = result, [t.get("name") or "Operation" for t in toolpaths], []
        self.flat = result.heights.reshape(-1)
        nx, ny, cell = len(result.x), len(result.y), result.cell
        for number, path in enumerate(toolpaths):
            for tab in path.get("tabs") or ():
                # (the rim is left out: there a cell belongs to the tab or to the cut beside it)
                half, start, end = max(tab["width"]/2 - cell, 0.0), tab["from"] + cell, tab["to"] - cell
                s = np.linspace(-half, half, max(int(math.ceil(2*half/cell)), 2) + 1)
                u = np.linspace(start, end, max(int(math.ceil((end - start)/cell)), 2) + 1)
                along, across = np.asarray(tab["along"], float), np.asarray(tab["across"], float)
                p = np.asarray(tab["c"], float) + s[:, None, None]*along + u[None, :, None]*across
                j = np.rint((p[:, :, 0] - result.x[0])/cell).astype(np.int64)
                i = np.rint((p[:, :, 1] - result.y[0])/cell).astype(np.int64)
                inside = (i >= 0) & (i < ny) & (j >= 0) & (j < nx) & ((p > low[:2]) & (p < high[:2])).all(2)
                if inside.any():
                    self.tabs.append({"number": number, "op": path.get("op"), "tab": tab, "inside": inside, "s": s,
                                      "cells": np.where(inside, i*nx + j, 0), "by": [],
                                      "own": np.zeros(inside.shape, dtype=bool)})

    def look(self, number, before, heights):
        before, heights = before.reshape(-1), heights.reshape(-1)
        for item in self.tabs:
            limit = item["tab"]["top"] - GOUGE_TOL
            was, now = before[item["cells"]], heights[item["cells"]]
            cut = item["inside"] & (now < was - 1e-4) & (now < limit)
            if number == item["number"]:
                item["own"] |= cut & (was >= limit)
            elif (cut & ~item["own"]).any():
                item["by"].append(self.names[number])

    def problems(self, heights):
        out, found, total = [], defaultdict(list), defaultdict(int)
        heights, cell = heights.reshape(-1), self.result.cell
        for item in self.tabs:
            total[item["number"]] += 1
            if not item["by"]:
                continue
            tab, top = item["tab"], item["tab"]["top"]
            z = np.where(item["inside"] & ~item["own"], heights[item["cells"]], top)
            step = item["s"][1] - item["s"][0]
            # across the slot the weakest place counts
            high = max(float(np.minimum(z, top).max(0).min()) - (top - tab["height"]), 0.0)
            lost = float((z < top - GOUGE_TOL).sum(0).max())*step
            if lost <= max(1.5*cell, 0.1):
                continue
            found[item["number"]].append((min(high/max(tab["height"], 1e-9), 1 - min(lost/tab["width"], 1.0)), high,
                                          max(tab["width"] - lost, 0.0), item))
        for number, items in found.items():
            items.sort(key=lambda entry: entry[0])
            _, high, wide, item = items[0]
            tab, by = item["tab"], sorted({name for *_, other in items for name in other["by"]})
            if high < tab["height"] - GOUGE_TOL:
                left = "nothing is left of it" if high < 0.01 else f"it is only {high:.2f} mm high"
            else:
                left = f"it is only {wide:.1f} mm wide"
            x, y = tab["c"]
            out.append(_problem(
                "warning", "tabs", f"{self.names[number]}: {len(items)} of {total[number]} holding tabs end lower or narrower "
                f"than asked for ({tab['width']:g} mm wide, {tab['height']:g} mm high), because {' and '.join(by)} "
                f"cut{'s' if len(by) == 1 else ''} into them. The weakest is at x {x:.1f} y {y:.1f}: {left}.",
                item["op"], None, (x, y, tab["top"])))
        return out


class _PartHeights:
    """surface of the part at the cells, asked for only where the tools have been"""
    def __init__(self, geometry, x, y):
        self.geometry, self.x, self.y = geometry, x, y
        self.low, self.high = np.asarray(geometry.low, float), np.asarray(geometry.high, float)
        self.gone = self.own = None                 # see Simulation.gone; what the operation at hand may cut

    def take(self, heights, before, own):
        """what an operation has cut where it was allowed to is not part any more"""
        if self.gone is None:
            self.gone = np.full(heights.shape, np.inf, dtype=np.float32)
        row, column = np.nonzero(heights < before - 1e-4)
        x, y = self.x[column], self.y[row]
        floor = own.heights(x, y, np.asarray(self.geometry.top_heights(x, y), float))
        use = np.isfinite(floor)
        row, column, floor = row[use], column[use], floor[use]
        self.gone[row, column] = np.minimum(self.gone[row, column], np.maximum(heights[row, column], floor))

    def gouges(self, heights, before, own=None):
        """(depth, cells, deepest point) of what the last operation cut into the part, or None. A cell
        counts only if its neighbours show the same: at a wall one cell belongs to either side.
        own: _Allowed of the operation"""
        self.own = own
        x, y = self.x, self.y
        i0, i1 = np.searchsorted(y, (self.low[1], self.high[1]))
        j0, j1 = np.searchsorted(x, (self.low[0], self.high[0]))
        if i1 <= i0 or j1 <= j0:
            return None
        window = heights[i0:i1, j0:j1]
        row, column = np.nonzero((window < before[i0:i1, j0:j1] - 1e-4) & (window < self.high[2] - GOUGE_TOL))
        if not len(row):
            return None
        row, column = row + i0, column + j0
        z = heights[row, column].astype(float)
        deep = self._top(x[column], y[row]) - z
        bad = deep > GOUGE_TOL + 1e-4
        row, column, z, deep = row[bad], column[bad], z[bad], deep[bad]
        step = x[1] - x[0] if len(x) > 1 else y[1] - y[0] if len(y) > 1 else 1.0
        step = max(step, 0.22)                      # wider than what facets reach into a round hole (_Sections)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            if not len(row):
                return None
            deep = np.minimum(deep, self._top(x[column] + dx*step, y[row] + dy*step) - z)
            bad = deep > GOUGE_TOL + 1e-4
            row, column, z, deep = row[bad], column[bad], z[bad], deep[bad]
        if not len(row):
            return None
        k = int(np.argmax(deep))
        return float(deep[k]), len(row), (x[column[k]], y[row[k]], z[k])

    def _top(self, x, y):
        gone = None if self.gone is None else (self.gone, self.x, self.y)
        return _Eased(self.geometry, self.own, None, gone).top_heights(np.asarray(x, float), np.asarray(y, float))


class _Cut:
    """moves the tools of the operations through the height map, in the order of the program"""
    def __init__(self, result, grid, top, table, box, cancelled):
        self.result, self.grid, self.top, self.table, self.box = result, grid, top, table, box
        self.heights, self.cancelled = result.heights.reshape(-1), cancelled
        self.scratch = np.zeros(len(self.heights), dtype=np.float32)

    def run(self, path, m, radius, step=0.0):
        """step: how deep a pass of the operation may be, 0 = not checked"""
        self.path, self.m, self.found = path, m, defaultdict(list)
        self.step, self.most = step, 1.25*step + 0.1 if step > 0 else math.inf
        tool = path["tool"]
        self.radius, cell = radius, self.grid.cell
        self.wide, self.narrow = _reach(radius, cell)
        self.cone, self.drill, self.vbit = _cone(tool), tool.get("kind") == "drill", tool.get("kind") == "vbit"
        self.tip = _tip(tool)
        self.flutes, self.length = _float(tool.get("flute_length")), _float(tool.get("length"))
        self.centre = self.drill or bool(tool.get("centre_cutting"))
        kind, own, a, b = m.pieces(0.005)
        if self.drill:
            side = np.flatnonzero((kind != RAPID) & (np.hypot(*(b[:, :2] - a[:, :2]).T) >= 1e-6) &
                                  (np.minimum(a[:, 2], b[:, 2]) < self.top - 0.01))
            if len(side):
                k = side[0]
                self._note("sideways", 1.0, "a drill moves sideways in the material", own[k], b[k])
        what, keep, edges = _runs(kind, a, b, self.drill, self.top, self.vbit, not self.centre)
        what, own, a, b = what[keep], own[keep], a[keep], b[keep]
        for n, (i, j) in enumerate(zip(edges[:-1], edges[1:])):
            if not n % 50:
                _stop(self.cancelled)
            (self._rapid, self._level, self._ramp, self._down)[what[i] - 1](a[i:j], b[i:j], own[i:j])
        name = path.get("name") or "Operation"
        for code, items in self.found.items():
            items.sort(key=lambda item: -item[0])
            most = 3 if code == "rapid" else 1
            for depth, severity, text, move, point in items[:most]:
                if self.vbit and code in ("flute_length", "pass_depth"):    # (it cuts no deeper than its cone is high)
                    text += ". Take away what stands above the edge or the engraved face first: put the Face, Pocket " \
                        "or Profile that does it before this operation (a stock to leave of a Pocket stays there)"
                self.result.problems.append(_problem(severity, code, f"{name}: {text}", path.get("op"), move, point))
            if code == "rapid" and len(items) > most:
                self.result.problems.append(_problem(
                    "error", code, f"{name}: {len(items) - most} more rapid moves through material", path.get("op")))

    def _note(self, code, depth, text, own, point, severity="error"):
        self.found[code].append((float(depth), severity, text, int(self.m.index[own]), tuple(point)))

    def _rapid(self, a, b, own):
        z = float(min(a[0, 2], b[0, 2]))
        z -= 0.71*self.grid.cell*self.cone          # the tip of a drill lies between the cells
        numbers = self.grid.cover(a[:, :2], b[:, :2], self.narrow)
        point, worst = b[0], -math.inf
        if len(numbers):
            if self.vbit:                           # (along the whole way, not only where it ends)
                down = np.array([0.0, 0.0, 0.71*self.grid.cell*self.cone])
                over = self.heights[numbers] - self._under(numbers, a - down, b - down)
            else:
                over = self.heights[numbers] - self._profile(numbers, b[0], z)
            k = int(np.argmax(over))
            worst = float(over[k])
            if worst > -RAPID_GAP and np.hypot(*(b[0, :2] - a[0, :2])) > 1e-6:
                column, row = numbers[k] % self.grid.nx, numbers[k]//self.grid.nx
                point = (self.result.x[column], self.result.y[row], z)
        outside = any((p[:2] < self.box[0]).any() or (p[:2] > self.box[1]).any() for p in (a[0], b[0]))
        if outside and z < self.table:
            worst = max(worst, self.table - z)
        if worst > -RAPID_GAP:
            self._note("rapid", worst, f"a rapid move goes {worst:.2f} mm deep into the material" if worst > 0.01 else
                       "a rapid move touches the material", own[0], point)

    def _profile(self, numbers, centre, z):
        """height of the tool over the cells when its tip is at z"""
        if not self.cone:
            return z
        dx = self.result.x[numbers % self.grid.nx] - centre[0]
        dy = self.result.y[numbers//self.grid.nx] - centre[1]
        return z + np.maximum(np.minimum(np.hypot(dx, dy), self.radius) - self.tip, 0.0)*self.cone

    def _under(self, numbers, a, b):
        """height of a V-bit over the cells on its way from a to b: one for each cell, or one for all"""
        return _under_cone(self.grid.x0 + numbers % self.grid.nx*self.grid.cell,
                           self.grid.y0 + numbers//self.grid.nx*self.grid.cell, a, b, self.tip, self.cone, self.wide)

    def _deep(self, a, b, own, z):
        """material under the tool (n pieces a - b at the heights z) thicker than one pass; before it is
        taken away. Only what lies inside of the tool counts: the rim touches the walls beside the cut."""
        worst = None
        for part in self.grid.chunks(a, b, self.narrow):
            piece, numbers = self.grid.cells(a[part], b[part], self.narrow)
            if not len(piece):
                continue
            first = np.flatnonzero(np.r_[True, piece[1:] != piece[:-1]])
            deep = np.maximum.reduceat(self.heights[numbers], first) - z[part][piece[first]]
            k = int(np.argmax(deep))
            if deep[k] > self.most and (worst is None or deep[k] > worst[0]):
                worst = float(deep[k]), int(piece[first[k]]) + part.start
        if worst is not None:
            self._too_deep(worst[0], own[worst[1]], (*b[worst[1]], z[worst[1]]))

    def _too_deep(self, deep, own, point):
        self._note("pass_depth", deep, f"goes {deep:.2f} mm deep into the material at once, a pass may be "
                   f"{self.step:g} mm deep", own, point)

    def _level(self, a, b, own):
        z = float(a[0, 2])
        a, b, own = _thin(a[:, :2], b[:, :2], own, 0.5*self.grid.cell)
        self._walls(a, b, own, np.full(len(a), z), self.grid.cover)
        numbers = self.grid.cover(a, b, self.wide)
        if len(numbers) and float(self.heights[numbers].max()) - z > self.most:
            self._deep(a, b, own, np.full(len(a), z))
        self.heights[numbers] = np.minimum(self.heights[numbers], z)

    def _sweep(self, a, b, own):
        """a V-bit along any way: exact heights, whatever the size of the cells"""
        a, b, first = _straightened(a, b)
        own, low = own[first], np.minimum(a[:, 2], b[:, 2])
        self._walls(a[:, :2], b[:, :2], own, low, None)
        radius = np.minimum(self.wide, self.tip + (self.top - low)/self.cone + 0.01)    # as wide as what it cuts
        for part in self.grid.chunks(a, b, radius, 2_000_000):
            _stop(self.cancelled)
            p, q = a[part], b[part]
            piece, numbers = self.grid.cells(p[:, :2], q[:, :2], radius[part])
            if len(piece):
                # (float32 as the map, else a flank that touches a surface would seem to cut it)
                z = self._under(numbers, p[piece], q[piece]).astype(np.float32)
                self._engage(piece, numbers, z, p, q, own[part])

    def _engage(self, piece, numbers, z, a, b, own):
        """Cuts the cells (of the pieces a - b in their order) down to z and looks how deep the tool goes into the
        material at once. Where that seems too deep the first half of the way is cut before the second is looked at."""
        if self.most < math.inf:
            deep = self.heights[numbers] - z
            if float(deep.max()) > self.most:
                first, last = int(piece[0]), int(piece[-1])
                if last > first:
                    middle = int(np.searchsorted(piece, (first + last + 1)//2))
                    for half in (slice(middle), slice(middle, None)):
                        self._engage(piece[half], numbers[half], z[half], a, b, own)
                    return
                # (at the rim a cell belongs to the wall beside the cut)
                p, d = a[first, :2], b[first, :2] - a[first, :2]
                x, y = self.result.x[numbers % self.grid.nx] - p[0], self.result.y[numbers//self.grid.nx] - p[1]
                t = np.clip((x*d[0] + y*d[1])/max(float(d @ d), 1e-30), 0.0, 1.0)
                deep = float(deep[np.hypot(x - t*d[0], y - t*d[1]) <= self.narrow].max(initial=0.0))
                if deep > self.most:
                    self._too_deep(deep, own[first], b[first])
        np.minimum.at(self.heights, numbers, z)

    def _ramp(self, a, b, own):
        if self.vbit:
            self._sweep(a, b, own)
            return
        a, b, own = _thin(a, b, own, 0.5*self.grid.cell)
        if not self.drill and self.top - float(np.minimum(a[:, 2], b[:, 2]).min()) > self.most:
            edges = _turns(a, b, self.step)
            for i, j in zip(edges[:-1], edges[1:]):
                self._deep(a[i:j, :2], b[i:j, :2], own[i:j], b[i:j, 2])
                self._ramp_down(a[i:j], b[i:j], own[i:j])
            return
        self._ramp_down(a, b, own)

    def _ramp_down(self, a, b, own):
        a, b, z, piece, _, _, steps = _stairs(a, b, self.radius*self.cone if self.drill else 0.0)
        own = own[piece]
        if steps is not None:
            groups = [(level*0.02, steps == level) for level in np.unique(steps).tolist()]
            for level, use in groups:
                numbers = self.grid.cover(a[use, :2], b[use, :2], self.wide)
                self.heights[numbers] = np.minimum(self.heights[numbers], level)
                _stop(self.cancelled)
            for level, use in groups:
                self._walls(a[use, :2], b[use, :2], own[use], np.full(int(use.sum()), level), self.grid.cover)
            return
        order = np.argsort(-z, kind="stable")       # of several pieces over a cell the lowest is the last
        a, b, z, own = a[order], b[order], z[order], own[order]
        for part in self.grid.chunks(a, b, self.wide):
            piece, numbers = self.grid.cells(a[part, :2], b[part, :2], self.wide)
            self.scratch[numbers] = z[part][piece]
            self.heights[numbers] = np.minimum(self.heights[numbers], self.scratch[numbers])
            _stop(self.cancelled)
        self._walls(a[:, :2], b[:, :2], own, z, None)

    def _down(self, a, b, own):
        if np.hypot(*(b[0, :2] - a[0, :2])) > 1e-6:         # steeper than 45 degrees
            self._plunge(b, own)
            self._ramp(a, b, own)
            return
        z = float(b[0, 2])
        self._plunge(b, own)
        self._walls(b[:, :2], b[:, :2], own, np.array([z]), self.grid.cover)
        numbers = self.grid.cover(b[:, :2], b[:, :2], self.narrow)
        if self.most < math.inf and len(numbers):
            over = self.heights[numbers] - self._profile(numbers, b[0], z)
            if float(over.max()) > self.most:
                self._too_deep(float(over.max()), own[0], b[0])
        numbers = self.grid.cover(b[:, :2], b[:, :2], self.wide)
        self.heights[numbers] = np.minimum(self.heights[numbers], self._profile(numbers, b[0], z))

    def _plunge(self, b, own):
        """the middle of a tool without centre cutting must not be pressed into the material"""
        if self.centre:
            return
        z = float(b[0, 2])
        middle = min(0.3*self.radius, self.tip) if self.vbit else 0.3*self.radius       # what does not cut
        numbers = self.grid.cover(b[:, :2], b[:, :2], max(middle, 0.72*self.grid.cell))
        deep = float(self.heights[numbers].max()) - z if len(numbers) else 0.0
        if deep > PLUNGE_LIMIT + 1e-3:
            self._note("plunge", deep + 1000.0, f"plunges {deep:.2f} mm straight down with a tool that does not cut "
                       "at its centre", own[0], b[0])
        elif deep > 0.02:
            self._note("plunge", deep, f"goes {deep:.2f} mm straight down with a tool that does not cut at its centre",
                       own[0], b[0], "warning")

    def _walls(self, a, b, own, z, cover):
        """material beside or in front of the tool higher than its flutes, or under its holder"""
        bottom = float(z.min())
        for limit, radius, code, text in (
                (self.flutes, self.wide + 1.05*self.grid.cell, "flute_length",
                 "the material beside the tool is {0:.2f} mm high, the flutes are only {1:g} mm long"),
                (self.length, max(HOLDER_RADIUS, self.wide), "stick_out",
                 "the tool goes {0:.2f} mm deep, it sticks out only {1:g} mm")):
            limit_z = limit + 0.02
            if limit <= 0 or self.top - bottom <= limit_z:
                continue
            if cover is not None:                   # one level: the highest cell, and the move next to it
                numbers = cover(a, b, radius)
                if not len(numbers):
                    continue
                cell = numbers[int(np.argmax(self.heights[numbers]))]
                deep = float(self.heights[cell]) - bottom
                if deep > limit_z:
                    p = np.array([self.result.x[cell % self.grid.nx], self.result.y[cell//self.grid.nx]])
                    d = b - a
                    t = np.clip(((p - a)*d).sum(1)/np.maximum((d*d).sum(1), 1e-30), 0.0, 1.0)
                    n = int(np.argmin(((a + d*t[:, None] - p)**2).sum(1)))
                    self._note(code, deep, text.format(deep, limit), own[n], (*b[n], z[n]))
                continue
            low = z < self.top - limit_z
            a, b, own, z = a[low], b[low], own[low], z[low]
            for part in self.grid.chunks(a, b, radius):
                piece, numbers = self.grid.cells(a[part], b[part], radius)
                if not len(piece):
                    continue
                first = np.flatnonzero(np.r_[True, piece[1:] != piece[:-1]])
                deep = np.maximum.reduceat(self.heights[numbers], first) - z[part][piece[first]]
                k = int(np.argmax(deep))
                if deep[k] > limit_z:
                    n = piece[first[k]] + part.start
                    self._note(code, deep[k], text.format(float(deep[k]), limit), own[n], (*b[n], z[n]))


# ── exact test of the tool against the part ───────────────────────────────────
class _Sections:
    """outlines of everything of the part above a height. The projection of a prismatic part changes
    only at its faces, so all heights between two faces share one outline."""
    def __init__(self, geometry):
        self.geometry, self.cache = geometry, {}
        V, T = np.asarray(geometry.V, float).reshape(-1, 3), np.asarray(geometry.T, np.int64).reshape(-1, 3)
        z = np.round(V[:, 2], 3)
        self.z = np.unique(z) if len(z) else np.zeros(1)
        self.sloped = np.zeros(max(len(self.z) - 1, 0), dtype=bool)
        self.flats = self.z[-1:]                    # heights with a level face
        if len(T):
            P = V[T]
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            span = np.sort(z[T], axis=1)
            tilted = np.abs(n[:, 2]) > 1e-4*np.maximum(np.linalg.norm(n, axis=1), 1e-30)
            tilted &= span[:, 2] - span[:, 0] > 0.0021
            i, j = np.searchsorted(self.z, span[tilted, 0]), np.searchsorted(self.z, span[tilted, 2])
            count = np.zeros(len(self.z) + 1, dtype=np.int64)
            np.add.at(count, i, 1); np.add.at(count, j, -1)
            self.sloped = np.cumsum(count)[:len(self.z) - 1] > 0
            self.flats = np.unique(span[span[:, 2] - span[:, 0] <= 0.0021, 2])

    def eased(self, geometry):
        """the same for an _Eased part: its outline changes at the bottoms of the cuts as well"""
        out = copy.copy(self)
        out.geometry, out.cache = geometry, {}
        if len(self.z) > 1:
            more = np.round(np.asarray(geometry.levels, float), 3)
            more = more[(more > self.z[0]) & (more < self.z[-1])]
            out.z, out.flats = np.union1d(self.z, more), np.union1d(self.flats, more)
            out.sloped = self.sloped[np.searchsorted(self.z, out.z[:-1], side="right") - 1]
        return out

    def keys(self, z, step):
        """for every height the one its outline is taken at (nan: above the part). Between sloped faces
        rounded up to step, so that the outline is never larger than the true one; step 0 = exactly."""
        slab = np.searchsorted(self.z, z, side="right") - 1
        out = np.full(len(z), np.nan)
        if len(self.z) < 2:
            return out
        inside = z < self.z[-1]
        slab = np.clip(slab, 0, len(self.z) - 2)
        low, high = self.z[slab], self.z[slab + 1]
        out[inside] = ((low + high)/2)[inside]
        exact = inside & self.sloped[slab]
        value = np.ceil(z/step - 1e-9)*step if step else z
        value = np.maximum(np.minimum(value, high - np.minimum(0.0005, (high - low)/2)), low)
        out[exact] = value[exact]
        return np.round(out, 5)

    def edges(self, z):
        """edges of the outline: start a, end b (material on the left) and slack: by how much a hole of
        the mesh is narrower there than the round one it stands for"""
        if z in self.cache:
            return self.cache[z]
        section = self.geometry.section_above(z)
        starts, ends, slacks = [], [], []
        for p in section.to_polygons():
            p = np.asarray(p, float).reshape(-1, 2)
            p = p[np.hypot(*(p - np.roll(p, 1, 0)).T) > 1e-6]
            if len(p) < 3:
                continue
            q = np.roll(p, -1, 0)
            d = q - p
            length = np.hypot(d[:, 0], d[:, 1])
            before = np.roll(d, 1, 0)
            turn = np.arctan2(before[:, 0]*d[:, 1] - before[:, 1]*d[:, 0], (before*d).sum(1))    # at p
            after = np.roll(turn, -1)
            curved = (turn < -1e-3) & (after < -1e-3) & (np.minimum(turn, after) > -math.radians(37))
            # (a straight wall between two rounded corners is not a chord: its neighbours are much shorter)
            chord = np.minimum(length, 1.6*np.maximum(np.roll(length, 1), np.roll(length, -1)))
            slacks.append(np.where(curved, np.minimum(chord*np.maximum(-turn, -after)/8, 0.2), 0.0))
            starts.append(p); ends.append(q)
        if starts:
            found = np.concatenate(starts), np.concatenate(ends), np.concatenate(slacks)
        else:
            found = np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        self.cache[z] = found
        return found


def _spread(count):
    """(own, part) of count[k] items for every k"""
    own = np.repeat(np.arange(len(count)), count)
    return own, np.arange(len(own)) - np.repeat(np.cumsum(count) - count, count)


def _blocks(count, most=3_000_000):
    """slices of items whose counts add up to about most"""
    cuts = np.flatnonzero(np.diff(np.floor(np.cumsum(count)/most))) + 1
    edges = [0, *cuts.tolist(), len(count)]
    return [slice(i, j) for i, j in zip(edges[:-1], edges[1:]) if j > i]


def _inside(points, a, b):
    """which points are inside the outline (even-odd)"""
    order = np.argsort(points[:, 1], kind="stable")
    x, y = points[order, 0], points[order, 1]
    first = np.searchsorted(y, np.minimum(a[:, 1], b[:, 1]), side="left")
    last = np.searchsorted(y, np.maximum(a[:, 1], b[:, 1]), side="left")
    crossings = np.zeros(len(points), dtype=np.int64)
    count = last - first
    for part in _blocks(count):
        own, k = _spread(count[part])
        own = own + part.start
        k = k + first[own]
        t = (y[k] - a[own, 1])/(b[own, 1] - a[own, 1])
        right = a[own, 0] + t*(b[own, 0] - a[own, 0]) > x[k]
        crossings += np.bincount(k[right], minlength=len(points))
    out = np.zeros(len(points), dtype=bool)
    out[order] = crossings % 2 == 1
    return out


def _depths(points, a, b, slack, radius):
    """how far a tool of the radius (one, or one for each) at the points reaches over the outline (0: not at all)"""
    deep = np.zeros(len(points))
    if not len(a) or not len(points):
        return deep
    each, radius = radius, float(np.max(radius))
    low = points.min(0) - radius
    size = max(radius, 0.5)
    pieces = np.maximum(np.ceil(np.hypot(*(b - a).T)/size), 1).astype(np.int64)
    own, part = _spread(pieces)
    d = (b - a)[own]/pieces[own][:, None]
    p = a[own] + d*part[:, None]
    q = p + d
    slack = slack[own]
    nx = int((points[:, 0].max() - low[0])//size) + 1
    cell = ((points - low)//size).astype(np.int64)
    ny = int(cell[:, 1].max()) + 1
    number = cell[:, 1]*nx + cell[:, 0]
    order = np.argsort(number, kind="stable")
    number = number[order]
    # every piece meets the points of the cells its surroundings touch; cells of a row are neighbours
    i0 = np.floor((np.minimum(p, q) - radius - low)/size).astype(np.int64)
    i1 = np.floor((np.maximum(p, q) + radius - low)/size).astype(np.int64)
    good = (i1[:, 0] >= 0) & (i0[:, 0] < nx) & (i1[:, 1] >= 0) & (i0[:, 1] < ny)
    p, d, slack, i0, i1 = p[good], d[good], slack[good], np.maximum(i0[good], 0), np.minimum(i1[good], (nx-1, ny-1))
    own, row = _spread(i1[:, 1] - i0[:, 1] + 1)
    row = (row + i0[own, 1])*nx
    first = np.searchsorted(number, row + i0[own, 0], side="left")
    last = np.searchsorted(number, row + i1[own, 0], side="right")
    long = np.maximum((d*d).sum(1), 1e-30)
    count = last - first
    result = np.zeros(len(points))
    for block in _blocks(count):
        o, k = _spread(count[block])
        if not len(o):
            continue
        k = k + first[block][o]
        o = own[block][o]
        k = order[k]
        w = points[k] - p[o]
        t = np.clip((w*d[o]).sum(1)/long[o], 0.0, 1.0)
        w -= d[o]*t[:, None]
        reach = (each if np.ndim(each) == 0 else each[k]) - np.sqrt((w*w).sum(1)) - slack[o]
        hit = reach > 0
        k, reach = k[hit], reach[hit]
        sort = np.argsort(reach, kind="stable")     # the largest is written last
        value = np.zeros(len(points)); value[k[sort]] = reach[sort]
        np.maximum(result, value, out=result)
    return result


def _over_outline(points, tip, geometry, outline, radius):
    """How far a tool with this radius (one, or one for each) at the points (n, 3) reaches over the outline of
    the part (see _Sections.edges). Where its middle is inside of that: how deep the lowest point of the part of the
    tool that is as wide, `tip` above its end, is in the part; at least 2*GOUGE_TOL, and a few places tell."""
    p, q, slack = outline
    deep, inside = _depths(points[:, :2], p, q, slack, radius), _inside(points[:, :2], p, q)
    if inside.any():
        deep[inside] = 2*GOUGE_TOL
        some = np.flatnonzero(inside)
        some = some[::max(len(some)//500, 1)]
        over = np.asarray(geometry.top_heights(points[some, 0], points[some, 1]), float) - points[some, 2] - tip
        deep[some] = np.maximum(np.where(np.isfinite(over), over, 0.0), 2*GOUGE_TOL)
    return deep


def _straightened(a, b, tol=STRAIGHT, most=400):
    """Runs of pieces a - b (n, 3) that are as good as straight, heights included, as one piece each: (start, end,
    first piece of each). No joint is farther than tol from the piece it is in, and no run longer than `most`."""
    n = len(a)
    if n < 3:
        return a, b, np.arange(n)
    goes_on = np.r_[False, np.abs(a[1:] - b[:-1]).max(1) < 1e-9]
    first, size = np.arange(n), 1
    while size < most and len(first) > 1:           # every run with the one after it, the double of it, ..
        second, ends = first[1::2], np.r_[first[1:], n][1::2]
        start = first[::2][:len(second)]
        own, part = _spread(ends - start)
        joint, p, d = start[own] + part, a[start], b[ends - 1] - a[start]
        w = a[joint] - p[own]
        t = np.clip((w*d[own]).sum(1)/np.maximum((d*d).sum(1), 1e-30)[own], 0.0, 1.0)
        w -= d[own]*t[:, None]
        bad = ((w*w).sum(1) > tol*tol) | (part > 0) & ~goes_on[joint]
        apart = np.zeros(len(start), dtype=bool)
        apart[own[bad]] = True
        if apart.all():
            break
        keep = np.ones(len(first), dtype=bool)
        keep[1::2] = apart
        first, size = first[keep], 2*size
    return a[first], b[np.r_[first[1:], n] - 1], first


def _cone_levels(sections, lowest):
    """Heights at which a V-bit is compared with the part, upwards, and the keys of the outlines there. The disc of the
    cone and the outline of the part both change evenly between two levels of the part, so it is enough to look
    just below every level; between sloped faces also in steps, for a tip that ends there."""
    z = sections.z
    levels = z[1:] - np.minimum(0.0005, np.diff(z)/2) if len(z) > 1 else z
    if sections.sloped.any():
        low = max(float(z[0]), lowest)
        step = max(0.1, (float(z[-1]) - low)/100)
        steps = np.arange(math.ceil(low/step), math.floor(float(z[-1])/step) + 1)*step
        slab = np.clip(np.searchsorted(z, steps, side="right") - 1, 0, len(z) - 2)
        if (levels > lowest).sum() > 200:           # a curved part has a level for every row of its facets
            levels = sections.flats - 0.0005
        levels = np.unique(np.round(np.concatenate((levels, steps[sections.sloped[slab]])), 5))
    levels = levels[levels > lowest]
    keys = sections.keys(levels, 0)
    return [(level, key) for level, key in zip(levels.tolist(), keys.tolist()) if math.isfinite(key)]


def _cone_gouges(path, m, geometry, sections, cancelled=None):
    """_gouges for a V-bit: at every height above its tip the tool is a disc as wide as the cone is there"""
    tool = path["tool"]
    radius, cone, tip = _float(tool.get("diameter"))/2, _cone(tool), _tip(tool)
    kind, own, a, b = m.pieces(0.003)
    low, high = np.asarray(geometry.low, float), np.asarray(geometry.high, float)
    near = np.minimum(a[:, 2], b[:, 2]) < high[2] - GOUGE_TOL
    near &= (np.minimum(a[:, :2], b[:, :2]) < high[:2] + radius).all(1)
    near &= (np.maximum(a[:, :2], b[:, :2]) > low[:2] - radius).all(1)
    keep = np.flatnonzero(near)
    if not len(keep):
        return None
    a, b, first = _straightened(a[keep], b[keep])
    own, lowest = own[keep][first], np.minimum(a[:, 2], b[:, 2])
    # as in _gouges, with the width of the cone at the next level face above the tip: a corner of that is what can be
    # passed between two places
    above = np.searchsorted(sections.flats, lowest + GOUGE_TOL, side="right")
    above = np.where(above < len(sections.flats), sections.flats[np.minimum(above, len(sections.flats) - 1)], high[2])
    step = np.clip(np.sqrt(8*_wide(tool, above - lowest)*0.01), 0.05, 0.5)
    flat, dz = np.hypot(*(b[:, :2] - a[:, :2]).T), np.abs(b[:, 2] - a[:, 2])
    count = np.maximum(np.ceil(flat/step), np.where(flat > 1e-3, np.ceil(dz/0.1), 1)).astype(np.int64)
    levels = _cone_levels(sections, float(lowest.min()))
    worst = (GOUGE_TOL + 1e-4, None, None)
    for block in _blocks(np.maximum(count, 1) + 1, 1_000_000):
        n = np.maximum(count[block], 1)
        piece, part = _spread(n + 1)
        t = (part/n[piece])[:, None]
        piece = piece + block.start
        points = a[piece] + (b[piece] - a[piece])*t
        lower = np.where((a[piece, 2] < b[piece, 2])[:, None], a[piece], b[piece])
        points = np.where((flat[piece] <= 1e-6)[:, None], lower, points)        # straight down: the lowest point
        _, first = np.unique(np.round(points, 3), axis=0, return_index=True)
        points, piece = points[first], piece[first]
        before = -math.inf
        for level, key in levels:
            _stop(cancelled)
            # above the cone the tool gets no wider and the part no larger: the first level there is the last to ask
            use = np.flatnonzero((level - points[:, 2] > GOUGE_TOL) & (before - points[:, 2] < (radius - tip)*cone))
            before, outline = level, sections.edges(key)
            if not len(outline[0]) or not len(use):
                continue
            deep = _over_outline(points[use], 0.0, geometry, outline, _wide(tool, level - points[use, 2]))
            k = int(np.argmax(deep))
            if deep[k] > worst[0]:
                worst = (float(deep[k]), piece[use[k]], points[use[k]])
    if worst[1] is None:
        return None
    return _problem("error", "gouge",
                    f"{path.get('name') or 'Operation'}: cuts {worst[0]:.2f} mm into the part near "
                    f"x {worst[2][0]:.1f} y {worst[2][1]:.1f}",
                    path.get("op"), m.index[own[worst[1]]], worst[2])


def _gouges(path, m, geometry, sections, cancelled=None):
    """exact test of one toolpath against the part: the problem of its deepest cut into the part, or None"""
    if path["tool"].get("kind") == "vbit":
        return _cone_gouges(path, m, geometry, sections, cancelled)
    tool, radius = path["tool"], _float(path["tool"].get("diameter"))/2
    kind, own, a, b = m.pieces(0.005)
    drill, tip = tool.get("kind") == "drill", radius*_cone(tool)
    low, high = np.asarray(geometry.low, float), np.asarray(geometry.high, float)
    lowest = np.minimum(a[:, 2], b[:, 2])
    near = lowest < high[2] - GOUGE_TOL
    near &= (np.minimum(a[:, :2], b[:, :2]) < high[:2] + radius).all(1)
    near &= (np.maximum(a[:, :2], b[:, :2]) > low[:2] - radius).all(1)
    keep = np.flatnonzero(near)
    if not len(keep):
        return None
    a, b, own = a[keep], b[keep], own[keep]
    step = min(math.sqrt(8*radius*0.01), 0.5)       # misses at most 0.01 mm of a corner between two points
    flat, dz = np.hypot(*(b[:, :2] - a[:, :2]).T), np.abs(b[:, 2] - a[:, 2])
    count = np.maximum(np.ceil(flat/step), np.where(flat > 1e-3, np.ceil(dz/0.1), 1)).astype(np.int64)
    worst = (GOUGE_TOL + 1e-4, None, None)
    for block in _blocks(np.maximum(count, 1) + 1, 1_000_000):
        _stop(cancelled)
        n = np.maximum(count[block], 1)
        piece, part = _spread(n + 1)
        t = (part/n[piece])[:, None]
        piece = piece + block.start
        points = a[piece] + (b[piece] - a[piece])*t
        level = dz[piece] < 1e-6
        lower = np.where((a[piece, 2] < b[piece, 2])[:, None], a[piece], b[piece])
        points = np.where((flat[piece] <= 1e-6)[:, None], lower, points)        # straight down: the lowest point
        if drill:                                   # full diameter above the tip, then the tip itself
            found = _tip_depth(points, geometry, radius, tip)
            k = int(np.argmax(found))
            if found[k] > worst[0]:
                worst = (float(found[k]), piece[k], points[k])
        z = points[:, 2] + tip + GOUGE_TOL
        keys = np.where(level, sections.keys(z, 0), sections.keys(z, 0.1))
        exact = np.unique(keys[np.isfinite(keys)])
        if len(exact) > 400:                        # a long ramp over a curved part: coarser heights
            keys = np.where(level & (len(np.unique(keys[level])) <= 400), keys,
                            sections.keys(z, (high[2] - low[2])/200))
            exact = np.unique(keys[np.isfinite(keys)])
        for key in exact:
            _stop(cancelled)
            use = np.flatnonzero(keys == key)
            outline = sections.edges(float(key))
            if not len(outline[0]):
                continue
            # tiny moves give many samples of nearly the same place
            _, first = np.unique(np.round(points[use, :2], 3), axis=0, return_index=True)
            use = use[first]
            deep = _over_outline(points[use], tip, geometry, outline, radius)
            k = int(np.argmax(deep))
            if deep[k] > worst[0]:
                worst = (float(deep[k]), piece[use[k]], points[use[k]])
    if worst[1] is None:
        return None
    return _problem("error", "gouge",
                    f"{path.get('name') or 'Operation'}: cuts {worst[0]:.2f} mm into the part near "
                    f"x {worst[2][0]:.1f} y {worst[2][1]:.1f}",
                    path.get("op"), m.index[own[worst[1]]], worst[2])


def _tip_depth(points, geometry, radius, tip):
    """how deep the tip of a drill goes into the part at the points (the lowest one of every place)"""
    out = np.zeros(len(points))
    place = np.round(points[:, :2], 3)
    order = np.lexsort((points[:, 2], place[:, 1], place[:, 0]))
    first = np.r_[True, (place[order][1:] != place[order][:-1]).any(1)]
    use = order[first]
    inner = max(radius - 0.25, 0.6*radius)          # the wall is checked with the outline
    side = np.linspace(-inner, inner, 2*max(int(math.ceil(inner/0.3)), 3) + 1)
    x, y = (c.ravel() for c in np.meshgrid(side, side))
    r = np.hypot(x, y)
    spots = np.column_stack((x, y, r*tip/radius))[r <= inner*(1 + 1e-9)]
    for i in range(0, len(use), 2000):
        k = use[i:i+2000]
        x = (points[k, 0][:, None] + spots[None, :, 0]).ravel()
        y = (points[k, 1][:, None] + spots[None, :, 1]).ravel()
        over = np.asarray(geometry.top_heights(x, y), float).reshape(len(k), -1) - points[k, 2][:, None] - \
            spots[None, :, 2]
        out[k] = np.maximum(np.where(np.isfinite(over), over, 0.0).max(1), 0.0)
    return out


# ── chamfers and engravings ───────────────────────────────────────────────────
def _rims_below(path, simulation, before, geometry):
    """Places at the rims of hollows below a cut, in between the cells of the map: (points (n, 2), heights the tool
    leaves there). A cell beside the rim knows nothing of the hollow, and at the next one the cone is higher again by
    more than what has to stay. Only of places where it matters."""
    heights, cell = simulation.heights, simulation.cell
    cut, lowest = heights < before - 1e-4, heights.astype(float)
    if not cut.any():
        return np.zeros((0, 2)), np.zeros(0)
    for axis in (0, 1):                             # the lowest height of a cell and of those around it
        for grid, better in ((cut, np.logical_or), (lowest, np.minimum)):
            padded = np.concatenate((grid.take([0], axis), grid, grid.take([-1], axis)), axis)
            one, two = (padded.take(range(k, k + grid.shape[axis]), axis) for k in (0, 2))
            grid[...] = better(better(one, two), grid)
    row, column = np.nonzero(cut)
    spots = np.column_stack((simulation.x[column], simulation.y[row]))
    under = np.asarray(geometry.ceiling_heights(*spots.T), float)
    use = np.isfinite(under) & (lowest[row, column] - under < LEFT_BELOW)
    # the corners of the hollows as well: they lie between the places on their straight rims
    V, T = np.asarray(geometry.V, float), np.asarray(geometry.T, np.int64)
    normal = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    corners = V[np.unique(T[normal[:, 2] < 0])]
    corners = corners[corners[:, 2] > float(geometry.low[2]) + 1e-3, :2]
    points = np.concatenate([corners + shift for shift in ((0, 0), (0.005, 0), (-0.005, 0), (0, 0.005), (0, -0.005))] +
                            [corners + shift for shift in 1.25*EDGE_FILM*AROUND])
    j, i = np.rint((points[:, 0] - simulation.x[0])/cell), np.rint((points[:, 1] - simulation.y[0])/cell)
    known = (i >= 0) & (j >= 0) & (i < cut.shape[0]) & (j < cut.shape[1])
    points, i, j = points[known], i[known].astype(np.int64), j[known].astype(np.int64)
    found = [points[cut[i, j]]]
    spots, under = spots[use], under[use]
    for step in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)) if len(spots) else ():
        there = spots + np.array(step)*cell
        beside = np.asarray(geometry.ceiling_heights(*there.T), float)
        rim = np.flatnonzero(beside < under - 0.02)
        # (beside the part there is no height at all: then the hollow is open there and the lip ends)
        half = np.where(np.isfinite(beside), (beside + under)/2, under - 1.0)[rim]
        near, far = np.zeros(len(rim)), np.ones(len(rim))   # of the way: still over the hollow, not any more
        for _ in range(8):
            middle = (near + far)/2
            place = spots[rim] + (there - spots)[rim]*middle[:, None]
            over = np.asarray(geometry.ceiling_heights(*place.T), float) >= half
            near, far = np.where(over, middle, near), np.where(over, far, middle)
        place = spots[rim] + (there - spots)[rim]*near[:, None]
        # (where the rim lies in the film of _edge_film, the hollow counts from the end of that on)
        found += [place, place - np.array(step)/math.hypot(*step)*1.25*EDGE_FILM]
    points = np.unique(np.round(np.concatenate(found), 4), axis=0)
    kind, _, a, b = _Moves(path).pieces(0.003)
    a, b = a[kind != RAPID], b[kind != RAPID]
    if not len(points) or not len(a):
        return points[:0], np.zeros(0)
    return points, _surface_below(points, *_straightened(a, b)[:2], path["tool"])


def _edge_film(x, y, under, geometry):
    """Which places lie less than EDGE_FILM beside an edge the part ends at, while it goes on below them only further
    in? A wall that is a hair off upright lies over nothing there: that is no roof, and the chamfer takes it all."""
    out = np.zeros(len(x), bool)
    for step in EDGE_FILM*AROUND:
        beside = np.asarray(geometry.top_heights(x + step[0], y + step[1]), float)
        out |= ~(beside > under + 1e-3)
    return out


def _runs_out(x, y, under, geometry):
    """Which places lie beside an edge the part ends at, over a side that leans inwards below it by up to 60 degrees?
    The material always runs out there to the edge: that is the shape of the part and no thin layer."""
    out = np.zeros(len(x), bool)
    for step in LEFT_BELOW*AROUND:
        beside = np.asarray(geometry.top_heights(x + step[0], y + step[1]), float)
        inside = np.asarray(geometry.ceiling_heights(x - step[0], y - step[1]), float)
        out |= ~(beside > under + 1e-3) & (inside < under - LEFT_BELOW/2)
    return out


def _through(path, simulation, before, geometry):
    """How much of the part an engraving or a chamfer leaves below what it has cut out of it, everywhere the tool was
    and not only below its middle. before: heights of the stock before the operation; it has to be the last one the
    simulation has cut, a later one may go deeper there."""
    op, name = path.get("op"), path.get("name") or "Operation"
    heights, chamfer = simulation.heights, path.get("kind") == "chamfer"
    row, column = np.nonzero((heights < before - 1e-4) & (heights < float(np.asarray(geometry.high, float)[2]) - 0.01))
    if not len(row):
        return []
    x, y, z = simulation.x[column], simulation.y[row], heights[row, column].astype(float)
    points, reached = _rims_below(path, simulation, before, geometry)
    x, y, z = np.r_[x, points[:, 0]], np.r_[y, points[:, 1]], np.r_[z, reached]
    top, under = (np.asarray(surface(x, y), float) for surface in (geometry.top_heights, geometry.ceiling_heights))
    # (a chamfer the part has may come down to a sharp edge: only what is cut out of the part counts)
    left = np.where(np.isfinite(top) & np.isfinite(under) & (z < top - GOUGE_TOL), z - under, np.inf)
    low = np.flatnonzero(left < 0.05)
    if chamfer and len(low):
        left[low[_edge_film(x[low], y[low], under[low], geometry)]] = np.inf
    thin = np.flatnonzero((left >= 0.05) & (left < LEFT_BELOW))
    if chamfer and len(thin):
        left[thin[_runs_out(x[thin], y[thin], under[thin], geometry)]] = np.inf
    k = int(np.argmin(left))
    point = (x[k], y[k], z[k])
    if left[k] < 0.05:
        return [_problem("error", "through", f"{name}: goes through the part, which is only "
                         f"{max(top[k] - under[k], 0.0):.2f} mm thick there, near x {x[k]:.1f} y {y[k]:.1f}. Take "
                         f"{'a smaller Width, or pick the edges without that place' if chamfer else 'less depth'}.",
                         op, None, point)]
    if left[k] < LEFT_BELOW - 1e-3:                         # (the path leaves exactly so much: rounding is no fault)
        return [_problem("warning", "through", f"{name}: leaves only {left[k]:.2f} mm of the part below it"
                         f"{', a layer that breaks easily. Take a smaller Width' if chamfer else ''}.",
                         op, None, point)]
    return []


def _into_lower(path, simulation, before, geometry, own):
    """A drawing that hangs over the edge of the engraved face cuts into what lies lower beside it, a rounded edge or a
    slope: asks when that is more than a little. (Lower level faces are no matter of asking, see _on_its_face.) before: see
    _through, own: _Allowed of the operation"""
    heights = simulation.heights
    row, column = np.nonzero(heights < before - 1e-4)
    if own is None or not len(row):
        return []
    x, y, z = simulation.x[column], simulation.y[row], heights[row, column].astype(float)
    top = np.asarray(geometry.top_heights(x, y), float)
    deep = np.zeros(len(x))
    for loops, a, b, _, _, face in own.items:
        lower = np.flatnonzero(np.isfinite(top) & (top < face - GOUGE_TOL) & (top - z > INTO_LOWER))
        lower = lower[_inside(np.column_stack((x[lower], y[lower])), a, b)] if len(lower) else lower
        deep[lower] = (top - z)[lower]
    if not deep.any():
        return []
    k = int(np.argmax(deep))
    return [_problem("warning", "lower", f"{path.get('name') or 'Operation'}: cuts up to {deep[k]:.2f} mm deep into the "
                     f"surface beside the engraved face that lies lower, near x {x[k]:.1f} y {y[k]:.1f}. If that is not "
                     "meant, move the drawing or make it smaller.", path.get("op"), None, (x[k], y[k], z[k]))]


def _engraved(path, m, geometry):
    """What an engraving can do wrong besides a gouge and what _through and _less find: beside the part, in the air"""
    out, op, name = [], path.get("op"), path.get("name") or "Operation"
    kind, move, a, b = m.pieces(0.02)
    use = (kind != RAPID) & (np.minimum(a[:, 2], b[:, 2]) < float(geometry.stock_high[2]) - 0.01)
    a, b, move = a[use], b[use], move[use]
    if not len(a):
        return out
    # of several passes over a place the lowest one counts
    count = np.maximum(np.ceil(np.sqrt(((b - a)**2).sum(1))/SPOTS), 1).astype(np.int64)
    piece, part = _spread(count)
    points, move = a[piece] + (b[piece] - a[piece])*((part + 1.0)/count[piece])[:, None], move[piece]
    order = np.argsort(points[:, 2], kind="stable")
    _, first = np.unique(np.round(points[order, :2]/SPOTS), axis=0, return_index=True)
    points, move = points[order[first]], move[order[first]]
    top = np.asarray(geometry.top_heights(points[:, 0], points[:, 1]), float)
    told = any(message[1] == "blocked" for message in path.get("messages") or ())      # (said with the length)
    beside = ~np.isfinite(top)
    share = float(beside.mean())
    if share > (0.98 if told else 0.05):
        k = int(np.argmax(beside))
        what = "lies beside the part and not on it" if share > 0.98 else f"{100*share:.0f} % of it lies beside the part"
        out.append(_problem("error" if share > 0.98 else "warning", "beside", f"{name}: {what}. Move the drawing or "
                            "choose another one.", op, m.index[move[k]], points[k]))
    air = np.isfinite(top) & (points[:, 2] > top + 0.005)
    share = float(air.mean())
    if share > (0.98 if told else 0.05):
        k = int(np.argmax(air))
        advice = "Choose the height of the face it lies on." if share > 0.5 else \
            "It crosses a lower place there, or it does not lie at the height of its face."
        out.append(_problem("error" if share > 0.98 else "warning", "air", f"{name}: {100*share:.0f} % of it stays "
                            f"above the surface of the part and leaves nothing there. {advice}", op, m.index[move[k]],
                            points[k]))
    return out


def _surface_below(points, a, b, tool):
    """height of what a V-bit leaves at points (n, 2) when its tip goes the straight ways a - b (n, 3): exact, inf
    where it does not come"""
    out = np.full(len(points), np.inf)
    radius, cone, tip = _float(tool.get("diameter"))/2, _cone(tool), _tip(tool)
    low, high = np.minimum(a[:, :2], b[:, :2]) - radius, np.maximum(a[:, :2], b[:, :2]) + radius
    for k in range(0, len(points), 64):             # (points in a row lie near each other)
        p = points[k:k+64]
        near = np.flatnonzero((high >= p.min(0)).all(1) & (low <= p.max(0)).all(1))
        for i in range(0, len(near), 20000):
            way = near[i:i+20000]
            z = _under_cone(p[:, :1], p[:, 1:], a[way], b[way], tip, cone, radius)
            out[k:k+64] = np.minimum(out[k:k+64], z.min(1))
    return out


def _spots(loop):
    """points along an outline at the middle of pieces of at most SPOTS: (points, length each stands for, directions to
    the left there)"""
    p = np.asarray(loop, float).reshape(-1, 2)
    d = np.roll(p, -1, 0) - p
    size = np.hypot(*d.T)
    p, d, size = p[size > 1e-6], d[size > 1e-6], size[size > 1e-6]
    count = np.maximum(np.ceil(size/SPOTS), 1).astype(np.int64)
    piece, part = _spread(count)
    left = np.column_stack((-d[:, 1], d[:, 0]))/size[:, None]
    return p[piece] + d[piece]*((part + 0.5)/count[piece])[:, None], (size/count)[piece], left[piece]


def _inside_groove(region, top, bottom, tool):
    """Places a hair inside of the lines of a V-carve, with the height the tool has to come down to there: (points,
    length each stands for, heights). How far inside goes by the groove and by the stroke: a narrow groove beside the
    line does not come farther in, and in the thinnest letter the other line is near."""
    cone, a = _cone(tool), [np.asarray(loop, float).reshape(-1, 2) for loop in region if len(loop) >= 3]
    if not a:
        return []
    spots, size, normals = (np.concatenate(some) for some in zip(*map(_spots, a)))
    a, b = np.concatenate(a), np.concatenate([np.roll(p, -1, 0) for p in a])
    a, b = a[(a != b).any(1)], b[(a != b).any(1)]
    left = np.column_stack((a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]))/np.hypot(*(b - a).T)[:, None]
    most = min(0.1, 0.5*float(_wide(tool, top - bottom)))
    out = []
    for k in range(0, len(spots), 256):
        p, n = spots[k:k+256], normals[k:k+256]
        p = p + n*np.minimum(most, 0.25*_across(p, n, a, b, left, 8*most, 0.0))[:, None]
        near = (np.maximum(a, b) >= p.min(0) - most).all(1) & (np.minimum(a, b) <= p.max(0) + most).all(1)
        d, w = (b - a)[near], p[:, None] - a[near]
        t = np.clip((w*d).sum(2)/(d*d).sum(1), 0.0, 1.0)
        aside = np.sqrt(((w - d*t[:, :, None])**2).sum(2)).min(1, initial=most)          # (less in a corner)
        # a third of what a sharp groove would have there
        out.append((p, size[k:k+256], top - 0.35*np.minimum(aside*cone, top - bottom)))
    return out


def _inside_strip(region, top, width, tool, geometry):
    """The same for a chamfer: in the middle of the width that is asked for, along the edge of the part, with a quarter
    of its height missing."""
    line = [np.asarray(loop, float).reshape(-1, 2) for loop in geometry.section_above(top - 1e-3).to_polygons()]
    strip = [np.asarray(loop, float).reshape(-1, 2) for loop in region if len(loop) >= 3]
    if not line or not strip:
        return []
    points, size, normals = (np.concatenate(some) for some in zip(*map(_spots, line)))
    a, b = np.concatenate(strip), np.concatenate([np.roll(p, -1, 0) for p in strip])
    here = _inside(points + normals*min(0.01, 0.1*width), a, b)      # (the strip begins at this edge ...)
    points = points + normals*0.5*width
    here &= _inside(points, a, b)                   # (... and at a thin wall it does not come from the other one)
    return [(points[here], size[here], np.full(int(here.sum()), top - 0.25*width*_cone(tool)))] if here.any() else []


def _less(path, m, geometry, width):
    """Does the groove of a V-carve reach the lines of the drawing, does a chamfer get its width? Reckoned from the way
    of the tool, not from the map of the stock: a deburring is narrower than a cell of that. So a path made for
    another tool shows as well. width: of a chamfer, as it is asked for"""
    name, tool, chamfer = path.get("name") or "Operation", path["tool"], path.get("kind") == "chamfer"
    told = any(message[1] == "blocked" for message in path.get("messages") or ())
    if tool.get("kind") != "vbit" or told and not chamfer:
        return []
    found = []                                      # (points, length each stands for, heights it has to come down to)
    for item in _whole_items(path.get("allowed")):
        top, bottom = _float(item.get("top")), _float(item.get("bottom"))
        if chamfer:
            found += _inside_strip(item["region"], top, width, tool, geometry)
        elif item.get("groove"):
            found += _inside_groove(item["region"], top, bottom, tool)
    if not found:
        return []
    points, length, limits = (np.concatenate(some) for some in zip(*found))
    kind, _, a, b = m.pieces(0.003)
    use = (kind != RAPID) & (np.minimum(a[:, 2], b[:, 2]) < limits.max(initial=-math.inf))
    less = np.ones(len(points), dtype=bool)         # (a tool that only rubs over the surface reaches nothing)
    if use.any():
        less = _surface_below(points, *_straightened(a[use], b[use])[:2], tool) > limits
    share, k = float(length[less].sum()/length.sum()), int(np.argmax(less))
    if share <= (0.15 if chamfer else 0.10):
        return []
    severity = "warning"
    if chamfer:
        text = f"the chamfer gets narrower than asked for in {100*share:.0f} % of its length."
    else:
        text = f"does not reach {100*share:.0f} % of the drawn outline"
        deep = max(_float(item.get("top")) for item in _whole_items(path["allowed"])) - b[kind != RAPID, 2].min(initial=math.inf)
        if share > 0.8 and deep < SCRATCH:
            severity, text = "error", f"{text}: next to nothing would be engraved."
        else:
            text += ": the letters get thinner there."
        if _tip(tool) > 0:                          # (a wider angle or more depth is no help in thin strokes)
            text += f" The flat tip of the tool is {2*_tip(tool):.3g} mm wide: a tool with a smaller tip reaches more."
    return [_problem(severity, "outline", f"{name}: {text}", path.get("op"), None, (*points[k], limits[k]))]


def _thin_walls(cutting, geometry):
    """Two chamfers on the two sides of a wall that meet make it lower than it is drawn, whichever operations cut
    them: at every edge that is cut the way straight across the wall is asked for. cutting: (toolpath, _Allowed)"""
    import manifold3d as m3
    out, levels = [], defaultdict(list)
    for path, own in cutting:
        for loops, _, _, bottom, _, top in own.items if own is not None else ():
            levels[round(top, 3)].append((path, _section(loops), (top - bottom)/_cone(path["tool"])))
    for top, items in levels.items():
        strips = m3.CrossSection.batch_boolean([strip for _, strip, _ in items], m3.OpType.Add)
        far = 0.1 + 2*max(width for *_, width in items)
        outline = [np.asarray(loop, float).reshape(-1, 2) for loop in geometry.section_above(top - 1e-3).to_polygons()]
        outline = [p for p in outline if len(p) > 2]
        if not outline or strips.is_empty():
            continue
        a, b = np.concatenate(outline), np.concatenate([np.roll(p, -1, 0) for p in outline])
        size = np.hypot(*(b - a).T)
        a, b, size = a[size > 1e-6], b[size > 1e-6], size[size > 1e-6]
        d = b - a
        inward = np.column_stack((-d[:, 1], d[:, 0]))/size[:, None]             # (material on the left)
        count = np.ceil(size/0.5).astype(np.int64)
        piece, part = _spread(count)
        points, normals = a[piece] + d[piece]*((part + 0.5)/count[piece])[:, None], inward[piece]
        edges = [np.asarray(loop, float).reshape(-1, 2) for loop in strips.to_polygons()]
        c, e = np.concatenate(edges), np.concatenate([np.roll(p, -1, 0) for p in edges])
        cut = _inside(points + 0.01*normals, c, e)
        points, normals = points[cut], normals[cut]
        for k in range(0, len(points), 256):
            p, n = points[k:k+256], normals[k:k+256]
            thick = _across(p, n, a, b, inward, far)
            some = np.flatnonzero(np.isfinite(thick))
            if not len(some):
                continue
            along = thick[some][:, None]*np.linspace(0.02, 0.98, 25)
            spots = p[some][:, None] + n[some][:, None]*along[:, :, None]
            gone = _inside(spots.reshape(-1, 2), c, e).reshape(len(some), -1).all(1)
            if not gone.any():
                continue
            i = some[int(np.argmax(gone))]
            place = _section([np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*0.1 + p[i] + n[i]*0.02])
            by = [path for path, strip, _ in items if not (strip ^ place).is_empty()] or [path for path, *_ in items]
            out.append(_problem(
                "warning", "thin", f"{by[-1].get('name') or 'Operation'}: the wall near x {p[i, 0]:.1f} "
                f"y {p[i, 1]:.1f} is only {thick[i]:.2f} mm thick: its chamfers take all of its top away, it gets "
                "lower. Take a smaller Width.", by[-1].get("op"), None, (*p[i], top)))
            break                                   # (one place of a height is enough)
    return out


def _across(points, normals, a, b, inward, far, facing=-0.9):
    """way from the points straight into the material (along the normals) to an edge a - b of the outline that looks
    the other way (inward: normals of the edges into the material; facing: largest cosine between the two); inf when
    there is none nearer than far"""
    near = (np.maximum(a, b) >= points.min(0) - far).all(1) & (np.minimum(a, b) <= points.max(0) + far).all(1)
    a, d, inward = a[near], (b - a)[near], inward[near]
    w, nx, ny = a[None] - points[:, None], normals[:, :1], normals[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = nx*d[:, 1] - ny*d[:, 0]
        t = (w[:, :, 0]*d[:, 1] - w[:, :, 1]*d[:, 0])/cross                     # on the way across, in mm
        u = (w[:, :, 0]*ny - w[:, :, 1]*nx)/cross                               # on the edge, 0 .. 1
    hit = (np.abs(cross) > 1e-12) & (t > 0.01) & (t < far) & (u >= -1e-6) & (u <= 1 + 1e-6)
    return np.where(hit & (normals @ inward.T < facing), t, np.inf).min(1, initial=np.inf)


# ── all checks ────────────────────────────────────────────────────────────────
def check(job, toolpaths, geometry, progress=None, cancelled=None, keys=None):
    """everything that is wrong with the toolpaths and the programs made of them, errors first. An empty
    list or only warnings: the programs may be written. keys: {operation uid: key its toolpath should
    have now} finds outdated toolpaths (paths.operation_key; this module does not know how it is made)."""
    out, operations = [], [op for op in job.get("operations") or [] if op.get("enabled", True)]
    given = _active(job, toolpaths)
    say = progress if progress is not None else lambda percent, text: None
    say(0, "Checking the toolpaths")
    low, high = np.asarray(geometry.stock_low, float), np.asarray(geometry.stock_high, float)
    origin, (_, retract_z) = stock_origin(job, low, high), _heights(job, high[2])
    machine, setup = job.get("machine") or {}, job.get("setup") or {}
    # job
    if not operations:
        out.append(_problem("error", "nothing", "There is no enabled operation"))
    mills = [op for op in operations if _laser(op) is None]
    beam = next((module for module in map(_laser, operations) if module is not None), None)
    if machine.get("kind") == "laser":
        for op in mills:
            out.append(_problem("error", "laser", f"{op.get('name') or 'Operation'}: the machine '{machine.get('name', '')}' has "
                                "only a laser and cannot mill", op.get("uid")))
    have = defaultdict(int)
    for path in given:
        have[path.get("op")] += 1
    names = {op.get("uid"): op.get("name") or "Operation" for op in operations}
    for uid, name in names.items():
        if not have[uid]:
            out.append(_problem("error", "missing", f"{name}: no toolpath is calculated", uid))
        elif have[uid] > 1:
            out.append(_problem("error", "toolpath", f"{name}: has more than one toolpath", uid))
    clearance, retract = _float(setup.get("clearance"), 10.0), _float(setup.get("retract"), 2.0)
    if not mills:
        pass                                       # (a laser does not go up and down)
    elif clearance <= 0 or retract <= 0:
        out.append(_problem("error", "clearance", "The clearance and retract heights must be above the stock"))
    elif min(clearance, retract) < 0.5:
        out.append(_problem("warning", "retract",
                            f"Rapid moves pass only {min(clearance, retract):g} mm above the stock"))
    if (origin < low - 0.01).any() or (origin > high + 0.01).any():
        out.append(_problem("warning", "origin", "The work origin is outside of the stock", None, None, origin))
    if mills and _float(machine.get("spinup")) <= 0:
        out.append(_problem("warning", "spinup", "The machine profile has no time for the spindle to run up: the tool "
                            "can reach the material before the spindle turns fast enough. Enter the seconds it needs"))
    # toolpaths
    usable, cutting, burning = True, [], []
    for path in given:
        op, name = path.get("op"), path.get("name") or names.get(path.get("op")) or "Operation"
        messages = path.get("messages") or ()
        for message in messages:
            if message[0] in ("error", "warning"):
                out.append(_problem(message[0], message[1], str(message[2]), op))
        if op not in names:
            out.append(_problem("error", "outdated", f"{name}: the toolpath belongs to no operation of the job", op))
        if keys is not None and op in keys and keys[op] != path.get("key"):
            out.append(_problem("error", "outdated", f"{name}: the toolpath is outdated", op))
        elif _tool_changed(job, path):
            out.append(_problem("error", "outdated",
                                f"{name}: the tool was changed after the toolpath was calculated", op))
        if not path.get("moves"):
            if not any(message[0] == "error" for message in messages):
                out.append(_problem("warning", "empty", f"{name}: the operation cuts nothing", op))
            continue
        if _laser(path) is not None:
            found = beam.faults(path) if beam is not None else []
            out += found
            usable &= not found
            burning.append(path)
            continue
        faults, good = _toolpath_faults(path, retract_z)
        out += faults
        usable &= good and _float(path.get("speed")) > 0
        if good:
            cutting.append(path)
            out += _limits(path, machine, name, low[2])
    if beam is not None:
        out += beam.order_problems(operations, given) + beam.machine_problems(machine)
    if not usable:
        return _sorted(out)
    if not cutting and not burning:
        if not any(p["severity"] == "error" for p in out):
            out.append(_problem("error", "nothing", "There is nothing to cut"))
        return _sorted(out)
    # the text, run like the machine does
    say(5, "Checking the G-code")
    written, dark = [], []
    for program in programs(job, cutting + burning, geometry):
        _stop(cancelled)
        if program.get("laser"):
            found, done = beam.check_text(job, program, origin)
            out += found
            dark.append(done)
            continue
        done = interpret(program["text"])
        out += compare(job, done, program["toolpaths"], origin, high[2])
        written.append(done)
        longest = max(map(len, program["text"].split("\n")))
        if longest > LINE_LENGTH:
            out.append(_problem("error", "program", f"A line of the G-code has {longest} characters"))
    out += _travel(machine, written, dark)
    if not cutting:
        say(100, "Checked")
        return _sorted(out)
    # stock and part
    _stop(cancelled)
    for path in cutting:
        if path.get("kind") == "thread" or path["tool"].get("kind") == "thread":
            out += _thread().problems(path, job, geometry)
    simulation = simulate(job, cutting, geometry, None, lambda p, t: say(20 + int(0.5*p), t), cancelled)
    cutting = [_thread().seen(path) if path.get("kind") == "thread" else path for path in cutting]
    out += _loose_parts(job, cutting, geometry, simulation)
    sections, exact, earlier = _Sections(geometry), [], []
    allowed = [_allowed(job, path, geometry) for path in cutting]
    for number, path in enumerate(cutting):
        say(70 + int(30*number/len(cutting)), f"Checking {path.get('name') or 'operation'} against the part")
        m, own = _Moves(path), allowed[number]
        def gouge(ease):
            part = geometry if ease is None else _Eased(geometry, ease)
            found = _gouges(path, m, part, sections if ease is None else sections.eased(part), cancelled)
            if found is not None and earlier:       # is that place gone already?
                gone = simulation.gone.get(path.get("op"))
                part = _Eased(geometry, ease, _Cleared(earlier),
                              None if gone is None else (gone, simulation.x, simulation.y))
                found = _gouges(path, m, part, sections.eased(part), cancelled)
            return found
        # (a thread has its own test, which knows the shape of the tooth: see problems of simplecad_cam_thread)
        found = gouge(own) if path.get("kind") != "thread" else None
        if found is not None and _lined(job, path) is not None:       # beyond the lines it cuts on?
            found = gouge(_lined(job, path)) or dict(found, severity="warning")
        if found is not None:
            exact.append(found)
        if own is not None:
            earlier.append((own, m, path["tool"]))
        if path.get("kind") in ("engrave", "chamfer"):
            out += _less(path, m, geometry, _float(_operation(job, path).get("width")))
        if path.get("kind") == "engrave":
            out += _engraved(path, m, geometry)
    out += _thin_walls([pair for pair in zip(cutting, allowed) if pair[0].get("kind") == "chamfer"], geometry)
    out += _neighbours(list(zip(cutting, allowed)), geometry)
    gouged = {p["op"] for p in exact}
    out += exact + [p for p in simulation.problems if p["code"] != "gouge" or p["op"] not in gouged]
    say(100, "Checked")
    return _sorted(out)


def _pieces(mask):
    """number of the connected piece for every cell of a mask, -1 outside of it"""
    rows, columns = mask.shape
    line = np.zeros((rows, columns + 2), dtype=np.int8)
    line[:, 1:-1] = mask
    step = np.diff(line, axis=1)
    row, first = np.nonzero(step == 1)              # runs of cells, row by row
    _, end = np.nonzero(step == -1)
    out = np.full(mask.shape, -1, dtype=np.int64)
    if not len(row):
        return out
    # runs of neighbouring rows that share a column
    wide = columns + 2
    low = np.searchsorted(row*wide + end, (row + 1)*wide + first, side="right")
    high = np.searchsorted(row*wide + first, (row + 1)*wide + end, side="left")
    count = np.maximum(high - low, 0)
    a = np.repeat(np.arange(len(row)), count)
    b = np.arange(len(a)) - np.repeat(np.cumsum(count) - count, count) + low[a]
    label = np.arange(len(row))
    while len(a):
        least = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, label[a], least); np.minimum.at(new, label[b], least)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    size = end - first
    out[mask] = np.repeat(label, size)
    return out


def _loose_parts(job, cutting, geometry, simulation):
    """Where tabs were asked for, everything of the part has to hang together with stock at the edge at the
    end; whatever has cut the bridges, the rest of the program runs with a loose part."""
    profiles = {op.get("uid"): op for op in job.get("operations") or []
                if op.get("kind") == "profile" and op.get("side") != "inside"}
    if not any(_float((op.get("tabs") or {}).get("count")) > 0 for op in profiles.values()):
        return []
    low, high = np.asarray(geometry.stock_low, float), np.asarray(geometry.stock_high, float)
    floor, part_low = float(low[2]), float(np.asarray(geometry.low, float)[2])
    through = []                                    # (operation, points of the cuts through the part, radius)
    for path in cutting:
        if path.get("op") in profiles:
            m = _Moves(path)
            deep = (m.kind != RAPID) & (m.b[:, 2] < max(part_low, floor) + 0.05)
            if deep.any():
                through.append((profiles[path["op"]], np.concatenate((m.a[deep, :2], m.b[deep, :2])),
                                _float(path["tool"].get("diameter"))/2))
    if not through or part_low > floor + 0.05:      # a bottom of stock is left under everything
        return []
    j0, j1 = np.searchsorted(simulation.x, (low[0], high[0]))
    i0, i1 = np.searchsorted(simulation.y, (low[1], high[1]))
    heights, x, y, cell = simulation.heights[i0:i1, j0:j1], simulation.x[j0:j1], simulation.y[i0:i1], simulation.cell
    if min(heights.shape, default=0) < 3:
        return []
    solid = heights > floor + 0.05
    # the part on a coarser grid, and one that is certainly larger
    skip = max(int(math.ceil(math.sqrt(heights.size/200000))), 1)
    gx, gy = np.meshgrid(x[::skip], y[::skip])
    part = np.isfinite(np.asarray(geometry.top_heights(gx.ravel(), gy.ravel()), float)).reshape(gx.shape)
    cuts = [_allowed(job, path) for path in cutting if any(op.get("uid") == path.get("op") for op, _, _ in through)]
    if all(own is not None for own in cuts):        # cut out of the solid part: the rest of it is the frame
        part &= np.any([own.enclosed(gx.ravel(), gy.ravel()) for own in cuts], axis=0).reshape(gx.shape)
    large = part.copy()
    for _ in range(2):
        near = large.copy()
        near[1:] |= large[:-1]; near[:-1] |= large[1:]
        near[:, 1:] |= large[:, :-1]; near[:, :-1] |= large[:, 1:]
        large = near
    large = np.repeat(np.repeat(large, skip, 0), skip, 1)[:heights.shape[0], :heights.shape[1]]
    # stock as high as it was, at least about a millimetre wide, large enough and at the edge
    surface = float(high[2])
    for path in cutting:
        surface = _faced(path, surface)
    frame = (heights > surface - 0.05) & ~large
    for _ in range(max(int(round(0.5/cell)), 1)):
        less = frame.copy()
        less[1:] &= frame[:-1]; less[:-1] &= frame[1:]
        less[:, 1:] &= frame[:, :-1]; less[:, :-1] &= frame[:, 1:]
        frame = less
    label = _pieces(frame)
    size = np.bincount(label[frame], minlength=1)*cell*cell
    edge = np.unique(np.concatenate((label[0], label[-1], label[:, 0], label[:, -1])))
    least = max(5.0, math.pi*max(r for _, _, r in through)**2)
    good = [k for k in edge.tolist() if k >= 0 and size[k] >= least]
    whole = _pieces(solid)
    held = set(np.unique(whole[np.isin(label, good)]).tolist()) if good else set()
    own = whole[::skip, ::skip]
    own = np.where(part, own, -1)
    out = []
    numbers, counts = np.unique(own[own >= 0], return_counts=True)
    for number, count in zip(numbers.tolist(), counts.tolist()):
        if number in held or count*(skip*cell)**2 < 2.0:
            continue
        inside = own == number
        px, py = gx[inside], gy[inside]
        around = [((points[:, 0] > px.min() - 2*r - 1) & (points[:, 0] < px.max() + 2*r + 1) &
                   (points[:, 1] > py.min() - 2*r - 1) & (points[:, 1] < py.max() + 2*r + 1)).sum()
                  for _, points, r in through]
        op = through[int(np.argmax(around))][0]
        if not max(around) or _float((op.get("tabs") or {}).get("count")) <= 0:
            continue                                # cut free without tabs: that was asked for
        if any(m[0] == "error" and m[1] == "tabs" for path in cutting if path.get("op") == op.get("uid")
               for m in path.get("messages") or ()):
            continue                                # said already
        k = int(np.argmin((px - px.mean())**2 + (py - py.mean())**2))
        out.append(_problem("error", "loose", f"{op.get('name') or 'Operation'}: the part at x {px[k]:.1f} y {py[k]:.1f} is "
                            "loose at the end, no tab connects it with the stock at the edge. Make the stock larger, use "
                            "more or higher tabs, or a smaller tool", op.get("uid"), None,
                            (px[k], py[k], float(np.asarray(geometry.high, float)[2]))))
    return out[:5]


def _sorted(problems):
    rank = {"error": 0, "warning": 1}
    return sorted(problems, key=lambda p: rank.get(p["severity"], 2))


def _tool_changed(job, path):
    """the tool of the toolpath is not the one of the job any more"""
    tool = path.get("tool") or {}
    now = next((t for t in job.get("tools") or [] if t.get("uid") and t.get("uid") == tool.get("uid")), None)
    if now is None:
        return False
    if now.get("kind") != tool.get("kind"):
        return True
    same = {"diameter": 0.0, "flute_length": 0.0, "length": 0.0}
    same.update({"drill": {"tip_angle": 118.0}, "vbit": {"tip_angle": 90.0, "tip_width": 0.0},
                 "thread": {"tip_angle": 60.0, "tip_width": 0.0, "pitch": 0.0, "neck": 0.0, "shank": 0.0, "reach": 0.0}}.get(
                     now.get("kind"), {}))
    return any(abs(_float(now.get(key), value) - _float(tool.get(key), value)) > 1e-9 for key, value in same.items())


def _limits(path, machine, name, bottom):
    """warnings about feed, speed, depth and missing data of the tool"""
    out, op, tool = [], path.get("op"), path.get("tool") or {}
    m = _Moves(path)
    told = any(message[1] == "limit" for message in path.get("messages") or ())    # said by the toolpath itself
    speed, most, least = _float(path.get("speed")), _float(machine.get("max_speed")), _float(machine.get("min_speed"))
    if 0 < most < speed - 0.5 and not told:
        out.append(_problem("warning", "speed_capped",
                            f"{name}: {speed:.0f} rpm is limited to {most:.0f} rpm by the machine", op))
    if 0 < speed < least - 0.5 and not told:
        out.append(_problem("warning", "speed_low", f"{name}: {speed:.0f} rpm is below the lowest speed of the spindle "
                            f"({least:.0f} rpm)", op))
    most = _float(machine.get("max_feed"))
    fast = np.flatnonzero(m.feed > most + 0.5) if most > 0 else ()
    if len(fast):
        out.append(_problem("warning", "feed_capped", f"{name}: {m.feed.max():.0f} mm/min is limited to "
                            f"{most:.0f} mm/min by the machine", op, m.index[fast[0]]))
    most = _float(machine.get("max_plunge"))
    if most > 0:
        d = m.b - m.a
        length = np.sqrt((d*d).sum(1))
        length[m.arcs] = np.hypot(length[m.arcs], m.r0[m.arcs]*m.sweep[m.arcs])
        down = np.where(m.kind == RAPID, 0.0, -d[:, 2]*m.feed/np.maximum(length, 1e-9))
        if len(down) and down.max() > most + 0.5:
            out.append(_problem("warning", "feed_capped", f"{name}: goes down with {down.max():.0f} mm/min, the "
                                f"machine allows {most:.0f} mm/min", op, m.index[int(np.argmax(down))]))
    for key, text in (("flute_length", "flute length"), ("length", "stick-out length")):
        if _float(tool.get(key)) <= 0:
            out.append(_problem("warning", "tool_data",
                                f"{name}: the {text} of the tool is not known and not checked", op))
    if len(m.kind):
        k = int(np.argmin(m.b[:, 2]))
        deep = float(bottom - m.b[k, 2])
        if deep > TABLE_LIMIT + 1e-6:
            out.append(_problem("warning", "table", f"{name}: cuts {deep:.2f} mm below the stock, into the table", op,
                                m.index[k], m.b[k]))
    return out


def _travel(machine, written, lasers=()):
    """the work stays where it is, so all programs together have to fit in X and Y; Z is set for every tool. lasers: programs
    that do not move in Z"""
    travel = [_float(c) for c in (list(machine.get("travel") or []) + [0, 0, 0])[:3]]
    out, spans = [], []
    for program in (*written, *lasers):
        if not program.moves:
            continue
        points = np.array([m[1] for m in program.moves] + [m[2] for m in program.moves], float)
        first = len(spans)
        for code, a, b, arc, *_ in program.moves:
            if arc is None:
                continue
            cx, cy, ccw, sweep = arc                # the quarter points the arc passes
            r, start = math.hypot(a[0]-cx, a[1]-cy), math.atan2(a[1]-cy, a[0]-cx)
            for q in range(4):
                turn = (q*math.pi/2 - start if ccw else start - q*math.pi/2) % (2*math.pi)
                if turn < sweep:
                    p = (cx + r*math.cos(q*math.pi/2), cy + r*math.sin(q*math.pi/2))
                    spans.append((p[0], p[1], a[2], p[0], p[1], a[2]))
        spans.append((*points.min(0), *points.max(0)))
        if any(program is other for other in lasers):
            spans[first:] = [(x0, y0, math.nan, x1, y1, math.nan) for x0, y0, _, x1, y1, _ in spans[first:]]
    if not spans:
        return out
    spans = np.array(spans)
    if not written:
        spans[:, [2, 5]] = 0.0
    need = [float(np.nanmax(spans[:, k + 3]) - np.nanmin(spans[:, k])) for k in (0, 1, 2)]
    for axis, (size, most) in enumerate(zip(need, travel)):
        if most <= 0:
            out.append(_problem("warning", "travel_unknown",
                                f"The {'XYZ'[axis]} travel of the machine is not known and not checked"))
        elif size > most + 1e-6:
            out.append(_problem("error", "travel", f"The program needs {size:.1f} mm in {'XYZ'[axis]}, the machine has "
                                f"{most:g} mm"))
    return out


# ── time ──────────────────────────────────────────────────────────────────────
def run_time(job, toolpaths, geometry):
    """(seconds of all programs, {operation uid: seconds}): speed profile of every move with the
    acceleration of the machine and the corner speed of GRBL, spindle run-up and dwells. Changing the
    tool by hand is not included."""
    machine = job.get("machine") or {}
    top = float(geometry.stock_high[2])
    clearance = _heights(job, top)[0]
    spinup = max(_float(machine.get("spinup")), 0.0)
    out, total, position, last = defaultdict(float), 0.0, None, None
    for path in [t for t in _active(job, toolpaths) if t.get("moves")]:
        m = _Moves(path)
        x, y, z = (float(c) for c in path["start"])
        beam, before = _laser(path) is not None, last is not None and _laser(last) is not None
        ways = [(position, (*position[:2], clearance))] if position is not None else []
        if position is not None and _same_tool(last["tool"], path["tool"]):
            ways.append(((*position[:2], clearance), (x, y, clearance)))
        ways.append(((x, y, clearance), (x, y, z)))
        if beam and (before or last is None):       # (it stays at its height, see build_timeline of the window)
            ways = [(position, (x, y, z))] if before and _same_tool(last["tool"], path["tool"]) else []
        seconds = _seconds(m, machine, ways)
        if beam:
            pass
        elif last is None or not _same_tool(last["tool"], path["tool"]) or last["speed"] != path["speed"]:
            seconds += spinup
        out[path.get("op")] += seconds
        total += seconds
        position, last = (tuple(m.b[-1]) if len(m.kind) else (x, y, z)), path
    if position is not None and _laser(last) is None:
        rate = _float(machine.get("rapid_z")) or _float(machine.get("rapid")) or 1000.0
        total += abs(clearance - position[2])/rate*60.0
    return float(total), {op: float(seconds) for op, seconds in out.items()}


def _seconds(m, machine, ways):
    """time of the rapid ways to the start and the moves of a toolpath"""
    use, length, first, last, peak, acceleration = _speeds(m, machine, ways)
    waits = sum(m.dwells.values())
    if not acceleration:
        return float((length/peak)[use].sum()) + waits
    length, first, last, peak = length[use], first[use], last[use], peak[use]
    ramps = (2*peak - np.sqrt(first) - np.sqrt(last))/acceleration
    even = np.maximum(length - (2*peak*peak - first - last)/(2*acceleration), 0.0)/peak
    return float((ramps + even).sum()) + waits


def _speeds(m, machine, ways):
    """How the machine drives the rapid ways to the start and then the moves of a toolpath: (which have a
    length, length in mm, square of the speed at the start and at the end, highest speed in mm/s, acceleration in
    mm/s2 or 0 when it is not known: then the speed never changes)"""
    n = len(ways)
    a = np.concatenate((np.array([w[0] for w in ways], float).reshape(n, 3), m.a))
    b = np.concatenate((np.array([w[1] for w in ways], float).reshape(n, 3), m.b))
    kind = np.r_[np.zeros(n, dtype=np.int8), m.kind]
    feed = np.r_[np.zeros(n), m.feed]
    d = b - a
    flat = np.hypot(d[:, 0], d[:, 1])
    arcs = m.arcs + n
    r = m.r0[m.arcs]
    flat[arcs] = r*m.sweep[m.arcs]
    length = np.hypot(flat, d[:, 2])
    use = length > 1e-9
    safe = np.maximum(length, 1e-12)
    into = d/safe[:, None]                          # direction at the start and at the end of a move
    out_of = into.copy()
    if len(arcs):
        sign = np.where(m.ccw[m.arcs], 1.0, -1.0)
        for angle, target in ((m.angle[m.arcs], into), (m.angle[m.arcs] + sign*m.sweep[m.arcs], out_of)):
            part = flat[arcs]/safe[arcs]
            target[arcs, 0], target[arcs, 1] = -np.sin(angle)*sign*part, np.cos(angle)*sign*part
    rapid = _float(machine.get("rapid")) or 1000.0
    rapid_z = _float(machine.get("rapid_z")) or rapid
    side = np.maximum(np.abs(into[:, :2]).max(1), np.abs(out_of[:, :2]).max(1))
    speed = np.minimum(rapid/np.maximum(side, 1e-9), rapid_z/np.maximum(np.abs(into[:, 2]), 1e-9))
    limit = _float(machine.get("max_feed"))
    if limit > 0:
        feed = np.minimum(feed, limit)
    speed = np.where(kind == RAPID, speed, np.minimum(speed, np.maximum(feed, 1.0)))/60.0       # mm/s
    acceleration = _float(machine.get("acceleration"))
    if acceleration <= 0:
        return use, length, speed*speed, speed*speed, speed, 0.0
    speed[arcs] = np.minimum(speed[arcs], np.sqrt(5*acceleration*np.maximum(r, 1e-6)))
    stop = np.zeros(len(length) + 1, dtype=bool)
    for k in m.dwells:
        stop[k + n] = True
    # moves without length are left out, a stop between them is kept
    number = np.cumsum(use) - use
    stops = np.zeros(int(use.sum()) + 1, dtype=bool)
    stops[np.r_[number, use.sum()][stop]] = True
    first, last, peak = np.zeros(len(length)), np.zeros(len(length)), speed.copy()
    size, speed, into, out_of = length[use], speed[use], into[use], out_of[use]
    count = len(size)
    if not count:
        return use, length, first, last, peak, acceleration
    corner = np.zeros(count + 1)                    # square of the speed at the joints
    if count > 1:
        cosine = -(out_of[:-1]*into[1:]).sum(1)
        half = np.sqrt(np.clip(0.5*(1 - cosine), 0.0, 1.0))
        square = acceleration*JUNCTION*half/np.maximum(1 - half, 1e-9)
        corner[1:-1] = np.minimum(np.minimum(speed[:-1], speed[1:])**2, square)
    corner[stops] = 0.0
    square, gain = corner.tolist(), (2*acceleration*size).tolist()
    for k in range(count - 1, -1, -1):
        if square[k] > square[k+1] + gain[k]:
            square[k] = square[k+1] + gain[k]
    for k in range(count):
        if square[k+1] > square[k] + gain[k]:
            square[k+1] = square[k] + gain[k]
    square = np.array(square)
    first[use], last[use] = square[:-1], square[1:]
    peak[use] = np.minimum(speed, np.sqrt((2*acceleration*size + square[:-1] + square[1:])/2))
    return use, length, first, last, peak, acceleration
