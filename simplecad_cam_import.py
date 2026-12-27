"""CAM add-on: reads G-code of other programs, to look at it, play it and check it.

simplecad_cam_gcode.interpret() knows exactly what GRBL 1.1 does and refuses everything else; that is right for a file
that goes to the machine. This reader wants to understand what other programs write for other controllers: arcs with R or
in upright planes, inches, relative moves, drilling cycles, tool changes, line numbers. What it cannot follow for certain
(variables, subprograms, more than three axes) is refused as a whole: half a path would only look right.

    program = read(text, inches=None)            raises Unreadable
    toolpath(program, run, origin)               in the form of simplecad_cam_paths, for each of runs(program)

All results are in mm and mm/min, whatever the file says; the file itself is never changed.
"""
import functools
import math
import re

GAP = 0.25                        # mm above the last depth where a peck drill goes on with its feed
CHORD = 0.005                     # mm, of arcs in upright planes, which become lines
NOWHERE = 1e-9


class Unreadable(ValueError):
    """The file cannot be shown; the text says why."""


class Imported:
    """What a program does, in work coordinates:
    moves     [(code 0-3, start, end, arc, feed, speed, line, tool)] as in simplecad_cam_gcode.Program, tool: number of the
              tool in the spindle or None; -1, -2 ... after a stop (M0) in a file without tool changes
    stops     {-1: line of the first stop, ...}
    dwells    [(line, number of moves before it, seconds)]
    notes     [(severity, code, line or None, text)] what was assumed or left out
    inches    the file is in inches (a part of it is enough); named: it says so itself
    tools     numbers of the tools in the order they are used first; lines: how many"""

    def __init__(self):
        self.moves, self.dwells, self.notes, self.tools, self.stops = [], [], [], [], {}
        self.aloft = set()                          # numbers of the moves at the top of the machine
        self.inches, self.named, self.lines = False, False, 0

    def bounds(self, cutting=False):
        """((x, y, z), (x, y, z)) of the ends of the moves, arcs with their outermost points; None without any"""
        points = []
        for code, a, b, arc, *_ in self.moves:
            if cutting and code == 0:
                continue
            points += [a, b]
            if arc is not None:
                cx, cy, ccw, sweep = arc
                r, start = math.hypot(a[0] - cx, a[1] - cy), math.atan2(a[1] - cy, a[0] - cx)
                for q in range(4):
                    turn = (q*math.pi/2 - start if ccw else start - q*math.pi/2) % (2*math.pi)
                    if turn < sweep:
                        points.append((cx + r*math.cos(q*math.pi/2), cy + r*math.sin(q*math.pi/2), a[2]))
        if not points:
            return None
        return tuple(min(p[k] for p in points) for k in range(3)), tuple(max(p[k] for p in points) for k in range(3))


_WORD = re.compile(r"([A-Z])\s*([-+]?\s*(?:\d+\.?\d*|\.\d+))")
_GROUPS = {0: "motion", 1: "motion", 2: "motion", 3: "motion", 73: "motion", 80: "motion", 81: "motion", 82: "motion",
           83: "motion", 84: "motion", 85: "motion", 86: "motion", 89: "motion", 17: "plane", 18: "plane", 19: "plane",
           20: "units", 21: "units", 70: "units", 71: "units", 90: "distance", 91: "distance", 90.1: "centres",
           91.1: "centres", 93: "feed", 94: "feed", 95: "feed", 98: "back", 99: "back", 40: "side", 41: "side", 42: "side",
           54: "zero", 55: "zero", 56: "zero", 57: "zero", 58: "zero", 59: "zero"}
_CYCLES = (73, 81, 82, 83, 84, 85, 86, 89)
_ONCE = (4, 10, 28, 30, 52, 53, 92, 92.1, 92.2, 92.3)
# without any influence on the way of the tool: length offsets, path control, spindle modes, limits
_SILENT = {9, 43, 43.4, 49, 50, 61, 61.1, 64, 69, 96.1, 97, 67, 15, 13.1, 5.1, 5.3, 8, 5, 0.5, 40.1, 187, 100}
_NO_MOVE = {43.1: "a tool length", 28.1: "the place for G28", 30.1: "the place for G30"}      # their X Y Z are no way
_ZEROS = (54.1, 59.1, 59.2, 59.3)
# what GRBL 1.1 knows; it stops at everything else
_GRBL = {0, 1, 2, 3, 4, 10, 17, 18, 19, 20, 21, 28, 28.1, 30, 30.1, 40, 43.1, 49, 53, 54, 55, 56, 57, 58, 59, 61, 80, 90, 91,
         91.1, 92, 92.1, 93, 94}
_GRBL_M = {0, 1, 2, 3, 4, 5, 7, 8, 9, 30}
_SILENT_M = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 19, 30, 48, 49, 50, 51, 60, 99}
_REFUSED = {5: "splines (G5)", 5.2: "splines (G5.2)", 6.2: "splines (G6.2)", 7: "a lathe (G7)", 12.1: "polar moves (G12.1)",
            16: "polar coordinates (G16)", 51: "scaled coordinates (G51)", 51.1: "mirrored coordinates (G51.1)",
            68: "turned coordinates (G68)", 68.2: "tilted planes (G68.2)", 65: "macros (G65)", 66: "macros (G66)",
            74: "the cycle G74", 76: "the cycle G76", 87: "the cycle G87", 88: "the cycle G88", 33: "thread cutting (G33)",
            33.1: "rigid tapping (G33.1)", 38.2: "probing (G38.2)", 38.3: "probing (G38.3)", 38.4: "probing (G38.4)",
            38.5: "probing (G38.5)", 31: "probing (G31)", 12: "the cycle G12", 13: "the cycle G13"}


def _clean(raw):
    """(the line without comments, the comments)"""
    out, comments, k = [], [], 0
    while k < len(raw):
        c = raw[k]
        if c == ";":
            comments.append(raw[k + 1:].strip())
            break
        if c != "(":
            out.append(c)
            k += 1
            continue
        depth, end = 0, None
        for n in range(k, len(raw)):                # a comment may hold brackets of its own, when all are closed
            depth += (raw[n] == "(") - (raw[n] == ")")
            if not depth:
                end = n
                break
        if end is None:
            end = raw.find(")", k)
            end = len(raw) if end < 0 else end
        comments.append(raw[k + 1:end].strip())
        k = end + 1
    return "".join(out).strip(" \t\x0b\x0c\x1a\ufeff").upper(), [c for c in comments if c]


def _lines(text):
    """as the G-code tab counts them"""
    return re.split("\r\n|\n|\r", text[:-1] if text.endswith("\n") else text)


class _OtherCentres(Exception):
    """The centres of the arcs are meant the other way: the file has to be read again from its beginning"""


class _Reader:
    def __init__(self, inches, changer="M6", centres=None):
        self.changer = changer                      # what changes the tool in this file: "M6", "T" alone or a stop "M0"
        self.stopped = False
        self.out, self.assumed = Imported(), inches
        self.mode = {"motion": None, "plane": 17, "units": 20 if inches else 21, "distance": 90, "centres": 91.1,
                     "feed": 94, "back": 98, "side": 40, "zero": 54}
        self.pos, self.sure, self.shift = [0.0]*3, [False]*3, [0.0]*3       # shift: G92 and G52, in mm
        self.centres = centres                      # how I J K are meant, whatever the file says; None: as it says
        self.feed, self.speed, self.spindle, self.next, self.tool = 0.0, 0.0, 5, None, None
        self.cycling = None                         # the drilling cycle in force; mode["motion"] is what follows after G80
        self.away = set()                           # axes that stand at a place of the machine, wherever that is
        self.highest_cut = None                     # Z of the highest sideways cut so far
        self.told_centres = set()
        self.arcs = [0, 0]                          # full circles, others
        self.cycle, self.told, self.first = None, set(), [None]*3
        self.lifted = []                            # moves whose Z is "somewhere up there"

    def note(self, severity, code, line, text):
        """every kind of note once"""
        if (severity, code) not in self.told:
            self.told.add((severity, code))
            self.out.notes.append((severity, code, line, text))

    # -- moves
    def go(self, code, target, line, arc=None, lifted=False, length=None):
        """length: of the whole arc this move is a piece of"""
        out, start, speed = self.out, tuple(self.pos), self.speed if self.spindle != 5 else 0.0
        feed = self.feed
        if code and self.mode["feed"] == 95:
            feed *= max(self.speed, 0.0)
        if code and self.mode["feed"] == 93:
            if length is None:
                length = math.dist(start, target) if arc is None else \
                    math.hypot(arc[3]*math.hypot(start[0] - arc[0], start[1] - arc[1]), target[2] - start[2])
            feed *= length
        if code and feed <= 0:
            self.note("warning", "no_feed", line, "a cut without a feed rate (F); it is played with 100 mm/min")
            feed = 100.0
        out.moves.append((code, start, tuple(target), arc, feed if code else 0.0, speed, line, self.tool))
        if lifted:
            self.lifted.append(len(out.moves) - 1)
        if code and (arc is not None or start[:2] != tuple(target[:2])):
            low = min(start[2], target[2])
            self.highest_cut = low if self.highest_cut is None else max(self.highest_cut, low)
        if code and self.away:
            self.note("warning", "away", line, "cuts after a way to a place of the machine without naming " +
                      " and ".join("XYZ"[k] for k in sorted(self.away)) + " again; it is shown from the place before")
            self.away.clear()
        self.pos = list(target)

    def known(self, axes, values, how="rapid"):
        """An axis is named. how: "rapid", "cut", "relative" or "place" (G92 says where the tool stands)"""
        for k in axes:
            if self.first[k] is None:
                self.first[k] = (len(self.out.moves), values[k], how)
            self.sure[k] = True
            if how == "rapid":
                self.away.discard(k)

    def target(self, words, scale):
        """the end point of the words X Y Z of a line"""
        end = list(self.pos)
        for k, c in enumerate("XYZ"):
            if c not in words:
                continue
            if self.mode["distance"] == 91:
                if k in self.away:
                    self.note("warning", "away", self.at, f"goes on relative to a place of the machine in {c}; where that is does not "
                              "stand in the file, it is shown from the place before")
                end[k] = self.pos[k] + words[c]*scale
            else:
                end[k] = words[c]*scale + self.shift[k]
        return end

    def line(self, words, gs, ms, number):
        mode, self.at = self.mode, number
        motions = [g for g in gs if g in (0, 1, 2, 3) or g in _CYCLES]
        if len(set(motions)) > 1:
            raise Unreadable(f"Line {number} has two commands for one move (G{motions[0]} and G{motions[-1]}).")
        if 80 in gs:
            self.cycling = self.cycle = None
        for g in motions:
            if g in _CYCLES:
                self.cycling = g
            else:
                mode["motion"], self.cycling = g, None
        for g in gs:
            group = _GROUPS.get(g)
            if group == "units":
                mode["units"] = 20 if g in (20, 70) else 21
                self.out.named = True
            elif group == "zero" or g in _ZEROS:
                if self.out.moves and (mode["zero"] != g or g == 54.1):
                    self.note("warning", "zeros", number, f"changes to another zero point (G{g}); where that is does not stand in "
                              "the file, it is shown at the same place")
                mode["zero"] = g
            elif group == "side" and g != 40:
                self.note("warning", "side", number, f"the controller corrects the radius of the tool (G{g}); the path is shown "
                          "as it is written, without that correction")
            elif group not in (None, "motion"):
                mode[group] = g
                if group == "centres":
                    self.told_centres.add(g)
        scale = 25.4 if mode["units"] == 20 else 1.0
        self.out.inches |= scale != 1.0 and bool(set(words) & set("XYZIJKR"))
        if "F" in words:
            self.feed = words["F"]*(scale if mode["feed"] != 93 else 1.0)
        if "S" in words:
            self.speed = words["S"]
        if "T" in words:
            self.next = int(words["T"])
        if 6 in ms or "T" in words and self.changer == "T":
            self.tool = self.next
        for m in ms:
            if m in (3, 4, 5):
                self.spindle, self.stopped = m, False
                if m == 4:
                    self.note("warning", "m4", number, "turns the spindle backwards (M4), or switches a laser on")
        if 0 in ms and self.spindle == 5 and self.changer == "M0" and self.out.moves and not self.stopped:
            # GRBL knows no tool change: the program stops with the spindle off, and another tool may be put in
            self.tool, self.stopped = (self.tool or 0) - 1, True
            self.out.stops[self.tool] = number
        once = next((g for g in gs if g in _ONCE), None)
        axes = [k for k, c in enumerate("XYZ") if c in words]
        still = next((g for g in gs if g in _NO_MOVE), None)
        if still is not None:
            self.note("warning", f"g{still}", number, f"sets {_NO_MOVE[still]} (G{still}); that is not taken into account")
        elif once == 4:
            wait = words.get("P", words.get("X", words.get("U", 0.0)))
            self.wait(wait, number)
        elif once in (28, 30, 53):
            self.home(axes, words, scale, number, once)
        elif once in (92, 52):
            told = []
            for k in axes:
                value = words["XYZ"[k]]*scale
                if once == 92 and not self.sure[k]:     # the zero of the file is there from where this is its place
                    told.append(f"{'XYZ'[k]} {value:g}")
                    self.pos[k] = value
                    self.known([k], self.pos, "place")
                else:
                    self.shift[k] = self.pos[k] - value if once == 92 else value
            if told:
                self.note("warning", "place", number, "says where the tool stands at the start (G92): it has to be at " +
                          ", ".join(told) + " mm when the program is started")
            if len(told) < len(axes):
                self.note("warning", "shifted", number, f"moves its zero point on the way (G{once}); this is taken into account")
        elif once in (92.1, 92.2):
            self.shift = [0.0]*3
        elif once is not None:
            self.note("warning", "offsets", number, f"sets offsets of the controller (G{once:g}); they are not taken into account")
        elif self.cycling is not None:
            if self.cycling in gs or axes:
                self.drill(words, scale, number)
        else:
            self.cycle, motion = None, mode["motion"]
            if motion in (2, 3) and (axes or set(words) & set("IJKR")):
                self.arc(words, scale, number)
            elif axes:
                if motion is None:
                    self.note("warning", "no_motion", number, "moves before the first G0 or G1; they are taken for rapid moves")
                elif 80 in gs and not motions:
                    self.note("warning", "g80", number, f"moves in a line with G80 but without G0 or G1; it is shown with G{motion}, "
                              "other controllers stop there")
                if "R" in words:
                    self.note("warning", "corner", number, "has an R on a straight move, which some controllers cut as a round corner; "
                              "it is shown without")
                end = self.target(words, scale)
                self.known(axes, end, "relative" if mode["distance"] == 91 else "cut" if motion == 1 else "rapid")
                self.go(1 if motion == 1 else 0, end, number)
        if (2 in ms or 30 in ms) and 98 not in ms:
            return True
        return False

    def wait(self, value, number):
        """seconds in GRBL and LinuxCNC, thousandths in many others"""
        if value >= 100:
            self.note("warning", "dwell", number, f"waits {value:g}: this is taken for thousandths of a second. GRBL would wait "
                      f"{value:g} seconds")
        self.out.dwells.append((number, len(self.out.moves), value/1000.0 if value >= 100 else value))

    def home(self, axes, words, scale, number, once):
        """To a place of the machine, where nobody knows from the file; G28 and G30 go to the point in the line first"""
        if once != 53 and axes:
            end = self.target(words, scale)
            if math.dist(end, self.pos) > NOWHERE:
                self.known(axes, end, "relative" if self.mode["distance"] == 91 else "rapid")
                self.go(0, end, number)
        going = axes if once == 53 or axes else [0, 1, 2]
        sideways = [k for k in going if k < 2]
        low = self.out.moves and (self.pos[2] < 0 if self.highest_cut is None else self.pos[2] <= self.highest_cut + 1e-6)
        if sideways and low and self.lifted[-1:] != [len(self.out.moves) - 1]:
            self.note("error", "home", number, f"goes to a place of the machine (G{once}) with {' and '.join('XYZ'[k] for k in going)} "
                      f"at once while the tool is still down at Z {self.pos[2]:.2f}: it can run through the material. That way is not "
                      "shown")
        if once == 53 and 2 in axes and words["Z"]*scale < -5:
            self.note("warning", "machine_z", number, f"goes to Z {words['Z']*scale:g} of the machine (G53); how high that is above the "
                      "stock does not stand in the file, it is shown as lifting the tool")
        elif 2 in going:
            self.note("info", "machine", number, f"moves to a place of the machine (G{once}); where that is does not stand in the file, it is "
                      "shown as lifting the tool")
        else:
            self.note("warning", "machine_xy", number, f"moves sideways to a place of the machine (G{once}); where that is does not stand "
                      "in the file, this way is not shown")
        if 2 in going:
            self.go(0, tuple(self.pos), number, lifted=True)
        self.away |= set(going)

    # -- arcs
    def arc(self, words, scale, number):
        plane, start = self.mode["plane"], list(self.pos)
        end = self.target(words, scale)
        self.known([k for k, c in enumerate("XYZ") if c in words], end,
                   "relative" if self.mode["distance"] == 91 else "cut")
        # the axes of the plane so that G3 turns from the first to the second one
        a, b, up = {17: (0, 1, 2), 18: (2, 0, 1), 19: (1, 2, 0)}[plane]
        ccw = self.mode["motion"] == 3
        if "R" in words:
            r = words["R"]*scale
            dx, dy = end[a] - start[a], end[b] - start[b]
            chord = math.hypot(dx, dy)
            if chord < 1e-6:
                raise Unreadable(f"Line {number}: an arc with R that ends where it begins has no centre.")
            if chord > 2*abs(r) + 0.02:
                raise Unreadable(f"Line {number}: the radius {abs(r):.4g} mm is too small for the way of the arc ({chord:.4g} mm).")
            height = math.sqrt(max(r*r - chord*chord/4, 0.0))*(1 if (r > 0) == ccw else -1)
            c = ((start[a] + end[a])/2 - height*dy/chord, (start[b] + end[b])/2 + height*dx/chord)
        else:
            names = "IJK"
            values = [words.get(names[k]) for k in (a, b)]
            if values == [None, None]:
                raise Unreadable(f"Line {number}: an arc without its centre (I, J or R).")
            relative = [start[k] + (v or 0.0)*scale for k, v in zip((a, b), values)]
            absolute = [start[k] if v is None else v*scale + self.shift[k] for k, v in zip((a, b), values)]
            miss = lambda c: abs(math.hypot(start[a] - c[0], start[b] - c[1]) - math.hypot(end[a] - c[0], end[b] - c[1]))
            declared = self.mode["centres"]
            c = absolute if (self.centres or declared) == 90.1 else relative
            other = relative if c is absolute else absolute
            size = math.hypot(start[a] - c[0], start[b] - c[1])
            if miss(c) > max(0.05, 0.002*size):
                if miss(other) > max(0.05, 0.002*size) or self.centres is not None:
                    raise Unreadable(f"Line {number}: the arc misses its end point by {miss(c):.3g} mm.")
                raise _OtherCentres(90.1 if other is absolute else 91.1, number)
            if miss(c) > max(0.005, 0.001*size):
                self.note("warning", "inexact", number, f"has an arc whose ends are not equally far from its centre ({miss(c):.3f} mm); "
                          "GRBL stops there")
            self.arcs[math.dist(start, end) > 1e-4] += 1
        px, py, qx, qy = start[a] - c[0], start[b] - c[1], end[a] - c[0], end[b] - c[1]
        radius = math.hypot(px, py)
        if radius < 1e-6:
            raise Unreadable(f"Line {number}: an arc without a radius.")
        turn = math.atan2(px*qy - py*qx, px*qx + py*qy)
        sweep = (turn if ccw else -turn) % (2*math.pi)
        if sweep < 1e-6 or math.hypot(px - qx, py - qy) < 1e-4:
            sweep = 2*math.pi
        sweep += 2*math.pi*max(int(words.get("P", 1)) - 1, 0)
        if plane == 17:
            self.go(3 if ccw else 2, end, number, (c[0], c[1], ccw, sweep))
            return
        count = max(int(math.ceil(sweep/(2*math.acos(max(1 - CHORD/radius, 0.0))))), 1)
        first, sign, reached = math.atan2(py, px), 1.0 if ccw else -1.0, math.hypot(qx, qy)
        length = math.hypot(sweep*radius, end[up] - start[up])
        for i in range(1, count + 1):
            t = i/count
            spot, r, angle = list(end), radius + (reached - radius)*t, first + sign*sweep*t
            spot[a], spot[b], spot[up] = c[0] + r*math.cos(angle), c[1] + r*math.sin(angle), start[up] + (end[up] - start[up])*t
            self.go(1, end if i == count else spot, number, length=length)

    # -- drilling cycles
    def drill(self, words, scale, number):
        if self.mode["plane"] != 17:
            raise Unreadable(f"Line {number}: a drilling cycle in another plane than XY.")
        if self.cycle is None:
            self.cycle = {"initial": self.pos[2]}
        cycle, relative = self.cycle, self.mode["distance"] == 91
        if "R" in words:
            cycle["R"] = words["R"]*scale + (cycle["initial"] if relative else self.shift[2])
        if "Z" in words:
            cycle["Z"] = words["Z"]*scale + (cycle.get("R", cycle["initial"]) if relative else self.shift[2])
        for c in "QP":
            if c in words:
                cycle[c] = words[c]
        if "Q" in words:
            cycle["Q"] = abs(words["Q"])*scale
        if "Z" not in cycle:
            raise Unreadable(f"Line {number}: a drilling cycle without a depth (Z).")
        kind, bottom = self.cycling, cycle["Z"]
        near = cycle.get("R", cycle["initial"])
        if "Q" in words and words["Q"] >= 100 and cycle["Q"] > near - bottom and words["Q"] % 1 == 0:
            cycle["Q"] = words["Q"]*(0.001 if scale == 1.0 else 0.00254)       # (no decimal point: smallest steps)
            self.note("warning", "peck", number, f"drills in steps of Q{words['Q']:g}: this is taken for {cycle['Q']:g} mm, as "
                      "controllers do that count without a decimal point")
        if near < bottom - 1e-6:
            raise Unreadable(f"Line {number}: a drilling cycle that ends above its start (R).")
        repeats = max(int(words.get("L", words.get("K", 1))), 0)
        for _ in range(min(repeats, 10000) if relative else min(repeats, 1)):
            place = self.target({c: v for c, v in words.items() if c in "XY"}, scale)
            how = "relative" if relative else "rapid"
            self.known([k for k, c in enumerate("XY") if c in words], place, how)
            self.known([2], [0, 0, max(near, self.pos[2])], how)
            if self.pos[2] < near:
                self.go(0, (self.pos[0], self.pos[1], near), number)
            self.go(0, (place[0], place[1], self.pos[2]), number)
            down = lambda z, code=0: self.go(code, (place[0], place[1], z), number)
            if self.pos[2] > near:
                down(near)
            step, at = cycle.get("Q", 0.0) if kind in (73, 83) else 0.0, near
            if step <= 1e-6 or (near - bottom)/step > 10000:
                step = near - bottom
            while at > bottom + 1e-9:
                below = max(at - step, bottom)
                if below < bottom + 1e-6:
                    below = bottom
                if at < near and kind == 83:
                    down(min(at + GAP, near))
                down(below, 1)
                if below > bottom:
                    down(near if kind == 83 else min(below + GAP, near))
                at = below
            if kind in (82, 89) and cycle.get("P"):
                self.wait(cycle["P"], number)
            if kind in (84, 85, 89):
                down(near, 1)
            down(near if self.mode["back"] == 99 else max(cycle["initial"], near))
        if kind == 84:
            self.note("info", "tapping", number, "taps threads (G84); it is shown as drilling")

    def finish(self):
        """places that were not known when they were needed"""
        out, moves, lifted = self.out, self.out.moves, set(self.lifted)
        if not moves:
            raise Unreadable("There are no moves in this file. Is it G-code?")
        cut = next((n for n, move in enumerate(moves) if move[0]), len(moves))
        level = [min(m[1][2], m[2][2]) for m in moves if m[0] and (m[3] is not None or m[1][:2] != m[2][:2])]
        highest = max([m[2][2] for n, m in enumerate(moves) if n not in lifted] + [0.0])
        taken = []                                  # axes that are taken to start at 0
        for k in (2, 0, 1):
            if self.first[k] is None:
                continue
            count, value, how = self.first[k]
            if k == 2:                              # somewhere above, not on the depth of the first plunge
                fits, value = how in ("rapid", "cut") and count <= cut, max(highest, value)
            else:                                   # it comes from anywhere: only good when it is above everything
                height = moves[count][2][2] if count < len(moves) else 0.0
                unknown = self.first[2] is None or self.first[2][0] > count or count in lifted
                fits = how == "rapid" and count <= cut and (unknown or not level or height > max(level) + 1e-6)
            if how != "place" and not fits:
                if how != "rapid" or abs(self.first[k][1]) > 1e-6:
                    taken.append(k)
                continue
            value = self.first[k][1] if how == "place" else value
            for n in range(min(count + 1, len(moves))):
                start, end = list(moves[n][1]), list(moves[n][2])
                start[k] = value
                if n < count:
                    end[k] = value
                moves[n] = (moves[n][0], tuple(start), tuple(end), *moves[n][3:])
        if taken:
            self.out.notes.append(("warning", "start", None, "The file does not say where the tool stands at the start: it is taken to "
                                   f"stand at zero in {', '.join('XYZ'[k] for k in sorted(taken))}. If it stands somewhere else, "
                                   "the first moves are different."))
        if self.lifted:
            top = max(m[k][2] for m in moves for k in (1, 2))
            up, aloft = False, []
            for n, move in enumerate(moves):        # up; and still up until Z is named again
                start, end = move[1], move[2]
                if n in lifted:
                    start, up = ((*start[:2], top) if up else start), True
                    moves[n] = (move[0], start, (*end[:2], top), *move[3:])
                elif up:
                    up = end[2] == start[2] and move[0] == 0
                    aloft += [n]*up
                    moves[n] = (move[0], (*start[:2], top), (*end[:2], top) if up else end, *move[3:])
        keep = [m[3] is not None or math.dist(m[1], m[2]) > NOWHERE for m in moves]
        if not any(keep):
            keep[0] = True
        before = [0]
        for kept in keep:
            before.append(before[-1] + kept)
        out.dwells = [(line, before[place], seconds) for line, place, seconds in out.dwells]
        out.moves = [move for move, kept in zip(moves, keep) if kept]
        out.aloft = {before[n] for n in (aloft if self.lifted else ()) if keep[n]}
        return out


def read(text, inches=None):
    """The program as an Imported. inches: what a file without G20 / G21 means (None: mm). Raises Unreadable."""
    if "\0" in text[:4096]:
        raise Unreadable("This is not a text file.")
    lines = [_clean(raw)[0] for raw in _lines(text)]
    try:
        return _read(lines, inches)
    except _OtherCentres as other:
        centres, number = other.args
        out = _read(lines, inches, centres)
        out.notes.append(("warning", "centres", number, "shows that the centres of all arcs (I, J) are " + (
            "places counted from zero, though the file does not say so. GRBL reads them only as distances from the start." if centres == 90.1
            else "distances from the start of the arc, though the file says otherwise (G90.1).")))
        return out


_FLOW = re.compile(r"[#\[\]=]|\b(IF|WHILE|GOTO|SUB|CALL|END|REPEAT|DO|ELSE|ELSEIF|ENDIF|ENDWHILE|ENDREPEAT|ENDSUB|RETURN|BREAK|"
                   r"CONTINUE)\b")


def _read(lines, inches, centres=None):
    codes = "\n".join(lines)
    reader = _Reader(bool(inches), "M6" if re.search(r"M\s*0*6(?!\d)", codes) else "T" if re.search(r"T\s*\d", codes) else "M0",
                     centres)
    strange, first = {}, None                       # what GRBL does not know
    for number, line in enumerate(lines, 1):
        whole = line[:80]
        if line.startswith("/"):                    # block delete: normally cut
            line = line[1:].lstrip("/0123456789") if line[1:2] != "/" else line.lstrip("/")
            reader.note("warning", "optional", number, "has lines the machine can skip (they begin with /); they are shown as cut")
        if line.startswith("$"):
            reader.note("info", "system", number, "has settings of the controller ($); they are left out")
            continue
        if line.startswith("%"):
            continue
        line = re.sub(r"^[O:]\s*\d+", "", line).strip()       # the number of the program
        if not line:
            continue
        if _FLOW.search(line):
            raise Unreadable(f"Line {number} uses variables or subprograms, which are not supported:\n{whole}")
        if re.search(r"[\d.]E[-+]?\d", line):
            raise Unreadable(f"Line {number} uses numbers with an exponent, which G-code does not have:\n{whole}")
        words, gs, ms, used = {}, [], [], 0
        for found in _WORD.finditer(line):
            if line[used:found.start()].strip():
                break
            used = found.end()
            letter, value = found.group(1), float(found.group(2).replace(" ", ""))
            if letter == "G":
                gs.append(round(value, 1) if value % 1 else int(value))
            elif letter == "M":
                ms.append(int(value))
            elif letter in words and letter in "XYZIJKRF":
                raise Unreadable(f"Line {number} names {letter} twice:\n{whole}")
            else:
                words[letter] = value
        if line[used:].strip():
            raise Unreadable(f"Line {number} cannot be read. Is this G-code?\n{whole}")
        for g in gs:
            if g in _REFUSED:
                raise Unreadable(f"Line {number} uses {_REFUSED[g]}, which is not supported.")
            if g not in _GROUPS and g not in _ONCE and g not in _SILENT and g not in _NO_MOVE and g not in _ZEROS:
                if set(words) & set("XYZ"):
                    raise Unreadable(f"Line {number} moves with G{g:g}, which is not known:\n{whole}")
                reader.note("warning", f"g{g}", number, f"G{g:g} is not known and is left out")
        if 98 in ms or 97 in ms:
            raise Unreadable(f"Line {number} calls a subprogram (M98), which is not supported.")
        for m in ms:
            if m not in _SILENT_M:
                reader.note("info", f"m{m}", number, f"M{m} is not known and is left out")
        for name in [f"G{g:g}" for g in gs if g not in _GRBL] + [f"M{m}" for m in ms if m not in _GRBL_M]:
            strange.setdefault(name, number)
        if "E" in words:
            raise Unreadable(f"Line {number} feeds filament (E): this is a program for a 3-D printer.")
        turning = [c for c in "ABCUVW" if c in words and not (4 in gs and c == "U")]
        if turning:
            raise Unreadable(f"Line {number} moves the axis {turning[0]}: only programs with X, Y and Z are supported.")
        if reader.line(words, gs, ms, number):
            break
    out = reader.finish()
    cuts = [m for m in out.moves if m[0]]
    still = next((m for m in cuts if m[5] <= 0), None)
    if still is not None:
        out.notes.append(("warning", "spindle", still[6], "cuts while the spindle stands still (no M3 with a speed S before it)"))
    if not cuts:
        out.notes.append(("warning", "nothing", None, "The file cuts nothing: it has only rapid moves (G0)."))
    if reader.arcs[0] and not reader.arcs[1] and centres is None and not reader.told_centres:
        out.notes.append(("info", "circles", None, "The file has only full circles. Their centres (I, J) are taken for distances from the "
                          "start of the arc, as GRBL does; the file itself cannot show whether that is right."))
    if strange:
        names = list(strange)
        out.notes.append(("warning", "grbl", strange[names[0]], "has commands GRBL does not know: " + ", ".join(names[:8]) +
                          (" and others" if len(names) > 8 else "") + ". A machine with GRBL stops there."))
    out.lines = len(lines)
    out.tools = list(dict.fromkeys(move[7] for move in out.moves))
    if not out.named:
        out.notes.insert(0, ("warning", "units", None, "The file does not say whether it is in mm or in inches."))
    return out


@functools.lru_cache(maxsize=4)
def cached(text, inches=None):
    """read(), kept for the last files: the window and its worker ask often. Not to be changed."""
    return read(text, inches)


def decode(data):
    """The text of a file, whatever wrote it."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def runs(program):
    """[{"number": of the tool in the file or None, "first", "last": moves [first, last), "drilling": it only goes up and
    down}], one for every time another tool is put in"""
    out = []
    for n, move in enumerate(program.moves):
        if not out or out[-1]["number"] != move[7]:
            out.append({"number": move[7], "first": n, "drilling": True})
        out[-1]["last"] = n + 1
        if move[0] and math.dist(move[1][:2], move[2][:2]) > 1e-6 or move[3] is not None:
            out[-1]["drilling"] = False
    return out


def tool_sizes(text, inches=False):
    """{number of a tool: diameter in mm} as far as the comments of the file name them: "(T1 D=6. CR=0. ...)" """
    out = {}
    for raw in _lines(text):
        if "(" not in raw and ";" not in raw:
            continue
        for comment in _clean(raw)[1]:
            found = re.search(r"\bT0*(\d+)\b.*?\bD(?:IA(?:METER)?)?\s*[=:]?\s*(\d+\.?\d*|\.\d+)(?![\d/.])", comment, re.IGNORECASE)
            size = float(found.group(2))*(25.4 if inches else 1.0) if found else 0.0
            if 0.01 <= size <= 200:
                out.setdefault(int(found.group(1)), size)
    return out


def toolpath(program, run, origin=(0.0, 0.0, 0.0)):
    """The moves of a run in the form of simplecad_cam_paths, in setup coordinates (work coordinates + origin): {"start",
    "moves", "feeds", "speed", "marks": {line of the file: last of its moves}, "aloft": the moves at the top of the machine, whose real height is not
    known}. The name of a feed is "cut" or "plunge" and
    its value: there may be any number of them."""
    waits = {}
    for _line, before, seconds in program.dwells:
        waits[before] = min(waits.get(before, 0.0) + max(seconds, 0.0), 3600.0)
    ox, oy, oz = (float(c) for c in origin)
    at = lambda p: (p[0] + ox, p[1] + oy, p[2] + oz)
    chosen = program.moves[run["first"]:run["last"]]
    moves, feeds, marks, aloft, highest = [], {}, {}, [], 0.0
    for n, (code, a, b, arc, feed, speed, line, _number) in enumerate(chosen, run["first"]):
        if waits.get(n) and n > run["first"]:
            moves.append(("dwell", waits[n]))
        if code == 0:
            aloft += [len(moves)]*(n in program.aloft)
            moves.append(("rapid", *at(b)))
        else:
            name = f"{'cut' if a[0] != b[0] or a[1] != b[1] or b[2] >= a[2] or arc is not None else 'plunge'} {feed:.6g}"
            feeds[name], highest = feed, max(highest, speed)
            if arc is None:
                moves.append(("line", *at(b), name))
            else:                                   # (toolpaths have no arc of more than half a circle)
                cx, cy, ccw, sweep = arc
                r0, r1 = math.hypot(a[0] - cx, a[1] - cy), math.hypot(b[0] - cx, b[1] - cy)
                start, count = math.atan2(a[1] - cy, a[0] - cx), max(int(math.ceil(sweep/(0.99*math.pi))), 1)
                for k in range(1, count + 1):
                    t = k/count
                    angle, r = start + (sweep if ccw else -sweep)*t, r0 + (r1 - r0)*t
                    spot = b if k == count else (cx + r*math.cos(angle), cy + r*math.sin(angle), a[2] + (b[2] - a[2])*t)
                    moves.append(("arc", *at(spot), cx + ox, cy + oy, ccw, name))
        marks[line] = len(moves) - 1
    return {"start": at(chosen[0][1]), "moves": moves, "feeds": feeds, "speed": highest, "marks": marks, "aloft": aloft}


def stock_guess(program, radii):
    """((x, y, z), (x, y, z)) in work coordinates: a box around everything that is cut. radii: {number of a tool: radius}"""
    cuts = [m for m in program.moves if m[0]]
    if not cuts:                                    # only rapid moves: a plate below them
        low, high = program.bounds()
        return (low[0] - 5, low[1] - 5, low[2] - 2), (high[0] + 5, high[1] + 5, low[2] - 1)
    lowest = min(min(m[1][2], m[2][2]) for m in cuts)
    sideways = [min(m[1][2], m[2][2]) for m in cuts if m[3] is not None or m[1][:2] != m[2][:2]]
    level = max(sideways) if sideways else lowest if lowest < 0 else max(max(m[1][2], m[2][2]) for m in cuts)
    if level <= 0.5 and lowest < -1e-6:             # as nearly always: zero is on top of the stock
        low_z, high_z = lowest, 0.0
    else:                                           # zero is on the table, which may be scratched
        low_z, high_z = (lowest if lowest < -1.0 else 0.0), level
    probe = Imported()
    probe.moves = [m for m in cuts if min(m[1][2], m[2][2]) < high_z + 1e-6] or cuts
    low, high = probe.bounds()
    radius = max(radii.values(), default=0.0)
    if high_z - low_z < 0.5:
        low_z = high_z - 0.5
    return (low[0] - radius, low[1] - radius, low_z), (high[0] + radius, high[1] + radius, high_z)
