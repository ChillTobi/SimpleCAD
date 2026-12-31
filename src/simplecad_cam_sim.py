"""
SimpleCAD CAM, part 3 — the stock while the job is being cut (no widgets, no OpenGL; used by simplecad_cam.py,
not an add-on of its own).

  * Playback holds the stock as a height map and shows it at any time of the job, also in the middle of a move:
    seek(t) goes there, forward or backward, position(t) tells where the tool is.
  * The moves become the same strokes simulate() of simplecad_cam_gcode cuts with, so the stock at the end is the
    one of the check. Only a rapid move is different: simulate() reports what it hits, here it takes the material
    away and marks it, see .owner.
  * The time comes from the speeds of run_time(): the shown run time is the length of the playback.
  * comparison() tells where the stock is higher or lower than the part, and what of that is meant to be so.
  * The strokes of a V-bit are cut as simulate() does it, exactly at every cell; in jobs with one, slopes are
    compared at their own height (_beside_walls), else a chamfer cut too deep would not be seen.
  * Surface makes the quads for the 3-D view out of the height map, and only those of changed tiles again.
  * Clock is the time part alone: it is there as soon as there are toolpaths, for the slider of the window.

How a time is reached: the state is the lowest height of all strokes up to it, so it does not matter in which
steps one gets there. From time to time the map is kept, only the tiles that have changed and those of one height
as a single number; from the nearest of these the strokes up to the wanted time are cut again. The stroke at hand
is cut up to the tool, and taken back before the next one. When the kept tiles need more than KEEP_BYTES, every
second one is dropped: memory stays bounded, only a jump takes longer.

Coordinates: setup coordinates in mm; time in seconds. A height map cannot show what lies under an overhang.
"""
import math

import numpy as np

import simplecad_cam_gcode as gcode

CELLS, MAX_CELLS = 1.0e6, 4.0e6   # of the height map: usual number / most, for thin tools
ACROSS = 10                       # cells across the smallest tool, when there may be as many
TILE = 32                         # cells along the side of a tile
KEEP_WORK = 1.5e6                 # cells to cut between two kept states (about 25 ms)
KEEP_BYTES = 160_000_000          # memory of the kept states
RUN_WORK = 5000                   # what a run of strokes costs besides its cells
CONE_WORK = 8                     # cells of a flat tool that take as long as one of a V-bit
FIT_TOL = gcode.GOUGE_TOL         # stock and part are the same up to this
FACET = 0.22                      # as far as facets reach into a round hole, see _PartHeights of the G-code part
RAPID_CUT = 0.01                  # a rapid move that goes less deep only touches
RAW = -1                          # owner of a cell no tool has cut; a rapid move: CRASH - toolpath
CRASH = -2
# what comparison() says about a cell
GONE, STOCK, FITS, REMAINING, OVERCUT, TAB, ALLOWED, HIDDEN = range(8)
_LEVEL, _RAMP, _PLUNGE, _CONE = 0, 1, 2, 3
_PART, _TAB, _STAYS, _ALLOWED, _HIDDEN = 1, 2, 4, 8, 16           # what a cell is for the comparison
_BY_ROLE = np.array([HIDDEN if role & _HIDDEN else FITS if role & _PART else TAB if role & _TAB else STOCK
                     for role in range(32)], dtype=np.uint8)
# the surface in the view: what its colours tell, and the classes a cell can have
MATERIAL, OPERATION, COMPARED = range(3)
UNCUT, RAPID, FIRST = 0, 1, 2     # raw stock, cut by a rapid move, first of the classes of a kind of colours
MORE, LESS = (0.2, 0.5, 1.0, 3.0), (0.2, 0.5)     # mm, limits of the classes for remaining material and overcut
AS_IT_IS = (STOCK, FITS, TAB, ALLOWED, HIDDEN)    # classes FIRST .. of COMPARED, then remaining, then overcut
FIRST_MORE = FIRST + len(AS_IT_IS)
FIRST_LESS = FIRST_MORE + len(MORE) + 1
COMPARED_CLASSES = FIRST_LESS + len(LESS) + 1
VERTEX = np.dtype([("p", np.float32, 3), ("c", np.uint8, 4)])
_HALO, _BLUR = 4, 3               # cells around a tile that its picture depends on / that make a wall look smooth
_LIGHT = np.array([-0.30, -0.50, 0.81])/math.sqrt(0.9961)
_LEVELS = 32                      # of brightness, so that equal cells stay equal and become one quad


class Clock:
    """Where the tool is at any time of the job; it takes a few milliseconds and no memory worth mentioning.
    toolpaths: as they are in `timeline` (its "ops" are places in this list; those without moves are skipped),
    timeline: from build_timeline of the window. ValueError when there is nothing to play.

    .times      (n,) seconds at the end of every piece of the timeline; .duration of all
    .tools      (n,) place of the toolpath whose tool is in the spindle
    .operations [(place of the toolpath, time its tool stands above its start, time it is done)]
    .changes    [(time, place before, place after)] where the tool is changed by hand (that takes no time here)"""

    def __init__(self, job, toolpaths, timeline):
        if timeline is None or not len(timeline["codes"]):
            raise ValueError("There is nothing to play: no toolpath has moves")
        self.job, self.toolpaths = job, list(toolpaths)
        self._points = np.asarray(timeline["points"], float)
        self._set_time(timeline)

    def _set_time(self, timeline):
        """Legs: the moves of the program with the rapid ways between the operations. Every one is some pieces of the
        timeline with the same speed profile, and maybe a wait before it."""
        machine, ops = self.job.get("machine") or {}, np.asarray(timeline["ops"])
        moves, points = np.asarray(timeline["moves"]), self._points
        spinup = max(gcode._float(machine.get("spinup")), 0.0)
        self.tools, self.changes = ops.astype(np.int32), []
        parts, self._moves, spans, last = [], [], [], None
        edges = [0, *(np.flatnonzero(np.diff(ops)) + 1).tolist(), len(ops)]
        for i, j in zip(edges[:-1], edges[1:]):
            place = int(ops[i])
            path, own = self.toolpaths[place], np.flatnonzero(moves[i:j] >= 0) + i
            first, end = (int(own[0]), int(own[-1]) + 1) if len(own) else (j, j)
            m = gcode._Moves(path)
            count = np.bincount(np.searchsorted(m.index, moves[own]), minlength=len(m.kind))
            links = np.arange(i, first)
            across = np.hypot(*(points[links + 1, :2] - points[links, :2]).T) > 1e-9
            changed = last is not None and not gcode._same_tool(last["tool"], path["tool"])
            ways = links[~across] if changed else links          # (by hand: no way of the program)
            use, length, v0, v1, peak, gain = gcode._speeds(m, machine, [(points[k], points[k + 1]) for k in ways])
            legs = np.zeros((len(links) + len(m.kind), 7))        # wait, after, length, v0, v1, peak, acceleration
            rows = np.r_[ways - i, len(links) + np.arange(len(m.kind))]
            legs[rows, 2] = np.where(use, length, 0.0)
            legs[rows, 3], legs[rows, 4], legs[rows, 5], legs[rows, 6] = np.sqrt(v0), np.sqrt(v1), peak, gain
            down = len(links) - 1 if len(links) and not across[-1] else len(links)
            if gcode._laser(path) is None and (last is None or changed or last["speed"] != path["speed"]):
                legs[min(down, len(legs) - 1), 0] += spinup
            for k, seconds in m.dwells.items():
                if k < len(m.kind):
                    legs[len(links) + k, 0] += seconds
                else:
                    legs[-1, 1] += seconds
            if changed:
                self.changes.append((i + down, int(self.tools[i - 1]), place))
                self.tools[i:i + (int(np.argmax(across)) if across.any() else down)] = self.tools[i - 1]
            spans.append((place, i + down, end))
            self._moves.append((place, m, len(links), ways - i))
            parts.append((legs, np.r_[np.ones(len(links), dtype=np.int64), count]))
            if end < j:                                          # up to the clearance at the end
                rate = gcode._float(machine.get("rapid_z")) or gcode._float(machine.get("rapid")) or 1000.0
                tail = np.zeros((j - end, 7))
                tail[:, 2] = np.sqrt(((points[end + 1:j + 1] - points[end:j])**2).sum(1))
                tail[:, 3:6] = rate/60.0
                parts.append((tail, np.ones(j - end, dtype=np.int64)))
            last = path
        legs, count = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        wait, after, self._length, self._v0, self._v1, self._peak, self._gain = legs.T.copy()
        gain, peak = np.where(self._gain > 0, self._gain, 1.0), np.where(self._length > 0, self._peak, 1.0)
        self._t1 = np.where(self._gain > 0, (peak - self._v0)/gain, 0.0)
        self._t3 = np.where(self._gain > 0, (peak - self._v1)/gain, 0.0)
        even = np.maximum(self._length - (self._v0 + peak)/2*self._t1 - (self._v1 + peak)/2*self._t3, 0.0)/peak
        self._time = np.where(self._length > 0, self._t1 + even + self._t3, 0.0)
        self._t1, self._t3 = np.minimum(self._t1, self._time), np.minimum(self._t3, self._time)
        self._done_at = np.cumsum(wait + self._time + after)
        self._end = self._done_at - after
        self._begin = np.maximum(self._end - self._time, 0.0)
        self._first = np.cumsum(count) - count                   # piece the leg begins with
        self._count = count
        self._way = np.r_[0.0, np.cumsum(self._length)]          # mm of the program up to the legs
        # the end of every piece; an arc is several pieces of the same length
        leg = np.repeat(np.arange(len(count)), count)
        part = np.arange(len(leg)) - self._first[leg] + 1
        self.times = self._begin[leg] + self._time_at(leg, self._length[leg]*part/count[leg])
        whole = part == count[leg]
        self.times[whole] = self._done_at[leg[whole]]
        self.times = np.maximum.accumulate(self.times)
        self.duration = float(self.times[-1])
        self.operations = [(place, self.time_of(start - 1), self.time_of(end - 1)) for place, start, end in spans]
        self.changes = [(self.time_of(piece - 1), old, new) for piece, old, new in self.changes]

    def _time_at(self, k, s):
        """seconds after the start of the legs k until the way s (mm) is done"""
        v0, v1, peak, gain = self._v0[k], self._v1[k], np.maximum(self._peak[k], 1e-12), self._gain[k]
        t1, t3, total, length = self._t1[k], self._t3[k], self._time[k], self._length[k]
        s1, s3 = (v0 + peak)/2*t1, (v1 + peak)/2*t3
        safe = np.where(gain > 0, gain, 1.0)
        up = (np.sqrt(v0*v0 + 2*safe*s) - v0)/safe
        down = total - (np.sqrt(v1*v1 + 2*safe*np.maximum(length - s, 0.0)) - v1)/safe
        return np.clip(np.where(s < s1, up, np.where(s > length - s3, down, t1 + (s - s1)/peak)), 0.0, total)

    def _leg_at(self, t):
        """(leg, mm done of it) at the time t; at the end of a leg it is this one, not yet the next"""
        k = int(np.searchsorted(self._done_at, t, side="right"))
        if k and self._done_at[k - 1] == t or k == len(self._done_at):
            return k - 1, float(self._length[k - 1])
        t, total, length = t - float(self._begin[k]), float(self._time[k]), float(self._length[k])
        if t <= 0:
            return k, 0.0
        if t >= total:
            return k, length
        t1, t3, v0, v1, gain = (float(a[k]) for a in (self._t1, self._t3, self._v0, self._v1, self._gain))
        if t < t1:
            s = v0*t + gain*t*t/2
        elif t <= total - t3:
            s = v0*t1 + gain*t1*t1/2 + float(self._peak[k])*(t - t1)
        else:
            t = total - t
            s = length - v1*t - gain*t*t/2
        return k, min(max(s, 0.0), length)

    def _clip(self, t):
        t = float(t)
        return min(max(t, 0.0), self.duration) if t == t else 0.0

    def position(self, t):
        """(tip of the tool (3,), piece of the timeline, part of the piece that is done 0 .. 1). At the end of a piece
        it is this one with 1.0, not yet the next."""
        t = self._clip(t)
        k, s = self._leg_at(t)
        piece, count = int(self._first[k]), int(self._count[k])
        n = min(int(np.searchsorted(self.times[piece:piece + count], t)), count - 1) if count > 1 else 0
        length = float(self._length[k])
        done = s/length*count - n if length > 0 else float(t >= self._begin[k])
        done = 1.0 if t >= self.times[piece + n] else min(max(done, 0.0), 1.0)
        a, b = self._points[piece + n], self._points[piece + n + 1]
        return a + (b - a)*done if done < 1.0 else b.copy(), piece + n, done

    def time_of(self, piece):
        """the time a piece of the timeline is done; -1: the start"""
        return 0.0 if piece < 0 else float(self.times[min(int(piece), len(self.times) - 1)])

    def moment(self, piece):
        """like time_of; but where the tool is changed at that time, a moment before it, so that position() tells the
        end of this piece and not the start of the next operation"""
        t = self.time_of(piece)
        some = slice(piece, piece + 2)
        changed = 0 <= piece < len(self.times) - 1 and not np.diff(self.times[some]) and np.diff(self.tools[some])
        return max(t - 1e-5, 0.0) if changed else t

    def waiting(self, t):
        """seconds the tool still stands (spindle run-up, dwell), 0.0 while it moves"""
        t = self._clip(t)
        k = min(int(np.searchsorted(self._done_at, t, side="right")), len(self._done_at) - 1)
        if t < self._begin[k]:
            return float(self._begin[k]) - t
        return float(self._done_at[k]) - t if t >= self._end[k] else 0.0


class Playback(Clock):
    """The stock during a job. geometry: PartGeometry, the rest as for Clock. It stands at the time 0.
    progress(percent, text); raises gcode.Cancelled.

    .x, .y      (nx,), (ny,) middle of the cells; .cell their size; .low, .high the box of the stock
    .heights    (ny, nx) float32, height of the stock at .time; at or below .low[2] it is cut through
    .owner      (ny, nx) int16, place of the toolpath that has cut the cell last, RAW, or CRASH - place when it was a
                rapid move
    .crashes    [(piece, depth in mm)] rapid moves that go through material"""

    def __init__(self, job, toolpaths, geometry, timeline, cell=None, progress=None, cancelled=None):
        self._say = progress if progress is not None else lambda percent, text: None
        self._say(0, "Preparing the playback")
        super().__init__(job, toolpaths, timeline)
        self.toolpaths = [gcode._thread().seen(path) if path.get("kind") == "thread" else path for path in self.toolpaths]
        self.geometry = geometry
        self.low, self.high = np.asarray(geometry.stock_low, float), np.asarray(geometry.stock_high, float)
        used = [self.toolpaths[k] for k in np.unique(timeline["ops"]).tolist()]
        self._set_grid(min(self._width(path) for path in used), cell)
        self._set_strokes(cancelled)
        self._keep_states(cancelled)
        self._roles = None
        self.seek(0.0)
        self._say(100, "Ready to play")

    # -- grid and strokes
    def _width(self, path):
        """how wide a toolpath cuts: the diameter of its tool, with a V-bit as wide as it is at the top of the stock"""
        if gcode._laser(path) is not None:                       # (a beam is thinner than what is worth so many cells)
            return max(10*gcode._float(path["tool"].get("diameter")), 1.0)
        top = float(self.high[2])
        lowest = min((move[3] for move in path["moves"] if move[0] != "dwell"), default=top)
        return 2*float(gcode._wide(path["tool"], top - min(lowest, top)))

    def _set_grid(self, diameter, cell):
        size = np.maximum(self.high - self.low, 1e-3)
        if cell is None:
            area = size[0]*size[1]
            cell = max(min(math.sqrt(area/CELLS), diameter/ACROSS), math.sqrt(area/MAX_CELLS),
                       min(diameter/60, 0.1), 0.02)              # (finer than that shows nothing more)
            cell = float(size[0]/max(math.ceil(size[0]/cell - 1e-6), 1))
        self.cell = cell = float(cell)
        nx, ny = (max(int(math.floor(size[k]/cell + 0.5 + 1e-9)), 1) for k in (0, 1))
        self.x, self.y = self.low[0] + cell/2 + np.arange(nx)*cell, self.low[1] + cell/2 + np.arange(ny)*cell
        # whole tiles are kept; what is beside the stock is lower than every tool and so never changes
        self._tiles = tiles = -(-ny//TILE), -(-nx//TILE)
        rows, columns = tiles[0]*TILE, tiles[1]*TILE
        self._grid = gcode._Grid(float(self.x[0]), float(self.y[0]), columns, rows, cell)
        whole = np.full((rows, columns), -np.inf, dtype=np.float32)
        whole[:ny, :nx] = self.high[2]
        owner = np.full((rows, columns), RAW, dtype=np.int16)
        self.heights, self.owner = whole[:ny, :nx], owner[:ny, :nx]
        self._flat, self._marks, self._scratch = whole.reshape(-1), owner.reshape(-1), np.zeros(whole.size, np.float32)
        self._blocks = [a.reshape(tiles[0], TILE, tiles[1], TILE).transpose(0, 2, 1, 3) for a in (whole, owner)]
        number = (np.arange(rows)//TILE)[:, None]*tiles[1] + np.arange(columns)//TILE
        self._tile_of = number.astype(np.uint16 if tiles[0]*tiles[1] < 65536 else np.int32).reshape(-1)
        self._touched = np.zeros(tiles[0]*tiles[1], dtype=bool)  # since the last answer of seek
        self._dirty = self._touched.copy()                       # since the kept state self._base
        self._undo, self._spots = None, {}

    def _set_strokes(self, cancelled):
        """Strokes: straight ways of a tool at one height (or straight down; a V-bit goes from one height to another),
        and from which mm of the program to which. Runs: strokes of one kind that are cut together."""
        steps = {op.get("uid"): op for op in self.job.get("operations") or []}
        top, cell = float(self.high[2]), self.cell
        strokes, runs, size, leg = [], [], 0, 0
        for place, m, links, ways in self._moves:
            gcode._stop(cancelled)
            path = self.toolpaths[place]
            tool, radius = path["tool"], gcode._float(path["tool"].get("diameter"))/2
            drill, vbit, cone = tool.get("kind") == "drill", tool.get("kind") == "vbit", gcode._cone(tool)
            beam = gcode._laser(path) is not None
            limit = 0.0 if beam else gcode._pass_depth(steps.get(path.get("op")), tool)
            most, reach = 1.25*limit + 0.1 if limit > 0 else math.inf, gcode._reach(radius, cell)
            kind, own, a, b = m.pieces(0.005)
            if beam:                                              # it burns down from the surface it is moved along
                deep = np.asarray(path["depths"], float)[m.index][own]
                burns = deep < float(path["start"][2]) - 1e-6
                kind, a, b = np.where(burns, kind, gcode.RAPID), a.copy(), b.copy()
                a[:, 2] = b[:, 2] = np.where(burns, deep, top + 1.0)
            count = np.bincount(own, minlength=len(m.kind))
            part = np.arange(len(own)) - (np.cumsum(count) - count)[own]
            way = self._way[leg + links + own]
            s0, s1 = way + self._length[leg + links + own]*part/count[own], None
            s1 = np.where(part + 1 == count[own], self._way[leg + links + own + 1], np.r_[s0[1:], 0.0])
            # the rapid ways to the start belong to it
            first = self._first[leg + ways]
            kind = np.r_[np.zeros(len(ways), dtype=kind.dtype), kind]
            a, b = np.concatenate((self._points[first], a)), np.concatenate((self._points[first + 1], b))
            if beam:
                a[:len(ways), 2] = b[:len(ways), 2] = top + 1.0
            s = np.column_stack((np.r_[self._way[leg + ways], s0], np.r_[self._way[leg + ways + 1], s1]))
            what, keep, edges = gcode._runs(kind, a, b, drill, top, vbit)
            what, a, b, s = what[keep], a[keep], b[keep], s[keep]
            lift = radius*cone
            def add(shape, a, b, z, s, rapid):
                nonlocal size
                strokes.append(np.column_stack((a[:, :2], b[:, :2], a[:, 2], z, s)))
                runs.append((size, shape, place, rapid, reach[1] if rapid else reach[0], cone))
                size += len(a)
            def ramp(a, b, s, rapid):
                a, b, z, piece, part, n, levels = gcode._stairs(a, b, lift)
                z = z if levels is None else levels*0.02
                s, d = s[piece, 0], (s[:, 1] - s[:, 0])[piece]
                add(_RAMP, a, b, z, np.column_stack((s + d*part/n, s + d*(part + 1)/n)), rapid)
            for i, j in zip(edges[:-1], edges[1:]):
                p, q, r, c, rapid = a[i:j], b[i:j], s[i:j], what[i], what[i] == 1
                straight = np.hypot(*(q[0, :2] - p[0, :2])) < 1e-6
                if c in (1, 4) and straight:
                    add(_PLUNGE, p, q, q[:, 2], r, rapid)
                    continue
                if vbit:                                          # (from one height to the other)
                    p, q, first = gcode._straightened(p, q)
                    add(_CONE, p, q, q[:, 2], np.column_stack((r[first, 0], r[np.r_[first[1:], len(r)] - 1, 1])), rapid)
                    continue
                if c != 1:
                    joined = gcode._joined(p[:, :2] if c == 2 else p, q[:, :2] if c == 2 else q, 0.5*cell)
                    if joined is not None:
                        p, q, r = p[joined[0]], q[joined[1]], np.column_stack((r[joined[0], 0], r[joined[1], 1]))
                if c == 2 or c == 1 and abs(q[0, 2] - p[0, 2]) < 1e-6:
                    add(_LEVEL, p, q, np.full(len(p), float(p[0, 2]) + (lift if rapid else 0.0)), r, rapid)
                elif not rapid and not drill and top - float(np.minimum(p[:, 2], q[:, 2]).min()) > most:
                    turns = gcode._turns(p, q, limit)
                    for k, n in zip(turns[:-1], turns[1:]):
                        ramp(p[k:n], q[k:n], r[k:n], False)
                else:
                    ramp(p, q, r, rapid)
            leg += links + len(m.kind)
        S = np.concatenate(strokes) if strokes else np.zeros((0, 8))
        self._a, self._b, self._z0, self._z = S[:, :2].copy(), S[:, 2:4].copy(), S[:, 4].copy(), S[:, 5].copy()
        self._s0, self._s1 = S[:, 6].copy(), np.maximum.accumulate(S[:, 7]) if size else S[:, 7].copy()
        self._runs = runs
        self._run_at = np.array([run[0] for run in runs] + [size], dtype=np.int64)
        # what the strokes cost to cut, in cells
        number = np.repeat(np.arange(len(runs)), np.diff(self._run_at))
        shape = np.array([run[1] for run in runs], dtype=np.int64)[number]
        radius = np.array([run[4] for run in runs], dtype=float)[number]
        start = np.zeros(size, dtype=bool)
        start[self._run_at[:-1]] = True
        d = self._b - self._a
        work = np.hypot(d[:, 0], d[:, 1])*2*radius/cell**2 + 4*(2*radius + np.abs(d[:, 1]))/cell
        work += np.where((shape != _LEVEL) | start, math.pi*radius**2/cell**2, 0.0) + np.where(start, RUN_WORK, 0.0)
        for number in [n for n, run in enumerate(runs) if run[1] == _CONE]:
            i, j = self._run_at[number:number + 2].tolist()
            wide = self._cone_width(number, i, j)
            work[i:j] = CONE_WORK*(np.hypot(d[i:j, 0], d[i:j, 1])*2*wide + math.pi*wide**2)/cell**2
            work[i] += RUN_WORK
        self._work = np.r_[0.0, np.cumsum(work)]

    # -- cutting
    def _lower(self, numbers, z, mark, gap=0.0):
        """cells that are higher than z (float32, one or one for each) get this height; how deep that is"""
        old = self._flat[numbers]
        low = old > z + np.float32(gap)
        cells, old = numbers[low], old[low]
        if not len(cells):
            return 0.0
        z = z if np.ndim(z) == 0 else z[low]
        if self._undo is not None:
            self._undo.append((cells, old, self._marks[cells]))
        self._flat[cells], self._marks[cells] = z, mark
        tiles = self._tile_of[cells]
        self._touched[tiles] = self._dirty[tiles] = True
        return float((old - z).max()) if gap else 0.0

    def _cone_width(self, number, i, j):
        """radius a V-bit cuts with along the strokes i .. j of a run"""
        _, _, place, _, radius, cone = self._runs[number]
        low = np.minimum(self._z0[i:j], self._z[i:j])
        return np.minimum(radius, gcode._tip(self.toolpaths[place]["tool"]) + (self.high[2] - low)/cone + 0.01)

    def _cone_strokes(self, number, i, j, part, mark, gap):
        """_strokes for a V-bit on its way, up, down or level"""
        _, _, place, _, radius, cone = self._runs[number]
        a, b = np.column_stack((self._a[i:j], self._z0[i:j])), np.column_stack((self._b[i:j], self._z[i:j]))
        if part is not None:
            b = a + (b - a)*part
        tip, wide, deep = gcode._tip(self.toolpaths[place]["tool"]), self._cone_width(number, i, j), 0.0
        for some in self._grid.chunks(a, b, wide, 2_000_000):
            piece, numbers = self._grid.cells(a[some, :2], b[some, :2], wide[some])
            z = gcode._under_cone(self.x[0] + numbers % self._grid.nx*self.cell,
                                  self.y[0] + numbers//self._grid.nx*self.cell, a[some][piece], b[some][piece],
                                  tip, cone, radius).astype(np.float32)
            self._scratch[numbers] = np.inf                       # of several strokes over a cell the lowest counts
            np.minimum.at(self._scratch, numbers, z)
            deep = max(deep, self._lower(numbers, self._scratch[numbers], mark, gap))
        return deep

    def _strokes(self, number, i, j, part=None):
        """cuts the strokes i .. j of a run; part: only so much of this single one"""
        _, shape, place, rapid, radius, cone = self._runs[number]
        a, b, z = self._a[i:j], self._b[i:j], self._z[i:j]
        mark, gap = (CRASH - place, RAPID_CUT) if rapid else (place, 0.0)
        if shape == _PLUNGE:
            z = float(z[0]) if part is None else float(self._z0[i] + (z[0] - self._z0[i])*part)
            if z >= self.high[2]:
                return 0.0
            key = (*b[0].tolist(), radius, place)
            if key not in self._spots:                            # (a hole is drilled in many steps)
                if len(self._spots) > 3:
                    self._spots.clear()
                numbers = self._grid.cover(b, b, radius)
                dx, dy = self.x[0] + numbers % self._grid.nx*self.cell - b[0, 0], \
                    self.y[0] + numbers//self._grid.nx*self.cell - b[0, 1]
                size = gcode._float(self.toolpaths[place]["tool"].get("diameter"))/2
                tip = gcode._tip(self.toolpaths[place]["tool"])
                self._spots[key] = numbers, np.maximum(np.minimum(np.hypot(dx, dy), size) - tip, 0.0)*cone
            numbers, tip = self._spots[key]
            return self._lower(numbers, (z + tip).astype(np.float32), mark, gap)
        if shape == _CONE:
            return self._cone_strokes(number, i, j, part, mark, gap)
        if part is not None:
            b = a + (b - a)*part
        if shape == _LEVEL or len(a) == 1:
            return self._lower(self._grid.cover(a, b, radius), np.float32(z[0]), mark, gap)
        deep, levels = 0.0, np.unique(z)
        if len(a) > 40*len(levels):
            for level in levels.tolist():
                use = z == level
                deep = max(deep, self._lower(self._grid.cover(a[use], b[use], radius), np.float32(level), mark, gap))
            return deep
        order = np.argsort(-z, kind="stable")        # of several strokes over a cell the lowest is the last
        a, b, z = a[order], b[order], z[order].astype(np.float32)
        for some in self._grid.chunks(a, b, radius):
            piece, numbers = self._grid.cells(a[some], b[some], radius)
            self._scratch[numbers] = z[some][piece]
            deep = max(deep, self._lower(numbers, self._scratch[numbers], mark, gap))
        return deep

    def _cut(self, i, j, crashes=None):
        """cuts the whole strokes i .. j"""
        if i >= j:
            return
        for number in range(int(np.searchsorted(self._run_at, i, side="right")) - 1, len(self._runs)):
            first, end = max(int(self._run_at[number]), i), min(int(self._run_at[number + 1]), j)
            if first >= end:
                break
            deep = self._strokes(number, first, end)
            if deep and crashes is not None:
                leg = int(np.searchsorted(self._way, (self._s0[first] + self._s1[first])/2, side="right")) - 1
                piece = int(self._first[leg])
                if crashes and crashes[-1][0] == piece:
                    deep = max(deep, crashes.pop()[1])
                crashes.append((piece, deep))

    # -- kept states
    def _keep_states(self, cancelled):
        """cuts the whole job once and keeps the state from time to time"""
        self._at, self._tables, self._stores, self._singles = [], [], [], []
        self._full = self._single = 0                             # numbers given to whole tiles and to single heights
        self._table = np.zeros(len(self._touched), dtype=np.int64)
        self._touched[:] = True
        self._keep(0)
        self.crashes, size, done, step = [], len(self._z), 0, KEEP_WORK
        while done < size:
            gcode._stop(cancelled)
            self._say(int(95*self._work[done]/self._work[-1]), "Preparing the playback")
            target = max(int(np.searchsorted(self._work, self._work[done] + step, side="right")) - 1, done + 1)
            self._cut(done, min(target, size), self.crashes)
            done = min(target, size)
            self._keep(done)
            if self.kept_bytes > KEEP_BYTES and len(self._at) > 3:
                self._keep_fewer()
                step *= 2
        self._base, self._done, self._part = len(self._at) - 1, size, None
        self._touched[:] = self._dirty[:] = False
        self.time = self.duration

    @property
    def kept_bytes(self):
        """memory of the kept states"""
        pairs = self._singles + [(h, o) for _, h, o in self._stores]
        return sum(table.nbytes for table in self._tables) + sum(h.nbytes + o.nbytes for h, o in pairs)

    def _keep(self, at):
        """keeps the tiles changed since the state before; a table tells for every tile which one it is: the number of
        a whole tile, or -1 - the number of a single height"""
        tiles = np.flatnonzero(self._touched)
        row, column = np.divmod(tiles, self._tiles[1])
        for some in range(0, len(tiles), 512):
            part = slice(some, some + 512)
            h, o = (block[row[part], column[part]] for block in self._blocks)
            even = (h.min((1, 2)) == h.max((1, 2))) & (o.min((1, 2)) == o.max((1, 2)))
            whole = ~even
            self._singles.append((h[even, 0, 0], o[even, 0, 0]))
            self._table[tiles[part][even]] = -1 - self._single - np.arange(int(even.sum()))
            self._single += int(even.sum())
            if whole.any():
                self._stores.append((self._full, h[whole], o[whole]))
                self._table[tiles[part][whole]] = self._full + np.arange(int(whole.sum()))
                self._full += int(whole.sum())
        self._at.append(at)
        self._tables.append(self._table.astype(np.int32))
        self._touched[:] = False

    def _keep_fewer(self):
        """drops every second state, the last one stays; and the tiles only the dropped ones had"""
        self._at, self._tables = self._at[:-1:2] + self._at[-1:], self._tables[:-1:2] + self._tables[-1:]
        used = np.unique(np.concatenate([table[table >= 0] for table in self._tables]))
        stores, given = [], 0
        for first, h, o in self._stores:
            i, j = np.searchsorted(used, (first, first + len(h)))
            if j > i:
                stores.append((given, h[used[i:j] - first], o[used[i:j] - first]))
                given += j - i
        self._stores, self._full = stores, given
        for table in self._tables:
            whole = table >= 0
            table[whole] = np.searchsorted(used, table[whole])
        self._table = self._tables[-1].astype(np.int64)

    def _restore(self, k):
        """goes back or on to the kept state k"""
        table = self._tables[k]
        tiles = np.flatnonzero(self._dirty | (table != self._tables[self._base]))
        numbers, (row, column) = table[tiles], np.divmod(tiles, self._tiles[1])
        single = np.flatnonzero(numbers < 0)
        if len(single):
            starts = np.cumsum([0] + [len(h) for h, _ in self._singles])
            want = -1 - numbers[single]
            which = np.searchsorted(starts, want, side="right") - 1
            for n in np.unique(which).tolist():
                use = single[which == n]
                for block, values in zip(self._blocks, self._singles[n]):
                    block[row[use], column[use]] = values[-1 - numbers[use] - starts[n]][:, None, None]
        starts = np.array([first for first, _, _ in self._stores] + [self._full])
        whole = np.flatnonzero(numbers >= 0)
        which = np.searchsorted(starts, numbers[whole], side="right") - 1
        for n in np.unique(which).tolist():
            use = whole[which == n]
            for block, values in zip(self._blocks, self._stores[n][1:]):
                block[row[use], column[use]] = values[numbers[use] - starts[n]]
        self._touched[tiles] = True
        self._dirty[:] = False
        self._base, self._done = k, self._at[k]

    def seek(self, t):
        """Brings .heights and .owner to the time t. Returns the tiles that may have changed: (n, 2) of (row, column) in
        steps of TILE cells, see area(); none when nothing did."""
        self.time = t = self._clip(t)
        k, s = self._leg_at(t)
        s = float(self._way[k + 1]) if s >= self._length[k] else float(self._way[k]) + s
        done = int(np.searchsorted(self._s1, s, side="right"))
        part = None
        if done < len(self._z) and self._s0[done] < s:
            part = float((s - self._s0[done])/(self._s1[done] - self._s0[done]))
        if (done, part) == (self._done, self._part):
            return np.zeros((0, 2), dtype=np.int64)
        self._touched[:] = False
        if self._part is not None:                                # the stroke at hand was only cut up to the tool
            for cells, heights, marks in reversed(self._undo):
                self._flat[cells], self._marks[cells] = heights, marks
                self._touched[self._tile_of[cells]] = True
        self._undo, self._part = None, None
        if done != self._done:
            k = int(np.searchsorted(self._at, done, side="right")) - 1
            if done < self._done or self._work[self._at[k]] - self._work[self._done] > KEEP_WORK/2:
                self._restore(k)
            self._cut(self._done, done)
            self._done = done
        if part is not None:
            self._undo = []
            self._strokes(int(np.searchsorted(self._run_at, done, side="right")) - 1, done, done + 1, part)
            self._part = part
        return np.argwhere(self._touched.reshape(self._tiles))

    def area(self, tile):
        """(slice of rows, slice of columns) of a tile (row, column)"""
        (i, j), (ny, nx) = tile, self.heights.shape
        return slice(i*TILE, min((i + 1)*TILE, ny)), slice(j*TILE, min((j + 1)*TILE, nx))

    # -- comparison with the part
    @property
    def compared(self):
        """prepare_comparison() is done"""
        return self._roles is not None

    def meanings(self):
        """what comparison() can say about this job besides GONE, STOCK, FITS, REMAINING and OVERCUT"""
        roles = int(np.bitwise_or.reduce(self._roles, axis=None))
        return {what for bit, what in ((_TAB, TAB), (_ALLOWED, ALLOWED), (_HIDDEN, HIDDEN)) if roles & bit}

    def prepare_comparison(self, progress=None, cancelled=None):
        """What comparison() needs and what does not change with the time: how high the stock should be at every cell.
        What is meant to stay is judged by what the whole job leaves standing."""
        if self._roles is not None:
            return
        say = progress if progress is not None else lambda percent, text: None
        here, (ny, nx), tol = self.time, self.heights.shape, FIT_TOL
        say(0, "Comparing with the part")
        top = np.full((ny, nx), -np.inf, dtype=np.float32)
        rows = max(500_000//nx, 1)
        for i in range(0, ny, rows):
            gcode._stop(cancelled)
            say(int(60*i/ny), "Comparing with the part")
            gx, gy = np.meshgrid(self.x, self.y[i:i + rows])
            top[i:i + rows] = np.asarray(self.geometry.top_heights(gx.ravel(), gy.ravel()), float).reshape(gx.shape)
        bottom = float(np.asarray(self.geometry.low, float)[2])
        part = np.isfinite(top)
        try:
            self.seek(self.duration)
            end, owner = self.heights.copy(), self.owner.copy()
        finally:
            self.seek(here)
        gcode._stop(cancelled)
        say(65, "Comparing with the part")
        # tabs: the bridges themselves and the ramps the tool leaves beside them
        beside, tabs = ~part & (end > bottom + tol), np.zeros((ny, nx), dtype=bool)
        goal = np.where(part, top, np.float32(bottom))
        for place, path in enumerate(self.toolpaths):
            if path is None or not path.get("tabs") or not path.get("moves"):
                continue
            highest = max(float(tab["top"]) for tab in path["tabs"])
            lowest = min(float(tab["top"] - tab["height"]) for tab in path["tabs"])
            ramps = beside & (owner == place) & (end <= highest + tol) & (end > lowest + tol)
            tabs |= ramps
            goal[ramps] = end[ramps]
            for tab in path["tabs"]:
                c, along, across = (np.asarray(tab[key], float) for key in ("c", "along", "across"))
                corners = [c + along*tab["width"]*u + across*tab[v] for u, v in
                           ((-0.5, "from"), (0.5, "from"), (0.5, "to"), (-0.5, "to"))]
                bridge = self._inside([np.array(corners)], turned=True) & ~part
                bridge &= (end <= tab["top"] + tol) | (owner == place)      # (else the tool did not get there)
                tabs |= bridge
                goal[bridge] = tab["top"]
        # Stock beside the part stays, unless it still sticks to the part where it should be gone: in the way of a cut
        # around the part, however deep that goes; in holes and gaps the part goes all around; or in a gap at the
        # edge, when the stock is not larger than the part there.
        beside &= ~tabs
        near = part.copy()
        near[1:] |= part[:-1]; near[:-1] |= part[1:]
        near[:, 1:] |= part[:, :-1]; near[:, :-1] |= part[:, 1:]
        label = gcode._pieces(beside)
        edge = np.concatenate((label[0], label[-1], label[:, 0], label[:, -1]))
        low, high = (np.asarray(v, float) for v in (self.geometry.low, self.geometry.high))
        past = np.concatenate([label[:, self.x < low[0] - 1e-6].ravel(), label[:, self.x > high[0] + 1e-6].ravel(),
                               label[self.y < low[1] - 1e-6].ravel(), label[self.y > high[1] + 1e-6].ravel()])
        stock = beside & ~_among(label, np.setdiff1d(label[near & beside], np.intersect1d(edge, past)))
        gcode._stop(cancelled)
        cleared = beside & self._cleared(part, bottom + tol)
        label = gcode._pieces(cleared)
        stock &= ~_among(label, np.unique(label[near & cleared]))
        goal[stock] = end[stock]
        gcode._stop(cancelled)
        say(80, "Comparing with the part")
        # how deep the tools may go: as deep as the user allows it in the solid part
        floor, allowed = np.where(part, top, np.float32(-np.inf)), np.full((ny, nx), np.inf, dtype=np.float32)
        for place, path in enumerate(self.toolpaths):
            own = None
            if gcode._laser(path) is not None:                    # what is drawn is burnt on purpose, wherever that is
                op = gcode._operation(self.job, path)
                if path["kind"] == "laserengrave" or op.get("side") == "on" or \
                        any(ref.get("kind") == "sketch" for ref in op.get("geometry") or ()):
                    burnt = part & (owner == place)
                    allowed[burnt] = np.minimum(allowed[burnt], end[burnt])
                    floor[burnt] = np.minimum(floor[burnt], end[burnt])
            elif path is not None:
                own = gcode._lined(self.job, path) or gcode._allowed(self.job, path, self.geometry)
            for (loops, _, _, lowest, tip, highest), drawn in zip(own.items, own.drawn) if own is not None else ():
                cells = np.nonzero(self._inside(loops) & part & (top <= highest + 0.01))
                level = np.full(len(cells[0]), lowest)
                if tip:
                    c = np.asarray(tip["c"], float)
                    level += np.hypot(self.x[cells[1]] - c[0], self.y[cells[0]] - c[1])*gcode._float(tip.get("slope"))
                if own.topped and path["tool"].get("kind") == "vbit":
                    level += self._flanks(path, drawn, cells, lowest, highest)
                allowed[cells] = np.minimum(allowed[cells], level)
                floor[cells] = np.minimum(floor[cells], level)
        # at a wall a cell belongs to either side: its neighbours have to show the same
        facet = max(1, round(FACET/self.cell))
        if any(path is not None and path["tool"].get("kind") == "vbit" for path in self.toolpaths):
            self._goal, self._floor = -_beside_walls(-goal, 1), _beside_walls(floor, facet)
        else:
            self._goal, self._floor = _spread(goal, 1, np.maximum), _spread(floor, facet, np.minimum)
        # material that this side of the part does not show: under faces that look down
        V, T = np.asarray(self.geometry.V, float).reshape(-1, 3), np.asarray(self.geometry.T, np.int64).reshape(-1, 3)
        P = V[T]
        d, e = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        down = (d[:, 0]*e[:, 1] - d[:, 1]*e[:, 0] < -1e-9) & (P[:, :, 2].max(1) > bottom + tol)
        hidden = self._inside(P[down][:, :, :2], turned=True) & part
        roles = np.zeros((ny, nx), dtype=np.uint8)
        for bit, cells in ((_PART, part), (_TAB, tabs), (_STAYS, stock), (_ALLOWED, allowed < np.inf), (_HIDDEN, hidden)):
            roles[cells] |= bit
        self._roles, self._bottom, self._allowed = roles, bottom, allowed
        say(100, "Compared with the part")

    def _flanks(self, path, loops, cells, lowest, highest):
        """How much higher than its deepest place the cut of a V-bit has to end at the cells: it has the flanks of the
        cone, down from the outline of a groove (loops), or from that side of the strip of a chamfer that lies in the
        part. So a cut that is too deep shows also where the user wants one."""
        a, b = np.concatenate(loops), np.concatenate([np.roll(p, -1, 0) for p in loops])
        cone = gcode._cone(path["tool"])
        width = (highest - lowest)/cone
        if path.get("kind") == "chamfer":
            inner = self.geometry.section_above(highest - 1e-3).offset(-0.9*width).to_polygons()
            if not inner:
                return 0.0
            c, d = np.concatenate(inner), np.concatenate([np.roll(p, -1, 0) for p in inner])
            use = gcode._inside(a, c, d) & gcode._inside(b, c, d)
            a, b = a[use], b[use]
        points = np.column_stack((self.x[cells[1]], self.y[cells[0]]))
        return cone*gcode._depths(points, a, b, np.zeros(len(a)), width)

    def _cleared(self, part, low):
        """cells the cuts along contours and the pockets of the user are there to clear, down to the table: the way of
        the tool and all that is between it and the contour. A cut that does not go through counts only when it goes
        around a whole piece of the part (which then is not free); others may end in the stock as the user wants it."""
        ops, out = {op.get("uid"): op for op in self.job.get("operations") or []}, np.zeros(part.shape, dtype=bool)
        label = None
        for path in self.toolpaths:
            keeps, op = path.get("keeps") or () if path is not None else (), None
            for side in ("outside", "inside"):
                items = [item for item in keeps if item["side"] == side]
                shallow = [item for item in items if item["bottom"] > low]
                if shallow:
                    items = [item for item in items if item["bottom"] <= low]
                if shallow and side == "outside":
                    label = gcode._pieces(part) if label is None else label
                    items += self._around(shallow, label)
                loops = [np.asarray(loop, float) for item in items for loop in item["contour"]]
                if not loops:
                    continue
                op = op or ops.get(path.get("op")) or {}
                wide = gcode._float(path["tool"].get("diameter")) + gcode._float(op.get("stock_to_leave")) + \
                    gcode._float(op.get("finish")) - 1.5*self.cell
                area = self._inside(loops)
                if side == "outside":
                    area |= self._along(loops, wide)
                elif path.get("kind") == "profile":               # (inside of an opening a piece may be left)
                    area &= self._along(loops, wide)
                out |= area
        return out

    def _around(self, items, label):
        """those of the outside contours of one toolpath (see "keeps" of paths.generate) that go around a whole piece
        of the part, together with the others or alone. label: the number of the piece at every cell, see
        gcode._pieces"""
        contours = [[np.asarray(loop, float) for loop in item["contour"]] for item in items]
        loops = [loop for contour in contours for loop in contour]
        free = ~(self._inside(loops) | self._along(loops, 2*self.cell + 0.05))
        # (+ 1: no piece is -1; a few cells are no piece but the sharp tip of one)
        whole = (np.bincount(label[free] + 1, minlength=int(label.max()) + 2) == 0) & (np.bincount(label.ravel() + 1) >= 10)
        whole[0] = False
        return [item for item, contour in zip(items, contours) if whole[label[self._inside(contour)] + 1].any()] \
            if whole.any() else []

    def _along(self, loops, distance):
        """cells not farther than this from the outlines"""
        ny, nx = self.heights.shape
        out = np.zeros(self._flat.size, dtype=bool)
        a, b = np.concatenate(loops), np.concatenate([np.roll(p, -1, 0) for p in loops])
        out[self._grid.cover(a, b, max(distance, self.cell))] = True
        return out.reshape(-1, self._grid.nx)[:ny, :nx]

    def _inside(self, loops, turned=False):
        """cells inside of polygons (counter-clockwise, holes clockwise); turned: every polygon is taken as
        counter-clockwise"""
        ny, nx = self.heights.shape
        if not len(loops):
            return np.zeros((ny, nx), dtype=bool)
        if turned and isinstance(loops, np.ndarray):              # triangles, or others of one size
            a, b = loops, np.roll(loops, -1, 1)
            sign = np.sign((a[:, :, 0]*b[:, :, 1] - b[:, :, 0]*a[:, :, 1]).sum(1))
            sign = np.repeat(sign, loops.shape[1])
            a, b = a.reshape(-1, 2), b.reshape(-1, 2)
        else:
            a, b = np.concatenate(loops), np.concatenate([np.roll(p, -1, 0) for p in loops])
            sign = np.ones(len(a))
            if turned:
                sign = np.repeat([np.sign((p[:, 0]*np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1)*p[:, 1]).sum())
                                  for p in loops], [len(p) for p in loops])
        sign = np.where(b[:, 1] < a[:, 1], sign, -sign)           # downwards: from here on inside
        a, b = np.where((b[:, 1] < a[:, 1])[:, None], b, a), np.where((b[:, 1] < a[:, 1])[:, None], a, b)
        first = np.clip(np.ceil((a[:, 1] - self.y[0])/self.cell), 0, ny).astype(np.int64)
        count = np.clip(np.ceil((b[:, 1] - self.y[0])/self.cell), 0, ny).astype(np.int64) - first
        steps = np.zeros(ny*(nx + 1), dtype=np.float32)
        ends, i = np.cumsum(count), 0
        while i < len(a):                                         # in portions of about a million rows
            j = max(i + 1, int(np.searchsorted(ends, (ends[i - 1] if i else 0) + 1_000_000, side="right")))
            own, part = gcode._spread(count[i:j])
            own += i
            row = first[own] + part
            at = a[own, 0] + (b[own, 0] - a[own, 0])*(self.y[row] - a[own, 1])/np.maximum(b[own, 1] - a[own, 1], 1e-30)
            column = np.clip(np.ceil((at - self.x[0])/self.cell), 0, nx).astype(np.int64)
            steps += np.bincount(row*(nx + 1) + column, weights=sign[own], minlength=len(steps)).astype(np.float32)
            i = j
        return np.cumsum(steps.reshape(ny, nx + 1), axis=1)[:, :nx] > 0.5

    def cut_as_allowed(self, rows=slice(None), columns=slice(None)):
        """cells [rows, columns] where the user lets a tool cut as deep into the solid part as it is cut now. One that
        is deeper lies at a wall of the part and shows what is beside it."""
        self.prepare_comparison()
        at = rows, columns
        z = self.heights[at]
        return (z < self._goal[at] - FIT_TOL) & (z >= self._allowed[at] - FIT_TOL)

    def comparison(self, rows=slice(None), columns=slice(None)):
        """(what, difference) of the cells [rows, columns], all by default. what (uint8):

        GONE       nothing is left                            STOCK    stock beside the part that is meant to stay
        FITS       the surface of the part                    TAB      a holding tab
        REMAINING  material the part does not have            ALLOWED  cut into the part where the user wants it
        OVERCUT    cut into the part (a gouge)                HIDDEN   fits, but there is an overhang: what is left
                                                                       under it cannot be seen (or cut) from here

        difference (float32, mm): how much too high (+) or too low (-) the stock is, 0 where neither counts. At walls
        it is what the neighbours agree on, so it never says more than there is."""
        self.prepare_comparison()
        at = rows, columns
        z, goal, roles = self.heights[at], self._goal[at], self._roles[at]
        difference = np.maximum(z - goal, 0.0) + np.minimum(z - self._floor[at], 0.0)
        difference[(roles & _STAYS) > 0] = 0.0
        what = _BY_ROLE[roles]
        what[self.cut_as_allowed(rows, columns)] = ALLOWED
        what[(what == TAB) & (z <= self._bottom + FIT_TOL)] = STOCK
        what[(roles == 0) & (z > self._bottom + FIT_TOL)] = FITS     # (the wall of the part goes through the cell)
        what[z <= self.low[2] + 1e-3] = GONE
        what[difference > FIT_TOL + 1e-4] = REMAINING
        what[difference < -FIT_TOL - 1e-4] = OVERCUT
        return what, difference


def _among(label, wanted):
    """cells whose piece (see _pieces of the G-code part) is one of these"""
    use = np.zeros(int(label.max()) + 2, dtype=bool)               # (-1, no piece, is the last one)
    use[wanted] = True
    use[-1] = False
    return use[label]


def _spread(values, cells, pick):
    """highest (np.maximum) or lowest (np.minimum) value of the cells around every cell, so many in each direction"""
    for axis in (0, 1):
        values = np.moveaxis(values, axis, 0)
        out = values.copy()
        for k in range(1, min(cells, len(values) - 1) + 1):
            pick(out[k:], values[:-k], out=out[k:])
            pick(out[:-k], values[k:], out=out[:-k])
        values = np.moveaxis(out, 0, axis)
    return values


def _beside_walls(values, cells):
    """_spread(.., np.minimum) for walls only: on a slope a cell keeps its own height, so that a chamfer that is cut
    too deep shows. A step down to one side counts as far as the other side does not rise as much."""
    for axis in (0, 1):
        values = np.moveaxis(values, axis, 0)
        out = values.copy()
        for k in range(1, min(cells, len(values) - 1) + 1):
            one = np.concatenate((np.repeat(values[:1], k, 0), values[:-k]))
            two = np.concatenate((values[k:], np.repeat(values[-1:], k, 0)))
            with np.errstate(invalid="ignore"):
                rise = np.maximum(one, two) - values
            rise[~(np.isfinite(rise) & (rise > 0))] = 0
            np.minimum(out, np.minimum(one, two) + rise, out=out)
        values = np.moveaxis(out, 0, axis)
    return values


def _shade(x, y, z):
    """level of brightness of a surface with this normal (not zero)"""
    lit = 0.5 + 0.5*(x*_LIGHT[0] + y*_LIGHT[1] + z*_LIGHT[2])/np.sqrt(x*x + y*y + z*z)
    return np.minimum(lit*_LEVELS, _LEVELS - 1).astype(np.uint8)


_FLAT, _BELOW = int(_shade(np.float64(0), np.float64(0), np.float64(1))), _LEVELS//2    # (below: as if lit a little)


class Surface:
    """The stock of a Playback as quads: flat tops, upright walls, the sides and the underside of the stock; nothing
    where it is cut through. Light and colour are in the corners, which are counter-clockwise as seen from outside.
    Equal cells are joined, tile by tile.

    .data       (n, 4) VERTEX, corners of the quads; draw the first .size of them. Between those of the tiles there
                are empty ones (all corners at zero), so that a tile can grow a little where it is
    changes()   what of .data is new since the last call"""

    def __init__(self, play):
        self.play, (ny, nx), h = play, play.heights.shape, _HALO
        self.tiles = rows, columns = play._tiles
        self._x, self._y = play.low[0] + np.arange(nx + 1)*play.cell, play.low[1] + np.arange(ny + 1)*play.cell
        self._x[-1], self._y[-1] = play.high[:2]
        self._low, self._high = np.float32(play.low[2]), np.float32(play.high[2])
        # steps from cell to cell up to this are a slope, higher ones walls: the flanks of a V-bit are slopes
        steep = max((gcode._cone(path["tool"]) for path in play.toolpaths
                     if path is not None and path["tool"].get("kind") == "vbit"), default=0.0)
        self._slope = min(max(1.2, 1.32*steep), 5.0)*play.cell
        shape = rows*TILE + 2*h, columns*TILE + 2*h
        self._z, self._class = np.full(shape, self._low, dtype=np.float32), np.zeros(shape, dtype=np.uint8)
        self._start, self._room, self._count = (np.zeros(rows*columns, dtype=np.int64) for _ in range(3))
        self.data, self.size = np.zeros((0, 4), dtype=VERTEX), 0
        self._new, self._whole = [], True
        self.kind = None

    def paint(self, kind, colors):
        """Shows everything anew. kind: MATERIAL, OPERATION or COMPARED; colors: (classes, 3), rgb 0 .. 1 of UNCUT,
        RAPID and the classes from FIRST on: what is cut / the toolpaths by their place / AS_IT_IS, then the steps of
        MORE and of LESS."""
        self.kind, self._colors = kind, np.asarray(colors, float)
        # a wall belongs to the tool that has made it, so to the cell at its foot; where stock and part are
        # compared to the material that stands there, unless the foot is too low
        self._by_foot = np.ones(256, dtype=bool)
        if kind == COMPARED:
            self._by_foot[:] = False
            self._by_foot[RAPID] = self._by_foot[FIRST_LESS:] = True
        self.update()

    # -- the cells
    def _take(self, rows, columns):
        """height and class of the cells as they are now"""
        play, h = self.play, _HALO
        there = slice(rows.start + h, rows.stop + h), slice(columns.start + h, columns.stop + h)
        z, owner = play.heights[rows, columns], play.owner[rows, columns]
        is_open = z <= self._low + 1e-3
        z = np.maximum(z, self._low)
        z[is_open] = self._low
        self._z[there] = z
        if self.kind == COMPARED:
            what, difference = play.comparison(rows, columns)
            kind = _CLASS_OF[what]
            kind[(what == GONE) & play.cut_as_allowed(rows, columns)] = _CLASS_OF[ALLOWED]     # (for the walls around)
            for value, first, limits, sign in ((REMAINING, FIRST_MORE, MORE, 1), (OVERCUT, FIRST_LESS, LESS, -1)):
                cells = np.nonzero(what == value)
                if len(cells[0]):
                    kind[cells] = first + np.searchsorted(limits, sign*difference[cells])
        elif self.kind == OPERATION:
            kind = (np.maximum(owner, 0) % (256 - FIRST) + FIRST).astype(np.uint8)
            kind[owner == RAW] = UNCUT
        else:
            kind = np.where(owner == RAW, UNCUT, FIRST).astype(np.uint8)
        kind[owner <= CRASH] = RAPID
        self._class[there] = kind

    def update(self, tiles=None):
        """New quads for these tiles, (n, 2) as seek() returns them, or for all"""
        rows, columns = self.tiles
        if tiles is None or 3*len(tiles) > rows*columns:
            self._take(slice(0, self.play.heights.shape[0]), slice(0, self.play.heights.shape[1]))
            numbers = np.arange(rows*columns)
        elif not len(tiles):
            return
        else:
            for tile in tiles:
                self._take(*self.play.area(tile))
            around = np.zeros((rows + 2, columns + 2), dtype=bool)     # (walls and light reach over the edge)
            for i in range(3):
                for j in range(3):
                    around[tiles[:, 0] + i, tiles[:, 1] + j] = True
            numbers = np.flatnonzero(around[1:-1, 1:-1])
        parts = [self._quads(numbers[i:i + 128]) for i in range(0, len(numbers), 128)]
        quads = np.concatenate([part[0] for part in parts]) if len(parts) > 1 else parts[0][0]
        self._put(numbers, np.concatenate([part[1] for part in parts]), quads)

    # -- the quads
    def _quads(self, numbers):
        """(quads, how many for each tile) of some tiles"""
        row, column = np.divmod(numbers, self.tiles[1])
        h, side, (sy, sx), n = _HALO, TILE + 2*_HALO, self._z.strides, len(numbers)
        view = lambda a: np.lib.stride_tricks.as_strided(
            a, (*self.tiles, side, side), (TILE*a.strides[0], TILE*a.strides[1], *a.strides), writeable=False)
        z, kind = view(self._z)[row, column], view(self._class)[row, column]
        even = (z.min((1, 2)) == z.max((1, 2))) & (kind.min((1, 2)) == kind.max((1, 2)))
        found, own = [], []
        def add(tile, corners, z, kind, level):
            """corners: x and y of the four corners, z: their heights"""
            if len(tile):
                found.append(self._corners(corners, z, kind, level)); own.append(tile)
        def flat(tile, r0, r1, c0, c1, z, kind, level, under=False):
            gap = 0.01*self.play.cell                             # (overlaps a little: no light through the joints)
            r, c = row[tile]*TILE, column[tile]*TILE
            x0, x1, y0, y1 = self._x[c + c0] - gap, self._x[c + c1] + gap, self._y[r + r0] - gap, self._y[r + r1] + gap
            around = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
            add(tile, around[::-1] if under else around, (z, z, z, z), kind, level)
        whole = np.flatnonzero(even & (z[:, h, h] > self._low))
        zero, full = np.zeros(len(whole), dtype=np.int64), np.full(len(whole), TILE)
        flat(whole, zero, full, zero, full, z[whole, h, h], kind[whole, h, h], _FLAT)
        flat(whole, zero, full, zero, full, self._low, UNCUT, _BELOW, True)
        rest = np.flatnonzero(~even)
        if len(rest):
            if len(rest) < n:
                z, kind = z[rest], kind[rest]
            inner = slice(h, h + TILE)
            level = self._levels(z)
            top, there = z[:, inner, inner], z[:, inner, inner] > self._low
            key = np.ascontiguousarray(top).view(np.uint32).astype(np.uint64)
            key |= kind[:, inner, inner].astype(np.uint64) << np.uint64(32)
            if level is not None:
                key |= level[:, 1:-1, 1:-1].astype(np.uint64) << np.uint64(40)
            at, (t, r0, r1, c0, c1) = _rectangles(key, there)
            key = key.reshape(-1)[at]
            flat(rest[t], r0, r1, c0, c1, top.reshape(-1)[at], (key >> np.uint64(32)).astype(np.uint8),
                 _FLAT if level is None else (key >> np.uint64(40)).astype(np.uint8))
            _, (t, r0, r1, c0, c1) = _rectangles(np.zeros(there.shape, dtype=np.uint8), there)
            flat(rest[t], r0, r1, c0, c1, self._low, UNCUT, _BELOW, True)
            smooth = _blurred(z)
            for across in (0, 1):                                  # walls that look along y, then along x
                turn = (lambda a: a.transpose(0, 2, 1)) if across else (lambda a: a)
                first = (column if across else row)[rest] == 0
                t, e, k0, k1, low, high, up, kinds, levels = self._walls(
                    turn(z), turn(kind), None if level is None else turn(level), turn(smooth), first, across)
                r, c = row[rest[t]]*TILE, column[rest[t]]*TILE
                gap = 0.01*self.play.cell
                if across:
                    x0 = x1 = self._x[c + e]
                    y0, y1 = self._y[r + k0] - gap, self._y[r + k1] + gap
                else:
                    y0 = y1 = self._y[r + e]
                    x0, x1 = self._x[c + k0] - gap, self._x[c + k1] + gap
                ahead = up == bool(across)     # (counter-clockwise as seen from outside)
                x0, x1, y0, y1 = (np.where(ahead, a, b) for a, b in ((x0, x1), (x1, x0), (y0, y1), (y1, y0)))
                add(rest[t], ((x0, y0), (x1, y1), (x1, y1), (x0, y0)), (low, low, high, high), kinds, levels)
        if not found:
            return np.zeros((0, 4), dtype=VERTEX), np.zeros(n, dtype=np.int64)
        quads, own = np.concatenate(found), np.concatenate(own)
        return quads[np.argsort(own.astype(np.uint16), kind="stable")], np.bincount(own, minlength=n)

    def _corners(self, corners, z, kind, level):
        quads = np.empty((len(corners[0][0]), 4), dtype=VERTEX)
        color = self._colors[np.minimum(kind, len(self._colors) - 1)]*(0.32 + 0.74*np.asarray(level, float)/_LEVELS)[..., None]
        deep = 0.2/max(float(self._high - self._low), 1e-6)       # deeper is a little darker
        for k in range(4):
            corner = quads[:, k]
            corner["p"][:, 0], corner["p"][:, 1], corner["p"][:, 2] = *corners[k], z[k]
            shade = 255.0*(1.0 - deep*np.maximum(self._high - np.asarray(z[k], float), 0.0))
            corner["c"][:, :3] = np.clip(color*np.asarray(shade)[..., None], 0, 255)
            corner["c"][:, 3] = 255
        return quads

    def _levels(self, z):
        """brightness of the tops of tiles and one cell around them, None: all are flat. Small steps from cell to cell
        are a slope (ramps, the cone of a drill), large ones are walls."""
        h, some = _HALO, slice(_HALO - 2, _HALO + TILE + 2)
        z, small = z[:, some, some], self._slope
        slopes, any_slope = [], False
        for axis in (2, 1):
            step = np.diff(z, axis=axis)
            use = np.abs(step) <= small
            step[~use] = 0
            if not step.any():
                slopes.append(None)
                continue
            any_slope = True
            one, two = (slice(None), slice(1, -1), slice(None, -1)), (slice(None), slice(1, -1), slice(1, None))
            if axis == 1:
                one, two = (one[0], one[2], one[1]), (two[0], two[2], two[1])
            slopes.append((step[one] + step[two])/np.maximum(use[one].astype(np.float32) + use[two], 1)/self.play.cell)
        if not any_slope:
            return None
        x, y = (np.float32(0) if slope is None else -slope for slope in slopes)
        return _shade(x, y, np.float32(1))

    def _walls(self, z, kind, level, smooth, first, across):
        """Upright steps between a cell and the one before it: (tile, edge, from, to, z low, z high, up, class, level).
        up: the one before is higher, the wall looks to the cell after it.
        Arrays (tile, across the wall, along it); first: the tile is at the edge of the stock."""
        h, along = _HALO, slice(_HALO, _HALO + TILE)
        a, b = z[:, h - 1:h + TILE, along], z[:, h:h + TILE + 1, along]
        step = a != b
        step[~first, 0] = False                                    # (the last edge of the tile before)
        at = np.flatnonzero(step)
        t, e, k = np.unravel_index(at, step.shape)
        a, b = a[t, e, k], b[t, e, k]
        up, low, high = a > b, np.minimum(a, b), np.maximum(a, b)
        kinds = kind[t, h - 1 + e, h + k], kind[t, h + e, h + k]
        foot, head = np.where(up, kinds[1], kinds[0]), np.where(up, kinds[0], kinds[1])
        kinds = np.where(self._by_foot[foot], foot, head)
        if self.kind == COMPARED:
            # below a chamfer the user wants there is the wall of the part, unless the part was cut away before it too
            kinds[(kinds == _CLASS_OF[ALLOWED]) & (foot != _CLASS_OF[ALLOWED])] = _CLASS_OF[FITS]
        # the light comes from the direction the steps around have in common: round walls look round
        o = h - _BLUR
        e0, e1, k0 = o - 1 + e, o + e, o + k
        fall = smooth[t, e0, k0] - smooth[t, e1, k0]
        aside = (smooth[t, e0, k0 - 1] - smooth[t, e0, k0 + 1] + smooth[t, e1, k0 - 1] - smooth[t, e1, k0 + 1])/4
        plain = np.abs(fall) + np.abs(aside) < 0.08*(high - low)   # (a thin wall: both sides are equally low)
        fall[plain], aside[plain] = np.where(up, 1, -1)[plain], 0
        levels = _shade(*((fall, aside) if across else (aside, fall)), np.float32(0))
        slope = (high - low <= self._slope) & (low > self._low)
        if slope.any():
            of = t[slope], np.where(up, 0, 1)[slope] + e[slope], 1 + k[slope]
            levels[slope] = _FLAT if level is None else level[of]
        new = np.ones(len(at), dtype=bool)
        new[1:] = (at[1:] != at[:-1] + 1) | (k[1:] == 0) | (low[1:] != low[:-1]) | (high[1:] != high[:-1]) | \
            (kinds[1:] != kinds[:-1]) | (levels[1:] != levels[:-1]) | (up[1:] != up[:-1])
        i = np.flatnonzero(new)
        size = np.diff(np.r_[i, len(at)])
        return t[i], e[i], k[i], k[i] + size, low[i], high[i], up[i], kinds[i], levels[i]

    # -- their places in .data
    def _put(self, numbers, count, quads):
        """stores the quads of these tiles, where there is room for them"""
        first = np.cumsum(count) - count
        self._count[numbers] = count
        fits = count <= self._room[numbers]
        for some in (numbers[fits], numbers[~fits]):               # what was there
            old = _ranges(self._start[some], self._room[some])
            self.data[old] = 0
            self._new.append((self._start[some], self._room[some]))
        grown = numbers[~fits]
        room = self._count[grown] + self._count[grown]//4 + 3
        self._start[grown], self._room[grown] = self.size + np.cumsum(room) - room, room
        self.size += int(room.sum())
        used = int(self._room.sum())
        if self.size > len(self.data) or self.size > 2*used + 4096:
            # everything is packed anew
            old, keep = self.data, np.ones(len(self._start), dtype=bool)
            keep[grown] = False
            start, kept = self._start.copy(), np.flatnonzero(keep)
            self._start = np.cumsum(self._room) - self._room
            self.size = used
            self.data = np.zeros((used + used//2 + 1024, 4), dtype=VERTEX)
            self.data[_ranges(self._start[kept], self._count[kept])] = old[_ranges(start[kept], self._count[kept])]
            self._whole = True
        else:
            self._new.append((self._start[grown], self._room[grown]))
        self.data[_ranges(self._start[numbers], count)] = quads[_ranges(first, count)]

    def changes(self):
        """What is new in .data: None: all of it (it may be another array), else [(first, end)] of quads"""
        new, whole, self._new, self._whole = self._new, self._whole, [], False
        if whole:
            return None
        if not new:
            return []
        start, room = (np.concatenate([part[k] for part in new]) for k in (0, 1))
        order = np.argsort(start)
        start, end = start[order], np.maximum.accumulate((start + room)[order])
        if not len(start):
            return []
        i = np.flatnonzero(np.r_[True, start[1:] > end[:-1] + 256])    # (near ones go together)
        return list(zip(start[i].tolist(), end[np.r_[i[1:], len(start)] - 1].tolist()))


_CLASS_OF = np.zeros(8, dtype=np.uint8)
_CLASS_OF[list(AS_IT_IS)] = FIRST + np.arange(len(AS_IT_IS))


def _ranges(start, count):
    """the numbers start .. start + count - 1 of all, one after the other"""
    ends = np.cumsum(count)
    return np.repeat(start - ends + count, count) + np.arange(int(ends[-1]) if len(ends) else 0)


def _blurred(z):
    """mean height of the cells around, without the outermost _BLUR"""
    for axis in (1, 2):
        z = np.moveaxis(z, axis, 0)
        sums = np.cumsum(np.concatenate((np.zeros_like(z[:1]), z)), axis=0)
        z = np.moveaxis((sums[2*_BLUR + 1:] - sums[:-2*_BLUR - 1])/(2*_BLUR + 1), 0, axis)
    return z


def _rectangles(key, use):
    """Joins the cells of (tile, row, column) with use and an equal key to rectangles: runs along a row, equal runs of
    rows one below the other. (flat index of their first cell, (tile, row, row after, column, column after))"""
    side = key.shape[-1]
    start = use.copy()
    start[:, :, 1:] &= (key[:, :, 1:] != key[:, :, :-1]) | ~use[:, :, :-1]
    stop = use.copy()
    stop[:, :, :-1] &= start[:, :, 1:] | ~use[:, :, 1:]
    size = np.zeros(key.shape, dtype=np.int16)
    size[start] = np.flatnonzero(stop) - np.flatnonzero(start) + 1
    more = np.zeros(key.shape, dtype=bool)                         # goes on from the row before
    more[:, 1:] = start[:, 1:] & (size[:, 1:] == size[:, :-1]) & (key[:, 1:] == key[:, :-1])
    down = np.flatnonzero(start.transpose(0, 2, 1))                # the runs, column by column
    first = np.flatnonzero(~more.transpose(0, 2, 1).reshape(-1)[down])
    rows = np.diff(np.r_[first, len(down)])
    tile, column, row = np.unravel_index(down[first], (len(key), side, side))
    at = (tile*side + row)*side + column
    return at, (tile, row, row + rows, column, column + size.reshape(-1)[at])
