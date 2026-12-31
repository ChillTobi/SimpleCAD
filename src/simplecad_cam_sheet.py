"""CAM add-on: the setup sheet, a page (PDF) to take along to the machine.

It shows the stock from above and from the front with the part, the work origin and the area the tools pass over,
the tools in their order with file, speed, depth and stick-out, where Z zero is after every tool change, the open
warnings and a list to tick off. All numbers come from the finished programs (see simplecad_cam_gcode.programs) and
the toolpaths they were written from, so the sheet says what the files do.

    rows = tool_rows(job, programs, geometry, op_times)     one per tool that is put in
    write_sheet(path, sheet)                                sheet: see new_sheet
"""
import math
import os
import re

import numpy as np
from PyQt5.QtCore import QBuffer, QIODevice, QMarginsF, QPointF, QRectF, Qt
from PyQt5.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QImage, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen,
                         QPolygonF)

import simplecad_cam_gcode as gcode
import simplecad_cam_laser as laser
import simplecad_cam_clamps as clamps

DPI = 300
MM = DPI / 25.4                          # dots in a millimetre of the page
PAGE = (210.0, 297.0)                    # A4
MARGIN, FOOT = 12.0, 14.0
INK, GREY, LINE = QColor("#111111"), QColor("#5a5f66"), QColor("#b9bec5")
PALE, ALERT = QColor("#eef1f4"), QColor("#b03a00")
STOCK, PART, SWEPT = QColor("#eadfc8"), (QColor("#6f91b3"), QColor("#dbe8f4")), QColor("#ff8c1a")
CLAMPED = QColor("#6a3fb5")
SIDES = {"+Z": "as drawn (+Z up)", "-Z": "turned over: the −Z side is up", "+X": "the +X side is up",
         "-X": "the −X side is up", "+Y": "the +Y side is up", "-Y": "the −Y side is up"}
PICTURE = 1300                           # dots of the longer side of the view from above


# ── what is on the sheet ──────────────────────────────────────────────────────
def tool_rows(job, programs, geometry, op_times):
    """[{"program": its number from 0, "tool", "operations": [names], "speeds": of each operation, "feed": highest while cutting, "lowest":
    Z in work coordinates, "below": mm below the stock, "reach": mm the tool sticks into the raw stock at its deepest
    place, "seconds", "surface": Z of the top of the material when this tool is put in, "faced": whether that is a
    milled surface}], one for every time a tool is put in"""
    machine = job.get("machine") or {}
    origin = gcode.stock_origin(job, geometry.stock_low, geometry.stock_high)
    names = {op.get("uid"): op.get("name") for op in job.get("operations") or []}
    top, bottom, rows = float(geometry.stock_high[2]), float(geometry.stock_low[2]), []
    for number, program in enumerate(programs):
        if program.get("laser"):                   # ("speeds": percent of its power; "lowest" is where it has burnt to)
            for path in program["toolpaths"]:
                if not rows or rows[-1]["program"] != number:
                    rows.append({"program": number, "tool": path["tool"], "operations": [], "speeds": [], "feed": 0, "laser": True,
                                 "lowest": math.inf, "seconds": 0.0, "surface": program["surface"], "faced": program["faced"]})
                row = rows[-1]
                row["operations"].append(names.get(path.get("op")) or path.get("name") or "Operation")
                row["speeds"].append(f"{path['power']:g} %")
                row["feed"] = max(row["feed"], gcode._capped(path["feeds"]["cut"], machine.get("max_feed")))
                row["lowest"] = min(row["lowest"], max(min(path["depths"]), bottom) - float(origin[2]))
                row["seconds"] += float((op_times or {}).get(path.get("op"), 0.0))
            continue
        stops = iter(program["stops"])
        for k, path in enumerate(program["toolpaths"]):
            if k == 0 or not gcode._same_tool(program["toolpaths"][k - 1]["tool"], path["tool"]):
                start = program if k == 0 else next(stops)
                rows.append({"program": number, "tool": path["tool"], "operations": [], "speeds": [], "feed": 0,
                             "lowest": math.inf, "seconds": 0.0, "surface": start["surface"], "faced": start["faced"]})
            row, moves = rows[-1], gcode._Moves(path)
            row["operations"].append(names.get(path.get("op")) or path.get("name") or "Operation")
            row["speeds"].append(gcode._capped(path["speed"], machine.get("max_speed")))
            cutting = moves.kind != gcode.RAPID
            if cutting.any():
                row["feed"] = max(row["feed"], gcode._capped(moves.feed[cutting].max(), machine.get("max_feed")))
                row["lowest"] = min(row["lowest"], float(moves.b[cutting, 2].min() - origin[2]))
            row["seconds"] += float((op_times or {}).get(path.get("op"), 0.0))
    for row in rows:
        lowest = row["lowest"] + float(origin[2])
        row["below"], row["reach"] = max(bottom - lowest, 0.0), max(top - lowest, 0.0)
    return rows


def new_sheet(job, programs, geometry, op_times, *, title="", project="", files=None, written="", seconds=0.0,
              warnings=()):
    """What write_sheet draws. files: names of the G-code files, None when they are not written yet; warnings: the
    texts of the check, as they are shown in the window; written: date and time."""
    return {"job": job, "geometry": geometry, "programs": programs, "title": title, "project": project, "files": files,
            "written": written, "seconds": seconds, "warnings": list(warnings),
            "origin": gcode.stock_origin(job, geometry.stock_low, geometry.stock_high),
            "rows": tool_rows(job, programs, geometry, op_times)}


def _swept(sheet):
    """[(diameter, [polylines in setup coordinates])]: where the tools pass lower than the way between two operations"""
    origin, job, out = sheet["origin"], sheet["job"], []
    safe = gcode._heights(job, float(sheet["geometry"].stock_high[2]))[0] - float(origin[2]) - 1e-3
    for program in sheet["programs"]:
        shift, beam = origin[:2], bool(program.get("laser"))
        if beam:                                   # (its program tells the place of the spindle)
            shift = shift + np.array(laser.offset_of(job["machine"]))
        marks, tools = program["lines"], [path["tool"] for path in program["toolpaths"]]
        for _code, a, b, arc, _feed, _speed, line in gcode.interpret(program["text"]).moves:
            mark = marks[line - 1] if 0 < line <= len(marks) else None
            if mark is None or (not _speed if beam else min(a[2], b[2]) > safe):
                continue
            points = [a[:2], b[:2]]
            if arc is not None:
                cx, cy, ccw, sweep = arc
                radius, start = math.hypot(a[0] - cx, a[1] - cy), math.atan2(a[1] - cy, a[0] - cx)
                angles = start + np.linspace(0.0, sweep if ccw else -sweep, max(int(sweep / 0.15), 2))
                points = np.column_stack((cx + radius * np.cos(angles), cy + radius * np.sin(angles)))
            size = float(tools[mark[0]].get("diameter") or 0.0)
            line = np.asarray(points, float) + shift
            if out and out[-1][0] == size and np.abs(out[-1][1][-1][-1] - line[0]).max() < 1e-3:
                out[-1][1][-1] = np.concatenate((out[-1][1][-1], line[1:]))
            elif out and out[-1][0] == size:
                out[-1][1].append(line)
            else:
                out.append((size, [line]))
    return out


def _reach_of(swept):
    """(low, high) in X and Y of the area the tools pass over, or None"""
    ends = [(line.min(0) - size / 2, line.max(0) + size / 2) for size, lines in swept for line in lines]
    return (np.min([low for low, _ in ends], 0), np.max([high for _, high in ends], 0)) if ends else None


# ── the page ──────────────────────────────────────────────────────────────────
class _Page:
    """Draws texts and tables from top to bottom in millimetres and starts a new page when one is full."""

    def __init__(self, writer, painter, head):
        self.writer, self.p, self.head = writer, painter, head
        self.y, self.number = MARGIN, 1

    def font(self, size=8.5, bold=False):
        font = QFont("Arial")
        font.setPointSizeF(size)
        font.setBold(bold)
        return font

    def fitted(self, text, width, size=8.5, bold=False):
        """The text with line breaks in words that are too long for a line, as file names are: they have no spaces, but
        their end tells the files apart. Behind a _ - or . when there is one in the last half of the line."""
        metrics, limit = QFontMetricsF(self.font(size, bold), self.writer), width * MM - 2
        def cut(found):
            word, pieces = found.group(0), []
            while len(word) > 1 and metrics.horizontalAdvance(word) > limit:
                n = next((n for n in range(len(word) - 1, 1, -1) if metrics.horizontalAdvance(word[:n]) <= limit), 1)
                n = next((k for k in range(n, n // 2, -1) if word[k - 1] in "_-."), n)
                pieces.append(word[:n])
                word = word[n:]
            return "\n".join(pieces + [word])
        return re.sub(r"\S+", cut, text)

    def height(self, text, width, size=8.5, bold=False):
        """mm a text takes in this width"""
        box = QFontMetricsF(self.font(size, bold), self.writer).boundingRect(
            QRectF(0, 0, width * MM, 1e6), int(Qt.TextWordWrap), self.fitted(text, width, size, bold))
        return box.height() / MM

    def width(self, text, size=8.5, bold=False):
        return QFontMetricsF(self.font(size, bold), self.writer).horizontalAdvance(text) / MM

    def text(self, x, y, width, text, size=8.5, bold=False, color=INK, align=Qt.AlignLeft):
        self.p.setFont(self.font(size, bold))
        self.p.setPen(QPen(color))
        height = self.height(text, width, size, bold)
        self.p.drawText(QRectF(x * MM, y * MM, width * MM, (height + 2) * MM),
                        int(align | Qt.AlignTop | Qt.TextWordWrap),
                        self.fitted(text, width, size, bold))
        return height

    def line(self, x0, y0, x1, y1, color=LINE, width=0.2, style=Qt.SolidLine):
        self.p.setPen(QPen(color, width * MM, style, Qt.FlatCap))
        self.p.drawLine(QPointF(x0 * MM, y0 * MM), QPointF(x1 * MM, y1 * MM))

    def room(self, height):
        """Goes to a new page when this height does not fit on this one any more."""
        if self.y + height > PAGE[1] - MARGIN - FOOT and self.y > MARGIN + 12:
            self.foot()
            self.writer.newPage()
            self.number += 1
            self.y = MARGIN
            self.y += self.text(MARGIN, self.y, PAGE[0] - 2 * MARGIN, f"{self.head} (page {self.number})", 9, True, GREY)
            self.y += 4

    def foot(self):
        y = PAGE[1] - MARGIN - 7
        self.line(MARGIN, y, PAGE[0] - MARGIN, y)
        self.text(MARGIN, y + 1.2, PAGE[0] - 2 * MARGIN - 20,
                  "This sheet belongs to the G-code named on it and to no other. The program " + (
                      "knows no other clamps than those above, and not the " if self.clamps else "does not know your clamps, the ") +
                  "real size of your stock or where you set the zero point.", 6.5, False, GREY)
        self.text(PAGE[0] - MARGIN - 20, y + 1.2, 20, f"Page {self.number}", 7, False, GREY, Qt.AlignRight)

    def title(self, text, below=8.0):
        """a heading, on the same page as what follows it"""
        self.room(6 + below)
        self.y += 2.5
        self.text(MARGIN, self.y, PAGE[0] - 2 * MARGIN, text, 10, True)
        self.y += 5.0

    def table(self, heads, widths, rows, size=7.5):
        """rows: [[text or (text, bold, color)]]; the head is repeated on every page"""
        def draw(cells, bold=False, ground=None):
            cells = [cell if isinstance(cell, tuple) else (cell, bold, INK) for cell in cells]
            height = max(self.height(text, w - 1.6, size, strong) for (text, strong, _c), w in zip(cells, widths)) + 1.8
            if self.y + height > PAGE[1] - MARGIN - FOOT:
                self.room(1e3)
                if not bold:
                    draw(heads, True, PALE)
            if ground is not None:
                self.p.fillRect(QRectF(MARGIN * MM, self.y * MM, sum(widths) * MM, height * MM), ground)
            x = MARGIN
            for (text, strong, color), w in zip(cells, widths):
                self.text(x + 0.8, self.y + 0.9, w - 1.6, text, size, strong, color)
                x += w
            self.y += height
            self.line(MARGIN, self.y, MARGIN + sum(widths), self.y)
        self.room(16)
        draw(heads, True, PALE)
        for row in rows:
            draw(row)

    def listed(self, texts, mark, color=INK, size=8.0):
        """texts below each other, each behind a mark: "box" to tick off or a character"""
        width = PAGE[0] - 2 * MARGIN - 6
        for text in texts:
            height = self.height(text, width, size)
            self.room(height + 1.4)
            if mark == "box":
                self.p.setPen(QPen(INK, 0.25 * MM))
                self.p.setBrush(Qt.NoBrush)
                self.p.drawRect(QRectF((MARGIN + 0.4) * MM, (self.y + 0.3) * MM, 3.0 * MM, 3.0 * MM))
            else:
                self.text(MARGIN + 1, self.y, 5, mark, size, True, color)
            self.text(MARGIN + 6, self.y, width, text, size, False, color if mark != "box" else INK)
            self.y += height + 1.4


def _arrow(page, x0, y0, x1, y1, color, width=0.5):
    """from the first to the second place, mm of the page"""
    page.line(x0, y0, x1, y1, color, width)
    length = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    head = [QPointF((x1 + 1.2 * ux) * MM, (y1 + 1.2 * uy) * MM)] + \
        [QPointF((x1 - 1.4 * ux + s * uy) * MM, (y1 - 1.4 * uy - s * ux) * MM) for s in (0.9, -0.9)]
    page.p.setPen(Qt.NoPen)
    page.p.setBrush(color)
    page.p.drawPolygon(QPolygonF(head))


def _measured(page, x0, y0, x1, y1, text):
    """a length with ticks at its ends and its number beside it (below a level one, left of an upright one)"""
    page.line(x0, y0, x1, y1, GREY)
    level = abs(y1 - y0) < 1e-6
    for x, y in ((x0, y0), (x1, y1)):
        page.line(x, y - 1, x, y + 1, GREY) if level else page.line(x - 1, y, x + 1, y, GREY)
    if level:
        page.text(x0 - 10, y0 + 0.6, x1 - x0 + 20, text, 7, False, GREY, Qt.AlignHCenter)
    else:
        width = page.width(text, 7) + 1
        page.text(x0 - 1.5 - width, (y0 + y1) / 2 - 1.5, width, text, 7, False, GREY, Qt.AlignRight)


def _image(colors):
    """picture of an array (rows from below, columns, RGBA)"""
    data = np.ascontiguousarray(colors[::-1])
    return QImage(data.data, data.shape[1], data.shape[0], 4 * data.shape[1], QImage.Format_RGBA8888).copy()


def _from_above(geometry, low, high):
    """The part and the stock seen from the spindle, as a picture of the area low .. high: the lower a place, the darker;
    lines where the height jumps."""
    cell = float(max(high - low)) / PICTURE
    x, y = (np.arange(low[k] + cell / 2, high[k], cell) for k in (0, 1))
    z = np.asarray(geometry.top_heights(*(c.ravel() for c in np.meshgrid(x, y))), float).reshape(len(y), len(x))
    part = np.isfinite(z)
    colors = np.zeros((*z.shape, 4), np.uint8)
    inside = (x >= geometry.stock_low[0]) & (x <= geometry.stock_high[0])
    colors[np.ix_((y >= geometry.stock_low[1]) & (y <= geometry.stock_high[1]), inside)] = STOCK.getRgb()
    if part.any():
        span = max(float(geometry.high[2] - geometry.low[2]), 1e-6)
        share = np.clip((z[part] - geometry.low[2]) / span, 0.0, 1.0)[:, None]
        dark, light = (np.array(color.getRgb(), float) for color in PART)
        colors[part] = dark + (light - dark) * share
    flat = np.where(part, z, geometry.stock_low[2] - 1e3)
    edge = np.zeros(z.shape, bool)
    step = max(0.12, 2.5 * cell)
    for axis in (0, 1):
        jump = np.abs(np.diff(flat, axis=axis)) > step
        first, second = (slice(None, -1), slice(1, None))
        edge[(first, slice(None)) if axis == 0 else (slice(None), first)] |= jump
        edge[(second, slice(None)) if axis == 0 else (slice(None), second)] |= jump
    colors[edge] = (40, 52, 66, 255)
    return _image(colors)


def _swept_image(swept, low, high):
    """the area the tools pass over, in one colour"""
    scale = PICTURE / float(max(high - low))
    image = QImage(max(int((high[0] - low[0]) * scale), 1), max(int((high[1] - low[1]) * scale), 1),
                   QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.Antialiasing)
        for size, lines in swept:
            painter.setPen(QPen(SWEPT, max(size * scale, 1.0), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            for line in lines:
                spots = np.column_stack(((line[:, 0] - low[0]) * scale, (high[1] - line[:, 1]) * scale)).tolist()
                path = QPainterPath(QPointF(*spots[0]))
                for spot in spots[1:]:
                    path.lineTo(*spot)
                if path.length() < 0.5:            # (straight down: a point has no line to draw)
                    path.lineTo(spots[0][0] + 0.5, spots[0][1])
                painter.drawPath(path)
    finally:
        painter.end()
    return image


def _from_front(geometry, low, high, width, height):
    """silhouette of the part seen along +Y, as a picture of the area low .. high (X and Z)"""
    image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    points = geometry.V[geometry.T][:, :, [0, 2]]
    points = np.stack(((points[..., 0] - low[0]) / (high[0] - low[0]) * width,
                       (high[1] - points[..., 1]) / (high[1] - low[1]) * height), -1)
    painter = QPainter(image)
    try:
        color = PART[1].darker(112)
        painter.setPen(QPen(color, 1.0))           # (no gaps between the triangles)
        painter.setBrush(color)
        for triangle in points.tolist():
            painter.drawPolygon(QPolygonF([QPointF(*spot) for spot in triangle]))
    finally:
        painter.end()
    return image


def _burnt(sheet):
    return [row for row in sheet["rows"] if row.get("laser")]


def _milled(sheet):
    return [row for row in sheet["rows"] if not row.get("laser")]


def _views(page, sheet, left, width):
    """the stock from above and from the front below it, in the same scale in X; returns the height used"""
    geometry, origin, p = sheet["geometry"], sheet["origin"], page.p
    swept = _swept(sheet)
    reach = _reach_of(swept)
    low, high = geometry.stock_low[:2].copy(), geometry.stock_high[:2].copy()
    if reach is not None:
        low, high = np.minimum(low, reach[0]), np.maximum(high, reach[1])
    held = [(clamp, clamps.outline(clamp, geometry.stock_low, geometry.stock_high), clamps.solid(clamp, geometry.stock_low, geometry.stock_high))
            for clamp in clamps.known(sheet["job"])]
    stock, room = (geometry.stock_low[:2], geometry.stock_high[:2]), 0.35 * float((high - low).max())
    for _clamp, _corners, box in held:             # (as much of each as leaves room for the stock)
        low = np.minimum(low, np.maximum(box[0][:2], stock[0] - room))
        high = np.maximum(high, np.minimum(box[1][:2], stock[1] + room))
    size = high - low
    shown = bool(((origin[:2] >= low - 0.5 * size.max()) & (origin[:2] <= high + 0.5 * size.max())).all())
    if shown:                                      # (one far away would leave no room for the stock)
        low, high = np.minimum(low, origin[:2]), np.maximum(high, origin[:2])
        size = high - low
    low, high = low - 0.02 * size.max(), high + 0.02 * size.max()
    beside, below = 15.0, 6.0                      # for the numbers
    # the arrows of a zero point at the right or at the back stand over the edge of the stock
    right, above = (14.0 if shown and origin[k] > high[k] - 0.2 * (high[k] - low[k]) else least
                    for k, least in ((0, 9.0), (1, 0.0)))
    scale = min((width - beside - right) / (high[0] - low[0]), (84.0 - above) / (high[1] - low[1]))
    x0, y0 = left + beside, page.y + 4.0 + above
    at = lambda x, y: (x0 + (x - low[0]) * scale, y0 + (high[1] - y) * scale)
    page.text(left, page.y, width, "From above, as the spindle sees it (X to the right, Y to the back)", 7, True, GREY)
    area = QRectF(x0 * MM, y0 * MM, (high[0] - low[0]) * scale * MM, (high[1] - low[1]) * scale * MM)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.drawImage(area, _from_above(geometry, low, high))
    p.setOpacity(0.38)
    p.drawImage(area, _swept_image(swept, low, high))
    p.setOpacity(1.0)
    p.save()
    p.setClipRect(area)
    for clamp, corners, _box in held:
        points = [at(*corner) for corner in corners]
        p.setPen(QPen(CLAMPED, 0.35 * MM))
        p.setBrush(QBrush(CLAMPED, Qt.BDiagPattern))
        p.drawPolygon(QPolygonF([QPointF(x * MM, y * MM) for x, y in points]))
    p.restore()
    a, b = at(geometry.stock_low[0], geometry.stock_high[1]), at(geometry.stock_high[0], geometry.stock_low[1])
    p.setPen(QPen(INK, 0.35 * MM))
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(QPointF(a[0] * MM, a[1] * MM), QPointF(b[0] * MM, b[1] * MM)))
    stock = geometry.stock_high - geometry.stock_low
    under = max(b[1], area.bottom() / MM) + 1.5
    _measured(page, a[0], under, b[0], under, f"{stock[0]:.2f}")
    _measured(page, min(a[0], x0) - 1.5, a[1], min(a[0], x0) - 1.5, b[1], f"{stock[1]:.2f}")
    if shown:
        zero, red, green = at(origin[0], origin[1]), QColor("#c62020"), QColor("#1a8a2c")
        _arrow(page, *zero, zero[0] + 11, zero[1], red)
        _arrow(page, *zero, zero[0], zero[1] - 11, green)
        p.setPen(QPen(QColor("white"), 0.3 * MM))
        p.setBrush(INK)
        p.drawEllipse(QPointF(zero[0] * MM, zero[1] * MM), 1.1 * MM, 1.1 * MM)
        page.text(zero[0] + 13.0, zero[1] - 1.8, 8, "X", 8, True, red)
        page.text(zero[0] + 1.4, zero[1] - 13.5, 8, "Y", 8, True, green)

    # from the front: thin material would be a line, then its height is drawn larger
    y1 = under + below + 3.5
    lowest = min([row["lowest"] + origin[2] for row in sheet["rows"]] + [geometry.stock_low[2]])
    retract = gcode._heights(sheet["job"], float(geometry.stock_high[2]))[1]
    near = bool(lowest - stock[2] <= origin[2] <= retract + stock[2])           # (a set point may be anywhere)
    tops = [min(box[1][2], geometry.stock_high[2] + max(stock[2], 25.0)) for _clamp, _corners, box in held]
    span = (min([lowest] + [origin[2]] * near) - 0.01, max([retract] + [origin[2]] * near + tops) + 0.01)
    upright = min(max(scale, 13.0 / stock[2]), 26.0 / (span[1] - span[0]))
    same = abs(upright - scale) < 1e-9
    page.text(left, y1 - 3.5, width, "From the front" + ("" if same else " (heights not to scale)"), 7, True, GREY)
    y1 += 1.0
    up = lambda z: y1 + (span[1] - z) * upright
    front = QRectF(QPointF(a[0] * MM, up(geometry.stock_high[2]) * MM), QPointF(b[0] * MM, up(geometry.stock_low[2]) * MM))
    p.fillRect(front, STOCK)
    share = 1400 / max(front.width(), front.height())
    dots = max(int(front.width() * share), 2), max(int(front.height() * share), 2)
    p.drawImage(front, _from_front(geometry, geometry.stock_low[[0, 2]], geometry.stock_high[[0, 2]], *dots))
    p.setPen(QPen(INK, 0.35 * MM))
    p.setBrush(Qt.NoBrush)
    p.drawRect(front)
    p.save()
    p.setClipRect(QRectF(area.left(), up(span[1]) * MM, area.width(), (up(geometry.stock_low[2]) - up(span[1])) * MM))
    p.setPen(QPen(CLAMPED, 0.3 * MM))
    p.setBrush(QBrush(CLAMPED, Qt.BDiagPattern))
    for _clamp, _corners, box in held:
        p.drawRect(QRectF(QPointF(at(box[0][0], 0)[0] * MM, up(box[1][2]) * MM), QPointF(at(box[1][0], 0)[0] * MM, up(geometry.stock_low[2]) * MM)))
    p.restore()
    x_low, x_high = min(a[0], x0) - 1.0, max(b[0], x0 + (high[0] - low[0]) * scale) + 1.0
    page.line(x_low, up(geometry.stock_low[2]), x_high, up(geometry.stock_low[2]), INK, 0.5)       # the table
    if _milled(sheet):
        page.line(x_low, up(retract), x_high, up(retract), SWEPT, 0.35, Qt.DashLine)
    if lowest < geometry.stock_low[2] - 1e-3:
        page.line(x_low, up(lowest), x_high, up(lowest), ALERT, 0.35, Qt.DashLine)
    _measured(page, x_low - 1.0, up(geometry.stock_high[2]), x_low - 1.0, up(geometry.stock_low[2]), f"{stock[2]:.2f}")
    if near:
        page.line(b[0] - 4, up(origin[2]), x_high + 1, up(origin[2]), QColor("#1f4fc0"), 0.5)
        page.text(x_high + 1.5, up(origin[2]) - 1.7, 9, "Z 0", 7.5, True, QColor("#1f4fc0"))
    y = up(span[0]) + 1.5
    burnt, milled = _burnt(sheet), _milled(sheet)
    keys = [(SWEPT, "orange: the laser burns here")] if not milled else [(SWEPT, "orange: the tools pass here, down from the dashed line " +
             f"{retract - geometry.stock_high[2]:g} mm above the stock: no clamp or screw" + ", or the laser burns" * bool(burnt))]
    if held:
        keys.append((CLAMPED, "violet: the clamps entered in the job; the list below says where they stand"))
    if lowest < geometry.stock_low[2] - 1e-3:
        keys.append((ALERT, f"the tools cut {geometry.stock_low[2] - lowest:.2f} mm into the board below the stock"))
    if not shown or not near:
        keys.append((GREY, "the " + " and ".join(["X / Y zero"] * (not shown) + ["Z zero"] * (not near)) +
                     " lies far outside this picture and is not drawn"))
    for color, text in keys:
        p.fillRect(QRectF(x0 * MM, (y + 0.6) * MM, 2.6 * MM, 2.0 * MM), color)
        y += page.text(x0 + 3.6, y, width - beside - 3.6, text, 7, False, INK) + 0.6
    return y - page.y


def _facts(sheet):
    """[(caption, text)] beside the drawing"""
    job, geometry, origin = sheet["job"], sheet["geometry"], sheet["origin"]
    setup, machine, stock = job["setup"], job["machine"], geometry.stock_high - geometry.stock_low
    margin = [float(value) for value in setup["stock"]["margin"]]
    place = setup["origin"]
    if [place[axis] for axis in "xy"] == ["point"] * 2:
        flat = (f"a set point, {origin[0] - geometry.stock_low[0]:.2f} mm from the left and "
                f"{origin[1] - geometry.stock_low[1]:.2f} mm from the front of the stock")
    else:
        words = {"left": "left edge", "right": "right edge", "centre": "middle", "front": "front edge",
                 "back": "back edge"}
        flat = ", ".join(
            f"{axis.upper()} " + (words[place[axis]] if place[axis] in words else
                                  f"{origin[k] - geometry.stock_low[k]:.2f} mm from the {('left', 'front')[k]} edge")
            for k, axis in enumerate("xy")) + " of the stock"
    turn = int(setup.get("turn") or 0)
    travel = " × ".join(f"{v:g}" for v in machine["travel"])
    several, zero = len(_milled(sheet)) > 1, ("Focus", "By hand on the top of the material: the program does not move in Z")
    if _milled(sheet):
        zero = ("Z zero" + ", for EVERY tool" * several, gcode._heading(gcode.zero_place(job)) +
                f". The top of the raw stock is Z {_z(geometry.stock_high[2] - origin[2])}")
    return [("Material", str(job.get("material") or "—")),
            ("Stock", f"{stock[0]:.2f} × {stock[1]:.2f} × {stock[2]:.2f} mm (X × Y × thickness)"),
            ("Part", " × ".join(f"{v:.2f}" for v in geometry.high - geometry.low) + " mm, "
             f"{margin[0]:g} mm from the left, {margin[2]:g} mm from the front, {margin[5]:g} mm below the top of "
             "the stock"),
            ("Side up", SIDES.get(setup.get("up"), str(setup.get("up"))) + (f", turned by {turn}°" if turn else "")),
            (f"X / Y zero ({gcode._work_offset(job)})", flat),
            zero,
            ("Machine", str(machine.get("name") or "—") +
             (f", {travel} mm" if travel not in str(machine.get("name")).replace(" x ", " × ") else "")),
            ("Run time", "about " + _minutes(sheet["seconds"]) + ", without tool changes" * (len(sheet["rows"]) > 1))]


def _minutes(seconds):
    minutes = max(int(math.ceil(seconds / 60.0 - 1e-6)), 1)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def _tool_name(tool):
    if tool.get("kind") == "laser":
        return f"T{tool.get('number')}  {tool.get('name')}  ({tool.get('power'):g} W, beam {tool.get('diameter'):g} mm)"
    cone = f", {tool.get('tip_angle', 90):g}°, tip {tool.get('tip_width', 0):g}" if tool.get("kind") == "vbit" else ""
    if tool.get("kind") == "thread":
        cone = f", pitch {tool.get('pitch'):g}" if tool.get("pitch") else ", single tooth"
    return f"T{tool.get('number')}  {tool.get('name')}  (Ø {tool.get('diameter'):g}{cone})"


def _z(value):
    return f"{value:.2f}".replace("-0.00", "0.00").replace("-", "−")


def _tool_table(page, sheet):
    rows, before = [], None
    pauses = any(program["stops"] for program in sheet["programs"])
    for number, row in enumerate(sheet["rows"], 1):
        name = sheet["files"][row["program"]] if sheet["files"] else sheet["programs"][row["program"]]["title"] \
            if len(sheet["programs"]) > 1 else "the program"
        if row["program"] == before:
            name = "same file, after stop (M0)"
        before = row["program"]
        length = float(row["tool"].get("length") or 0.0)
        least = math.ceil(row["reach"] + 1.0)      # the holder stays above the raw stock
        speeds, listed = list(dict.fromkeys(row["speeds"])), row["operations"]
        if len(speeds) > 1:
            listed = [f"{text} ({speed}{'' if row.get('laser') else ' rpm'})" for text, speed in zip(listed, row["speeds"])]
        if len(listed) > 12:                       # (a row has to fit on a page)
            listed = listed[:10] + [f"and {len(listed) - 10} more"]
        surface = (f"{_z(row['surface'])}, milled", True, ALERT) if row["faced"] else _z(row["surface"])
        lowest = (f"{_z(row['lowest'])}", True, ALERT) if row["below"] > 1e-3 else _z(row["lowest"])
        if row.get("laser"):
            through = row["lowest"] + sheet["origin"][2] <= sheet["geometry"].stock_low[2] + 1e-3
            rows.append([str(number), name, _tool_name(row["tool"]), ", ".join(listed),
                         " / ".join(speeds) if len(speeds) < 4 else "see there", f"{row['feed']}", "through" if through else "surface",
                         surface, "in focus", _minutes(row["seconds"])])
            continue
        rows.append([str(number), name, _tool_name(row["tool"]), ", ".join(listed),
                     " / ".join(map(str, speeds)) if len(speeds) < 5 else f"{min(speeds)} … {max(speeds)}", f"{row['feed']}", lowest, surface,
                     f"{length:g} mm" if length >= least else f"at least {least} mm" if length <= 0 else
                     (f"{length:g} mm; {least} to stay above the raw stock", True, ALERT), _minutes(row["seconds"])])
    page.title("Tools, in this order" if not pauses else "Tools, in this order (the milling file stops for every tool)", 20)
    page.table(["No.", "File", "Tool", "Operations", "rpm" if _milled(sheet) else "Power", "mm/min up to", "Deepest Z", "Top of the material at Z", "Stick-out",
                "Time"], [7, 33, 37, 30, 11, 12, 13, 17, 15, 11], rows)


def _z_notes(sheet):
    """what to do about Z between the tools, and about the laser"""
    out, machine = [], sheet["job"]["machine"]
    if _burnt(sheet):
        x, y = laser.offset_of(machine)
        out.append(f"Laser: GRBL needs its laser mode ($32=1) and $30={machine.get('laser_s', 1000):g}." + (
            " For milling switch it off again ($32=0), else the spindle stops in every rapid move. X and Y zero stay as they are for the "
            f"spindle: the program knows that the beam is {x:g} mm (X) and {y:g} mm (Y) beside it." if machine.get("kind") != "laser"
            else ""))
    if len(_milled(sheet)) < 2:
        return out
    out += [f"Z zero is at the SAME height for every tool: {gcode.zero_place(sheet['job'])}. X and Y zero stay."]
    if any(program["stops"] for program in sheet["programs"]):
        out.append("A milling file stops (M0) for every change of its tool. GRBL does not let you jog during M0, so Z cannot be "
                   "set again there: only for tools with stops at one length, or with a sender that can do it.")
    faced = [(number, round(row["surface"], 2)) for number, row in enumerate(sheet["rows"], 1) if row["faced"] and
             not row.get("laser")]
    if faced:
        levels = {level for _number, level in faced}
        value = f"to {_z(levels.pop())}" if len(levels) == 1 else "to the value in the table"
        number = faced[0][0]
        out.append(f"From No. {number} (T{sheet['rows'][number - 1]['tool'].get('number')}) on, the top of the stock has been milled away. If you touch the new surface, set Z "
                   f"{value}" + (", NOT to 0." if all(abs(level) > 0.005 for _number, level in faced) else "."))
    return out


def _checks(sheet):
    """the list to tick off"""
    out = _check_list(sheet)
    held = clamps.places(sheet["job"])
    if held:                                       # (after the lines about the stock)
        out.insert(next((n for n, text in enumerate(out) if "clamp" in text), 0) + 1,
                   "Clamps stand where the check has counted on them, in mm from the left front corner of the stock. " + "; ".join(held))
    return out


def _check_list(sheet):
    job, geometry = sheet["job"], sheet["geometry"]
    stock, milled = geometry.stock_high - geometry.stock_low, _milled(sheet)
    beam = ["Laser glasses for its colour on, nobody else looks into the beam; cover the machine if it has none",
            "Extraction on, a fire extinguisher within reach. NEVER leave it alone while it burns",
            "Material known, NEVER PVC or vinyl (poisonous fumes). Below it a honeycomb, nothing that throws the beam back"] if _burnt(sheet) else []
    if beam and milled:
        beam.insert(0, "Before the laser file: spindle off, cutter out, laser in focus, power and speed tried on a scrap piece")
    if beam and job["machine"].get("kind") != "laser" and not milled:
        beam.insert(0, "Spindle off, cutter out")
    if beam and milled:                            # (there is no clearance height for it: it stays in its focus)
        beam.insert(1, "Before the laser file: no clamp or screw higher than the stock anywhere on the way of the laser head, which "
                       "does not go up between the cuts")
    if not milled:
        return [f"Material measured: {stock[2]:.2f} mm thick. Another thickness needs another speed: correct it and export again. "
                "Measured: ______ mm", "Material flat and held down, no clamp or screw in the way of the head",
                f"Work offset {gcode._work_offset(job)} chosen, X and Y zero set, laser in focus on the top of the material",
                "Power and speed tried on a scrap piece of the same material",
                "Dry run with the laser unplugged or at its lowest power: the whole way lies on the material"] + beam
    clearance = gcode._heights(job, float(geometry.stock_high[2]))[0] - float(geometry.stock_high[2])
    below = max((row["below"] for row in milled), default=0.0)
    # beside the orange area it is the collet nut that comes down, to this height above the raw stock
    around = max([gcode.HOLDER_RADIUS] + [float(row["tool"].get("diameter") or 0.0) / 2 for row in milled])
    lowest = min((float(row["tool"].get("length") or 0.0) - row["reach"] if row["tool"].get("length") else 1.0
                  for row in milled), default=0.0)
    beside = math.floor(min(lowest - 1.0, clearance) + 1e-6)
    out = [f"Stock measured: {stock[2]:.2f} mm thick. Thicker or thinner? Correct the stock and export again. "
           "Measured: ______ mm"]
    if below > 1e-3:
        out.append(f"Board of at least {math.ceil(below + 2.0)} mm below the stock: the tools cut {below:.2f} mm into it")
    near = "" if beside >= clearance - 1e-6 else f"Within {around:g} mm of it, where the holder comes down: none " + (
        "that is higher than the stock. " if beside < 1 else f"higher than {beside} mm above the stock. ")
    out += [f"Stock held firmly. NO clamp or screw in the orange area. {near}Anywhere else: none higher than {clearance:g} mm "
            "above the stock",
            "Every tool tight, sticking out at least as far as the table says: the line above about clamps counts on it",
            f"Work offset {gcode._work_offset(job)} chosen, X and Y zero set, Z zero set for this tool",
            "Dry run: Z zero well above the stock, the program runs in the air, nothing hits a clamp",
            "Goggles on, dust extraction on, emergency stop within reach"]
    return out + beam


def _draw(page, sheet):
    wide, p = PAGE[0] - 2 * MARGIN, page.p
    page.text(MARGIN, page.y, wide - 50, page.head, 15, True)
    page.text(PAGE[0] - MARGIN - 50, page.y + 1, 50, sheet["written"], 8, False, GREY, Qt.AlignRight)
    page.y += page.height(page.head, wide - 50, 15, True) + 0.8
    known = [f"Project: {sheet['project']}"] * bool(sheet["project"]) + \
        ["Units: mm, mm/min, rpm"] + ["G-code not written yet"] * (not sheet["files"])
    page.y += page.text(MARGIN, page.y, wide, "      ".join(known), 8, False, GREY) + 1.2
    page.line(MARGIN, page.y, PAGE[0] - MARGIN, page.y, INK, 0.4)
    page.y += 2.5
    column = 62.0
    used, y, x = _views(page, sheet, MARGIN, wide - column - 6), page.y, PAGE[0] - MARGIN - column
    for caption, text in _facts(sheet):
        y += page.text(x, y, column, caption, 7, True, GREY)
        y += page.text(x, y, column, text, 8.5, caption.startswith("Z zero")) + 1.6
    page.y = max(page.y + used, y) + 0.5
    _tool_table(page, sheet)
    notes = _z_notes(sheet)
    if notes:
        page.y += 2.0
        page.listed(notes, "!", ALERT, 8.5)
    page.title(f"Warnings of the check ({len(sheet['warnings'])})" if sheet["warnings"] else
               "Warnings of the check: none")
    page.listed(sheet["warnings"], "•", INK, 7.5)
    page.title("Before you press Start")
    page.listed(_checks(sheet), "box")
    left = PAGE[1] - MARGIN - FOOT - page.y
    if left > 14:                                  # what is left of the page is for the hand
        page.title("Notes")
        p.setPen(QPen(LINE, 0.2 * MM))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(MARGIN * MM, page.y * MM, wide * MM, (PAGE[1] - MARGIN - FOOT - page.y) * MM))
    page.foot()


def sheet_pdf(sheet):
    """(the sheet as the bytes of a PDF, number of pages)"""
    buffer = QBuffer()
    buffer.open(QIODevice.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0))
    writer.setResolution(DPI)
    head = "Setup sheet" + (f" — {sheet['title']}" if sheet["title"] else "")
    writer.setTitle(head)
    writer.setCreator("SimpleCAD")
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError("the page cannot be drawn")
    try:
        page = _Page(writer, painter, head)
        page.clamps = bool(clamps.known(sheet["job"]))
        _draw(page, sheet)
    finally:
        painter.end()
    return bytes(buffer.data()), page.number


def write_sheet(path, sheet):
    """Write the sheet as a PDF; returns the number of pages. The file gets its name only when it is complete: a sheet of
    an earlier export is replaced as a whole or not at all. Raises OSError."""
    data, pages = sheet_pdf(sheet)
    temporary = path + ".tmp"
    try:
        with open(temporary, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise
    return pages
