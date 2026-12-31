"""
SimpleCAD CAM (file simplecad_cam.py) — optional add-on: 2.5D milling of parts of the project on a
hobby CNC router, from the part to the G-code file.

SimpleCAD shows a "CAM" toolbar button when this file is next to SimpleCAD.py (or bundled into the
executable). It opens a separate window with its own 3-D view, in which the spindle always stands
upright. There you
* import a part of the open project (it keeps its source: "outdated" after a change, Update reads
  it again) or a STEP / STL / OBJ file,
* set the stock, the side of the part that looks to the spindle, the work origin (G54 …) and the clamps,
* add operations: Face, Profile (with holding tabs), Pocket (with islands), Drill, Thread (with a
  thread mill), Chamfer (also to deburr) and Engrave (along lines, or letters as a V-carve), on faces, holes, edges and sketches,
* cut and engrave sheets with a diode laser, on a machine of its own or beside the spindle,
* choose tools and the machine from a library of your own (a job keeps a copy of what it uses),
* calculate the toolpaths, look at them move by move, play the job and watch the stock being cut, and
* export G-code for GRBL. The output is interpreted again and checked: rapid moves through the
  stock, gouges, the travel of the machine … Errors block the export, warnings need a yes.

The toolpaths come from simplecad_cam_paths.py, those of cone tools from simplecad_cam_cone.py, G-code
and checks from simplecad_cam_gcode.py, the stock at any time of the job from simplecad_cam_sim.py, the setup
sheet from simplecad_cam_sheet.py, all of the laser from simplecad_cam_laser.py, clamps and screws from
simplecad_cam_clamps.py, thread mills from simplecad_cam_thread.py.
Toolpaths are never saved: a job is calculated again after it was opened.

Units: mm, mm/min, rpm, everywhere.
"""
import collections
import copy
import ctypes
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
from OpenGL import GL as gl
from PyQt5.QtWidgets import (
    QApplication, QDialog, QWidget, QToolBar, QAction, QLabel, QDoubleSpinBox, QTreeWidgetItem,
    QFileDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QMessageBox, QPushButton, QFrame, QMenu, QAbstractButton,
    QMenuBar, QShortcut, QPlainTextEdit, QToolButton, QCheckBox, QSizePolicy, QSplitter, QComboBox,
    QProgressBar, QAbstractItemView, QScrollArea, QListWidget, QListWidgetItem, QDialogButtonBox,
    QStackedWidget, QTabWidget, QTextEdit, QLineEdit, QSlider, QAbstractSpinBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QActionGroup, QStyle, QStyleOptionSlider)
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal, QSize, QPoint, QPointF, QRectF, QEvent, QTimer, QUrl
from PyQt5.QtGui import (QDesktopServices, QIcon, QKeySequence, QFont, QFontMetrics, QCursor, QColor, QPainter, QPen, QPixmap,
                         QPolygonF, QBrush, QTextCursor, QTextFormat, QPainterPath)

import SimpleCAD as cad        # the running application (SimpleCAD.load_addon registers it)
import simplecad_cam_paths as paths
import simplecad_cam_gcode as gcode
import simplecad_cam_import as importer
import simplecad_cam_sheet as setup_sheet
import simplecad_cam_laser as laser
import simplecad_cam_clamps as clamps
import simplecad_cam_sim as sim
import simplecad_cam_thread as threads

ADDON_TITLE = "CAM"
ADDON_VERSION = "1.4"          # add-on release, shown in SimpleCAD's Help → About
JOB_VERSION = 6                # 2: chamfers, engravings and cone tools, 3: G-code of another program, 4: laser, 5: clamps, 6: threads; saved is
                               # the lowest version that knows what is in the job

MATERIALS = ("Aluminium", "Steel", "Brass", "Hardwood", "Softwood", "Plywood", "MDF", "Acrylic",
             "POM", "FR-4", "Cardboard")
KIND_TITLES = {"face": "Face", "profile": "Profile", "pocket": "Pocket", "drill": "Drill", "thread": "Thread",
               "chamfer": "Chamfer", "engrave": "Engrave", "lasercut": "Laser cut", "laserengrave": "Laser engrave"}
OPERATION_KINDS = tuple(KIND_TITLES)
# a job with the G-code of another program (job["program"], see program_job) has operations of this kind and no others: one
# for every tool that is put in. It is only looked at, played and checked, never written
READ_KIND = "gcode"
NEW_KINDS = ("chamfer", "engrave")                 # not known to version 1 of a job
LASER_KINDS = laser.KINDS
# what an operation can be made on, and the kind of tool in plain words
OPERATION_REFS = {"face": (), "profile": ("face", "hole", "sketch", "outline"), "pocket": ("face", "hole", "sketch"),
                  "drill": ("hole", "sketch"), "thread": ("hole", "boss"), "chamfer": ("face", "hole", "sketch", "outline", "edges"),
                  "engrave": ("sketch",), "lasercut": ("face", "hole", "sketch", "outline"), "laserengrave": ("sketch",)}
TOOL_KINDS = {"flat": "End mill, flat", "drill": "Drill", "vbit": "V-bit, chamfer mill, engraver", "thread": "Thread mill", "laser": "Diode laser"}
UP_SIDES = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
WORK_OFFSETS = ("G54", "G55", "G56", "G57", "G58", "G59")
# never changed in place, so snapshots share them and compare them by identity
_BODY_SHARED = ("vertices", "triangles", "faces")
_SKETCH_SHARED = ("frame", "loops", "points", "chains")


# ── tools, machines and cutting data ──────────────────────────────────────────
# tool = {"uid", "number", "name", "kind": "flat" | "drill" | "vbit", "diameter", "flutes", "flute_length",
#         "length" (stick-out from the holder), "tip_angle" (drill, vbit: the full one), "tip_width"
#         (vbit: the flat at the tip), "centre_cutting", "ramp_angle" (flat, vbit),
#         "data": {material: {"vc": m/min, "fz": mm per tooth}}}
#        "thread": "flute_length" is the height of the teeth, "pitch" that of a mill with several (0: a single tooth), "tip_width"
#        the flat of a tooth, "tip_angle" that of the thread, "neck" the diameter above the teeth, "reach" the length of teeth
#        and neck, "shank" the diameter above that
#        "laser": "diameter" is the width of the beam in its focus, "power" its optical power in W
# machine = {"uid", "name", "travel" [x, y, z] mm, "max_speed", "min_speed" rpm, "max_feed",
#            "max_plunge", "rapid", "rapid_z" mm/min, "acceleration" mm/s², "spinup" s,
#            "kind": "router" | "laser" (it cannot mill), "laser": a router has one beside the spindle, "laser_offset": [x, y] mm
#            from the spindle to its beam, "laser_s": the S of full power ($30)}
LIBRARY_FILE = "cam_library.json"
LIBRARY_FORMAT = "simplecad-cam-library"

# Starting values for a light hobby router, below what tool makers print for stiff machines:
# material: (cutting speed m/min, feed per tooth as a part of the diameter, largest feed per tooth)
_MILL_DATA = {      # carbide end mills
    "Aluminium": (150.0, 0.005, 0.045), "Steel": (60.0, 0.003, 0.025),
    "Brass": (150.0, 0.005, 0.045), "Hardwood": (300.0, 0.010, 0.080),
    "Softwood": (350.0, 0.012, 0.100), "Plywood": (300.0, 0.010, 0.080),
    "MDF": (300.0, 0.012, 0.100), "Acrylic": (200.0, 0.010, 0.080),
    "POM": (250.0, 0.012, 0.100), "FR-4": (120.0, 0.005, 0.040), "Cardboard": (300.0, 0.010, 0.080)}
# (drills in metal: 1 % of the diameter per turn, at most 0.05 mm: more thrust pushes a small frame away)
_DRILL_DATA = {     # HSS twist drills
    "Aluminium": (40.0, 0.005, 0.025), "Steel": (18.0, 0.004, 0.020),
    "Brass": (40.0, 0.005, 0.025), "Hardwood": (40.0, 0.012, 0.100),
    "Softwood": (50.0, 0.015, 0.120), "Plywood": (40.0, 0.012, 0.100),
    "MDF": (40.0, 0.012, 0.100), "Acrylic": (20.0, 0.008, 0.060),
    "POM": (40.0, 0.012, 0.100), "FR-4": (25.0, 0.006, 0.040), "Cardboard": (40.0, 0.012, 0.100)}
# diameter: (flute length, stick-out) mm
_MILL_SIZES = {1.0: (3, 14), 1.5: (4.5, 14), 2.0: (6, 16), 3.0: (8, 18), 4.0: (11, 20),
               5.0: (13, 22), 6.0: (16, 26), 8.0: (19, 30), 10.0: (22, 34), 12.0: (26, 38)}
_DRILL_SIZES = {1.0: (12, 18), 1.5: (18, 24), 2.0: (24, 30), 2.5: (30, 36), 3.0: (33, 40),
                3.3: (36, 43), 3.5: (39, 46), 4.0: (43, 50), 4.2: (43, 50), 4.5: (47, 54),
                5.0: (52, 60), 5.5: (57, 65), 6.0: (57, 65), 6.5: (63, 71), 6.8: (69, 77),
                7.0: (69, 77), 8.0: (75, 84), 8.5: (75, 84), 9.0: (81, 90), 10.0: (87, 96)}
# (angle, diameter, width of the tip, flutes, stick-out, does the tip cut) of the cone tools
_CONE_SIZES = ((60.0, 6.0, 0.1, 2, 20.0, True), (90.0, 6.0, 0.1, 2, 20.0, True), (90.0, 12.0, 0.2, 2, 28.0, True),
               (90.0, 6.0, 1.0, 4, 24.0, False), (90.0, 10.0, 2.0, 4, 30.0, False),
               (30.0, 3.0, 0.1, 1, 16.0, True), (20.0, 3.0, 0.2, 1, 16.0, True))
# (diameter, neck, height of the tooth, its flat, reach, shank) of the thread mills with one tooth: about for M3, M4, M5, M6, M8
# and from M10 on
_THREAD_SIZES = ((2.35, 1.6, 0.6, 0.05, 8.0, 4.0), (3.1, 2.1, 0.8, 0.07, 10.0, 4.0), (3.9, 2.7, 1.0, 0.08, 13.0, 6.0),
                 (4.7, 3.2, 1.2, 0.1, 16.0, 6.0), (6.0, 4.2, 1.5, 0.12, 20.0, 6.0), (8.0, 5.0, 2.2, 0.15, 25.0, 8.0))
_THREAD_DATA = {"Aluminium": (90, 0.004, 0.025), "Steel": (45, 0.0025, 0.015), "Brass": (90, 0.004, 0.025),
                "Hardwood": (150, 0.006, 0.040), "Softwood": (150, 0.006, 0.040), "Plywood": (150, 0.006, 0.040),
                "MDF": (150, 0.006, 0.040), "Acrylic": (100, 0.006, 0.040), "POM": (120, 0.007, 0.050),
                "FR-4": (80, 0.004, 0.025), "Cardboard": (150, 0.006, 0.040)}
# {material: (cutting speed m/min, tooth load as a part of the diameter, never more than mm)} of the cone tools
_CONE_DATA = {"Aluminium": (120, 0.0025, 0.020), "Steel": (45, 0.0015, 0.010), "Brass": (120, 0.0025, 0.020),
              "Hardwood": (300, 0.006, 0.050), "Softwood": (350, 0.008, 0.060), "Plywood": (300, 0.006, 0.050),
              "MDF": (300, 0.007, 0.060), "Acrylic": (180, 0.006, 0.050), "POM": (220, 0.007, 0.060),
              "FR-4": (100, 0.003, 0.020), "Cardboard": (300, 0.006, 0.050)}
# Depth of one pass that a light router stands in hard materials, also in the first cut across the full
# width of the tool: (part of the diameter, never more than mm). The automatic 0.5 suits wood and plastics.
STEPDOWN_ADVICE = {"Aluminium": (0.08, 0.6), "Steel": (0.03, 0.3), "Brass": (0.06, 0.4), "FR-4": (0.25, 2.0)}
# the same of the cone tools: this times the tangent of half the angle (the automatic one: 1.5)
CONE_ADVICE = {"Aluminium": 0.3, "Steel": 0.1, "Brass": 0.3, "FR-4": 0.6}
TIP_ANGLES = {"drill": (30.0, 180.0), "vbit": (10.0, 170.0), "thread": (55.0, 60.0)}       # degrees, the full angle


def new_uid():
    return os.urandom(8).hex()


def _number(data, key, default, low=None, high=None):
    """data[key] as a finite float inside the limits; the default for anything unusable."""
    try:
        value = float(data.get(key, default))
    except (TypeError, ValueError, OverflowError):      # (a whole number of 400 digits is valid JSON)
        value = float(default)
    if not math.isfinite(value):
        value = float(default)
    if low is not None:
        value = max(float(low), value)
    if high is not None:
        value = min(float(high), value)
    return value


def _choice(data, key, choices, default=None):
    value = data.get(key)
    return value if value in choices else (choices[0] if default is None else default)


def _text(value, default="", longest=200):
    text = str(value).strip()[:longest] if value is not None else ""
    return text or default


def default_cutting_data(kind, diameter):
    """{material: {"vc", "fz"}} for a carbide end mill ("flat"), a cone tool ("vbit") or an HSS drill."""
    table, least = {"drill": (_DRILL_DATA, 0.004), "vbit": (_CONE_DATA, 0.002), "thread": (_THREAD_DATA, 0.002)}.get(kind, (_MILL_DATA, 0.004))
    return {material: {"vc": vc, "fz": round(min(largest, max(least, ratio * diameter)), 4)}
            for material, (vc, ratio, largest) in table.items()}


def automatic_name(kind, diameter, flutes=None, angle=90.0, tip_width=0.0):
    """Name of a tool made from its data; with the number of flutes when it is given."""
    end = f", {flutes} flutes" if flutes is not None else ""
    if kind == "laser":
        return "Diode laser"
    if kind == "vbit":
        word = "Chamfer mill" if tip_width >= 0.5 else "Engraving cutter" if angle < 45.0 else "V-bit"
        return f"{word} {angle:g}°, {diameter:g} mm{end}"
    return f"{ {'drill': 'Drill', 'thread': 'Thread mill'}.get(kind, 'End mill')} {diameter:g} mm{end}"


def tool_label(tool):
    """Number, name and always the real diameter: the name is free text and may say another one."""
    if tool["kind"] == "laser":
        return f"T{tool['number']}  {tool['name']}  ({tool['power']:g} W, beam {tool['diameter']:g} mm)"
    cone = f", {tool['tip_angle']:g}°, tip {tool['tip_width']:g} mm" if tool["kind"] == "vbit" else ""
    if tool["kind"] == "thread":
        cone = f", pitch {tool['pitch']:g} mm" if tool["pitch"] else f", pitch up to {math.floor(20 * threads.largest_pitch(tool)) / 20:g} mm"
        cone += ", 55°" if tool["tip_angle"] < 57.5 else ""
    return f"T{tool['number']}  {tool['name']}  (Ø {tool['diameter']:g} mm{cone})"


def thread_shape(diameter):
    """Usual shape of a thread mill with one tooth: the next one of _THREAD_SIZES, scaled"""
    near = min(_THREAD_SIZES, key=lambda size: abs(size[0] - diameter))
    neck, tooth, flat, reach = (round(value * diameter / near[0], 2) for value in near[1:5])
    tooth, reach = max(tooth, 0.05), max(reach, 0.05)
    shank = next((size for size in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0) if size >= diameter - 1e-6), diameter)
    return {"neck": neck, "flute_length": tooth, "tip_width": flat, "reach": reach, "shank": shank, "length": reach + 12.0}


def cone_flutes(tool):
    """The flute length a cone tool has when nobody says another one: all of its cone."""
    return round(max(0.05, paths.cone_height(tool)), 3)


def _ramp_angle(kind, tip_width):
    """Slope a new tool goes into the material on: the pointed ones hardly have a tip that rubs."""
    if kind != "vbit":
        return 3.0
    return 5.0 if tip_width >= 1.0 else 10.0


def change_tool(tool, key, value):
    """Set a value of a library tool. A name, cutting data, the flutes and the ramp of a cone that are still the
    automatic ones follow the other values; what the user has entered stays."""
    kind, diameter, flutes = tool["kind"], tool["diameter"], tool["flutes"]
    cone, cone_length = (tool["tip_angle"], tool["tip_width"]), cone_flutes(tool)
    if key == "kind" and value != kind and "vbit" in (kind, value):
        tool["tip_angle"] = 90.0 if value == "vbit" else 118.0
    if key == "kind" and value == "laser":
        tool.update({"diameter": 0.1, "power": 5.0, "data": {}} if kind != "laser" else {})
    if key == "kind" and value != kind and "thread" in (kind, value):
        if value == "thread":
            tool.update(thread_shape(diameter), tip_angle=60.0, pitch=0.0, flutes=3, centre_cutting=False, ramp_angle=3.0)
        else:
            for name in ("neck", "reach", "shank", "pitch"):
                del tool[name]
            tool.update(flute_length=3.0 * diameter, tip_angle=90.0 if value == "vbit" else 118.0, tip_width=0.1, centre_cutting=True)
    if kind == "thread" == tool["kind"] and key == "diameter":
        old, new = thread_shape(diameter), thread_shape(value)
        tool.update({name: new[name] for name in old if abs(tool[name] - old[name]) < 1e-6})
    if kind == "thread" == tool["kind"] and key == "pitch" and value > 0.0:
        tool["flute_length"] = max(round(tool["flute_length"] / value), 1) * value
    tool[key] = value
    if tool["kind"] == "thread":                   # (never teeth that are no teeth)
        tool["neck"] = max(min(tool["neck"], round(tool["diameter"] - 0.05, 4)), 0.01)
        tool["reach"] = max(tool["reach"], tool["flute_length"])
        tool["tip_width"] = min(tool["tip_width"], tool["flute_length"])
    if key not in ("kind", "diameter", "flutes", "tip_angle", "tip_width"):
        return
    # (never a value that tool_settings() would not take: the tool would be another one after the next start)
    low, high = TIP_ANGLES.get(tool["kind"], TIP_ANGLES["drill"])
    tool["tip_angle"] = min(max(tool["tip_angle"], low), high)
    tool["tip_width"] = min(tool["tip_width"], round(0.9 * tool["diameter"], 4))
    now = tool["tip_angle"], tool["tip_width"]
    if tool["name"] == automatic_name(kind, diameter, None, *cone):
        tool["name"] = automatic_name(tool["kind"], tool["diameter"], None, *now)
    elif tool["name"] == automatic_name(kind, diameter, flutes, *cone):
        tool["name"] = automatic_name(tool["kind"], tool["diameter"], tool["flutes"], *now)
    if tool["kind"] == "vbit" and (kind != "vbit" or abs(tool["flute_length"] - cone_length) < 1e-3):
        tool["flute_length"] = cone_flutes(tool)
    elif tool["kind"] != "vbit" and kind == "vbit" and abs(tool["flute_length"] - cone_length) < 1e-3:
        tool["flute_length"] = 3.0 * tool["diameter"]
    if abs(tool["ramp_angle"] - _ramp_angle(kind, cone[1])) < 1e-6:
        tool["ramp_angle"] = _ramp_angle(tool["kind"], tool["tip_width"])
    if kind == "laser" and tool["kind"] != "laser":
        del tool["power"]
        tool["data"] = default_cutting_data(tool["kind"], tool["diameter"])
    old, new = default_cutting_data(kind, diameter), default_cutting_data(tool["kind"], tool["diameter"])
    for material, values in old.items():
        if tool["data"].get(material) == values:
            tool["data"][material] = new[material]


def known_tools(items):
    """Validated tools of a list from a file. One of a kind only a newer version knows is left out: taken for an
    end mill it would cut somewhere else than the picture shows. So is a cone without a usable shape,
    and a laser without its power."""
    out = []
    for item in items:
        if not isinstance(item, dict) or isinstance(item.get("kind"), str) and item["kind"] not in TOOL_KINDS:
            continue
        tool = tool_settings(item)
        shape = {"vbit": ("diameter", "tip_angle", "tip_width"), "laser": ("diameter", "power"),
                 "thread": ("diameter", "neck", "flute_length", "tip_width", "tip_angle", "pitch", "reach", "shank")}.get(tool["kind"], ())
        if all(_number(item, key, -1.0) == tool[key] for key in shape):
            out.append(tool)
    return out


def tool_settings(data):
    """A validated tool; anything missing or unusable gets a sensible value."""
    data = data if isinstance(data, dict) else {}
    kind = _choice(data, "kind", tuple(TOOL_KINDS))
    diameter = _number(data, "diameter", 6.0, 0.05, 200.0)
    cone = kind == "vbit"
    if kind == "thread":
        data = {**thread_shape(diameter), "tip_angle": 60.0, "flutes": 3, "centre_cutting": False, **data}
    angle = _number(data, "tip_angle", 90.0 if cone else 118.0, *TIP_ANGLES.get(kind, TIP_ANGLES["drill"]))
    tip_width = min(_number(data, "tip_width", 0.1, 0.0, 180.0), round(0.9 * diameter, 4))
    flute_length, length = 3.0 * diameter, 5.0 * diameter
    if cone:
        flute_length = cone_flutes({"diameter": diameter, "tip_angle": angle, "tip_width": tip_width})
        length = max(3.0 * diameter, flute_length)
    tool = {"uid": _text(data.get("uid")) or new_uid(),
            "number": int(_number(data, "number", 1, 1, 9999)),
            "name": _text(data.get("name"), automatic_name(kind, diameter, None, angle, tip_width), 80),
            "kind": kind, "diameter": diameter,
            "flutes": int(_number(data, "flutes", 2, 1, 20)),
            "flute_length": _number(data, "flute_length", flute_length, 0.05, 1000.0),
            "length": _number(data, "length", length, 0.05, 1000.0),
            "tip_angle": angle, "tip_width": tip_width,
            "centre_cutting": bool(data.get("centre_cutting", True)),
            "ramp_angle": _number(data, "ramp_angle", _ramp_angle(kind, tip_width), 0.1, 45.0), "data": {}}
    if kind == "laser":
        tool["power"] = _number(data, "power", 5.0, 0.1, 500.0)
        return tool
    if kind == "thread":
        tool.update(pitch=_number(data, "pitch", 0.0, 0.0, 20.0), neck=_number(data, "neck", 0.7 * diameter, 0.01, diameter - 0.01),
                    reach=_number(data, "reach", 3.0 * diameter, tool["flute_length"], 1000.0),
                    shank=_number(data, "shank", diameter, 0.05, 200.0), centre_cutting=False)
        tool["tip_width"] = min(tool["tip_width"], tool["flute_length"])
    stored = data.get("data")
    if not isinstance(stored, dict):
        stored = default_cutting_data(kind, diameter)
    for material, values in stored.items():
        if isinstance(values, dict):
            vc, fz = _number(values, "vc", 0.0, 0.0, 5000.0), _number(values, "fz", 0.0, 0.0, 10.0)
            if vc > 0.0 and fz > 0.0:
                tool["data"][str(material)] = {"vc": vc, "fz": fz}
    return tool


def _vector(value, count, default):
    try:
        numbers = [float(x) for x in value]
    except (TypeError, ValueError, OverflowError):
        return [float(x) for x in default]
    if len(numbers) != count or not all(math.isfinite(x) for x in numbers):
        return [float(x) for x in default]
    return numbers


def machine_settings(data):
    """A validated machine profile."""
    data = data if isinstance(data, dict) else {}
    travel = data.get("travel")
    travel = list(travel) if isinstance(travel, (list, tuple)) and len(travel) == 3 else [300, 180, 45]
    travel = dict(zip("xyz", travel))
    machine = {"uid": _text(data.get("uid")) or new_uid(),
               "name": _text(data.get("name"), "Router", 80),
               "travel": [_number(travel, axis, default, 1.0, 100000.0)
                          for axis, default in (("x", 300.0), ("y", 180.0), ("z", 45.0))],
               "max_speed": _number(data, "max_speed", 10000.0, 1.0, 200000.0),
               "min_speed": _number(data, "min_speed", 0.0, 0.0, 200000.0),
               "max_feed": _number(data, "max_feed", 1000.0, 1.0, 100000.0),
               "max_plunge": _number(data, "max_plunge", 300.0, 1.0, 100000.0),
               "rapid": _number(data, "rapid", 1000.0, 1.0, 100000.0),
               "rapid_z": _number(data, "rapid_z", 600.0, 1.0, 100000.0),
               "acceleration": _number(data, "acceleration", 100.0, 0.1, 100000.0),
               "spinup": _number(data, "spinup", 3.0, 0.0, 120.0),
               "kind": _choice(data, "kind", ("router", "laser")), "laser": bool(data.get("laser", False)),
               "laser_offset": _vector(data.get("laser_offset"), 2, (0.0, 0.0)),
               "laser_s": _number(data, "laser_s", 1000.0, 1.0, 100000.0)}
    machine["min_speed"] = min(machine["min_speed"], machine["max_speed"])
    return machine


def default_tools():
    tools = []
    for diameter, (flute, length) in _MILL_SIZES.items():
        tools.append(tool_settings({
            "uid": f"flat-{diameter:g}", "number": len(tools) + 1, "kind": "flat",
            "name": f"End mill {diameter:g} mm, 2 flutes", "diameter": diameter, "flutes": 2,
            "flute_length": flute, "length": length}))
    for diameter, (flute, length) in _DRILL_SIZES.items():
        tools.append(tool_settings({
            "uid": f"drill-{diameter:g}", "number": len(tools) + 1, "kind": "drill",
            "name": f"Drill {diameter:g} mm", "diameter": diameter, "flutes": 2,
            "flute_length": flute, "length": length, "centre_cutting": True}))
    tools += default_cones(len(tools) + 1)
    tools += default_lasers(len(tools) + 1)
    return tools + default_thread_mills(len(tools) + 1)


def default_thread_mills(number):
    """Thread mills with a single tooth: each cuts all pitches up to its largest."""
    return [tool_settings({"uid": f"thread-{diameter:g}", "number": number + index, "kind": "thread", "diameter": diameter, "neck": neck,
                           "flute_length": tooth, "tip_width": flat, "reach": reach, "shank": shank, "length": reach + 12.0})
            for index, (diameter, neck, tooth, flat, reach, shank) in enumerate(_THREAD_SIZES)]


def default_lasers(number):
    """Diode lasers by their optical power, which is less than what is written on many boxes."""
    return [tool_settings({"uid": f"laser-{watts}", "number": number + index, "kind": "laser", "diameter": beam,
                           "name": f"Diode laser {watts} W", "power": watts, "flutes": 1})
            for index, (watts, beam) in enumerate(((5, 0.1), (10, 0.1), (20, 0.15)))]


def default_cones(number):
    """V-bits, chamfer mills and engraving cutters, with numbers from `number` on."""
    tools = []
    for angle, diameter, tip, flutes, length, cuts in _CONE_SIZES:
        tools.append(tool_settings({
            "uid": f"vbit-{angle:g}-{diameter:g}" + ("" if cuts else "-blunt"), "number": number + len(tools),
            "kind": "vbit", "diameter": diameter, "tip_angle": angle, "tip_width": tip, "flutes": flutes,
            "length": length, "centre_cutting": cuts}))
    return tools


LASER_MACHINE = {"uid": "laser-400", "name": "Diode laser 400 x 400 mm", "kind": "laser", "travel": [400, 400, 50],
                 "max_feed": 6000, "rapid": 6000, "acceleration": 500, "spinup": 0}


def default_machines():
    return [machine_settings(data) for data in (
        {"uid": "router-300", "name": "Desktop router 300 x 180 x 45 mm", "travel": [300, 180, 45],
         "max_speed": 10000, "min_speed": 1000, "max_feed": 1000, "max_plunge": 300, "rapid": 1000,
         "rapid_z": 600, "acceleration": 30, "spinup": 3},
        {"uid": "router-400", "name": "Router 400 x 400 x 75 mm", "travel": [400, 400, 75],
         "max_speed": 24000, "min_speed": 8000, "max_feed": 2000, "max_plunge": 500, "rapid": 3000,
         "rapid_z": 1000, "acceleration": 150, "spinup": 5},
        {"uid": "router-800", "name": "Router 800 x 800 x 100 mm", "travel": [800, 800, 100],
         "max_speed": 24000, "min_speed": 8000, "max_feed": 3000, "max_plunge": 800, "rapid": 5000,
         "rapid_z": 1500, "acceleration": 250, "spinup": 6}, LASER_MACHINE)]


def default_library():
    return {"tools": default_tools(), "machines": default_machines()}


LIBRARY = default_library()         # the user's library, read when the add-on is loaded
_LIBRARY_STATE = {"error": None}    # text of a library file that could not be read


def library_path():
    """The library is in the main folder of SimpleCAD; the built program unpacks itself into a folder that
    is deleted at the end, so there it is in the user's folder."""
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.expanduser("~"), ".simplecad", LIBRARY_FILE)
    return os.path.join(cad._LOG_DIR, LIBRARY_FILE)


def _unique(items):
    """Every uid once."""
    seen, out = set(), []
    for item in items:
        while item["uid"] in seen:
            item["uid"] = new_uid()
        seen.add(item["uid"]); out.append(item)
    return out


def split_cones(tools):
    """(all others, cone tools and lasers). Files keep these in a list of their own: version 1 of the add-on takes a
    kind of tool it does not know for an end mill, and would mill with it as with one."""
    new = ("vbit", "laser", "thread")
    return [tool for tool in tools if tool["kind"] not in new], [tool for tool in tools if tool["kind"] in new]


def read_library_file(path):
    """{"tools", "machines"} of a library file; OSError / ValueError when it is none."""
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("format") != LIBRARY_FORMAT:
        raise ValueError("not a SimpleCAD CAM library")
    def items(key):
        return data[key] if isinstance(data.get(key), list) else []
    out = {"tools": _unique(known_tools(items("tools") + items("cone_tools"))),
           "machines": _unique([machine_settings(item) for item in items("machines") + items("laser_machines")
                                if isinstance(item, dict)])}
    if _number(data, "version", 1) < 2:
        out["before_cones"] = True                 # (load_library adds the built-in ones, once)
    if _number(data, "version", 1) < 3:
        out["before_lasers"] = True
    if _number(data, "version", 1) < 4:
        out["before_threads"] = True
    for key in ("machine", "laser"):               # the ones new jobs and new laser operations start with
        if isinstance(data.get(key), str):
            out[key] = data[key]
    return out


def write_library_file(path, library):
    """Written beside the file first, so a full disk never leaves half a library."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        tools, cones = split_cones(library["tools"])
        # (an older version would take a machine that has only a laser for a router)
        beams = [machine for machine in library["machines"] if machine["kind"] == "laser"]
        data = {"format": LIBRARY_FORMAT, "version": 4, "tools": tools, "cone_tools": cones,
                "machines": [machine for machine in library["machines"] if machine["kind"] != "laser"],
                "laser_machines": beams}
        data.update({key: library[key] for key in ("machine", "laser") if library.get(key)})
        json.dump(data, stream, indent=1, default=cad._json_default)
    os.replace(temporary, path)


def load_library(path=None):
    """Read the user's library into LIBRARY (built-in tools and machines when there is none);
    returns an error text or None. Never raises."""
    path = path or library_path()
    LIBRARY.clear(); LIBRARY.update(default_library())
    _LIBRARY_STATE["error"] = None
    try:
        if os.path.exists(path):
            loaded = read_library_file(path)
            LIBRARY["tools"] = loaded["tools"]
            if loaded.get("before_cones"):         # a library from before there were cone tools gets them, once
                last = max([tool["number"] for tool in loaded["tools"]], default=0)
                LIBRARY["tools"] = _unique(loaded["tools"] + default_cones(last + 1))
            LIBRARY["machines"] = loaded["machines"] or default_machines()
            if loaded.get("before_lasers"):        # the same for the lasers and their machine
                last = max([tool["number"] for tool in LIBRARY["tools"]], default=0)
                LIBRARY["tools"] = _unique(LIBRARY["tools"] + default_lasers(last + 1))
                if loaded["machines"]:
                    LIBRARY["machines"] = _unique(loaded["machines"] + [machine_settings(LASER_MACHINE)])
            if loaded.get("before_threads"):
                last = max([tool["number"] for tool in LIBRARY["tools"]], default=0)
                LIBRARY["tools"] = _unique(LIBRARY["tools"] + default_thread_mills(last + 1))
            LIBRARY.update({key: loaded[key] for key in ("machine", "laser") if key in loaded})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as ex:
        _LIBRARY_STATE["error"] = f"Could not read the tool library {path}: {ex}"
    return _LIBRARY_STATE["error"]


def save_library(path=None):
    """Write LIBRARY. A file that could not be read is kept beside it (cam_library.bad.json):
    it may hold the user's tools."""
    path = path or library_path()
    if _LIBRARY_STATE["error"] is not None and os.path.exists(path):
        os.replace(path, os.path.splitext(path)[0] + ".bad.json")
    write_library_file(path, LIBRARY)
    _LIBRARY_STATE["error"] = None


def last_machine():
    """The machine that was chosen last in a job, for the next new one."""
    machines = LIBRARY["machines"] or default_machines()
    return next((machine for machine in machines if machine["uid"] == LIBRARY.get("machine")), machines[0])


def remember(key, uid):
    """New jobs start with this "machine", or new laser operations with this "laser", from now on. A library file that
    cannot be read or written is left alone: then it holds until SimpleCAD is closed."""
    items = LIBRARY["machines" if key == "machine" else "tools"]
    if LIBRARY.get(key) == uid or not any(item["uid"] == uid for item in items):
        return
    LIBRARY[key] = uid
    if _LIBRARY_STATE["error"] is None:
        try:
            save_library()
        except (OSError, ValueError, TypeError) as ex:
            cad._dbg(f"CAM {key} not remembered: {ex}")


load_library()


def advised_stepdown(tool, material):
    """Depth of one pass (mm) for this tool in hard materials on a light router; 0 = the automatic
    one of half a diameter is all right."""
    advice = STEPDOWN_ADVICE.get(material)
    if advice is None or tool is None or tool.get("kind") in ("drill", "laser", "thread"):
        return 0.0
    if tool["kind"] == "vbit":
        step = min(CONE_ADVICE[material] * paths.cone_slope(tool), paths.automatic_stepdown(tool))
        return max(0.02, round(step, 2))
    return max(0.05, round(min(advice[0] * float(tool["diameter"]), advice[1]), 2))


# ── job data (no Qt) ──────────────────────────────────────────────────────────
# See job_new for the shape. Everything is plain JSON data except the meshes of the bodies; keys
# that start with "_" are never saved or compared. World coordinates for the part, setup
# coordinates (paths.setup_axes: spindle = +z) for everything else.
# Stock around the part: x- x+ y- y+ z- z+. At the sides wide enough for the slot of a 6 mm tool and a
# frame behind it that the holding tabs can hold on to.
DEFAULT_MARGIN = [10.0, 10.0, 10.0, 10.0, 0.0, 1.0]

# number fields: key: (default, low, high); choices: key: (default, choices); flags: key: bool
_COMMON_FIELDS = {"speed": (0.0, 0.0, 200000.0), "feed": (0.0, 0.0, 100000.0),
                  "plunge": (0.0, 0.0, 100000.0), "top": ("auto", ("auto", "stock", "part")),
                  "stepdown": (0.0, 0.0, 1000.0)}
_BOTTOM_FIELDS = {"bottom": ("auto", ("auto", "value")), "depth": (1.0, 0.0, 10000.0),
                  "extra": (0.2, 0.0, 100.0)}
_LASER_FIELDS = {"power": (0.0, 0.0, 100.0), "feed": (0.0, 0.0, 100000.0), "passes": (0, 0, 100)}
OPERATION_FIELDS = {
    "face": {**_COMMON_FIELDS, "stepover": (0.7, 0.05, 1.0), "angle": (0, (0, 90)),
             "pattern": ("zigzag", ("zigzag", "oneway")), "depth": (None, 0.0, 10000.0)},
    "profile": {**_COMMON_FIELDS, "side": ("outside", ("outside", "inside", "on")),
                **_BOTTOM_FIELDS, "direction": ("climb", ("climb", "conventional")),
                "finish": (0.0, 0.0, 100.0), "stock_to_leave": (0.0, 0.0, 100.0),
                "entry": ("ramp", ("ramp", "plunge")), "lead": (0.0, 0.0, 100.0)},
    "pocket": {**_COMMON_FIELDS, "pattern": ("offset", ("offset", "zigzag")),
               "stepover": (0.45, 0.05, 1.0), "finish": (0.2, 0.0, 100.0),
               "floor_allowance": (0.0, 0.0, 100.0), "stock_to_leave": (0.0, 0.0, 100.0),
               "direction": ("climb", ("climb", "conventional")),
               "entry": ("helix", ("helix", "ramp", "plunge")), **_BOTTOM_FIELDS},
    "drill": {**_COMMON_FIELDS, "cycle": ("plain", ("plain", "peck", "chip")),
              "peck": (0.0, 0.0, 1000.0), "dwell": (0.0, 0.0, 60.0),
              "breakthrough": (0.5, 0.0, 100.0), **_BOTTOM_FIELDS},
    # size: of the thread modelled in the part, a standard one or major and pitch; length: 0 = all of the hole or the modelled
    # thread; passes: 0 = automatic; allowance: mm the pitch diameter gets more (hole) or less (boss), None = automatic
    "thread": {**{key: _COMMON_FIELDS[key] for key in ("speed", "feed", "plunge")}, "size": ("auto", threads.SIZE_KEYS),
               "major": (8.0, 0.5, 500.0), "pitch": (1.25, 0.1, 20.0), "hand": ("auto", ("auto", "right", "left")),
               "length": (0.0, 0.0, 10000.0), "passes": (0, 0, 50), "direction": ("climb", ("climb", "conventional")),
               "allowance": (None, 0.0, 5.0)},
    # width: on edges that are sharp in the part; tip_below: 0 = automatic
    "chamfer": {**_COMMON_FIELDS, "width": (0.5, 0.01, 50.0), "tip_below": (0.0, 0.0, 100.0),
                "direction": ("climb", ("climb", "conventional"))},
    # surface: where it is engraved: the face the sketch lies on, the top of the part or `level` below that;
    # depth: along lines; max_depth: of a V-carve, 0 = as deep as the letters are wide
    "engrave": {**_COMMON_FIELDS, "mode": ("line", ("line", "carve")),
                "surface": ("auto", ("auto", "part", "value")), "level": (0.0, 0.0, 10000.0),
                "depth": (0.2, 0.01, 1000.0), "max_depth": (0.0, 0.0, 1000.0)},
    # power in percent, feed and passes: 0 = a starting value for the material; step: 0 = the width of the beam
    "lasercut": {**_LASER_FIELDS, "side": ("outside", ("outside", "inside", "on"))},
    "laserengrave": {**_LASER_FIELDS, "mode": ("line", ("line", "fill")), "step": (0.0, 0.0, 10.0), "angle": (0, (0, 90)),
                     "overscan": (2.0, 0.0, 100.0)},
}
TAB_FIELDS = {"count": (0, 0, 200), "width": (6.0, 0.1, 1000.0), "height": (1.5, 0.05, 1000.0)}


def setup_new():
    return {"up": "+Z", "turn": 0, "stock": {"margin": list(DEFAULT_MARGIN)},
            "origin": {"x": "left", "y": "front", "z": "top", "point": [0.0, 0.0, 0.0], "wcs": "G54"},
            "clearance": 10.0, "retract": 2.0, "clamps": []}


def output_new():
    return {"split": "tool", "tool_change": None, "comments": True, "sheet": True}


def job_new():
    job = {"version": JOB_VERSION, "units": "mm", "material": "Aluminium", "components": [],
           "sketches": [], "setup": setup_new(), "machine": copy.deepcopy(last_machine()), "tools": [],
           "operations": [], "output": output_new()}
    suit_machine(job)
    return job


def suit_machine(job, before="router"):
    """What a new job without any operation has for a machine that only has a laser: a sheet as thick as the part, nothing on
    top of it, and wood. before: kind of the machine it had. Only values nobody has changed; True when one is another now."""
    margin, now = job["setup"]["stock"]["margin"], job["machine"]["kind"]
    if job["operations"] or now == before:
        return False
    top, material = (DEFAULT_MARGIN[5], 0.0), ("Aluminium", "Plywood")
    if now != "laser":
        top, material = top[::-1], material[::-1]
    changed = margin[5] == top[0]
    if changed:
        margin[5] = top[1]
    if job["material"] == material[0]:
        job["material"], changed = material[1], True
    return changed


def _setup_from_data(data):
    data = data if isinstance(data, dict) else {}
    setup = setup_new()
    setup["up"] = _choice(data, "up", UP_SIDES)
    setup["turn"] = _choice(data, "turn", (0, 90, 180, 270))
    stock = data.get("stock") if isinstance(data.get("stock"), dict) else {}
    setup["stock"]["margin"] = [max(0.0, x) for x in _vector(stock.get("margin"), 6, DEFAULT_MARGIN)]
    origin = data.get("origin") if isinstance(data.get("origin"), dict) else {}
    setup["origin"] = {"x": _choice(origin, "x", ("left", "centre", "right", "point")),
                       "y": _choice(origin, "y", ("front", "centre", "back", "point")),
                       "z": _choice(origin, "z", ("top", "bottom", "point")),
                       "point": _vector(origin.get("point"), 3, (0.0, 0.0, 0.0)),
                       "wcs": _choice(origin, "wcs", WORK_OFFSETS)}
    setup["clearance"] = _number(data, "clearance", 10.0, 0.1, 1000.0)
    setup["retract"] = _number(data, "retract", 2.0, 0.1, 1000.0)
    setup["clamps"] = _unique([{"uid": new_uid(), **clamp} for clamp in clamps.read(data.get("clamps"))[0]])
    return setup


def _ref_from_data(data):
    """A geometry reference (see operation "geometry"), or None when it cannot be one. "setup" of a
    hole is there only while it stands across the spindle (see turn_setup)."""
    def finite(values):
        numbers = [float(x) for x in values]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("not finite")
        return numbers
    if not isinstance(data, dict):
        return None
    kind = data.get("kind")
    try:
        if kind in ("outline", "edges"):
            return {"kind": kind}
        if kind == "face":
            signature = finite(data["signature"])
            if len(signature) != 7:
                return None
            return {"kind": "face", "component": str(data["component"]), "body": int(data["body"]),
                    "face": int(data["face"]), "signature": signature}
        if kind in ("hole", "boss"):
            x, y, d, top, bottom = finite([data["c"][0], data["c"][1], data["d"], data["top"], data["bottom"]])
            hole = {"kind": kind, "c": [x, y], "d": d, "top": top, "bottom": bottom}
            if kind == "hole":
                hole["through"] = bool(data.get("through", False))
            if data.get("setup") is not None:
                up, turn = data["setup"]
                if up not in UP_SIDES or turn not in (0, 90, 180, 270):
                    return None                    # (without it the place would be another one)
                hole["setup"] = [up, int(turn)]
            return hole
        if kind == "sketch":
            loop = data.get("loop")
            return {"kind": "sketch", "name": str(data["name"]),
                    "loop": loop if loop in (None, paths.TEXT) else int(loop)}
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        pass
    return None


def _entry_from_data(data):
    """An entry of op["confirmed"] (see mark_moved), None when it cannot be one (its mark stays)."""
    def numbers(values, *shape):
        array = np.asarray(values, float).reshape(shape)
        if not np.isfinite(array).all():
            raise ValueError("not finite")
        return array.tolist()
    try:
        kind = data["source"]
        entry = {"source": kind, "text": str(data.get("text") or "")}
        if data.get("old"):
            entry["old"] = str(data["old"])
        if kind == "face":
            if data.get("now") is not None:
                entry["now"] = numbers(data["now"], 7)
            return dict(entry, component=str(data["component"]), body=int(data["body"]), face=int(data["face"]),
                        signature=numbers(data["signature"], 7))
        loop = data.get("loop")
        single = loop not in (None, paths.TEXT)
        entry.update(name=str(data["name"]), loop=int(loop) if single else loop)
        if kind == "sketch":
            loops = [{"pts": numbers(loop["pts"], -1, 2), "area": numbers(loop["area"], 1)[0]}
                     for loop in data["loops"]]
            if single and len(loops) != 1 or not all(loop["pts"] for loop in loops):
                return None
            return dict(entry, only=0 if single else None, frame=numbers(data["frame"], 4, 3),
                        loops=loops, points=numbers(data.get("points") or [], -1, 2))
        if kind == "part" and data["up"] in UP_SIDES:
            entry.update(up=data["up"], contours=numbers(data["contours"], -1, 5),
                         boxes=numbers(data["boxes"], -1, 2, 3), wide=numbers(data["wide"], 1)[0],
                         top=numbers(data["top"], 1)[0],
                         heights=[[int(n), None if z is None else numbers(z, 1)[0]] for n, z in data["heights"]])
            if entry["contours"] and all(n > 0 for n, _ in entry["heights"]) and \
                    sum(n for n, _ in entry["heights"]) == len(_spots(entry["contours"], entry["wide"])):
                return entry
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError):
        pass
    return None


def operation_from_data(data):
    """A validated operation; None when the kind is not known. Unknown keys are kept."""
    if isinstance(data, dict) and data.get("kind") == READ_KIND:
        number = data.get("number")
        return {"uid": _text(data.get("uid")) or new_uid(), "kind": READ_KIND, "name": _text(data.get("name"), "Program", 80),
                "enabled": bool(data.get("enabled", True)), "tool": str(data.get("tool") or ""), "geometry": [],
                "run": int(_number(data, "run", 0, 0)), "guessed": bool(data.get("guessed", False)),
                "number": None if number is None else int(_number(data, "number", 0, -10 ** 6))}
    if not isinstance(data, dict) or data.get("kind") not in OPERATION_KINDS:
        return None
    kind = data["kind"]
    op = {key: _plain(value) for key, value in data.items() if not str(key).startswith("_")}
    op["uid"] = _text(data.get("uid")) or new_uid()
    op["name"] = _text(data.get("name"), KIND_TITLES[kind], 80)
    op["enabled"] = bool(data.get("enabled", True))
    op["tool"] = str(data.get("tool") or "")
    refs = data.get("geometry")
    refs = [_ref_from_data(ref) for ref in refs] if isinstance(refs, (list, tuple)) else []
    op["geometry"] = [ref for ref in refs if ref is not None]
    for key, field in OPERATION_FIELDS[kind].items():
        if isinstance(field[1], tuple):
            op[key] = data[key] if data.get(key) in field[1] else field[0]
        elif field[0] is None and data.get(key) is None:
            op[key] = None
        else:
            op[key] = _number(data, key, field[0] or 0.0, field[1], field[2])
    if kind == "thread":
        op["passes"], op["spring"] = int(op["passes"]), bool(data.get("spring", False))
    if kind in LASER_KINDS:
        op["passes"], op["air"] = int(op["passes"]), bool(data.get("air", False))
    moved = data.get("moved")
    op.pop("moved", None)
    if isinstance(moved, dict) and moved:          # see mark_moved
        op["moved"] = {_text(key, "geometry"): _text(value, "changed") for key, value in moved.items()}
    confirmed = data.get("confirmed")
    op.pop("confirmed", None)
    entries = [_entry_from_data(entry) for entry in confirmed] if isinstance(confirmed, (list, tuple)) else []
    if any(entries):
        op["confirmed"] = [entry for entry in entries if entry is not None]
    if kind in ("profile", "lasercut"):
        tabs = data.get("tabs") if isinstance(data.get("tabs"), dict) else {}
        op["tabs"] = {key: _number(tabs, key, *field) for key, field in TAB_FIELDS.items()}
        op["tabs"]["count"] = int(op["tabs"]["count"])
    return op


def _plain(value):
    """A copy made of plain JSON types: one odd value would spoil the project file."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def _snapshot_from_data(data):
    """A sketch snapshot with the points as tuples, as paths.sketch_snapshot makes it. One that cannot be read
    keeps its name, so that Update can read the sketch again."""
    name = data["name"]
    if not isinstance(name, str) or not name:
        raise ValueError("no name")
    try:
        return _sketch_from_data(data)
    except Exception as ex:                        # (whatever a damaged file holds, the job has to open)
        cad._dbg(f"CAM sketch '{name}' could not be read: {ex}")
        return {"name": name, "frame": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "loops": [], "points": [], "signature": None, "damaged": "it cannot be read"}


def _sketch_from_data(data):
    def pair(value):
        if not (math.isfinite(value[0]) and math.isfinite(value[1])):
            raise ValueError("not finite")
        return (float(value[0]), float(value[1]))
    snapshot = dict(data, name=str(data["name"]))
    snapshot["frame"] = [[float(x) for x in vector] for vector in data["frame"]]
    loops = []
    for loop in data.get("loops") or []:
        loop = dict(loop)
        loop["segs"] = [{key: pair(value) if key in ("a", "b", "c") else value
                         for key, value in seg.items()} for seg in loop["segs"]]
        loop["pts"] = [pair(point) for point in loop["pts"]]
        loops.append(loop)
    snapshot["loops"] = loops
    snapshot["points"] = [list(pair(point)) for point in data.get("points") or []]
    if "chains" in data:                           # (a copy of version 1 does not know its open lines)
        snapshot["chains"] = []
        for chain in data["chains"] or []:
            segs = [{key: pair(value) if key in ("a", "b", "c") else value for key, value in seg.items()}
                    for seg in chain["segs"]]
            snapshot["chains"].append(dict(chain, pts=[pair(point) for point in chain["pts"]], segs=segs))
    snapshot.pop("damaged", None)
    damage = paths.snapshot_damage(snapshot)
    if damage:                                     # kept, but nothing is milled with it: see PartGeometry
        snapshot["damaged"] = damage
    return snapshot


def _component_from_data(data):
    component = {key: _plain(value) for key, value in data.items()
                 if key != "bodies" and not str(key).startswith("_")}
    component["name"] = str(data["name"])
    component["kind"] = data["kind"] if data.get("kind") in ("project", "file") else "file"
    component["visible"] = bool(data.get("visible", True))
    bodies = []
    for body in data["bodies"]:
        vertices = np.asarray(body["vertices"], float).reshape(-1, 3)
        triangles = np.asarray(body["triangles"], np.int64).reshape(-1, 3)
        if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(vertices)) or \
                not np.isfinite(vertices).all():
            raise ValueError("damaged mesh")
        faces = [face for face in body.get("faces") or []
                 if all(0 <= int(t) < len(triangles) for t in face.get("tris", ()))]
        new = cad.assembly_body(str(body.get("name", component["name"])), vertices, (), faces,
                                body.get("color", cad.DEFAULT_SOLID_COLOR), body.get("opacity", 1.0),
                                body.get("fused", False), body.get("material"))
        new["triangles"] = [tuple(triangle) for triangle in triangles.tolist()]
        bodies.append(new)
    component["bodies"] = bodies
    return component


def job_from_data(data):
    """The job of saved data; a new job for None. It takes what it can read and never raises: one
    bad CAM job must not keep a whole project from opening. What was left out is told in
    job["_notes"], which the window shows."""
    job = job_new()
    if not isinstance(data, dict) or not data:
        return job
    notes = []
    if _number(data, "version", 1) > JOB_VERSION:
        notes.append("The job was saved by a newer version of the CAM add-on: check all settings.")
    job["material"] = _text(data.get("material"), job["material"])
    job["setup"] = _setup_from_data(data.get("setup"))
    lost = clamps.read(data["setup"].get("clamps"))[1] if isinstance(data.get("setup"), dict) else 0
    if data.get("setup") is not None and not isinstance(data["setup"], dict):
        notes.append("Stock, work origin and clamps of the job could not be read: set them again.")
    if lost:
        notes.append(f"{lost} clamp(s) of the job could not be read: enter them again, the check does not know them.")
    beam = data.get("laser_machine")               # (under a name of its own: older versions would mill with it)
    if isinstance(beam, dict):
        job["machine"] = machine_settings(dict(beam, kind="laser"))
    elif isinstance(data.get("machine"), dict):
        job["machine"] = machine_settings(data["machine"])
    def items(key):
        return data[key] if isinstance(data.get(key), (list, tuple)) else []
    for item in items("components"):
        try:
            job["components"].append(_component_from_data(item))
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError) as ex:
            name = item.get("name", "?") if isinstance(item, dict) else "?"
            notes.append(f"Part '{name}' could not be read ({ex}): import it again.")
    for item in items("sketches"):
        try:
            job["sketches"].append(_snapshot_from_data(item))
            if job["sketches"][-1].get("damaged"):
                notes.append(f"The copy of the sketch '{job['sketches'][-1]['name']}' in this job is damaged "
                             f"({job['sketches'][-1]['damaged']}): press Update to read it again, or choose another "
                             "sketch if the project does not have it any more.")
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
            notes.append("A sketch of the job could not be read: choose it again.")
    stored = [*items("tools"), *items("cone_tools")]
    job["tools"] = _unique(known_tools(stored))
    if len(job["tools"]) < len(stored):
        notes.append(f"{len(stored) - len(job['tools'])} tool(s) of the job could not be read or are of a kind this "
                     "version does not know: choose another one for the operations without a tool.")
    for item in items("operations"):
        op = operation_from_data(item)
        if op is None:
            notes.append("An operation of a kind this version does not know was left out.")
        else:
            job["operations"].append(op)
            wanted = item.get("geometry")
            if isinstance(wanted, (list, tuple)) and len(wanted) > len(op["geometry"]):
                text = f"{op['name']}: {len(wanted) - len(op['geometry'])} picked place(s) could not be read"
                if not op["geometry"]:             # (a Profile without a pick would cut around the part)
                    op["enabled"] = False
                    text += ", the operation is not ticked any more"
                notes.append(text + ": pick them again.")
    _unique(job["operations"])
    _program_from_data(job, data.get("program"), notes)
    output = data.get("output") if isinstance(data.get("output"), dict) else {}
    job["output"]["split"] = _choice(output, "split", ("tool", "pause"))
    job["output"]["comments"] = bool(output.get("comments", True))
    job["output"]["sheet"] = bool(output.get("sheet", True))
    if output.get("tool_change") is not None:
        change = _vector(output["tool_change"], 2, (math.inf, 0.0))
        job["output"]["tool_change"] = change if math.isfinite(change[0]) else None
    if notes:
        job["_notes"] = notes
    return job


def _program_from_data(job, program, notes):
    """job["program"] of saved data, together with its operations; one without the other is of no use"""
    reads = [op for op in job["operations"] if op["kind"] == READ_KIND]
    if program is None and not reads:
        return
    job["operations"] = reads
    try:
        box = np.array(program["box"], float)
        if box.shape != (2, 3) or not np.isfinite(box).all() or not (box[1] - box[0] > 1e-3).all():
            raise ValueError("the size of the stock is missing")
        inches = program.get("inches")
        job["program"] = {"name": _text(program.get("name"), "program.nc"), "path": str(program.get("path") or ""),
                          "text": str(program["text"]), "inches": None if inches is None else bool(inches),
                          "box": box.tolist(), "guessed": bool(program.get("guessed", False))}
        count = len(importer.runs(read_program(job)))
        job["operations"] = [op for op in reads if op["run"] < count]
        if len({op["run"] for op in job["operations"]}) != count:
            raise ValueError("the runs of its tools do not fit")
    except (TypeError, ValueError, KeyError, AttributeError) as ex:
        job.pop("program", None)
        job["operations"] = []
        notes.append(f"The G-code of this job could not be read ({ex}): open its file again.")


def job_state(job):
    """Light snapshot (undo, unsaved changes, worker): shares the meshes and the sketch
    snapshots, which are never changed in place, and drops the "_" keys."""
    components = []
    for component in job["components"]:
        data = {key: copy.deepcopy(value) for key, value in component.items()
                if key != "bodies" and not key.startswith("_")}
        data["bodies"] = [{key: (value if key in _BODY_SHARED else copy.deepcopy(value))
                           for key, value in body.items() if not key.startswith("_")}
                          for body in component["bodies"]]
        components.append(data)
    state = {key: copy.deepcopy(value) for key, value in job.items()
             if key not in ("components", "sketches") and not key.startswith("_")}
    state["components"] = components
    # (dicts of their own: the main window renames a sketch in the job)
    state["sketches"] = [{key: (value if key in _SKETCH_SHARED else copy.deepcopy(value))
                          for key, value in sketch.items() if not key.startswith("_")}
                         for sketch in job["sketches"]]
    return state


def _freeze(value, shared=False):
    if shared or isinstance(value, np.ndarray):
        return ("shared", id(value))
    if isinstance(value, dict):
        # ("moved" of an operation and "confirmed" are a reminder, no setting: taking it away is no change of the job)
        return tuple(sorted((key, _freeze(entry, key in _BODY_SHARED or key in _SKETCH_SHARED))
                            for key, entry in value.items() if key not in ("moved", "confirmed")))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def state_key(state):
    """Hashable, comparable form of a job_state (meshes and sketches by identity: valid as long as
    the snapshot is kept)."""
    return _freeze(state)


def job_to_data(job):
    """JSON-ready data for the project file. The mesh lists are made once per body and shared."""
    data = {key: _plain(value) for key, value in job.items()
            if key not in ("components",) and not key.startswith("_")}
    components = []
    for component in job["components"]:
        item = {key: _plain(value) for key, value in component.items()
                if key != "bodies" and not key.startswith("_")}
        item["bodies"] = []
        for body in component["bodies"]:
            vertices, triangles = cad._assembly_body_lists(body)
            out = {key: _plain(value) for key, value in body.items()
                   if key not in _BODY_SHARED and not key.startswith("_")}
            out.update(vertices=vertices, triangles=triangles, faces=_plain(body["faces"]))
            item["bodies"].append(out)
        components.append(item)
    data["components"] = components
    data["tools"], cones = split_cones(data["tools"])
    if cones:
        data["cone_tools"] = cones
    beam = any(tool["kind"] == "laser" for tool in cones) or job["machine"]["kind"] == "laser" or \
        any(op["kind"] in LASER_KINDS for op in job["operations"])
    if job["machine"]["kind"] == "laser":
        data["laser_machine"] = data.pop("machine")
    thread = any(item["kind"] == "thread" for item in (*cones, *job["operations"]))
    data["version"] = 6 if thread else 5 if job["setup"]["clamps"] else 4 if beam else 3 if job.get("program") else \
        2 if cones or any(op["kind"] in NEW_KINDS for op in job["operations"]) else 1
    return data


def follows_lines(op):
    """Does an operation take the open lines of a sketch as well?"""
    return op["kind"] in ("engrave", "laserengrave") and op["mode"] == "line" or op["kind"] == "lasercut" and op["side"] == "on"


def job_tool(job, uid):
    return next((tool for tool in job["tools"] if tool["uid"] == uid), None)


def job_operation(job, uid):
    return next((op for op in job["operations"] if op["uid"] == uid), None)


def job_axes(job):
    """Setup axes (rows u, v, w in world coordinates)."""
    return np.asarray(paths.setup_axes(job["setup"]["up"], job["setup"]["turn"]), float)


def job_part_box(job):
    """(low, high) of the visible parts in setup coordinates, or None. As the bounds of
    paths.PartGeometry, but without the work of fusing the meshes."""
    axes = job_axes(job)
    lows, highs = [], []
    for component in job["components"]:
        if not component.get("visible", True):
            continue
        for body in component["bodies"]:
            if body.get("fused") or not len(body["triangles"]):
                continue
            points = np.asarray(body["vertices"], float) @ axes.T
            lows.append(points.min(0)); highs.append(points.max(0))
    if not lows:
        return None
    return np.min(lows, axis=0), np.max(highs, axis=0)


def own_stock(job):
    """The stock is a box of its own, in the coordinates of a G-code file without a part."""
    return bool(job.get("program")) and not job["components"]


def job_geometry_key(job):
    """paths.geometry_key and what this module adds: the stock without a part"""
    return paths.geometry_key(job) + (json.dumps(job["program"]["box"]) if own_stock(job) else "")


def part_geometry(job):
    geometry = paths.PartGeometry(job)
    if own_stock(job):
        geometry.stock_low, geometry.stock_high = job_stock_box(job)
    return geometry


def job_stock_box(job):
    box = job_part_box(job)
    if box is None:
        return tuple(np.array(corner, float) for corner in job["program"]["box"]) if own_stock(job) else None
    margin = np.asarray(job["setup"]["stock"]["margin"], float)
    return box[0] - margin[[0, 2, 4]], box[1] + margin[[1, 3, 5]]


def turn_setup(job, up, turn):
    """Another side of the part looks to the spindle. Holes and a picked origin are kept in setup
    coordinates, so they are carried over to the same place of the part. Returns the number of
    picked holes that now stand across the spindle: they keep their old coordinates and the setup
    these belong to in "setup", are reported by the operation, and are right again as soon as the
    spindle looks along them, whatever sides were on top in between. Operations that cut a sketch to
    a depth of their own are marked: they would do that in any side of the part."""
    before = [job["setup"]["up"], job["setup"]["turn"]]
    old = job_axes(job)
    job["setup"]["up"], job["setup"]["turn"] = up, turn
    new = job_axes(job)
    if up != before[0]:
        for op in own_depth_operations(job):
            first = (op.get("moved") or {}).get(TURNED, before[0]).split(" ")[0]     # (over any turns)
            mark_moved(op, TURNED, f"{first} → {up}" if first != up else "")
        for op in job["operations"]:               # what lies below a sketch is known for each side by itself
            below = [entry for entry in op.get("confirmed") or () if entry["source"] == "part"]
            if below:
                mark_moved(op, SHIFTED, _mark_of([entry for entry in below if entry["up"] == up]))
    change = new @ old.T                           # old setup coordinates -> new ones
    origin = job["setup"]["origin"]
    origin["point"] = [round(float(x), 6) + 0.0 for x in change @ np.asarray(origin["point"], float)]
    lost = 0
    for op in job["operations"]:
        for ref in op["geometry"]:
            if ref["kind"] not in ("hole", "boss"):
                continue
            own = ref.pop("setup", None) or before
            carry = new @ np.asarray(paths.setup_axes(*own), float).T
            if abs(abs(carry[2, 2]) - 1.0) > 1e-6:
                ref["setup"] = list(own)
                lost += 1
                continue
            top = carry @ np.array([*ref["c"], ref["top"]])
            bottom = carry @ np.array([*ref["c"], ref["bottom"]])
            ref["c"] = [round(float(top[0]), 6) + 0.0, round(float(top[1]), 6) + 0.0]
            ref["top"], ref["bottom"] = float(max(top[2], bottom[2])), float(min(top[2], bottom[2]))
    return lost


def sketch_matches(snapshot, entry):
    """Was the sketch of a job made from this sketch of the project, as it is now?"""
    return not snapshot.get("damaged") and \
        _plain(paths.sketch_signature(entry)) == _plain(snapshot.get("signature")) and \
        ("chains" not in snapshot or _plain(paths.chain_signature(entry)) == _plain(snapshot.get("chain_signature")))


def drop_unused(job):
    """Tools and sketch snapshots no operation uses any more leave the job."""
    used = {op["tool"] for op in job["operations"]}
    names = {ref["name"] for op in job["operations"] for ref in op["geometry"] if ref["kind"] == "sketch"}
    if any(tool["uid"] not in used for tool in job["tools"]):
        job["tools"] = [tool for tool in job["tools"] if tool["uid"] in used]
    if any(sketch["name"] not in names for sketch in job["sketches"]):
        job["sketches"] = [sketch for sketch in job["sketches"] if sketch["name"] in names]


# ── faces of the part ─────────────────────────────────────────────────────────
def _islands(loops, index, carve=False):
    """How many contours of a sketch stand as islands in one of its contours: for a pocket only in an outer one, for a
    V-carve in every one (the middle of a letter in a frame)."""
    if index is None or not carve and loops[index].get("depth", 0) % 2:
        return 0
    return sum(loop.get("parent") == index for loop in loops)


def _islands_text(count, carve=False):
    """carve: a V-carve goes round the islands of a contour, a pocket mills them away with it."""
    if carve:
        return "without its island" if count == 1 else f"without its {count} islands"
    return "its island is milled away" if count == 1 else f"its {count} islands are milled away"


def segment_faces(vertices, triangles, angle_deg=30.0):
    """Face records of a plain triangle mesh (STL, OBJ): neighbouring triangles whose normals
    differ by less than `angle_deg` belong to one face, so single faces can be picked."""
    V = np.asarray(vertices, float).reshape(-1, 3)
    T = np.asarray(triangles, np.int64).reshape(-1, 3)
    scale = max(float(np.ptp(V, axis=0).max()) if len(V) else 0.0, 1e-9)
    weld = np.unique(np.round(V / (scale * 1e-7)).astype(np.int64), axis=0, return_inverse=True)[1]
    W = weld.ravel()[T]
    P = V[T]
    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    edges = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(T)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    shared = np.all(edges[1:] == edges[:-1], axis=1)
    a, b = owner[:-1][shared], owner[1:][shared]
    smooth = (normal[a] * normal[b]).sum(1) >= math.cos(math.radians(angle_deg))
    labels = paths.connected_labels(len(T), a[smooth], b[smooth])
    order = np.argsort(labels, kind="stable")
    faces = []
    for tris in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1) if len(T) else ():
        mean = normal[tris].sum(0)
        mean /= max(float(np.linalg.norm(mean)), 1e-30)
        faces.append({"planar": bool((normal[tris] @ mean).min() > math.cos(math.radians(0.5))),
                      "tris": [int(t) for t in tris]})
    return faces


def _split_plain_meshes(component):
    for body in component["bodies"]:
        faces, count = body["faces"], len(body["triangles"])
        if count >= 2 and (not faces or len(faces) == 1 and not faces[0].get("planar") and
                           len(faces[0].get("tris", ())) >= count):
            body["faces"] = segment_faces(body["vertices"], body["triangles"])


def face_signature(body, face_index):
    """[centre xyz, unit normal xyz, area] of a body face in world coordinates."""
    return paths.face_signatures(body["vertices"], body["triangles"], [body["faces"][face_index]])[0].tolist()


def remap_faces(job, component, changed=None):
    """After Update: the picked faces of the part are found again by their signatures. Returns how
    many are gone; those stay in the operation, which then reports the missing face. The list
    `changed` gets a text for every face that is at another height or of another size than the user
    has seen it last: it may be another one than was picked."""
    lost, up = 0, job_axes(job)[2]
    signatures = {index: paths.face_signatures(body["vertices"], body["triangles"], body["faces"])
                  for index, body in enumerate(component["bodies"]) if not body.get("fused")}
    for op in job["operations"]:
        entries, told = _confirmed(op, "face", FACE_SOURCE), []
        # (each with its entry before any number changes: one face can get the number another one had)
        known = _faces_seen(op, entries)
        for ref, entry in known:
            if ref["component"] != component["name"]:
                continue
            found = paths.find_face(signatures, ref)
            if found is None:
                lost += 1
                continue
            if entry is None:
                entry = {"source": "face", "component": ref["component"], "signature": ref["signature"], "text": ""}
                entries.append(entry)
            new = signatures[found[0]][found[1]].tolist()
            entry["body"], entry["face"] = ref["body"], ref["face"] = found
            ref["signature"] = entry["now"] = new
            old, before = entry["signature"], entry["text"]
            way = np.array(new[:3]) - old[:3]
            move, ratio = float(up @ way), new[6] / max(old[6], 1e-12)
            aside = float(np.linalg.norm(way - move * up))
            entry["text"] = ", ".join(
                [f"{abs(move):.2f} mm {'higher' if move > 0 else 'lower'}"] * (abs(move) > 0.01) +
                [f"{aside:.2f} mm aside"] * (aside > MOVED) +
                [f"{old[6]:.4g} → {new[6]:.4g} mm²"] * (not 0.8 < ratio < 1.25))
            if entry["text"] and entry["text"] != before and entry["text"] not in told:
                told.append(entry["text"])
            if np.allclose(new, old, rtol=1e-6, atol=1e-4) and not entry.get("old"):
                entries[:] = [other for other in entries if other is not entry]          # back where it was
        if told and changed is not None:
            changed.append(f"{op['name']} (face now {'; '.join(told[:3])}{'; ...' * (len(told) > 3)})")
        _keep_confirmed(op, "face", FACE_SOURCE, entries)
    return lost


MOVED = 0.5             # mm, a sketch contour or a face that is farther away after Update is named
FACE_SOURCE = "picked face"
DAMAGED = "its copy in the job was damaged"
TURNED, SHIFTED = "side on top", "part under the sketch"      # sources of marks, see own_depth_operations


def _sketch_source(name):
    return f"contour of the sketch '{name}'"


def own_depth_operations(job):
    """Those that cut a sketch to a depth the user has entered, also into the solid part. Nothing in the
    part stops them when it is turned over or lies elsewhere below the sketch, so they are marked then. An
    engraving and a chamfer along a sketch always do."""
    return [op for op in job["operations"] if op["kind"] != "face" and
            (op.get("bottom") == "value" or op["kind"] in (*NEW_KINDS, *LASER_KINDS)) and
            any(ref["kind"] == "sketch" for ref in op["geometry"])]


def _with_lines(op, sketch):
    """A sketch as an operation sees it: for an engraving its open lines are contours (without area) as well."""
    if op["kind"] not in ("engrave", *LASER_KINDS) or sketch is None or not sketch.get("chains"):
        return sketch
    return dict(sketch, loops=[*sketch["loops"], *({"pts": chain["pts"], "area": 0.0} for chain in sketch["chains"])])


def moved_text(source, text):
    """The warning a mark gives."""
    if source == TURNED:
        old, _, new = text.partition(" → ")
        return f"The part was turned over (side on top {text}). This operation cuts a sketch to its own depth and now " \
               f"goes into the part from the side {new}, before it was {old}. Look at the toolpath: does it belong to " \
               "this side? If not, untick it."
    since = "when this operation was last exported or its geometry was picked"
    if source == SHIFTED:
        return f"The part does not lie below the sketch as it did {since} ({text}). The operation cuts to its own " \
               "depth into whatever is there now. Look at the toolpath: is it still the place you mean?"
    if source == FACE_SOURCE and "aside" not in text and "→" not in text:
        return f"The {source} is not where it was {since}: it is {text} now, and the operation follows it. Look at " \
               "the toolpath: is it still the place you mean?"
    both = "parts" if source == FACE_SOURCE else "sketches"
    return f"The {source} is not what it was {since} ({text}). Look at the toolpath: is it still the place you " \
           f"mean? Have two {both} exchanged their names?"


# Marks: what the geometry of an operation is taken from can change with an Update, with every reading of a
# sketch and with the parts that are visible. op["confirmed"] keeps how it was when the user has seen it last
# (picked it, or wrote a program after the warnings), one entry for each reference that has changed at all
# since: {"source": "face", "sketch" or "part" (what lies below a sketch, for one side on top), "text": what is
# different now, "" while it is little, "old": the text of a mark whose beginning is not known, "now": the
# signature the face has since the last Update, ...}. What lies below a sketch is also kept while no part is
# visible and while another side is on top, to be compared when it can be seen again. So many
# small steps count together, and what is back in its place needs no question. op["moved"] = {source: text}
# holds the marks themselves.
def mark_moved(op, source, text):
    """Keeps in the operation that its geometry is somewhere else: said at every export until the geometry
    is chosen again or a program was written after the warning."""
    if text:
        op.setdefault("moved", {})[source] = text
    else:
        op.get("moved", {}).pop(source, None)
        if not op.get("moved", True):
            del op["moved"]


def _entry_ref(item):
    """What tells the references of an operation (and their entries) apart."""
    if "component" in item:
        return item["component"], item["body"], item["face"]
    return item["name"], item["loop"]


def _faces_seen(op, entries):
    """[(picked face of the operation, its entry or None)]. The number alone does not tell: a face that is gone
    keeps its old one, which may belong to another picked face by now."""
    out, free = [], [entry for entry in entries if not entry.get("mark")]
    for ref in op["geometry"]:
        if ref["kind"] == "face":
            entry = next((entry for entry in free if _entry_ref(entry) == _entry_ref(ref) and
                          entry.get("now", ref["signature"]) == ref["signature"]), None)
            free = [other for other in free if other is not entry]
            out.append((ref, entry))
    return out


def _confirmed(op, kind, source, match=lambda entry: True):
    """The entries of a kind (a list of its own). A mark without entries comes from an older version."""
    entries = [entry for entry in op.get("confirmed") or () if entry["source"] == kind and match(entry)]
    if not entries and source in op.get("moved", {}):
        entries = [{"source": kind, "text": "", "old": op["moved"][source], "mark": True}]
    return entries


def _mark_of(entries):
    """The text of the mark a group of entries gives, "" for none."""
    texts = list(dict.fromkeys(text for entry in entries for text in (entry.get("old"), entry["text"]) if text))
    return "; ".join(texts[:3]) + (f"; {len(texts) - 3} more" if len(texts) > 3 else "")


def _keep_confirmed(op, kind, source, entries, match=lambda entry: True):
    """Puts the entries back and makes the mark of them."""
    mark_moved(op, source, _mark_of(entries))
    old = next((entry["old"] for entry in entries if entry.get("mark")), None)
    entries = [entry for entry in entries if not entry.get("mark")]
    if old and entries:
        entries[0]["old"] = old
    rest = [entry for entry in op.get("confirmed") or () if entry["source"] != kind or not match(entry)]
    op["confirmed"] = rest + entries
    if not op["confirmed"]:
        del op["confirmed"]


def forget_moved(op, up=None, everything=False):
    """What was taken out of the operation (and chosen again perhaps) needs no reminder any more. up: side of
    the part that is on top."""
    if everything:
        op.pop("moved", None); op.pop("confirmed", None)
        return
    refs = [ref for ref in op["geometry"] if ref["kind"] in ("face", "sketch")]
    there, marks = {_entry_ref(ref) for ref in refs}, set()
    for ref in refs:
        marks |= {FACE_SOURCE} if ref["kind"] == "face" else {_sketch_source(ref["name"]), TURNED, SHIFTED}
    for source in [source for source in op.get("moved") or () if source not in marks]:
        mark_moved(op, source, "")
    groups = {}
    for entry in op.get("confirmed") or ():
        kind = entry["source"]
        groups.setdefault((kind, entry["name"] if kind == "sketch" else entry.get("up")), []).append(entry)
    left, faces = [], {id(entry) for _ref, entry in _faces_seen(op, [
        entry for entry in op.get("confirmed") or () if entry["source"] == "face"])}
    for (kind, of), entries in groups.items():
        stay = [entry for entry in entries if (id(entry) in faces if kind == "face" else _entry_ref(entry) in there)]
        old = next((entry["old"] for entry in entries if entry.get("old")), None)
        if old and stay:
            stay[0].setdefault("old", old)
        left += stay
        if len(stay) < len(entries) and (kind != "part" or of == up):
            mark_moved(op, {"face": FACE_SOURCE, "part": SHIFTED}.get(kind) or _sketch_source(of), _mark_of(stay))
    if "confirmed" in op:
        op["confirmed"] = left
        if not left:
            del op["confirmed"]


def _contours(snapshot, ref, axes, outlines=None):
    """[x, y of the middle, width, height, area] in the table plane of what a reference takes of a
    sketch; None when the contour is gone. The list `outlines` gets the points of the contours."""
    origin, u, v = (np.asarray(vector, float) for vector in snapshot["frame"][:3])
    place = lambda points: (origin + np.asarray(points, float).reshape(-1, 2) @ np.array([u, v])) @ axes[:2].T
    loops = snapshot["loops"]
    numbers = paths.loop_numbers(snapshot, ref["loop"])
    if numbers is None:
        return None
    loops = [loops[k] for k in numbers]
    if outlines is not None:
        outlines += [place(loop["pts"]) for loop in loops]
    out = []
    for loop in loops:
        low, high = (f(place(loop["pts"]), 0) for f in (np.min, np.max))
        out.append([*((low + high) / 2), *(high - low), abs(float(loop["area"]))])
    if ref["loop"] is None:
        out += [[*point, 0.0, 0.0, 0.0] for point in place(snapshot.get("points") or np.zeros((0, 2)))]
    return np.array(out, float).reshape(-1, 5)


def _reshaped(a, b, old, new):
    """What is different about a contour (points b, box and area new) of the same size and place as the one it
    was (a, old), "" when they have the same shape: mirrored, another corner cut out ..."""
    if len(a) == len(b) and np.allclose(a, b, atol=1e-6) or min(len(a), len(b)) < 3:
        far = 0.0
        if len(a) == len(b) == 2:                  # (one line: the same box, but over the other diagonal of it)
            far = min(max(math.dist(p, q) for p, q in zip(a, way)) for way in (b, b[::-1]))
        return (f"another direction, up to {far:.2f} mm", far) if far > MOVED else ("", 0.0)
    def points(p):                                 # all along the outline
        way = np.roll(p, -1, 0) - p
        long = np.hypot(*way.T)
        n = np.maximum(np.ceil(long / max(float(long.sum()) / 400.0, 1e-9)), 1).astype(int)
        k = np.repeat(np.arange(len(p)), n)
        return p[k] + way[k] * ((np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)) / n[k])[:, None]
    def apart(a, b):
        edges = lambda p: np.hstack((p, np.roll(p, -1, 0)))
        return max(float(paths._to_edges(points(a), edges(b)).max()), float(paths._to_edges(points(b), edges(a)).max()))
    # (a little larger or moved is no other shape)
    fitted = (b - new[:2]) * (old[2:4] / np.maximum(new[2:4], 1e-9)) + old[:2]
    if apart(a, fitted) <= MOVED:
        return "", 0.0
    far, area = apart(a, b), 0.0
    if old[4] == 0.0:                              # (an open line has no area)
        return f"another shape, up to {far:.2f} mm", far
    one, two = (paths.Region(paths._cross_section([p if paths._signed_area(p) > 0 else p[::-1]])) for p in (a, b))
    area = max(one.area + two.area - 2.0 * one.meet(two).area, 0.0)
    return f"another shape, {area:.4g} mm² differ, up to {far:.2f} mm", far


def sketch_moved(job, old, new, ref):
    """What is clearly different about the contours an operation takes from a sketch: a text, "" when they
    are where they were. Sketches that exchanged their names show up here."""
    axes = job_axes(job)
    was, are = [], []
    before = _contours(old, dict(ref, loop=old.get("only", ref["loop"])), axes, was)
    now = _contours(new, ref, axes, are)
    if before is None or now is None or not len(before) and not len(now):
        return ""                                  # (a contour that is gone is an error of the operation)
    if not len(before) or not len(now):
        return f"{len(before)} → {len(now)} contours and points"
    # every contour with the one it has become; with "all contours" their order says nothing
    apart = np.hypot(*(before[:, None, :2] - now[None, :, :2]).transpose(2, 0, 1)) + \
        np.abs(before[:, None, 2:4] - now[None, :, 2:4]).max(2)
    left, worst = set(range(len(now))), None
    for i in np.argsort(apart.min(1)).tolist():
        if not left:
            break
        j = min(left, key=lambda k: apart[i, k])
        left.discard(j)
        a, b = before[i], now[j]
        aside, sizes = math.dist(a[:2], b[:2]), np.abs(a[2:4] - b[2:4])
        larger = bool((sizes > np.maximum(MOVED, 0.1 * a[2:4])).any() or
                      a[4] > 0.0 and not 0.8 < b[4] / a[4] < 1.25)
        shape, far = ("", 0.0) if larger or i >= len(was) or j >= len(are) else _reshaped(was[i], are[j], a, b)
        far = max(far, float(apart[i, j]))
        if (aside > MOVED or larger or shape) and (worst is None or far > worst[0]):
            words = [f"{aside:.2f} mm aside"] * (aside > MOVED) + \
                [f"{a[2]:.4g} × {a[3]:.4g} → {b[2]:.4g} × {b[3]:.4g} mm"] * larger + [shape] * bool(shape)
            worst = far, ", ".join(words)
    words = [] if worst is None else [worst[1]]
    if len(before) != len(now):
        words.append(f"{len(before)} → {len(now)} contours and points")
    return ", ".join(words)


def _spots(contours, wide):
    """Points all over the place where a tool of this width cuts along or inside of contours."""
    points = []
    for x, y, w, h, _area in np.asarray(contours, float).reshape(-1, 5)[:200].tolist():
        n = int(min(60, max(8, (max(w, h) + 2.0 * wide) / 0.5)))
        side = np.arange(n) / (n - 1) * 1.0137 - 0.5131           # (never just along a wall)
        gx, gy = np.meshgrid(x + (w + 2.0 * wide) * side, y + (h + 2.0 * wide) * side)
        points.append(np.column_stack((gx.ravel(), gy.ravel())))
    return np.concatenate(points)


def places_below(job, geometry):
    """How the part lies below the sketches of the operations with a depth of their own now, {(operation uid,
    reference): entry of op["confirmed"]}. In the table plane before it is turned round (setup "turn"), so
    that does not matter. geometry: paths.PartGeometry, None when nothing is visible."""
    places, up = {}, job["setup"]["up"]
    if geometry is None or geometry.empty:
        return places
    axes, boxes = np.asarray(paths.setup_axes(up, 0), float), []
    for component in job["components"]:
        for body in component["bodies"] if component["visible"] else ():
            points = np.asarray(body["vertices"], float).reshape(-1, 3) @ axes.T
            if len(points):
                boxes.append([np.round(points.min(0), 4).tolist(), np.round(points.max(0), 4).tolist()])
    sketches = {sketch["name"]: sketch for sketch in job["sketches"]}
    for op in own_depth_operations(job):
        tool = job_tool(job, op["tool"])
        for ref in op["geometry"]:
            sketch = _with_lines(op, sketches.get(ref["name"]) if ref["kind"] == "sketch" else None)
            contours = None if sketch is None or sketch.get("damaged") else _contours(sketch, ref, axes)
            if contours is None or not len(contours):
                continue                               # (a contour that is gone is an error of the operation)
            wide = 1.0
            if tool is not None:                   # (a cone: as wide as it cuts, not as thick as it is)
                wide = paths.cutting_width(op, tool) if tool["kind"] == "vbit" else float(tool["diameter"])
            entry = {"source": "part", "up": up, "name": ref["name"], "loop": ref["loop"], "text": "",
                     "wide": wide, "contours": np.round(contours, 4).tolist(),
                     "boxes": boxes, "top": round(float(geometry.high[2]), 4)}
            entry["heights"] = _heights(job, geometry, _spots(entry["contours"], entry["wide"]))
            places[op["uid"], _entry_ref(ref)] = entry
    return places


def _heights(job, geometry, spots):
    """[[number of points, height of the part there or None], ...] at points as in places_below."""
    turn = (job_axes(job) @ np.asarray(paths.setup_axes(job["setup"]["up"], 0), float).T)[:2, :2]
    top = np.round(geometry.top_heights(*(spots @ turn.T).T), 3)
    cuts = np.flatnonzero(top[1:] != top[:-1]) + 1
    return [[len(run), float(run[0]) if np.isfinite(run[0]) else None] for run in np.split(top, cuts)]


def part_shifted(job, geometry, old, new):
    """What is different about the part under a sketch, "" when nothing is: `old` and `new` are entries of
    places_below, geometry that of the part now. The depth counts from the top of the part, so that matters as
    much as the place."""
    (low, high), (low2, high2) = (((c[:, :2] - 0.5 * c[:, 2:4]).min(0), (c[:, :2] + 0.5 * c[:, 2:4]).max(0))
                                  for c in (np.asarray(entry["contours"], float) for entry in (old, new)))
    carry = 0.5 * (low2 + high2 - low - high)          # (what has moved along with the sketch lies as before)
    words, top, aside = [], new["top"] - old["top"], 0.0
    before, after = (np.asarray(entry["boxes"], float).reshape(-1, 2, 3) for entry in (old, new))
    for (a, b), (c, d) in zip(before, after) if len(before) == len(after) else ():
        if (a[:2] > high).any() or (b[:2] < low).any():
            continue                                   # not under the sketch
        # both sides have gone the same way: moved; else it has become larger or smaller
        ways = np.array([c[:2] - a[:2], d[:2] - b[:2]])
        way = np.where(ways[0] * ways[1] > 0.0, ways[np.abs(ways).argmin(0), [0, 1]], 0.0)
        if np.linalg.norm(way) > MOVED:
            aside = max(aside, float(np.linalg.norm(way - carry)))
    if aside > MOVED:
        words.append(f"{aside:.2f} mm aside")
    if abs(top) > 0.01:
        words.append(f"its top {abs(top):.2f} mm {'higher' if top > 0 else 'lower'}")
    if not words and len(old["contours"]) == len(new["contours"]):     # is it the same surface under the sketch?
        def heights(entry):
            return np.concatenate([np.full(n, -1e6 if z is None else z) for n, z in entry])
        now = heights(_heights(job, geometry, _spots(old["contours"], old["wide"]) + carry))
        apart = np.abs(heights(old["heights"]) - now) > 0.05
        if apart.sum() > 2:
            words.append(f"another surface on {max(1, round(100.0 * float(apart.mean())))} % of the place")
    return ", ".join(words)


def mark_shifted(job, geometry, before):
    """After a change of the part: marks the operations that would cut another place of it now, or deeper or
    less deep, and takes the mark away where the part lies as it was seen last. before: places_below as it
    was. geometry: None when nothing is visible any more (or another side comes on top); what was seen last is
    kept then for the time something is. Returns a text for each operation that got another mark."""
    out, up, after = [], job["setup"]["up"], places_below(job, geometry)
    here = lambda entry: entry["up"] == up
    for op in own_depth_operations(job):
        entries = _confirmed(op, "part", SHIFTED, here)
        known = {_entry_ref(entry) for entry in entries if not entry.get("mark")}
        entries += [entry for (uid, ref), entry in before.items() if uid == op["uid"] and ref not in known]
        was = (op.get("moved") or {}).get(SHIFTED)
        for entry in [entry for entry in entries if not entry.get("mark")]:
            new = after.get((op["uid"], _entry_ref(entry)))
            if new is None:
                continue                               # (nothing to compare with yet)
            entry["text"] = part_shifted(job, geometry, entry, new)
            if not entry["text"] and not entry.get("old") and \
                    all(entry[key] == new[key] for key in ("contours", "boxes", "top", "heights")):
                entries[:] = [other for other in entries if other is not entry]
        _keep_confirmed(op, "part", SHIFTED, entries, here)
        text = (op.get("moved") or {}).get(SHIFTED)
        if text and text != was:
            out.append(f"{op['name']} (part under the sketch: {text})")
    return out


def replace_sketch(job, index, snapshot):
    """A sketch of the job as it is now. Marks the operations whose contours are somewhere else, or of another
    size or shape, than the user has seen them last. Returns a text for each that got another mark."""
    old, job["sketches"][index], out, name = job["sketches"][index], snapshot, [], snapshot["name"]
    mine = lambda entry: entry["name"] == name
    def seen(sketch, loop):
        numbers = paths.loop_numbers(sketch, loop)
        if numbers is None:
            return None
        loops = [{key: sketch["loops"][k][key] for key in ("pts", "area")} for k in numbers]
        return _plain({"source": "sketch", "name": name, "loop": loop, "text": "", "frame": sketch["frame"],
                       "only": None if loop in (None, paths.TEXT) else 0, "loops": loops,
                       "points": (sketch.get("points") or []) if loop is None else []})
    def same(a, b):
        lists = [[entry["frame"], entry["points"], *(loop["pts"] for loop in entry["loops"])] for entry in (a, b)]
        return len(lists[0]) == len(lists[1]) and all(
            len(p) == len(q) and np.allclose(p, q, rtol=0.0, atol=1e-5) for p, q in zip(*lists))
    for op in job["operations"]:
        refs = [ref for ref in op["geometry"] if ref["kind"] == "sketch" and ref["name"] == name]
        if not refs:
            continue
        entries = _confirmed(op, "sketch", _sketch_source(name), mine)
        was = (op.get("moved") or {}).get(_sketch_source(name))
        was_drawn, drawn = _with_lines(op, old), _with_lines(op, snapshot)
        for ref in refs:
            entry = next((e for e in entries if not e.get("mark") and _entry_ref(e) == _entry_ref(ref)), None)
            if entry is None and old.get("damaged"):   # (nobody knows what the user has seen)
                entries.append({"source": "sketch", "text": "", "mark": True, "old": DAMAGED})
                continue
            if entry is None:
                entry = seen(was_drawn, ref["loop"])
                if entry is None:
                    continue                           # (it was gone already)
                entries.append(entry)
            entry["text"], now = sketch_moved(job, entry, drawn, ref), seen(drawn, ref["loop"])
            if not entry["text"] and not entry.get("old") and now is not None and same(entry, now):
                entries.remove(entry)                  # back where it was
        _keep_confirmed(op, "sketch", _sketch_source(name), entries, mine)
        text = (op.get("moved") or {}).get(_sketch_source(name))
        if text and text != was:
            out.append(f"{op['name']} (sketch {name}: {text})" if text.startswith(DAMAGED) else
                       f"{op['name']} (sketch {name} now {text})")
    return out


# ── toolpaths, G-code and checks of a job ─────────────────────────────────────
SEVERITIES = ("error", "warning", "info")


def issue(severity, code, text, op=None, move=None, point=None):
    return {"severity": severity, "code": code, "text": text, "op": op, "move": move, "point": point}


CANCELLED = (paths.Cancelled, gcode.Cancelled)      # (the two modules do not know each other)


def enabled_operations(job):
    return [op for op in job["operations"] if op["enabled"]]


def output_key(job, title=""):
    """Everything the G-code depends on besides the toolpaths."""
    setup, stock = job["setup"], job_stock_box(job)
    return json.dumps(_plain([title, setup["origin"], setup["clearance"], setup["retract"],
                              {key: value for key, value in job["output"].items() if key != "sheet"},
                              job["machine"], job["material"],
                              [(op["uid"], op["name"]) for op in enabled_operations(job)],
                              None if stock is None else [stock[0], stock[1]]]), sort_keys=True)


def make_programs(job, toolpaths, geometry, title=""):
    """The G-code programs of the toolpaths that have moves, [{"title", "tool", "text",
    "toolpaths", "lines"}]."""
    usable = [toolpath for toolpath in toolpaths if toolpath["moves"]]
    if not usable:
        return []
    if job.get("program"):
        return shown_program(job, usable)
    named = dict(job, name=title)
    return gcode.programs(named, usable, geometry, date=datetime.date.today().isoformat())


def estimate_time(job, toolpaths, geometry):
    """(seconds in total, {operation uid: seconds})."""
    usable = [toolpath for toolpath in toolpaths if toolpath["moves"]]
    if not usable:
        return 0.0, {}
    return gcode.run_time(job, usable, geometry)


def calculate(job, results=None, geometry=None, geometry_key=None, stage="paths", title="",
              progress=None, cancelled=None):
    """Work of the worker thread, without Qt. `job` is a snapshot, `results` the toolpaths there
    are ({operation uid: toolpath}): only what is outdated is calculated. stage "paths" makes
    toolpaths, programs and the run time, "check" checks them as well. Returns {"geometry",
    "geometry_key", "toolpaths", "programs", "output_key", "time", "op_times", "issues" (None: not
    checked)}. Raises paths.CamError for a job that cannot be calculated, or Cancelled."""
    results = dict(results or {})
    def tell(percent, text=""):
        if progress is not None:
            progress(int(max(0, min(100, percent))), text)
    def share(low, high, text, full=100.0):
        """progress callback for a part of the work; the callee reports 0 .. full and a text"""
        def inner(done=0, more="", *_rest):
            tell(low + (high - low) * min(1.0, max(0.0, float(done) / full)),
                 more if more and full == 100.0 else text)
        return inner
    operations = enabled_operations(job)
    if job_stock_box(job) is None:
        raise paths.CamError("The job has no visible part: import a part first.")
    if not operations:
        raise paths.CamError(f"The job has no ticked operation: add {', '.join(KIND_TITLES.values())}.")
    key = job_geometry_key(job)
    if geometry is None or geometry_key != key:
        tell(1, "Preparing the part...")
        geometry = part_geometry(job)
    end = 55 if stage == "check" else 88
    toolpaths = []
    for index, op in enumerate(operations):
        if cancelled is not None and cancelled():
            raise paths.Cancelled()
        low, high = 5 + (end - 5) * index / len(operations), 5 + (end - 5) * (index + 1) / len(operations)
        op_key = operation_key(job, op)
        toolpath = results.get(op["uid"])
        if toolpath is None or toolpath.get("key") != op_key:
            text = f"{op['name']} ({index + 1} of {len(operations)})..."
            tell(low, text)
            try:
                toolpath = read_toolpath(job, op, geometry) if op["kind"] == READ_KIND else \
                    paths.generate(job, op, geometry, share(low, high, text, 1.0), cancelled)
            except paths.CamError as ex:
                toolpath = _failed_toolpath(job, op, str(ex))
            except CANCELLED:
                raise
            except Exception as ex:           # one operation must not take the others with it
                cad._trace(f"CAM operation {op['name']}:\n" + traceback.format_exc())
                toolpath = _failed_toolpath(job, op, f"internal error ({type(ex).__name__}: {ex})")
            toolpath["key"] = op_key
            toolpath["setup"] = (job["setup"]["up"], job["setup"]["turn"])     # for the view
        # the name may have changed since: it stands in the G-code but is not worth a calculation
        toolpath["name"] = op["name"]
        results[op["uid"]] = toolpath
        toolpaths.append(toolpath)
    tell(end, "Writing the G-code...")
    programs = make_programs(job, toolpaths, geometry, title)
    total, op_times = estimate_time(job, toolpaths, geometry)
    issues = None
    if stage == "check":
        keys = {op["uid"]: operation_key(job, op) for op in operations}
        names = {op["uid"]: op["name"] + ": " for op in operations}
        issues = []
        say = share(end + 5, 99, "Checking the program...")
        found = check_program(job, toolpaths, geometry, say, cancelled) if job.get("program") else \
            gcode.check(job, toolpaths, geometry, say, cancelled, keys=keys)
        for item in gcode._sorted(found + clamps.check(job, toolpaths, geometry, between=not job.get("program"))):
            item = dict(issue("error", "", ""), **item)
            name = names.get(item["op"])
            if name and item["text"].startswith(name):      # the window puts the name in front itself
                item["text"] = item["text"][len(name):]
            issues.append(item)
    tell(100, "Done")
    return {"geometry": geometry, "geometry_key": key, "toolpaths": results, "programs": programs,
            "output_key": output_key(job, title), "time": total, "op_times": op_times,
            "issues": issues}


def prepare_playback(job, play=None, toolpaths=(), geometry=None, timeline=None, programs=(), compare=False,
                     progress=None, cancelled=None):
    """Work of the worker thread: the stock at any time of the job, `play` if it is there already. toolpaths: those
    of the timeline. compare: also what the comparison with the part needs. {"play", "geometry", "line_maps"}"""
    tell = progress if progress is not None else lambda percent, text: None
    end = 75 if compare else 100
    if play is None:
        if geometry is None:
            tell(0, "Preparing the part...")
            geometry = part_geometry(job)
        play = sim.Playback(job, toolpaths, geometry, timeline, cancelled=cancelled,
                            progress=lambda percent, text: tell(int(percent*end/100), text + "..."))
    if compare:
        play.prepare_comparison(lambda percent, text: tell(end + int(percent*(100 - end)/100), text + "..."), cancelled)
    places = {toolpath["op"]: place for place, toolpath in enumerate(toolpaths)}
    return {"play": play, "geometry": geometry,
            "line_maps": {index: line_pieces(program, timeline, places) for index, program in enumerate(programs)}}


def find_edges(job, geometry=None, progress=None, cancelled=None):
    """Work of a thread of its own: the upper edges of the part for the picture of a chamfer, (n, 2, 3).
    geometry: that of this job when it is there already. {"geometry", "geometry_key", "edges"}"""
    if geometry is None:
        geometry = part_geometry(job)
    edges = geometry.upper_edges()
    return {"geometry": geometry, "geometry_key": job_geometry_key(job),
            "edges": np.concatenate(edges) if edges else np.zeros((0, 2, 3))}


def _failed_toolpath(job, op, text):
    return {"op": op["uid"], "name": op["name"], "kind": op["kind"], "tool": job_tool(job, op["tool"]),
            "speed": 0.0, "coolant": False, "feeds": {}, "start": (0.0, 0.0, 0.0), "moves": [],
            "messages": [("error", "failed", text)], "key": ""}


def collect_issues(job, toolpaths, checked=None):
    """The messages of the toolpaths of the ticked operations and those of the check, without
    repeats, errors first."""
    out, seen = [], set()
    def add(item):
        key = (item["op"], item["text"])
        if key not in seen:
            seen.add(key); out.append(item)
    for op in enabled_operations(job):
        for severity, code, text in (toolpaths.get(op["uid"]) or {}).get("messages", ()):
            add(issue(severity if severity in SEVERITIES else "warning", code, text, op["uid"]))
    for item in checked or ():
        add(item)
    order = {uid: index for index, uid in enumerate(op["uid"] for op in job["operations"])}
    return sorted(out, key=lambda item: (SEVERITIES.index(item["severity"])
                                         if item["severity"] in SEVERITIES else 0,
                                         order.get(item["op"], -1)))


def advice_issues(job):
    """What this window knows by itself: passes too deep for a light router, tool numbers used
    twice, a part cut free before it is finished, stock that stays on top of the part."""
    out, numbers, operations = [], {}, enabled_operations(job)
    if job.get("program"):                         # (it is as it is: check_program says what has to be known)
        return out
    names = [sketch["name"] for sketch in job["sketches"]]
    for name in sorted({name for name in names if names.count(name) > 1}):
        out.append(issue("error", "sketch-name", f"Two different sketches of this job are called '{name}': the "
                         "operations cannot tell them apart. Give the sketches of the project different names, take "
                         "both out of the operations and choose them again."))
    part, stock = job_part_box(job), job_stock_box(job)
    if part is not None and operations:
        faces = [op["depth"] for op in operations if op["kind"] == "face"]
        rest = min([stock[1][2] - part[1][2]] + [0.0 if depth is None else max(
            0.0, stock[1][2] - depth - part[1][2]) for depth in faces])
        if rest > 0.005:
            face = "" if job["machine"]["kind"] == "laser" else "let the Face operation go down to the part, or " \
                if faces else "add a Face operation, or "
            out.append(issue("warning", "thick", f"{rest:.4g} mm of stock stays on top of the part, it gets thicker "
                             f"than drawn: {face}set Above Z+ under Stock to 0 when your material is as thick as the part."))
    for index, op in enumerate(operations):
        tool = job_tool(job, op["tool"])
        rest = len(operations) - index - 1
        # (that a cut without tabs sets the part free is told by the operation itself)
        if rest and op["kind"] == "profile" and op["side"] == "outside" and op["bottom"] == "auto" and \
                not op["tabs"]["count"] and all(ref["kind"] == "outline" for ref in op["geometry"]):
            out.append(issue("warning", "loose", f"The part is cut out before {rest} other operation(s): move this "
                             "one to the end, or add holding tabs.", op["uid"]))
        if tool is None:
            continue
        other = numbers.setdefault(tool["number"], tool)
        if other["uid"] != tool["uid"]:
            out.append(issue("warning", "tool-number", f"'{other['name']}' and '{tool['name']}' both have "
                             f"the number T{tool['number']}: do not mix them up.", op["uid"]))
        if op["kind"] in (*LASER_KINDS, "thread"):
            continue
        advice = advised_stepdown(tool, job["material"]) if op["kind"] != "drill" else 0.0
        step = op["stepdown"] or paths.automatic_stepdown(tool)
        step = min(step, tool["flute_length"] or step)        # (the calculation says that it uses no more)
        if op["kind"] == "engrave":                # (it does not go deeper than that at all)
            step = min(step, op["depth"] if op["mode"] == "line" else op["max_depth"] or step)
        if advice and step > 1.25 * advice:
            out.append(issue("warning", "stepdown", f"{step:g} mm per pass is deep for {job['material']} "
                             f"on a light router; about {advice:g} mm is usual for this tool.", op["uid"]))
    return out


# ── G-code of another program ─────────────────────────────────────────────────
MOST_PROGRAM = 50 << 20                    # bytes of a file that is read
AUTO_CHECK_MOVES = 60000                   # a file with more moves is not checked at once (about 15 seconds)


def read_program(job):
    """The program of the job as importer.Imported. Raises importer.Unreadable (a ValueError)."""
    return importer.cached(job["program"]["text"], job["program"]["inches"])


def _guessed_tool(number, drilling, size, tools):
    """A tool for a run of the file: one of the diameter a comment of the file names, else a usual one"""
    kind = "drill" if drilling else "flat"
    known = [tool for tool in tools if tool["kind"] == kind]
    if size is not None:
        same = next((tool for tool in known if abs(tool["diameter"] - size) < 0.005), None)
        if same is not None:
            return copy.deepcopy(same)
        return tool_settings({"kind": kind, "diameter": round(size, 3), "number": number or 1})
    if known:
        return copy.deepcopy(min(known, key=lambda tool: abs(tool["diameter"] - (3.0 if drilling else 6.0))))
    return tool_settings({"kind": kind, "diameter": 3.0 if drilling else 6.0, "number": number or 1})


def _tools_named(text, tools):
    """The tools the comments at the beginning of a file of SimpleCAD name, as far as they are known here"""
    known = {}
    for tool in tools:
        known.setdefault(gcode._comment(gcode._heading(gcode._tool_text(tool))), tool)
    return [known[line.strip()] for line in text[:20000].splitlines()[:200] if line.strip() in known]


def program_job(name, text, inches=None, path="", tools=()):
    """A job that shows the G-code of another program. The work zero of the file is the zero of the setup coordinates as long
    as there is no part; the stock is a box around the cuts. tools: those to choose from. Raises importer.Unreadable."""
    job = job_new()
    job["program"] = {"name": name, "path": path, "text": text, "inches": inches, "box": None, "guessed": True}
    program = read_program(job)
    sizes, chosen, seen, runs = importer.tool_sizes(text, program.inches), {}, {}, importer.runs(program)
    named = _tools_named(text, tools)              # SimpleCAD writes its tools in their order into the first lines
    if len(named) == len(runs) == len({run["number"] for run in runs}):
        for run, tool in zip(runs, named):
            sizes[run["number"]], chosen[run["number"]] = tool["diameter"], copy.deepcopy(tool)
            if job_tool(job, tool["uid"]) is None:
                job["tools"].append(chosen[run["number"]])
    elif len(sizes) == len(runs) and all(run["number"] is None or run["number"] < 0 for run in runs):
        sizes = {run["number"]: size for run, size in zip(runs, sizes.values())}     # (named in a comment, never put in)
    for index, run in enumerate(runs):
        number = run["number"]
        if number not in chosen:
            chosen[number] = _guessed_tool(number, run["drilling"], sizes.get(number), tools)
            if job_tool(job, chosen[number]["uid"]) is None:
                job["tools"].append(chosen[number])
        seen[number] = seen.get(number, 0) + 1
        title = f"Tool {number} of the file" if number is not None and number >= 0 else "Program" if not program.stops else \
            "Program up to the first stop" if number is None else f"After the stop in line {program.stops[number]}"
        job["operations"].append(operation_from_data({
            "kind": READ_KIND, "name": title + (f" ({seen[number]})" if seen[number] > 1 else ""), "run": index,
            "number": number, "tool": chosen[number]["uid"], "guessed": number not in sizes}))
    guess_stock(job)
    return job


def guess_stock(job):
    """The box around the cuts, and rapid ways between the tools at the height the file itself uses"""
    radii = {op["number"]: job_tool(job, op["tool"])["diameter"] / 2 for op in job["operations"] if job_tool(job, op["tool"])}
    low, high = importer.stock_guess(read_program(job), radii)
    job["program"]["box"] = [[math.floor(v * 100 + 0.01) / 100 for v in low], [math.ceil(v * 100 - 0.01) / 100 for v in high]]
    fit_clearance(job)


def fit_clearance(job):
    """The way between two tools is shown at the greatest height of the file. Without a part the zero is that of the file."""
    if own_stock(job):
        job["setup"]["origin"].update(x="point", y="point", z="point", point=[0.0, 0.0, 0.0])
        job["setup"].update(up="+Z", turn=0)
    box = job_stock_box(job)
    if job.get("program") and box is not None:
        top = read_program(job).bounds()[1][2] + gcode.stock_origin(job, *box)[2] - box[1][2]
        job["setup"]["clearance"] = round(min(max(float(top), 0.5), 1000.0), 3)


def operation_key(job, op):
    if op["kind"] != READ_KIND:
        return paths.operation_key(job, op)
    program, tool = job["program"], job_tool(job, op["tool"]) or {}
    zero = gcode.stock_origin(job, *job_stock_box(job))
    return hashlib.sha1(json.dumps(_plain([
        hashlib.sha1(program["text"].encode("utf-8", "replace")).hexdigest(), program["inches"], op["run"],
        {key: value for key, value in tool.items() if key != "data"}, [round(float(v), 6) for v in zero],
        job_geometry_key(job)]), sort_keys=True).encode()).hexdigest()


def read_toolpath(job, op, geometry):
    """The toolpath of a run of the file"""
    program, tool = read_program(job), job_tool(job, op["tool"])
    if tool is None:
        raise paths.CamError("Choose the tool this part of the file was made for.")
    out = importer.toolpath(program, importer.runs(program)[op["run"]],
                            gcode.stock_origin(job, geometry.stock_low, geometry.stock_high))
    out.update(op=op["uid"], name=op["name"], kind=READ_KIND, tool=copy.deepcopy(tool), coolant=False, messages=[])
    return out


def shown_program(job, toolpaths):
    """What stands in the G-code tab: the file as it is, in the form of gcode.programs"""
    marks = [None] * read_program(job).lines
    for index, toolpath in enumerate(toolpaths):
        for line, move in toolpath["marks"].items():
            marks[line - 1] = (index, move)
    return [{"title": job["program"]["name"], "tool": None, "text": job["program"]["text"], "toolpaths": list(toolpaths),
             "lines": marks, "surface": 0.0, "faced": False, "stops": [], "read": True}]


def check_program(job, toolpaths, geometry, progress=None, cancelled=None):
    """gcode.check for a file of another program: what it does to the stock, the part and the machine. How it is written is
    not judged: it may be meant for another controller."""
    program, machine, out = read_program(job), job["machine"], []
    shown = {op["run"] for op in enabled_operations(job)}
    runs = importer.runs(program)
    place = {line: (path["op"], move) for path in toolpaths for line, move in path.get("marks", {}).items()}
    for severity, code, line, text in program.notes:
        if code == "units":                        # (the size tells which of the two it is)
            low, high = program.bounds(True) or program.bounds()
            text += (" It is read as " + ("inches" if program.inches else "mm") + ": what it cuts is " +
                     f"{high[0] - low[0]:.1f} × {high[1] - low[1]:.1f} mm large and reaches down to Z {low[2]:.2f}. If that is wrong, choose the other "
                     "unit on the page of the file.")
        op, move = place.get(line, (None, None))
        out.append(issue(severity, code, text if line is None else f"Line {line} {text}", op, move))
    if program.moves and not any(abs(move[2][2] - move[1][2]) > 1e-6 for move in program.moves):
        out.append(issue("warning", "laser", "The file never moves in Z: it is probably for a laser. It is shown as if a tool milled at "
                         "this height, so what the check says about the material, the spindle and the clamps does not count."))
    if program.inches and program.named:
        out.append(issue("info", "inches", "The file is in inches. All that is shown here is converted to mm; the file itself is not "
                         "changed."))
    for op in enabled_operations(job):
        tool = job_tool(job, op["tool"])
        if op["guessed"] and tool is not None:     # (without one its toolpath says so)
            out.append(issue("warning", "guessed", f"The file does not say how large its tool is. Shown is {tool_label(tool)}: choose "
                             "the one you use.", op["uid"]))
    if own_stock(job) and job["program"]["guessed"]:
        top = job["program"]["box"][1][2]
        out.append(issue("warning", "stock", "The size of the stock does not stand in the file. Shown is a box around the cuts" + (
            f", from the table at zero up to the highest cut at Z {top:.2f}; the real one is higher" if top > 0.5 else "") +
            ": enter the real one under Stock."))
    box = program.bounds(True)
    if box is not None:
        zero = gcode.stock_origin(job, geometry.stock_low, geometry.stock_high)
        low, high = (np.asarray(corner) + zero for corner in box)
        if (low > geometry.stock_high - 0.001).any() or (high < geometry.stock_low + 0.001).any():
            out.append(issue("warning", "beside", "Nothing is cut: the ways of the file lie beside or above the stock. " + (
                "Check the size of the stock." if own_stock(job) else "Set the work origin to the place where the file has its "
                "zero point.")))
    written = importer.Imported()
    written.moves = [move for index, run in enumerate(runs) if index in shown
                     for move in program.moves[run["first"]:run["last"]]]
    usable = [path for path in toolpaths if path["moves"]]
    for path in usable:
        out += gcode._limits(path, machine, path["name"], float(geometry.stock_low[2]))
    out += gcode._travel(machine, [written])
    out += gcode.simulate(job, usable, geometry, None, progress and (lambda percent, text: progress(percent, text)),
                          cancelled).problems
    return out


# ── the moves as lines for the 3-D view ───────────────────────────────────────
CODE_RAPID, CODE_CUT, CODE_RAMP, CODE_LEAD = 0, 1, 2, 3        # the codes of paths.move_points


def build_timeline(toolpaths, clearance, chord=0.02):
    """All moves of the program as line pieces in the order of cutting, with the rapid moves
    between the operations (up to `clearance`, across, down). {"points" (n + 1, 3), "codes" (n,),
    "ops" (n,) index of the toolpath, "moves" (n,) index of the move in it (-1: between
    operations)}."""
    points, codes, ops, moves, before = [], [], [], [], None
    def rapid(target, op):
        points.append([target]); codes.append([CODE_RAPID]); ops.append([op]); moves.append([-1])
    position = None
    for index, toolpath in enumerate(toolpaths):
        if not toolpath["moves"]:
            continue
        start = tuple(float(v) for v in toolpath["start"])
        above = (start[0], start[1], max(clearance, start[2]))
        beam = laser.is_laser(toolpath)
        if beam and (before is None or laser.is_laser(before)):    # (it does not go up on its way)
            if position is None:
                points.append([start])
            elif start != position:
                rapid(start, index)
            above = position = start
        elif position is None:
            points.append([above])
        else:
            for target in ((position[0], position[1], max(clearance, position[2])), above):
                if target != position:
                    rapid(target, index); position = target
        if start != above:
            rapid(start, index)
        line, kinds, owners = paths.move_points(toolpath, chord)
        points.append(line[1:]); codes.append(kinds); moves.append(owners)
        ops.append(np.full(len(kinds), index))
        position, before = tuple(line[-1].tolist()), toolpath
    if position is not None and position[2] < clearance and not laser.is_laser(before):
        rapid((position[0], position[1], clearance), int(ops[-1][-1]))
    join = lambda parts, kind: np.concatenate(parts).astype(kind) if parts else np.zeros(0, kind)
    return {"points": np.concatenate(points).astype(float) if points else np.zeros((0, 3)),
            "codes": join(codes, np.int8), "ops": join(ops, np.int32), "moves": join(moves, np.int32)}


def line_pieces(program, timeline, places):
    """{line number (from 1): timeline piece that ends the move of this line} of one program;
    `places`: operation uid -> number of its toolpath in the timeline. The post tells for every
    line which move it belongs to; the way to an operation (up, across, down) has the mark of its
    first move. Lines without a move of their own, as M3, have the piece before them, -1: none."""
    first, last = {}, {}
    for piece, key in enumerate(zip(timeline["ops"].tolist(), timeline["moves"].tolist())):
        first.setdefault(key, piece)
        last[key] = piece
    if program.get("read"):                        # a file of another program: every line has its own moves
        out, before = {}, None
        for number, mark in enumerate(program["lines"], 1):
            piece = None if mark is None else last.get((places.get(program["toolpaths"][mark[0]]["op"]), mark[1]))
            before = before if piece is None else piece
            if before is not None:
                out[number] = before
        return out
    points, moves = timeline["points"], timeline["moves"]
    def upright(piece):                            # up or down, not across
        return bool((np.abs(points[piece, :2] - points[piece + 1, :2]) < 1e-9).all())
    marks, texts = program.get("lines") or (), program.get("text", "").split("\n")
    out, ways, end = {}, {}, None                  # ways: the lines before the first move of an operation is done
    for number, mark in enumerate(marks, 1):
        if mark is None:                           # the way up at the end; the one at the start has no piece
            if end is not None and texts[number - 1].startswith("G0") and end + 1 < len(moves) and \
                    moves[end + 1] < 0 and upright(end + 1):
                out[number] = end + 1
        elif 0 <= mark[0] < len(program["toolpaths"]):
            place = places.get(program["toolpaths"][mark[0]]["op"])
            piece = last.get((place, mark[1]))
            if piece is None:
                continue
            out[number] = end = piece
            if mark[1] == 0:
                ways.setdefault((mark[0], place), []).append(number)
    for (index, place), numbers in ways.items():
        ahead = first[(place, 0)]                  # the pieces of the way, in their order
        begin = ahead
        while begin > 0 and moves[begin - 1] < 0:
            begin -= 1
        if index == 0 and ahead - begin > 1 and upright(begin):    # up: that was the program before
            begin += 1
        lines = [texts[number - 1] for number in numbers]
        rapid = [k for k, text in enumerate(lines) if text.startswith("G0")]
        own = {k for k, text in enumerate(lines) if text[:2] in ("G1", "G2", "G3")}
        if rapid and program["toolpaths"][index]["moves"][0][0] == "rapid":
            own.add(rapid.pop())
        paused = max((k for k, text in enumerate(lines) if text == "M0"), default=-1)
        for k, (number, text) in enumerate(zip(numbers, lines)):
            if k in own:
                continue
            if k in rapid and begin < ahead:
                across = "X" in text or "Y" in text
                if across and k > paused:          # (before the pause: to the place of the tool change)
                    begin = next((piece + 1 for piece in range(begin, ahead) if not upright(piece)), begin)
                elif not across and upright(begin):
                    begin += 1
            out[number] = begin - 1
    return out


# ── export ────────────────────────────────────────────────────────────────────
def program_file_names(path, programs):
    """One file name per program: the chosen one, or name_1_T3.nc, name_2_T5.nc … for several."""
    stem, extension = os.path.splitext(path)
    if extension.lower() not in (".nc", ".gcode", ".ngc", ".tap", ".cnc"):
        stem, extension = path, ".nc"
    if len(programs) == 1:
        return [stem + extension]
    return [f"{stem}_{index}_{'laser_' if program.get('laser') else ''}T{program['tool']['number']}{extension}"
            for index, program in enumerate(programs, 1)]


def write_programs(files, texts, written=None):
    """Write the programs of a job as plain ASCII and read them back: a half written file on a full
    or pulled out stick must not go to the machine. No file gets its name before all are written,
    so that new and old programs of a job do not stand side by side. Raises OSError / ValueError;
    `written` then holds the files that have their new content all the same."""
    written = [] if written is None else written
    data = [text.encode("ascii") for text in texts]
    temporary = [path + ".tmp" for path in files]
    try:
        for path, content in zip(temporary, data):
            with open(path, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            with open(path, "rb") as stream:
                if stream.read() != content:
                    raise OSError("the file does not read back as it was written")
        for source, path in zip(temporary, files):
            os.replace(source, path)
            written.append(path)
    except OSError:
        for path in temporary:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        raise


def format_time(seconds, of=None):
    """"3:12 min"; of: with the time of the whole, "3:12 / 22:22 min"."""
    seconds = int(round(max(0.0, seconds)))
    hours, rest = divmod(seconds, 3600)
    if of is not None:
        whole = format_time(of)
        return (f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if whole.endswith("h") else
                f"{seconds // 60}:{seconds % 60:02d}") + " / " + whole
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d} h" if hours else f"{rest // 60}:{rest % 60:02d} min"


# ── background worker ─────────────────────────────────────────────────────────
class CamWorker(QThread):
    """Runs calculate(), or prepare_playback(), on a snapshot of the job; the window is locked meanwhile. With
    find_edges() it is not."""
    progressed = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)            # "" = cancelled

    def __init__(self, state, options, parent=None, work=calculate):
        super().__init__(parent)
        self.state, self.options, self.work = state, options, work
        self._cancel, self._last_emit = False, 0.0

    def cancel(self):
        self._cancel = True

    def _progress(self, percent, text):
        now = time.perf_counter()
        if now - self._last_emit > 0.05 or percent >= 100:
            self._last_emit = now
            self.progressed.emit(percent, text)

    def run(self):
        try:
            result = self.work(self.state, progress=self._progress, cancelled=lambda: self._cancel,
                               **self.options)
        except Exception as ex:          # report, never crash the application
            if self._cancel or isinstance(ex, CANCELLED):
                self.failed.emit("")
            elif isinstance(ex, paths.CamError):
                self.failed.emit(str(ex))
            else:
                cad._trace("CAM error:\n" + traceback.format_exc())
                self.failed.emit(f"{type(ex).__name__}: {ex}")
        else:
            self.succeeded.emit(result)


# ── 3-D view ──────────────────────────────────────────────────────────────────
class CamView3D(cad.AssemblyView3D):
    """The part in setup coordinates with the stock, the work origin, picked geometry, the
    toolpaths and the tool at the chosen move; or instead of the part the stock as it is then."""
    scenePicked = pyqtSignal(object)     # {"entry", "face", "point", "origin", "direction"}
    itemPicked = pyqtSignal(object)      # measure item (corner / edge / surface)
    escapePressed = pyqtSignal()

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.rot_z = -45.0               # (_VIEWS)
        self.pick_mode = None            # None | "faces" | "items" (corners, edges, centres)
        self.face_overlays = []          # [(entry, face index, rgb)]
        self.stock = None                # (low xyz, high xyz)
        self.clamps = []                 # [(corners seen from above, (low z, high z), rgb)]
        self.work_origin = None          # point
        self.labels = []                 # [(point, text, rgb)]
        self.path_shown = None           # number of timeline pieces drawn (None = all)
        self.path_end = None             # (point, point, rgb) of the piece the tool is in
        self.cut_stock = None            # sim.Surface while the stock being cut is shown
        self.hide_part = self.hide_paths = True      # meanwhile
        self._cut_vbo, self._cut_room = None, 0
        self.tool_marker = None          # (tip point, tool)
        self.tool_inside = False         # it cuts into the solid part: seen through it
        self.issue_point = None
        self._layers = {}
        self._face_hover = None

    # -- lines: one buffer (xyz rgb float32) of GL_LINES pairs per layer --
    def set_lines(self, name, segments=None, colors=None, dashed=False, width=1.6, order=None,
                  on_top=False, inside=False):
        """segments (n, 2, 3), colors (n, 3) or one rgb; None removes the layer. `order`: index of
        each piece in the timeline, ascending, so path_shown can cut the layer off there. inside:
        only what the part hides is drawn, through it. No GL call here: the upload happens in the next
        paint, where the context is current."""
        old = self._layers.pop(name, None)
        if old is not None and old["vbo"] is not None:
            self._pending_buffer_deletes.append(old["vbo"])     # freed by paintGL
        if segments is not None and len(segments):
            P = np.asarray(segments, np.float32).reshape(-1, 3)
            C = np.empty_like(P)
            C[:] = np.repeat(np.asarray(colors, np.float32).reshape(-1, 3), 2, axis=0) \
                if np.ndim(colors) == 2 else np.asarray(colors, np.float32)
            self._layers[name] = {"data": np.ascontiguousarray(np.hstack([P, C])), "vbo": None,
                                  "count": len(P), "dashed": dashed, "width": width, "on_top": on_top, "inside": inside,
                                  "order": None if order is None else np.asarray(order),
                                  "box": (P.min(0), P.max(0))}
        self.update()

    def _draw_layer(self, layer):
        if layer["vbo"] is None:
            layer["vbo"] = int(gl.glGenBuffers(1))
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, layer["vbo"])
            gl.glBufferData(gl.GL_ARRAY_BUFFER, layer["data"].nbytes, layer["data"], gl.GL_STATIC_DRAW)
            layer["data"] = None
        count = layer["count"]
        if self.path_shown is not None and layer["order"] is not None:
            count = 2 * int(np.searchsorted(layer["order"], self.path_shown))
        if count <= 0:
            return
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, layer["vbo"])
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY); gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glVertexPointer(3, gl.GL_FLOAT, 24, ctypes.c_void_p(0))
        gl.glColorPointer(3, gl.GL_FLOAT, 24, ctypes.c_void_p(12))
        if layer["dashed"]:
            gl.glEnable(gl.GL_LINE_STIPPLE); gl.glLineStipple(2, 0x0F0F)
        if layer["on_top"]:
            gl.glDisable(gl.GL_DEPTH_TEST)
        if layer["inside"]:
            gl.glDepthFunc(gl.GL_GREATER); gl.glDepthMask(gl.GL_FALSE)
            gl.glDisableClientState(gl.GL_COLOR_ARRAY)      # a dark rim: seen on a part of any colour
            gl.glColor3f(0.07, 0.08, 0.09); gl.glLineWidth(layer["width"] + 2.0)
            gl.glDrawArrays(gl.GL_LINES, 0, count)
            gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glLineWidth(layer["width"])
        gl.glDrawArrays(gl.GL_LINES, 0, count)
        gl.glEnable(gl.GL_DEPTH_TEST)
        if layer["inside"]:
            gl.glDepthFunc(gl.GL_LESS); gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_LINE_STIPPLE)
        gl.glDisableClientState(gl.GL_COLOR_ARRAY); gl.glDisableClientState(gl.GL_VERTEX_ARRAY)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    # -- the stock while it is cut: one buffer of quads, light and colour in the corners --
    def set_cut_stock(self, surface):
        """sim.Surface, or None: it is not shown and its buffer is freed (by paintGL)."""
        if surface is not self.cut_stock and self._cut_vbo is not None:
            self._pending_buffer_deletes.append(self._cut_vbo)
            self._cut_vbo = None
        self.cut_stock = surface
        self.update()

    def part_hidden(self):
        return self.cut_stock is not None and self.hide_part

    def _draw_cut_stock(self):
        surface, target = self.cut_stock, gl.GL_ARRAY_BUFFER
        new, data = surface.changes(), surface.data
        size = data[:1].nbytes
        if self._cut_vbo is None:
            self._cut_vbo, new = int(gl.glGenBuffers(1)), None
        gl.glBindBuffer(target, self._cut_vbo)
        if new is None or self._cut_room != len(data):
            gl.glBufferData(target, data.nbytes, data.view(np.uint8), gl.GL_DYNAMIC_DRAW)
            self._cut_room = len(data)
        else:
            for first, end in new:                 # only the tiles that have changed
                gl.glBufferSubData(target, first * size, (end - first) * size, data[first:end].view(np.uint8))
        gl.glPushAttrib(gl.GL_ENABLE_BIT | gl.GL_CURRENT_BIT | gl.GL_POLYGON_BIT)
        gl.glDisable(gl.GL_LIGHTING); gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_CULL_FACE)               # the back of a wall would show as dots along its edge
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL); gl.glPolygonOffset(1.0, 1.0)      # (faces of the part win)
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY); gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glVertexPointer(3, gl.GL_FLOAT, sim.VERTEX.itemsize, ctypes.c_void_p(0))
        gl.glColorPointer(4, gl.GL_UNSIGNED_BYTE, sim.VERTEX.itemsize, ctypes.c_void_p(12))
        gl.glDrawArrays(gl.GL_QUADS, 0, 4 * surface.size)
        gl.glDisableClientState(gl.GL_COLOR_ARRAY); gl.glDisableClientState(gl.GL_VERTEX_ARRAY)
        gl.glPopAttrib()
        gl.glBindBuffer(target, 0)

    # -- drawing: after the solids, before the highlight of the point picker --
    def _draw_solids(self):
        if not self.part_hidden():
            super()._draw_solids()
        try:
            if self.cut_stock is not None:
                self._draw_cut_stock()
            self._draw_cam()
        except Exception as ex:                    # never break the view
            cad._dbg(f"CAM overlay failed: {ex}")
            if os.environ.get("CAM_DEBUG"):
                raise

    def _draw_cam(self):
        gl.glPushAttrib(gl.GL_ENABLE_BIT | gl.GL_CURRENT_BIT | gl.GL_LINE_BIT | gl.GL_POINT_BIT |
                        gl.GL_COLOR_BUFFER_BIT | gl.GL_POLYGON_BIT | gl.GL_DEPTH_BUFFER_BIT |
                        gl.GL_TRANSFORM_BIT)
        try:
            gl.glDisable(gl.GL_LIGHTING); gl.glDisable(gl.GL_CULL_FACE)
            gl.glEnable(gl.GL_BLEND); gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            if not self.part_hidden():
                self._draw_faces()
            # pulled 0.05 % towards the eye: same pixels, wins over a face at the same height
            gl.glMatrixMode(gl.GL_MODELVIEW); gl.glPushMatrix()
            world = gl.glGetDoublev(gl.GL_MODELVIEW_MATRIX)
            gl.glLoadIdentity(); gl.glScaled(0.9995, 0.9995, 0.9995); gl.glMultMatrixd(world)
            gl.glDisable(gl.GL_LINE_SMOOTH)        # smooth short lines show a gap at every joint
            try:
                # (what lies in the part first: the lines in front of it cover it)
                for name, layer in sorted(self._layers.items(), key=lambda item: not item[1]["inside"]):
                    if self.cut_stock is None or not (self.part_hidden() if name == "picked" else
                                                      self.hide_paths or layer["inside"]):
                        self._draw_layer(layer)
                if self.path_end is not None and not (self.cut_stock is not None and self.hide_paths):
                    start, end, color = self.path_end
                    gl.glColor3f(*color); gl.glLineWidth(2.0)
                    gl.glBegin(gl.GL_LINES); gl.glVertex3f(*start); gl.glVertex3f(*end); gl.glEnd()
            finally:
                gl.glPopMatrix()                   # an exception must not leave the stack unbalanced
            gl.glEnable(gl.GL_LINE_SMOOTH)
            for corners, heights, color in self.clamps:
                self._draw_clamp(corners, *heights, color)
            if self.tool_marker is not None:
                if self.tool_inside:
                    gl.glDepthFunc(gl.GL_GREATER); gl.glDepthMask(gl.GL_FALSE)
                    self._draw_tool(*self.tool_marker, 0.35)
                    gl.glDepthFunc(gl.GL_LESS); gl.glDepthMask(gl.GL_TRUE)
                self._draw_tool(*self.tool_marker)
            if self.stock is not None:
                # translucent: last of the depth-tested things; only its edges around the stock being cut
                self._draw_stock(*self.stock, self.cut_stock is None)
            gl.glDisable(gl.GL_DEPTH_TEST)         # from here always on top
            if self.work_origin is not None:
                self._draw_work_origin(np.asarray(self.work_origin, float))
            if self.issue_point is not None:
                self._draw_issue_point(np.asarray(self.issue_point, float))
            font = QFont("Arial", 9, QFont.Bold)
            for point, text, color in self.labels:
                gl.glColor3f(*color)
                self.renderText(float(point[0]), float(point[1]), float(point[2]), text, font)
        finally:
            gl.glPopAttrib()

    def _draw_faces(self):
        items = [(entry, face, color, False) for entry, face, color in self.face_overlays]
        if self._face_hover is not None:
            items.append((*self._face_hover, (0.55, 1.0, 0.55), True))
        gl.glDepthMask(gl.GL_FALSE)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL); gl.glPolygonOffset(-2.0, -2.0)
        for entry, face, color, strong in items:
            if not cad.entry_visible(entry) or "solid" not in entry or \
                    not 0 <= face < len(entry.get("faces", ())):
                continue
            gl.glColor4f(*color, 0.45 if strong else 0.6); self._draw_face_triangles(entry, face)
            gl.glColor4f(*color, 1.0); gl.glLineWidth(3.0 if strong else 2.2)
            self._draw_face_outline(entry, face)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_stock(self, low, high, sides=True):
        x0, y0, z0 = (float(v) for v in low); x1, y1, z1 = (float(v) for v in high)
        P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        gl.glDepthMask(gl.GL_FALSE)                # neither hides nor is hidden by its own sides
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL); gl.glPolygonOffset(1.0, 1.0)  # part faces win
        gl.glColor4f(0.95, 0.75, 0.35, 0.10)
        gl.glBegin(gl.GL_QUADS)
        for quad in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)) * sides:
            for i in quad:
                gl.glVertex3f(*P[i])
        gl.glEnd()
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glColor4f(0.95, 0.75, 0.35, 0.8); gl.glLineWidth(1.3)
        gl.glBegin(gl.GL_LINES)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5),
                     (2, 6), (3, 7)):
            gl.glVertex3f(*P[a]); gl.glVertex3f(*P[b])
        gl.glEnd()
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_clamp(self, corners, low, high, color):
        ring, light = [*corners, corners[0]], np.array((0.45, -0.75))
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL); gl.glPolygonOffset(1.0, 1.0)
        gl.glEnable(gl.GL_CULL_FACE); gl.glCullFace(gl.GL_BACK)          # (else its back shines through)
        gl.glColor4f(*color, 0.72)
        gl.glBegin(gl.GL_POLYGON)
        for x, y in corners:
            gl.glVertex3f(x, y, high)
        gl.glEnd()
        gl.glBegin(gl.GL_QUADS)
        for a, b in zip(ring, ring[1:]):
            normal = np.array((b[1] - a[1], a[0] - b[0])) / max(math.hypot(*(np.asarray(b) - a)), 1e-9)
            gl.glColor4f(*(value * (0.62 + 0.22 * float(normal @ light)) for value in color), 0.72)
            for x, y, z in ((*a, low), (*b, low), (*b, high), (*a, high)):
                gl.glVertex3f(x, y, z)
        gl.glEnd()
        gl.glDisable(gl.GL_CULL_FACE); gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glColor4f(*(0.45 * value for value in color), 1.0); gl.glLineWidth(1.5)
        for z in (low, high):
            gl.glBegin(gl.GL_LINE_LOOP)
            for x, y in corners:
                gl.glVertex3f(x, y, z)
            gl.glEnd()
        if len(corners) < 9:                       # (a round one has no edges upwards)
            gl.glBegin(gl.GL_LINES)
            for x, y in corners:
                gl.glVertex3f(x, y, low); gl.glVertex3f(x, y, high)
            gl.glEnd()

    def _draw_work_origin(self, origin):
        pixel = self._gizmo_pixel(origin)          # mm of one screen pixel there: constant size
        for axis, name in enumerate("xyz"):
            direction = np.eye(3)[axis]; tip = origin + 44.0 * pixel * direction
            for width, radius, color in ((6.0, 7.0, (0.07, 0.08, 0.09)),
                                         (3.0, 5.0, cad.AXIS_HANDLE_COLORS["axis_" + name][:3])):
                gl.glColor3f(*color); gl.glLineWidth(width)
                gl.glBegin(gl.GL_LINES); gl.glVertex3f(*origin); gl.glVertex3f(*tip); gl.glEnd()
                self._draw_cone(tip, direction, 12.0 * pixel, radius * pixel)

    def _draw_issue_point(self, point):
        pixel = self._gizmo_pixel(point)
        for width, color in ((6.0, (0.07, 0.08, 0.09)), (3.0, (1.0, 0.35, 0.35))):
            gl.glColor3f(*color); gl.glLineWidth(width)
            gl.glBegin(gl.GL_LINES)
            for axis in np.eye(3):
                gl.glVertex3f(*(point - 14.0 * pixel * axis)); gl.glVertex3f(*(point + 14.0 * pixel * axis))
            gl.glEnd()

    def _draw_laser(self, tip, on, alpha):
        """The head of a laser above the material and its beam while it burns; the head is no measure of the real one."""
        x, y, z = (float(value) for value in tip)
        rings = [(8.0, 0.0, (0.55, 0.60, 0.68)), (8.0, 1.5, (0.55, 0.60, 0.68)), (12.0, 4.0, (0.55, 0.60, 0.68)),
                 (26.0, 4.0, (0.55, 0.60, 0.68)), (26.0, 0.0, (0.55, 0.60, 0.68))]
        parts = [([(0.0, 0.2, (0.55, 0.70, 1.0)), (8.0, 1.0, (0.35, 0.50, 1.0))], min(alpha + 0.15, 1.0))] if on else []
        parts.append((rings, 0.4 * alpha))         # (what it has just burnt lies behind it)
        angles = np.linspace(0.0, 2.0 * math.pi, 33)
        for rings, strength in parts:
            for (z0, r0, _), (z1, r1, color) in zip(rings, rings[1:]):
                gl.glBegin(gl.GL_QUAD_STRIP)
                for angle in angles:
                    c, s = math.cos(angle), math.sin(angle)
                    shade = 0.62 + 0.38 * max(0.0, 0.8 * c - 0.6 * s)
                    gl.glColor4f(*(value * shade for value in color), strength)
                    gl.glVertex3f(x + r0 * c, y + r0 * s, z + z0)
                    gl.glVertex3f(x + r1 * c, y + r1 * s, z + z1)
                gl.glEnd()

    def _draw_tool(self, tip, tool, alpha=0.78):
        """The tool at the chosen move: cutting part, shank above it, tip cone of a drill."""
        if tool["kind"] == "laser":
            self._draw_laser(tip, tool.get("on", True), alpha)
            return
        radius, low = 0.5 * tool["diameter"], float(tip[2])
        cone = tip_radius = 0.0
        if tool["kind"] == "vbit":
            cone, tip_radius = paths.cone_height(tool), 0.5 * tool["tip_width"]
        elif tool["kind"] == "drill" and tool["tip_angle"] < 179.0:
            cone = radius / math.tan(math.radians(0.5 * tool["tip_angle"]))
        flute = max(low + tool["flute_length"], low + cone)
        rings = [(low, tip_radius), (low + cone, radius), (flute, radius)]
        if tool["length"] > tool["flute_length"]:
            rings.append((low + tool["length"], radius))
        cutting = 2
        if tool["kind"] == "thread":
            rings, cutting = thread_rings(tool, low)
        angles = np.linspace(0.0, 2.0 * math.pi, 33)
        circle = np.c_[np.cos(angles), np.sin(angles)]
        for index, ((z0, r0), (z1, r1)) in enumerate(zip(rings, rings[1:])):
            base = np.array((0.62, 0.68, 0.75) if index >= cutting else (1.0, 0.82, 0.35))
            gl.glBegin(gl.GL_QUAD_STRIP)
            for (c, s) in circle:
                shade = 0.62 + 0.38 * max(0.0, 0.8 * c - 0.6 * s)
                gl.glColor4f(*(base * shade), alpha)
                gl.glVertex3f(tip[0] + r0 * c, tip[1] + r0 * s, z0)
                gl.glVertex3f(tip[0] + r1 * c, tip[1] + r1 * s, z1)
            gl.glEnd()

    # -- picking --
    def set_pick_mode(self, mode):
        self.pick_mode, self._face_hover = mode, None
        self.set_measure_mode(mode == "items")     # highlights corners, edges and rims under the cursor
        self.setCursor(self._default_cursor())
        self.update()

    def _default_cursor(self):                     # called by super().__init__: hence getattr
        return QCursor(Qt.PointingHandCursor) if getattr(self, "pick_mode", None) \
            else super()._default_cursor()

    def _surface_hit(self, pos):
        if self._mvp is None:
            return None
        origin, direction = self._ray(pos)
        hit = self._pick_face(origin, direction)
        record = {"entry": None, "face": -1, "point": None, "origin": origin, "direction": direction}
        if hit is not None:
            record.update(entry=hit[1], face=int(hit[2]), point=origin + hit[0] * direction)
        return record

    def _click_select3d(self, pos, ctrl=False, shift=False):    # LMB released without a drag
        if self.pick_mode == "faces":
            hit = self._surface_hit(pos)
            if hit is not None:
                self.scenePicked.emit(hit)
            return
        if not self.part_hidden():
            super()._click_select3d(pos, ctrl, shift)

    def _measure_click(self, pos):                 # same, in "items" mode
        item = self._measure_pick(pos)
        if item is not None:
            self.itemPicked.emit(item)

    def mouseMoveEvent(self, e):
        if self.pick_mode == "faces" and not e.buttons():
            hit = self._surface_hit(e.pos())
            new = (hit["entry"], hit["face"]) if hit and hit["entry"] is not None and hit["face"] >= 0 \
                else None
            old = self._face_hover
            if (new is None) != (old is None) or \
                    new is not None and (new[0] is not old[0] or new[1] != old[1]):
                self._face_hover = new
                self.update()
        super().mouseMoveEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:               # the picker of points would swallow it
            self.escapePressed.emit()
            return
        super().keyPressEvent(e)

    # -- camera --
    def fit_all(self):
        """The base view knows the bodies only: stock and paths join as stand-in entries."""
        boxes = [layer["box"] for layer in self._layers.values()]
        if self.stock is not None:
            boxes.append(self.stock)
        boxes += [((*np.min(corners, 0), heights[0]), (*np.max(corners, 0), heights[1])) for corners, heights, _ in self.clamps]
        real = self.state["objects"]
        try:
            self.state["objects"] = list(real) + [
                {"type": "extrusion", "solid": ([tuple(box[0]), tuple(box[1])], [])} for box in boxes]
            super().fit_all()
        finally:
            self.state["objects"] = real


# ── small helpers (as in the Simulation add-on, so CAM runs without it) ───────
HINT_COLOR, WARNING_COLOR, ERROR_COLOR, OK_COLOR = "#aab2bd", "#ffb454", "#ff6b6b", "#7fd88f"
FIELD_WIDTH = 180          # px at 96 dpi, one width for all fields of the property pages (see _field_width)


def _field_width():
    """FIELD_WIDTH, and more with a large font: the longest automatic value has to be seen as a whole."""
    longest = QFontMetrics(QApplication.font()).horizontalAdvance("auto  10000 mm/min")
    return max(cad.ui_px(FIELD_WIDTH), longest + cad.ui_px(64))          # (margins and arrows)


def _combo_width(combo):
    """px a combo box needs to show its longest entry, with the margins and the arrow of the style."""
    combo.ensurePolished()
    policy = combo.sizeAdjustPolicy()
    combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    width = combo.sizeHint().width() + combo.fontMetrics().horizontalAdvance("0")      # (it leaves no space before the text)
    combo.setSizeAdjustPolicy(policy)
    return width


def _fit_forms(forms):
    """One width for the fields of these pages, in which the longest entry of every list is seen as a whole. Font and
    style decide how much that is, so nothing of it is a fixed number."""
    forms = list(forms)
    width = max([_field_width()] + [_combo_width(combo) for form in forms for combo in form.short_lists()])
    for form in forms:
        form.set_field_width(width)


def thread_rings(tool, low=0.0):
    """([(height, radius)] of a thread mill from below, number of the first ring above its teeth)"""
    count, radius, neck = threads.rows(tool), 0.5 * tool["diameter"], 0.5 * tool["neck"]
    high, half = tool["flute_length"] / count, 0.5 * (tool["tip_width"] or 0.125 * tool["pitch"])
    base = max(neck, radius - max(0.5 * high - half, 0.0) / math.tan(math.radians(0.5 * tool["tip_angle"])))
    foot = min(0.5 * high, half + (radius - base) * math.tan(math.radians(0.5 * tool["tip_angle"])))
    rings = []
    for row in range(count):
        middle = low + (row + 0.5) * high
        rings += [(middle - foot, base), (middle - half, radius), (middle + half, radius), (middle + foot, base)]
    cutting = len(rings) - 1
    rings += [(low + tool["flute_length"], neck), (low + tool["reach"], neck), (low + tool["reach"], 0.5 * tool["shank"]),
              (low + max(tool["length"], tool["reach"]), 0.5 * tool["shank"])]
    return rings, cutting


def _icon(name):
    """An icon of the icons folder; names without a file are drawn (_drawn_icon)."""
    path = os.path.join(cad._LOG_DIR, "icons", name)
    if name.endswith(".png") and os.path.exists(path):
        return QIcon(path)
    return _drawn_icon(name)


_BAR_ICONS = ("start", "back", "play", "pause", "forward", "end")      # of the playback, without a ground


def _drawn_icon(name):
    """Icons the icons folder has no picture for, in its style: light lines, cyan accents."""
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.transparent if name in _BAR_ICONS else QColor("#1b2230"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    light, cyan = QPen(QColor("#dfe6ee"), 5), QPen(QColor("#1cc6fb"), 5)
    white = QBrush(QColor("#dfe6ee"))
    for pen in (light, cyan):
        pen.setJoinStyle(Qt.RoundJoin); pen.setCapStyle(Qt.RoundCap)
    fill, blue = QBrush(QColor("#2b3c55")), QBrush(QColor("#1b7fa5"))
    dashed = QPen(cyan); dashed.setStyle(Qt.DashLine); dashed.setWidth(4)
    def polygon(*points):
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
    if name == "stock":
        painter.setPen(light); painter.setBrush(fill)
        polygon((40, 60), (64, 48), (88, 60), (88, 84), (64, 96), (40, 84))
        painter.drawLine(40, 60, 64, 72); painter.drawLine(88, 60, 64, 72); painter.drawLine(64, 72, 64, 96)
        painter.setPen(dashed); painter.setBrush(Qt.NoBrush)
        polygon((18, 42), (64, 18), (110, 42), (110, 88), (64, 112), (18, 88))
    elif name == "face":
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(16, 74, 96, 36))
        painter.setBrush(blue); painter.setPen(cyan)
        painter.drawRect(QRectF(64, 60, 48, 14))
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(32, 50, 44, 22)); painter.drawRect(QRectF(46, 16, 16, 34))
        painter.setPen(cyan)
        painter.drawLine(84, 34, 110, 34); painter.drawLine(100, 24, 110, 34); painter.drawLine(100, 44, 110, 34)
    elif name == "profile":
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(34, 40, 60, 48), 14, 14)
        painter.setBrush(Qt.NoBrush); painter.setPen(dashed)
        painter.drawRoundedRect(QRectF(18, 24, 92, 80), 26, 26)
        painter.setPen(cyan); painter.setBrush(fill)
        painter.drawEllipse(QPointF(18, 64), 11, 11)
    elif name == "chamfer":                        # a cone on the slanted edge of a block
        painter.setPen(light); painter.setBrush(fill)
        polygon((12, 72), (46, 72), (66, 92), (66, 114), (12, 114))
        painter.drawRect(QRectF(67, 12, 34, 26))
        painter.setPen(cyan); painter.setBrush(blue)
        polygon((62, 38), (106, 38), (106, 52), (84, 74), (62, 52))
        thick = QPen(cyan)
        thick.setWidth(8)
        painter.setPen(thick)
        painter.drawLine(46, 72, 66, 92)
    elif name == "engrave":                        # a pointed tool over a letter with a bottom line
        thick = QPen(light)
        thick.setWidth(9)
        painter.setPen(thick)
        for line in ((16, 108, 42, 44), (42, 44, 68, 108), (26, 86, 58, 86)):
            painter.drawLine(*line)
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(78, 12, 28, 26))
        painter.setPen(cyan); painter.setBrush(blue)
        polygon((74, 38), (110, 38), (110, 56), (92, 96), (74, 56))
        painter.drawLine(80, 110, 112, 110)
    elif name in ("laser_cut", "laser_engrave"):   # a head with its beam on a sheet: a slot, or lines close together
        painter.setPen(light); painter.setBrush(fill)
        polygon((44, 10), (84, 10), (84, 34), (72, 48), (56, 48), (44, 34))
        beam = QPen(QColor("#ff5a5a"), 6)
        beam.setCapStyle(Qt.RoundCap)
        if name == "laser_cut":
            painter.drawRect(QRectF(12, 84, 48, 20)); painter.drawRect(QRectF(68, 84, 48, 20))
            painter.setPen(beam)
            painter.drawLine(64, 50, 64, 118)
        else:
            painter.drawRect(QRectF(12, 84, 104, 26))
            painter.setPen(cyan)
            for x in (24, 34, 44, 54):
                painter.drawLine(x, 84, x, 94)
            painter.setPen(beam)
            painter.drawLine(64, 50, 64, 84)
    elif name == "clamp":                          # a claw on the edge of a block, held by a screw
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(66, 74, 50, 36))
        painter.drawRect(QRectF(12, 74, 22, 36))
        painter.setPen(cyan); painter.setBrush(blue)
        polygon((12, 50), (84, 50), (96, 62), (96, 74), (78, 74), (72, 66), (12, 66))
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(44, 18, 16, 92)); painter.drawRect(QRectF(36, 34, 32, 16))
    elif name == "sheet":                          # a page with a part on it and a list to tick off
        painter.setPen(light); painter.setBrush(fill)
        polygon((26, 12), (80, 12), (102, 34), (102, 116), (26, 116))
        painter.drawPolyline(QPolygonF([QPointF(80, 12), QPointF(80, 34), QPointF(102, 34)]))
        painter.setPen(cyan); painter.setBrush(blue)
        painter.drawRect(QRectF(40, 46, 48, 24))
        painter.setBrush(Qt.NoBrush)
        for y in (86, 101):
            painter.drawLine(40, y, 45, y + 5); painter.drawLine(45, y + 5, 52, y - 5)
            painter.setPen(light); painter.drawLine(62, y, 88, y); painter.setPen(cyan)
    elif name == "check":
        painter.setPen(light); painter.setBrush(fill)
        shield = QPainterPath(QPointF(64, 14))
        shield.cubicTo(80, 26, 94, 30, 108, 30); shield.cubicTo(108, 72, 96, 98, 64, 114)
        shield.cubicTo(32, 98, 20, 72, 20, 30); shield.cubicTo(34, 30, 48, 26, 64, 14)
        painter.drawPath(shield)
        thick = QPen(cyan); thick.setWidth(9); painter.setPen(thick)
        painter.drawLine(44, 64, 58, 80); painter.drawLine(58, 80, 86, 46)
    elif name == "calculate":
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(14, 20, 100, 72), 8, 8)
        painter.setPen(cyan); painter.setBrush(Qt.NoBrush)
        for y, x0, x1 in ((38, 28, 100), (56, 28, 100), (74, 28, 64)):
            painter.drawLine(x0, y, x1, y)
        painter.drawLine(100, 38, 100, 56); painter.drawLine(28, 56, 28, 74)
        painter.setPen(QPen(QColor("#1b2230"), 5)); painter.setBrush(QBrush(QColor("#1cc6fb")))
        painter.drawEllipse(QPointF(92, 90), 26, 26)
        painter.setPen(Qt.NoPen); painter.setBrush(QBrush(QColor("#1b2230")))
        polygon((84, 76), (84, 104), (107, 90))
    elif name in _BAR_ICONS:
        if name in ("forward", "end"):
            painter.translate(128, 0); painter.scale(-1, 1)        # as "back" and "start", to the other side
        painter.setPen(Qt.NoPen); painter.setBrush(white)
        if name == "play":
            polygon((36, 20), (36, 108), (108, 64))
        elif name == "pause":
            painter.drawRect(QRectF(32, 24, 22, 80)); painter.drawRect(QRectF(74, 24, 22, 80))
        elif name in ("back", "forward"):
            polygon((62, 28), (62, 100), (12, 64)); polygon((114, 28), (114, 100), (64, 64))
        else:
            painter.drawRect(QRectF(20, 28, 12, 72)); polygon((102, 28), (102, 100), (36, 64))
    elif name == "cut_stock":
        painter.setPen(light); painter.setBrush(fill)
        polygon((14, 70), (40, 70), (40, 92), (70, 92), (70, 70), (114, 70), (114, 114), (14, 114))
        painter.setPen(cyan)
        painter.drawLine(40, 70, 40, 92); painter.drawLine(40, 92, 70, 92)
        painter.setBrush(blue)
        painter.drawRect(QRectF(46, 40, 24, 50))
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(50, 14, 16, 26))
        painter.setPen(cyan); painter.setBrush(QBrush(QColor("#1cc6fb")))
        polygon((86, 22), (86, 54), (110, 38))
    elif name == "tools":
        painter.setPen(light); painter.setBrush(fill)
        painter.drawRect(QRectF(26, 14, 24, 40)); painter.drawRect(QRectF(78, 14, 24, 40))
        painter.setPen(cyan); painter.setBrush(blue)
        painter.drawRect(QRectF(26, 54, 24, 58))
        polygon((78, 54), (102, 54), (102, 98), (90, 114), (78, 98))
        painter.setPen(light)
        for x in (26, 78):
            painter.drawLine(x, 76, x + 24, 62); painter.drawLine(x, 96, x + 24, 82)
    painter.end()
    return QIcon(pixmap)


class _WheelGuard(QObject):
    """Number fields and lists change with the mouse wheel only while they have the focus: the
    wheel that scrolls a page must not change a feed or a depth on its way. And Ctrl+E is Export
    in text and number fields as well: on Linux they would take it as "to the end of the line"."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_E and \
                event.modifiers() == Qt.ControlModifier:
            event.ignore()                 # (not wanted by the field: the shortcut gets it)
            return True
        if event.type() == QEvent.Wheel and not obj.hasFocus():
            event.ignore()                 # goes on to the scroll area
            return True
        return False


def _guard_wheel(root):
    """Protect all number fields, lists and sliders in a window."""
    guard = _WheelGuard(root)
    for kind in (QAbstractSpinBox, QComboBox, QSlider):
        for widget in root.findChildren(kind):
            widget.setFocusPolicy(Qt.StrongFocus)
            widget.installEventFilter(guard)
    for widget in root.findChildren(QLineEdit):    # (also those inside of the number fields)
        widget.installEventFilter(guard)
    return guard


def _spin(minimum, maximum, suffix="", step=1.0, decimals=3, width=None):
    width = width or _field_width()
    spin = QDoubleSpinBox()
    spin.setLocale(cad.QLocale.c())
    spin.setDecimals(decimals)
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    _set_spin_width(spin, width)
    return spin


def _set_spin_width(spin, width):
    # (the application's style caps number fields at 63 px; widths here are without padding)
    inner = width - cad.ui_px(25)
    spin.setStyleSheet(f"QAbstractSpinBox {{ min-width:{inner}px; max-width:{inner}px; }}")


def _header(text):
    label = QLabel(f"<b>{text}</b>")
    label.setStyleSheet(cad.scale_qss("color:#e2e5e9; padding-top:6px;"))
    return label


def _hint(text=""):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color:{HINT_COLOR}; font-size:8.25pt;")
    return label


def _scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setWidget(widget)
    return area


def _collapsible_panel(title_text, content):
    """Panel with a title bar and a collapse arrow; its state goes to AssemblyDialog._toggle_panel."""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    title_bar = QWidget(panel)
    title_bar.setObjectName("camPanelTitleBar")
    title_bar.setStyleSheet(cad.scale_qss(
        "QWidget#camPanelTitleBar { background:#292e36; border-bottom:1px solid #3b424d; }"
        "QLabel { color:#e2e5e9; font-weight:bold; }"
        "QToolButton { padding:0; margin:0; min-width:16px; max-width:16px; "
        "min-height:16px; max-height:16px; }"))
    title_bar.setFixedHeight(cad.ui_px(24))
    title_layout = QHBoxLayout(title_bar)
    title_layout.setContentsMargins(6, 1, 4, 1)
    title_layout.setSpacing(4)
    title = QLabel(title_text, title_bar)
    title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    title_layout.addWidget(title)
    button = QToolButton(title_bar)
    button.setFixedSize(cad.ui_px(18), cad.ui_px(18))
    button.setAutoRaise(True)
    button.setArrowType(Qt.DownArrow)
    button.setToolTip("Collapse panel")
    title_layout.addWidget(button)
    layout.addWidget(title_bar, 0, Qt.AlignTop)
    layout.addWidget(content, 1)
    margins = title_layout.contentsMargins()
    return panel, {"panel": panel, "content": content, "title": title, "title_bar": title_bar,
                   "button": button, "collapsed": False, "expanded_width": None,
                   "minimum_width": panel.minimumWidth(), "maximum_width": panel.maximumWidth(),
                   "collapsed_width": margins.left() + button.width() + margins.right()}


class _Form(QWidget):
    """Property page made of rows with a key: load(data) shows a dict, `edited` tells one changed
    value. "a.b" is the key of data["a"]["b"]. A number whose lowest value means "automatic"
    (None or 0) shows a word instead."""
    edited = pyqtSignal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(6, 4, 6, 6)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnMinimumWidth(0, cad.ui_px(92))
        self.grid.setColumnMinimumWidth(1, _field_width())
        self.grid.setColumnStretch(2, 1)      # nothing moves when the panel gets wider
        self.fields, self._rows, self._loading = {}, {}, False
        self._fixed = []                     # the widgets that all have the one width
        self._stretched, self._long = [], []

    def short_lists(self):
        """the lists whose entries are known beforehand"""
        return [widget for widget in self._fixed + self._stretched if isinstance(widget, QComboBox) and
                widget not in self._long]

    def set_field_width(self, width):
        # (the captions of rows that are hidden now count as well: nothing moves when they come)
        captions = [row[0] for row in self._rows.values() if len(row) == 2 and row[1] not in self._long]
        for caption in captions:
            caption.ensurePolished()
        self.grid.setColumnMinimumWidth(0, max([cad.ui_px(92)] + [caption.sizeHint().width() for caption in captions]))
        self.grid.setColumnMinimumWidth(1, width)
        for widget in self._stretched:
            widget.setMinimumWidth(width)
        for widget in self._fixed:
            if isinstance(widget, QAbstractSpinBox):
                _set_spin_width(widget, width)
            widget.setFixedWidth(width)

    def _add(self, key, label, widget, tip="", stretch=False):
        """stretch: True for a name, as wide as the panel leaves room; "row" for a long one, which has a row of its
        own below its caption."""
        row = self.grid.rowCount()
        caption = QLabel(label)
        for item in (caption, widget):
            item.setToolTip(tip)
        self.grid.addWidget(caption, row, 0, 1, 3 if stretch == "row" else 1)
        if stretch:                          # names need the room
            self._stretched.append(widget)
            widget.setMinimumWidth(_field_width())
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            if stretch == "row":
                self._long.append(widget)
                self.grid.addWidget(widget, row + 1, 0, 1, 3)
            else:
                self.grid.addWidget(widget, row, 1, 1, 2)
        else:
            self._fixed.append(widget)
            widget.setFixedWidth(_field_width())
            self.grid.addWidget(widget, row, 1, Qt.AlignLeft)
        self._rows[key] = (caption, widget)
        return widget

    def wide(self, widget, key=None):
        self.grid.addWidget(widget, self.grid.rowCount(), 0, 1, 3)
        if key is not None:
            self._rows[key] = (widget,)
        return widget

    def section(self, text, key=None):
        return self.wide(_header(text), key)

    def number(self, key, label, low, high, suffix="", step=1.0, decimals=3, tip="", special=None,
               none=False):
        spin = _spin(low, high, suffix, step, decimals)
        if special:
            spin.setSpecialValueText(special)
        spin.valueChanged.connect(lambda value: self._emit(key, None if none and value <= low else value))
        self.fields[key] = ("none" if none else "number", spin, low)
        return self._add(key, label, spin, tip)

    def integer(self, key, label, low, high, tip="", special=None):
        spin = _spin(low, high, "", 1, 0)
        if special:
            spin.setSpecialValueText(special)
        spin.valueChanged.connect(lambda value: self._emit(key, int(value)))
        self.fields[key] = ("number", spin, low)
        return self._add(key, label, spin, tip)

    def percent(self, key, label, low, high, tip=""):
        spin = _spin(low, high, " %", 5.0, 0)
        spin.valueChanged.connect(lambda value: self._emit(key, round(value / 100.0, 4)))
        self.fields[key] = ("percent", spin, low)
        return self._add(key, label, spin, tip)

    def choice(self, key, label, items, tip="", stretch=False):
        combo = QComboBox()
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for text, value in items:
            combo.addItem(text)
            combo.setItemData(combo.count() - 1, value, Qt.UserRole)
        combo.currentIndexChanged.connect(lambda index: self._emit(key, combo.itemData(index)))
        self.fields[key] = ("choice", combo, None)
        return self._add(key, label, combo, tip, stretch)

    def check(self, key, text, tip=""):
        box = QCheckBox(text)
        box.setToolTip(tip)
        box.toggled.connect(lambda on: self._emit(key, bool(on)))
        self.fields[key] = ("check", box, None)
        return self.wide(box, key)

    def line(self, key, label, tip="", stretch=False):
        edit = QLineEdit()
        edit.editingFinished.connect(lambda: self._emit(key, edit.text().strip()))
        self.fields[key] = ("line", edit, None)
        return self._add(key, label, edit, tip, stretch)

    def _emit(self, key, value):
        if not self._loading:
            self.edited.emit(key, value)

    def show_rows(self, visible):
        """{key: bool}"""
        for key, on in visible.items():
            for widget in self._rows.get(key, ()):
                widget.setVisible(bool(on))

    def load(self, data):
        self._loading = True
        try:
            for key, (kind, widget, low) in self.fields.items():
                value = data
                for part in key.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                if kind == "line":
                    widget.setText("" if value is None else str(value))
                elif kind == "check":
                    widget.setChecked(bool(value))
                elif kind == "choice":
                    index = next((i for i in range(widget.count()) if widget.itemData(i) == value), -1)
                    widget.setCurrentIndex(index)
                else:
                    value = low if value is None else float(value)
                    widget.setValue(100.0 * value if kind == "percent" else value)
        finally:
            self._loading = False


def _button(text, slot, tip="", icon=None):
    button = QPushButton(text)
    button.setToolTip(tip)
    if icon:
        button.setIcon(_icon(icon))
    button.clicked.connect(lambda _checked=False: slot())
    return button


def _no_default_buttons(dialog):
    """Enter in a number field only confirms it: no button is the default button."""
    for button in dialog.findChildren(QPushButton):
        button.setAutoDefault(False); button.setDefault(False)


def cone_text(op, tool):
    """What the settings of a chamfer or an engraving come to with its tool."""
    if tool is None:
        return ""
    if tool["kind"] != "vbit":
        return f"The lines get {tool['diameter']:g} mm wide." if op.get("mode") == "line" else ""
    reach = min(paths.cone_height(tool), tool["flute_length"])
    if op["kind"] == "chamfer":
        height = op["width"] / paths.cone_slope(tool)
        tip = height + (op["tip_below"] or paths.automatic_tip_below(op, tool))
        if height > reach + 1e-9:
            return f"The cone of this tool ends {reach:.3g} mm above its tip: too small for this chamfer."
        if tip > reach + 1e-9:
            room = math.floor((reach - height) * 100 + 1e-6) / 100     # (never rounded up)
            return f"The tip would go {tip:.3g} mm deep, but the cone of this tool ends {reach:.3g} mm above it: " \
                   f"enter {room:g} mm or less for 'Tip below it', or 0 for automatic."
        return f"On a sharp edge: {op['width']:g} mm wide and {height:.3g} mm high, the tip goes {tip:.3g} mm deep."
    if op["mode"] == "line":
        return f"The lines get {paths.groove_width(tool, op['depth']):.3g} mm wide."
    deep = min(reach, op["max_depth"] or reach)
    return f"Lines and letters up to {paths.groove_width(tool, deep):.3g} mm wide come to a point; that is " \
           f"{deep:.3g} mm deep. In wider ones material stays in the middle."


# ── tool and machine library ──────────────────────────────────────────────────
class LibraryDialog(QDialog):
    """The user's tools and machines. Works on copies; OK writes them to the library file."""

    def __init__(self, parent=None, tab=0, select=None):
        super().__init__(parent)
        self.setWindowTitle("Tool library and machines")
        self.setWindowIcon(_icon("tools"))
        cad.ui_resize(self, 1010, 700)
        self.items = {"tools": copy.deepcopy(LIBRARY["tools"]),
                      "machines": copy.deepcopy(LIBRARY["machines"])}
        self._current = {"tools": None, "machines": None}
        self._loading = False
        self.tabs = QTabWidget()
        self.lists, self.forms = {}, {}
        self.tabs.addTab(self._page("tools"), "Tools")
        self.tabs.addTab(self._page("machines"), "Machines")
        self.tabs.setCurrentIndex(tab)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        text = f"Kept in {library_path()}. A CAM job has a copy of the tools and the machine it uses."
        if _LIBRARY_STATE["error"]:
            text = _LIBRARY_STATE["error"] + " — the built-in tools are shown."
        layout.addWidget(_hint(text))
        layout.addWidget(buttons)
        for key in ("tools", "machines"):
            wanted = select if key == ("tools", "machines")[tab] else None
            self._fill(key, wanted)
        for checkbox in self.findChildren(QCheckBox):
            cad._style_checkbox_like_explorer(checkbox)
        self._wheel_guard = _guard_wheel(self)
        self._fit()

    def _fit(self):
        """Wide enough for the names in the lists and for all fields, whatever the font and the style."""
        _fit_forms(self.forms.values())
        wide = 0
        for key, listing in self.lists.items():
            for widget in [listing] + self.forms[key].findChildren(QWidget):
                widget.ensurePolished()
            bar = listing.verticalScrollBar().sizeHint().width()
            for table in self.forms[key].findChildren(QTableWidget):             # the materials as whole words
                table.setMinimumWidth(bar + 8 + sum(
                    max(table.sizeHintForColumn(column), table.horizontalHeader().sectionSizeHint(column)) + 6
                    for column in range(table.columnCount())))
            names = min(max(cad.ui_px(405), listing.sizeHintForColumn(0) + bar + 12), cad.ui_px(700))  # (a name is free text)
            listing.setMinimumWidth(names)
            wide = max(wide, names + self.forms[key].minimumSizeHint().width() + bar + 100)
        self.resize(min(max(self.width(), wide), QApplication.desktop().availableGeometry(self).width()), self.height())

    def showEvent(self, e):
        super().showEvent(e)
        _no_default_buttons(self)                  # (the box with OK makes one of its own when it is shown)

    def _page(self, key):
        page = QWidget()
        row = QHBoxLayout(page)
        left = QVBoxLayout()
        listing = QListWidget()
        listing.setMinimumWidth(cad.ui_px(405))               # (a cone tool has more to say)
        listing.currentRowChanged.connect(lambda index: self._show(key, index))
        self.lists[key] = listing
        left.addWidget(listing, 1)
        grid = QGridLayout()
        if key == "tools":
            buttons = [("New end mill", lambda: self._new("tools", "flat")),
                       ("New drill", lambda: self._new("tools", "drill")),
                       ("New V-bit", lambda: self._new("tools", "vbit")),
                       ("New thread mill", lambda: self._new("tools", "thread")),
                       ("New laser", lambda: self._new("tools", "laser"))]
        else:
            buttons = [("New machine", lambda: self._new("machines"))]
        buttons += [("Duplicate", lambda: self._duplicate(key)), ("Delete", lambda: self._delete(key)),
                    ("Import…", self._import), ("Export…", self._export)]
        for index, (text, slot) in enumerate(buttons):
            grid.addWidget(_button(text, slot), index // 2, index % 2)
        left.addLayout(grid)
        row.addLayout(left)
        row.addWidget(_scroll(self._tool_form() if key == "tools" else self._machine_form()), 1)
        return page

    def _tool_form(self):
        form = self.forms["tools"] = _Form()
        form.section("Tool")
        form.integer("number", "Number (T):", 1, 9999, "The number written in the G-code comments")
        form.line("name", "Name:", stretch=True)
        form.choice("kind", "Type:", [(text, kind) for kind, text in TOOL_KINDS.items()],
                    "V-bits, chamfer mills and engraving cutters are one type: they differ in angle and tip",
                    stretch=True)
        form.number("diameter", "Diameter:", 0.05, 200.0, " mm", 0.5)
        form.number("beam", "Beam width:", 0.05, 5.0, " mm", 0.01,
                    tip="Width of the cut in the focus. Cut a square of 20 mm and measure it: what it is too small on the line is this "
                        "width")
        form.number("power", "Optical power:", 0.1, 500.0, " W", 1.0, 1,
                    tip="Of the light that comes out. The power on the box is often that of the electricity, three or four times "
                        "as much")
        form.integer("flutes", "Flutes:", 1, 20)
        form.number("pitch", "Pitch of the teeth:", 0.0, 20.0, " mm", 0.25, special="single tooth",
                    tip="A mill with several teeth above each other cuts threads of its own pitch only; one with a single tooth cuts "
                        "all pitches up to its largest")
        form.number("neck", "Neck:", 0.01, 200.0, " mm", 0.1, tip="Diameter just above the teeth")
        form.number("reach", "Reach:", 0.05, 1000.0, " mm", 1.0,
                    tip="Length of teeth and neck together: a thread can not go deeper than this when the shank is thicker than the hole")
        form.number("shank", "Shank:", 0.05, 200.0, " mm", 1.0, tip="Diameter above the neck")
        form.number("flute_length", "Flute length:", 0.05, 1000.0, " mm", 1.0,
                    tip="Length that cuts: a wall can not be deeper than this")
        form.number("length", "Stick-out:", 0.05, 1000.0, " mm", 1.0,
                    tip="From the tip to the collet: nothing goes deeper than this")
        form.number("tip_angle", "Tip angle:", 10.0, 180.0, " °", 1.0, 1,
                    tip="The full angle of the cone: a V-bit of 90° makes a chamfer of 45°")
        form.number("tip_width", "Width of the tip:", 0.0, 180.0, " mm", 0.05,
                    tip="The flat at the very tip. Measure it, or cut a line: a tip that is wider than entered makes "
                        "every line that much wider. Of a thread mill: the flat of its tooth")
        form.number("ramp_angle", "Ramp angle:", 0.1, 45.0, " °", 0.5, 1,
                    tip="Slope on which the tool goes down into the material")
        form.check("centre_cutting", "Cuts over the centre (may go straight down)")
        form.section("Cutting data", "data")
        table = QTableWidget(len(MATERIALS), 3)
        table.setHorizontalHeaderLabels(["Material", "Cutting speed [m/min]", "Feed per tooth [mm]"])
        table.verticalHeader().hide()
        table.setSelectionMode(QAbstractItemView.NoSelection)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.data_fields = {}
        for row, material in enumerate(MATERIALS):
            item = QTableWidgetItem(material)
            item.setFlags(Qt.ItemIsEnabled)
            table.setItem(row, 0, item)
            fields = (_spin(0.0, 5000.0, "", 10.0, 0, cad.ui_px(110)), _spin(0.0, 10.0, "", 0.005, 4, cad.ui_px(110)))
            for column, field in enumerate(fields):
                field.setSpecialValueText("—")
                field.valueChanged.connect(lambda _value, m=material: self._data_edited(m))
                table.setCellWidget(row, column + 1, field)
            self.data_fields[material] = fields
            table.setRowHeight(row, cad.ui_px(30))
        table.setFixedHeight(cad.ui_px(30) * len(MATERIALS) + cad.ui_px(34))
        form.wide(table, "table")
        form.wide(_button("Suggested values for this diameter", self._suggest,
                          "Careful starting values: carbide end mills, HSS drills, light hobby router"), "suggest")
        form.wide(_hint("Starting values for a light router; they follow the diameter until you change them. "
                        "Listen to the first cut: chatter or squealing asks for less depth, dust instead of "
                        "chips for more feed."), "advice")
        form.wide(_hint("Speed and number of passes come from this power, the material and its thickness, as long as an operation "
                        "does not say others. They are starting values: every laser and every sheet of wood is different, cut a "
                        "small test first."), "laser")
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(lambda name, value: self._edited("tools", name, value))
        return form

    def _machine_form(self):
        form = self.forms["machines"] = _Form()
        form.section("Machine")
        form.line("name", "Name:", stretch=True)
        form.choice("kind", "Type:", (("Router with a spindle", "router"), ("Laser only", "laser")))
        for axis in "xyz":
            form.number("travel_" + axis, f"Travel {axis.upper()}:", 1.0, 100000.0, " mm", 10.0, 1,
                        tip="A program that needs more travel is not written")
        form.section("Laser")
        form.check("laser", "A laser sits beside the spindle", "Then milling and laser operations can be in one job; they get "
                   "files of their own")
        form.number("laser_x", "Beam is right by:", -1000.0, 1000.0, " mm", 1.0,
                    tip="From the middle of the spindle to the beam, along X; negative: to the left. Drill a small hole, burn a dot "
                        "at the same coordinates and measure from the hole to the dot")
        form.number("laser_y", "Beam is behind by:", -1000.0, 1000.0, " mm", 1.0,
                    tip="From the middle of the spindle to the beam, along Y; negative: to the front")
        form.number("laser_s", "Full power S:", 1.0, 100000.0, "", 100.0, 0,
                    tip="GRBL setting $30: the S that means 100 %, often 1000 or 255")
        form.wide(_hint("The laser needs a GRBL with laser mode: $32=1. For milling it has to be off again ($32=0), else the spindle "
                        "stops in every rapid move."), "laser_mode")
        form.section("Spindle", "spindle")
        form.number("max_speed", "Fastest:", 1.0, 200000.0, " rpm", 1000.0, 0)
        form.number("min_speed", "Slowest:", 0.0, 200000.0, " rpm", 1000.0, 0)
        form.number("spinup", "Spin-up:", 0.0, 120.0, " s", 1.0, 1,
                    tip="Pause after the spindle was switched on")
        form.section("Axes")
        form.number("max_feed", "Largest feed:", 1.0, 100000.0, " mm/min", 100.0, 0)
        form.number("max_plunge", "Feed down:", 1.0, 100000.0, " mm/min", 50.0, 0,
                    tip="Largest feed straight down")
        form.number("rapid", "Rapid X / Y:", 1.0, 100000.0, " mm/min", 100.0, 0,
                    tip="GRBL settings $110 and $111 (for the run time only)")
        form.number("rapid_z", "Rapid Z:", 1.0, 100000.0, " mm/min", 100.0, 0,
                    tip="GRBL setting $112 (for the run time only)")
        form.number("acceleration", "Acceleration:", 0.1, 100000.0, " mm/s²", 10.0, 1,
                    tip="GRBL settings $120 … $122 (for the run time only)")
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(lambda name, value: self._edited("machines", name, value))
        return form

    @staticmethod
    def _caption(key, item):
        return tool_label(item) if key == "tools" else item["name"]

    def _fill(self, key, select=None):
        listing = self.lists[key]
        self._loading = True
        try:
            listing.clear()
            for item in self.items[key]:
                listing.addItem(self._caption(key, item))
        finally:
            self._loading = False
        row = next((i for i, item in enumerate(self.items[key]) if item["uid"] == select), 0)
        listing.setCurrentRow(row if self.items[key] else -1)
        self._show(key, listing.currentRow())

    def _show(self, key, index):
        if self._loading:
            return
        item = self.items[key][index] if 0 <= index < len(self.items[key]) else None
        self._current[key] = item
        form = self.forms[key]
        form.setEnabled(item is not None)
        if item is None:
            return
        if key == "machines":
            form.load(self._machine_values(item))
            mill = item["kind"] != "laser"
            form.show_rows({"laser": mill, "laser_x": mill and item["laser"], "laser_y": mill and item["laser"],
                            "laser_s": not mill or item["laser"], "laser_mode": not mill or item["laser"],
                            **{key: mill for key in ("spindle", "max_speed", "min_speed", "spinup", "max_plunge", "rapid_z",
                                                     "travel_z")}})
            return
        form.load(dict(item, beam=item["diameter"]))
        beam = item["kind"] == "laser"
        drill, cone, thread = (item["kind"] == kind for kind in ("drill", "vbit", "thread"))
        form._rows["flute_length"][0].setText("Height of the teeth:" if thread else "Flute length:")
        form._rows["tip_angle"][0].setText("Angle of the thread:" if thread else "Tip angle:")
        form.show_rows({"tip_angle": drill or cone or thread, "ramp_angle": not (drill or beam or thread),
                        "centre_cutting": not (drill or beam or thread), "tip_width": cone or thread,
                        **{key: thread for key in ("pitch", "neck", "reach", "shank")}, "beam": beam, "power": beam, "laser": beam,
                        **{key: not beam for key in ("diameter", "flutes", "flute_length", "length", "data", "table", "suggest",
                                                     "advice")}})
        self._show_data(item)

    @staticmethod
    def _machine_values(item):
        return dict(item, laser_x=item["laser_offset"][0], laser_y=item["laser_offset"][1],
                    **{"travel_" + axis: value for axis, value in zip("xyz", item["travel"])})

    def _show_data(self, item):
        self._loading = True
        try:
            for material, fields in self.data_fields.items():
                values = item["data"].get(material) or {}
                fields[0].setValue(values.get("vc", 0.0)); fields[1].setValue(values.get("fz", 0.0))
        finally:
            self._loading = False

    def _edited(self, key, name, value):
        item = self._current[key]
        if item is None:
            return
        if name.startswith("travel_"):
            item["travel"]["xyz".index(name[-1])] = value
        elif name in ("laser_x", "laser_y"):
            item["laser_offset"]["xy".index(name[-1])] = value
        elif name == "name" and not value:
            self.forms[key].load(dict(item, beam=item["diameter"]) if key == "tools" else self._machine_values(item))
        elif key == "tools":
            change_tool(item, "diameter" if name == "beam" else name, value)  # an automatic name and its cutting data follow
            self.forms[key].load(dict(item, beam=item["diameter"]))
            self._show_data(item)
        else:
            item[name] = value
        listing = self.lists[key]
        if listing.currentItem() is not None:
            listing.currentItem().setText(self._caption(key, item))
        if name in ("kind", "laser"):
            self._show(key, listing.currentRow())

    def _data_edited(self, material):
        tool = self._current["tools"]
        if self._loading or tool is None:
            return
        speed, feed = (field.value() for field in self.data_fields[material])
        if speed > 0.0 and feed > 0.0:
            tool["data"][material] = {"vc": speed, "fz": feed}
        else:
            tool["data"].pop(material, None)       # no data: the job asks for speed and feed

    def _suggest(self):
        tool = self._current["tools"]
        if tool is not None:
            tool["data"].update(default_cutting_data(tool["kind"], tool["diameter"]))
            self._show("tools", self.lists["tools"].currentRow())

    def _free_number(self):
        taken = {tool["number"] for tool in self.items["tools"]}
        return next(n for n in range(1, len(taken) + 2) if n not in taken)

    def _new(self, key, kind="flat"):
        if key == "tools":
            diameter = {"laser": 0.1, "thread": 6.0}.get(kind, 3.0)
            item = tool_settings({"kind": kind, "diameter": diameter, "number": self._free_number()})
        else:
            item = machine_settings({"name": "New machine"})
        self.items[key].append(item)
        self._fill(key, item["uid"])

    def _duplicate(self, key):
        item = self._current[key]
        if item is None:
            return
        item = dict(copy.deepcopy(item), uid=new_uid(), name=item["name"] + " (copy)")
        if key == "tools":
            item["number"] = self._free_number()
        self.items[key].append(item)
        self._fill(key, item["uid"])

    def _delete(self, key):
        item = self._current[key]
        if item is None:
            return
        if key == "machines" and len(self.items[key]) == 1:
            QMessageBox.information(self, "Delete", "The library needs at least one machine.")
            return
        if QMessageBox.question(self, "Delete", f"Delete '{item['name']}' from the library?",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.items[key] = [other for other in self.items[key] if other is not item]
        self._fill(key)

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import tools and machines", "",
                                              "SimpleCAD CAM library (*.json)")
        if not path:
            return
        try:
            loaded = read_library_file(path)
        except (OSError, ValueError, TypeError) as ex:
            QMessageBox.critical(self, "Import failed", f"Could not read\n{path}\n\n{ex}")
            return
        counts = {"tools": 0, "machines": 0}
        for key in counts:
            for item in loaded[key]:
                same = next((other for other in self.items[key] if other["uid"] == item["uid"]), None)
                if same == item:
                    continue                       # already there
                if same is not None:               # another version of it: both are kept
                    item = dict(item, uid=new_uid(), name=item["name"] + " (imported)")
                if key == "tools" and any(other["number"] == item["number"] for other in self.items[key]):
                    item["number"] = self._free_number()
                self.items[key].append(item)
                counts[key] += 1
            self._fill(key)
        QMessageBox.information(self, "Import", f"Added {counts['tools']} tool(s) and "
                                                f"{counts['machines']} machine(s).")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export tools and machines", "cam_library.json",
                                              "SimpleCAD CAM library (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            write_library_file(path, self.items)
        except (OSError, ValueError, TypeError) as ex:
            QMessageBox.critical(self, "Export failed", f"Could not write\n{path}\n\n{ex}")

    def accept(self):
        focus = self.focusWidget()                 # a name still being typed counts
        if focus is not None:
            focus.clearFocus()
        LIBRARY["tools"] = [tool_settings(tool) for tool in self.items["tools"]]
        LIBRARY["machines"] = [machine_settings(machine) for machine in self.items["machines"]]
        try:
            save_library()
        except (OSError, ValueError, TypeError) as ex:
            QMessageBox.critical(self, "Library not saved", f"Could not write\n{library_path()}\n\n{ex}\n\n"
                                 "The changes are kept until SimpleCAD is closed.")
        super().accept()


# ── CAM window ────────────────────────────────────────────────────────────────
# isometric from where one stands at the machine: X to the right, the front edge near
_VIEWS = (("view_isometric.png", "Isometric", -54.735610317245346, -45.0),
          ("view_top.png", "Top (from the spindle)", 0.0, 0.0),
          ("view_bottom.png", "Bottom", 180.0, 0.0),
          ("view_front.png", "Front", -90.0, 0.0),
          ("view_right.png", "Right", -90.0, -90.0),
          ("view_left.png", "Left", -90.0, 90.0))
PATH_COLORS = ((0.20, 0.80, 1.00), (0.45, 0.95, 0.45), (0.95, 0.55, 1.00), (0.65, 0.70, 1.00),
               (1.00, 0.70, 0.80), (0.80, 0.90, 0.40))
RAMP_COLOR, RAPID_COLOR, OLD_COLOR = (1.0, 0.45, 0.15), (1.0, 0.95, 0.35), (0.62, 0.64, 0.68)
PICK_COLOR = (1.0, 0.62, 0.15)
PART_COLOR = (0.46, 0.50, 0.57)          # the parts' own colours are mixed with this grey
OPERATION_ICONS = {"face": "face", "profile": "profile", "pocket": "machine.png", "drill": "drilling.png",
                   "thread": "thread.png",
                   "chamfer": "chamfer", "engrave": "engrave", "lasercut": "laser_cut", "laserengrave": "laser_engrave"}
# warnings that must not go by unread: they stand first in the question before the export
READ_FIRST = ("clamp", "solid", "moved", "neighbour", "tabs", "mirrored", "thin", "letters", "blocked", "through", "lower",
              "outline", "beside", "air", "open", "source", "core", "other-thread", "metal", "fumes", "clear", "flat", "order", "on", "focus", "offset")
AUTO_PROGRAM_PIECES = 60000              # up to here the G-code follows the origin at once
# the playback
PICK_HINTS = {"faces": "Click faces and the walls of holes; a second click takes one out, Esc ends",
              "origin": "Click a corner, the middle of an edge or a hole rim; Esc ends"}
SPEEDS = (1, 2, 5, 10, 20, 50, 100, 200)
RAPID_CUT_COLOR = (0.92, 0.10, 0.10)     # a rapid move through material, whatever else the colours tell
MATERIAL_COLORS = ((0.58, 0.56, 0.52), RAPID_CUT_COLOR, (0.78, 0.80, 0.84))
# stock beside the part, fits, tab, allowed cut, overhang
COMPARED_COLORS = ((0.62, 0.64, 0.68), (0.46, 0.80, 0.50), (0.90, 0.78, 0.46), (0.25, 0.72, 0.70), (0.74, 0.76, 0.40))
MORE_COLORS = ((0.72, 0.89, 1.00), (0.50, 0.75, 0.98), (0.31, 0.58, 0.93), (0.20, 0.42, 0.84), (0.13, 0.27, 0.66))
LESS_COLORS = ((1.00, 0.74, 0.95), (0.93, 0.42, 0.82), (0.72, 0.08, 0.60))
STOCK_COLORS = (("Material", sim.MATERIAL, "What has been cut is lighter than the raw stock"),
                ("Operation", sim.OPERATION, "The colour of the operation that has cut a place last"),
                ("Compared with the part", sim.COMPARED, "What is too high, fits, or was cut too deep"))
_AUTO = "automatic"


class TimeSlider(QSlider):
    """A click beside the handle goes there, and can go on as a drag; the usual slider only turns a page."""

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            groove, handle = (self.style().subControlRect(QStyle.CC_Slider, option, part, self)
                              for part in (QStyle.SC_SliderGroove, QStyle.SC_SliderHandle))
            if not handle.contains(e.pos()):
                self.setValue(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), e.x() - groove.x() - handle.width() // 2,
                    groove.width() - handle.width(), option.upsideDown))
        super().mousePressEvent(e)


class StockLegend(QWidget):
    """What the colours of the stock mean, beside the 3-D view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(cad.ui_px(156))
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.rows = []
        self.hide()

    def set_rows(self, rows):
        """[(rgb, text)], (None, text): a title"""
        self.rows = list(rows)
        self.setVisible(bool(rows))
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1c1c21"))
        px = cad.ui_px
        font, y = QFont(self.font()), px(8)
        for color, text in self.rows:
            font.setBold(color is None)
            painter.setFont(font)
            y += px(6) if color is None and y > px(8) else 0
            left = px(8) if color is None else px(30)
            if color is not None:
                painter.fillRect(QRectF(px(10), y + px(3), px(14), px(12)), QColor.fromRgbF(*color))
            painter.setPen(QColor("#e2e5e9"))
            space = QRectF(left, y, self.width() - left - px(4), px(200))
            flags = int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap)
            painter.drawText(space, flags, text)
            y += max(px(18), int(painter.boundingRect(space, flags, text).height()) + px(3))


def _outline(loop):
    """(n, 2) closed polyline of a loop."""
    return np.array([*loop["pts"], loop["pts"][0]], float)


class CamDialog(QDialog):
    """CAM window (a window of its own, like the Assembly window): the job with its settings on
    the left, the part with the toolpaths in the middle, G-code and messages on the right."""

    def __init__(self, window):
        super().__init__(None)                  # no parent: not kept on top of the main window
        self._window = window
        if window._cam_job is None:
            window._cam_job = job_new()
            window._cam_saved = job_state(window._cam_job)
        elif window._cam_saved is None:
            window._cam_saved = job_state(window._cam_job)
        self.job = window._cam_job              # one dict for good: clear() / update(), never rebound
        self._selected = "stock"                # "part:0", "stock", "origin", "machine", "op:<uid>"
        self._picked = []                       # picked geometry for the next operation
        self._pick = None                       # None | "faces" | "origin"
        self._loading = self._ready = self._restoring = False
        self._scene, self._status, self._sketch_state = [], {}, {}
        self._history, self._history_index = [], -1
        self._worker, self._after, self._running_key = None, "", None
        self._geometry = self._geometry_key = None
        self._edges = self._edges_key = self._edge_worker = None     # see _upper_edges
        # playback: sim.Playback with its picture, what they were made of, whether the user wants to see the stock
        self._play = self._surface = self._play_key = None
        self._want_stock, self._playing, self._played_at, self._code_at = True, False, 0.0, 0.0
        self._setting = False                   # the "Show the stock" button is set, not clicked
        self._forget_results()
        self.setWindowIcon(_icon("cam.png"))
        self.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint |
                            Qt.WindowCloseButtonHint | Qt.WindowSystemMenuHint)
        cad.ui_resize(self, 1710, 900)          # the whole toolbar in its usual size, if the screen has room for it
        self._build_ui()
        _no_default_buttons(self)
        self._wheel_guard = _guard_wheel(self)
        self._program_timer = QTimer(self)      # G-code follows a moved origin after a short pause
        self._program_timer.setSingleShot(True)
        self._program_timer.setInterval(250)
        self._program_timer.timeout.connect(self._rebuild_programs)
        self._edge_timer = QTimer(self)
        self._edge_timer.setSingleShot(True)
        self._edge_timer.setInterval(0)
        self._edge_timer.timeout.connect(self._find_edges)
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.setTimerType(Qt.PreciseTimer)
        self._play_timer.timeout.connect(self._play_step)
        self._refresh_all()
        self.view.fit_all()
        self.view.setFocus()                    # Space plays from the beginning
        self._ready = True
        self._reset_history()
        self._update_title()
        self._set_status(_LIBRARY_STATE["error"] or ("Import a part, then add operations."
                                                    if not self.job["components"] else "Ready"))
        self._tell_notes()

    def _forget_results(self):
        self._results = {}                      # operation uid -> toolpath
        self._keys = {}                         # operation uid -> key the toolpath has to have
        self._op_times, self._time = {}, 0.0
        self._programs, self._programs_key = [], None
        self._issues, self._issues_key = None, None
        self._hit_clamps = set()                # uids of the clamps the check has found in the way
        self._timeline, self._timeline_key, self._shown = None, None, []
        self._shown_issues, self._line_maps, self._line_tables = [], {}, {}
        self._clock, self._clock_key, self._now = None, None, 0.0    # sim.Clock while something can be played

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        def action(icon, text, tip, slot, checkable=False, shortcut=None):
            act = QAction(_icon(icon), text, self, toolTip=tip, checkable=checkable)
            # (tool buttons and shortcuts do not take the focus: a value still being typed counts first)
            if checkable:
                act.toggled.connect(lambda on: (self.commit_field(), slot(on)))
            else:
                act.triggered.connect(lambda _checked=False: (self.commit_field(), slot()))
            if shortcut is not None:
                act.setShortcut(QKeySequence(shortcut))
                act.setShortcutContext(Qt.WindowShortcut)
                self.addAction(act)             # works while the window has the focus
            return act

        self.act_new = action("new_file.png", "New job", "New — start an empty CAM job", self._new_job,
                              shortcut=QKeySequence.New)
        self.act_save = action("save.png", "Save job", "Save the CAM job in the project", self._save,
                               shortcut=QKeySequence.Save)
        self.import_menu = QMenu("&Import", self)
        self.import_menu.setIcon(_icon("import.png"))
        self.import_menu.addAction("Parts of the open project…", self._import_project_parts)
        self.import_menu.addAction("STEP / STL / OBJ file…", self._import_files)
        self.import_menu.addSeparator()
        self.import_menu.addAction("G-code of another program…", self._import_program).setToolTip(
            "Look at a G-code file, play and check it: in a job of its own")
        self.act_import = action("import.png", "Import", "Import — parts of the open project, a file, or G-code of another program",
                                 lambda: None)
        self.act_import.setMenu(self.import_menu)
        self.act_update = action("update_all.png", "Update parts",
                                 "Update — read all parts and sketches of the job again from their sources",
                                 self._update_sources)
        self.act_undo = action("undo.png", "Undo", "Undo the last job change", self._undo,
                               shortcut=QKeySequence.Undo)
        self.act_redo = action("redo.png", "Redo", "Redo the last undone job change", self._redo,
                               shortcut="Ctrl+Y")
        self.act_remove = action("delete_selected.png", "Remove", "Remove the selected part, operation or clamp",
                                 self._remove_selected)
        self.act_stock = action("stock", "Stock", "Stock — size, material and the side that looks to the "
                                "spindle", lambda: self._select("stock"))
        self.act_work_origin = action("point.png", "Work origin", "Work origin — where X, Y and Z are zero",
                                      lambda: self._select("origin"))
        self.act_clamps = action("clamp", "Clamps", "Clamps — what holds the stock: the check looks whether a tool hits it",
                                 lambda: self._select("clamps"))
        self.act_pick = action("select.png", "Pick faces / holes",
                               "Pick faces / holes — click them in the view, then add an operation; "
                               "with an operation selected they are added to it",
                               lambda on: self._set_pick("faces" if on else None), checkable=True)
        tips = {"face": "Face — mill the top of the stock flat",
                "profile": "Profile — cut around the part, a face, a sketch or in a hole, with holding tabs",
                "pocket": "Pocket — clear a pocket down to its floor, islands stay",
                "drill": "Drill — holes, also with chip breaking or full retract",
                "thread": "Thread — mill a thread into a hole or on a round boss, with a thread mill",
                "chamfer": "Chamfer — bevel or deburr the upper edges with a V-bit or a chamfer mill",
                "engrave": "Engrave — the lines of a sketch, or its text as V-carve",
                "lasercut": "Laser cut — cut a sheet through with a diode laser: the part, a face, holes or a sketch",
                "laserengrave": "Laser engrave — burn the lines of a sketch, or fill its areas and letters"}
        self._add_actions = [action(OPERATION_ICONS[kind], KIND_TITLES[kind], tips[kind],
                                    lambda k=kind: self._add_operation(k)) for kind in OPERATION_KINDS]
        self.act_generate = action("calculate", "Generate", "Generate (F5) — calculate the toolpaths that "
                                   "are not up to date", lambda: self._start("paths"), shortcut="F5")
        self.act_check = action("check", "Check", "Check (F6) — look for collisions, gouges and limits of "
                                "the machine", lambda: self._start("check"), shortcut="F6")
        self.act_export = action("gcode.png", "Export G-code", "Export G-code — checks the job and writes "
                                 "the file(s) for the machine", self._export, shortcut="Ctrl+E")
        self.act_sheet = action("sheet", "Setup sheet", "Setup sheet — checks the job and writes a page (PDF) for "
                                "the machine: stock, zero point, tools, checklist", self._export_sheet)
        self.act_tools = action("tools", "Tool library", "Tool library — your tools and their cutting data",
                                lambda: self._open_library(0))
        self.act_machine = action("settings2.png", "Machine", "Machine and output — travel, speeds, tool "
                                  "change", lambda: self._select("machine"))
        self._view_actions = [
            action(icon, text, f"{text} view", lambda rx=rot_x, rz=rot_z: self.view.set_camera(rx, rz))
            for icon, text, rot_x, rot_z in _VIEWS]
        self.act_origin = cad.origin_toggle_action(self, lambda: getattr(self, "view", None))
        self.act_show_all = action("show_all_objects.png", "Show all", "Show all parts", self._show_all)
        self.act_show_rapids = QAction("Rapid moves", self, checkable=True, checked=True)
        self.act_show_rapids.toggled.connect(lambda _on: self._refresh_paths(force=True))
        self.act_show_stock = QAction("Stock box", self, checkable=True, checked=True)
        self.act_show_stock.toggled.connect(lambda _on: self._refresh_setup_view())
        # (not the helper above: this one is also set by the window itself)
        self.act_cut = QAction(_icon("cut_stock"), "Show the stock", self, checkable=True, toolTip="Show the stock — "
                               "as it is at the time of the slider; play the job to watch it being cut")
        self.act_cut.toggled.connect(self._on_cut_toggled)
        self.stock_menu, group = QMenu("&Colours of the stock", self), QActionGroup(self)
        self._color_actions = {}
        for text, kind, tip in STOCK_COLORS:
            act = QAction(text, self, checkable=True, checked=kind == sim.MATERIAL, toolTip=tip)
            act.triggered.connect(lambda _checked=False: self._on_stock_colors())
            group.addAction(act); self.stock_menu.addAction(act)
            self._color_actions[kind] = act
        self.stock_menu.addSeparator()
        self.act_hide_part = QAction("Hide the part meanwhile", self, checkable=True, checked=True)
        self.act_hide_paths = QAction("Hide the toolpaths meanwhile", self, checkable=True, checked=True)
        for act in (self.act_hide_part, self.act_hide_paths):
            act.toggled.connect(lambda _on: self._refresh_cut_stock())
            self.stock_menu.addAction(act)
        self.act_close = QAction("Close", self, toolTip="Close the CAM window")
        self.act_close.triggered.connect(lambda _checked=False: self.close())
        self.act_close.setShortcut(QKeySequence("Ctrl+W"))
        self.act_close.setShortcutContext(Qt.WindowShortcut)
        self.addAction(self.act_close)

        toolbar = QToolBar("CAM tools", self)
        toolbar.setIconSize(QSize(cad.ui_px(32), cad.ui_px(32)))
        toolbar.setToolButtonStyle(Qt.ToolButtonIconOnly)
        toolbar.setStyleSheet(cad.scale_qss(
            "QToolButton:checked{background:#315f94;border:1px solid #548ac2;border-radius:3px;} "
            "QToolBar{spacing:2px;} QToolBar::separator{width:1px;margin:5px 0;background:#3b424d;}"))
        for act in (self.act_new, self.act_save, None, self.act_import, self.act_update, None,
                    self.act_undo, self.act_redo, self.act_remove, None, self.act_stock,
                    self.act_work_origin, self.act_clamps, None, self.act_pick, *self._add_actions, None,
                    self.act_generate, self.act_check, self.act_cut, self.act_export, self.act_sheet, None, self.act_tools,
                    self.act_machine, None, *self._view_actions, self.act_origin, self.act_show_all):
            toolbar.addSeparator() if act is None else toolbar.addAction(act)

        menu_bar = QMenuBar(self)
        for title, items in (
                ("&File", (self.act_new, self.act_save, None, self.import_menu, self.act_update, None,
                           self.act_export, self.act_sheet, None, self.act_close)),
                ("&Edit", (self.act_undo, self.act_redo, None, self.act_remove, None, self.act_tools)),
                ("&View", (*self._view_actions, None, self.act_origin, self.act_show_all, None,
                           self.act_show_stock, self.act_show_rapids, None, self.act_cut, self.stock_menu)),
                ("&Machining", (self.act_stock, self.act_work_origin, self.act_machine, None, self.act_pick,
                                *self._add_actions, None, self.act_generate, self.act_check,
                                self.act_export, self.act_sheet))):
            menu = menu_bar.addMenu(title)
            for item in items:
                if item is None:
                    menu.addSeparator()
                elif isinstance(item, QMenu):
                    menu.addMenu(item)
                else:
                    menu.addAction(item)

        # left: job explorer and properties
        self.tree = cad.ExplorerTree()
        self.tree.setHeaderLabel("Job  (☑ = used)")
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        QShortcut(QKeySequence(Qt.Key_Delete), self.tree, activated=self._remove_selected,
                  context=Qt.WidgetShortcut)
        clicked = lambda slot: lambda: (self.commit_field(), slot())
        self.btn_up = _button("Up", clicked(lambda: self._move_operation(-1)), "Cut this operation earlier")
        self.btn_down = _button("Down", clicked(lambda: self._move_operation(1)), "Cut this operation later")
        self.btn_duplicate = _button("Duplicate", clicked(self._duplicate_operation), "A copy of the operation below it")
        self.btn_remove = _button("Remove", clicked(self._remove_selected))
        buttons = QHBoxLayout()
        buttons.setContentsMargins(4, 2, 4, 2)
        for button in (self.btn_up, self.btn_down, self.btn_duplicate, self.btn_remove):
            button.setFocusPolicy(Qt.TabFocus)     # (Space after a click plays, it does not press it again)
            buttons.addWidget(button)
        buttons.addStretch(1)
        explorer = QWidget()
        explorer_layout = QVBoxLayout(explorer)
        explorer_layout.setContentsMargins(0, 0, 0, 0)
        explorer_layout.setSpacing(2)
        explorer_layout.addWidget(self.tree, 1)
        explorer_layout.addLayout(buttons)
        self.pages, self.forms = QStackedWidget(), {}
        self._page_index = {}
        for name, page in (("none", QWidget()), ("part", self._part_page()), ("stock", self._stock_page()),
                           ("origin", self._origin_page()), ("clamps", self._clamps_page()), ("clamp", self._clamp_page()), ("machine", self._machine_page()), ("program", self._program_page()), (READ_KIND, self._run_page()),
                           *((kind, self._operation_page(kind)) for kind in OPERATION_KINDS)):
            self._page_index[name] = self.pages.addWidget(_scroll(page))
        left = QSplitter(Qt.Vertical)
        left.addWidget(explorer); left.addWidget(self.pages)
        left.setStretchFactor(0, 2); left.setStretchFactor(1, 3)
        left.setSizes([cad.ui_px(300), cad.ui_px(500)])
        self._left_content = left

        # middle: 3-D view with the move slider under it
        self._view_state = {"objects": [], "selected": None, "mode": cad.MODE_NORMAL,
                            "active_sketch": None, "sketch_view_state": {}}
        self.view = CamView3D(self._view_state)
        self.view.setMinimumSize(420, 300)
        self.view.bodyClicked.connect(self._on_body_clicked)
        self.view.scenePicked.connect(self._on_scene_picked)
        self.view.itemPicked.connect(self._on_origin_picked)
        self.view.escapePressed.connect(self.reject)
        self.act_origin.trigger()               # starts hidden: the work origin has its own arrows
        self.legend = StockLegend()
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.setSpacing(0)
        view_layout = QHBoxLayout()
        view_layout.setSpacing(0)
        view_layout.addWidget(self.view, 1)
        view_layout.addWidget(self.legend)
        middle_layout.addLayout(view_layout, 1)
        middle_layout.addLayout(self._play_bar())

        # right: G-code and messages
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        code_page = QWidget()
        code_layout = QVBoxLayout(code_page)
        code_layout.setContentsMargins(4, 4, 4, 4)
        self.cb_program = QComboBox()
        self.cb_program.setToolTip("The files of the job; while it plays, the one the tool is in is shown: choosing one "
                                   "stops the playback")
        self.cb_program.currentIndexChanged.connect(lambda _index: self._show_program())
        self.cb_program.activated.connect(lambda _index: self._on_program_chosen())
        self.lbl_program = _hint()
        self.txt_code = QPlainTextEdit()
        self.txt_code.setReadOnly(True)
        self.txt_code.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.Monospace)
        self.txt_code.setFont(font)
        self.txt_code.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.txt_code.cursorPositionChanged.connect(self._on_code_line)
        code_layout.addWidget(self.cb_program)
        code_layout.addWidget(self.lbl_program)
        code_layout.addWidget(self.txt_code, 1)
        message_page = QWidget()
        message_layout = QVBoxLayout(message_page)
        message_layout.setContentsMargins(4, 4, 4, 4)
        self.lbl_messages = _hint()
        self.list_messages = QListWidget()
        self.list_messages.setWordWrap(True)
        self.list_messages.setResizeMode(QListWidget.Adjust)      # lines wrap anew with the width
        self.list_messages.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_messages.setTextElideMode(Qt.ElideNone)
        self.list_messages.setStyleSheet(cad.scale_qss("QListWidget::item { padding: 3px 2px; }"))
        self.list_messages.itemClicked.connect(self._on_message_clicked)
        message_layout.addWidget(self.lbl_messages)
        message_layout.addWidget(self.list_messages, 1)
        self.tabs.addTab(code_page, "G-code")
        self.tabs.addTab(message_page, "Messages")
        self.tabs.currentChanged.connect(lambda _index: self.list_messages.scheduleDelayedItemsLayout())
        self.tabs.currentChanged.connect(lambda _index: self._follow_code())
        # Space plays there as well: nothing can be typed, and in the tree it would tick the operation off that is
        # only looked at (the mouse does that)
        for listing in (self.txt_code, self.list_messages, self.tree, *(
                self.forms[kind].geometry for kind in OPERATION_KINDS if kind != "face")):
            listing.installEventFilter(self)

        self._job_panel, self._job_panel_state = _collapsible_panel("Job", left)
        self._out_panel, self._out_panel_state = _collapsible_panel("Output", self.tabs)
        split = QSplitter(Qt.Horizontal)
        for widget, stretch in ((self._job_panel, 0), (middle, 1), (self._out_panel, 0)):
            split.addWidget(widget)
            split.setStretchFactor(split.count() - 1, stretch)
        self._fit_job_panel(split)
        self._panel_splitter, self._panel_view = split, middle       # read by _toggle_panel
        for state in (self._job_panel_state, self._out_panel_state):
            state["button"].clicked.connect(
                lambda _checked=False, s=state: cad.AssemblyDialog._toggle_panel(self, s))

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#80c8ff;font-size:8.25pt;")
        self.lbl_time = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100); self.progress.setFixedWidth(cad.ui_px(220)); self.progress.hide()
        self.btn_cancel, self.btn_close = _button("Cancel", self._cancel), _button("Close", self.close)
        self.btn_cancel.hide()
        self.btn_cancel.setFocusPolicy(Qt.TabFocus)  # (a click leaves the focus where it is, see focusNextPrevChild)
        self.btn_close.setFocusPolicy(Qt.NoFocus)    # Ctrl+W; Space must never close the window
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for widget in (self.lbl_time, self.progress, self.btn_cancel, self.btn_close):
            bottom.addWidget(widget)

        root = QVBoxLayout(self)
        root.setMenuBar(menu_bar)
        cad.enlarge_toolbar_icons(toolbar)      # replaces the buttons: look them up afterwards
        for button in toolbar.findChildren(QToolButton):
            button.setFocusPolicy(Qt.NoFocus)   # (Space would press them)
            if button.defaultAction() is self.act_import:
                button.setPopupMode(QToolButton.InstantPopup)
            elif button.defaultAction() is self.act_cut:       # its colours at the button itself
                button.setMenu(self.stock_menu)
                button.setPopupMode(QToolButton.MenuButtonPopup)
        self._toolbar = toolbar
        self._workspace = cad.ToolbarWorkspace(self, self._window, "cam", toolbar, split)
        root.addWidget(self._workspace, 1)
        root.addLayout(bottom)
        for checkbox in self.findChildren(QCheckBox):       # as the object explorer
            cad._style_checkbox_like_explorer(checkbox)

    def _fit_job_panel(self, split):
        """The panel on the left is never narrower than what is in it, whatever the font and the style. It starts wide
        enough for the longest name of a tool or a machine too, if the view and the G-code leave that much room."""
        _fit_forms(self.forms.values())
        self.cb_speed.setMinimumWidth(_combo_width(self.cb_speed))     # (only now it has its font and style)
        areas = [self.pages.widget(index) for index in range(self.pages.count())]
        for widget in self._job_panel.findChildren(QWidget):
            widget.ensurePolished()
        bar = max(area.verticalScrollBar().sizeHint().width() for area in areas)
        least = max([self._job_panel.minimumSizeHint().width()] +
                    [area.widget().minimumSizeHint().width() + bar + 2 for area in areas])
        self._job_panel.setMinimumWidth(least)
        self._job_panel_state["minimum_width"] = least
        names = QComboBox()                        # (only measured, never shown)
        names.addItems([tool_label(tool) for tool in LIBRARY["tools"]] +
                       [machine["name"] for machine in LIBRARY["machines"]])
        margins = self.forms["machine"].grid.contentsMargins()
        wanted = _combo_width(names) + cad.ui_px(6) + margins.left() + margins.right() + bar + 2
        room = max(self.width(), 1000)
        wide, right = max(least, cad.ui_px(352), min(wanted, int(0.40*room))), min(cad.ui_px(360), int(0.28*room))
        split.setSizes([wide, max(room - wide - right - cad.ui_px(30), self.view.minimumWidth()), right])

    def _play_bar(self):
        """The time of the job under the view: buttons, speed and slider, below them where the tool is."""
        bar = QHBoxLayout()
        bar.setSpacing(2)
        self._play_buttons = []
        for icon, tip, slot in (("start", "To the start", lambda: self._go_to(0.0)),
                                ("back", "Previous operation", lambda: self._step_operation(-1)),
                                ("play", "Play / pause (Space)", self._play_pause),
                                ("forward", "Next operation", lambda: self._step_operation(1)),
                                ("end", "To the end", lambda: self._go_to(math.inf))):
            button = QToolButton()
            button.setIcon(_icon(icon))
            button.setIconSize(QSize(cad.ui_px(18), cad.ui_px(18)))
            button.setToolTip(tip)
            button.setAutoRaise(True)
            button.clicked.connect(lambda _checked=False, slot=slot: (self._leave_field(), slot()))
            bar.addWidget(button)
            self._play_buttons.append(button)
        self.btn_play = self._play_buttons[2]
        self.cb_speed = QComboBox()
        self.cb_speed.setToolTip("Speed of the playback; 1x is the real time")
        for speed in SPEEDS:
            self.cb_speed.addItem(f"{speed}x", speed)
        self.cb_speed.setCurrentIndex(SPEEDS.index(20))
        self.cb_speed.activated.connect(lambda _index: self.view.setFocus())
        self.slider = TimeSlider(Qt.Horizontal)
        self.slider.setToolTip("Time of the job: click or drag to see the tool and the stock then; ← → go from move to "
                               "move")
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.actionTriggered.connect(self._on_slider_action)
        self.lbl_clock = QLabel("")
        self.lbl_clock.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_clock.setMinimumWidth(self.fontMetrics().horizontalAdvance("88:88 / 88:88 min") + 6)
        for widget, stretch in ((self.cb_speed, 0), (self.slider, 1), (self.lbl_clock, 0)):
            bar.addWidget(widget, stretch)
        self.lbl_move, self.lbl_next = QLabel(""), QLabel("")
        for label in (self.lbl_move, self.lbl_next):
            label.setStyleSheet(f"color:{HINT_COLOR};")
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)      # (nothing moves with the text)
        self.lbl_move.setMinimumWidth(max(cad.ui_px(330), self.fontMetrics().horizontalAdvance(
            "Chamfer 1: X -100.000  Y -100.000  Z -10.000  (rapid)")))
        self.lbl_next.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.btn_crash = _button("", self._next_crash, "To the next one")
        self.btn_crash.setStyleSheet(f"color:{ERROR_COLOR};")
        self.btn_crash.setFocusPolicy(Qt.TabFocus)  # (Space goes on playing)
        self.btn_crash.hide()
        below = QHBoxLayout()
        for widget, stretch in ((self.lbl_move, 3), (self.lbl_next, 2), (self.btn_crash, 0)):
            below.addWidget(widget, stretch)
        rows = QVBoxLayout()
        rows.setContentsMargins(6, 3, 6, 2)
        rows.setSpacing(2)
        rows.addLayout(bar); rows.addLayout(below)
        return rows

    # -- property pages --
    def _part_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 4, 6, 6)
        self.lbl_part = QLabel()
        self.lbl_part.setWordWrap(True)
        layout.addWidget(_header("Part"))
        layout.addWidget(self.lbl_part)
        row = QHBoxLayout()
        self.btn_update_part = _button("Update", self._update_selected, "Read the part again from its source")
        row.addWidget(self.btn_update_part)
        row.addStretch(1)
        layout.addLayout(row)
        self.lbl_part_place = _hint("")
        layout.addWidget(self.lbl_part_place)
        layout.addStretch(1)
        return page

    def _stock_page(self):
        form = self.forms["stock"] = _Form()
        form.section("Part on the table", "place")
        names = {"+Z": "+Z  (as drawn)", "-Z": "−Z  (upside down)", "+X": "+X", "-X": "−X", "+Y": "+Y",
                 "-Y": "−Y"}
        form.choice("setup.up", "Side on top:", [(names[side], side) for side in UP_SIDES],
                    "The side of the part that looks to the spindle")
        form.choice("setup.turn", "Turned by:", [(f"{angle}°", angle) for angle in (0, 90, 180, 270)],
                    "Turned about the spindle axis")
        form.section("Stock")
        form.choice("material", "Material:", [(name, name) for name in MATERIALS],
                    "Speeds and feeds that are automatic follow the material")
        for index, (label, tip) in enumerate((
                ("Left  X−:", "Stock left of the part"), ("Right  X+:", "Stock right of the part"),
                ("Front  Y−:", "Stock in front of the part"), ("Back  Y+:", "Stock behind the part"),
                ("Below  Z−:", "Stock under the part"),
                ("Above  Z+:", "Stock on top of the part, taken off by a Face operation"))):
            form.number(f"margin{index}", label, 0.0, 1000.0, " mm", 1.0, tip=tip)
        for index, axis in enumerate("XYZ"):       # of a G-code file without a part
            for end, word in enumerate(("from", "to")):
                form.number(f"box{end}{index}", f"{axis} {word}:", -10000.0, 10000.0, " mm", 1.0,
                            tip="Edge of the stock, counted from the zero point of the file")
        self.btn_fit_stock = QPushButton("Around the cuts")
        self.btn_fit_stock.setToolTip("The smallest box around everything the file cuts")
        self.btn_fit_stock.clicked.connect(self._fit_stock)
        form.wide(self.btn_fit_stock, "fit")
        self.lbl_stock = form.wide(_hint())
        form.section("Heights", "heights")
        form.number("setup.clearance", "Clearance:", 0.1, 1000.0, " mm", 1.0,
                    tip="Rapid moves between the operations run this high above the stock: higher than all "
                        "clamps and screws. Inside an operation they run at the Retract height only")
        form.number("setup.retract", "Retract:", 0.1, 1000.0, " mm", 0.5,
                    tip="Rapid moves inside an operation, from hole to hole or pocket to pocket, run this high "
                        "above the stock: higher than every clamp and screw on their way")
        self.lbl_clamps = form.wide(_hint(), "clamps")
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(self._on_stock_edited)
        return form

    def _clamps_page(self):
        form = self.forms["clamps"] = _Form()
        form.section("Clamps and screws")
        self.btn_add_clamp = _button("Add a clamp", lambda: self._add_clamp("box"), "A clamp at the next side of the stock")
        self.btn_add_screw = _button("Add a screw", lambda: self._add_clamp("round"), "A screw in the next corner of the stock")
        for button in (self.btn_add_clamp, self.btn_add_screw):
            form.wide(button)
        self.lbl_clamps_page = form.wide(_hint())
        self.btn_raise = form.wide(_button("", self._raise_clearance, "The ways to and between the operations then run over all clamps"))
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        return form

    def _clamp_page(self):
        form = self.forms["clamp"] = _Form()
        form.section("Clamp")
        form.line("name", "Name:", stretch=True)
        form.choice("shape", "Seen from above:", (("Rectangle", "box"), ("Round", "round")))
        low, high = clamps.LIMITS["x"]
        form.x = form.number("x", "Left edge  X:", low, high, " mm", 1.0)
        form.y = form.number("y", "Front edge  Y:", low, high, " mm", 1.0)
        form.width = form.number("width", "Size in X:", *clamps.LIMITS["width"], " mm", 1.0)
        form.number("depth", "Size in Y:", *clamps.LIMITS["depth"], " mm", 1.0, tip="From its front edge to its back edge")
        form.number("height", "Above the stock:", *clamps.LIMITS["height"], " mm", 1.0,
                    tip="Height of its highest point, bolt and nut included, above the top of the raw stock. Negative: it is lower "
                        "than the stock")
        self.lbl_clamp = form.wide(_hint())
        self.btn_raise_too = form.wide(_button("", self._raise_clearance, "The ways to and between the operations then run over all clamps"))
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(self._on_clamp_edited)
        return form

    def _program_page(self):
        """The G-code file of another program"""
        form = self.forms["program"] = _Form()
        form.section("G-code of another program")
        self.lbl_file = form.wide(QLabel())
        self.lbl_file.setWordWrap(True)
        form.choice("unit", "Read as:", (("mm", False), ("inches", True)),
                    "The unit of the numbers in the file. When it is written there (G20 or G21), that counts")
        self.btn_read_again = QPushButton("Read the file again")
        self.btn_read_again.setToolTip("After a change in the other program. Tools and stock stay as you have set them")
        self.btn_read_again.clicked.connect(self._read_again)
        form.wide(self.btn_read_again)
        form.wide(_hint("The file is shown, played and checked here as it is. It cannot be changed or exported, and the check "
                        "cannot know what your machine makes of commands that are missing here: do a dry run all the same."))
        form.wide(_hint("Import a part as well to compare it with what the file leaves, and set the work origin to the place "
                        "where the file has its zero point."))
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(self._on_program_edited)
        return form

    def _run_page(self):
        """What one tool of the file cuts: only the tool can be chosen"""
        form = self.forms[READ_KIND] = _Form()
        form.state = form.wide(QLabel())
        form.state.setWordWrap(True)
        form.line("name", "Name:", stretch=True)
        form.choice("tool", "Tool:", (), stretch="row")
        form.wide(_hint("The tool the file was made for. The playback cuts the stock with it and the check looks for its shaft "
                        "and holder. Other sizes are added in the tool library."))
        form.pick = None
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.uid = None
        form.edited.connect(lambda key, value: self._on_operation_edited(key, value, form.uid))
        return form

    def _origin_page(self):
        form = self.forms["origin"] = _Form()
        form.section("Work origin")
        form.choice("x", "X zero:", (("Left edge of the stock", "left"), ("Middle", "centre"),
                                     ("Right edge", "right"), ("Picked point", "point")))
        form.choice("y", "Y zero:", (("Front edge of the stock", "front"), ("Middle", "centre"),
                                     ("Back edge", "back"), ("Picked point", "point")))
        form.choice("z", "Z zero:", (("Top of the stock", "top"), ("Bottom of the stock", "bottom"),
                                     ("Picked point", "point")))
        self.btn_pick_origin = QPushButton("Pick a point")
        self.btn_pick_origin.setCheckable(True)
        self.btn_pick_origin.setToolTip("Click a corner, the middle of an edge or a hole in the view")
        self.btn_pick_origin.clicked.connect(lambda on: self._set_pick("origin" if on else None))
        form.wide(self.btn_pick_origin)
        for index, axis in enumerate("XYZ"):
            form.number(f"point{index}", f"Point {axis}:", -100000.0, 100000.0, " mm", 1.0,
                        tip="Coordinates of the part as it lies on the table")
        form.choice("wcs", "Offset:", [(name, name) for name in WORK_OFFSETS],
                    "Coordinate system of the machine the zero is stored in (G54 is the usual one)")
        form.wide(_hint("On the machine: move the tool to this point and set X, Y and Z to zero there."), "hint")
        self.lbl_origin = form.wide(_hint())
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(self._on_origin_edited)
        return form

    def _machine_page(self):
        form = self.forms["machine"] = _Form()
        form.section("Machine")
        form.choice("machine", "Machine:", (), stretch="row")
        self.lbl_machine = form.wide(_hint())
        form.wide(_button("Edit machines…", lambda: self._open_library(1)))
        form.section("G-code (GRBL)")
        form.choice("split", "Tool change:", (("One file per tool", "tool"),
                                              ("One file with pauses", "pause")))
        self.lbl_split = form.wide(_hint())
        self.lbl_zero = form.wide(_hint())
        self.lbl_zero.setStyleSheet(f"color:{WARNING_COLOR};")
        form.check("change", "Move to a place for the tool change")
        form.number("change_x", "Change X:", -100000.0, 100000.0, " mm", 5.0,
                    tip="Work coordinates: measured from the work origin")
        form.number("change_y", "Change Y:", -100000.0, 100000.0, " mm", 5.0,
                    tip="Work coordinates: measured from the work origin")
        form.check("comments", "Comments in the G-code", "Name of the job, the tools and the operations")
        form.check("sheet", "Export with a setup sheet (PDF)", "A page for the machine beside the G-code files: stock, "
                   "zero point, tools in their order, warnings and a checklist")
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.edited.connect(self._on_machine_edited)
        return form

    def _operation_page(self, kind):
        form = self.forms[kind] = _Form()
        form.state = form.wide(QLabel())
        form.state.setWordWrap(True)
        form.line("name", "Name:", stretch=True)
        form.choice("tool", "Tool:", (), stretch="row")
        form.pick = None
        if kind != "face":
            form.section("Geometry")
            form.geometry = QListWidget()
            form.geometry.setFixedHeight(cad.ui_px(92))
            form.geometry.setSelectionMode(QAbstractItemView.ExtendedSelection)
            form.geometry.setTextElideMode(Qt.ElideRight)
            form.geometry.itemSelectionChanged.connect(self._refresh_geometry_view)
            form.wide(form.geometry)
            if kind not in ("engrave", "laserengrave"):      # (its lines come from sketches only)
                form.pick = QPushButton({"drill": "Pick holes", "thread": "Pick holes / bosses"}.get(kind, "Pick faces / holes"))
                form.pick.setCheckable(True)
                form.pick.setToolTip("Click them in the view; a second click takes one out again" + (
                    ". A face stands for all of its upper edges" if kind == "chamfer" else ""))
                form.pick.clicked.connect(lambda on: self._set_pick("faces" if on else None))
            items = [] if form.pick is None else [form.pick]
            if kind == "thread":
                items += [_button("All threads", self._add_threads, "Every thread that is modelled in the part"),
                          _button("All of this size", lambda: self._add_holes(True), "All holes or bosses as large as the selected one")]
            else:
                form.sketch_menu = QMenu(form)
                form.sketch_menu.aboutToShow.connect(lambda f=form: self._fill_sketch_menu(f.sketch_menu))
                sketch = QPushButton("From a sketch")
                sketch.setMenu(form.sketch_menu)
                items.append(sketch)
            if kind == "chamfer":
                items.append(_button("All edges", lambda: self._use_whole("edges"),
                                     "Every upper edge of the part the tool can reach: outline, holes and pockets"))
            if kind in ("profile", "chamfer", "lasercut"):
                items.append(_button("Outline of the part", lambda: self._use_whole("outline"),
                                     "Around everything that is seen from the spindle, " + (
                                         "with all openings that go through, these first" if kind == "lasercut" else
                                         "without the holes in it")))
            if kind in ("drill", "chamfer", "lasercut"):
                items += [_button("All holes", lambda: self._add_holes(False)),
                          _button("All of this size", lambda: self._add_holes(True),
                                  "All holes as large as the selected one")]
            items.append(_button("Remove", self._remove_geometry, "Take the marked lines out"))
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(4)
            for index, button in enumerate(items):
                grid.addWidget(button, index // 2, index % 2)
            holder = QWidget()
            holder.setLayout(grid)
            form.wide(holder)
        if kind == "thread":
            form.section("Thread")
            form.choice("size", "Size:", (("As in the part", threads.AUTO), *((key, key) for key in threads.SIZES), ("Other", threads.CUSTOM)),
                        "As in the part: size, pitch and hand of the thread that is modelled there. A plain hole or boss needs a size")
            form.number("major", "Diameter:", 0.5, 500.0, " mm", 1.0, tip="The nominal one: 8 mm of an M8")
            form.number("pitch", "Pitch:", 0.1, 20.0, " mm", 0.25)
            form.choice("hand", "Hand:", (("As in the part", "auto"), ("Right", "right"), ("Left", "left")),
                        "A plain hole or boss gets a right-hand thread")
            form.number("length", "Length:", 0.0, 10000.0, " mm", 1.0, special="all of it",
                        tip="From the top; 0 = as long as the modelled thread, or the whole hole or boss")
            form.number("allowance", "Extra room:", 0.0, 5.0, " mm", 0.02, special=_AUTO, none=True,
                        tip="How much wider the thread of a hole gets, or how much thinner that of a boss (on the pitch diameter). "
                            "Automatic: the middle of the usual tolerance (6H, 6g), less what a thick tool gives by itself. Is the "
                            "screw too tight, enter some more")
            self._thread_note = form.wide(_hint())
        elif kind == "chamfer":
            form.section("Chamfer")
            form.number("width", "Width:", 0.01, 50.0, " mm", 0.1,
                        tip="Seen from above, on edges that are sharp in the part. A chamfer the part has is cut as it "
                            "is drawn. 0.1 to 0.2 mm only take the burr off")
            form.number("tip_below", "Tip below it:", 0.0, 100.0, " mm", 0.1, special=_AUTO,
                        tip="How far the tip goes below the chamfer: the cone cuts better than its very tip")
        elif kind == "engrave":
            form.section("Engraving")
            form.choice("mode", "Cut:", (("Along the lines", "line"), ("V-carve the areas", "carve")),
                        "V-carve fills closed contours, as letters: where they are wide the V-bit goes deep")
            form.choice("surface", "Engraved on:", (("Automatic", "auto"), ("Top of the part", "part"),
                                                    ("Another height", "value")),
                        "Automatic: the face the sketch lies on, else the top of the part")
            form.number("level", "Below the top:", 0.0, 10000.0, " mm", 1.0, tip="Of the part")
            form.number("depth", "Depth:", 0.01, 1000.0, " mm", 0.05, tip="Of the lines, below the engraved face")
            form.number("max_depth", "Largest depth:", 0.0, 1000.0, " mm", 0.1, special=_AUTO,
                        tip="0 = as deep as the letters are wide, as far as the tool reaches")
        if kind in LASER_KINDS:
            return self._laser_fields(form, kind)
        if kind in NEW_KINDS:
            self.__dict__.setdefault("_cone_notes", {})[kind] = form.wide(_hint())
        form.section("Cutting")
        form.number("speed", "Spindle:", 0.0, 200000.0, " rpm", 500.0, 0, special=_AUTO,
                    tip="0 = from the tool's cutting data for the material, within the machine's limits")
        if kind != "drill":
            form.number("feed", "Feed:", 0.0, 100000.0, " mm/min", 50.0, 0, special=_AUTO,
                        tip="0 = from the tool's cutting data for the material" + (
                            ". Of the middle of the tool: in a hole its teeth are much faster" if kind == "thread" else ""))
        form.number("plunge", "Feed down:", 0.0, 100000.0, " mm/min", 25.0, 0, special=_AUTO,
                    tip="0 = from the tool's cutting data for the material")
        self.__dict__.setdefault("_notes_labels", {})[kind] = form.wide(_hint())
        if kind == "thread":
            form.section("How to cut")
            form.integer("passes", "Passes:", 0, 50, "0 = as many as the material and the depth of the thread need", special=_AUTO)
            form.check("spring", "Last pass twice", "The tool gives way a little: the second time it takes the rest")
            form.choice("direction", "Direction:", (("Climb", "climb"), ("Conventional", "conventional")))
            return self._finish_page(form)
        if kind not in NEW_KINDS:                  # (theirs follows from the edges and the engraved face)
            form.section("Depth")
            form.choice("top", "Starts at:", (("Automatic", "auto"), ("Top of the stock", "stock"),
                                              ("Top of the part", "part")),
                        "Automatic: the top of the part after a Face operation, else the top of the stock")
        if kind == "face":
            form.number("depth", "Depth:", 0.0, 10000.0, " mm", 0.5, special="to the part", none=True,
                        tip="How much is taken off the stock; 0 = down to the top of the part")
        elif kind in ("profile", "pocket"):
            auto = "Through the part" if kind == "profile" else "Floor of the pocket"
            form.choice("bottom", "Ends at:", ((auto, "auto"), ("Depth", "value")),
                        "With Depth a sketch contour is also cut into the solid part, with a warning")
            form.number("depth", "Depth:", 0.0, 10000.0, " mm", 1.0, tip="Measured from the top of the part")
            form.number("extra", "Deeper by:", 0.0, 100.0, " mm", 0.1,
                        tip="Below the part when cutting through, into the board under it")
        elif kind == "drill":
            form.number("breakthrough", "Break-through:", 0.0, 100.0, " mm", 0.1,
                        tip="How far the full diameter of the drill comes out of a through hole")
            form.choice("bottom", "Sketch points:", (("As deep as the hole", "auto"), ("Depth", "value")),
                        "Circles and points of a sketch where the part has no hole need a depth; they are "
                        "drilled into the solid part then, with a warning")
            form.number("depth", "Depth:", 0.0, 10000.0, " mm", 1.0,
                        tip="Of the drill tip below the top of the part, where the part has no hole or a smaller one")
        if kind != "drill":
            form.number("stepdown", "Step down:", 0.0, 1000.0, " mm", 0.1, special=_AUTO,
                        tip="Depth of one pass; 0 = " + (
                            "a quarter of the diameter, less for a slim tip" if kind in NEW_KINDS else
                            "half the diameter, never more than the flute length"))
        if kind != "engrave":
            form.section("How to cut")
        if kind == "face":
            form.percent("stepover", "Step over:", 5.0, 100.0, "Distance of the lanes, of the diameter")
            form.choice("angle", "Direction:", (("Along X", 0), ("Along Y", 90)))
            form.choice("pattern", "Pattern:", (("Back and forth", "zigzag"), ("One way", "oneway")))
        elif kind == "profile":
            form.choice("side", "Side:", (("Outside", "outside"), ("Inside", "inside"),
                                          ("On the line", "on")))
            form.choice("direction", "Direction:", (("Climb", "climb"), ("Conventional", "conventional")))
            form.number("finish", "Finish pass:", 0.0, 100.0, " mm", 0.1, special="none",
                        tip="Left on the wall and taken off in a last pass")
            form.number("stock_to_leave", "Leave on wall:", 0.0, 100.0, " mm", 0.1)
            form.choice("entry", "Goes down:", (("On a ramp", "ramp"), ("Straight", "plunge")))
            form.number("lead", "Lead-in radius:", 0.0, 100.0, " mm", 0.5, special="none",
                        tip="The tool comes to the wall and leaves it on an arc")
            form.section("Holding tabs")
            form.integer("tabs.count", "Number:", 0, 200, "Small bridges that hold the part in the stock",
                         special="none")
            form.number("tabs.width", "Width:", 0.1, 1000.0, " mm", 0.5)
            form.number("tabs.height", "Height:", 0.05, 1000.0, " mm", 0.1,
                        tip="Above the bottom of the cut, but not counted from below the stock")
        elif kind == "pocket":
            form.choice("pattern", "Pattern:", (("Along the wall", "offset"), ("Back and forth", "zigzag")))
            form.percent("stepover", "Step over:", 5.0, 100.0, "Distance of the lanes, of the diameter")
            form.choice("direction", "Direction:", (("Climb", "climb"), ("Conventional", "conventional")))
            form.number("finish", "Finish pass:", 0.0, 100.0, " mm", 0.1, special="none",
                        tip="Left on the wall and taken off in a last pass")
            form.number("stock_to_leave", "Leave on wall:", 0.0, 100.0, " mm", 0.1)
            form.number("floor_allowance", "Leave on floor:", 0.0, 100.0, " mm", 0.1)
            form.choice("entry", "Goes down:", (("On a helix", "helix"), ("On a ramp", "ramp"),
                                                ("Straight", "plunge")))
        elif kind == "chamfer":
            form.choice("direction", "Direction:", (("Climb", "climb"), ("Conventional", "conventional")))
        elif kind == "drill":
            form.choice("cycle", "Drilling:", (("In one go", "plain"), ("Pull out fully", "peck"),
                                               ("Break the chip", "chip")),
                        "Pull out fully brings the chips out of deep holes")
            form.number("peck", "Step:", 0.0, 1000.0, " mm", 0.5, special=_AUTO, tip="0 = one diameter")
            form.number("dwell", "Wait below:", 0.0, 60.0, " s", 0.1, 2)
        return self._finish_page(form)

    def _finish_page(self, form):
        form.grid.setRowStretch(form.grid.rowCount(), 1)
        form.uid = None                            # the operation whose values the fields show
        form.edited.connect(lambda key, value: self._on_operation_edited(key, value, form.uid))
        return form

    def _laser_fields(self, form, kind):
        """The rest of the page of a laser operation"""
        cut = kind == "lasercut"
        form.section("How to cut" if cut else "Engraving")
        if cut:
            form.choice("side", "Side:", (("Outside", "outside"), ("Inside", "inside"), ("On the line", "on")),
                        "The beam runs half its width beside the contour, so the part gets the size it is drawn with. Outside: what is "
                        "inside of the contour keeps its size. Inside: the opening does")
        else:
            form.choice("mode", "Burn:", (("Along the lines", "line"), ("Fill the areas", "fill")),
                        "Fill goes line by line over closed contours, as letters")
            form.number("step", "Line distance:", 0.0, 10.0, " mm", 0.01, special=_AUTO, tip="0 = the width of the beam")
            form.choice("angle", "Direction:", (("Along X", 0), ("Along Y", 90)))
            form.number("overscan", "Run-up:", 0.0, 100.0, " mm", 0.5, special="none",
                        tip="The head goes on so far beyond every line with the laser off, so that it has its full speed where it burns")
        form.section("Power and speed")
        form.number("power", "Power:", 0.0, 100.0, " %", 5.0, 1, special=_AUTO, tip="0 = " + (
            "full power" if cut else "what this material needs at a high speed"))
        form.number("feed", "Speed:", 0.0, 100000.0, " mm/min", 50.0, 0, special=_AUTO,
                    tip="0 = a careful starting value for this laser and material" + (" and its thickness" if cut else ""))
        form.integer("passes", "Passes:", 0 if cut else 1, 100, special=_AUTO if cut else None,
                     tip="0 = from the power of the laser and the thickness" if cut else "How often the same lines are burnt")
        form.check("air", "Air assist (M8)", "Switches the air on with M8 and off with M9, for machines whose GRBL drives a pump")
        self.__dict__.setdefault("_notes_labels", {})[kind] = form.wide(_hint())
        if cut:
            form.section("Holding tabs")
            form.integer("tabs.count", "Number:", 0, 200, "Places where the laser is off, so that the part does not fall out or tip up",
                         special="none")
            form.number("tabs.width", "Width:", 0.1, 1000.0, " mm", 0.1)
        return self._finish_page(form)

    # ── status, title, saved state ────────────────────────────────────────────
    def eventFilter(self, obj, e):
        if e.type() == QEvent.KeyPress and e.key() == Qt.Key_Space:
            if e.modifiers() == Qt.NoModifier:
                self.keyPressEvent(e)
                return True
            if obj is self.tree:                   # (it would tick the operation off with Shift or Ctrl as well)
                return True
        return super().eventFilter(obj, e)

    def focusNextPrevChild(self, forward):
        """Tab goes on to the next field. When what has the focus was just disabled or hidden, the view gets it: the
        neighbour may be a button, which the next Space would press."""
        focus = self.focusWidget()
        if focus is None or not focus.isEnabled() or not focus.isVisibleTo(self):
            self.view.setFocus()
            return True
        return super().focusNextPrevChild(forward)

    def keyPressEvent(self, e):
        """Space plays. No shortcut: a field or a button that has the focus takes the key first and it does not get
        here."""
        if e.key() == Qt.Key_Space and e.modifiers() == Qt.NoModifier:
            e.accept()
            if not e.isAutoRepeat():
                self._play_pause()
            return
        super().keyPressEvent(e)

    def event(self, e):
        # parts may have been edited in the main window meanwhile: refresh the Outdated markers
        if e.type() == QEvent.WindowActivate and getattr(self, "_ready", False) and self._worker is None:
            before = (dict(self._status), dict(self._sketch_state))
            self._refresh_status()
            if (self._status, self._sketch_state) != before:
                self._rebuild_tree()
                self._show_page()
                self._refresh_messages()
        return super().event(e)

    def _refresh_status(self):
        objects = self._window.state["objects"]
        self._status = {}
        for component in self.job["components"]:
            try:
                status = cad.assembly_component_status(component, objects)
            except Exception as ex:                # never let a strange source block the window
                cad._dbg(f"CAM source status failed: {ex}")
                status = "missing"
            self._status[id(component)] = status
        self._sketch_state = {}
        engraved = {ref["name"] for op in self.job["operations"] if op["kind"] == "engrave" for ref in op["geometry"]}
        for sketch in self.job["sketches"]:
            live = self._live_sketch(sketch)
            if sketch.get("damaged"):
                state = "damaged"
            elif live is None:
                state = "missing"
            else:
                try:
                    # (a copy made by version 1 does not know the open lines: Update brings them)
                    whole = "chains" in sketch or sketch["name"] not in engraved
                    state = "ok" if whole and sketch_matches(sketch, live) else "outdated"
                except Exception as ex:
                    cad._dbg(f"CAM sketch status failed: {ex}")
                    state = "outdated"
            self._sketch_state[sketch["name"]] = state

    def _live_sketch(self, sketch):
        """The project's sketch a sketch of the job was made from, or None. Of several with one name
        it is the one that is still the same."""
        found = [entry for entry in self._window.state["objects"]
                 if entry.get("type") == "sketch" and entry.get("name") == sketch["name"]]
        if len(found) > 1:
            for entry in found:
                try:
                    if sketch_matches(sketch, entry):
                        return entry
                except Exception as ex:
                    cad._dbg(f"CAM sketch {sketch['name']}: {ex}")
        return found[0] if found else None

    def _several(self, name, kind):
        """Text when more than one object of the project has the name a source is known by."""
        of_kind = cad._assembly_is_solid if kind == "part" else lambda entry: entry.get("type") == "sketch"
        count = sum(entry.get("name") == name and of_kind(entry) for entry in self._window.state["objects"])
        return "" if count < 2 else (f"{count} {'sketches' if kind == 'sketch' else 'parts'} of the project are "
                                     f"called '{name}': give them different names")

    def names_changed(self):
        """Parts or sketches of the job were renamed in the main window."""
        self._geometry = self._geometry_key = None    # (it finds the parts of picked faces by name)
        self._reset_history()                  # the older undo steps name objects that are gone
        self._refresh_all()

    def _set_status(self, text):
        self.status.setText(text)
        if text:
            cad.log_action(f"CAM: {text}")

    def _job_title(self):
        entry = self._window._bound_cam_entry()
        return entry["name"] if entry is not None else "Untitled"

    def _update_title(self):
        self.setWindowTitle(f"CAM — {self._job_title()}" + (" *" if self._differs_from_saved() else ""))

    def commit_field(self):
        """Take over a value that is still being typed, before anything else happens to the job."""
        focus = self.focusWidget()
        if isinstance(focus, QAbstractSpinBox):
            focus.interpretText()
        elif isinstance(focus, QLineEdit):
            focus.editingFinished.emit()

    def has_unsaved_changes(self):
        self.commit_field()
        return self._differs_from_saved()

    def _differs_from_saved(self):
        saved = self._window._cam_saved
        return saved is None or state_key(job_state(self.job)) != state_key(saved)

    def _mark_saved(self):
        self._window._cam_saved = job_state(self.job)
        self._update_title()

    def _confirm_close(self):
        if getattr(self, "_force_close", False) or not self.has_unsaved_changes():
            return True
        answer = QMessageBox.question(
            self, "Unsaved CAM job", f"The CAM job '{self._job_title()}' has unsaved changes. Save them?\n\n"
            "Discard returns the job to its last saved state.",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if answer == QMessageBox.Save:
            return self._save()
        if answer == QMessageBox.Discard:
            saved = self._window._cam_saved
            self.job.clear(); self.job.update(job_state(saved))
            return True
        return False

    def reject(self):
        """Esc takes back a value that is still being typed, or ends picking. It does not close the
        window: the toolpaths would be gone with it. (Close, Ctrl+W and the title bar go through
        close(), which asks about unsaved changes.)"""
        if getattr(self, "_in_close", False):
            super().reject()
            return
        focus = self.focusWidget()
        if focus is not None and self.pages.isAncestorOf(focus):
            self._show_page()                      # the values of the job again
            self.view.setFocus()
        elif self._pick is not None:
            self._set_pick(None)

    def closeEvent(self, e):
        self._after = ""                           # an export that waits for the check ends here
        self._pause()
        if not self._confirm_close():
            e.ignore()
            return
        self._program_timer.stop()
        self._edge_timer.stop()
        self._drop_worker()
        self._drop_play()
        worker, self._edge_worker = self._edge_worker, None
        if worker is not None:                     # (a thread must not outlive its object)
            worker.blockSignals(True)
            worker.wait()
        for component in self.job["components"]:      # GL buffers belong to this window's view
            for body in component["bodies"]:
                body.pop("_render", None)
        self._in_close = True
        try:
            super().closeEvent(e)
        finally:
            self._in_close = False

    def _drop_worker(self):
        """Stop the calculation and forget it: what it still sends, or has sent already, belongs to
        a job that is not shown any more (see _on_done), and no export follows it."""
        worker, self._worker, self._after, self._running_key = self._worker, None, "", None
        if worker is None:
            return
        worker.blockSignals(True)
        worker.cancel()
        worker.wait()
        worker.deleteLater()
        self._set_running(False)

    # ── history (undo / redo) ─────────────────────────────────────────────────
    def _reset_history(self):
        state = job_state(self.job)
        self._history, self._history_index = [(state, state_key(state))], 0
        self._update_history_actions()

    def _update_history_actions(self):
        idle = self._worker is None
        self.act_undo.setEnabled(idle and self._history_index > 0)
        self.act_redo.setEnabled(idle and 0 <= self._history_index < len(self._history) - 1)

    def _changed(self):
        """After every change of the job: undo step, title, and what is outdated now."""
        if not self._restoring:
            drop_unused(self.job)
            if self._ready:
                state = job_state(self.job)
                key = state_key(state)
                if key != self._history[self._history_index][1]:
                    del self._history[self._history_index + 1:]
                    self._history.append((state, key))
                    self._history_index += 1
                    if len(self._history) > 50:
                        del self._history[0]
                        self._history_index -= 1
                self._update_history_actions()
        self._update_title()
        self._refresh_results()

    def _restore_history(self, index, verb):
        self._restoring = True
        try:
            self._history_index = index
            self._set_pick(None)
            self._picked = []                      # (the part may lie on another side now)
            self.job.clear(); self.job.update(job_state(self._history[index][0]))   # (a copy)
            self._refresh_all()
            self._update_title()
            self._set_status(f"{verb} job change")
        finally:
            self._restoring = False
        self._update_history_actions()

    def _undo(self):
        if self._history_index > 0 and self._worker is None:
            self._restore_history(self._history_index - 1, "Undid")

    def _redo(self):
        if self._history_index < len(self._history) - 1 and self._worker is None:
            self._restore_history(self._history_index + 1, "Redid")

    # ── scene and explorer ────────────────────────────────────────────────────
    def _refresh_all(self):
        if self._selected_exists() is False:
            self._selected = "stock"
        self._refresh_status()
        self._rebuild_scene()
        self._refresh_keys()
        self._rebuild_tree()
        self._refresh_setup_view()
        self._show_page()
        self._refresh_results()

    def _selected_exists(self):
        if self._selected.startswith("part:"):
            return int(self._selected[5:]) < len(self.job["components"])
        if self._selected.startswith("op:"):
            return self._operation() is not None
        if self._selected.startswith("clamp:"):
            return self._clamp() is not None
        return self._selected != "program" or bool(self.job.get("program"))

    def _clamp(self, key=None):
        """The clamp of a row of the explorer (the selected one), or None."""
        key = self._selected if key is None else key
        return next((clamp for clamp in self.job["setup"]["clamps"] if key == f"clamp:{clamp['uid']}"), None)

    def _operation(self):
        """The selected operation, or None."""
        return job_operation(self.job, self._selected[3:]) if self._selected.startswith("op:") else None

    def _component(self):
        index = int(self._selected[5:]) if self._selected.startswith("part:") else -1
        return self.job["components"][index] if 0 <= index < len(self.job["components"]) else None

    def _rebuild_scene(self):
        """The bodies as the spindle sees them: turned into setup coordinates."""
        axes, keep = job_axes(self.job), []
        for component in self.job["components"]:
            for index, body in enumerate(component["bodies"]):
                if body.get("fused"):              # contained in a Bridge of the same part
                    continue
                entry = body.setdefault("_render", {"type": "extrusion", "parent": None})
                key = (self.job["setup"]["up"], self.job["setup"]["turn"], id(body["vertices"]))
                if entry.get("_cam_key") != key:
                    placed = np.asarray(body["vertices"], float) @ axes.T
                    entry["solid"] = ([tuple(point) for point in placed.tolist()], body["triangles"])
                    entry["_cam_key"] = key
                    for name in cad._ASSEMBLY_CACHE_KEYS:
                        entry.pop(name, None)
                color = tuple(0.35 * c + 0.65 * g for c, g in zip(body["color"], PART_COLOR))
                entry.update(name=body["name"], opacity=1.0, color=color, faces=body["faces"],
                             visible=component["visible"], _cam_body=(component["name"], index))
                keep.append(entry)
        kept = {id(entry) for entry in keep}
        for entry in self._scene:
            if id(entry) not in kept:
                self.view.release_buffers(entry)
        self._scene = keep
        self._view_state["objects"][:] = keep         # in place: the view holds this list
        self.view.update()

    def _origin_point(self):
        """The work zero in setup coordinates, or None without a part."""
        box = job_stock_box(self.job)
        if box is None:
            return None
        return np.asarray(gcode.stock_origin(self.job, box[0], box[1]), float)

    def _refresh_setup_view(self):
        box = job_stock_box(self.job)
        self.view.stock = box if self.act_show_stock.isChecked() else None
        shown = [] if box is None else self.job["setup"]["clamps"]
        self.view.clamps = [
            (clamps.outline(clamp, *box), (solid[0][2], solid[1][2]),
             (1.0, 0.36, 0.33) if clamp["uid"] in self._hit_clamps else (0.45, 0.85, 1.0) if self._selected == f"clamp:{clamp['uid']}"
             else (0.72, 0.62, 0.95))
            for clamp in shown if clamp["enabled"] for solid in [clamps.solid(clamp, *box)]]
        origin = self._origin_point()
        self.view.work_origin = origin
        self.view.labels = [] if origin is None else \
            [(origin, "  " + self.job["setup"]["origin"]["wcs"], (1.0, 0.92, 0.65))]
        self.view.update()

    def _operation_state(self, op):
        """("none" | "outdated" | "error" | "ok" | "off", text for the explorer)"""
        toolpath = self._results.get(op["uid"])
        if toolpath is None:
            return ("none", "not calculated") if op["enabled"] else ("off", "off")
        if toolpath.get("key") != self._keys.get(op["uid"]):
            return "outdated", "outdated"
        if any(message[0] == "error" for message in toolpath["messages"]) or not toolpath["moves"]:
            return "error", "error"
        seconds = self._op_times.get(op["uid"])
        text = "calculated" if seconds is None else format_time(seconds)
        if any(message[0] == "warning" for message in toolpath["messages"]):
            text += "  ⚠"
        return "ok", text

    def _rebuild_tree(self):
        setup, box = self.job["setup"], job_stock_box(self.job)
        self._loading = True
        try:
            self.tree.clear()
            def add(parent, text, key, checked=None, color=None, tip=""):
                item = QTreeWidgetItem([text])
                item.setData(0, Qt.UserRole, key)
                if checked is not None:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
                if color:
                    item.setForeground(0, QBrush(QColor(color)))
                item.setToolTip(0, tip or text)
                parent.addTopLevelItem(item) if parent is self.tree else parent.addChild(item)
                if key == self._selected:
                    self.tree.setCurrentItem(item)
                return item
            program = self.job.get("program")
            if program:
                add(self.tree, f"G-code   {program['name']}", "program", tip=program["path"] or program["name"])
            group = add(self.tree, "Part" if self.job["components"] else
                        "Part  (none, import one to compare)" if program else "Part  (import one)", "parts")
            for index, component in enumerate(self.job["components"]):
                suffix, color = {"ok": ("", None), "outdated": ("   (outdated)", WARNING_COLOR),
                                 "missing": ("   (source missing)", ERROR_COLOR)}[
                    self._status.get(id(component), "ok")]
                add(group, component["name"] + suffix, f"part:{index}", component["visible"], color)
            size = "" if box is None else "   " + " × ".join(f"{v:.4g}" for v in box[1] - box[0]) + " mm"
            add(self.tree, f"Stock{size}", "stock",
                tip=f"{self.job['material']}{size}, {setup['up'].replace('-', '−')} looks to the spindle")
            add(self.tree, "Work origin   " + ("zero point of the file" if own_stock(self.job) else self._origin_text()), "origin")
            held = setup["clamps"]
            group = add(self.tree, "Clamps" if held else "Clamps  (none entered)", "clamps")
            for clamp in held:
                add(group, f"{clamp['name']}   {clamp['height']:+g} mm".replace("-", "−"), f"clamp:{clamp['uid']}", clamp["enabled"],
                    None if clamp["enabled"] else "#858b95", f"{clamp['name']}: its top {clamp['height']:g} mm above the stock")
            add(self.tree, f"Machine   {self.job['machine']['name']}", "machine")
            group = add(self.tree, "Operations" if self.job["operations"] else "Operations  (none yet)",
                        "operations")
            self._operation_items = {}
            for op in self.job["operations"]:
                item = add(group, "", f"op:{op['uid']}", op["enabled"])
                self._operation_items[op["uid"]] = item
            self._refresh_operation_items()
            self.tree.expandAll()
        finally:
            self._loading = False
        self._update_buttons()

    def _refresh_operation_items(self):
        colors = {"none": HINT_COLOR, "off": "#858b95", "outdated": WARNING_COLOR, "error": ERROR_COLOR,
                  "ok": "#e2e5e9"}
        loading, self._loading = self._loading, True
        try:
            for op in self.job["operations"]:
                item = self._operation_items.get(op["uid"])
                if item is None:
                    continue
                state, text = self._operation_state(op)
                tool = job_tool(self.job, op["tool"])
                tool_text = "no tool" if tool is None else f"T{tool['number']} {tool['power']:g} W" if tool["kind"] == "laser" \
                    else f"Ø {tool['diameter']:g}" + "?" * op["guessed"] \
                    if op["kind"] == READ_KIND else f"T{tool['number']} Ø {tool['diameter']:g}"
                item.setText(0, f"{op['name']}   {tool_text}   ({text})")
                item.setToolTip(0, item.text(0))
                item.setForeground(0, QBrush(QColor(colors[state])))
        finally:
            self._loading = loading

    def _origin_text(self):
        origin = self.job["setup"]["origin"]
        words = [{"point": "point"}.get(origin[axis], origin[axis]) for axis in "xyz"]
        return f"{origin['wcs']} · " + ("picked point" if words == ["point"] * 3 else ", ".join(words))

    def _on_tree_selection(self):
        if not self._loading:
            item = self.tree.currentItem()
            key = item.data(0, Qt.UserRole) if item is not None else None
            if key:
                self._select(key, update_tree=False)

    def _on_tree_item_changed(self, item, _column):
        if self._loading:
            return
        key, on = item.data(0, Qt.UserRole), item.checkState(0) == Qt.Checked
        if key.startswith("part:"):
            self._show_parts([self.job["components"][int(key[5:])]], on)
            self._rebuild_scene()
            self._refresh_setup_view()
        elif key.startswith("op:"):
            job_operation(self.job, key[3:])["enabled"] = on
        elif key.startswith("clamp:"):
            self._clamp(key)["enabled"] = on
            self._refresh_setup_view()
        self._changed()
        QTimer.singleShot(0, self._rebuild_tree)       # (not while the tree handles the click)

    def _select(self, key, update_tree=True):
        self.commit_field()
        if self._pick == "origin" and key != "origin":
            self._set_pick(None)
        self._selected = key
        component = self._component()
        self._view_state["selected_entry_ids"] = {id(body["_render"]) for body in component["bodies"]
                                                  if "_render" in body} if component is not None else set()
        if update_tree:
            self._rebuild_tree()
        self._update_buttons()
        self._show_page()
        if self.job["setup"]["clamps"]:
            self._refresh_setup_view()             # (the selected clamp has a colour of its own)
        self.view.update()

    def _update_buttons(self):
        op, idle = self._operation(), self._worker is None
        read = bool(self.job.get("program"))       # (a file of another program is only looked at)
        for act in (self.act_pick, *self._add_actions, self.act_export, self.act_sheet):
            act.setEnabled(idle and not read)
        only = self.job["machine"]["kind"] == "laser"
        for kind, act in zip(OPERATION_KINDS, self._add_actions):
            if only and kind not in LASER_KINDS:
                act.setEnabled(False)              # (the machine page says what it is)
        if read:
            op = None
        order = [other["uid"] for other in self.job["operations"]]
        place = order.index(op["uid"]) if op is not None else -1
        self.btn_up.setEnabled(idle and place > 0)
        self.btn_down.setEnabled(idle and 0 <= place < len(order) - 1)
        self.btn_duplicate.setEnabled(idle and op is not None)
        removable = idle and (op is not None or self._component() is not None or self._clamp() is not None)
        self.btn_remove.setEnabled(removable)
        self.act_remove.setEnabled(removable)

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None or self._worker is not None:
            return
        self.tree.setCurrentItem(item)
        menu = QMenu(self)
        op = self._operation()
        if op is not None:
            for text, slot, button in (("Move up", lambda: self._move_operation(-1), self.btn_up),
                                       ("Move down", lambda: self._move_operation(1), self.btn_down),
                                       ("Duplicate", self._duplicate_operation, self.btn_duplicate),
                                       ("Remove", self._remove_selected, self.btn_remove)):
                menu.addAction(text, slot).setEnabled(button.isEnabled())
        elif self._component() is not None:
            menu.addAction("Update", self._update_selected)
            menu.addAction("Remove", self._remove_selected)
        elif self._selected == "clamps" or self._clamp() is not None:
            menu.addAction("Add a clamp", lambda: self._add_clamp("box"))
            menu.addAction("Add a screw", lambda: self._add_clamp("round"))
            if self._clamp() is not None:
                menu.addAction("Remove", self._remove_selected)
        if menu.actions():
            menu.exec_(self.tree.viewport().mapToGlobal(pos))

    def _on_body_clicked(self, entry):
        if self._pick is not None or self.view.part_hidden() or entry is None or "_cam_body" not in entry or self._worker is not None:
            return
        name = entry["_cam_body"][0]
        self._select(f"part:{next(i for i, c in enumerate(self.job['components']) if c['name'] == name)}")

    def _show_parts(self, components, on):
        """Shows or hides parts. The depth of a sketch counts from the top of the visible ones."""
        before = self._parts_below()
        for component in components:
            component["visible"] = on
        note = self._shifted_note(self._mark_shifted(before)).strip()
        if note:
            self._set_status(note)

    def _show_all(self):
        self._show_parts(self.job["components"], True)
        self._refresh_all()
        self._changed()
        self.view.fit_all()

    # ── property pages: show and take over ────────────────────────────────────
    def _show_page(self):
        op, component = self._operation(), self._component()
        name = op["kind"] if op is not None else "part" if component is not None else \
            "clamp" if self._clamp() is not None else \
            self._selected if self._selected in ("stock", "origin", "machine", "clamps") or \
            self._selected == "program" and self.job.get("program") else "none"
        focus, index = self.focusWidget(), self._page_index[name]
        if index != self.pages.currentIndex() and focus is not None and self.pages.isAncestorOf(focus):
            self.view.setFocus()                   # (else the first field or button of the new page would get it)
        self.pages.setCurrentIndex(index)
        if name == "part":
            self._show_part(component)
        elif name == "stock":
            self._show_stock()
        elif name == "origin":
            self._show_origin()
        elif name in ("clamp", "clamps"):
            self._show_clamps()
        elif name == "machine":
            self._show_machine()
        elif name == "program":
            self._show_file()
        elif op is not None:
            self._show_operation(op)
        self._refresh_geometry_view()

    def _show_part(self, component):
        axes = job_axes(self.job)
        points = [np.asarray(body["vertices"], float) @ axes.T for body in component["bodies"]
                  if len(body["vertices"])]
        size = np.max([p.max(0) for p in points], axis=0) - np.min([p.min(0) for p in points], axis=0) \
            if points else np.zeros(3)
        status = self._status.get(id(component), "ok")
        source = f"project object '{component.get('source_name')}'" if component["kind"] == "project" \
            else component.get("path") or "file"
        state = {"ok": f"<span style='color:{OK_COLOR}'>up to date</span>",
                 "outdated": f"<span style='color:{WARNING_COLOR}'>the source has changed — Update</span>",
                 "missing": f"<span style='color:{ERROR_COLOR}'>the source is missing</span>"}[status]
        escape = lambda text: str(text).replace("&", "&amp;").replace("<", "&lt;")
        self.lbl_part.setText(f"<b>{escape(component['name'])}</b><br>{size[0]:.3f} × {size[1]:.3f} × "
                              f"{size[2]:.3f} mm on the table<br>from {escape(source)}<br>{state}")
        if component["kind"] == "project" or component.get("file_root") is not None:
            place = "The part keeps the coordinates it has in the project."
        elif component.get("file_coordinates"):
            place = "The part keeps the coordinates of its file. Sketches of the project have to fit to them."
        else:
            place = "This part was imported by an older version: the middle of its box lies at the zero point of the " \
                    "project, also after Update. Import the file again to get the coordinates of the file."
        self.lbl_part_place.setText(place + " Which side looks to the spindle is set under Stock.")

    def _show_file(self):
        program, form = self.job["program"], self.forms["program"]
        read = read_program(self.job)
        low, high = read.bounds(True) or (None, None)
        escape = lambda text: str(text).replace("&", "&amp;").replace("<", "&lt;")
        self.lbl_file.setText(f"<b>{escape(program['name'])}</b><br>{read.lines} lines, {len(read.moves)} moves<br>" +
                              ("cuts nothing<br>" if low is None else "cuts from " + ", ".join(f"{axis} {v:.2f}" for axis, v in zip("XY", low)) + " to " +
                              ", ".join(f"{axis} {v:.2f}" for axis, v in zip("XY", high)) + f" mm, down to Z {low[2]:.2f}<br>") +
                              ("in inches, shown in mm" if read.inches else "in mm") +
                              ("" if read.named else f" <span style='color:{WARNING_COLOR}'>(not written in the file)</span>"))
        form.load({"unit": read.inches})
        form.fields["unit"][1].setEnabled(not read.named)
        self.btn_read_again.setEnabled(bool(program["path"]))

    def _show_stock(self):
        form, job, own = self.forms["stock"], self.job, own_stock(self.job)
        read = bool(job.get("program"))
        form.show_rows({**{key: not own for key in ("place", "setup.up", "setup.turn", *(f"margin{i}" for i in range(6)))},
                        **{key: not read for key in ("material", "heights", "setup.clearance", "setup.retract", "clamps")},
                        **{key: not read and job["machine"]["kind"] != "laser" for key in (
                            "heights", "setup.clearance", "setup.retract", "clamps")},
                        "fit": own, **{f"box{end}{axis}": own for end in range(2) for axis in range(3)}})
        if own:
            box = job["program"]["box"]
            form.load({**{f"box{end}{axis}": box[end][axis] for end in range(2) for axis in range(3)}})
            self.lbl_stock.setText("Stock " + " × ".join(f"{b - a:.2f}" for a, b in zip(*box)) + " mm. The numbers count from the "
                                   "zero point of the file.")
            return
        self._keep_choice(form, "material", job["material"], MATERIALS)
        self.lbl_clamps.setText(self._clamp_text())
        form.load(dict(job, **{f"margin{i}": v for i, v in enumerate(job["setup"]["stock"]["margin"])}))
        box = job_stock_box(job)
        if box is None:
            self.lbl_stock.setText("Import a part first; the stock is its box and what you add on each side.")
        else:
            size, part = box[1] - box[0], job_part_box(job)
            part = part[1] - part[0]
            self.lbl_stock.setText(f"Stock {size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f} mm, part "
                                   f"{part[0]:.2f} × {part[1]:.2f} × {part[2]:.2f} mm")

    def _show_clamps(self):
        job, clamp = self.job, self._clamp()
        beam, read = job["machine"]["kind"] == "laser", bool(job.get("program"))
        needed = None if beam or read else clamps.needed_clearance(job)
        for button in (self.btn_raise, self.btn_raise_too):
            button.setVisible(needed is not None)
            if needed is not None:
                button.setText(f"Set Clearance to {needed:g} mm")
        high = "" if needed is None else (f" The ways to and between the operations run only {job['setup']['clearance']:g} mm above the stock "
                                          "(Clearance): too low for the highest clamp.")
        if clamp is None:
            for button in (self.btn_add_clamp, self.btn_add_screw):
                button.setEnabled(job_stock_box(job) is not None)
            self.lbl_clamps_page.setText(
                "Enter what holds the stock, then the check (F6) tells when " + ("the laser burns a clamp or its head comes near one." if beam else
                "a tool or its holder hits a clamp, also in a rapid move.") + " What is not entered here, nobody knows." + high)
            return
        form = self.forms["clamp"]
        form.load(clamp)
        around = clamp["shape"] == "round"
        for key, text, tip in (("x", "Middle  X:" if around else "Left edge  X:", "from the left edge of the stock to the right"),
                               ("y", "Middle  Y:" if around else "Front edge  Y:", "from the front edge of the stock to the back"),
                               ("width", "Diameter:" if around else "Size in X:", "")):
            for index, widget in enumerate(form._rows[key]):
                if not index:
                    widget.setText(text)
                widget.setToolTip(f"Measured {tip}. Negative: it begins beside the stock" if tip else "With head or washer" * around)
        form.show_rows({"depth": not around})
        self.lbl_clamp.setText("X and Y count from the left front corner of the stock, whatever the work origin is. Measure it on the machine: "
                               "the check is only as good as these numbers." + high)

    def _add_clamp(self, shape):
        box = job_stock_box(self.job)
        if self._worker is not None or box is None:
            return
        clamp = dict(clamps.new_clamp(self.job, box[1] - box[0], shape), uid=new_uid())
        self.job["setup"]["clamps"].append(clamp)
        self._selected = f"clamp:{clamp['uid']}"
        self._after_clamp_change(f"Added {clamp['name']}: enter where it stands and how high it is")

    def _on_clamp_edited(self, key, value):
        clamp = self._clamp()
        if clamp is None:
            return
        if key == "shape":
            clamps.set_shape(clamp, value)
        elif key == "name":
            names = {other["name"] for other in self.job["setup"]["clamps"] if other is not clamp}
            if value and value not in names:
                clamp["name"] = value
        else:
            clamp[key] = value
        self._after_clamp_change()

    def _after_clamp_change(self, status=""):
        self._refresh_setup_view()
        self._changed()
        self._rebuild_tree()
        self._show_page()
        if status:
            self._set_status(status)

    def _raise_clearance(self):
        needed = clamps.needed_clearance(self.job)
        if needed is not None and self._worker is None:
            self.job["setup"]["clearance"] = needed
            self._after_setup_change()
            self._set_status(f"Clearance is {needed:g} mm now: Generate (F5) calculates the toolpaths again")

    def _clamp_text(self):
        setup = self.job["setup"]
        if clamps.known(self.job):
            return (f"The check looks whether a tool hits one of the {len(clamps.known(self.job))} clamps entered under Clamps. Others are "
                    f"not known. Inside an operation rapid moves run only {min(setup['retract'], setup['clearance']):g} mm above the "
                    "stock (Retract).")
        return (f"Clamps and screws are not known to the program. Inside an operation rapid moves run only "
                f"{min(setup['retract'], setup['clearance']):g} mm above the stock (Retract): nothing higher than that "
                "may stand where the tool passes, also between two holes or pockets. Enter them under Clamps to have them checked.")

    @staticmethod
    def _keep_choice(form, key, value, known):
        """A value of the job the program does not know itself gets a line of its own."""
        combo = form.fields[key][1]
        form._loading = True
        try:
            while combo.count() > len(known):
                combo.removeItem(combo.count() - 1)
            if value not in known:
                combo.addItem(f"{value} (this job)")
                combo.setItemData(combo.count() - 1, value, Qt.UserRole)
        finally:
            form._loading = False

    def _fit_stock(self):
        if self._worker is None and own_stock(self.job):
            guess_stock(self.job)
            self.job["program"]["guessed"] = False    # (it was asked for)
            self._after_setup_change()

    def _on_stock_edited(self, key, value):
        job, setup = self.job, self.job["setup"]
        if key.startswith("box"):
            end, axis = int(key[3]), int(key[4])
            box = [list(corner) for corner in job["program"]["box"]]
            box[end][axis] = min(value, box[1][axis] - 0.1) if end == 0 else max(value, box[0][axis] + 0.1)
            job["program"].update(box=box, guessed=False)
            self._after_setup_change()
            return
        turned = key in ("setup.up", "setup.turn")
        if turned:
            up = value if key == "setup.up" else setup["up"]
            if up != setup["up"]:                  # what is on top now is compared again when it comes back
                mark_shifted(job, None, self._parts_below()[1])
            lost = turn_setup(job, up, value if key == "setup.turn" else setup["turn"])
            shifted = self._mark_shifted((None, {})) if any(
                entry["source"] == "part" and entry["up"] == up for op in job["operations"]
                for entry in op.get("confirmed") or ()) else []
            self._picked = []
            cuts = [op["name"] for op in own_depth_operations(job) if TURNED in (op.get("moved") or {})]
            notes = [f"{lost} picked hole(s) now stand across the spindle: pick others"] * bool(lost) + \
                [f"{', '.join(cuts)} cut{'s' * (len(cuts) == 1)} a sketch to {'its' if len(cuts) == 1 else 'their'} own "
                 f"depth, now from the side {setup['up']}: untick what does not belong to this side"] * bool(cuts)
            notes += ["check the clamps, they have not moved with the part"] * bool(setup["clamps"])
            self._set_status(("   ".join(notes) if notes else f"{setup['up']} looks to the spindle now") +
                             self._shifted_note(shifted))
        elif key == "material":
            old, job["material"] = job["material"], value
            for op in job["operations"]:
                self._follow_stepdown(op, job_tool(job, op["tool"]), old)
        elif key.startswith("margin"):
            setup["stock"]["margin"][int(key[6:])] = value
        else:
            setup[key.split(".")[1]] = value
        if turned:
            self._rebuild_scene()
        self._after_setup_change()
        if key.startswith("margin") and setup["clamps"]:
            self._set_status("The stock has changed: check the places of the clamps, they count from its left front corner")
        if turned:
            self.view.fit_all()

    def _after_setup_change(self):
        fit_clearance(self.job)
        self._refresh_setup_view()
        self._changed()
        self._rebuild_tree()
        self._show_page()

    def _show_origin(self):
        origin = self.job["setup"]["origin"]
        form = self.forms["origin"]
        form.load(dict(origin, **{f"point{i}": v for i, v in enumerate(origin["point"])}))
        used, own = [origin[axis] == "point" for axis in "xyz"], own_stock(self.job)
        form.show_rows({**{f"point{i}": on and not own for i, on in enumerate(used)}, "x": not own, "y": not own, "z": not own,
                        "wcs": not own, "hint": not own})
        self.btn_pick_origin.setVisible(not own)
        self.btn_pick_origin.setEnabled(bool(self.job["components"]))
        zero = self._origin_point()
        box = job_stock_box(self.job)
        if zero is None:
            self.lbl_origin.setText("")
            return
        low, high = box[0] - zero, box[1] - zero
        self.lbl_origin.setText(("The zero point is that of the file. " if own else "") + "The stock then reaches from " + ", ".join(
            f"{axis} {a:.2f}" for axis, a in zip("XYZ", low)) + " to " + ", ".join(
            f"{axis} {b:.2f}" for axis, b in zip("XYZ", high)) + " mm.")

    def _on_origin_edited(self, key, value):
        origin = self.job["setup"]["origin"]
        if key.startswith("point"):
            origin["point"][int(key[5:])] = value
        else:
            zero = self._origin_point()
            if value == "point" and zero is not None and origin[key] != "point":
                # starts where the zero is now instead of jumping to an old point
                origin["point"]["xyz".index(key)] = round(float(zero["xyz".index(key)]), 6)
            origin[key] = value
        self._after_setup_change()

    def _machines(self):
        """The library's machines; the job's own copy stands for the one with its uid."""
        machine = self.job["machine"]
        out = [machine if other["uid"] == machine["uid"] else other for other in LIBRARY["machines"]]
        return out if any(other is machine for other in out) else out + [machine]

    def _show_machine(self):
        form, job = self.forms["machine"], self.job
        combo, machines = form.fields["machine"][1], self._machines()
        form._loading = True
        try:
            combo.clear()
            for machine in machines:
                combo.addItem(machine["name"])
                combo.setItemData(combo.count() - 1, machine["uid"], Qt.UserRole)
        finally:
            form._loading = False
        change = job["output"]["tool_change"]
        form.load({"machine": job["machine"]["uid"], "split": job["output"]["split"],
                   "comments": job["output"]["comments"], "sheet": job["output"]["sheet"],
                   "change": change is not None,
                   "change_x": change[0] if change else 0.0, "change_y": change[1] if change else 0.0})
        machine = job["machine"]
        beam = f"laser with $30={machine['laser_s']:g}" if laser.has_laser(machine) else ""
        if machine["kind"] == "laser":
            self.lbl_machine.setText(" × ".join(f"{v:g}" for v in machine["travel"][:2]) + f" mm travel, {beam}, speed up to "
                                     f"{machine['max_feed']:g} mm/min. It needs GRBL's laser mode ($32=1).")
        else:
            self.lbl_machine.setText(
                " × ".join(f"{v:g}" for v in machine["travel"]) + f" mm travel, spindle {machine['min_speed']:g} … "
                f"{machine['max_speed']:g} rpm, feed up to {machine['max_feed']:g} mm/min, down "
                f"{machine['max_plunge']:g} mm/min" + (
                    f". A {beam}, its beam {machine['laser_offset'][0]:g} / {machine['laser_offset'][1]:g} mm (X / Y) beside the "
                    "spindle: $32=1 for its files, $32=0 for milling." if beam else ""))
        pause = job["output"]["split"] == "pause"
        self.lbl_split.setText(
            "The program stops (M0) for every new tool. GRBL does not let you jog during M0, so Z can not be "
            "set again for the new tool: only for tools with stops at one length, or a sender that can do it."
            if pause else "After each file: change the tool, set Z zero again (X and Y stay), then run the "
                          "next file. This is the safe way with GRBL.")
        self.lbl_zero.setText(self._zero_height_text())
        self.lbl_zero.setVisible(bool(self.lbl_zero.text()))
        mill = machine["kind"] != "laser"
        self.lbl_split.setVisible(mill)
        pause = pause and mill
        form.show_rows({"split": mill, "change": pause, "change_x": pause and change is not None,
                        "change_y": pause and change is not None})

    def _zero_height_text(self):
        """Where Z zero is for every tool when the program needs more than one; "" for one tool."""
        operations, setup = enabled_operations(self.job), self.job["setup"]
        operations = [op for op in operations if op["kind"] not in LASER_KINDS]        # (the laser has no Z)
        if len({op["tool"] for op in operations}) < 2:
            return ""
        text = ("Several tools: set Z zero for EVERY tool at the SAME height as for the first one, that is "
                f"{gcode.zero_place(self.job)}.")
        if setup["origin"]["z"] == "top" and any(op["kind"] == "face" for op in operations):
            text += (" The Face operation mills this surface away: do not call the milled surface 0 for the next tools. "
                     "Each file says at its start at which Z it is; or choose the bottom of the stock as Z zero, "
                     "which stays.")
        return text

    def _on_machine_edited(self, key, value):
        output, form = self.job["output"], self.forms["machine"]
        if key == "machine":
            machine = next((m for m in self._machines() if m["uid"] == value), None)
            if machine is not None:
                before, self.job["machine"] = self.job["machine"]["kind"], copy.deepcopy(machine)
                self._suit_machine(before)
                remember("machine", value)            # new jobs start with it
        elif key in ("split", "comments", "sheet"):
            output[key] = value
        else:
            fields = form.fields
            output["tool_change"] = [fields["change_x"][1].value(), fields["change_y"][1].value()] \
                if fields["change"][1].isChecked() else None
        self._after_setup_change()

    def _suit_machine(self, before):
        """The values of an empty job that belong to the kind of its machine"""
        if suit_machine(self.job, before):
            self._set_status(f"Set for this machine: {self.job['material']}, "
                             f"{self.job['setup']['stock']['margin'][5]:g} mm of stock above the part — see Stock")

    def _tool_choices(self, kind):
        """The job's own tools of the right type, then those of the library it does not have. kind: also the
        whole operation (a V-carve does not take every tool of an engraving)."""
        fits = (lambda tool: tool["kind"] != "laser") if (kind["kind"] if isinstance(kind, dict) else kind) == READ_KIND else \
            (lambda tool: paths.tool_fits(kind, tool))
        own = [tool for tool in self.job["tools"] if fits(tool)]
        taken = {tool["uid"] for tool in self.job["tools"]}
        return own + [tool for tool in LIBRARY["tools"] if fits(tool) and tool["uid"] not in taken]

    def _show_operation(self, op):
        form, kind = self.forms[op["kind"]], op["kind"]
        combo = form.fields["tool"][1]
        form._loading = True
        try:
            combo.clear()
            if job_tool(self.job, op["tool"]) is None:
                combo.addItem("— choose a tool —")
                combo.setItemData(0, op["tool"], Qt.UserRole)
            for tool in sorted(self._tool_choices(op), key=lambda t: (
                    t["kind"] == "flat" and kind == "engrave", t["diameter"], t["number"])):
                combo.addItem(tool_label(tool))
                combo.setItemData(combo.count() - 1, tool["uid"], Qt.UserRole)
                cone = f"{tool['tip_angle']:g}°, tip {tool['tip_width']:g} mm wide, " if tool["kind"] == "vbit" else ""
                deep = tool["reach"] if tool["kind"] == "thread" else tool["flute_length"]
                combo.setItemData(combo.count() - 1, tool_label(tool) if tool["kind"] == "laser" else
                                  f"Ø {tool['diameter']:g} mm, {cone}{tool['flutes']} flutes, "
                                  f"cuts {deep:g} mm deep", Qt.ToolTipRole)
            # (the closed list is as wide as the panel, the open one always shows whole names)
            combo.view().setMinimumWidth(max(_field_width(), combo.view().sizeHintForColumn(0) + 30))
            now = job_tool(self.job, op["tool"])
            combo.setToolTip(tool_label(now) if now else "")
        finally:
            form._loading = False
        form.uid = op["uid"]
        form.load(op)
        if kind == READ_KIND:
            self._show_operation_state(op)
            return
        if kind != "face":
            self._fill_geometry_list(op)
        visible = {}
        if kind in ("profile", "pocket"):
            visible = {"depth": op["bottom"] == "value", "extra": kind == "profile" and op["bottom"] == "auto"}
            # (a pocket that goes through needs it too)
            if kind == "pocket":
                visible["extra"] = any(ref["kind"] in ("hole", "sketch") for ref in op["geometry"]) and \
                    op["bottom"] == "auto"
        if kind == "profile":
            visible.update({"tabs.width": op["tabs"]["count"] > 0, "tabs.height": op["tabs"]["count"] > 0,
                            "stock_to_leave": op["side"] != "on", "finish": op["side"] != "on",
                            "lead": op["side"] != "on"})
        if kind == "lasercut":
            visible = {"tabs.width": op["tabs"]["count"] > 0}
        if kind == "laserengrave":
            visible = {key: op["mode"] == "fill" for key in ("step", "angle", "overscan")}
        if kind == "engrave":
            visible = {"level": op["surface"] == "value", "depth": op["mode"] == "line",
                       "max_depth": op["mode"] == "carve"}
        if kind == "thread":
            visible = {"major": op["size"] == threads.CUSTOM, "pitch": op["size"] == threads.CUSTOM}
        if kind == "drill":
            sketch = any(ref["kind"] == "sketch" for ref in op["geometry"])
            visible.update(peck=op["cycle"] != "plain", bottom=sketch, depth=sketch and op["bottom"] == "value")
        form.show_rows(visible)
        self._show_automatic(op)
        self._show_operation_state(op)

    def _show_automatic(self, op):
        """What "automatic" stands for right now, in the fields themselves."""
        form, tool = self.forms[op["kind"]], job_tool(self.job, op["tool"])
        if op["kind"] in LASER_KINDS:
            self._show_laser_values(op, tool)
            return
        notes = ""
        words = {key: _AUTO for key in ("speed", "feed", "plunge", "stepdown", "peck", "tip_below")}
        if op["kind"] == "thread":
            notes = self._show_thread_values(op, tool, words)
        elif tool is not None:
            width = None                           # (a cone: what its toolpath really cuts with, once it is known)
            if self._operation_state(op)[0] == "ok":
                width = self._results[op["uid"]].get("width")
            try:
                data = paths.cutting_data(op, tool, self.job["material"], self.job["machine"], width)
                free = paths.cutting_data(dict(op, speed=0.0, feed=0.0, plunge=0.0), tool,
                                          self.job["material"], self.job["machine"], width)
                for key, unit in (("speed", "rpm"), ("feed", "mm/min"), ("plunge", "mm/min")):
                    if free.get(key):
                        words[key] = f"auto  {free[key]:.0f} {unit}"
                notes = " ".join(str(note[-1] if isinstance(note, (tuple, list)) else note)
                                 for note in data.get("notes") or ())
            except (paths.CamError, KeyError, TypeError, ValueError, ZeroDivisionError) as ex:
                notes = str(ex)
            words["stepdown"] = f"auto  {paths.automatic_stepdown(tool):.4g} mm"
            words["peck"] = f"auto  {tool['diameter']:g} mm"
            if tool["kind"] == "vbit":
                words["tip_below"] = f"auto  {paths.automatic_tip_below(op, tool):g} mm"
        for key, text in words.items():
            if key in form.fields:
                form.fields[key][1].setSpecialValueText(text)
                form.fields[key][1].lineEdit().setCursorPosition(0)       # (else a long one shows its end)
        if op["kind"] in NEW_KINDS:
            self._cone_notes[op["kind"]].setText(cone_text(op, tool))
        self._notes_labels[op["kind"]].setText(notes)
        self._notes_labels[op["kind"]].setVisible(bool(notes))

    def _show_thread_values(self, op, tool, words):
        """Fills in words what "automatic" stands for; returns a note"""
        words.update(passes=_AUTO, allowance=_AUTO)
        done = self._results.get(op["uid"]) if self._operation_state(op)[0] == "ok" else None
        made = (done or {}).get("thread") or []
        text = ""
        if made:
            first, sizes = made[0], collections.Counter((t["label"], t["hand"]) for t in made)
            text = ", ".join(f"{count} × {label}{' left-hand' if hand < 0 else ''}" for (label, hand), count in sizes.items())
            text += f". The first: cuts {first['depth']:.2f} mm into the {'hole' if first['internal'] else 'boss'} of {first['d']:.4g} mm."
            words.update(passes=f"auto  {first['cuts']}", allowance=f"auto  {first['room']:.2f} mm")
        else:
            wanted = self._thread_sizes(op)
            size = wanted[0][0] if wanted else threads.wanted_size(op, None)
            if size is not None:
                text = f"{size['label']}: drill the hole with {threads.core_drill(size):g} mm, a boss has {size['major']:g} mm."
            elif op["geometry"]:
                ref = op["geometry"][0]
                idea = threads.guess(ref["d"], ref["kind"] == "hole")
                text = f"The first {ref['kind']} has no thread in the part: choose the size" + (
                    f". {ref['d']:.4g} mm fits {idea}." if idea else ".")
        self._thread_note.setText(text)
        self._thread_note.setVisible(bool(text))
        if tool is None or tool["kind"] != "thread":
            return ""
        try:
            data = paths.cutting_data(dict(op, speed=0.0, feed=0.0, plunge=0.0), tool, self.job["material"], self.job["machine"], None,
                                      (done or {}).get("pace") or 1.0)
        except (paths.CamError, KeyError, TypeError, ValueError, ZeroDivisionError) as ex:
            return str(ex)
        words["speed"] = f"auto  {data['speed']:.0f} rpm"
        if done:                                   # (the middle of the tool is slower than its teeth: known with the toolpath)
            words.update({key: f"auto  {data[key]:.0f} mm/min" for key in ("feed", "plunge")})
        return ""

    def _show_laser_values(self, op, tool):
        words, notes = dict.fromkeys(("power", "feed", "passes", "step"), _AUTO), ""
        box = job_stock_box(self.job)
        if tool is not None and tool["kind"] == "laser" and box is not None:
            thick = self._sheet_thickness(op, box)
            known = self._results.get(op["uid"]) if self._operation_state(op)[0] == "ok" else None
            values = laser.settings(op, tool, self.job["material"], self.job["machine"], thick)
            power, feed, passes = (known["power"], known["feeds"]["cut"], known["passes"]) if known else \
                (values["power"], values["feed"], values["passes"])
            words = {"power": f"auto  {power:.4g} %", "feed": f"auto  {feed:.0f} mm/min", "passes": f"auto  {passes}",
                     "step": f"auto  {tool['diameter']:g} mm"}
            what = f"{thick:.3g} mm of {self.job['material']}" if op["kind"] == "lasercut" else self.job["material"]
            errors = [text for severity, _code, text in values["notes"] if severity == "error"]
            notes = " ".join(errors) or (
                f"{power:.4g} % of {tool['power']:g} W, {feed:.0f} mm/min, {passes} pass{'es' * (passes > 1)} for {what}. "
                "Starting values: try them on a scrap piece first.")
        form = self.forms[op["kind"]]
        for key, text in words.items():
            if key in form.fields and (key != "passes" or op["kind"] == "lasercut"):
                form.fields[key][1].setSpecialValueText(text)
                form.fields[key][1].lineEdit().setCursorPosition(0)
        self._notes_labels[op["kind"]].setText(notes)
        self._notes_labels[op["kind"]].setVisible(bool(notes))

    def _sheet_thickness(self, op, box):
        """What an operation finds of the stock: a Face before it has taken something off"""
        part, top = job_part_box(self.job), float(box[1][2])
        if part is not None and op.get("top", "auto") in ("part", "auto"):
            sizes = SimpleNamespace(stock_high=box[1], high=part[1])
            top = min([top] + [paths._face_bottom(face, sizes) for face in paths._faces_before(self.job, op)])
        return top - float(box[0][2])

    def _show_operation_state(self, op):
        state, text = self._operation_state(op)
        toolpath, lines = self._results.get(op["uid"]), []
        if state in ("ok", "error") and toolpath is not None:
            lines = [message[2] for message in toolpath["messages"] if message[0] in ("error", "warning")]
        color = {"ok": OK_COLOR, "error": ERROR_COLOR, "outdated": WARNING_COLOR}.get(state, HINT_COLOR)
        head = {"none": "Not calculated yet — Generate (F5)", "outdated": "Outdated — Generate (F5)",
                "error": "Error", "off": "Not ticked: left out of the program",
                "ok": f"Calculated, about {text}"}[state]
        escape = lambda value: str(value).replace("&", "&amp;").replace("<", "&lt;")
        self.forms[op["kind"]].state.setText(
            f"<span style='color:{color}'>{escape(head)}</span>" +
            "".join(f"<br><span style='color:{HINT_COLOR}'>{escape(self._work_text(line))}</span>"
                    for line in lines[:4]))

    def _on_operation_edited(self, key, value, uid=None):
        """`uid`: the operation whose values were in the fields, which need not be the one that is
        selected at this moment."""
        op = self._operation() if uid is None else job_operation(self.job, uid)
        if op is None:
            return
        if key == "tool":
            old = job_tool(self.job, op["tool"])
            if self._use_tool(value) is None:
                return
            op["tool"] = value
            if op["kind"] in LASER_KINDS:
                remember("laser", value)
            self._follow_tool(op, old, self.job["material"])
            if op["kind"] == READ_KIND:            # (the file means the same tool wherever it has this number)
                for other in self.job["operations"]:
                    if other["number"] == op["number"]:
                        other.update(tool=value, guessed=False)
                if own_stock(self.job) and self.job["program"]["guessed"]:
                    guess_stock(self.job)
                self._refresh_setup_view()
        elif key == "name":
            if not value or value == op["name"]:
                self.forms[op["kind"]].fields["name"][1].setText(op["name"])
                return
            op["name"] = value
        elif key.startswith("tabs."):
            op["tabs"][key[5:]] = value
        else:
            op[key] = value
            fitted = self._fit_engraver(op) if key == "mode" else ""
            sized = key in ("size", "major", "pitch") and op["kind"] == "thread"
            if sized:
                fitted = self._fit_thread(op)
            if fitted or sized:
                self._set_status(fitted)
        self._changed()
        self._refresh_operation_items()
        if op is not self._operation():
            return
        if key in ("tool", "bottom", "side", "power", "feed", "passes", "cycle", "tabs.count", "mode", "surface", "size", "major", "pitch") or op["kind"] == READ_KIND:
            self._show_page()
        else:
            self._show_automatic(op)
            self._show_operation_state(op)

    def _use_tool(self, uid):
        """The job's copy of a tool; taken over from the library when the job has none."""
        tool = job_tool(self.job, uid)
        if tool is None:
            source = next((other for other in LIBRARY["tools"] if other["uid"] == uid), None)
            if source is None:
                return None
            tool = copy.deepcopy(source)
            self.job["tools"].append(tool)
        return tool

    def _follow_tool(self, op, old_tool, old_material):
        """The suggested step down and lead-in go with the tool."""
        self._follow_stepdown(op, old_tool, old_material)
        if old_tool is not None and "lead" in op and abs(op["lead"] - 0.25 * old_tool["diameter"]) < 1e-4:
            op["lead"] = round(0.25 * job_tool(self.job, op["tool"])["diameter"], 4)

    def _follow_stepdown(self, op, old_tool, old_material):
        """A step down that was the suggestion for the old tool and material becomes the one for
        the new; a value of the user stays."""
        if "stepdown" not in op or op["kind"] == "drill" or old_tool is None:
            return
        if abs(op["stepdown"] - advised_stepdown(old_tool, old_material)) < 1e-6:
            op["stepdown"] = advised_stepdown(job_tool(self.job, op["tool"]), self.job["material"])

    # ── parts and sketches from the project ───────────────────────────────────
    def _import_project_parts(self):
        if self._worker is not None:
            return
        objects = self._window.state["objects"]
        roots = cad.assembly_root_entries(objects)
        if not roots:
            QMessageBox.information(self, "Parts of the open project", "The open project has no solids yet.")
            return
        labels = []
        for root in roots:
            extra = len(cad.assembly_part_entries(root, objects)) - 1
            labels.append(root["name"] + (f"   (+{extra} built on it)" if extra else ""))
        rows = self._choose("Parts of the open project",
                            "Choose the parent objects. Everything built on a parent is part of it.", labels)
        added, failed = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for row in rows:
                try:
                    added += cad.assembly_add_project_components({"components": []}, roots[row], objects)
                except Exception as ex:
                    failed.append(f"{roots[row]['name']}: {ex}")
        finally:
            QApplication.restoreOverrideCursor()
        self._import_done(added, failed)

    def _import_files(self):
        if self._worker is not None:
            return
        start = os.path.dirname(self._window._file or "")
        files, _ = QFileDialog.getOpenFileNames(
            self, "Import into the CAM job", start,
            "Parts (*.step *.stp *.stl *.obj);;STEP (*.step *.stp);;STL (*.stl);;OBJ / SimpleCAD project (*.obj)")
        added, failed = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for path in files:
                try:
                    added += cad.assembly_add_file_components({"components": []}, path, self._window, centred=False)
                except Exception as ex:
                    failed.append(f"{os.path.basename(path)}: {ex}")
        finally:
            QApplication.restoreOverrideCursor()
        self._import_done(added, failed)

    def _import_program(self):
        """A G-code file of another program, in a job of its own"""
        if self._worker is not None:
            return
        folder = getattr(self, "_export_folder", None) or os.path.dirname(self._window._file or "")
        path, _ = QFileDialog.getOpenFileName(
            self, "G-code of another program", folder,
            "G-code (*.nc *.gcode *.ngc *.tap *.cnc *.gc *.txt);;All files (*)")
        if not path:
            return
        job = self._read_file(path)
        if job is None or not self._confirm_close():
            return
        self._window._cam_entry = None
        if self.job["machine"]["kind"] != "laser" or job["machine"]["kind"] == "laser":
            job["machine"] = copy.deepcopy(self.job["machine"])
        if job["machine"]["kind"] == "laser":      # (what other programs write is shown as milled)
            job["machine"] = copy.deepcopy(next((machine for machine in LIBRARY["machines"] if machine["kind"] != "laser"),
                                                default_machines()[0]))
        self.load_job(job)
        self._select("program")
        self._check_program()

    def _read_file(self, path, inches=None):
        """The job of a G-code file, or None after a message"""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if os.path.getsize(path) > MOST_PROGRAM:
                raise ValueError(f"It is larger than {MOST_PROGRAM >> 20} MB.")
            with open(path, "rb") as stream:
                text = importer.decode(stream.read())
            return program_job(os.path.basename(path), text, inches, path, LIBRARY["tools"])
        except (OSError, ValueError) as ex:
            problem = f"{os.path.basename(path)} cannot be shown.\n\n{getattr(ex, 'strerror', None) or ex}"
        except Exception as ex:                    # (whatever a strange file does, the window stays)
            cad._trace("CAM G-code import:\n" + traceback.format_exc())
            problem = f"{os.path.basename(path)} cannot be shown.\n\ninternal error ({type(ex).__name__}: {ex})"
        finally:
            QApplication.restoreOverrideCursor()
        QMessageBox.critical(self, "G-code of another program", problem)
        return None

    def _read_again(self):
        program = self.job.get("program")
        if self._worker is None and program:
            self._replace_program(self._read_file(program["path"], program["inches"]))

    def _on_program_edited(self, key, value):
        """The other unit for a file that does not name one"""
        program = self.job["program"]
        try:
            self._replace_program(program_job(program["name"], program["text"], bool(value), program["path"], LIBRARY["tools"]))
        except ValueError as ex:
            QMessageBox.critical(self, "G-code of another program", str(ex))
            self._show_page()

    def _replace_program(self, new):
        """The file was read again or in another unit: tools, stock and everything else that was set stay"""
        if new is None:
            return
        old, tools = self.job["program"], {}
        for op in self.job["operations"]:
            if not op["guessed"]:
                tools[op["number"]] = op["tool"]
        before = {(op["run"], op["number"]): op for op in self.job["operations"]}
        for op in new["operations"]:
            same = before.get((op["run"], op["number"]))
            if same is not None:
                op.update(uid=same["uid"], name=same["name"], enabled=same["enabled"])
            if op["number"] in tools:
                op.update(tool=tools[op["number"]], guessed=False)
        self.job["tools"] += [tool for tool in new["tools"] if job_tool(self.job, tool["uid"]) is None]
        self.job["operations"] = new["operations"]
        self.job["program"] = new["program"]
        if not old["guessed"]:
            self.job["program"].update(box=old["box"], guessed=False)
            fit_clearance(self.job)
        else:                                      # (with the tools that stay)
            guess_stock(self.job)
        self._refresh_all()
        self._changed()
        self.view.fit_all()
        self._check_program()

    def _check_program(self):
        """At once, unless it takes long: then the ways are shown and F6 checks them"""
        if len(read_program(self.job).moves) <= AUTO_CHECK_MOVES:
            self._start("check")
        else:
            self._start(after="large")

    def _import_done(self, added, failed):
        if failed:
            QMessageBox.critical(self, "Import failed", "\n".join(failed))
        added = [component for component in added if any(len(b["triangles"]) for b in component["bodies"])]
        if not added:
            return
        before = self._parts_below()
        for component in added:
            # parts keep the coordinates of their source: the Assembly's side by side placement goes
            for key in ("position", "rotation", "pivot"):
                component.pop(key, None)
            names = {other["name"] for other in self.job["components"]}
            name, number = component["name"], 2
            while component["name"] in names:
                component["name"] = f"{name} ({number})"; number += 1
            component["visible"] = True
            _split_plain_meshes(component)
            self.job["components"].append(component)
        fit_clearance(self.job)
        self._picked, shifted = [], self._mark_shifted(before)
        self._refresh_all()
        self._changed()
        self.view.fit_all()
        self._set_status(f"Imported {', '.join(component['name'] for component in added)}" +
                         self._keep_in_project() + self._shifted_note(shifted))

    def _keep_in_project(self):
        """The first part makes the job an item of the project; returns a note for the status."""
        if self._window._bound_cam_entry() is not None or self.job.get("program"):
            return ""
        entry = self._window._create_cam_entry(job_to_data(self.job))
        self._mark_saved()
        return f" — stored as {entry['name']} in the Objects explorer"

    def _choose(self, title, text, labels):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(text))
        listing = QListWidget()
        listing.setStyleSheet(cad.scale_qss(
            "QListWidget::indicator { width:15px; height:15px; border:2px solid rgb(28, 198, 251); "
            "border-radius:3px; background-color:#171a1f; }"
            "QListWidget::indicator:checked { background-color:rgb(28, 198, 251); image:none; }"
            "QListWidget::indicator:unchecked { image:none; }"))
        for label in labels:
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if len(labels) == 1 else Qt.Unchecked)
            listing.addItem(item)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        cad.ui_resize(dialog, 420, 360)
        if dialog.exec_() != QDialog.Accepted:
            return []
        return [row for row in range(listing.count()) if listing.item(row).checkState() == Qt.Checked]

    def _update_selected(self):
        component = self._component()
        if component is not None:
            self._update_components([component], ())

    def _update_sources(self):
        self._update_components(self.job["components"], self.job["sketches"])

    def _update_components(self, components, sketches):
        """Read parts and sketches again from their sources; picked faces are found again."""
        if self._worker is not None:
            return
        if not components and not sketches:
            self._set_status("Nothing to update: import a part first")
            return
        self._drop_play()
        self._refresh_status()
        objects, updated, failed, lost, moved, drawn = self._window.state["objects"], [], [], 0, [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            before = self._parts_below()
            for component in list(components):
                old = component["bodies"]
                try:
                    several = self._several(component.get("source_name"), "part") \
                        if component["kind"] == "project" and self._status.get(id(component)) != "ok" else ""
                    if several:                    # the first one would be taken, whichever it is
                        raise ValueError(several)
                    cad.assembly_refresh_component(component, objects, self._window)
                    for body in old:               # its picture leaves the view
                        if body.get("_render") is not None and not any(b is body for b in component["bodies"]):
                            self.view.release_buffers(body["_render"])
                    _split_plain_meshes(component)
                    lost += remap_faces(self.job, component, moved)
                    updated.append(component["name"])
                except Exception as ex:
                    failed.append(f"{component['name']}: {ex}")
            for index, sketch in enumerate(list(sketches)):
                live = self._live_sketch(sketch)
                if live is None:
                    failed.append(f"sketch {sketch['name']}: no longer in the project" +
                                  (", and its copy is damaged: take it out of the operation and choose another one"
                                   if sketch.get("damaged") else ""))
                    continue
                if self._sketch_state.get(sketch["name"]) != "ok" and self._several(sketch["name"], "sketch"):
                    failed.append(self._several(sketch["name"], "sketch"))
                    continue
                try:
                    place = next(i for i, other in enumerate(self.job["sketches"]) if other is sketch)
                    drawn += replace_sketch(self.job, place, paths.sketch_snapshot(live))
                    updated.append(sketch["name"])
                except Exception as ex:
                    failed.append(f"sketch {sketch['name']}: {ex}")
        finally:
            QApplication.restoreOverrideCursor()
        shifted = self._mark_shifted(before)
        lost += self._refresh_holes()
        if lost:
            failed.append(f"{lost} picked face(s) or hole(s) no longer exist: pick others")
        textless = []
        for op in self.job["operations"]:              # (said now and not only by the next calculation)
            for ref in op.get("geometry") or ():
                sketch = next((s for s in self.job["sketches"] if s["name"] == ref.get("name")), None)
                if ref["kind"] == "sketch" and ref.get("loop") == paths.TEXT and sketch and not sketch.get("text_loops"):
                    textless.append(f"{op['name']}: the sketch '{sketch['name']}' has no text any more")
        self._refresh_all()
        self._changed()
        self._set_status((f"Updated {', '.join(updated)}" if updated else "") +
                         (f"   Check the picked face of {'; '.join(moved)}" if moved else "") +
                         (f"   Check the sketch contour of {'; '.join(drawn)}" if drawn else "") +
                         self._shifted_note(shifted) +
                         ("   Check — " + "; ".join(textless) if textless else "") +
                         ("   Not updated — " + "; ".join(failed) if failed else ""))

    def _parts_below(self):
        """Before the part changes: how it lies below the operations with a sketch and a depth of their own."""
        if not own_depth_operations(self.job) or job_part_box(self.job) is None:
            return None, {}
        return job_geometry_key(self.job), places_below(self.job, self._part_geometry())

    def _mark_shifted(self, before):
        """After it (Update, a part that came, went or was hidden): marks those of them that would cut another
        place of the part now, or deeper or less deep. Returns a text for each."""
        if not own_depth_operations(self.job):
            return []
        key, places = before
        if job_part_box(self.job) is None:             # (the marks wait for a part, what was seen last is kept)
            return mark_shifted(self.job, None, places)
        # (the same part: only what is marked already can be right again, by a sketch that has followed)
        return mark_shifted(self.job, self._part_geometry(), places if key != job_geometry_key(self.job) else {})

    @staticmethod
    def _shifted_note(shifted):
        return f"   Check the place of {'; '.join(shifted)}" if shifted else ""

    def _refresh_holes(self):
        """After Update: the picked holes get the depth they have now, for the list and the marks in
        the view. Returns how many are gone."""
        holes = [ref for op in self.job["operations"] for ref in op["geometry"]
                 if ref["kind"] in ("hole", "boss") and not ref.get("setup")]     # (see turn_setup)
        geometry, lost = self._part_geometry() if holes else None, 0
        for ref in holes if geometry is not None else ():
            try:
                ref.update(_ref_from_data(geometry.resolve(ref) if ref["kind"] == "hole" else threads.resolve_boss(geometry, ref)))
            except paths.CamError:
                lost += 1
        return lost

    def _remove_selected(self):
        if self._worker is not None:
            return
        op, component, shifted = self._operation(), self._component(), []
        if op is not None:
            index = self.job["operations"].index(op)
            self.job["operations"].remove(op)
            rest = self.job["operations"]
            self._selected = f"op:{rest[min(index, len(rest) - 1)]['uid']}" if rest else "stock"
            name = op["name"]
        elif component is not None:
            name = component["name"]
            if QMessageBox.question(self, "Remove", f"Remove '{name}' from the job?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            before = self._parts_below()
            self.job["components"] = [c for c in self.job["components"] if c is not component]
            self._selected, self._picked, shifted = "stock", [], self._mark_shifted(before)
            fit_clearance(self.job)
        elif self._clamp() is not None:
            clamp = self._clamp()
            self.job["setup"]["clamps"] = [other for other in self.job["setup"]["clamps"] if other is not clamp]
            self._selected, name = "clamps", clamp["name"]
        else:
            return
        self._refresh_all()
        self._changed()
        self._set_status(f"Removed {name}" + self._shifted_note(shifted))

    # ── operations ────────────────────────────────────────────────────────────
    def _part_geometry(self):
        """The prepared geometry of the part (kept until something of it changes), or None with
        the reason in the status line."""
        if job_part_box(self.job) is None:
            self._set_status("The job has no visible part: import a part first.")
            return None
        key = job_geometry_key(self.job)
        if self._geometry is not None and self._geometry_key == key:
            return self._geometry
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._geometry, self._geometry_key = part_geometry(job_state(self.job)), key
        except Exception as ex:
            self._geometry = self._geometry_key = None
            if not isinstance(ex, paths.CamError):
                cad._trace("CAM part geometry:\n" + traceback.format_exc())
            self._set_status(f"The part cannot be used: {ex}")
        finally:
            QApplication.restoreOverrideCursor()
        return self._geometry

    def _upper_edges(self):
        """All upper edges of the part for the view, or None as long as they are not known: a thread looks for them
        (two seconds for a plate with 130 holes) and they are drawn when it is done."""
        key = job_geometry_key(self.job)
        if self._edges_key == key:
            return self._edges
        if self._edge_worker is None:              # (not at once: who adds a chamfer prepares the part next)
            self._edge_timer.start()
        return None

    def _find_edges(self):
        key = job_geometry_key(self.job)
        if self._edge_worker is not None or self._edges_key == key or job_part_box(self.job) is None:
            return
        geometry = self._geometry if self._geometry_key == key else None
        worker = self._edge_worker = CamWorker(job_state(self.job), {"geometry": geometry}, work=find_edges)
        worker.succeeded.connect(lambda result: self._on_edges(worker, key, result))
        worker.failed.connect(lambda _text: self._on_edges(worker, key, None))
        worker.start()

    def _on_edges(self, worker, key, result):
        """result: None when the part cannot be used (Generate says why)."""
        if worker is not self._edge_worker:
            return
        worker.wait()
        worker.deleteLater()
        self._edge_worker = None
        self._edges, self._edges_key = result and result["edges"], key
        if result is not None and self._geometry is None and self._worker is None and \
                key == job_geometry_key(self.job):
            self._geometry, self._geometry_key = result["geometry"], key
        self._refresh_geometry_view()              # (another part by now: they are looked for again)

    def _add_operation(self, kind):
        """A new operation behind the selected one, on what is picked at the moment."""
        if self._worker is not None:
            return
        if not self.job["components"]:
            QMessageBox.information(self, KIND_TITLES[kind], "Import a part first (Import → Parts of the "
                                                             "open project).")
            return
        if kind in LASER_KINDS and not self._find_laser(kind):
            return
        refs = [copy.deepcopy(ref) for ref in self._picked if ref["kind"] in OPERATION_REFS[kind]]
        if kind == "pocket":                       # only a face that looks up can be a floor
            up = job_axes(self.job)[2]
            refs = [ref for ref in refs if ref["kind"] != "face" or float(up @ ref["signature"][3:6]) > 0.999]
        known = {tool["uid"] for tool in self.job["tools"]}
        # (a face mill of more than 6 mm has to be chosen by hand: small spindles do not take it)
        library = [tool for tool in LIBRARY["tools"] if tool["uid"] not in known and
                   (kind != "face" or tool["diameter"] <= 6.0)]
        probe = dict(self.job, tools=self.job["tools"] + library)     # a tool from the whole library
        try:
            op = operation_from_data(paths.default_operation(kind, probe, refs))
        except paths.CamError as ex:
            QMessageBox.information(self, KIND_TITLES[kind], str(ex))
            return
        if kind == "profile" and op["side"] == "outside":      # (a cut inside only sets waste free)
            op["tabs"]["count"] = 4
        if kind in LASER_KINDS:                    # (nobody changes his laser from one operation to the next)
            beams = [tool["uid"] for tool in self.job["tools"] + library if tool["kind"] == "laser"]
            used = [other["tool"] for other in self.job["operations"] if other["kind"] in LASER_KINDS]
            op["tool"] = next((uid for uid in (*used[::-1], LIBRARY.get("laser"), "laser-10", *beams) if uid in beams), "")
        tool = self._use_tool(op["tool"])
        if tool is None:
            choices = self._tool_choices(kind)
            if choices:
                op["tool"] = min(choices, key=lambda t: abs(t["diameter"] - 6.0))["uid"]
                tool = self._use_tool(op["tool"])
        if tool is not None and "stepdown" in op and kind != "drill" and not op["stepdown"]:
            op["stepdown"] = advised_stepdown(tool, self.job["material"])
        current = self._operation()
        place = self.job["operations"].index(current) + 1 if current is not None else len(self.job["operations"])
        found = ""
        if kind == "thread":
            geometry = self._part_geometry()
            if not op["geometry"] and geometry is not None:
                op["geometry"], found = self._modelled_threads(geometry)
            note = self._fit_thread(op)
            tool = job_tool(self.job, op["tool"])
            found = f"Added {op['name']}{found}{' — ' + note if note else ''}" if op["geometry"] else ""
        self.job["operations"].insert(place, op)
        self._picked = []
        self._set_pick(None)
        self._selected = f"op:{op['uid']}"
        self._changed()
        self._rebuild_tree()
        self._show_page()
        if tool is None and kind in LASER_KINDS:
            self._set_status(f"Added {op['name']} — there is no laser in the tool library: add one there and choose it under Tool")
        elif kind in ("engrave", "laserengrave") and not op["geometry"]:
            self._set_status(f"Added {op['name']} — From a sketch: choose the sketch with the lines or the text")
        elif kind == "lasercut" and tool is not None and not LIBRARY.get("laser"):
            self._set_status(f"Added {op['name']} — is your laser the one under Tool? Power and speed come from it")
        elif kind == "chamfer" and op["geometry"] == [{"kind": "edges"}]:
            self._set_pick("faces")
            self._set_status("All upper edges get the chamfer; click faces or holes to take only theirs")
        elif not op["geometry"] and kind in ("pocket", "drill", "thread"):
            self._set_pick("faces")
            self._set_status({"pocket": "Click the floor of a pocket or the wall of a hole in the view",
                              "thread": "Click the holes or round bosses that get a thread"}.get(
                                  kind, "Click the holes in the view, or take All holes"))
        elif found:
            self._set_status(found)
        else:
            self._set_status(f"Added {op['name']} — Generate (F5) calculates its toolpath")

    def _find_laser(self, kind):
        """Has the machine of the job a laser, or does the user choose one now?"""
        if laser.has_laser(self.job["machine"]):
            return True
        beams = [machine for machine in LIBRARY["machines"] if machine["kind"] == "laser"]
        if any(op["kind"] not in LASER_KINDS for op in self.job["operations"]):
            beams = []                             # (they could not be milled there)
        box = QMessageBox(QMessageBox.Question, KIND_TITLES[kind], f"The machine '{self.job['machine']['name']}' has no laser.",
                          QMessageBox.Cancel, self)
        box.setInformativeText(("Choose the laser machine of this job, or enter" if beams else "Enter") + " under Edit machines that a "
                               "laser sits beside the spindle of this one, and where.")
        chosen = {box.addButton(f"Use {machine['name']}", QMessageBox.AcceptRole): machine for machine in beams[:3]}
        edit = box.addButton("Edit machines…", QMessageBox.ActionRole)
        cad._set_dark_title_bar(box)
        box.exec_()
        if box.clickedButton() is edit:
            self._open_library(1)
            return laser.has_laser(self.job["machine"])
        machine = chosen.get(box.clickedButton())
        if machine is None:
            return False
        self._on_machine_edited("machine", machine["uid"])
        return True

    def _move_operation(self, step):
        op, order = self._operation(), self.job["operations"]
        if op is None or self._worker is not None:
            return
        index = order.index(op)
        if 0 <= index + step < len(order):
            order.insert(index + step, order.pop(index))
            self._changed()
            self._rebuild_tree()
            self._show_page()

    def _duplicate_operation(self):
        op = self._operation()
        if op is None or self._worker is not None:
            return
        names = {other["name"] for other in self.job["operations"]}
        stem = re.sub(r"\s+\d+$", "", op["name"])
        name = next(f"{stem} {n}" for n in range(2, len(names) + 3) if f"{stem} {n}" not in names)
        new = dict(copy.deepcopy(op), uid=new_uid(), name=name)
        self.job["operations"].insert(self.job["operations"].index(op) + 1, new)
        self._selected = f"op:{new['uid']}"
        self._changed()
        self._rebuild_tree()
        self._show_page()

    # -- geometry of an operation --
    @staticmethod
    def _same_ref(a, b):
        if a["kind"] != b["kind"]:
            return False
        if a["kind"] == "face":
            return all(a[key] == b[key] for key in ("component", "body", "face"))
        if a["kind"] in ("hole", "boss"):
            return a.get("setup") == b.get("setup") and \
                math.hypot(a["c"][0] - b["c"][0], a["c"][1] - b["c"][1]) < 0.01 and \
                abs(a["d"] - b["d"]) < 0.01 and abs(a["top"] - b["top"]) < 0.01
        if a["kind"] == "sketch":
            return a["name"] == b["name"] and a["loop"] == b["loop"]
        return True

    def _ref_text(self, ref):
        if ref["kind"] == "outline":
            op = self._operation()
            return "Outline of the part" + " and its openings" * (op is not None and op["kind"] == "lasercut")
        if ref["kind"] == "edges":
            return "All upper edges of the part"
        if ref["kind"] == "sketch":
            state = {"outdated": "  (outdated)", "missing": "  (missing in the project)", "damaged": "  (damaged)"}.get(
                self._sketch_state.get(ref["name"]), "")
            op = self._operation()
            along = op is not None and follows_lines(op)
            which = {None: "all lines" if along else "all contours", paths.TEXT: "only the text"}
            return f"Sketch {ref['name']}, " + (which.get(ref["loop"]) or f"contour {ref['loop'] + 1}") + state
        zero = self._origin_point()
        zero = np.zeros(3) if zero is None else zero
        if ref["kind"] == "boss":
            across = f" across the spindle (needs {ref['setup'][0]} on top)" if ref.get("setup") else \
                f" at X {ref['c'][0] - zero[0]:.2f} Y {ref['c'][1] - zero[1]:.2f}, {ref['top'] - ref['bottom']:.4g} mm high"
            return f"{self._thread_label(ref)}Boss Ø {ref['d']:.4g}{across}"
        if ref["kind"] == "hole" and ref.get("setup"):
            return f"Hole Ø {ref['d']:.4g} across the spindle (needs {ref['setup'][0]} on top)"
        if ref["kind"] == "hole":
            depth = "through" if ref["through"] else f"{ref['top'] - ref['bottom']:.4g} mm deep"
            return f"{self._thread_label(ref)}Hole Ø {ref['d']:.4g} at X {ref['c'][0] - zero[0]:.2f} Y {ref['c'][1] - zero[1]:.2f}, {depth}"
        height = float(job_axes(self.job)[2] @ np.array(ref["signature"][:3])) - zero[2]
        return f"Face of {ref['component']} at Z {height:.2f}, {ref['signature'][6]:.4g} mm²"

    def _fill_geometry_list(self, op):
        listing = self.forms[op["kind"]].geometry
        blocked = listing.blockSignals(True)
        try:
            marked = {index.row() for index in listing.selectedIndexes()}
            listing.clear()
            for row, ref in enumerate(op["geometry"]):
                item = QListWidgetItem(self._ref_text(ref))
                item.setToolTip(item.text())
                listing.addItem(item)
                item.setSelected(row in marked)
            if not op["geometry"]:
                item = QListWidgetItem("Outline of the part" if op["kind"] == "profile" else
                                       "Outline of the part and its openings" if op["kind"] == "lasercut" else "Nothing picked yet")
                item.setFlags(Qt.NoItemFlags)
                item.setForeground(QBrush(QColor(HINT_COLOR)))
                listing.addItem(item)
        finally:
            listing.blockSignals(blocked)

    def _geometry_target(self):
        """The list the next pick goes to: of the selected operation, else the free picks."""
        op = self._operation()
        return op["geometry"] if op is not None and op["kind"] != "face" else self._picked

    def _geometry_changed(self):
        op = self._operation()
        if op is None or op["kind"] == "face":
            self._refresh_geometry_view()
            return
        forget_moved(op, self.job["setup"]["up"])
        self._changed()
        self._refresh_operation_items()
        self._show_page()

    def _fit_drill(self, op):
        """The first hole (or sketch circle) of a drilling operation chooses the drill; returns a
        note for the status."""
        size = None
        for ref in op["geometry"]:
            if ref["kind"] == "hole":
                size = ref["d"]
            elif ref["kind"] == "sketch":
                sketch = next((s for s in self.job["sketches"] if s["name"] == ref["name"]), {"loops": []})
                loops = [sketch["loops"][k] for k in paths.loop_numbers(sketch, ref["loop"]) or ()]
                size = next((2.0 * loop["segs"][0]["r"] for loop in loops
                             if len(loop["segs"]) == 1 and loop["segs"][0]["kind"] == "circle"), None)
            if size is not None:
                break
        choices = self._tool_choices("drill")
        if size is None or not choices:
            return ""
        # rather a hole that is too small and can be reamed than one that is too large (an error)
        fitting = [tool for tool in choices if tool["diameter"] <= size + 0.05]
        best = min(fitting or choices, key=lambda tool: abs(tool["diameter"] - size))
        if best["uid"] == op["tool"]:
            return ""
        op["tool"] = self._use_tool(best["uid"])["uid"]
        return f" — tool: {best['name']}"

    # -- threads --
    def _known_geometry(self):
        """The prepared part, or None when it is not known at this moment"""
        return self._geometry if self._geometry is not None and self._geometry_key == job_geometry_key(self.job) else None

    def _thread_label(self, ref):
        """"M8 × 1.25, " in front of a hole or boss of a Thread operation whose thread is modelled in the part"""
        op, geometry = self._operation(), self._known_geometry()
        if op is None or op["kind"] != "thread" or geometry is None or ref.get("setup"):
            return ""
        thread = threads.of_ref(geometry, ref)
        return "" if thread is None else threads.matching_size(thread["major"], thread["pitch"])["label"] + \
            " left-hand" * (thread["hand"] == "left") + ", "

    def _thread_sizes(self, op):
        """[(size, in a hole?, diameter, depth)] of the picks whose size is known"""
        geometry, out = self._known_geometry(), []
        for ref in op["geometry"]:
            if ref["kind"] not in ("hole", "boss") or ref.get("setup"):
                continue
            thread = None if geometry is None else threads.of_ref(geometry, ref)
            size = threads.wanted_size(op, thread)
            if size is not None:
                low = ref["bottom"] if thread is None else max(ref["bottom"], thread["low"])
                deep = min(ref["top"] - low, op["length"] or math.inf)
                out.append((size, ref["kind"] == "hole", ref["d"], deep))
        return out

    def _fit_thread(self, op):
        """Another thread mill when the one of the operation cannot cut its threads; returns a text for the status."""
        wanted = self._thread_sizes(op)
        if not wanted:
            return ""
        now = job_tool(self.job, op["tool"])
        if now is not None and threads.best_tool([now], wanted[:1]) is not None and op in self.job["operations"]:
            return ""
        best = threads.best_tool(self._tool_choices("thread"), wanted)
        if best is None:
            size, internal, d, _deep = wanted[0]
            wrong = threads.wrong_core(size, d) if internal else "" if abs(d - size["major"]) <= max(0.25 * size["pitch"], 0.1) else \
                f"that does not fit {size['label']}"
            if wrong:
                return f"The first {'hole' if internal else 'boss'} has {d:.4g} mm: {wrong}"
            return f"No thread mill of the library can cut {size['label']}: add yours under Tools"
        if best["uid"] == op["tool"]:
            return ""
        op["tool"] = self._use_tool(best["uid"])["uid"]
        return f"tool: {best['name']}"

    def _modelled_threads(self, geometry):
        """([references of the modelled threads of the size there are most of], text for the status)"""
        found = {}
        for ref in threads.thread_holes(geometry) + threads.bosses(geometry):
            thread = threads.of_ref(geometry, ref)
            if thread is not None:
                key = threads.matching_size(thread["major"], thread["pitch"])["label"], ref["kind"]
                found.setdefault(key, []).append(_ref_from_data(ref))
        used = [ref for op in self.job["operations"] if op["kind"] == "thread" for ref in op["geometry"]]
        found = {key: [ref for ref in refs if not any(self._same_ref(ref, other) for other in used)] for key, refs in found.items()}
        found = {key: refs for key, refs in found.items() if refs}
        if not found:
            return [], ""
        (label, kind), refs = max(found.items(), key=lambda item: len(item[1]))
        word = kind if len(refs) == 1 else {"hole": "holes", "boss": "bosses"}[kind]
        others = ", ".join(sorted({other[0] for other in found if other != (label, kind)}))
        rest = f"; {others} need an operation of their own" if others else ""
        return refs, f" — {len(refs)} {word} with {label}{rest}"

    def _add_threads(self):
        op = self._operation()
        geometry = self._part_geometry() if op is not None and self._worker is None else None
        if geometry is None:
            return
        refs = [_ref_from_data(hole) for hole in threads.thread_holes(geometry)] + \
            [_ref_from_data(boss) for boss in threads.bosses(geometry)]
        refs = [ref for ref in refs if threads.of_ref(geometry, ref) is not None]
        new = [ref for ref in refs if not any(self._same_ref(ref, other) for other in op["geometry"])]
        op["geometry"] += new
        note = self._fit_thread(op)
        self._geometry_changed()
        self._set_status((f"Added {len(new)} thread(s)" if new else "All threads of the part are in the list already" if refs else
                          "No thread is modelled in the part: pick holes or bosses and choose a size") + (f" — {note}" if note else ""))

    def _boss_at(self, geometry, hit):
        """The round boss whose wall or top was hit, or None"""
        point, found = hit["point"], []
        for boss in threads.bosses(geometry) if point is not None else ():
            thread = threads.thread_at(geometry, boss["c"], False, boss["bottom"], boss["top"])
            far = math.hypot(point[0] - boss["c"][0], point[1] - boss["c"][1])
            inner = 0.5 * (boss["d"] if thread is None else thread["minor"]) * 0.97 - 0.05
            if far <= 0.515 * boss["d"] + 0.05 and boss["bottom"] - 0.01 <= point[2] <= boss["top"] + 0.01 and \
                    (far >= inner or point[2] > boss["top"] - 0.01):
                found.append(boss)
        return _ref_from_data(min(found, key=lambda boss: boss["d"])) if found else None

    def _fit_engraver(self, op):
        """A tool that cannot make what the engraving shall do now is changed; returns a text for the status."""
        tool, choices = job_tool(self.job, op["tool"]), self._tool_choices(op)
        if op["kind"] != "engrave" or tool is None or paths.tool_fits(op, tool) or not choices:
            return ""
        best = min(choices, key=lambda t: (abs(t["tip_angle"] - 60.0), abs(t["diameter"] - 6.0)))
        op["tool"] = self._use_tool(best["uid"])["uid"]
        self._follow_tool(op, tool, self.job["material"])
        return f"A V-carve needs a tool with a cutting tip — tool: {best['name']}"

    def _suit_engraving(self, op, snapshot, loop):
        """The first sketch of an engraving says how it is cut: text is carved, open lines alone can only be followed.
        Everything else stays as the user has it. Returns a note for the status."""
        letters, loops, areas = snapshot["text_loops"], snapshot["loops"], "carve" if op["kind"] == "engrave" else "fill"
        only_text = loop == paths.TEXT or letters and len(letters) == len(loops) and not snapshot["chains"]
        mode = areas if only_text else op["mode"] if loops else "line"
        if mode == op["mode"]:
            return ""
        op["mode"] = mode
        notes = ["", ("text: V-carve" if areas == "carve" else "text: the areas are filled") if only_text else "open lines: along the lines", self._fit_engraver(op)]
        return " — ".join(notes if notes[-1] else notes[:-1])

    def _toggle_ref(self, ref, note=""):
        """note: what else the status has to say."""
        target = self._geometry_target()
        for index, other in enumerate(target):
            if self._same_ref(other, ref):
                del target[index]
                op = self._operation()
                fitted = self._fit_thread(op) if op is not None and op["kind"] == "thread" else ""
                self._set_status(f"Taken out: {self._ref_text(ref)}{' — ' * bool(fitted)}{fitted}{note}")
                break
        else:
            op = self._operation()
            whole = {"profile": "outline", "lasercut": "outline", "chamfer": "edges"}.get(op["kind"]) if op is not None else None
            if whole:                              # a pick replaces the whole outline, or all edges
                target[:] = [other for other in target if other["kind"] != whole]
            target.append(ref)
            fitted = self._fit_drill(op) if op is not None and op["kind"] == "drill" and len(target) == 1 else ""
            if op is not None and op["kind"] == "thread" and len(target) == 1:
                fitted = self._fit_thread(op)
                fitted = f" — {fitted}" if fitted else ""
            self._set_status(f"Picked: {self._ref_text(ref)}{fitted}{note}")
        self._geometry_changed()

    def _remove_geometry(self):
        op = self._operation()
        if op is None or self._worker is not None:
            return
        rows = {index.row() for index in self.forms[op["kind"]].geometry.selectedIndexes()}
        if not rows:
            self._set_status("Mark the lines to take out in the list first")
            return
        op["geometry"] = [ref for row, ref in enumerate(op["geometry"]) if row not in rows]
        self.forms[op["kind"]].geometry.clearSelection()
        fitted = self._fit_thread(op) if op["kind"] == "thread" else ""
        self._geometry_changed()
        empty = op["kind"] == "chamfer" and not op["geometry"]
        self._set_status(f"Taken out of the list: {len(rows)}" + (" — " + fitted if fitted else "") + (
            " — nothing is picked now: click faces or holes, or press All edges" if empty else ""))

    def _use_whole(self, kind):
        """The outline or all upper edges of the part instead of what was picked."""
        op = self._operation()
        if op is not None and self._worker is None:
            kept = []
            if op["kind"] == "chamfer" and kind == "outline":      # (it goes together with holes there)
                kept = [ref for ref in op["geometry"] if ref["kind"] not in ("outline", "edges")]
            op["geometry"] = kept + [{"kind": kind}]
            self._geometry_changed()
            self._set_status(f"Picked: {self._ref_text(op['geometry'][-1])}")

    def _add_holes(self, same_size):
        op, geometry = self._operation(), None
        if op is None or self._worker is not None:
            return
        geometry = self._part_geometry()
        if geometry is None:
            return
        holes = [_ref_from_data(dict(hole, kind="hole")) for hole in geometry.holes()]
        if op["kind"] == "thread":
            holes = [_ref_from_data(hole) for hole in threads.thread_holes(geometry)]
            holes += [_ref_from_data(boss) for boss in threads.bosses(geometry)]
        if same_size:
            rows = [index.row() for index in self.forms[op["kind"]].geometry.selectedIndexes()]
            picked = [ref for ref in ([op["geometry"][row] for row in rows if row < len(op["geometry"])] or
                                      op["geometry"][::-1]) if ref["kind"] in ("hole", "boss")]
            if picked:
                holes = [hole for hole in holes if hole["kind"] == picked[0]["kind"]]
            if not picked and op["kind"] in ("chamfer", "thread"):      # (the size of the tool says nothing about a hole)
                self._set_status("Mark a hole in the list or click one in the view first: all holes as large as it are "
                                 "added")
                return
            tool = job_tool(self.job, op["tool"])
            size = picked[0]["d"] if picked else tool["diameter"] if tool else None
            holes = [hole for hole in holes if size is not None and abs(hole["d"] - size) < 0.05]
        new = [hole for hole in holes if not any(self._same_ref(hole, ref) for ref in op["geometry"])]
        first = not op["geometry"]
        if op["kind"] == "chamfer" and new:        # (they replace the whole part, as a pick does)
            op["geometry"][:] = [ref for ref in op["geometry"] if ref["kind"] != "edges"]
        op["geometry"].extend(new)
        fitted = self._fit_drill(op) if first and new and op["kind"] == "drill" else ""
        self._geometry_changed()
        self._set_status(f"{len(new)} hole(s) added{fitted}" if new else "No other hole of this kind stands along the "
                                                                "spindle" if holes or same_size else
                         "The part has no holes along the spindle")

    def _fill_sketch_menu(self, menu):
        menu.clear()
        sketches = [entry for entry in self._window.state["objects"] if entry.get("type") == "sketch"]
        up, op = job_axes(self.job)[2], self._operation()
        for entry in sketches:
            try:
                snapshot = paths.sketch_snapshot(entry)
                level = abs(float(up @ np.asarray(snapshot["frame"][3], float))) > 1.0 - 1e-6
            except Exception as ex:
                cad._dbg(f"CAM sketch {entry.get('name')}: {ex}")
                menu.addAction(f"{entry['name']}   (cannot be read)").setEnabled(False)
                continue
            if not level:
                menu.addAction(f"{entry['name']}   (not parallel to the table)").setEnabled(False)
                continue
            loops, points = snapshot["loops"], snapshot.get("points") or []
            engrave = op is not None and op["kind"] in ("engrave", "laserengrave")
            carve = engrave and op["mode"] == "carve"
            chains = snapshot["chains"] if engrave or op is not None and follows_lines(op) else []
            if not loops and not chains and (engrave or not points or op is not None and op["kind"] == "lasercut"):
                missing = "nothing to engrave" if engrave else "no closed contour"
                menu.addAction(f"{entry['name']}   ({missing})").setEnabled(False)
                continue
            letters = snapshot["text_loops"] if engrave else []
            mixed = bool(letters) and (bool(chains) or len(letters) < len(loops))
            if len(loops) < 2 and not mixed:
                menu.addAction(entry["name"], lambda e=entry: self._add_sketch(e, None))
                continue
            sub = menu.addMenu(entry["name"])
            if mixed:                              # (a sign: its frame or its lines are for another operation)
                sub.addAction("Only the text", lambda e=entry: self._add_sketch(e, paths.TEXT))
            whole = "All lines and contours" if engrave else "All contours"
            if letters and not mixed:
                whole = "The whole text"
            sub.addAction(whole, lambda e=entry: self._add_sketch(e, None))
            sub.addSeparator()
            for index, loop in enumerate(loops[:40]):
                size = np.ptp(_outline(loop), axis=0)
                count = _islands(loops, index, carve) if carve or op is not None and op["kind"] == "pocket" else 0
                sub.addAction(f"Contour {index + 1}   {size[0]:.4g} × {size[1]:.4g} mm" +
                              (f"   ({_islands_text(count, carve)})" if count else ""),
                              lambda e=entry, i=index: self._add_sketch(e, i))
            if len(loops) > 40:
                sub.addAction(f"… and {len(loops) - 40} more contours: only together with the others").setEnabled(False)
        if not sketches:
            menu.addAction("The project has no sketches").setEnabled(False)

    def _add_sketch(self, entry, loop):
        op = self._operation()
        if op is None or self._worker is not None:
            return
        several = self._several(entry["name"], "sketch")
        if several:                                # the job would take the one for the other
            QMessageBox.warning(self, "Sketch", several + ".")
            return
        try:
            snapshot = paths.sketch_snapshot(entry)
        except Exception as ex:
            QMessageBox.warning(self, "Sketch", f"'{entry['name']}' cannot be used: {ex}")
            return
        place = next((i for i, other in enumerate(self.job["sketches"]) if other["name"] == entry["name"]), None)
        note = ""
        if place is None:
            self.job["sketches"].append(snapshot)
        else:
            changed = replace_sketch(self.job, place, snapshot)      # (other operations may use it as well)
            changed = [text for text in changed if not text.startswith(op["name"] + " (")]
            if changed:
                note = f"   The sketch was read again. Check the contour of {'; '.join(changed)}"
        self._sketch_state[entry["name"]] = "ok"
        ref = {"kind": "sketch", "name": entry["name"], "loop": loop}
        if op["kind"] in ("engrave", "laserengrave") and not op["geometry"]:
            note = self._suit_engraving(op, snapshot, loop) + note
        count = _islands(snapshot["loops"], loop) if op["kind"] == "pocket" else 0
        if count and not any(self._same_ref(other, ref) for other in op["geometry"]):
            note = f" — {_islands_text(count)}, All contours keeps {'it' if count == 1 else 'them'}" + note
        self._toggle_ref(ref, note)

    def _refresh_geometry_view(self):
        """Orange: what the selected operation works on (else the free picks); marked lines of its
        list are brighter."""
        op = self._operation()
        target = self._geometry_target() if self._selected.startswith("op:") else self._picked
        if op is not None and op["kind"] in ("face", READ_KIND):
            target = []
        if op is not None and op["kind"] in ("profile", "lasercut") and not target:
            target = [{"kind": "outline"}]
        marked = set()
        if op is not None and op["kind"] not in ("face", READ_KIND):
            marked = {index.row() for index in self.forms[op["kind"]].geometry.selectedIndexes()}
        faces, lines, colors = [], [], []
        entries = {entry["_cam_body"]: entry for entry in self._scene}
        axes, box = job_axes(self.job), job_part_box(self.job)
        def curve(points, color):
            points = np.asarray(points, float)
            if len(points) > 1:
                lines.append(np.stack([points[:-1], points[1:]], axis=1))
                colors.append(np.tile(color, (len(points) - 1, 1)))
        for row, ref in enumerate(target):
            color = (1.0, 0.95, 0.45) if row in marked else PICK_COLOR
            if ref["kind"] == "face":
                entry = entries.get((ref["component"], ref["body"]))
                if entry is not None and 0 <= ref["face"] < len(entry["faces"]):
                    faces.append((entry, ref["face"], color))
            elif ref["kind"] in ("hole", "boss"):
                angle = np.linspace(0.0, 2.0 * math.pi, 49)
                ring = np.c_[ref["c"][0] + 0.5 * ref["d"] * np.cos(angle),
                             ref["c"][1] + 0.5 * ref["d"] * np.sin(angle)]
                # (a hole across the spindle has the coordinates of the side it was picked on)
                carry = np.eye(3) if not ref.get("setup") else \
                    np.asarray(paths.setup_axes(*ref["setup"]), float) @ axes.T
                for z in (ref["top"], ref["bottom"]):
                    curve(np.c_[ring, np.full(len(ring), z)] @ carry, color)
                for k in (0, 12, 24, 36):
                    curve(np.array([(*ring[k], ref["top"]), (*ring[k], ref["bottom"])]) @ carry, color)
            elif ref["kind"] == "sketch":
                sketch = next((s for s in self.job["sketches"] if s["name"] == ref["name"]), None)
                if sketch is None:
                    continue
                O, u, v = (np.asarray(vector, float) for vector in sketch["frame"][:3])
                drawn = [_outline(sketch["loops"][index]) for index in paths.loop_numbers(sketch, ref["loop"]) or ()]
                if op is not None and follows_lines(op) and ref["loop"] is None:
                    drawn += [np.array(chain["pts"], float) for chain in sketch.get("chains") or ()]
                for flat in drawn:
                    curve((O + flat[:, :1] * u + flat[:, 1:] * v) @ axes.T, color)
                pixel = 1.5
                for x, y in (sketch.get("points") or []) if ref["loop"] is None else []:
                    for a, b in ((u, v), (v, u)):
                        curve(np.array([O + x * u + y * v - pixel * a, O + x * u + y * v + pixel * a]) @ axes.T,
                              color)
            elif ref["kind"] == "edges":
                edges = self._upper_edges()
                if edges is not None and len(edges):
                    lines.append(edges)
                    colors.append(np.tile(color, (len(edges), 1)))
            elif ref["kind"] == "outline" and box is not None and self._geometry is not None and \
                    self._geometry_key == job_geometry_key(self.job):
                # (only when the part is prepared: it is not worth a wait)
                for loop in self._geometry.outline():
                    if loop["depth"] and not (op is not None and op["kind"] == "lasercut"):              # (a through hole or a window: "All holes" means those)
                        continue
                    flat = _outline(loop)
                    curve(np.c_[flat, np.full(len(flat), box[1][2])], color)
        self.view.face_overlays = faces
        self.view.set_lines("picked", np.concatenate(lines) if lines else None,
                            np.concatenate(colors) if colors else None, width=3.0, on_top=True)

    # ── picking in the view ───────────────────────────────────────────────────
    def _set_pick(self, mode):
        """None, "faces" (faces and holes) or "origin" (a point for the work origin)."""
        if mode is not None and (self._worker is not None or not self.job["components"]):
            if self._worker is None:
                self._set_status("Import a part first")
            mode = None
        if mode == "faces" and self._part_geometry() is None:
            mode = None
        changed, self._pick = mode != self._pick, mode
        if mode is None and self.status.text() in PICK_HINTS.values():
            self._set_status("")
        for widget, on in [(self.act_pick, mode == "faces"), (self.btn_pick_origin, mode == "origin")] + \
                [(self.forms[kind].pick, mode == "faces") for kind in OPERATION_KINDS if self.forms[kind].pick]:
            blocked = widget.blockSignals(True)
            widget.setChecked(on)
            widget.blockSignals(blocked)
        self._sync_toolbar_check()
        if mode is not None:
            self._pause()
        self._refresh_cut_stock()                  # (the part is seen while something of it is picked)
        self.view.set_pick_mode({"faces": "faces", "origin": "items"}.get(mode))
        if mode == "faces" and changed:
            self._set_status(PICK_HINTS[mode])
        elif mode == "origin" and changed:
            self.view.prepare_measure_pick()
            self._set_status(PICK_HINTS[mode])

    def _sync_toolbar_check(self):
        """A tool button does not hear a blocked action: set it by hand."""
        for button in self.findChildren(QToolButton):
            if button.defaultAction() is self.act_pick:
                button.setChecked(self.act_pick.isChecked())

    def _hole_at(self, geometry, hit):
        """The hole that is looked into or whose wall was hit: (hole reference, z where the line of
        sight enters it) or None."""
        origin, direction, point = hit["origin"], hit["direction"], hit["point"]
        reach = float("inf")
        if point is not None:
            reach = float((np.asarray(point) - origin) @ direction) / max(float(direction @ direction), 1e-30)
        best, op = None, self._operation()
        several = op is not None and op["kind"] == "thread"           # (two threads in one hole: that of the wall counts)
        for hole in threads.thread_holes(geometry) if several else geometry.holes():
            radius, centre = 0.5 * hole["d"], np.asarray(hole["c"], float)
            thread = threads.of_ref(geometry, dict(hole, kind="hole"))
            deep = 0.0 if thread is None else 0.5 * thread["major"] - radius        # (the wall of a modelled thread)
            on_wall = point is not None and -0.03 * radius - 0.05 < \
                math.hypot(point[0] - centre[0], point[1] - centre[1]) - radius < 0.03 * radius + 0.05 + deep \
                and hole["bottom"] - 0.01 <= point[2] <= hole["top"] + 0.01
            inside = False
            for z in (hole["top"], hole["bottom"]):
                if abs(direction[2]) > 1e-12:
                    t = (z - origin[2]) / direction[2]
                    where = origin + t * direction
                    if 0.0 < t < reach + 1e-9 and math.hypot(*(where[:2] - centre)) < radius:
                        inside = True
            if on_wall or inside:
                distance = several and not on_wall, -hole["top"], radius
                if best is None or distance < best[0]:
                    best = (distance, hole)
        return None if best is None else _ref_from_data(dict(best[1], kind="hole"))

    def _on_scene_picked(self, hit):
        if self._pick != "faces" or self._worker is not None:
            return
        geometry, op = self._part_geometry(), self._operation()
        if geometry is None:
            return
        kind = op["kind"] if op is not None and op["kind"] != "face" else None
        if kind in ("engrave", "laserengrave"):
            self._set_status("An engraving takes its lines from a sketch: press From a sketch")
            return
        entry, face = hit["entry"], hit["face"]
        level = 0.0
        if entry is not None and face >= 0:
            name, body = entry["_cam_body"]
            component = next(c for c in self.job["components"] if c["name"] == name)
            if component["bodies"][body]["faces"][face]["planar"]:
                level = float(job_axes(self.job)[2] @ face_signature(component["bodies"][body], face)[3:6])
        if kind == "thread":
            ref = self._hole_at(geometry, hit) or self._boss_at(geometry, hit)
            if ref is None:
                self._set_status("That is no round hole or boss along the spindle")
            else:
                self._toggle_ref(ref)
            return
        if kind != "drill" and level > 0.999:
            self._toggle_ref(_ref_from_data(geometry.face_ref(name, body, face)))
            return
        hole = self._hole_at(geometry, hit)
        if hole is not None:
            self._toggle_ref(hole)
        elif entry is not None:
            self._set_status({
                "drill": "That is no hole along the spindle",
                "chamfer": "Pick the flat face beside the edge (a chamfer it has already is found by itself) or the "
                           "wall of a hole"}.get(kind, "Pick a face that looks to the spindle or the wall of a hole"))

    def _on_origin_picked(self, item):
        if self._pick != "origin":
            return
        point, what = cad.assembly_reference_point(item)
        origin = self.job["setup"]["origin"]
        for axis in "xyz":
            origin[axis] = "point"
        origin["point"] = [round(float(value), 6) + 0.0 for value in point]
        self._set_pick(None)
        self._after_setup_change()
        self._set_status(f"Work origin on the {what}")

    # ── library ───────────────────────────────────────────────────────────────
    def _open_library(self, tab):
        if self._worker is not None:
            return
        op = self._operation()
        select = self.job["machine"]["uid"] if tab else op["tool"] if op is not None else None
        dialog = LibraryDialog(self, tab, select)
        cad._set_dark_title_bar(dialog)
        if dialog.exec_() != QDialog.Accepted:
            return
        changed = []
        for index, tool in enumerate(self.job["tools"]):
            other = next((item for item in LIBRARY["tools"] if item["uid"] == tool["uid"]), None)
            if other is not None and other != tool:
                changed.append(("tools", index, other))
        machine = next((item for item in LIBRARY["machines"] if item["uid"] == self.job["machine"]["uid"]), None)
        if machine is not None and machine != self.job["machine"]:
            changed.append(("machine", None, machine))
        if changed:
            names = "\n".join(f"• {item['name']}" for _key, _index, item in changed)
            if QMessageBox.question(
                    self, "Tools of this job", f"The library now has other values for\n{names}\n\nTake them into "
                    "this job? The toolpaths that use them are calculated again.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                for key, index, item in changed:
                    if key == "tools":
                        old, self.job["tools"][index] = self.job["tools"][index], copy.deepcopy(item)
                        for op in self.job["operations"]:       # as when another tool is chosen
                            if op["tool"] == item["uid"]:
                                self._follow_tool(op, old, self.job["material"])
                        for op in self.job["operations"]:       # its type may have changed
                            if op["tool"] == item["uid"] and not paths.tool_fits(op, item):
                                self._set_status(f"{op['name']}: '{item['name']}' does not fit, choose another tool")
                    else:
                        before, self.job["machine"] = self.job["machine"]["kind"], copy.deepcopy(item)
                        self._suit_machine(before)
        self._changed()
        self._rebuild_tree()
        self._show_page()

    # ── save, new, load ───────────────────────────────────────────────────────
    def _save(self):
        """Put the job into its entry of the project; True when saved. Also while a calculation runs:
        that works on a snapshot of its own."""
        self.commit_field()
        entry = self._window._bound_cam_entry()
        data = job_to_data(self.job)
        if entry is not None:
            self._window._store_cam_in_entry(entry, data)
        else:
            entry = self._window._create_cam_entry(data)
        self._mark_saved()
        self._set_status(f"Saved in {entry['name']} — it is written to disk with the project (File → Save)")
        return True

    def _new_job(self):
        if self._worker is None and self._confirm_close():     # Save / Discard / Cancel
            self._window._cam_entry = None
            self.load_job(job_new(), "New CAM job — import a part")

    def load_job(self, job, status=""):
        """Show another job (an entry of the Objects explorer, or a new one)."""
        self._drop_worker()
        self._drop_play()
        self._set_pick(None)
        for component in self.job["components"]:   # (their pictures belong to this view)
            for body in component["bodies"]:
                body.pop("_render", None)
        if job is not self.job:
            self.job.clear(); self.job.update(job)
        self._selected, self._picked = "stock", []
        self._geometry = self._geometry_key = self._written = self._export_stem = None
        self._forget_results()
        self._refresh_all()
        self._reset_history()
        self._mark_saved()
        self.view.fit_all()
        self.view.setFocus()                      # Space plays from the beginning
        if status:
            self._set_status(status)
        self._tell_notes()

    def _tell_notes(self):
        """What job_from_data could not read."""
        notes = self.job.get("_notes")
        if notes:
            self._shown_issues = [issue("warning", "load", text) for text in notes]
            self._fill_messages("Read from the project:")
            self.tabs.setCurrentIndex(1)

    # ── results: what is up to date, picture, G-code, messages ────────────────
    def _refresh_keys(self):
        """The key every toolpath has to have; an operation that cannot have one gets None."""
        self._keys = {}
        if job_stock_box(self.job) is None:
            return
        for op in self.job["operations"]:
            try:
                self._keys[op["uid"]] = operation_key(self.job, op)
            except Exception as ex:
                if not isinstance(ex, paths.CamError):
                    cad._dbg(f"CAM operation key failed: {ex!r}")
                self._keys[op["uid"]] = None

    def _is_current(self, op):
        toolpath = self._results.get(op["uid"])
        return toolpath is not None and toolpath.get("key") is not None and \
            toolpath["key"] == self._keys.get(op["uid"])

    def _all_current(self):
        operations = enabled_operations(self.job)
        return bool(operations) and all(self._is_current(op) for op in operations)

    def _program_key(self):
        return (tuple(self._keys.get(op["uid"]) for op in enabled_operations(self.job)),
                output_key(self.job, self._job_title()))

    def _check_key(self):
        """What the result of the check belongs to: the program and the clamps, which are not in it"""
        return self._program_key(), json.dumps(self.job["setup"]["clamps"], sort_keys=True)

    def _refresh_results(self):
        """After a change: which toolpaths are outdated, and does the G-code still fit?"""
        self._pause()
        if self._play is not None and state_key(job_state(self.job)) != self._play_key:
            self._drop_play()
        self._refresh_keys()
        self._refresh_operation_items()
        self._refresh_paths()
        self._show_programs(self._programs_fit())
        if self._issues_key is not None and self._issues_key != self._check_key():
            self._issues = self._issues_key = None
        self._refresh_messages()

    def _programs_fit(self):
        """Whether the G-code belongs to the job as it is; if not, it is written soon when that is quick."""
        if self._all_current() and self._programs_key == self._program_key():
            return True
        self._program_timer.stop()
        pieces = 0 if self._timeline is None else len(self._timeline["codes"])
        if self._all_current() and self._geometry is not None and pieces <= AUTO_PROGRAM_PIECES:
            self._program_timer.start()
        return False

    def _rebuild_programs(self):
        """New G-code for a moved origin or other output settings; the toolpaths stay."""
        if self._worker is not None or not self._all_current() or self._geometry is None or \
                self._geometry_key != job_geometry_key(self.job):
            return
        toolpaths = [self._results[op["uid"]] for op in enabled_operations(self.job)]
        for op, toolpath in zip(enabled_operations(self.job), toolpaths):
            toolpath["name"] = op["name"]
        try:
            job = job_state(self.job)
            self._programs = make_programs(job, toolpaths, self._geometry, self._job_title())
            self._time, self._op_times = estimate_time(job, toolpaths, self._geometry)
        except Exception as ex:
            cad._trace("CAM G-code:\n" + traceback.format_exc())
            self._programs, self._programs_key = [], None
            self._set_status(f"The G-code could not be written: {ex}")
            return
        self._programs_key = self._program_key()
        self._line_maps, self._line_tables = {}, {}
        self._refresh_paths()                      # (the clearance shows in the links)
        self._refresh_operation_items()
        self._show_programs(True)

    def _shown_toolpaths(self):
        """[(operation, toolpath)] in the view; an outdated one is grey, one made before the part was
        turned over would lie somewhere beside it and is not shown."""
        setup = (self.job["setup"]["up"], self.job["setup"]["turn"])
        return [(op, self._results[op["uid"]]) for op in enabled_operations(self.job)
                if op["uid"] in self._results and self._results[op["uid"]]["moves"] and
                self._results[op["uid"]].get("setup", setup) == setup]

    def _path_colors(self):
        return {op["uid"]: PATH_COLORS[index % len(PATH_COLORS)] for index, op in enumerate(self.job["operations"])}

    def _clearance_height(self):
        box = job_stock_box(self.job)
        return 0.0 if box is None else float(box[1][2]) + self.job["setup"]["clearance"]

    def _refresh_paths(self, force=False):
        """Lines of the toolpaths in the view, only when something about them changed."""
        shown = self._shown = self._shown_toolpaths()
        colors = self._path_colors()
        key = (tuple((op["uid"], id(toolpath), self._is_current(op), colors[op["uid"]])
                     for op, toolpath in shown), round(self._clearance_height(), 6))
        fresh = key != self._timeline_key
        if not fresh and not force:
            self._refresh_clock()
            return
        if fresh:
            self._drop_play()
            self._timeline_key = key
            self._line_maps, self._line_tables = {}, {}
            self._timeline = build_timeline([toolpath for _op, toolpath in shown], self._clearance_height()) \
                if shown else None
        timeline = self._timeline
        self.view.issue_point = None
        if timeline is None or not len(timeline["codes"]):
            for name in ("inside", "region", "feed", "rapid"):
                self.view.set_lines(name)
            self._refresh_clock(fresh)
            return
        P, codes = timeline["points"], timeline["codes"]
        pieces = np.stack([P[:-1], P[1:]], axis=1)
        table = np.array([colors[op["uid"]] if self._is_current(op) else OLD_COLOR for op, _t in shown])
        feed = np.flatnonzero(codes != CODE_RAPID)
        rgb = table[timeline["ops"][feed]]
        current = np.array([self._is_current(op) for op, _t in shown])[timeline["ops"][feed]]
        rgb[(codes[feed] == CODE_RAMP) & current] = RAMP_COLOR
        lead = (codes[feed] == CODE_LEAD) & current
        rgb[lead] = 0.5 * rgb[lead] + 0.5
        self.view.set_lines("feed", pieces[feed], rgb, width=2.0, order=feed)
        # cuts into the solid part have to be looked at before they are confirmed, but nothing of the part is
        # open there yet: they show through it, thinner, with the outline of what they may take away
        solid = np.array([bool(toolpath.get("allowed")) for _op, toolpath in shown])[timeline["ops"][feed]]
        self.view.set_lines("inside", pieces[feed[solid]], rgb[solid], width=1.2, order=feed[solid], inside=True)
        outlines, tints = [], []
        for (_op, toolpath), color in zip(shown, table):
            for item in toolpath.get("allowed") or ():
                for loop in item["region"]:
                    ring = np.c_[np.asarray(loop, float), np.full(len(loop), item["bottom"])]
                    outlines.append(np.stack([ring, np.roll(ring, -1, 0)], axis=1))
                    tints.append(np.tile(color, (len(ring), 1)))
        self.view.set_lines("region", np.concatenate(outlines) if outlines else None,
                            np.concatenate(tints) if tints else None, width=1.2, inside=True)
        rapid = np.flatnonzero(codes == CODE_RAPID) if self.act_show_rapids.isChecked() else np.zeros(0, int)
        self.view.set_lines("rapid", pieces[rapid], RAPID_COLOR, dashed=True, width=1.2, order=rapid)
        self._refresh_clock(fresh)

    # -- the time of the job: slider, tool, stock --
    def _why_nothing_plays(self):
        """"" when the job can be played, else what is missing."""
        operations = enabled_operations(self.job)
        if not (self.job["components"] or self.job.get("program")) or not self.job["operations"]:
            return "Nothing to play yet: " + "import a part, " * (not self.job["components"]) + \
                "add operations, then Generate (F5)"
        if job_stock_box(self.job) is None or not operations:
            return f"Nothing to play: no {'operation' if not operations else 'part'} is ticked in the job"
        for word, some in (("not calculated", [op["name"] for op in operations if op["uid"] not in self._results]),
                           ("outdated", [op["name"] for op in operations if op["uid"] in self._results and
                                         not self._is_current(op)])):
            if some:
                return "Nothing to play: " + ", ".join(some[:3]) + (f" and {len(some) - 3} more" if len(some) > 3 else "") + \
                    f" {'is' if len(some) == 1 else 'are'} {word}. Generate (F5) first"
        if self._timeline is None or not len(self._timeline["codes"]):
            return "Nothing to play: no operation has a toolpath, see Messages"
        return ""

    def _refresh_clock(self, fresh=False):
        """The times of all moves, when they can be played; without them the slider counts moves. fresh: other
        toolpaths, all of them are shown."""
        key = None if self._why_nothing_plays() else (self._timeline_key, self._program_key())
        if key == self._clock_key and not fresh:
            self._refresh_labels()                 # (a new name, or another reason why nothing plays)
            return
        self._pause(False)
        pieces, self._clock_key, self._clock = None if fresh else self._pieces_done(), key, None
        if key is not None:
            try:
                self._clock = sim.Clock(job_state(self.job), [toolpath for _op, toolpath in self._shown], self._timeline)
            except Exception as ex:                # the moves can still be looked at
                cad._trace(f"CAM playback: {ex}\n" + traceback.format_exc())
        count = 0 if self._timeline is None else len(self._timeline["codes"])
        top = count if self._clock is None else max(1, int(round(1000.0 * self._clock.duration)))      # ms
        blocked = self.slider.blockSignals(True)
        self.slider.setRange(0, top)
        self.slider.setPageStep(max(1, top // 50))
        self.slider.setSingleStep(1 if self._clock is None else max(1, top // 500))
        self.slider.blockSignals(blocked)
        self.slider.setEnabled(count > 0)
        self._show_move(count if pieces is None else min(pieces, count))

    def _pieces_done(self):
        """How many pieces of the timeline the tool has done."""
        if self._clock is None:
            return self.slider.value()
        _tip, piece, part = self._clock.position(self._now)
        return piece + int(part >= 1.0)

    def _on_slider(self, value):
        if self._clock is None:
            self._show_move(value)
        else:
            self._show_time(math.inf if value >= self.slider.maximum() else value / 1000.0)
        self._follow_code()

    def _on_slider_action(self, action):
        """The arrow keys go from move to move."""
        step = {QSlider.SliderSingleStepAdd: 1, QSlider.SliderSingleStepSub: -1}.get(action)
        if step is None or self._clock is None:
            return
        done = self._pieces_done()
        if step < 0 and self._now > self._clock.time_of(done - 1) + 1e-9:
            step = 0                               # (back to the start of this move)
        self._show_move(min(max(done + step, 0), len(self._clock.times)))
        self._follow_code()

    def _go_to(self, t):
        """The time t of the job, playing or not."""
        if self._preparing():
            return
        if self._clock is None:
            self._show_move(0 if t <= 0 else self.slider.maximum())
        else:
            self._show_time(t)
        self._follow_code()

    def _step_operation(self, step):
        """To the start of the operation before or after."""
        if self._clock is None:
            self._set_status(self._why_nothing_plays())
            return
        starts = [0.0] + [start for _place, start, _end in self._clock.operations[1:]]
        # (while it plays, a second click soon after the first one means the operation before)
        near = 1.5 * self.cb_speed.currentData() if self._playing else 1e-6
        if step > 0:
            self._go_to(min([start for start in starts if start > self._now + 1e-6], default=math.inf))
        else:
            self._go_to(max([start for start in starts if start < self._now - near], default=0.0))

    def _show_move(self, value):
        """The path up to a move (so many pieces are done) and the tool standing there."""
        timeline, clock = self._timeline, self._clock
        if clock is not None:
            self._show_time(0.0 if value <= 0 else math.inf if value >= len(clock.times) else clock.time_of(value - 1))
            return
        reason = self._why_nothing_plays()
        self.view.path_end = None
        self.lbl_clock.setText(""); self.lbl_next.setText("")
        self.lbl_next.hide()                       # (the reason needs the whole line)
        if timeline is None or not len(timeline["codes"]):
            self.view.path_shown = self.view.tool_marker = None
            self.view.tool_inside = False
            self.lbl_move.setText(reason)
            self.lbl_move.setToolTip(reason)
            self.view.update()
            return
        count = len(timeline["codes"])
        value = min(max(value, 0), count)
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(blocked)
        self.view.path_shown = None if value >= count else value
        op, toolpath = self._shown[int(timeline["ops"][max(0, value - 1)])]
        self._show_tool(timeline["points"][value], toolpath["tool"], toolpath, value >= count, max(0, value - 1))
        text = reason if value >= count else self._place_text(op, timeline["points"][value], self._kind(max(0, value - 1)))
        self.lbl_move.setText(text)
        self.lbl_move.setToolTip(reason)
        self.lbl_clock.setText(f"{value} / {count} moves")
        self.view.update()

    def _show_piece(self, piece):
        """The end of a piece of the path, at a tool change still with the tool that has made it."""
        if self._clock is None:
            self._show_move(piece + 1)
        else:
            self._show_time(self._clock.moment(piece))

    def _show_time(self, t):
        """Tool, path, stock and labels at the time t; the slider goes there."""
        clock, timeline = self._clock, self._timeline
        self._now = t = min(max(t, 0.0), clock.duration)
        tip, piece, part = clock.position(t)
        at_end = t >= clock.duration
        op, toolpath = self._shown[int(timeline["ops"][piece])]
        tool = self._shown[int(clock.tools[piece])][1]["tool"]
        self.view.path_shown = None if at_end else piece + int(part >= 1.0)
        rapid = timeline["codes"][piece] == CODE_RAPID
        self.view.path_end = None if not 0.0 < part < 1.0 or rapid and not self.act_show_rapids.isChecked() else \
            (timeline["points"][piece], tip, RAPID_COLOR if rapid else self._path_colors()[op["uid"]])
        self._show_tool(tip, tool, toolpath, at_end, piece)
        if self.view.cut_stock is not None:
            self._surface.update(self._play.seek(t))
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(self.slider.maximum() if at_end else int(round(1000.0 * t)))
        self.slider.blockSignals(blocked)
        self._show_labels(t, tip, piece, op)
        self.view.update()

    def _show_tool(self, tip, tool, toolpath, at_end, piece):
        if tool is not None and tool["kind"] == "laser":
            tool = dict(tool, on=int(self._timeline["codes"][piece]) == CODE_CUT)
        self.view.tool_marker = None if at_end or tool is None else (tip, tool)
        self.view.tool_inside = bool(toolpath.get("allowed")) and not self.view.part_hidden()

    def _kind(self, piece):
        if laser.is_laser(self._shown[int(self._timeline["ops"][piece])][1]):
            return "laser on" if int(self._timeline["codes"][piece]) == CODE_CUT else "laser off"
        return {CODE_RAPID: "rapid", CODE_CUT: "cut", CODE_RAMP: "down", CODE_LEAD: "lead"}[
            int(self._timeline["codes"][piece])]

    def _place_text(self, op, point, kind):
        zero = self.view.work_origin
        work = point if zero is None else np.asarray(point) - zero
        name = op["name"] if len(op["name"]) <= 24 else op["name"][:23] + "…"
        return f"{name}: X {work[0]:.3f}  Y {work[1]:.3f}  Z {work[2]:.3f}  ({kind})"

    def _left_out(self):
        """Which operations are not in what is played, though the job has them."""
        shown = {op["uid"] for op, _toolpath in self._shown}
        names = [op["name"] for op in enabled_operations(self.job) if op["uid"] not in shown]
        return f"Without {', '.join(names)}: no toolpath, see Messages" if names else ""

    def _show_labels(self, t, tip, piece, op):
        clock = self._clock
        change = next(((when, new) for when, _old, new in reversed(clock.changes) if when <= t), None)
        later = next(((when, new) for when, _old, new in clock.changes if when > t), None)
        kind = self._kind(piece)
        if t < clock.duration and clock.waiting(t) > 0.0:
            # the spindle runs up before the first move of an operation, else it is a dwell
            starts = [start for _place, start, _end in clock.operations if start <= t]
            kind = "the spindle runs up" if starts and clock.position(starts[-1])[1] >= piece - 1 else "waits"
        text = self._place_text(op, tip, kind)
        # what the hand has to do is told for a while: while it plays fast, that is only a moment
        if change is not None and t < clock.duration and \
                t - change[0] <= max(clock.waiting(change[0]), 2.0 * self.cb_speed.currentData() * self._playing):
            note, color = "Tool change: " + tool_label(self._shown[change[1]][1]["tool"]), WARNING_COLOR
        elif later is not None:
            # (the tool first: a narrow window cuts the end off)
            note, color = f"Next: {tool_label(self._shown[later[1]][1]['tool'])}, at {format_time(later[0])}", HINT_COLOR
        else:
            note = self._left_out()
            color = WARNING_COLOR if note else HINT_COLOR
        self.lbl_move.setText(text)
        self.lbl_move.setToolTip("")
        self.lbl_next.setToolTip(note)
        if self.lbl_next.isHidden():
            self.lbl_next.show()
            self.layout().activate()               # (the width it gets counts below)
        self.lbl_next.setText(self.lbl_next.fontMetrics().elidedText(note, Qt.ElideRight, max(self.lbl_next.width(), 80)))
        if color != self.lbl_next.property("color"):
            self.lbl_next.setProperty("color", color)
            self.lbl_next.setStyleSheet(f"color:{color};")
        self.lbl_clock.setText(format_time(t, clock.duration))

    def _refresh_labels(self):
        """The same moment, told anew."""
        if self._clock is None:
            self._show_move(self.slider.value())
            return
        tip, piece, _part = self._clock.position(self._now)
        self._show_labels(self._now, tip, piece, self._shown[int(self._timeline["ops"][piece])][0])

    def _piece_of(self, item):
        """The piece of the timeline a message is about: its move, or the first one of the operation whose tool comes
        to its place. None: no moment of the job."""
        timeline = self._timeline
        if timeline is None or not len(timeline["codes"]):
            return None
        uids = [op["uid"] for op, _toolpath in self._shown]
        own = np.ones(len(timeline["codes"]), dtype=bool)
        if item["op"] is not None:
            if item["op"] not in uids:
                return None
            own = timeline["ops"] == uids.index(item["op"])
        if item["move"] is not None and item["op"] is not None:
            found = np.flatnonzero(own & (timeline["moves"] == item["move"]))
            return int(found[-1]) if len(found) else None
        if item["point"] is None:
            return None
        point, found = np.asarray(item["point"], float), np.flatnonzero(own)
        a, b = timeline["points"][found], timeline["points"][found + 1]
        d = b - a
        way = np.clip(((point - a)[:, :2] * d[:, :2]).sum(1) / np.maximum((d[:, :2]**2).sum(1), 1e-12), 0.0, 1.0)
        way[(d[:, :2]**2).sum(1) < 1e-12] = 1.0     # (straight down: where it ends)
        near = a + d * way[:, None]
        radius = np.array([0.5 * toolpath["tool"]["diameter"] for _op, toolpath in self._shown])[timeline["ops"][found]]
        aside = np.maximum(np.hypot(*(near - point)[:, :2].T) - radius, 0.0) + np.maximum(near[:, 2] - point[2], 0.0)
        return int(found[np.argmax(aside <= aside.min() + 0.05)]) if len(found) else None

    # -- playing --
    def _preparing(self):
        return self._worker is not None and self._worker.work is prepare_playback

    def _leave_field(self):
        """A button of the bar was clicked: a value being typed counts, and Space plays from now on."""
        self.commit_field()
        self._focus_view()

    def _focus_view(self):
        """Space plays from now on: the view gets the focus, unless something has it where Space plays anyway, or a
        button of the bar."""
        focus = self.focusWidget()
        if focus is None or self.pages.isAncestorOf(focus) or focus is self.cb_speed or focus is self.cb_program or \
                isinstance(focus, QAbstractButton) and focus not in self._play_buttons:
            self.view.setFocus()

    def _play_pause(self):
        if self._worker is not None:
            return
        if self._playing:
            self._pause()
            return
        self.commit_field()
        if self._clock is None:
            self._set_status(self._why_nothing_plays() or "Nothing to play")
        elif self._want_stock and self._play is None:
            self._prepare_play("play")
        else:
            self._play_on()

    def _play_on(self):
        if self._clock is None or self._worker is not None:
            return
        if self._now >= self._clock.duration:
            self._go_to(0.0)
        self._set_pick(None)
        self._playing, self._played_at = True, time.perf_counter()
        self.btn_play.setIcon(_icon("pause"))
        self._play_timer.start(0)

    def _pause(self, follow=True):
        """Also when nothing plays. follow: the G-code shows where the tool stands now."""
        if not self._playing:
            return
        self._playing = False
        self._play_timer.stop()
        self.btn_play.setIcon(_icon("play"))
        if follow:
            self._follow_code()
            self._refresh_labels()                 # (while it plays, a tool change is told longer than it takes)

    def _play_step(self):
        """One picture: the time that has gone by times the speed. A slow picture makes the next step longer, nothing
        queues up."""
        if not self._playing or self._clock is None:
            return
        now = time.perf_counter()
        passed, self._played_at = min(now - self._played_at, 2.0), now
        if not self.slider.isSliderDown():         # (the user holds the time)
            t = self._now + passed * self.cb_speed.currentData()
            self._show_time(t)
            if t >= self._clock.duration:
                self._pause()
                return
            self._follow_code()
        self._play_timer.start(max(1, 16 - int(1000.0 * (time.perf_counter() - now))))

    def _follow_code(self):
        """The G-code line of the tool; now and then while it plays, and only when it can be seen."""
        now = time.perf_counter()
        if self._timeline is None or self.tabs.currentIndex() != 0 or self._out_panel_state["collapsed"] or \
                self._playing and now - self._code_at < 0.12:
            return
        self._code_at = now
        done = self._pieces_done()
        if self._clock is not None and self._clock.position(self._now)[2] not in (0.0, 1.0):
            done += 1                              # (the line it is at)
        self._mark_code_line(done)

    def _next_crash(self):
        """To the next rapid move that goes through material."""
        if self._play is None or self._clock is None or not self._play.crashes:
            return
        self._pause()
        times = [self._clock.time_of(piece) for piece, _depth in self._play.crashes]
        self._go_to(min([t for t in times if t > self._now + 1e-6], default=times[0]))

    # -- the stock while it is cut --
    def _stock_kind(self):
        return next(kind for kind, act in self._color_actions.items() if act.isChecked())

    def _prepare_play(self, after=""):
        """The stock at any time of the job is worked out by the worker."""
        self._pause()
        self._set_pick(None)
        self._program_timer.stop()
        state = job_state(self.job)
        fits = self._programs and self._programs_key == self._program_key()
        options = {"play": self._play, "toolpaths": [toolpath for _op, toolpath in self._shown],
                   "geometry": self._geometry if self._geometry_key == job_geometry_key(self.job) else None,
                   "timeline": self._timeline, "programs": self._programs if fits else (),
                   "compare": self._stock_kind() == sim.COMPARED}
        self._run(CamWorker(state, options, work=prepare_playback), self._on_play_ready, after,
                  "Preparing the playback...")

    def _on_play_ready(self, result, worker):
        if worker is not self._worker:
            return
        if state_key(job_state(self.job)) != self._running_key[1] or self._clock is None or \
                worker.options["timeline"] is not self._timeline:
            self._after = ""
            self._set_status("The job changed meanwhile — start again")
            return
        self._play, self._play_key = result["play"], self._running_key[1]
        if result["geometry"] is not None and self._geometry is None:
            self._geometry, self._geometry_key = result["geometry"], job_geometry_key(self.job)
        if worker.options["programs"] is self._programs:
            self._line_maps, self._line_tables = result["line_maps"], {}
        crashes = self._play.crashes
        self._set_status(f"The stock is shown in cells of {self._play.cell:.2g} mm" + (
            f" — {len(crashes)} rapid move{'s go' if len(crashes) > 1 else ' goes'} through material, up to {max(deep for _piece, deep in crashes):.2f} mm "
            "deep (red)" if crashes else "") + (f" — {self._left_out()}" if self._left_out() else ""))

    def _drop_play(self):
        """The job has changed, or is gone: what was prepared does not show it any more."""
        self._pause(False)
        if self.status.text().startswith("The stock is shown"):
            self._set_status("")
        self._play = self._surface = self._play_key = None
        self._refresh_cut_stock()

    def _on_cut_toggled(self, on):
        """The user wants to see the stock being cut, or not."""
        if self._setting:
            return
        self.commit_field()
        if on and self._clock is None:
            self._set_status(self._why_nothing_plays() or "Nothing to play")
        elif self._worker is None:
            self._want_stock = on
            if on and self._pick is not None:
                self._set_pick(None)
            if on and self._play is None:
                self._prepare_play("play" * self._playing)
        self._refresh_cut_stock()

    def _on_stock_colors(self):
        """Who chooses colours wants to see them: the stock is switched on."""
        self.commit_field()
        if self._clock is None:
            self._set_status(self._why_nothing_plays() or "Nothing to play")
        elif self._worker is None:
            self._want_stock = True
            if self._pick is not None:
                self._set_pick(None)
            if self._play is None or self._stock_kind() == sim.COMPARED and not self._play.compared:
                self._prepare_play("play" * self._playing)
        self._refresh_cut_stock()

    def _refresh_cut_stock(self):
        """The stock at the time of the slider in the wanted colours; or not, then the button says so."""
        play, kind = self._play, self._stock_kind()
        on = play is not None and self._want_stock and self._pick is None and self._clock is not None and \
            not self._preparing() and (kind != sim.COMPARED or play.compared)
        self._setting = True
        self.act_cut.setChecked(on or self._preparing() and self._want_stock)
        self._setting = False
        self.view.hide_part, self.view.hide_paths = self.act_hide_part.isChecked(), self.act_hide_paths.isChecked()
        crashes = len(play.crashes) if play is not None else 0
        self.btn_crash.setVisible(crashes > 0)
        self.btn_crash.setText(f"⚠ {crashes} rapid move{'s' * (crashes != 1)} through material")
        if not on:
            self.view.set_cut_stock(None)
            self.legend.set_rows(())
            return
        tiles = play.seek(self._now)
        if self._surface is None:
            self._surface = sim.Surface(play)
        colors, rows = self._stock_colors(kind)
        if self._surface.kind != kind:
            self._surface.paint(kind, colors)
        else:
            self._surface.update(tiles)
        self.view.set_cut_stock(self._surface)
        self.legend.set_rows(rows)
        self._show_time(self._now)

    def _stock_colors(self, kind):
        """(colours of the classes of sim.Surface, rows of the legend)"""
        rapid = [(RAPID_CUT_COLOR, "Cut by a rapid move")] if self._play.crashes else []
        if kind == sim.MATERIAL:
            return MATERIAL_COLORS, rapid
        if kind == sim.OPERATION:
            colors = self._path_colors()
            rows = [(colors[op["uid"]], op["name"]) for op, _toolpath in self._shown]
            return [MATERIAL_COLORS[0], RAPID_CUT_COLOR, *(color for color, _name in rows)], \
                [(None, "Cut last by"), *rows, (MATERIAL_COLORS[0], "Not cut"), *rapid]
        def steps(limits, colors):
            limits = [sim.FIT_TOL, *limits]
            return [(color, f"{low:g} – {high:g} mm") for low, high, color in zip(limits, limits[1:], colors)] + \
                [(colors[-1], f"more than {limits[-1]:g} mm")]
        there = self._play.meanings()
        rows = [(None, "Still too high"), *reversed(steps(sim.MORE, MORE_COLORS)), (COMPARED_COLORS[1], "Fits the part"),
                (None, "Cut too deep"), *steps(sim.LESS, LESS_COLORS), *rapid, (None, "Besides"),
                (COMPARED_COLORS[0], "Stock beside the part")]
        rows += [(color, text) for what, color, text in (
            (sim.TAB, COMPARED_COLORS[2], "Holding tab"),
            (sim.ALLOWED, COMPARED_COLORS[3], "Cut you allow in the solid part"),
            (sim.HIDDEN, COMPARED_COLORS[4], "Fits; what is under the overhang cannot be seen")) if what in there]
        return [MATERIAL_COLORS[0], RAPID_CUT_COLOR, *COMPARED_COLORS, *MORE_COLORS, *LESS_COLORS], rows

    # -- G-code tab --
    def _show_programs(self, fits):
        """Fill the G-code tab, or say why it is empty."""
        programs = self._programs if fits else []
        labels = [f"{index}.  " + (tool_label(p["tool"]) if p.get("tool")
                                   else str(p.get("title") or "Program")) for index, p in enumerate(programs, 1)]
        if labels != [self.cb_program.itemText(i) for i in range(self.cb_program.count())]:
            index = self.cb_program.currentIndex()
            blocked = self.cb_program.blockSignals(True)
            self.cb_program.clear()
            self.cb_program.addItems(labels)
            self.cb_program.setCurrentIndex(max(0, min(index, len(labels) - 1)) if labels else -1)
            self.cb_program.blockSignals(blocked)
        self.cb_program.setVisible(len(programs) > 1)
        if programs:
            text = f"{len(programs)} files, one per tool" if len(programs) > 1 else "One file"
            self.lbl_program.setText(text + ". Click a line to see the move.")
        elif self._results and any(self._results.get(op["uid"]) is not None
                                   for op in enabled_operations(self.job)):
            self.lbl_program.setText("The job has changed — Generate (F5) makes new G-code."
                                     if not self._all_current() else "No toolpath to write — see Messages."
                                     if fits else "Writing…")
        else:
            self.lbl_program.setText("No G-code yet — add operations, then Generate (F5).")
        self.lbl_time.setText(f"Run time about {format_time(self._time)}" if programs else "")
        written = bool(programs) and not self.txt_code.toPlainText()
        self._show_program()
        if written and self.slider.value() < self.slider.maximum():     # (at the end: the first program, from its top)
            self._mark_code_line(self._pieces_done())

    def _show_program(self):
        index = self.cb_program.currentIndex()
        fits = self._programs and self.cb_program.count() == len(self._programs)
        text = self._programs[index]["text"] if fits and 0 <= index < len(self._programs) else ""
        if text != self.txt_code.toPlainText():
            blocked = self.txt_code.blockSignals(True)
            self.txt_code.setPlainText(text)
            self.txt_code.setExtraSelections([])
            self.txt_code.blockSignals(blocked)

    def _on_program_chosen(self):
        """The user reads another file: while it plays, the G-code would go back to that of the tool at once."""
        if self._playing:
            self._pause(False)
            self._refresh_labels()
        self._focus_view()

    def _line_map(self, index):
        """{line: timeline piece} of program `index`."""
        if index not in self._line_maps and self._timeline is not None:
            places = {op["uid"]: number for number, (op, _toolpath) in enumerate(self._shown_toolpaths())}
            self._line_maps[index] = line_pieces(self._programs[index], self._timeline, places)
        return self._line_maps.get(index, {})

    def _on_code_line(self):
        index = self.cb_program.currentIndex()
        if self._worker is not None or not 0 <= index < len(self._programs) or \
                not self.txt_code.toPlainText():
            return
        line = self.txt_code.textCursor().blockNumber() + 1
        table = self._line_map(index)
        self._highlight_line(line)
        if not table:
            return
        self._pause(False)
        if line not in table:                      # the first lines of a program: its start; the last ones: its end
            line = max((number for number in table if number < line), default=min(table))
        # at a tool change two places belong to one time: the old tool up there until the program stops for the change
        # or ends, then the new one above its start
        piece, uids = table[line], {toolpath["op"] for toolpath in self._programs[index]["toolpaths"]}
        changed = self._clock is not None and piece >= 0 and \
            self._shown[int(self._clock.tools[piece])][0]["uid"] not in uids
        block = self.txt_code.document().findBlockByNumber(line - 1).previous()
        while not changed and block.isValid() and table.get(block.blockNumber() + 1) == piece:
            changed, block = block.text().startswith("M0"), block.previous()
        if changed:
            self._show_move(piece + 1)
        else:
            self._show_piece(piece)

    def _mark_code_line(self, value):
        """The G-code line of the move the slider stands on."""
        if not self._programs or self.cb_program.count() != len(self._programs) or self._timeline is None or \
                not self._line_maps and len(self._timeline["codes"]) > AUTO_PROGRAM_PIECES:
            return
        for index in range(len(self._programs)):
            if index not in self._line_tables:         # pieces, ascending, and the first line of each
                table = self._line_map(index)
                pieces, first = np.unique(np.fromiter(table.values(), np.int64, len(table)), return_index=True)
                self._line_tables[index] = pieces, np.fromiter(table, np.int64, len(table))[first]
            pieces, lines = self._line_tables[index]
            if len(pieces) and (value - 1 <= pieces[-1] or index == len(self._programs) - 1):
                line = int(lines[min(np.searchsorted(pieces, value - 1), len(lines) - 1)])
                if self.cb_program.currentIndex() != index:
                    self.cb_program.setCurrentIndex(index)
                if self.txt_code.textCursor().blockNumber() != line - 1 or not self.txt_code.extraSelections():
                    blocked, first = self.txt_code.blockSignals(True), self.txt_code.verticalScrollBar().value()
                    self.txt_code.setTextCursor(QTextCursor(self.txt_code.document().findBlockByNumber(line - 1)))
                    if self.txt_code.verticalScrollBar().value() != first:     # it was out of sight
                        self.txt_code.centerCursor()
                    self.txt_code.blockSignals(blocked)
                    self._highlight_line(line)
                return

    def _highlight_line(self, line):
        selection = QTextEdit.ExtraSelection()
        selection.format.setBackground(QColor("#315f94"))
        selection.format.setProperty(QTextFormat.FullWidthSelection, True)
        selection.cursor = QTextCursor(self.txt_code.document().findBlockByNumber(line - 1))
        self.txt_code.setExtraSelections([selection])

    # -- messages tab --
    def _source_issues(self):
        """What only the window can know: the state of the sources in the project."""
        out = []
        for component in self.job["components"]:
            status = self._status.get(id(component), "ok")
            if component["visible"] and status == "outdated":
                out.append(issue("warning", "source", f"The source of '{component['name']}' has changed since "
                                 "it was read: Update reads it again."))
            elif component["visible"] and status == "missing":
                out.append(issue("info", "source", f"The source of '{component['name']}' is not there any more; "
                                 "the job works on its copy."))
        for name, state in self._sketch_state.items():
            if state == "outdated":
                out.append(issue("warning", "source", f"Sketch '{name}' has changed since it was read: Update "
                                 "reads it again."))
            elif state == "missing":
                out.append(issue("info", "source", f"Sketch '{name}' is not there any more; the job works on its "
                                 "copy."))
            elif state == "damaged":
                out.append(issue("warning", "source", f"The copy of the sketch '{name}' in this job is damaged: Update "
                                 "reads it again. Until then nothing can be milled with it."))
        for op in enabled_operations(self.job):
            for source, text in (op.get("moved") or {}).items():
                if source not in (TURNED, SHIFTED) or op in own_depth_operations(self.job):
                    out.append(issue("warning", "moved", moved_text(source, text), op["uid"]))
        off = [op["name"] for op in self.job["operations"] if not op["enabled"]]
        if off:
            out.append(issue("info", "off", "Not ticked and left out of the program: " + ", ".join(off)))
        return out

    def _all_issues(self):
        current = {uid: toolpath for uid, toolpath in self._results.items()
                   if toolpath.get("key") == self._keys.get(uid)}
        return collect_issues(self.job, current, (self._issues or []) + advice_issues(self.job) +
                              self._source_issues())

    def _refresh_messages(self):
        if self.job.get("_notes") and not self._results:
            return                                 # still telling what could not be read
        self._shown_issues = self._all_issues()
        hit = {item["clamp"] for item in self._shown_issues if item.get("clamp") and item["severity"] == "error"}
        if hit != self._hit_clamps:
            self._hit_clamps = hit
            self._refresh_setup_view()
        checked = self._issues is not None
        self._fill_messages("Checked: collisions, gouges, machine limits, G-code." if checked else
                            "Not checked yet — Check (F6). Export checks as well.")

    def _work_text(self, text):
        """Places in the messages of the calculation ("x 12.5 y 30.0", setup coordinates) in the
        coordinates of the G-code, as everywhere else in the window."""
        zero = self._origin_point()
        if zero is None:
            return text
        return re.sub(r"\bx (-?\d+(?:\.\d+)?) y (-?\d+(?:\.\d+)?)", lambda found:
                      f"X {float(found[1]) - zero[0]:.2f} Y {float(found[2]) - zero[1]:.2f}", text)

    def _fill_messages(self, headline):
        self.lbl_messages.setText(headline)
        self.list_messages.clear()
        names = {op["uid"]: op["name"] for op in self.job["operations"]}
        colors = {"error": ERROR_COLOR, "warning": WARNING_COLOR}
        for index, item in enumerate(self._shown_issues):
            text = (names[item["op"]] + ": " if item["op"] in names else "") + \
                self._work_text(item["text"])
            entry = QListWidgetItem(self.style().standardIcon(
                {"error": self.style().SP_MessageBoxCritical, "warning": self.style().SP_MessageBoxWarning}
                .get(item["severity"], self.style().SP_MessageBoxInformation)), text)
            entry.setForeground(QBrush(QColor(colors.get(item["severity"], "#e2e5e9"))))
            entry.setData(Qt.UserRole, index)
            self.list_messages.addItem(entry)
        if not self._shown_issues and self._issues is not None:
            entry = QListWidgetItem(self.style().standardIcon(self.style().SP_DialogApplyButton),
                                    "No problems found")
            entry.setForeground(QBrush(QColor(OK_COLOR)))
            self.list_messages.addItem(entry)
        errors = sum(item["severity"] == "error" for item in self._shown_issues)
        warnings = sum(item["severity"] == "warning" for item in self._shown_issues)
        self.tabs.setTabText(1, "Messages" + (f" ({errors + warnings})" if errors + warnings else ""))
        self.tabs.tabBar().setTabTextColor(1, QColor(ERROR_COLOR if errors else WARNING_COLOR if warnings
                                                     else "#e2e5e9"))

    def _on_message_clicked(self, row):
        index = row.data(Qt.UserRole)
        if not isinstance(index, int) or index >= len(self._shown_issues):
            return
        item = self._shown_issues[index]
        if item["op"] is not None and job_operation(self.job, item["op"]) is not None:
            self._select(f"op:{item['op']}")
        point, place = item["point"], re.search(r"\bnear x (-?\d+(?:\.\d+)?) y (-?\d+(?:\.\d+)?)", item["text"])
        box = job_part_box(self.job)
        if point is None and place is not None and box is not None:        # (the calculation names it in its text only)
            point = float(place[1]), float(place[2]), box[1][2]
        self.view.issue_point = None if point is None else [float(v) for v in point]
        piece = self._piece_of(item)
        if piece is not None and not self._preparing():
            self._pause(False)
            self._show_piece(piece)
            self._follow_code()
        self.view.update()

    # ── calculation ───────────────────────────────────────────────────────────
    def _start(self, stage="paths", after=""):
        """Calculate what is outdated in the worker thread; "check" checks the program too."""
        if self._worker is not None:
            return
        self.commit_field()
        if not self.job["components"] and not self.job.get("program"):
            QMessageBox.information(self, "CAM", "Import a part first (Import → Parts of the open project).")
            return
        if not enabled_operations(self.job) and self.job.get("program"):
            QMessageBox.information(self, "CAM", "No tool of the file is ticked under Operations.")
            return
        if not enabled_operations(self.job):
            QMessageBox.information(self, "CAM", f"Add an operation first: {', '.join(KIND_TITLES.values())}.")
            return
        self._set_pick(None)
        self._program_timer.stop()
        self._pause()
        if stage == "paths":
            self._drop_play()
        state = job_state(self.job)
        options = {"results": self._results, "geometry": self._geometry, "geometry_key": self._geometry_key,
                   "stage": stage, "title": self._job_title()}
        self._run(CamWorker(state, options), self._on_done, after,
                  "Checking the job..." if stage == "check" else "Calculating the toolpaths...")

    def _run(self, worker, done, after, status):
        # signals that wait in the queue still arrive when the worker was given up: they say who sent them
        worker.progressed.connect(lambda percent, text: self._on_progress(percent, text, worker))
        worker.succeeded.connect(lambda result: done(result, worker))
        worker.failed.connect(lambda text: self._on_failed(text, worker))
        worker.finished.connect(lambda: self._on_worker_finished(worker))
        self._worker, self._after, self._running_key = worker, after, (worker.state, state_key(worker.state))
        self._set_running(True)
        self._set_status(status)
        worker.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self._set_status("Stopping...")

    def _pause_main_redraw(self, pause):
        """The main window's continuous redraw (frame rate display) holds the interpreter lock so
        often that it slows the worker several times; it pauses meanwhile."""
        view = getattr(self._window, "view3d", None)
        timer = getattr(view, "_fps_timer", None)
        if timer is None:
            return
        if pause:
            self._fps_paused = timer.isActive()
            if self._fps_paused:
                timer.stop()
        elif getattr(self, "_fps_paused", False):
            self._fps_paused = False
            if view.show_fps:
                timer.start()

    def _set_running(self, running):
        self._pause_main_redraw(running)
        self._focus_view()                         # (much is disabled now, or Cancel goes away)
        for act in (self.act_new, self.act_save, self.act_import, self.act_update, self.act_stock,
                    self.act_work_origin, self.act_pick, *self._add_actions, self.act_generate, self.act_check,
                    self.act_export, self.act_sheet, self.act_tools, self.act_machine, self.act_show_all):
            act.setEnabled(not running)
        self.import_menu.setEnabled(not running)
        self._update_history_actions()
        self._left_content.setEnabled(not running)
        for widget in (*self._play_buttons, self.act_cut, self.stock_menu, self.btn_crash):
            widget.setEnabled(not running)
        self.slider.setEnabled(self._timeline is not None and not (running and self._preparing()))
        self._update_buttons()
        self.progress.setVisible(running)
        self.btn_cancel.setVisible(running)
        self.lbl_time.setVisible(not running)
        if running:
            self.progress.setValue(0)

    def _on_progress(self, percent, text, worker):
        if worker is not self._worker:
            return
        self.progress.setValue(percent)
        if text:
            self.status.setText(text)              # not _set_status: no log line per step

    def _on_done(self, result, worker):
        if worker is not self._worker:
            return
        same = self._running_key is not None and state_key(job_state(self.job)) == self._running_key[1]
        self._results = result["toolpaths"]
        self._geometry, self._geometry_key = (result["geometry"], result["geometry_key"]) if same else (None, None)
        self._time, self._op_times = result["time"], result["op_times"]
        self._refresh_keys()
        self._programs = result["programs"]
        self._programs_key = (tuple(self._results[op["uid"]]["key"] for op in enabled_operations(self.job)
                                    if op["uid"] in self._results), result["output_key"])
        self._line_maps, self._line_tables = {}, {}
        if result["issues"] is not None:
            self._issues, self._issues_key = result["issues"], (self._programs_key, json.dumps(worker.state["setup"]["clamps"], sort_keys=True))
        self._refresh_results()
        self._show_page()
        errors = sum(item["severity"] == "error" for item in self._shown_issues)
        warnings = sum(item["severity"] == "warning" for item in self._shown_issues)
        words = [f"{errors} error(s)"] * bool(errors) + [f"{warnings} warning(s)"] * bool(warnings)
        self._set_status(("Checked" if result["issues"] is not None else "Toolpaths calculated") + ": " +
                         (", ".join(words) + " — see Messages" if words else "no problems found"
                          if result["issues"] is not None else "up to date") + self._deepest_note())
        if errors or result["issues"] is not None:
            self.tabs.setCurrentIndex(1)
        if not same:
            self._after = ""                       # e.g. a part was renamed in the main window
            self._set_status("The job changed meanwhile — start again")

    def _deepest_note(self):
        """How deep the V-carves go, for the status: that of the selected operation, else all of them. Nobody can
        see it before the calculation, and it decides whether Largest depth is needed."""
        carved = {}
        for op in enabled_operations(self.job):
            for _severity, code, text in (self._results.get(op["uid"]) or {}).get("messages", ()):
                if code == "deepest":
                    carved[op["uid"]] = f"{op['name']}: {text}"
        texts = [carved[self._selected[3:]]] if self._selected[3:] in carved else list(carved.values())
        return "   " + "  ".join(texts[:3]) if texts else ""

    def _on_failed(self, text, worker):
        if worker is not self._worker:
            return
        self._after = ""
        if text:
            self._set_status("Stopped: " + text)
            QMessageBox.warning(self, "Playback not possible" if self._preparing() else "Toolpaths not possible", text)
        else:
            self._set_status("Cancelled")

    def _on_worker_finished(self, worker):
        if worker is not self._worker:
            return
        self._worker = None
        worker.deleteLater()
        self._running_key = None
        self._set_running(False)
        after, self._after = self._after, ""
        if self._play is not None and not self._play.compared and self._stock_kind() == sim.COMPARED:
            self._color_actions[sim.MATERIAL].setChecked(True)     # (the comparison was cancelled)
        self._refresh_cut_stock()
        self._programs_fit()                       # (it may have been about to be written)
        if after == "export":
            self._finish_export()
        elif after == "sheet":
            self._finish_sheet()
        elif after == "play":
            self._play_on()
        elif after == "large" and self._all_current():
            self._set_status("The file is large: it is shown, but not checked yet. Check (F6) does it in about "
                             f"{max(1, round(len(read_program(self.job).moves) / 240000))} minutes")

    # ── export ────────────────────────────────────────────────────────────────
    def _export(self):
        """Check first, then write: nothing leaves this window unchecked."""
        self._start("check", after="export")

    def _issues_to_write(self):
        """(errors, warnings) of a job that was just checked, or None when that is not what the window shows now"""
        if self._issues is None or self._issues_key != self._check_key() or \
                self._programs_key != self._program_key() or not self._all_current():
            self._set_status("Not exported: the job is not up to date — export again")
            return None
        self._refresh_status()                     # sources may have changed during the calculation
        issues = self._all_issues()
        return ([item for item in issues if item["severity"] not in ("warning", "info")],
                [item for item in issues if item["severity"] == "warning"])

    def _suggested_file(self, ending):
        folder = getattr(self, "_export_folder", None) or os.path.dirname(self._window._file or "")
        stem = getattr(self, "_export_stem", None) or \
            re.sub(r"[^A-Za-z0-9._-]+", "_", self._job_title()).strip("_.") or "job"
        return os.path.join(folder, stem + ending)

    def _finish_export(self):
        found = self._issues_to_write()
        if found is None:
            return
        errors, warnings = found
        names = {op["uid"]: op["name"] for op in self.job["operations"]}
        def listed(items):
            first = [item for item in items if item["code"] in READ_FIRST]      # (all of them)
            items = first + [item for item in items if item not in first]
            most = max(10, len(first))
            lines = [f"• {names[item['op']] + ': ' if item['op'] in names else ''}{self._work_text(item['text'])}"
                     for item in items[:most]]
            return "\n".join(lines + ([f"… and {len(items) - most} more"] if len(items) > most else []))
        if errors or not self._programs:
            self._set_status("Not exported: the job has errors — see Messages")
            QMessageBox.critical(self, "G-code not written", "The job has errors, so no file was written:\n\n" +
                                 (listed(errors) or "• There is no toolpath."))
            return
        if warnings and QMessageBox.warning(
                self, "Export G-code", f"Please read before you cut:\n\n{listed(warnings)}\n\nWrite the G-code "
                "anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self._set_status("Not exported")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export G-code", self._suggested_file(".nc"),
                                              "G-code (*.nc *.gcode *.ngc *.tap *.cnc)")
        if not path:
            self._set_status("Not exported")
            return
        self._export_folder = os.path.dirname(path)
        files = program_file_names(path, self._programs)
        # the file dialog asks about the name that was typed; the others have to be asked for here
        old = [name for name in files if name != path and os.path.exists(name)]
        sheet = os.path.splitext(program_file_names(path, self._programs[:1])[0])[0] + "_setup.pdf"
        if self.job["output"]["sheet"] and os.path.exists(sheet) and not any(map(os.path.exists, files)):
            old.append(sheet)                      # (with old programs beside it, it is the sheet of these)
        if old and QMessageBox.question(
                self, "Export G-code", "These files are there already:\n\n" +
                "\n".join(f"• {os.path.basename(name)}" for name in old) + "\n\nReplace them?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self._set_status("Not exported")
            return
        written, there = [], [name for name in files if os.path.exists(name)]
        self._written = None                       # (from here on the earlier files may be gone)
        try:
            write_programs(files, [program["text"] for program in self._programs], written)
        except (OSError, ValueError) as ex:
            self._set_status("Export failed")
            text = f"Could not write the program to\n{os.path.dirname(files[0]) or '.'}\n\n{ex}\n\n"
            old = [name for name in there if name not in written]
            for title, names in (("These files are new:", written),
                                 ("These files are OLD, from an earlier export. Do not run them:", old)):
                if names:
                    text += title + "\n" + "\n".join(f"• {os.path.basename(name)}" for name in names) + "\n\n"
            QMessageBox.critical(self, "Export failed", text + "Export again before you cut.")
            return
        for op in enabled_operations(self.job):    # said, confirmed and written
            forget_moved(op, everything=True)
        self._refresh_messages()
        self._written = (self._programs_key, files)
        self._export_stem = os.path.splitext(os.path.basename(path))[0]
        failed = self._write_sheet(sheet, warnings) if self.job["output"]["sheet"] else ""
        self._set_status(f"Exported {len(files)} file(s) to {os.path.dirname(files[0]) or '.'}" +
                         (" — but not the setup sheet" if failed else ""))
        text = self._export_text(path, files)
        if failed:
            text = f"The G-code is written, the setup sheet is NOT: {failed}\n\n{text}"
        elif self.job["output"]["sheet"]:
            text += f"\n\nAll of this is also on the setup sheet {os.path.basename(sheet)}."
        elif os.path.exists(sheet):
            text += f"\n\n{os.path.basename(sheet)} is the setup sheet of an EARLIER export: do not use it."
        (QMessageBox.warning if failed else QMessageBox.information)(self, "Export G-code", text)

    # ── setup sheet ───────────────────────────────────────────────────────────
    def _export_sheet(self):
        """The page for the machine alone, also of a job that has just been checked"""
        self._start("check", after="sheet")

    def _finish_sheet(self):
        found = self._issues_to_write()
        if found is None:
            return
        errors, warnings = found
        if errors or not self._programs:
            self._set_status("No setup sheet: the job has errors — see Messages")
            QMessageBox.critical(self, "Setup sheet not written", "The job has errors, so it cannot be cut as it is and gets "
                                 "no setup sheet. They stand under Messages.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Setup sheet", self._suggested_file("_setup.pdf"), "PDF (*.pdf)")
        if not path:
            self._set_status("Setup sheet not written")
            return
        if not path.lower().endswith(".pdf"):      # (the file dialog has asked about the name without it)
            path += ".pdf"
            if os.path.exists(path) and QMessageBox.question(
                    self, "Setup sheet", f"{os.path.basename(path)} is there already. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self._set_status("Setup sheet not written")
                return
        self._export_folder = os.path.dirname(path)
        failed = self._write_sheet(path, warnings)
        if failed:
            self._set_status("Setup sheet not written")
            QMessageBox.critical(self, "Setup sheet not written", failed)
            return
        self._set_status(f"Setup sheet written: {path}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _write_sheet(self, path, warnings):
        """Write the setup sheet of the checked job. Returns what went wrong, "" if nothing did."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            geometry = self._geometry if self._geometry_key == job_geometry_key(self.job) else None
            written = getattr(self, "_written", None)
            there = written is not None and written[0] == self._programs_key and all(map(os.path.exists, written[1]))
            setup_sheet.write_sheet(path, setup_sheet.new_sheet(
                self.job, self._programs, geometry or part_geometry(self.job), self._op_times,
                title=self._job_title(), project=os.path.basename(self._window._file or ""),
                files=[os.path.basename(name) for name in written[1]] if there else None,
                written=time.strftime("%Y-%m-%d %H:%M"), seconds=self._time, warnings=self._sheet_warnings(warnings)))
        except Exception as ex:                    # (the G-code is written: what it says about that must not be lost)
            old = " The sheet that is there now is OLD: do not use it." if os.path.exists(path) else ""
            if not isinstance(ex, OSError):
                cad._trace("CAM setup sheet:\n" + traceback.format_exc())
                return f"{os.path.basename(path)} could not be drawn ({type(ex).__name__}: {ex}).{old}"
            return (f"{os.path.basename(path)} could not be written ({ex.strerror or ex}). Is it open in another program? "
                    "Close it there and export again." + old)
        finally:
            QApplication.restoreOverrideCursor()
        return ""

    def _sheet_warnings(self, warnings):
        """The warnings as texts, those to be read first at the top; what several operations have in common once"""
        names, together = {op["uid"]: op["name"] for op in self.job["operations"]}, {}
        for item in sorted(warnings, key=lambda item: item["code"] not in READ_FIRST):
            owners = together.setdefault(self._work_text(item["text"]), [])
            if item["op"] in names and names[item["op"]] not in owners:
                owners.append(names[item["op"]])
        return [(", ".join(owners) + ": " if owners else "") + text for text, owners in together.items()]

    def _export_text(self, path, files):
        """What has to be known at the machine: files, tools, stock, zero, clamps."""
        lines, tools, mills = [], [], [program for program in self._programs if not program.get("laser")]
        for index, (name, program) in enumerate(zip(files, self._programs), 1):
            tools = [toolpath["tool"] for toolpath in program["toolpaths"]]
            tools = [tool_label(tool) for k, tool in enumerate(tools) if not k or tool["uid"] != tools[k - 1]["uid"]]
            lines.append(f"{index}.  {os.path.basename(name)}   {', then '.join(tools)}")
        pauses = any(program["stops"] for program in mills)
        text = ("Written, to be run in this order:" if len(files) > 1 else "Written:") + "\n\n" + \
            "\n".join(lines) + "\n\n"
        zero, box, part = self._origin_point(), job_stock_box(self.job), job_part_box(self.job)
        size = box[1] - box[0]
        text += (f"Stock: {size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f} mm (X × Y × thickness), "
                 f"its top at Z {box[1][2] - zero[2]:.2f}, the top of the part at Z {part[1][2] - zero[2]:.2f}. Is your "
                 "material thicker or thinner, correct the stock and export again.\n\n"
                 f"Work origin: {self._origin_text()}.\n\n")
        if len(mills) > 1 or pauses:
            text += ((f"Before each {'milling ' * (len(mills) < len(files))}file: put in its tool and set Z zero again; X and Y zero "
                      "stay. " if len(mills) > 1 else "") +
                     (f"{'A milling file' if len(files) > 1 else 'The program'} stops (M0) at every change of the tool; the comments before "
                      "the stop name it. " if pauses else "") +
                     "Z zero is at the SAME height for EVERY tool as for the first one:\n"
                     f"• {gcode.zero_place(self.job)}\n\n")
        # somebody who touches the faced surface and calls it 0 cuts too deep by what was taken off
        faced = [(os.path.basename(name), program["surface"]) for name, program in zip(files, self._programs)
                 if program["faced"] and not program.get("laser")] + \
            [(f"at the stop for {tool_label(stop['tool'])}", stop["surface"]) for program in self._programs
             for stop in program["stops"] if stop["faced"]]
        if faced:
            text += ("Careful with Z: the Face operation removes the top of the stock. "
                     f"{'At these stops' if pauses else 'When these files start'}, the surface you can touch is not "
                     "where it was; set Z to this value there:\n" +
                     "\n".join(f"• {name}: that surface is Z {level:.2f}" + (", not 0" if abs(level) > 0.005 else "")
                               for name, level in faced) + "\n\n")
        stale = self._stale_files(path, files)
        if stale:
            text += "Older files with the same name do not belong to this job any more:\n" + \
                "\n".join(f"• {name}" for name in stale[:8]) + "\n\n"
        if len(mills) < len(files):
            text += self._laser_text() + "\n\n"
        if not mills:
            return text + "First let it run with the laser unplugged or at its lowest power and watch where it goes."
        return text + self._clamp_text() + ("\n\nFirst make a dry run: set Z zero well above the stock, let the "
                                            "program run in the air and watch that nothing hits a clamp.")

    def _laser_text(self):
        machine = self.job["machine"]
        x, y = laser.offset_of(machine)
        return (f"The laser needs GRBL's laser mode: $32=1 and $30={machine['laser_s']:g}. " + (
            "Set $32=0 again before you mill, else the spindle stops in every rapid move. Before the laser file: spindle off, cutter out. "
            if machine["kind"] != "laser" else "") + (f"X and Y zero are those of the spindle, the beam is {x:g} / {y:g} mm beside it. " if x or y else "") +
                "Put the beam in focus on the top of the material by hand. The laser head stays at that height all the time: nothing higher "
                "than the stock may stand on its way.\n\n"
                "Laser glasses on, extraction on, and never leave it alone: it can start a fire. Never burn PVC or vinyl, the fumes are "
                "poisonous. Power and speed are starting values: try them on a scrap piece first.")

    @staticmethod
    def _stale_files(path, files):
        """Files of an earlier export under this name that this one did not write: running one of
        them by mistake would cut something else."""
        stem = os.path.splitext(os.path.basename(path))[0]
        folder, now = os.path.dirname(path) or ".", {os.path.basename(name) for name in files}
        pattern = re.compile(re.escape(stem) + r"(_\d+(_laser)?(_T\d+)?)?\.(nc|gcode|ngc|tap|cnc)$", re.IGNORECASE)
        try:
            return sorted(name for name in os.listdir(folder) if pattern.fullmatch(name) and name not in now)
        except OSError:
            return []


def open_window(window):
    """Show the CAM window of the main window (created on first use)."""
    dialog = window._cam_dialog
    if dialog is None:
        dialog = CamDialog(window)
        cad.delete_on_close(dialog)
        dialog.finished.connect(lambda _result=0, closed=dialog: _window_closed(window, closed))
        window._cam_dialog = dialog
        dialog.move(window.frameGeometry().topLeft() + QPoint(80, 80))
        cad._set_dark_title_bar(dialog)    # before show(), so the frame is never drawn light
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def _window_closed(window, dialog):
    if window._cam_dialog is dialog:
        window._cam_dialog = None
