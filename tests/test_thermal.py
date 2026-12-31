"""Regression tests of the thermal solvers (Conduction / FEM and Airflow + heat / CFD).

Run from the repository folder:   python -m unittest discover -s tests -v
(or:  python tests/test_thermal.py).  Takes a few minutes; the airflow cases use coarse grids.

Every case is a simple body with a known heat source in 25 °C air. The expected temperatures
are those of the solvers at the time the test was written, where possible next to a textbook
value: a change of more than the tolerance means the physics of a solver has changed — check
that this is intended before adjusting the number.
"""
import json
import math
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
try:
    import qt_modern_style  # noqa: F401  (styling only; not needed by the solvers)
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "not installed"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import simplecad_simulation as sim  # noqa: E402

AMBIENT = 25.0
INLET = {"-X": "inlet", "+X": "open", "-Y": "open", "+Y": "open", "-Z": "open", "+Z": "open"}

# (size mm, position mm, power W, material) of every block of a case
CUBE = [((50, 50, 50), (0, 0, 0), 3.0, "Copper")]
BLOCK = [((40, 40, 10), (0, 0, 0), 2.0, "Aluminium")]
PLATE = [((100, 100, 3), (0, 0, 0), 5.0, "Aluminium")]
PLATE_VERTICAL = [((100, 3, 100), (0, 0, 0), 5.0, "Aluminium")]
SOURCE_ON_PLASTIC = [((60, 40, 20), (0, 0, 0), 0.0, "PLA"), ((20, 20, 5), (0, 0, 12.5), 2.0, "Copper")]
CHIP_ON_BOARD = [((100, 100, 1.6), (0, 0, 0), 0.0, "FR-4"), ((10, 10, 2), (0, 0, 1.8), 1.0, "Mould compound")]
CHIP_ON_PLATE = [((80, 80, 5), (0, 0, 0), 0.0, "Aluminium"), ((20, 20, 5), (0, 0, 5), 5.0, "Aluminium")]
CROSSED_BARS = [((80, 20, 5), (0, 0, 0), 5.0, "Aluminium"), ((20, 80, 5), (0, 0, 5), 0.0, "Aluminium")]
STACKED_BLOCKS = [((40, 40, 10), (0, 0, 0), 5.0, "Aluminium"), ((40, 40, 10), (0, 0, 10), 0.0, "Aluminium")]
SLAB = [((40, 40, 10), (0, 0, 0), 0.0, "ABS")]
SIDES, BOTTOM, TOP = (0, 1, 2, 3), 4, 5                   # faces of a block
# a slab between a face held at 80 °C and one held at 30 °C, its sides insulated:
# 0.17 W/m·K · 16 cm² · 50 K / 10 mm = 1.36 W
HOT_AND_COLD = [("fixed", (TOP,), {"temperature_c": 80.0}), ("fixed", (BOTTOM,), {"temperature_c": 30.0}),
                ("insulated", SIDES, {})]
JOINT = {"kind": "resistance", "resistance": 10.0}       # K·cm²/W between the first two blocks


# a board with a 1.5 W chip on four posts, and the same in a closed ABS housing of
# 70 × 70 × 34 mm with 2 mm walls
BOARD = [((50, 50, 1.6), (0, 0, -8.2), 0.0, "FR-4"), ((15, 15, 2), (0, 0, -6.4), 1.5, "Mould compound")] + \
    [((5, 5, 6), (x, y, -12), 0.0, "ABS") for x in (-21, 21) for y in (-21, 21)]
LID = ((70, 70, 2), (0, 0, 16), 0.0, "ABS")
WALLS = [((2, 70, 34), (-34, 0, 0), 0.0, "ABS"), ((2, 70, 34), (34, 0, 0), 0.0, "ABS"),
         ((70, 2, 34), (0, -34, 0), 0.0, "ABS"), ((70, 2, 34), (0, 34, 0), 0.0, "ABS")]


FLOOR = ((70, 70, 2), (0, 0, -16), 0.0, "ABS")


def housing(lid=(LID,), walls=WALLS, floor=(FLOOR,)):
    return BOARD + list(floor) + list(lid) + list(walls)


def lid_with_hole(hole, z=16):
    """The lid with a square hole (side in mm) in its middle, as four blocks (the floor with
    `z` = -16)."""
    rim = (70.0 - hole) / 2.0
    centre = (hole + rim) / 2.0
    return [((70, rim, 2), (0, sign * centre, z), 0.0, "ABS") for sign in (-1, 1)] + \
        [((rim, hole, 2), (sign * centre, 0, z), 0.0, "ABS") for sign in (-1, 1)]


def wall_with_slot(x, bottom, height, width):
    """The housing wall at x (mm) with a slot of `height` × `width` mm in its middle, the lower
    edge of the slot at Z = `bottom`, as four blocks."""
    top, side = bottom + height, (70.0 - width) / 2.0
    return [((2, 70, bottom + 17.0), (x, 0, (bottom - 17.0) / 2.0), 0.0, "ABS"),
            ((2, 70, 17.0 - top), (x, 0, (top + 17.0) / 2.0), 0.0, "ABS")] + \
        [((2, side, height), (x, sign * (35.0 - side / 2.0), bottom + height / 2.0), 0.0, "ABS")
         for sign in (-1, 1)]


HOUSING = housing()


def cup(sx, sy, sz, wall, power, material="Aluminium"):
    """A box open at the top, centred on the origin: its floor and four walls, the power
    spread over them by volume."""
    parts = [((sx, sy, wall), (0, 0, (wall - sz) / 2.0))] + \
        [((wall, sy, sz - wall), (sign * (sx - wall) / 2.0, 0, wall / 2.0)) for sign in (-1, 1)] + \
        [((sx - 2 * wall, wall, sz - wall), (0, sign * (sy - wall) / 2.0, wall / 2.0)) for sign in (-1, 1)]
    volume = sum(size[0] * size[1] * size[2] for size, _centre in parts)
    return [(size, centre, power * size[0] * size[1] * size[2] / volume, material)
            for size, centre in parts]


def vapour_cell(mode, t_floor, t_lid, gap, fluid="Water", held_inside=False, **settings):
    """Result of a sealed cell for the diffusion of vapour: water 6 mm deep on an aluminium
    floor held at t_floor, `gap` mm of air of 30 × 30 mm, an aluminium lid held at t_lid (on
    its top, or with held_inside on its underside, which the air of the cell touches), and
    four walls of a foam that conducts next to no heat. The air of the room counts as t_lid
    unless ambient_c is given."""
    study = sim.study_new()
    study["materials"]["Foam"] = sim.material_settings({"k": 0.0005, "cp": 1400.0, "density": 30.0})
    sim.set_active_study(study)
    height = 6.0 + gap
    blocks = [("Floor", (36, 36, 3), (0, 0, 1.5), "Aluminium"),
              ("Lid", (36, 36, 3), (0, 0, 4.5 + height), "Aluminium")]
    for sign in (-1, 1):
        blocks += [(f"WX{sign}", (3, 36, height), (sign * 16.5, 0, 3 + height / 2.0), "Foam"),
                   (f"WY{sign}", (30, 3, height), (0, sign * 16.5, 3 + height / 2.0), "Foam")]
    for name, size, position, material in blocks:
        sim.study_add_primitive(study, "block", {"size": list(size)}, name, list(position), 0.0, material)
    for kind, name, part, face, values in (
            ("fixed", "Warm", "Floor", BOTTOM, {"temperature_c": t_floor}),
            ("fixed", "Cold", "Lid", BOTTOM if held_inside else TOP,
             {"temperature_c": t_lid, "in_air": bool(held_inside)}),
            ("bath", "Water", "Floor", TOP, {"fill_auto": False, "fill_z": 9.0, "evaporation": True,
                                             "fluid": fluid})):
        condition = sim.condition_new(kind, name)
        condition.update(values)
        condition["faces"] = [{"component": part, "body": 0, "face": face}]
        study["conditions"].append(condition)
    study["settings"].update({"mode": mode, "radiation": False, "ambient_c": t_lid})
    if mode == "airflow":
        study["settings"].update({
            "flow_cell_mm": 1.5, "turbulence": "laminar", "flow_space": 3.0, "flow_below": 3.0,
            "flow_above": 3.0, "flow_max_cells": 20000,
            "flow_sides": {name: "symmetry" for name in sim.FLOW_SIDES}})
    else:
        study["settings"]["cell_mm"] = 1.5
    study["settings"].update(settings)
    return sim.solve_study(study)


def saturated_vapour(t):
    """Mass fraction of water vapour in saturated air of t °C at 1 bar."""
    ps = float(sim._saturation_pressure(t))
    return 0.622 * ps / (101325.0 - 0.378 * ps)


def vapour_cell_exact(t_liquid, t_lid, gap, share=1.0, stefan=True):
    """(W by conduction, W as latent heat) through the still air of vapour_cell, for the
    liquid at t_liquid: one-dimensional diffusion between two saturated faces of 30 × 30 mm,
    k·ΔT / H and L·k / (c_p·Le) / H·ln((1 − W_lid) / (1 − W_liquid)). The logarithm: the air
    cannot pass the two faces, so the vapour that diffuses takes the mixture along (Stefan
    flow); without it (stefan=False) ΔW stands in its place, which holds for little vapour.
    `share`: of the vapour of water that the air holds at the surface of a mixture."""
    per_gap = sim.AIR_CONDUCTIVITY * 0.03 ** 2 / (gap / 1000.0)
    warm, cold = share * saturated_vapour(t_liquid), saturated_vapour(t_lid)
    return per_gap * (t_liquid - t_lid), sim.EVAPORATION_HEAT * per_gap / (
        sim.AIR_HEAT_CAPACITY * sim.VAPOUR_LEWIS) * (math.log((1.0 - cold) / (1.0 - warm)) if stefan else warm - cold)


def heat_sink(fins, pitch, material="Aluminium"):
    """50 × 50 mm aluminium heat sink, 10 W: vertical base 4 mm, vertical fins 1.5 × 20 mm."""
    start = -(fins - 1) * pitch / 2.0
    return [((50, 4, 50), (0, 0, 0), 10.0, material)] + \
        [((1.5, 20, 50), (start + index * pitch, 12, 0), 0.0, material) for index in range(fins)]


def solve(blocks, mode, fan=None, contact=None, conditions=(), **settings):
    """Result of a study of blocks; `fan`: flow settings of a 40 mm fan 50 mm upstream (−X);
    `contact`: settings of a contact between the first two blocks; `conditions`: (kind, faces,
    settings) of face conditions, a face of the first block as its number, of another block
    as (block, face)."""
    study = sim.study_new()
    for index, (size, position, power, material) in enumerate(blocks):
        sim.study_add_primitive(study, "block", {"size": list(size)}, f"B{index}", position,
                                power, material)
    for index, (kind, faces, values) in enumerate(conditions):
        condition = sim.condition_new(kind, f"C{index}")
        condition.update(values)
        condition["faces"] = [{"component": f"B{block}", "body": 0, "face": face}
                              for block, face in (f if isinstance(f, tuple) else (0, f) for f in faces)]
        study["conditions"].append(condition)
    if contact is not None:
        joint = sim.contact_new("Joint", ("B1", 0), ("B0", 0))
        joint.update(contact)
        study["contacts"].append(joint)
    if fan is not None:
        flow = sim.flow_new("fan")
        flow.update(fan)
        sim.study_add_flow_item(study, "fan", flow, "Fan", (-50, 0, 0), [0, 90, 0])
    study["settings"]["mode"] = mode
    study["settings"].update(settings)
    return sim.solve_study(study)


def coolant_passage(mode, caps=True, **settings):
    """Result of a water channel of 10 × 10 × 80 mm (1 L/min) between four aluminium walls under
    a 20 W heater; `caps`: closed at both ends, as when the fittings are not drawn."""
    walls = {"Top": ((80, 16, 3), (0, 0, 6.5)), "Bottom": ((80, 16, 3), (0, 0, -6.5)),
             "Left": ((80, 3, 10), (0, -6.5, 0)), "Right": ((80, 3, 10), (0, 6.5, 0))}
    if caps:
        walls.update({"Cap A": ((3, 16, 16), (-41.5, 0, 0)), "Cap B": ((3, 16, 16), (41.5, 0, 0))})
    study = sim.study_new()
    for name, (size, position) in walls.items():
        sim.study_add_primitive(study, "block", {"size": list(size)}, name, position, 0.0, "Aluminium")
    sim.study_add_primitive(study, "block", {"size": [40, 16, 5]}, "Heater", (0, 0, 10.5), 20.0,
                            "Aluminium")
    water = sim.condition_new("coolant", "Water")
    water["faces"] = [{"component": name, "body": 0, "face": face}        # the four inner faces
                      for name, face in (("Top", 4), ("Bottom", 5), ("Left", 3), ("Right", 2))]
    study["conditions"].append(water)
    study["settings"]["mode"] = mode
    study["settings"].update(settings)
    return sim.solve_study(study)


def package_on_plate(mode, **settings):
    """Result of a TO-220 lying flat (junction model, θ board 1.5 K/W) with 5 W on an aluminium
    plate of 80 × 80 × 3 mm."""
    study = sim.study_new()
    sim.study_add_primitive(study, "block", {"size": [80, 80, 3]}, "Plate", (0, 0, 0), 0.0, "Aluminium")
    sim.study_add_package(study, sim.package_new("TO-220 (lying flat)"), "Q1", 0.0, 0.0, 1.5, -1.5, 5.0)
    study["settings"]["mode"] = mode
    study["settings"].update(settings)
    return sim.solve_study(study)


def package_on_board(material="FR-4"):
    """A study of a SOIC-8 (junction model) with 0.5 W on a board of 60 × 60 × 1.6 mm."""
    study = sim.study_new()
    sim.study_add_primitive(study, "block", {"size": [60, 60, 1.6]}, "Board", (0, 0, 0), 0.0, material)
    sim.study_add_package(study, sim.package_new("SOIC-8"), "U1", 0.0, 0.0, 0.8, -0.8, 0.5)
    return study


def hottest(result):
    return max(body["mean"] for body in result["bodies"])


def between_parts(result):
    """W handed from part to part by radiation, from the summary of a run."""
    lines = [line for line in result["summary"] if line.startswith("Radiation from part to part")]
    return float(lines[0].split(": ")[1].split(" W")[0]) if lines else 0.0


# a plastic cover on posts 30 mm above a plate of 100 mm with 5 W
COVER_ON_POSTS = [((100, 100, 3), (0, 0, -1.5), 5.0, "Aluminium"), ((100, 100, 2), (0, 0, 31), 0.0, "ABS")] + \
    [((6, 6, 30), (x, y, 15), 0.0, "ABS") for x in (-47, 47) for y in (-47, 47)]


def far_off(result):
    """The warning of a Conduction run that names the shapes whose estimates of the air are
    known to read far from the Airflow solver ("" without one)."""
    found = [message for message in result["messages"]
             if "for which Conduction is known to read far from the Airflow solver" in message]
    assert len(found) < 2, found
    return found[0] if found else ""


def cavity_nusselt(side, hot, difference=10.0, cell=1.5):
    """Heat through a closed cubic air cavity (side in mm) over that of still air, Conduction
    solver: two aluminium walls 10 K apart, `hot` = "side" (the walls stand), "below" or
    "above" (they lie, the warm one below or above); the other four walls insulate."""
    study = sim.study_new()
    study["materials"]["Foam"] = sim.material_settings({"k": 0.0005, "cp": 1400.0, "density": 30.0})
    sim.set_active_study(study)
    wall = 3.0
    axis = 0 if hot == "side" else 2
    warm = 1 if hot == "above" else -1
    outer = side + 2 * wall

    def add(name, size, position, material):
        sim.study_add_primitive(study, "block", {"size": size}, name, position, 0.0, material)

    for sign, name in ((warm, "Warm"), (-warm, "Cold")):
        size, position = [outer] * 3, [0.0] * 3
        size[axis], position[axis] = wall, sign * (side + wall) / 2
        add(name, size, position, "Aluminium")
        condition = sim.condition_new("fixed", name)
        condition["temperature_c"] = AMBIENT + (difference if name == "Warm" else 0.0)
        condition["faces"] = [{"component": name, "body": 0, "face": 2 * axis + (1 if sign > 0 else 0)}]
        study["conditions"].append(condition)
    first, second = [a for a in range(3) if a != axis]
    for sign in (-1, 1):
        size, position = [0.0] * 3, [0.0] * 3
        size[axis], size[first], size[second] = side, wall, outer
        position[first] = sign * (side + wall) / 2
        add(f"A{sign}", size, position, "Foam")
        size, position = [0.0] * 3, [0.0] * 3
        size[axis], size[first], size[second] = side, side, wall
        position[second] = sign * (side + wall) / 2
        add(f"B{sign}", size, position, "Foam")
    study["settings"].update(mode="conduction", radiation=False, convection="fixed", h=0.0, cell_mm=cell)
    result = sim.solve_study(study)
    heat = sum(abs(condition["heat"]) for condition in result["conditions"]) / 2.0
    return heat / (sim.AIR_CONDUCTIVITY * side / 1000.0 * difference)


class Conduction(unittest.TestCase):
    """FEM with natural-convection correlations."""

    def check(self, blocks, expected, tolerance=0.5, **settings):
        result = solve(blocks, "conduction", **settings)
        self.assertAlmostEqual(hottest(result), expected, delta=tolerance)
        return result

    def test_cube(self):
        # whole-body correlation for a cube from measurements: about 58.5 °C
        self.check(CUBE, EXPECTED["fem_cube"], radiation=False)

    def test_block(self):
        self.check(BLOCK, EXPECTED["fem_block"])

    def test_horizontal_plate(self):
        self.check(PLATE, EXPECTED["fem_plate"])

    def test_vertical_plate(self):
        self.check(PLATE_VERTICAL, EXPECTED["fem_plate_vertical"])

    def test_source_on_plastic_block(self):
        # touching parts count as one stack (alone in free air the source read 121.5 °C)
        self.check(SOURCE_ON_PLASTIC, EXPECTED["fem_source_on_plastic"], tolerance=1.0)

    def test_chip_on_board(self):
        self.check(CHIP_ON_BOARD, EXPECTED["fem_chip_on_board"], tolerance=1.0)

    def test_crossed_bars(self):
        # two bars lying across each other: the Airflow solver gives 96.2 °C on a fine grid.
        # The side length in the convection formulas is that of the cross (4 · area / outline
        # of the footprint); with the square around the two bars they read 105.1 °C
        self.check(CROSSED_BARS, EXPECTED["fem_crossed_bars"], tolerance=1.0, cell_mm=1.0)

    def test_contact_resistance(self):
        # a 5 W chip on a larger plate with 10 K·cm²/W between them: 4.5 W through 4 cm² are
        # a step of 11 K; the Airflow solver gives 88.2 °C. (When the two bodies shared the
        # nodes of the contact, the heat got around half of the resistance sideways: a step
        # of 5.8 K, and 5 K with 2.5 mm cells.)
        result = solve(CHIP_ON_PLATE, "conduction", contact=JOINT, cell_mm=2.5)
        plate, chip = result["bodies"]
        joint = result["contacts"][0]
        self.assertAlmostEqual(chip["mean"], EXPECTED["fem_contact"], delta=1.0)
        self.assertAlmostEqual(joint["jump"], joint["heat"] * 10e-4 / 400e-6, delta=0.01)
        self.assertAlmostEqual(chip["min"] - plate["max"], joint["jump"], delta=1.0)
        # the same on a finer grid
        fine = solve(CHIP_ON_PLATE, "conduction", contact=JOINT, cell_mm=1.25)
        self.assertAlmostEqual(fine["bodies"][1]["mean"], chip["mean"], delta=0.3)
        # bonded, the contact carries what the chip does not lose itself (it once read 3 W
        # with these cells)
        bonded = solve(CHIP_ON_PLATE, "conduction", contact={"kind": "bonded"}, cell_mm=2.5)
        self.assertAlmostEqual(bonded["contacts"][0]["heat"], 4.6, delta=0.15)
        self.assertAlmostEqual(chip["mean"] - bonded["bodies"][1]["mean"], joint["jump"], delta=1.5)

    def test_stacked_blocks(self):
        # two equal blocks, the lower one heated: what the upper one gives off crosses the
        # contact, 2.2 W of 5 W in Airflow. Air that has passed the bottom and the sides
        # reaches the top warm; with the plate formulas alone (the top twice as well cooled as
        # the bottom) the upper block gave off 2.8 W
        result = solve(STACKED_BLOCKS, "conduction", contact={"kind": "bonded"})
        self.assertAlmostEqual(abs(result["contacts"][0]["heat"]), EXPECTED["fem_stack_heat"], delta=0.1)

    def test_plate_facing_down(self):
        # a plate that can lose its 5 W downwards only: 87 K above the air in Airflow (139 K
        # with the older, lower coefficient for faces that look down) …
        down = solve(PLATE, "conduction", radiation=False, conditions=[("insulated", SIDES + (TOP,), {})])
        self.assertAlmostEqual(hottest(down) - AMBIENT, EXPECTED["fem_plate_down"], delta=1.0)
        # … and upwards only: 72 K in Airflow. No warm air from below reaches this top
        up = solve(PLATE, "conduction", radiation=False, conditions=[("insulated", SIDES + (BOTTOM,), {})])
        self.assertAlmostEqual(hottest(up) - AMBIENT, EXPECTED["fem_plate_up"], delta=1.0)

    def test_fixed_temperature_faces(self):
        # held faces are covered by what holds them: they exchange heat with their part only
        hot, cold, _sides = solve(SLAB, "conduction", conditions=HOT_AND_COLD)["conditions"]
        self.assertAlmostEqual(hot["heat"], -1.36, delta=0.03)
        self.assertAlmostEqual(cold["heat"], 1.36, delta=0.03)
        # standing in the air, the hot face also warms the air and radiates
        in_air = [(kind, faces, dict(values, in_air=True)) for kind, faces, values in HOT_AND_COLD]
        hot, cold, _sides = solve(SLAB, "conduction", conditions=in_air)["conditions"]
        self.assertAlmostEqual(hot["heat"], EXPECTED["fem_hot_face_in_air"], delta=0.1)
        self.assertLess(cold["heat"], 1.36)

    def test_package_on_plate(self):
        # the junction is 1.5 K/W above the plate under the package
        result = package_on_plate("conduction", cell_mm=1.0)
        junction = result["junctions"][0]
        self.assertAlmostEqual(junction["t_j"], EXPECTED["fem_package"], delta=1.0)
        self.assertAlmostEqual(junction["t_j"] - junction["t_board"], 1.5 * 4.7, delta=0.7)

    def test_closed_coolant_passage(self):
        # a water channel closed at its ends: the coolant takes the heat as in the open channel
        # (the closed space once stayed air: 250 °C). The Airflow solver gives 32.9 °C
        closed = coolant_passage("conduction")
        self.assertAlmostEqual(hottest(closed), EXPECTED["fem_coolant_passage"], delta=1.0)
        self.assertAlmostEqual(closed["conditions"][0]["heat"], 19.8, delta=0.3)
        self.assertFalse(any("reaches no outside" in message for message in closed["messages"]))
        self.assertAlmostEqual(hottest(coolant_passage("conduction", caps=False)), hottest(closed),
                               delta=0.5)

    def test_heat_sink_wide_gaps(self):
        # 6 mm between the fins: the Airflow solver gives 88.1 °C
        self.check(heat_sink(7, 7.5), EXPECTED["fem_heat_sink_6mm"], tolerance=1.0, radiation=False)

    def test_heat_sink_narrow_gaps(self):
        # 3 mm between the fins: the air between them is a channel. The Airflow solver gives
        # 93 … 95 °C; as free plates the fins read 70.9 °C
        self.check(heat_sink(11, 4.5), EXPECTED["fem_heat_sink_3mm"], tolerance=1.0, radiation=False)

    def test_heat_sink_black(self):
        # black anodised, 3 mm between the fins: the fins mostly see each other. With every
        # face radiating freely the heat sink read 62 °C and radiated 6.4 W — a black box of
        # its outer size radiates 2.5 W at that temperature
        result = self.check(heat_sink(11, 4.5, "Aluminium Black Anodized"),
                            EXPECTED["fem_heat_sink_black"], tolerance=1.0)
        self.assertLess(sum(body["radiation"] for body in result["bodies"]), 4.0)

    def test_closed_housing(self):
        # the board hands most of its heat to the housing walls by radiation, the rest through
        # the air inside. The Airflow solver gives 128.7 °C on a fine grid (115.2 °C without
        # the housing). Before the parts exchanged radiation the chip read 236 °C here.
        result = self.check(HOUSING, EXPECTED["fem_housing"], tolerance=1.5, cell_mm=1.0)
        self.assertGreater(between_parts(result), 0.6)
        free = self.check(BOARD, EXPECTED["fem_board"], tolerance=1.5, cell_mm=1.0)
        self.assertAlmostEqual(hottest(result) - hottest(free), 12.3, delta=4.0)
        # a cover 4 mm above the lid: a narrow gap in the free air beside the enclosed air
        # (whose conductivity is assembled again in every iteration; that once failed with a
        # narrow gap in the model). The lid loses its top face and the chip reads 1 K warmer
        cover = solve(HOUSING + [((70, 70, 2), (0, 0, 22), 0.0, "ABS")], "thermal", cell_mm=1.0)
        self.assertTrue(any("enclosed" in message for message in cover["messages"]))
        self.assertTrue(any(message.startswith("Air gap of 4 mm") for message in cover["messages"]))
        self.assertGreater(hottest(cover), hottest(result) + 0.3)
        self.assertLess(hottest(cover), hottest(result) + 3.0)
        self.assertLess(abs(cover["balance_error"]), 0.001)
        self.assertEqual([far_off(result), far_off(free), far_off(cover)], ["", "", ""])

    def test_housing_with_openings(self):
        # a cable hole of 6 mm in the lid: the Airflow solver finds no difference to the closed
        # housing (130.0 °C both, with 60 000 cells). The air behind an opening narrower than
        # the space counts as enclosed; taken for free air, the chip once read 6 K cooler.
        hole = self.check(housing(lid_with_hole(6.0)), EXPECTED["fem_housing"], tolerance=1.5,
                          cell_mm=1.0)
        self.assertTrue(any("openings" in message for message in hole["messages"]))
        # without the lid the air inside is free air: 7 K cooler than closed in Airflow
        # (120.9 °C with 150 000 cells). The 6 mm of air between the board and the floor stay
        # a narrow gap, whose air is exchanged slowly, and the air comes in past the rim of
        # the walls (see test_space_open_at_the_top): 4 K cooler than closed here (123.6 °C
        # with the own cell size)
        without = self.check(housing(()), EXPECTED["fem_housing_open"], tolerance=1.5, cell_mm=1.0)
        self.assertFalse(any("enclosed" in message for message in without["messages"]))
        # a hole of 16 mm above the chip: its warm air rises through the hole and takes 0.05 W
        # of the 1.5 W along, and the faces inside radiate 0.06 W through it. (The
        # Airflow solver finds the chip 3.0 K cooler than closed with a hole of 20 mm,
        # Conduction 2.5 K with its own cell size; while such a hole counted as closed, the
        # chip read 2.5 K warmer than closed instead.)
        wide = self.check(housing(lid_with_hole(16.0)), EXPECTED["fem_housing_hole"], tolerance=1.0,
                          cell_mm=1.0)
        self.assertLess(hottest(wide), hottest(hole) - 0.7)
        self.assertTrue(any("rises" in message for message in wide["messages"]))
        self.assertTrue(any("openings in the top" in line for line in wide["summary"]))
        self.assertTrue(any("from the faces behind them" in line for line in wide["summary"]))
        self.assertEqual([far_off(hole), far_off(without), far_off(wide)], ["", "", ""])

    def test_housing_without_floor(self):
        # the housing open at the bottom: the warm air stays under the lid, but the faces
        # inside radiate to the room through the opening (0.58 W of the 1.5 W here, most of it
        # from the board). The Airflow solver finds the chip 7.3 K cooler than closed
        # (120.8 °C with 150 000 cells), Conduction 3.8 K (4.4 K, 123.3 °C, with its own cell
        # size). While the faces in enclosed air did not radiate through openings, it read
        # 143 °C
        hood = self.check(BOARD + [LID] + WALLS, EXPECTED["fem_housing_hood"], tolerance=1.0,
                          cell_mm=1.0)
        self.assertLess(hottest(hood), EXPECTED["fem_housing"] - 2.5)
        self.assertTrue(any("radiate to the surroundings through the openings" in message
                            for message in hood["messages"]))
        through = [line for line in hood["summary"] if "from the faces behind them" in line]
        self.assertEqual(len(through), 1)
        self.assertAlmostEqual(float(through[0].split(": ")[1].split(" W")[0]), 0.58, delta=0.1)
        self.assertLess(abs(hood["balance_error"]), 0.001)
        self.assertEqual(far_off(hood), "")
        # nothing leaves through an opening of the closed housing
        closed = solve(HOUSING, "thermal", cell_mm=1.5)
        self.assertFalse(any("from the faces behind them" in line for line in closed["summary"]))

    def test_housing_with_vent_slots(self):
        # slots of 10 × 60 mm, low in one wall and high in the opposite one: the outside air
        # comes in below and the warm air leaves above. Airflow with 150 000 cells: 18.7 cm³/s
        # pass and take 0.22 W along, the chip is 3.5 K cooler than closed (124.6 against
        # 128.1 °C). Conduction took such slots for closed, and for a narrow gap in free air
        # once they were larger: the chip then read warmer than closed
        closed = EXPECTED["fem_housing"]
        slots = self.check(housing(walls=wall_with_slot(-34, -15, 10, 60) +
                                   wall_with_slot(34, 5, 10, 60) + WALLS[2:]),
                           EXPECTED["fem_housing_slots"], tolerance=1.0, cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(slots), 3.5, delta=1.0)
        note = [message for message in slots["messages"] if message.startswith("Air passes through")]
        self.assertEqual(len(note), 1)
        self.assertIn("2 openings, 12 cm² in all", note[0])
        flow = float(note[0].split("): ")[1].split(" cm³/s")[0])
        self.assertAlmostEqual(flow, 18.7, delta=6.0)
        self.assertTrue(any("openings at different heights" in message for message in slots["messages"]))
        self.assertTrue(any(line.startswith("With the air that passes through the openings of enclosed "
                                            "spaces") for line in slots["summary"]))
        self.assertLess(abs(slots["balance_error"]), 0.001)
        # slots of 4 × 40 mm gain 1.3 K in Airflow
        narrow = solve(housing(walls=wall_with_slot(-34, -15, 4, 40) + wall_with_slot(34, 11, 4, 40) +
                               WALLS[2:]), "thermal", cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(narrow), 1.3, delta=0.7)
        # one opening of 20 × 60 mm in the middle of a wall: the air goes in through its lower
        # half and out through the upper one (Airflow: 14.4 cm³/s, the chip 1.4 K cooler than
        # closed). The air inside stays enclosed air under its lid, whatever the size of the
        # opening
        side = self.check(housing(walls=[WALLS[0]] + wall_with_slot(34, -10, 20, 60) + WALLS[2:]),
                          EXPECTED["fem_housing_side"], tolerance=1.0, cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(side), 1.4, delta=1.0)
        self.assertTrue(any("1 opening, 12 cm²" in message for message in side["messages"]))
        self.assertTrue(any("enclosed" in message for message in side["messages"]))
        # (0.24, 0.08 and 0.16 W leave with the air: none is a shape that is known to read far off)
        self.assertEqual([far_off(slots), far_off(narrow), far_off(side)], ["", "", ""])

    def test_housing_with_floor_hole(self):
        # a hole of 20 mm in the floor right below the chip and a slot of 10 × 60 mm high in a
        # wall: the outside air comes in through the hole and blows against the board before
        # it has mixed with the air of the housing. Airflow with 150 000 cells: 19.6 cm³/s
        # pass and the chip is 11.3 K cooler than closed (116.8 against 128.1 °C). Conduction
        # took the heat of that air from the air of the housing only and found 5.5 K
        closed = EXPECTED["fem_housing"]
        floor = lid_with_hole(20.0, z=-16)
        slot = self.check(housing(walls=[WALLS[0]] + wall_with_slot(34, 5, 10, 60) + WALLS[2:], floor=floor),
                          EXPECTED["fem_housing_floor_hole"], tolerance=1.0, cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(slot), 11.3, delta=2.0)
        note = [message for message in slot["messages"] if message.startswith("Air passes through")]
        self.assertEqual(len(note), 1)
        self.assertAlmostEqual(float(note[0].split("): ")[1].split(" cm³/s")[0]), 19.6, delta=4.0)
        self.assertIn("straight from the faces that the air coming in blows against", note[0])
        self.assertAlmostEqual(float(note[0].split("outside, ")[1].split(" W")[0]), 0.17, delta=0.05)
        self.assertLess(abs(slot["balance_error"]), 0.001)
        # a hole of 20 mm in the lid above the chip instead of the slot: the warm air of the chip
        # leaves straight through it and draws more air in below than the estimate of the flow
        # finds. Airflow: 27.2 cm³/s and 15.2 K cooler than closed (112.9 °C); Conduction
        # 17.8 cm³/s and 12.0 K (6.8 K before)
        both = solve(housing(lid_with_hole(20.0), floor=floor), "thermal", cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(both), 15.2, delta=4.5)
        self.assertLess(abs(both["balance_error"]), 0.001)
        # a slot of 6 × 40 mm in the floor beside the board, with the hole in the lid: the air
        # that comes in meets no part, and nothing changes. The chip is 3.8 K cooler than
        # closed in Airflow (124.3 °C) and 4.3 K here
        beside = [((3, 70, 2), (-33.5, 0, -16), 0.0, "ABS"), ((61, 70, 2), (4.5, 0, -16), 0.0, "ABS")] + \
            [((6, 15, 2), (-29, sign * 27.5, -16), 0.0, "ABS") for sign in (-1, 1)]
        side = solve(housing(lid_with_hole(20.0), floor=beside), "thermal", cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(side), 3.8, delta=1.0)
        self.assertFalse(any("straight from the faces" in message for message in side["messages"]))
        self.assertEqual([far_off(slot), far_off(both), far_off(side)], ["", "", ""])
        # holes of 10 mm in the floor and in the lid, below and above the chip: Airflow finds
        # the chip 12.5 K cooler than closed (150 000 cells), Conduction 5.6 K (6 K with its
        # own cell size). The warning names the chip and that documented deviation
        small = solve(housing(lid_with_hole(10.0), floor=lid_with_hole(10.0, z=-16)), "thermal", cell_mm=1.0)
        self.assertAlmostEqual(closed - hottest(small), 5.6, delta=1.5)
        self.assertIn("'B1', right below an opening narrower than 15 mm in the top of a space that air passes "
                      "through, can read up to about 6 K too warm", far_off(small))

    def test_vent_slots_in_adjacent_walls(self):
        # the slots of test_housing_with_vent_slots in two walls next to each other instead of
        # in opposite ones. The air that lies in line with both slots is walled in on no plane
        # through it; taken for outside air, it cut the air inside in two and gave it openings
        # it does not have (4 openings with 81 cm²: 112.9 °C against 119.0 °C for the opposite
        # walls; with two slots of 20 × 60 mm under the lid 129.3 °C against 119.5 °C)
        def across(blocks):
            """The wall turned by a quarter: along X at Y = its former X."""
            return [((sy, sx, sz), (cy, cx, cz), power, material)
                    for (sx, sy, sz), (cx, cy, cz), power, material in blocks]

        for low, high in (((-15, 10), (5, 10)), ((-5, 20), (-5, 20))):
            first = wall_with_slot(-34, low[0], low[1], 60)
            opposite = solve(housing(walls=first + wall_with_slot(34, high[0], high[1], 60) + WALLS[2:]),
                             "thermal", cell_mm=1.5)
            adjacent = solve(housing(walls=first + [WALLS[1], WALLS[2]] +
                                     across(wall_with_slot(34, high[0], high[1], 60))),
                             "thermal", cell_mm=1.5)
            self.assertAlmostEqual(hottest(adjacent), hottest(opposite), delta=1.0)
            for result in (opposite, adjacent):
                note = [message for message in result["messages"] if message.startswith("Air passes through")]
                self.assertEqual(len(note), 1)
                self.assertIn("(2 openings, ", note[0])
                self.assertLess(abs(result["balance_error"]), 0.001)

    def test_housing_with_much_power(self):
        # an aluminium plate of 100 mm with 10 W on posts of 10 mm in a housing of
        # 150 × 150 × 60 mm. With holes of 40 mm in the floor and in the lid the Airflow solver
        # (150 000 cells) reads 87.8 °C with 206 cm³/s passing, Conduction 100 °C with
        # 125 cm³/s; with a grille of seven slots of 6 × 100 mm in the lid 98.0 °C (in a run
        # that did not settle) against 114 °C. More air passes than the estimates find. Not
        # repaired: one warning names these shapes, with the deviation that is documented
        def plate(z, slots=(), width=0.0, length=0.0):
            """The floor or the lid at the height z with slots of width × length mm along Y at
            the given X, as blocks."""
            if not slots:
                return [((150, 150, 2), (0, 0, z), 0.0, "ABS")]
            edges = [-75.0] + [x + sign * width / 2.0 for x in slots for sign in (-1, 1)] + [75.0]
            rim = (150.0 - length) / 2.0
            return [((150, rim, 2), (0, sign * (75.0 - rim / 2.0), z), 0.0, "ABS") for sign in (-1, 1)] + \
                [((right - left, length, 2), ((left + right) / 2.0, 0, z), 0.0, "ABS")
                 for left, right in zip(edges[::2], edges[1::2])]

        inside = [((100, 100, 3), (0, 0, -16.5), 10.0, "Aluminium")] + \
            [((6, 6, 10), (x, y, -23), 0.0, "ABS") for x in (-46, 46) for y in (-46, 46)]
        walls = [((2, 150, 56), (sign * 74, 0, 0), 0.0, "ABS") for sign in (-1, 1)] + \
            [((146, 2, 56), (0, sign * 74, 0), 0.0, "ABS") for sign in (-1, 1)]
        hole = {"slots": (0,), "width": 40.0, "length": 40.0}
        holes = solve(inside + walls + plate(-29, **hole) + plate(29, **hole), "thermal", cell_mm=2.0)
        self.assertAlmostEqual(hottest(holes), 100.0, delta=1.5)
        note = far_off(holes)
        self.assertTrue(note.startswith("⚠ Shapes for which Conduction is known to read far from the Airflow "
                                        "solver: the parts in the space around 'B0' with 2 openings (32 cm² in "
                                        "all), whose air takes "), note)
        self.assertTrue(note.endswith(". Use the Airflow solver where these temperatures matter."), note)
        self.assertAlmostEqual(float(note.split("whose air takes ")[1].split(" W")[0]), 2.8, delta=0.4)
        # … and the air that rises through the hole in the lid (0.53 W): two shapes. (That heat
        # counts per housing: see test_warning_per_housing)
        self.assertEqual(note.count("can read up to about 15 K too warm (more air passes than estimated)"), 2)
        grille = solve(inside + walls + plate(-29) +
                       plate(29, slots=tuple(range(-48, 49, 16)), width=6.0, length=100.0), "thermal", cell_mm=2.0)
        self.assertAlmostEqual(hottest(grille), 114.0, delta=1.5)
        note = far_off(grille)
        self.assertTrue(note.startswith("⚠ A shape for which Conduction is known to read far from the Airflow "
                                        "solver: the parts below the openings in the top of the space around "
                                        "'B0', through which "), note)
        self.assertAlmostEqual(float(note.split("through which ")[1].split(" W")[0]), 0.75, delta=0.15)
        self.assertIn("W rise, can read up to about 15 K too warm", note)
        self.assertLess(abs(holes["balance_error"]) + abs(grille["balance_error"]), 0.001)

    def test_warning_per_housing(self):
        # two of the small housings with a hole of 40 mm in the lid: 0.25 W rise through each,
        # too little for the warning, and each chip reads what it reads alone (the two were
        # added up, 0.51 W, and both housings were said to read up to 15 K too warm)
        one = housing(lid_with_hole(40.0))
        two = one + [(size, (at[0] + 150, at[1], at[2]), power, material) for size, at, power, material in one]
        alone, both = (solve(blocks, "thermal", cell_mm=1.0, max_cells=800000) for blocks in (one, two))
        self.assertAlmostEqual(hottest(alone), hottest(both), delta=0.1)
        self.assertEqual([far_off(alone), far_off(both)], ["", ""])

    def test_warning_beside_another_source(self):
        # the plate of 100 mm, 3 mm beside a heated one of half its height (5 W), reads 6 K too
        # cool, also with another warm plate 200 mm away: the 0.98 W that cross the gap count
        # against the heat of the warm plate beside it. (They counted against that of all
        # sources, 10 W, and the warning was gone)
        plates = [((100, 3, 50), (0, 0, -25), 5.0, "Aluminium"), ((100, 3, 100), (0, 6, 0), 0.0, "Aluminium"),
                  ((100, 3, 100), (0, 200, 0), 5.0, "Aluminium")]
        result = solve(plates, "thermal")
        self.assertAlmostEqual(result["bodies"][1]["mean"], 40.6, delta=1.5)
        self.assertIn("'B0'", far_off(result))
        self.assertIn("6 K too cool", far_off(result))
        # the same for the 1.9 of 5 W that the air below a cover on posts takes outside, with
        # another plate that gives off 50 W
        away = solve(COVER_ON_POSTS + [((100, 100, 3), (200, 0, -1.5), 50.0, "Aluminium")], "thermal", cell_mm=2.0)
        self.assertAlmostEqual(away["bodies"][0]["mean"], 62.6, delta=1.0)
        self.assertIn("4 K too cool", far_off(away))

    def test_warning_follows_the_rise(self):
        # a strip with 1 W, 33 K above the room, 2 mm beside a plate that is 7 K above it:
        # Airflow with 150 000 cells finds the strip 1.4 K and the plate 0.3 K cooler. The
        # 10 K too warm and 6 K too cool found with 5 W are no claim to make here
        weak = solve([((100, 3, 10), (0, 0, -45), 1.0, "Aluminium"), ((100, 3, 100), (0, 5, 0), 0.0, "Aluminium")],
                     "thermal")
        self.assertAlmostEqual(weak["bodies"][0]["mean"], 58.2, delta=1.5)
        self.assertEqual(far_off(weak), "")
        # and a plate whose far face is held at the temperature of the room is not 6 K too cool
        held = solve([((100, 3, 50), (0, 0, -25), 5.0, "Aluminium"), ((100, 3, 100), (0, 6, 0), 0.0, "Aluminium")],
                     "thermal", conditions=[("fixed", ((1, 3),), {"temperature_c": 25.0})])       # (+Y)
        self.assertAlmostEqual(held["bodies"][1]["mean"], 25.0, delta=0.1)
        self.assertEqual(far_off(held), "")

    def test_warning_names_parts_together(self):
        # two covers on posts: one entry for both, which names the plate below each (it was
        # there twice, word for word the same)
        note = far_off(solve(COVER_ON_POSTS + [(size, (at[0] + 130, at[1], at[2]), power, material)
                                               for size, at, power, material in COVER_ON_POSTS],
                             "thermal", cell_mm=2.0))
        self.assertEqual(note.count("the air below a board or a cover on posts"), 1)
        self.assertIn("'B0'", note)
        self.assertIn("'B6'", note)

    def test_board_and_cover_on_posts(self):
        # a board of 100 × 80 mm with a 2 W chip on four standoffs of 8 mm above an aluminium
        # base plate. The posts close the air under the board in at its corners, so it counts
        # as a space with a roof and four openings (see _roofed_air). Airflow with 150 000
        # cells: 156.3 °C, and 139.5 °C for the board alone: the base costs 17 K
        board = [((120, 100, 3), (0, 0, -1.5), 0.0, "Aluminium"), ((100, 80, 1.6), (0, 0, 8.8), 0.0, "FR-4"),
                 ((15, 15, 2), (0, 0, 10.6), 2.0, "Mould compound")] + \
            [((5, 5, 8), (x, y, 4), 0.0, "ABS") for x in (-45, 45) for y in (-35, 35)]
        result = solve(board, "thermal", cell_mm=1.6)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_board_on_posts"], delta=1.5)
        self.assertAlmostEqual(hottest(result), 156.3, delta=4.0)
        self.assertTrue(any("4 openings" in message for message in result["messages"]))
        self.assertEqual(far_off(result), "")              # (0.04 of the 2 W leave with that air)
        # a plastic cover on posts 30 mm above a plate of 100 mm with 5 W: Airflow 66.3 °C (the
        # plate alone 67.0 °C). The estimate for its four tall openings takes too much heat
        # out, and the plate reads 3 to 4 K too cool
        result = solve(COVER_ON_POSTS, "thermal", cell_mm=2.0)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_cover_on_posts"], delta=1.0)
        self.assertAlmostEqual(hottest(result), 66.3, delta=5.0)
        self.assertLess(abs(result["balance_error"]), 0.001)
        # … which the warning says (1.89 of the 5 W leave with the air of that space)
        self.assertIn("the parts at the space around 'B0' with 4 openings (106 cm² in all), the air below a "
                      "board or a cover on posts, can read up to about 3 K too warm (a warm part above a cold "
                      "base) or 4 K too cool (a warm part below a cover)", far_off(result))

    def test_tube(self):
        # a square aluminium tube of 40 mm with walls of 3 mm, 40 mm long, 5 W: lying, the warm
        # air stays under its top wall and only leaves through the upper halves of its two
        # ends (Airflow with 150 000 cells: 79.9 °C; taken for free air it read 75.2 °C)
        wall = [((40, 40, 3), (0, 0, 18.5)), ((40, 3, 34), (0, 18.5, 0))]
        lying = solve([(size, tuple(sign * c for c in centre), 1.25, "Aluminium")
                       for size, centre in wall for sign in (-1, 1)], "thermal", cell_mm=1.5)
        self.assertAlmostEqual(hottest(lying), EXPECTED["fem_tube"], delta=1.0)
        self.assertAlmostEqual(hottest(lying), 79.9, delta=2.5)
        self.assertTrue(any("2 openings" in message for message in lying["messages"]))
        self.assertLess(abs(lying["balance_error"]), 0.001)
        # (1.63 of the 5 W leave with the air, straight through: no housing with much power)
        self.assertEqual(far_off(lying), "")
        # upright it is a chimney: free air, as before
        wall = [((3, 40, 40), (18.5, 0, 0)), ((34, 3, 40), (0, 18.5, 0))]
        upright = solve([(size, tuple(sign * c for c in centre), 1.25, "Aluminium")
                         for size, centre in wall for sign in (-1, 1)], "thermal", cell_mm=1.5)
        self.assertFalse(any("enclosed" in message for message in upright["messages"]))
        self.assertFalse(any("open at the top" in message for message in upright["messages"]))
        self.assertLess(hottest(upright), hottest(lying) - 5.0)

    def test_spaces_open_at_the_top(self):
        # a cup of 12 × 12 × 10 cells with walls of one cell: 10 × 10 × 9 cells of air inside
        from scipy import ndimage
        owner = np.full((16, 16, 14), -1)
        owner[2:14, 2:14, 2:12] = 0
        owner[3:13, 3:13, 3:12] = -1
        found = sim._pits(owner, 1, ndimage)
        self.assertEqual(found["area"].tolist(), [100])
        self.assertAlmostEqual(found["width"][0], 10.0)
        self.assertAlmostEqual(found["depth"][0], 9.0)
        self.assertEqual(found["top"].tolist(), [11])
        self.assertEqual(int((found["cells"] == 0).sum()), 900)
        self.assertEqual(int(found["cells"][owner != -1].max()), -1)
        self.assertEqual((int(found["island"].max()), found["rest"].tolist()), (-1, [False]))
        # a part of 4 × 4 cells that stands in it: its cells beside the space are marked, so
        # that its faces do not count as the rim of the space
        part = owner.copy()
        part[6:10, 6:10, 3:8] = 0
        found = sim._pits(part, 1, ndimage)
        self.assertEqual(found["area"].tolist(), [100])
        self.assertAlmostEqual(found["depth"][0], 8.2)
        self.assertEqual(int((found["island"] == 0).sum()), 12 * 5)
        self.assertEqual(int((found["island"][6:10, 6:10, 3:8] == 0).sum()), 12 * 5)
        # under a lid with a hole of 6 × 6 cells the opening is the hole
        lid = owner.copy()
        lid[2:14, 2:14, 11] = 0
        lid[5:11, 5:11, 11] = -1
        found = sim._pits(lid, 1, ndimage)
        self.assertEqual(found["area"].tolist(), [36])
        self.assertAlmostEqual(found["width"][0], 6.0)
        self.assertAlmostEqual(found["depth"][0], 8.36)
        # not if the air below the lid is outside air only because of a face condition
        opened = np.zeros(owner.shape, bool)
        opened[3:13, 3:13, 3:11] = True
        self.assertIsNone(sim._pits(lid, 1, ndimage, opened))
        # without its floor it is a chimney, lying it is open in its planes, upside down it
        # is not open above: none of them
        chimney = owner.copy()
        chimney[3:13, 3:13, 2] = -1
        self.assertIsNone(sim._pits(chimney, 1, ndimage))
        self.assertIsNone(sim._pits(np.ascontiguousarray(owner.transpose(2, 1, 0)), 1, ndimage))
        self.assertIsNone(sim._pits(np.ascontiguousarray(owner[:, :, ::-1]), 1, ndimage))
        # nor is the air between fins on a base plate, which is open at their ends
        fins = np.full((16, 16, 14), -1)
        fins[2:14, 2:14, 2:4] = 0
        fins[2:14:3, 2:14, 4:12] = 0
        self.assertIsNone(sim._pits(fins, 1, ndimage))
        # the enclosed air of a housing (owner 1) is no outside air
        closed = lid.copy()
        closed[5:11, 5:11, 11] = 0
        closed[3:13, 3:13, 3:11] = 1
        self.assertIsNone(sim._pits(closed, 1, ndimage))
        # and what is left of a space of enclosed air in a corner is marked as such
        corner = owner.copy()
        corner[3:13, 3:13, 3:12] = 1
        corner[3:5, 3:5, 3:12] = -1
        found = sim._pits(corner, 1, ndimage)
        self.assertEqual((found["area"].tolist(), found["width"].tolist(), found["rest"].tolist()),
                         ([4], [2.0], [True]))

    def test_space_open_at_the_top(self):
        # an aluminium cup of 40 mm with walls of 3 mm, 5 W: the air inside is exchanged
        # through the opening only, and what comes in has passed the warm rim. The Airflow
        # solver (150 000 cells) finds 85.6 °C, nearly as warm as a solid block of that size
        # (87.0 °C): 12 cm³/s pass the opening at 70 °C and take 0.17 W along. Conduction
        # took the inside for free air and read 67.5 °C
        result = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=1.5)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_cup"], delta=1.0)
        self.assertAlmostEqual(hottest(result), 85.6, delta=2.5)
        note = [message for message in result["messages"] if message.startswith("Space open at the top")]
        self.assertEqual(len(note), 1)
        self.assertAlmostEqual(float(note[0].split("opening ")[1].split(" cm²")[0]), 11.6, delta=0.6)
        self.assertAlmostEqual(float(note[0].split("counts as ")[1].split(" °C")[0]), 70.5, delta=5.0)
        given = float(note[0].split("give off ")[1].split(" W")[0])
        self.assertAlmostEqual(given, 0.17, delta=0.1)
        self.assertTrue(any(f"open at the top: {given:.3g} W" in line for line in result["summary"]))
        self.assertLess(abs(result["balance_error"]), 0.001)
        # a tray of 80 × 80 × 20 mm: 64.1 °C in Airflow (55.1 °C here before)
        tray = solve(cup(80, 80, 20, 3, 5.0), "thermal", cell_mm=1.5)
        self.assertAlmostEqual(hottest(tray), EXPECTED["fem_tray"], delta=1.0)
        self.assertAlmostEqual(hottest(tray), 64.1, delta=2.5)
        self.assertEqual([far_off(result), far_off(tray)], ["", ""])
        # the lower the rim, the less it holds back: with a rim of 5 mm the Airflow solver
        # (400 000 cells) reads 72.8 °C; taken for free air it read 67.2 °C here, held back
        # like a deep space 79.2 °C
        low = solve(cup(80, 80, 8, 3, 5.0), "thermal", cell_mm=1.5)
        self.assertAlmostEqual(hottest(low), 72.8, delta=2.0)
        # a plate of 40 × 40 × 3 mm with 5 W reads 158.3 °C alone in Airflow, 148.0 °C with a
        # rim of 2 mm and 135.0 °C with one of 5 mm (taken for free air: 135.6 and 116.6 °C)
        plate = solve([((40, 40, 3), (0, 0, 0), 5.0, "Aluminium")], "thermal", cell_mm=1.0)
        rim = solve(cup(40, 40, 5, 3, 5.0), "thermal", cell_mm=1.0)
        self.assertAlmostEqual(hottest(plate), 158.3, delta=3.5)
        self.assertAlmostEqual(hottest(rim), 148.0, delta=2.5)
        self.assertAlmostEqual(hottest(solve(cup(40, 40, 8, 3, 5.0), "thermal", cell_mm=1.0)), 135.0,
                               delta=2.5)
        self.assertLess(hottest(rim), hottest(plate) - 5.0)       # the rim adds faces
        # a warm plate on the floor of a plastic cup: the walls stay cold, the air comes in
        # nearly fresh and the plate is not held back (94.4 °C in Airflow, 94.8 °C here before)
        plastic = solve(cup(40, 40, 40, 3, 0.0, "ABS") + [((30, 30, 3), (0, 0, -15.5), 2.0, "Aluminium")],
                        "thermal", cell_mm=1.5)
        self.assertAlmostEqual(hottest(plastic), 94.4, delta=3.0)
        self.assertLess(max(body["mean"] for body in plastic["bodies"][1:5]), 35.0)
        for message in plastic["messages"]:                # (if it is mentioned at all)
            if message.startswith("Space open at the top"):
                self.assertGreater(float(message.split(" W, ")[1].split("%")[0]), 80.0)

    def test_part_near_the_rim(self):
        # an aluminium block of 30 × 30 mm with 2 W in a plastic cup of 40 × 40 × 21 mm, 2 mm
        # from its walls, its top 1.5 and 3 mm below the rim. Airflow with 150 000 cells: 79.3
        # and 80.4 °C, the walls at 46 to 48 °C: of the 1.07 W that the block gives to the air,
        # 0.72 W cross the 2 mm to the walls by conduction and 0.2 to 0.3 W leave through the
        # opening. While the top of the block counted as the rim of the space, it warmed its
        # own cooling air (99.0 and 88.6 °C), and without the conduction across the gap the
        # block still read 87.9 and 88.6 °C
        def block_in_cup(below):
            top = 10.5 - below
            return cup(40, 40, 21, 3, 0.0, "ABS") + \
                [((30, 30, top + 7.5), (0, 0, (top - 7.5) / 2.0), 2.0, "Aluminium")]

        near, deeper = (solve(block_in_cup(below), "thermal", cell_mm=1.5) for below in (1.5, 3.0))
        self.assertAlmostEqual(hottest(near), 79.3, delta=2.5)
        self.assertAlmostEqual(hottest(deeper), 80.4, delta=2.5)
        self.assertLess(abs(hottest(near) - hottest(deeper)), 3.0)
        for result in (near, deeper):
            # (the mesh of 1.5 mm makes the gap of 2 mm one cell on two sides and two cells
            # on the other two: the walls behind the narrow sides read as in Airflow, the
            # other two 9 K cooler)
            walls = [body["mean"] for body in result["bodies"][1:5]]
            self.assertGreater(np.mean(walls), 41.0)
            self.assertAlmostEqual(max(walls), 47.0, delta=2.0)
            # the two gaps that pass the most are named, the other two counted in one line,
            # and all four make up the line of the summary
            note = [message for message in result["messages"] if message.startswith("Upright air gap")]
            self.assertEqual(len(note), 2)
            self.assertTrue(all("between 'B5' and" in message and "from 'B5'" in message for message in note))
            more = [message for message in result["messages"] if "more upright air gap" in message]
            self.assertEqual(len(more), 1)
            self.assertTrue(more[0].startswith("2 more upright air gaps pass "))
            passed = sum(float(message.split("): ")[1].split(" W")[0]) for message in note) + \
                float(more[0].split("pass ")[1].split(" W")[0])
            crossing = [line for line in result["summary"] if "narrow gaps" in line]
            total = float(crossing[0].split(": ")[1].split(" W")[0])
            self.assertAlmostEqual(passed, total, delta=0.005)
            self.assertAlmostEqual(total, 0.72, delta=0.25)
            self.assertLess(abs(result["balance_error"]), 0.001)

    def test_upright_air_gap(self):
        # two upright aluminium plates of 100 × 100 × 3 mm, 2 mm apart, 5 W in one of them: the
        # air between them hardly moves, and the heat crosses it by conduction. Airflow with
        # 150 000 cells, one cell across the gap: 60.9 °C and 47.2 °C; with two cells across
        # it (610 000 cells): 62.9 °C and 49.3 °C. Conduction only took the convection of the
        # two faces away and read 75.4 °C and 28.4 °C
        plate = (100, 3, 100)
        close = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 5, 0), 0.0, "Aluminium")],
                      "thermal")
        heated, passive = (body["mean"] for body in close["bodies"])
        self.assertAlmostEqual(heated, EXPECTED["fem_upright_gap"][0], delta=1.0)
        self.assertAlmostEqual(passive, EXPECTED["fem_upright_gap"][1], delta=1.5)
        self.assertAlmostEqual(heated, 62.9, delta=2.0)
        self.assertAlmostEqual(passive, 49.3, delta=2.5)
        note = [message for message in close["messages"] if message.startswith("Upright air gap")]
        self.assertEqual(len(note), 1)
        self.assertIn("between 'B0' and 'B1'", note[0])
        self.assertIn("from 'B0'", note[0])
        crossing = float(note[0].split("): ")[1].split(" W")[0])
        self.assertGreater(crossing, 1.0)
        self.assertTrue(any(f"from face to face: {crossing:.4g} W" in line for line in close["summary"]))
        self.assertLess(abs(close["balance_error"]), 0.001)
        self.assertEqual(far_off(close), "")               # (neither plate reaches above the other)
        # 20 mm apart both faces have their own air and nothing crosses (Airflow: 57.8 °C and
        # 25.8 °C; 59.4 °C here, as for the plate alone)
        far = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 23, 0), 0.0, "Aluminium")],
                    "thermal")
        self.assertAlmostEqual(far["bodies"][0]["mean"], EXPECTED["fem_plate_vertical"], delta=1.0)
        self.assertLess(far["bodies"][1]["mean"], 27.0)
        self.assertFalse(any(message.startswith("Upright air gap") for message in far["messages"]))

    def test_boundary_layer_in_an_upright_gap(self):
        # the two plates of test_upright_air_gap 5 and 10 mm apart: the air that the heated
        # plate warms rises between them, and the passive plate takes heat from it. Airflow
        # with 150 000 cells: 59.8 °C and 36.2 °C at 5 mm, 57.9 °C and 28.1 °C at 10 mm.
        # Conduction only passed what the two faces lose in convection, and the passive plate
        # read 31.6 °C and 26.5 °C (the heated one 60.7 °C and 59.6 °C)
        plate = (100, 3, 100)
        for gap, heated_air, passive_air, tolerance in ((5, 59.8, 36.2, 2.0), (10, 57.9, 28.1, 1.0)):
            pair = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 3 + gap, 0), 0.0, "Aluminium")],
                         "thermal")
            heated, passive = (body["mean"] for body in pair["bodies"])
            self.assertAlmostEqual(heated, heated_air, delta=2.5)
            self.assertAlmostEqual(passive, passive_air, delta=tolerance)
            self.assertLess(abs(pair["balance_error"]), 0.001)
        # the share of the conduction through still air that crosses: the boundary layer of
        # a plate of 100 mm at 36 K reaches 19.5 mm, and nothing crosses a wider gap
        self.assertAlmostEqual(float(sim._layer_share(36.0, 0.005, 0.1)), 0.553, delta=0.005)
        self.assertAlmostEqual(float(sim._layer_share(36.0, 0.019, 0.1)), 0.0, delta=0.001)
        self.assertEqual(float(sim._layer_share(36.0, 0.02, 0.1)), 0.0)
        self.assertEqual(float(sim._layer_share(36.0, 0.0, 0.1)), 1.0)

    def test_upright_gap_with_conditions(self):
        # the two plates of test_upright_air_gap, with a face condition on the face of the
        # passive plate that looks into the gap: the condition says what happens at that
        # face, so nothing crosses the gap to it and no gap is reported
        plate = (100, 3, 100)
        blocks = [(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 5, 0), 0.0, "Aluminium")]
        inner = [(1, 2)]

        def run(conditions=(), **settings):
            result = solve(blocks, "thermal", cell_mm=2.5, conditions=conditions, **settings)
            self.assertLess(abs(result["balance_error"]), 0.001)
            return [body["mean"] for body in result["bodies"]], \
                [message for message in result["messages"] if message.startswith("Upright air gap")], \
                [line for line in result["summary"] if "narrow gaps" in line]

        (heated, passive), note, line = run()
        self.assertAlmostEqual(heated, 63.8, delta=1.0)
        self.assertAlmostEqual(passive, 47.1, delta=1.5)
        self.assertEqual((len(note), len(line)), (1, 1))
        plain = heated
        # insulated: the passive plate stays at the temperature of the room
        (heated, passive), note, line = run([("insulated", inner, {})])
        self.assertGreater(heated, plain + 9.0)
        self.assertAlmostEqual(passive, AMBIENT, delta=0.05)
        self.assertEqual(note + line, [])
        # a coefficient of its own (towards the room), a temperature held by something
        # that is not the air
        (heated, passive), note, line = run([("convection", inner, {"h": 10.0})])
        self.assertGreater(heated, plain + 8.0)
        self.assertLess(passive, 27.0)
        self.assertEqual(note + line, [])
        (heated, passive), note, line = run([("fixed", inner, {"temperature_c": 30.0})])
        self.assertGreater(heated, plain + 9.0)
        self.assertAlmostEqual(passive, 30.0, delta=0.1)
        self.assertEqual(note + line, [])
        # one coefficient for all faces: no estimate of the air between the parts at all
        (heated, passive), note, line = run(convection="fixed", h=8.0)
        self.assertLess(passive, 26.0)
        self.assertEqual(note + line, [])

    def test_several_upright_gaps(self):
        # five upright plates 2 mm apart, 5 W in the middle one: the two gaps that pass the
        # most are named, the others counted in one line (once only two were mentioned and
        # the summary gave more than their sum)
        plate = (100, 3, 100)
        result = solve([(plate, (0, 5 * index, 0), 5.0 if index == 2 else 0.0, "Aluminium")
                        for index in range(5)], "thermal", cell_mm=2.5)
        means = [body["mean"] for body in result["bodies"]]
        self.assertAlmostEqual(means[1], means[3], delta=0.05)
        self.assertAlmostEqual(means[0], means[4], delta=0.05)
        self.assertGreater(means[2], means[1] + 10.0)
        self.assertGreater(means[1], means[0] + 5.0)
        note = [message for message in result["messages"] if message.startswith("Upright air gap")]
        self.assertEqual(len(note), 2)
        self.assertTrue(all("between 'B2' and" in message and "from 'B2'" in message for message in note))
        more = [message for message in result["messages"] if "more upright air gap" in message]
        self.assertEqual(len(more), 1)
        self.assertTrue(more[0].startswith("2 more upright air gaps pass "))
        passed = sum(float(message.split("): ")[1].split(" W")[0]) for message in note) + \
            float(more[0].split("pass ")[1].split(" W")[0])
        total = float([line for line in result["summary"] if "narrow gaps" in line][0]
                      .split(": ")[1].split(" W")[0])
        self.assertAlmostEqual(passed, total, delta=0.02)
        self.assertLess(abs(result["balance_error"]), 0.001)

    def test_gaps_without_a_source(self):
        # a heat sink whose base is held at 80 °C, no source: its fins are at one temperature
        # and nothing worth a word crosses the gaps between them. (What is worth a message
        # was measured by the power of the sources, zero here, so two gaps were named with
        # a millionth of a watt each.)
        blocks = [(size, centre, 0.0, material) for size, centre, _power, material in heat_sink(7, 4.5)]
        result = solve(blocks, "thermal", cell_mm=1.5,
                       conditions=[("fixed", [(0, 2)], {"temperature_c": 80.0})])
        self.assertGreater(-result["conditions"][0]["heat"], 4.0)
        self.assertFalse(any("air gap" in message.lower() for message in result["messages"]))
        self.assertFalse(any("narrow gaps" in line for line in result["summary"]))
        self.assertLess(abs(result["balance_error"]), 0.001)

    def test_parts_colder_than_the_room(self):
        # an upright plate of 100 × 100 × 3 mm with one face held 20 K below the room takes up
        # what it gives off held 20 K above it (the radiation is a little less at the lower
        # temperature). With the coefficient of a face at the temperature of the room for
        # every colder face it took up 0.74 W, against 2.56 W given off
        plate = (100, 3, 100)

        def held(temperature, blocks, face, **settings):
            result = solve(blocks, "thermal", **settings,
                           conditions=[("fixed", [face], {"temperature_c": temperature, "in_air": True})])
            self.assertLess(abs(result["balance_error"]), 0.001)
            return result

        cold, warm = (held(temperature, [(plate, (0, 0, 0), 0.0, "Aluminium")], (0, 2), cell_mm=2.5)
                      for temperature in (5.0, 45.0))
        taken, given = cold["conditions"][0]["heat"], -warm["conditions"][0]["heat"]
        self.assertAlmostEqual(given, 2.56, delta=0.1)
        self.assertAlmostEqual(taken, given, delta=0.1)
        # a passive plate 15 mm beside it has its own air either way. (A part colder than
        # the room made every gap of up to 40 mm beside it conduct like still air: the
        # passive plate read 17.1 °C; Airflow with 150 000 cells: 24.1 °C.)
        pair = [(plate, (0, 0, 0), 0.0, "Aluminium"), (plate, (0, 18, 0), 0.0, "Aluminium")]
        cold, warm = (held(temperature, pair, (0, 2), cell_mm=2.5) for temperature in (5.0, 45.0))
        self.assertAlmostEqual(cold["bodies"][1]["mean"], 24.1, delta=0.7)
        self.assertAlmostEqual(warm["bodies"][1]["mean"] - AMBIENT, AMBIENT - cold["bodies"][1]["mean"],
                               delta=0.3)
        for result in (cold, warm):
            self.assertFalse(any(message.startswith("Upright air gap") for message in result["messages"]))
        # the aluminium cup of 40 mm with its underside held: Airflow with 150 000 cells
        # takes up 1.20 W at 5 °C and gives off 1.24 W at 45 °C. The cold air stays in the
        # cup; with its inside taken for free air it took up 2.0 W
        cold, warm = (held(temperature, cup(40, 40, 40, 3, 0.0), (0, 4), cell_mm=2.0)
                      for temperature in (5.0, 45.0))
        self.assertAlmostEqual(cold["conditions"][0]["heat"], 1.20, delta=0.15)
        self.assertAlmostEqual(-warm["conditions"][0]["heat"], 1.24, delta=0.1)
        note = [message for message in cold["messages"] if message.startswith("Space open at the top")]
        self.assertEqual(len(note), 1)
        self.assertIn("colder than the surroundings", note[0])
        note = [message for message in warm["messages"] if message.startswith("Space open at the top")]
        self.assertEqual(len(note), 1)
        self.assertIn("give off", note[0])
        # two plates lying 5 mm above each other, the lower one held: the gap is found for
        # the cold one as for the warm one
        flat = [((60, 60, 3), (0, 0, 0), 0.0, "Aluminium"), ((60, 60, 3), (0, 0, 8), 0.0, "Aluminium")]
        for temperature in (5.0, 45.0):
            result = held(temperature, flat, (0, 4), cell_mm=2.5)
            note = [message for message in result["messages"] if message.startswith("Air gap of 5 mm")]
            self.assertEqual(len(note), 1)
            self.assertIn("cross it through the air", note[0])
            self.assertGreater(abs(result["bodies"][1]["mean"] - AMBIENT), 8.0)

    def test_faces_in_planes_of_cell_centres(self):
        # a box whose faces lie in planes of cell centres (vertices in cell units, the centre
        # of cell n at n): every cell belongs to it or not by one point, a little off its
        # centre. (The ray across such a face settled it one way and the two rays along it
        # the other way: the box lost the 7 cells along three of its edges.)
        import manifold3d as m3
        for low in ((1.0, 1.0, 1.0), (1.5, 1.0, 1.0), (1.5, 1.5, 1.0), (1.5, 1.5, 1.5)):
            mesh = m3.Manifold.cube([3.0, 3.0, 3.0]).translate(list(low)).to_mesh()
            triangles = np.asarray(mesh.vert_properties)[:, :3].astype(float)[np.asarray(mesh.tri_verts)]
            self.assertEqual(int(sim.voxelize(triangles, (6, 6, 6)).sum()), 27)
        # two blocks that touch 3 mm above the lowest face, at cells of 1.2 mm: the plane
        # where they meet is one of cell centres, and the layer of cells there belonged to
        # neither (158 °C, with "Air gap of 1.2 mm between 'B0' and 'B1'")
        blocks = [((40, 40, 3), (0, 0, 1.5), 0.0, "Aluminium"), ((20, 20, 3), (0, 0, 4.5), 2.0, "Aluminium")]
        fine, tied = (solve(blocks, "thermal", cell_mm=cell) for cell in (1.0, 1.2))
        self.assertAlmostEqual(hottest(tied), hottest(fine), delta=1.5)
        self.assertFalse(any("gap" in message.lower() for message in tied["messages"]))
        self.assertLess(tied["bodies"][1]["mean"] - tied["bodies"][0]["mean"], 0.5)
        # the cup with walls of 3 mm at cells of 2 mm: its corners stayed open, so it was no
        # space open at the top and read 67.2 °C
        tied = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=2.0)
        self.assertAlmostEqual(hottest(tied), EXPECTED["fem_cup"], delta=1.5)
        self.assertTrue(any(message.startswith("Space open at the top") for message in tied["messages"]))

    def test_upright_gap_in_one_part(self):
        # a slot of 4 mm between the two walls of one plastic profile, a 1 W heater on the
        # outside of one wall: what crosses the slot is reported for the part itself
        import manifold3d as m3
        mesh = (m3.Manifold.cube([60, 16, 40], True) -
                m3.Manifold.cube([62, 4, 36], True).translate([0, 0, 4])).to_mesh()
        vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float).tolist()
        triangles = [tuple(int(i) for i in triangle) for triangle in np.asarray(mesh.tri_verts)]
        study = sim.study_new()
        body = sim.thermal_body("Profile", vertices, triangles, sim.segment_faces(vertices, triangles),
                                material="ABS", power_w=0.0)
        component = sim.cad.assembly_add_component(study, "Profile", "block", [body],
                                                   shape={"size": [60, 16, 40]}, source="test")
        body["name"] = component["name"]
        component["pivot"], component["position"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        sim.study_add_primitive(study, "block", {"size": [40, 2, 30]}, "Heater", (0, -9, 2), 1.0, "Aluminium")
        study["settings"].update(mode="thermal", cell_mm=2.0)
        result = sim.solve_study(study)
        note = [message for message in result["messages"] if message.startswith("Upright air gap")]
        self.assertEqual(len(note), 1)
        self.assertIn("in 'Profile' (4 mm)", note[0])
        self.assertIn("from wall to wall", note[0])
        self.assertAlmostEqual(float(note[0].split("): ")[1].split(" W")[0]), 0.094, delta=0.03)
        self.assertLess(abs(result["balance_error"]), 0.001)

    def test_bath_below_the_rim(self):
        # water in the aluminium cup of 40 mm with 5 W, up to 20 mm below its rim: the air
        # above the water is a space open at the top, and its dry faces are held back as in the
        # empty cup. The air that takes the vapour comes in as dry as the room's and the
        # vapour makes it lighter, so the evaporation is held back far less than the
        # convection: by the rim, which keeps the air off a small surface. The Airflow solver,
        # which follows the vapour: the water at 60.8 / 60.6 °C with 2.09 / 2.14 W of
        # evaporation on 60 000 / 150 000 cells. (Before the flow of the evaporation was
        # counted: 61.0 / 60.2 / 62.2 °C with 2.07 / 2.16 / 2.09 W on 60 000 / 150 000 /
        # 300 000 cells, and 63.3 °C with 1.93 W on 150 000 cells when the solver started
        # differently: the air above it settles in one of two patterns.)
        # (With the coefficient of the face, which is low because the
        # air has been warmed on its way, the water read 73.6 °C with 1.05 W, and 65.1 °C with
        # the cup filled to the rim; with the exchange through the opening as the only limit,
        # 57.1 °C.)
        result = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=1.5,
                       conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 0.0, "evaporation": True})])
        bath = result["liquids"][0]
        self.assertAlmostEqual(bath["t_liquid"], EXPECTED["fem_cup_bath"], delta=1.0)
        self.assertAlmostEqual(bath["t_liquid"], 61.7, delta=2.0)
        self.assertAlmostEqual(bath["evaporation"], 2.07, delta=0.25)
        # the surface gives heat to the air that takes its vapour (Airflow: 0.03 … 0.07 W)
        self.assertGreater(bath["convection"], 0.03)
        self.assertLess(bath["convection"], 0.1 * bath["evaporation"])
        self.assertAlmostEqual(bath["heat"], bath["convection"] + bath["evaporation"] + bath["radiation"],
                               delta=0.01)
        self.assertTrue(any(f"includes evaporation {bath['evaporation']:.4g} W" in line
                            for line in result["summary"]))
        # the message of the space gives the heat of its dry faces and the evaporation apart
        note = [message for message in result["messages"] if message.startswith("Space open at the top")]
        self.assertEqual(len(note), 1)
        self.assertIn(f"gives off {bath['evaporation']:.3g} W by evaporation", note[0])
        share = float(note[0].split("by evaporation, ")[1].split("%")[0])
        self.assertGreater(share, 60.0)
        self.assertLess(share, 82.0)
        self.assertLess(float(note[0].split("faces give off ")[1].split(" W")[0]), 0.2)
        self.assertLess(abs(result["balance_error"]), 0.001)
        # filled to the rim it is a free surface: Airflow 56.4 °C with 2.44 W (60 000 cells),
        # 57.0 °C with 2.42 W (150 000)
        full = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=1.5,
                     conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 20.0, "evaporation": True})])
        self.assertAlmostEqual(full["liquids"][0]["t_liquid"], 57.3, delta=1.0)
        self.assertAlmostEqual(full["liquids"][0]["evaporation"], 2.38, delta=0.15)
        self.assertFalse(any(message.startswith("Space open at the top") for message in full["messages"]))
        self.assertEqual([far_off(result), far_off(full)], ["", ""])
        # without evaporation it is nearly the empty cup
        dry = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=1.5,
                    conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 0.0, "evaporation": False})])
        self.assertAlmostEqual(hottest(dry), EXPECTED["fem_cup"], delta=2.0)
        self.assertGreater(hottest(dry), hottest(result) + 15.0)

    def test_bath_in_a_wide_cup(self):
        # the rim holds the vapour of a wide surface back far less than that of a narrow one:
        # water 30 mm below the rim of an aluminium cup of 80 mm (74 mm inside) with 14 W.
        # Airflow (60 000 cells): 52.2 °C with 8.15 W of evaporation and 0.57 W from the
        # surface to the air; filled to the rim 53.5 °C with 8.24 W. (With the exchange through
        # the opening as the only limit and the surface held back like the dry faces: 56.1 °C,
        # and 0.08 W from the surface to the air.)
        def run(level, blocks=cup(80, 80, 40, 3, 14.0)):
            result = solve(blocks, "thermal", cell_mm=2.0, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": level, "evaporation": True})])
            self.assertLess(abs(result["balance_error"]), 0.001)
            return result, result["liquids"][0]

        def share(result):
            note = [message for message in result["messages"] if message.startswith("Space open at the top")]
            self.assertEqual(len(note), 1)
            return float(note[0].split("by evaporation, ")[1].split("%")[0])

        low, bath = run(-10.0)
        self.assertAlmostEqual(bath["t_liquid"], 52.8, delta=2.5)
        self.assertAlmostEqual(bath["evaporation"], 7.96, delta=0.4)
        self.assertGreater(bath["convection"], 0.3)
        # nearly a free surface: named for its dry faces, with the share of the vapour (97 %;
        # the cup of 40 mm with the water 10 mm below its rim 56 %)
        self.assertGreater(share(low), 94.0)
        narrow, _small = run(10.0, cup(40, 40, 40, 3, 5.0))
        self.assertLess(share(narrow), 70.0)
        _full, free = run(20.0)
        self.assertAlmostEqual(free["t_liquid"], 54.1, delta=1.0)
        self.assertAlmostEqual(free["evaporation"], 8.12, delta=0.3)
        self.assertLess(abs(bath["t_liquid"] - free["t_liquid"]), 1.5)

    def test_bath_under_a_lid(self):
        # the same cup with the water 10 mm below its rim, under a plastic lid with a hole: the
        # vapour leaves with what the hole exchanges, and part of it condenses on the lid, which
        # is colder than the water, and hands it its heat of evaporation. From the open cup to
        # the closed one: 62.1 °C (2.10 W of evaporation), a hole of 20 mm 63.1 °C (1.77 W),
        # of 10 mm 72.4 °C (1.06 W, of which 0.25 W condense), closed 79.7 °C (0.45 W, all of
        # which condense). The Airflow solver with 60 000 cells: 62.8 °C, 61.7 °C (1.93 W, of
        # which 0.13 W condense), 71.5 °C (1.18 W, 0.34 W), 79.7 °C (0.47 W): a lid with a hole
        # of 20 mm holds back little more than the rim does. (The air under a lid with a hole
        # counted as free air because of the liquid in it: 1.7 W left through the hole of
        # 10 mm. And nothing evaporated under a closed lid: 81.2 °C, Airflow 81.5 °C.)
        def lid(hole):
            if not hole:
                return [((40, 40, 3), (0, 0, 21.5), 0.0, "ABS")]
            side = (40 - hole) / 2.0
            return [((40, side, 3), (0, sign * (hole + side) / 2.0, 21.5), 0.0, "ABS") for sign in (-1, 1)] + \
                [((side, hole, 3), (sign * (hole + side) / 2.0, 0, 21.5), 0.0, "ABS") for sign in (-1, 1)]

        def run(extra):
            result = solve(cup(40, 40, 40, 3, 5.0) + extra, "thermal", cell_mm=1.5,
                           conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True})])
            self.assertLess(abs(result["balance_error"]), 0.001)
            return result, result["liquids"][0]

        (_open, free), (wide, large), (narrow, small), (_closed, none) = (
            run(extra) for extra in ([], lid(20.0), lid(10.0), lid(0.0)))
        self.assertAlmostEqual(free["evaporation"], 1.95, delta=0.2)
        self.assertAlmostEqual(large["evaporation"], 1.76, delta=0.3)
        self.assertAlmostEqual(small["evaporation"], 1.05, delta=0.2)
        self.assertAlmostEqual(small["condensed"], 0.28, delta=0.1)
        self.assertEqual(free["condensed"], 0.0)
        self.assertLess(large["condensed"], 0.15)
        self.assertAlmostEqual(free["t_liquid"], 63.3, delta=1.5)
        self.assertAlmostEqual(large["t_liquid"], 63.1, delta=1.5)
        self.assertAlmostEqual(small["t_liquid"], 72.6, delta=1.5)
        self.assertLess(large["t_liquid"] + 6.0, small["t_liquid"])
        self.assertLess(small["t_liquid"] + 5.0, none["t_liquid"])
        # under the closed lid no vapour leaves: all that evaporates condenses on the lid,
        # which so takes 0.45 W more from the water than the still air hands it
        self.assertAlmostEqual(none["t_liquid"], 79.8, delta=1.0)
        self.assertAlmostEqual(none["evaporation"], 0.43, delta=0.08)
        # (the next three hold by the bookkeeping: they guard the entries, not the physics)
        self.assertAlmostEqual(none["condensed"], none["evaporation"], delta=1e-9)
        self.assertEqual([entry["name"] for entry in _closed["condensation"]], ["B5"])
        self.assertAlmostEqual(_closed["condensation"][0]["heat"], none["condensed"], delta=1e-9)
        self.assertTrue(any(line.startswith("Condensation: ") and "'B5'" in line for line in _closed["summary"]))
        self.assertTrue(any(f"closed container (no open surface), evaporation {none['evaporation']:.4g} W "
                            f"(of which {none['condensed']:.4g} W condense on the parts around the air above it: 'B5'"
                            in line for line in _closed["summary"]))
        # … and the lid, which nothing else heats but the still air and the rim, is warmer by it
        lid_mean = [body["mean"] for body in _closed["bodies"] if body["name"] == "B5"][0]
        self.assertAlmostEqual(lid_mean, 72.6, delta=1.5)
        # the message gives what is left of a free surface's evaporation, lid and hole together
        for result, bath, least, most in ((wide, large, 35.0, 60.0), (narrow, small, 8.0, 20.0)):
            note = [message for message in result["messages"] if message.startswith("Space open at the top")]
            self.assertEqual(len(note), 1)
            # (the vapour that leaves; what condenses on the lid comes on top of it)
            self.assertIn(f"gives off {bath['evaporation'] - bath['condensed']:.3g} W by evaporation", note[0])
            share = float(note[0].split("by evaporation, ")[1].split("%")[0])
            self.assertGreater(share, least)
            self.assertLess(share, most)
        self.assertIn(f"{small['condensed']:.3g} W more condense on the parts in it", note[0])
        self.assertEqual([far_off(run) for run in (_open, wide, narrow, _closed)], [""] * 4)
        # a plate 3 mm above the cup filled to the rim: the vapour leaves through the air of
        # the gap, mostly by diffusion, and more than a third of it condenses on the plate.
        # Airflow: 70.1 °C with 1.66 W, of which 0.61 W condense. (Without the condensation
        # 71.5 °C with 1.25 W.) Under a plate of aluminium, which
        # stays colder, 67.0 °C with 2.00 W, of which 1.15 W condense (Airflow 66.8 °C, 2.02 W,
        # 1.13 W).
        def plate(material):
            result = solve(cup(40, 40, 40, 3, 5.0) + [((60, 60, 3), (0, 0, 24.5), 0.0, material)], "thermal",
                           cell_mm=1.5, conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 20.0,
                                                                      "evaporation": True})])
            self.assertLess(abs(result["balance_error"]), 0.001)
            return result, result["liquids"][0]

        covered, bath = plate("ABS")
        self.assertAlmostEqual(bath["evaporation"], 1.59, delta=0.2)
        self.assertAlmostEqual(bath["condensed"], 0.61, delta=0.12)
        self.assertAlmostEqual(bath["t_liquid"], 70.9, delta=1.5)
        self.assertTrue(any(message.startswith("Air gap of 3 mm between 'C0 (Water)' and 'B5'")
                            for message in covered["messages"]))
        self.assertTrue(any(f"{bath['evaporation']:.4g} W by evaporation (of which {bath['condensed']:.4g} W "
                            "condense on the parts around the air above it: 'B5'" in line
                            for line in covered["summary"]))
        self.assertTrue(any(line.startswith("Heat balance") and ": the vapour that leaves)" in line
                            for line in covered["summary"]))
        self.assertEqual(far_off(covered), "")
        _metal, cold = plate("Aluminium")
        self.assertAlmostEqual(cold["condensed"], 1.12, delta=0.2)
        self.assertAlmostEqual(cold["t_liquid"], 67.7, delta=1.5)
        self.assertLess(cold["t_liquid"] + 1.5, bath["t_liquid"])
        # a plate 30 or 60 mm above the rim of the cup with the water 10 mm below it is no lid:
        # nothing condenses on it (Airflow: none on either, the plate at 33.1 and 30.9 °C).
        # (Any part above a space open at the top counted, at any height: 0.24 and 0.20 W on
        # these plates, 42 and 38 °C.) 15 mm above the rim it takes 0.27 W (Airflow 0.21 W).
        def above(gap):
            result = solve(cup(40, 40, 40, 3, 5.0) + [((60, 60, 3), (0, 0, 21.5 + gap), 0.0, "ABS")], "thermal",
                           cell_mm=2.0, conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0,
                                                                      "evaporation": True})])
            return result, max(body["max"] for body in result["bodies"] if body["name"] == "B5")

        for gap, warmest in ((30.0, 36.0), (60.0, 33.0)):
            far, plate_max = above(gap)
            self.assertEqual(far["liquids"][0]["condensed"], 0.0)
            self.assertEqual(far["condensation"], [])
            self.assertLess(plate_max, warmest)
        near, plate_max = above(15.0)
        self.assertAlmostEqual(near["liquids"][0]["condensed"], 0.26, delta=0.06)
        self.assertGreater(plate_max, 40.0)
        self.assertEqual(far_off(near), "")

    def test_baths_under_lids(self):
        # two cups in one closed plastic housing, mirror images of each other, 3 W each and one
        # bath condition per cup: their vapour fills the same air and condenses on the walls
        # of the housing, and both read the same, 59.9 °C. (The air went to the first liquid
        # alone: 65 °C with all the condensation for that one, 87 °C and none for the other,
        # whichever came first in the list.)
        def shifted(blocks, dx):
            return [(size, (at[0] + dx, at[1], at[2]), power, material) for size, at, power, material in blocks]

        def bath(*faces, **more):
            return ("bath", faces, dict({"fill_auto": False, "fill_z": 10.0, "evaporation": True}, **more))

        shell = [((144, 64, 2), (0, 0, -31), 0.0, "ABS"), ((144, 64, 2), (0, 0, 41), 0.0, "ABS"),
                 ((2, 64, 70), (-71, 0, 5), 0.0, "ABS"), ((2, 64, 70), (71, 0, 5), 0.0, "ABS"),
                 ((140, 2, 70), (0, -31, 5), 0.0, "ABS"), ((140, 2, 70), (0, 31, 5), 0.0, "ABS")]
        blocks = shifted(cup(40, 40, 40, 3, 3.0), -30.0) + shifted(cup(40, 40, 40, 3, 3.0), 30.0) + shell
        for order in (((0, TOP), (5, TOP)), ((5, TOP), (0, TOP))):
            result = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath(face) for face in order])
            self.assertLess(abs(result["balance_error"]), 0.001)
            self.assertFalse(any("did not fully settle" in message for message in result["messages"]))
            first, second = result["liquids"]
            self.assertAlmostEqual(first["t_liquid"], second["t_liquid"], delta=0.1)
            self.assertAlmostEqual(first["t_liquid"], 60.7, delta=2.0)
            self.assertAlmostEqual(first["condensed"], second["condensed"], delta=0.02 * first["condensed"])
            self.assertAlmostEqual(first["condensed"], 1.83, delta=0.3)
            self.assertAlmostEqual(sum(entry["heat"] for entry in result["condensation"]),
                                   first["condensed"] + second["condensed"], delta=0.01)
            # (two liquids in the same air: the cooler of two reads up to 8 K too warm)
            self.assertIn("of the liquids 'C0', 'C1', which share the air above them, the cooler one can read "
                          "up to about 8 K too warm", far_off(result))
        # with a lid with a hole of 12 mm on the left cup and a plate 12 mm above that lid, the
        # warning lists both shapes. (The 10 K for a surface below two parts were found with
        # 5 W, 65 K above the room: 8 K here)
        capped = solve(blocks + [((40, 14, 2), (-30, sign * 13, 21), 0.0, "ABS") for sign in (-1, 1)] +
                       [((14, 12, 2), (-30 + sign * 13, 0, 21), 0.0, "ABS") for sign in (-1, 1)] +
                       [((40, 40, 2), (-30, 0, 35), 0.0, "ABS")], "thermal", cell_mm=2.0,
                       conditions=[bath((0, TOP)), bath((5, TOP))])
        note = far_off(capped)
        self.assertTrue(note.startswith("⚠ Shapes for which Conduction is known to read far from the Airflow "
                                        "solver: "), note)
        self.assertIn("Liquid bath 'C0', below a part with an opening and a second part above that opening, can "
                      "read up to about 7 K too warm", note)
        self.assertIn("of the liquids 'C0', 'C1', which share the air above them", note)
        # one bath condition over two cups under a lid each, 5 W in the left one and none in
        # the right one: the vapour of each stays under its own lid. The heated cup reads
        # 80 °C with 0.49 W on its lid, the other stays at the 25 °C of the room, as with one
        # condition per cup. (One level of vapour for the whole condition put 1.1 W on the lid
        # and walls of the cold cup: 32.7 °C there, 76.6 °C in the heated one.)
        def lid(dx):
            return [((40, 40, 3), (dx, 0, 21.5), 0.0, "ABS")]

        blocks = shifted(cup(40, 40, 40, 3, 5.0), -40.0) + shifted(cup(40, 40, 40, 3, 0.0), 40.0) + lid(-40.0) + lid(40.0)
        one = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath((0, TOP), (5, TOP))])
        each = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath((0, TOP)), bath((5, TOP))])
        self.assertLess(abs(one["balance_error"]), 0.001)
        self.assertEqual([entry["name"] for entry in one["condensation"]], ["B10"])
        self.assertAlmostEqual(one["condensation"][0]["heat"], each["condensation"][0]["heat"], delta=0.02)
        self.assertAlmostEqual(one["condensation"][0]["heat"], 0.45, delta=0.08)
        means = {body["name"]: body["mean"] for body in one["bodies"]}
        self.assertAlmostEqual(means["B0"], each["liquids"][0]["t_liquid"], delta=0.5)
        self.assertAlmostEqual(means["B0"], 80.1, delta=1.5)
        self.assertAlmostEqual(means["B5"], 25.1, delta=0.3)
        self.assertEqual([far_off(one), far_off(each)], ["", ""])          # (each has its own air)
        # a closed cup whose lid is heated more than its water: the lid takes no vapour, and
        # the run settles as fast as without the estimate. (At the uniform start, rounding
        # made every face take vapour in some runs: 58 iterations for 12.)
        blocks = cup(40, 40, 40, 3, 1.0) + [((40, 40, 3), (0, 0, 21.5), 6.0, "ABS")]
        warm = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath(TOP)])
        self.assertLess(warm["iterations"], 25)
        self.assertNotIn("B5", [entry["name"] for entry in warm["condensation"]])
        self.assertLess(warm["liquids"][0]["condensed"], 0.05)

    def test_baths_of_unequal_cups_in_a_housing(self):
        def shifted(blocks, dx):
            return [(size, (at[0] + dx, at[1], at[2]), power, material) for size, at, power, material in blocks]

        def bath(*faces, **more):
            return ("bath", faces, dict({"fill_auto": False, "fill_z": 10.0, "evaporation": True}, **more))

        def housing(length):
            return [((length, 64, 2), (0, 0, -31), 0.0, "ABS"), ((length, 64, 2), (0, 0, 41), 0.0, "ABS"),
                    ((2, 64, 70), (1 - length / 2, 0, 5), 0.0, "ABS"), ((2, 64, 70), (length / 2 - 1, 0, 5), 0.0, "ABS"),
                    ((length - 4, 2, 70), (0, -31, 5), 0.0, "ABS"), ((length - 4, 2, 70), (0, 31, 5), 0.0, "ABS")]

        # a cup with 5 W and an unheated one in one closed plastic housing: the cold water
        # gives off next to nothing, so the warm water reads the same with and without the
        # evaporation of the cold one, 65.1 °C (66.2 °C while the flow that the evaporation
        # drives was not counted). (One film from the mean of both surfaces: the cold water
        # weakened it, 68.1 °C. The Airflow solver, for cups with 8 and 1 W in an
        # aluminium housing held at 25 °C: 71.68 °C with and 71.73 °C without the evaporation
        # of the cool one.)
        blocks = shifted(cup(40, 40, 40, 3, 5.0), -30.0) + shifted(cup(40, 40, 40, 3, 0.0), 30.0) + housing(144)
        both = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath((0, TOP)), bath((5, TOP))])
        alone = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath((0, TOP)), bath((5, TOP), evaporation=False)])
        self.assertAlmostEqual(both["liquids"][0]["t_liquid"], alone["liquids"][0]["t_liquid"], delta=0.3)
        self.assertAlmostEqual(both["liquids"][0]["t_liquid"], 65.1, delta=1.5)
        self.assertLess(both["liquids"][1]["condensed"], 0.05)
        self.assertLess(abs(both["balance_error"]), 0.001)
        # the same with the cold water 20 mm lower: 65.1 °C both ways. (The film of every
        # surface took the mean height of the air above all surfaces of the space: 67.2 °C
        # with the evaporation of the cold water, which gives off 0.01 W.)
        low, low_alone = (solve(blocks, "thermal", cell_mm=2.0, conditions=[
            bath((0, TOP)), bath((5, TOP), fill_z=-10.0, evaporation=on)]) for on in (True, False))
        self.assertAlmostEqual(low["liquids"][0]["t_liquid"], low_alone["liquids"][0]["t_liquid"], delta=0.3)
        self.assertAlmostEqual(low["liquids"][0]["t_liquid"], 65.1, delta=1.5)
        # three cups with 0.5, 3 and 8 W in one housing: the run settles in 24 iterations.
        # (With one film for all surfaces, faces of the housing near the dew point swung
        # between two states: all 60 iterations, and a warning for 0.06 K that did not
        # settle. It settles by the film of every surface; the smaller shares in which the
        # solver takes the condensation when the change stalls are not needed for it.)
        blocks = sum((shifted(cup(40, 40, 40, 3, power), 50.0 * (k - 1)) for k, power in enumerate((0.5, 3.0, 8.0))),
                     []) + housing(184)
        three = solve(blocks, "thermal", cell_mm=2.0, conditions=[bath((5 * k, TOP)) for k in range(3)])
        self.assertLess(three["iterations"], 40)
        self.assertFalse(any("did not fully settle" in message for message in three["messages"]))
        temperatures = [liquid["t_liquid"] for liquid in three["liquids"]]
        self.assertEqual(temperatures, sorted(temperatures))
        self.assertAlmostEqual(sum(liquid["condensed"] for liquid in three["liquids"]),
                               sum(entry["heat"] for entry in three["condensation"]), delta=0.01)
        # an open cup with the water below its rim beside a closed empty box: the box changes
        # nothing for the cup. (The extent of the liquid overwrote the temperatures of the
        # enclosed air: the run stopped with an error, for any enclosed air in the model.)
        box = shifted(cup(40, 40, 40, 3, 0.0), 100.0) + [((40, 40, 3), (100.0, 0, 21.5), 0.0, "ABS")]
        beside = solve(cup(40, 40, 40, 3, 5.0) + box, "thermal", cell_mm=2.0, conditions=[bath(TOP)])
        free = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=2.0, conditions=[bath(TOP)])
        self.assertAlmostEqual(beside["liquids"][0]["t_liquid"], free["liquids"][0]["t_liquid"], delta=0.3)
        # a closed cup with next to no power under a lid of four plates: 1 mW condenses, too
        # little on each plate to name it, and the line of the liquid lists no parts
        quarters = [((20, 20, 3), (sx * 10, sy * 10, 21.5), 0.0, "ABS") for sx in (-1, 1) for sy in (-1, 1)]
        faint = solve(cup(40, 40, 40, 3, 0.02) + quarters, "thermal", cell_mm=2.0, conditions=[bath(TOP)])
        line = next(text for text in faint["summary"] if text.startswith("Liquid bath"))
        self.assertIn("condense on the parts around the air above it)", line)
        self.assertNotIn(": )", line)

    def test_cold_bath_beside_a_warm_one_under_a_lid(self):
        # a plastic container with a low partition: water on a floor plate with 5 W on one
        # side, water on an unheated plate on the other, 10 mm lower. Under a lid with a slot
        # of 10 mm, and under a plate 3 mm above the rim, the air of the container holds more
        # vapour than the cold water can give off, so the warm water reads the same whether
        # the cold one is set to evaporate or not: 63.0 and 64.5 °C. (What leaves through the
        # opening was estimated from the free evaporation of both: the cold water was
        # credited with 0.14 W under the slot and the warm one read 65.0 for 63.8 °C. And the
        # plate above the cold water took vapour only while that one evaporated as well:
        # 65.2 for 66.2 °C.)
        def container(top):
            return [((38.5, 34, 3), (-20.75, 0, -18.5), 5.0, "Aluminium"), ((38.5, 34, 3), (20.75, 0, -18.5), 0.0, "Aluminium"),
                    ((3, 34, 25), (0, 0, -7.5), 0.0, "ABS"),
                    ((3, 34, 40), (-41.5, 0, 0), 0.0, "ABS"), ((3, 34, 40), (41.5, 0, 0), 0.0, "ABS"),
                    ((86, 3, 40), (0, -18.5, 0), 0.0, "ABS"), ((86, 3, 40), (0, 18.5, 0), 0.0, "ABS")] + top

        # With a slot of 30 mm the air of the container is drier and the cold water gives off
        # 0.08 W: the warm one reads 58.9 against 59.1 °C (Airflow solver, 20 000 cells: 58.2
        # against 58.7 °C). (The extent of both liquids counted in full for what the rim holds
        # back, also of one that gives next to nothing: 59.1 °C.)
        tops = {"slot": ([((38, 40, 3), (-24, 0, 21.5), 0.0, "ABS"), ((38, 40, 3), (24, 0, 21.5), 0.0, "ABS")], 63.7, 0.01),
                "cover": ([((100, 60, 3), (0, 0, 24.5), 0.0, "ABS")], 65.2, 0.01),
                "wide": ([((28, 40, 3), (-29, 0, 21.5), 0.0, "ABS"), ((28, 40, 3), (29, 0, 21.5), 0.0, "ABS")], 59.7, 0.15)}
        for name, (top, expected, gives) in tops.items():
            found = [solve(container(top), "thermal", cell_mm=2.0, conditions=[
                ("bath", ((0, TOP),), {"fill_auto": False, "fill_z": 0.0, "evaporation": True}),
                ("bath", ((1, TOP),), {"fill_auto": False, "fill_z": -10.0, "evaporation": on})]) for on in (True, False)]
            warm = [result["liquids"][0]["t_liquid"] for result in found]
            self.assertAlmostEqual(warm[0], warm[1], delta=0.3, msg=name)
            self.assertAlmostEqual(warm[0], expected, delta=1.5, msg=name)
            self.assertLess(found[0]["liquids"][1]["evaporation"], gives, name)
            self.assertLess(abs(found[0]["balance_error"]), 0.001, name)

    def test_warm_baths_in_an_open_container(self):
        # the container with a partition 5 mm below its rim, without a lid, the water 10 mm
        # below the rim on both sides. With 5 W on each side the two liquids give off the same,
        # and the rim holds back what it holds back for one surface of their size together:
        # 56.7 and 57.2 °C, and 57.2 °C as one bath condition on both plates (Airflow solver,
        # 20 000 cells: 58.1 °C). (By the extent of each liquid alone: 61.1 and 61.8 °C.)
        def container(second):
            return [((38.5, 34, 3), (-20.75, 0, -18.5), 5.0, "Aluminium"), ((38.5, 34, 3), (20.75, 0, -18.5), second, "Aluminium"),
                    ((3, 34, 35), (0, 0, -2.5), 0.0, "ABS"),
                    ((3, 34, 40), (-41.5, 0, 0), 0.0, "ABS"), ((3, 34, 40), (41.5, 0, 0), 0.0, "ABS"),
                    ((86, 3, 40), (0, -18.5, 0), 0.0, "ABS"), ((86, 3, 40), (0, 18.5, 0), 0.0, "ABS")]

        def bath(faces, on=True):
            return ("bath", tuple((block, TOP) for block in faces), {"fill_auto": False, "fill_z": 10.0, "evaporation": on})

        two = solve(container(5.0), "thermal", cell_mm=2.0, conditions=[bath((0,)), bath((1,))])
        one = solve(container(5.0), "thermal", cell_mm=2.0, conditions=[bath((0, 1))])
        self.assertAlmostEqual(one["liquids"][0]["t_liquid"], 57.8, delta=1.5)
        for liquid in two["liquids"]:
            self.assertAlmostEqual(liquid["t_liquid"], one["liquids"][0]["t_liquid"], delta=1.0)
        # beside an unheated liquid, which gives off a quarter as much, most of what the rim
        # holds back for the warm one stays: 53.0 °C, and 55.0 °C with the unheated one not
        # set to evaporate (Airflow: 53.7 and 54.2 °C). (With the extent of both in full:
        # 51.9 °C.)
        beside, alone = (solve(container(0.0), "thermal", cell_mm=2.0, conditions=[bath((0,)), bath((1,), on)])
                         for on in (True, False))
        self.assertAlmostEqual(beside["liquids"][0]["t_liquid"], 53.5, delta=1.2)
        self.assertAlmostEqual(alone["liquids"][0]["t_liquid"], 54.1, delta=2.0)
        self.assertLess(alone["liquids"][0]["t_liquid"] - beside["liquids"][0]["t_liquid"], 2.5)
        for result in (two, one, beside, alone):
            self.assertLess(abs(result["balance_error"]), 0.001)
        # three liquids in compartments of 60, 16 and 60 mm with 5 W, about 2.5 W and none:
        # the first and the second give off about the same per area. The result changes
        # smoothly with the power of the second: 50.48 and 50.53 °C with 2.50 and 2.55 W, and
        # it settles between them. (With the extent of the liquid that gives off the most per
        # area alone, the first one read 50.79 and 51.85 °C, and between the two powers the
        # run switched from one to the other in every iteration and did not settle.)
        def unequal(power):
            walls = [((3, 34, 35), (x, 0, -2.5), 0.0, "ABS") for x in (-9.5, 9.5)] + \
                [((3, 34, 40), (x, 0, 0), 0.0, "ABS") for x in (-72.5, 72.5)] + \
                [((148, 3, 40), (0, y, 0), 0.0, "ABS") for y in (-18.5, 18.5)]
            plates = [((width, 34, 3), (x, 0, -18.5), watts, "Aluminium")
                      for width, x, watts in ((60, -41.0, 5.0), (16, 0.0, power), (60, 41.0, 0.0))]
            return solve(plates + walls, "thermal", cell_mm=2.0, conditions=[bath((0,)), bath((1,)), bath((2,))])

        low, between, high = (unequal(power) for power in (2.50, 2.52, 2.55))
        first = [result["liquids"][0]["t_liquid"] for result in (low, between, high)]
        self.assertEqual(first, sorted(first))
        self.assertLess(first[2] - first[0], 0.3)
        for result in (low, between, high):
            self.assertFalse(any("did not fully settle" in message for message in result["messages"]))
            self.assertLess(abs(result["balance_error"]), 0.001)

    def test_plate_above_a_bath_in_a_housing(self):
        # a cup with 5 W in a closed plastic housing, the water 2 mm below its rim, and a
        # plastic plate of the size of the cup lying above it, held by nothing: the vapour has
        # to leave the layer of air below the plate past the rim of the cup. Airflow solver
        # (60 000 cells): 69.8 °C without the plate, 85.3 °C with it 2 mm above the rim,
        # 80.3 °C with it 4 mm above and 69.7 °C 14 mm above; here 66.3, 84.4, 78.2 and
        # 66.4 °C. (While the flow that the evaporation drives was not counted: 71.2, 87.9,
        # 82.3 and 71.2 °C, with 200 000 cells 70.5 and 87.4 °C for the first two, and here
        # 67.5, 87.4, 80.6 and 67.7 °C.) (The layer below the plate counted as the way of the
        # vapour into all the air of the housing: 61.9 °C with the plate 2 mm above the rim,
        # cooler than without it.)
        housing = [((84, 64, 2), (0, 0, -31), 0.0, "ABS"), ((84, 64, 2), (0, 0, 41), 0.0, "ABS"),
                   ((2, 64, 70), (-41, 0, 5), 0.0, "ABS"), ((2, 64, 70), (41, 0, 5), 0.0, "ABS"),
                   ((80, 2, 70), (0, -31, 5), 0.0, "ABS"), ((80, 2, 70), (0, 31, 5), 0.0, "ABS")]

        def run(parts, level=18.0, around=housing):
            return solve(cup(40, 40, 40, 3, 5.0) + around + parts, "thermal", cell_mm=2.0, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": level, "evaporation": True})])

        def plate(underside):
            return [((40, 40, 2), (0, 0, underside + 1.0), 0.0, "ABS")]

        bare, close, near, far = run([]), run(plate(22.0)), run(plate(24.0)), run(plate(34.0))
        self.assertAlmostEqual(bare["liquids"][0]["t_liquid"], 66.3, delta=1.5)
        self.assertAlmostEqual(close["liquids"][0]["t_liquid"], 85.3, delta=4.0)
        self.assertAlmostEqual(near["liquids"][0]["t_liquid"], 80.3, delta=4.0)
        self.assertLess(close["liquids"][0]["evaporation"], 0.7 * bare["liquids"][0]["evaporation"])
        self.assertTrue(any("a part lies 4 mm above its surface" in message for message in close["messages"]))
        self.assertFalse(any("above its surface" in message for message in bare["messages"]))
        # a part far above the surface, and slats of 4 mm, 4 mm apart, 8 mm above the rim, hold
        # nothing back: here 66.4 and 66.5 °C against 66.3 °C without a part; Airflow solver
        # 69.7 °C for the plate and 68.6 °C for the slats against 69.8 °C (the slats, while the
        # flow that the evaporation drives was not counted: 69.9 against 71.2 °C). (The layer
        # had no upper limit at what the free surface gives off, and the air between the slats
        # counted as that of the housing: 67.2 and 62.4 °C, and 61.4 °C under a plate 30 mm
        # above the rim in a higher housing.)
        slats = run([((60, 4, 2), (0, y, 29.0), 0.0, "ABS") for y in (-16, -8, 0, 8, 16)])
        # (nor does a plate of 30 mm, a little smaller than the surface, 14 mm above the rim:
        # the limit for the holes of a lid, below, once counted the strip of the surface
        # beside the plate as a hole and read 71.7 °C)
        narrower = run([((30, 30, 2), (0, 0, 35.0), 0.0, "ABS")])
        for result in (far, slats, narrower):
            self.assertAlmostEqual(result["liquids"][0]["t_liquid"], bare["liquids"][0]["t_liquid"], delta=1.0)
        # (a housing 40 mm higher, the plate 30 mm above the rim: 67.4 against 67.4 °C; Airflow
        # 67.0 against 66.9 °C, and 68.2 against 68.0 °C while the flow that the evaporation
        # drives was not counted)
        tall = [((84, 64, 2), (0, 0, -31), 0.0, "ABS"), ((84, 64, 2), (0, 0, 81), 0.0, "ABS"),
                ((2, 64, 110), (-41, 0, 25), 0.0, "ABS"), ((2, 64, 110), (41, 0, 25), 0.0, "ABS"),
                ((80, 2, 110), (0, -31, 25), 0.0, "ABS"), ((80, 2, 110), (0, 31, 25), 0.0, "ABS")]
        self.assertAlmostEqual(run(plate(50.0), around=tall)["liquids"][0]["t_liquid"],
                               run([], around=tall)["liquids"][0]["t_liquid"], delta=1.0)
        # a lid with a hole of 12 mm lying on the rim: the layer below it opens only to the
        # air above the part of the surface below the hole, which holds the vapour of that
        # surface. Airflow solver (60 000 cells) 82.0 °C, with the water up to a face of its
        # cells, 3.4 mm below the lid; here 83.0 °C with the water 2 mm below the lid. (While
        # the flow that the evaporation drives was not counted: 84.2 °C, and here 85.7 °C,
        # 82.9 °C with the water 4 mm below the lid; with that air taken to be as dry as the
        # air of the housing 81.4 °C, and 79.7 °C with cells of 1 mm.)
        def lid(holes):
            """A plate on the rim with square holes (centre x, centre y, side), as blocks."""
            edges = [sorted({-20.0, 20.0} | {c[axis] + sign * c[2] / 2 for c in holes for sign in (-1, 1)}) for axis in (0, 1)]
            return [((x1 - x0, y1 - y0, 2), ((x0 + x1) / 2, (y0 + y1) / 2, 21), 0.0, "ABS")
                    for x0, x1 in zip(edges[0], edges[0][1:]) for y0, y1 in zip(edges[1], edges[1][1:])
                    if not any(abs((x0 + x1) / 2 - cx) < side / 2 and abs((y0 + y1) / 2 - cy) < side / 2
                               for cx, cy, side in holes)]

        holed = run(lid([(0, 0, 12)]))
        self.assertAlmostEqual(holed["liquids"][0]["t_liquid"], 82.0, delta=2.0)
        # … and with the water 10 mm below the lid. Through its holes a lid passes no more
        # than three times what a free surface of their size gives off, whatever their number:
        # 76.6 °C with one hole of 12 mm and with nine holes of 4 mm (Airflow, 60 000 cells:
        # 78.2 and 78.3 °C, and 68.5 °C without the lid). (While the flow that the evaporation
        # drives was not counted: 78.6 °C for both, Airflow 79.9 and 81.3 °C, and 69.2 °C
        # without the lid. The sides of the layer below the holes grow with their number:
        # 75.3 °C with one hole, and 69.2 °C with nine, as without the lid.)
        deep = run(lid([(0, 0, 12)]), 10.0)
        sieve = run(lid([(x, y, 4) for x in (-10, 0, 10) for y in (-10, 0, 10)]), 10.0)
        self.assertAlmostEqual(deep["liquids"][0]["t_liquid"], 78.2, delta=3.0)
        self.assertAlmostEqual(sieve["liquids"][0]["t_liquid"], 78.3, delta=4.0)
        self.assertAlmostEqual(sieve["liquids"][0]["t_liquid"], deep["liquids"][0]["t_liquid"], delta=1.5)
        # (nor does a notch of 6 x 4 mm at the edge of the lid with nine holes change much:
        # 76.1 °C, 0.5 K cooler; in the Airflow solver 0 to 1.0 K cooler. Measured by the air
        # at the level of the lid, the notch joined the holes to all the air around the lid,
        # and the lid read 69.1 °C, as no lid.)
        notched = run(lid([(x, y, 4) for x in (-10, 0, 10) for y in (-10, 0, 10)] + [(16, 0, 4), (18, 0, 4)]), 10.0)
        self.assertLess(notched["liquids"][0]["t_liquid"], sieve["liquids"][0]["t_liquid"] + 0.1)
        self.assertAlmostEqual(notched["liquids"][0]["t_liquid"], sieve["liquids"][0]["t_liquid"], delta=2.0)
        for result in (bare, close, near, far, slats, narrower, holed, deep, sieve, notched):
            self.assertLess(abs(result["balance_error"]), 0.001)
            self.assertAlmostEqual(result["liquids"][0]["condensed"], result["liquids"][0]["evaporation"], delta=1e-6)
            self.assertEqual(far_off(result), "")
        # a plate 12 mm above the lid with the hole of 12 mm: all of the surface counts as
        # below a part, and the water reads 87.6 °C, against 76.6 °C without the plate, where
        # Airflow with 20 000 cells finds 79.4 °C, and 78.5 °C without the plate. (While
        # the flow that the evaporation drives was not counted: 90.9 °C, Airflow 81.3 and
        # 80.4 °C.) Not repaired: the warning names the liquid
        capped = run(lid([(0, 0, 12)]) + plate(34.0), 10.0)
        self.assertAlmostEqual(capped["liquids"][0]["t_liquid"], 87.6, delta=1.5)
        self.assertIn("Liquid bath 'C0', below a part with an opening and a second part above that opening, "
                      "can read up to about 8 K too warm", far_off(capped))

    def test_vapour_between_plates(self):
        # a sealed cell: water on a floor held at 40 °C under a lid held at 30 °C, 6 mm of
        # still air between them and walls that conduct nothing. The vapour diffuses from the
        # water to the lid, where it condenses: 0.217 W of latent heat beside 0.037 W by
        # conduction, by the exact solution in one dimension (with the flow that the
        # evaporation drives, see vapour_cell_exact; 0.209 W without it). The estimate gives
        # 0.226 W (the walls take some as well), the Airflow solver 0.212 W.
        result = vapour_cell("thermal", 40.0, 30.0, 6.0)
        bath = result["liquids"][0]
        _sensible, latent = vapour_cell_exact(bath["t_liquid"], 30.0, 6.0)
        self.assertLess(abs(result["balance_error"]), 0.001)
        self.assertAlmostEqual(bath["evaporation"] / latent, 1.04, delta=0.04)
        # (by the bookkeeping: in a closed space the two are the same sum)
        self.assertAlmostEqual(bath["condensed"], bath["evaporation"], delta=1e-9)
        # … and all of it leaves through the held top of the lid, with what the air conducts
        # (the floor gives more: its outer faces warm the room as well)
        held = {entry["name"]: entry["heat"] for entry in result["conditions"] if entry["kind"] == "fixed"}
        self.assertGreater(held["Cold"], bath["evaporation"] + 0.02)
        self.assertLess(held["Cold"], -held["Warm"])
        self.assertEqual(result["condensation"][0]["name"], "Lid")
        self.assertGreater(result["condensation"][0]["heat"], 0.85 * bath["condensed"])
        # a sealed space knows nothing of the air of the room: with the lid at 5 °C, below
        # the dew point of a room of 25 °C (13.9 °C), the same condenses as in a room of 5 °C.
        # (The vapour counts above that of the room and was cut off there: the lid took the
        # vapour as if it were at 13.9 °C.)
        cold, cool = (vapour_cell("thermal", 20.0, 5.0, 6.0, ambient_c=room)["liquids"][0] for room in (25.0, 5.0))
        self.assertAlmostEqual(cold["evaporation"] / vapour_cell_exact(cold["t_liquid"], 5.0, 6.0)[1], 1.07, delta=0.05)
        self.assertAlmostEqual(cold["evaporation"], cool["evaporation"], delta=0.03 * cool["evaporation"])
        # hot water, floor at 80 °C under a lid at 60 °C: the flow that the evaporation drives
        # carries a fifth of the vapour. 2.67 W at 77.9 °C, 0.987 of the exact solution and
        # 1.28 times the one without that flow (which was not counted: 2.14 W at 78.2 °C)
        hot = vapour_cell("thermal", 80.0, 60.0, 6.0)["liquids"][0]
        self.assertAlmostEqual(hot["evaporation"] / vapour_cell_exact(hot["t_liquid"], 60.0, 6.0)[1], 0.99, delta=0.04)
        self.assertGreater(hot["evaporation"], 1.2 * vapour_cell_exact(hot["t_liquid"], 60.0, 6.0, stefan=False)[1])
        # water with glycol at 70 °C under a lid at 60 °C: the air at its surface holds 0.65 of
        # the vapour of water, which is still more than saturated air at the lid, whatever the
        # room: 0.089 W, for 0.093 W in one dimension at its 69.7 °C (the Airflow solver:
        # 0.078 W at its 69.5 °C, as in one dimension). (Without the flow that the evaporation
        # drives, which was not counted: 0.077 W for 0.082 W.)
        mixed = [vapour_cell("thermal", 70.0, 60.0, 6.0, fluid="Water–glycol 50 %", ambient_c=room)["liquids"][0]
                 for room in (60.0, 25.0)]
        self.assertAlmostEqual(mixed[0]["evaporation"] / vapour_cell_exact(mixed[0]["t_liquid"], 60.0, 6.0, share=0.65)[1],
                               0.955, delta=0.05)
        self.assertAlmostEqual(mixed[1]["evaporation"], mixed[0]["evaporation"], delta=0.05 * mixed[0]["evaporation"])
        # nothing evaporates under a lid that is warmer than the water
        warm = vapour_cell("thermal", 30.0, 40.0, 6.0)
        self.assertEqual(warm["liquids"][0]["evaporation"], 0.0)
        self.assertEqual(warm["condensation"], [])
        self.assertFalse(any(line.startswith("Condensation") for line in warm["summary"]))

    def test_flow_driven_by_evaporation(self):
        # the vapour that leaves a surface takes the air at it along (Stefan flow): through a
        # film of the coefficient h the surface gives h / c_p · L · ln((1 − W_room) /
        # (1 − W_s)) in place of h / c_p · L · (W_s − W_room). An aluminium tray of 40 mm with
        # its floor held at 45, 60 and 72 °C, water to its rim, a fixed coefficient of
        # 8 W/m²K: 1.180, 2.860 and 5.498 W at 44.3, 58.8 and 70.1 °C, 0.998, 0.997 and 0.996
        # of the logarithm and 1.034, 1.071 and 1.130 times the difference. (Without the
        # flow, which was not counted: 1.141, 2.672 and 4.888 W at 44.4, 58.8 and 70.2 °C.)
        room = float(sim._vapour_room(25.0))
        for held, gain in ((45.0, 1.034), (60.0, 1.071), (72.0, 1.130)):
            result = solve(cup(40, 40, 20, 3, 0.0), "thermal", cell_mm=1.5, convection="fixed", h=8.0, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True}),
                ("fixed", (BOTTOM,), {"temperature_c": held})])
            bath = result["liquids"][0]
            film = 8.0 / 1005.0 * sim.EVAPORATION_HEAT * bath["open_area_cm2"] * 1e-4
            surface = saturated_vapour(bath["t_liquid"])
            self.assertLess(abs(result["balance_error"]), 0.001)
            self.assertAlmostEqual(bath["evaporation"] / (film * math.log((1.0 - room) / (1.0 - surface))), 1.0, delta=0.01)
            self.assertAlmostEqual(bath["evaporation"] / (film * (surface - room)), gain, delta=0.01)

    def test_hot_bath_in_a_housing(self):
        # a cup with 10 W in a closed plastic housing, the water 2 mm below its rim: with the
        # flow that the evaporation drives the vapour carries what it has to well below the
        # boiling point. 80.1 °C in 20 iterations, and 96.0 °C in 23 under a plastic plate
        # 2 mm above the rim. (Without that flow, which was not counted: 83.0 °C, and 135.2 °C
        # under the plate, with the warning that boiling is not modelled and 0.05 K that did
        # not settle in 60 iterations. And with the whole tangent of the potential beyond its
        # bound at once, see dew_coefficients, the cup without the plate did not settle:
        # 58 K of change left after 60 iterations.)
        housing = [((84, 64, 2), (0, 0, -31), 0.0, "ABS"), ((84, 64, 2), (0, 0, 41), 0.0, "ABS"),
                   ((2, 64, 70), (-41, 0, 5), 0.0, "ABS"), ((2, 64, 70), (41, 0, 5), 0.0, "ABS"),
                   ((80, 2, 70), (0, -31, 5), 0.0, "ABS"), ((80, 2, 70), (0, 31, 5), 0.0, "ABS")]
        for plate, expected in (([], 80.1), ([((40, 40, 2), (0, 0, 23.0), 0.0, "ABS")], 96.0)):
            result = solve(cup(40, 40, 40, 3, 10.0) + housing + plate, "thermal", cell_mm=2.0, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": 18.0, "evaporation": True})])
            self.assertAlmostEqual(result["liquids"][0]["t_liquid"], expected, delta=1.0)
            self.assertLess(result["iterations"], 45)
            self.assertFalse(any("did not fully settle" in message or "boiling is not modelled" in message
                                 for message in result["messages"]), result["messages"])
            self.assertLess(abs(result["balance_error"]), 0.001)
        # an open cup, full to the rim, with 40 W: 93.2 °C (122.4 °C)
        result = solve(cup(40, 40, 40, 3, 40.0), "thermal", cell_mm=2.0, conditions=[
            ("bath", (TOP,), {"fill_auto": False, "fill_z": 20.0, "evaporation": True})])
        self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 93.2, delta=1.0)
        self.assertLess(abs(result["balance_error"]), 0.001)

    def test_hot_mixture(self):
        # water with 30 % of glycol, 10 mm below the rim of the cup with 25 and 30 W and up to
        # the rim with 40 W: 95.0, 97.0 and 95.7 °C in 7 or 8 iterations (Airflow with 20 000
        # cells: 92.6 °C with 30 W). The potential of the vapour of a mixture goes on with its
        # share of the slope of water beyond the bound. (It ended at −ln(1 − share), and the liquid swung
        # between 74 and 114 °C: 38, 24 and 34 K of change left after 60 iterations, the heat
        # balance off by 54 to 67 %.)
        for power, level, expected in ((25.0, 10.0, 95.0), (30.0, 10.0, 97.0), (40.0, 20.0, 95.7)):
            result = solve(cup(40, 40, 40, 3, power), "thermal", cell_mm=1.5, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": level, "evaporation": True,
                                  "fluid": "Water–glycol 30 %"})])
            self.assertAlmostEqual(result["liquids"][0]["t_liquid"], expected, delta=1.0)
            self.assertLess(result["iterations"], 15)
            self.assertLess(abs(result["balance_error"]), 0.001)
            self.assertFalse(any("did not fully settle" in message for message in result["messages"]))

    def test_hot_mixture_under_a_plate(self):
        # water with 50 % of glycol 10 mm below the rim of the cup with 20 W, a plastic plate
        # 2 mm above the rim: 100.9 °C in 22 iterations. (Beyond the bound along the mixture's
        # own tangent, far flatter than that of water: 114 °C and 2.6 K of change left after
        # 60 iterations, the heat balance off by 5 %.)
        result = solve(cup(40, 40, 40, 3, 20.0) + [((40, 40, 2), (0, 0, 23), 0.0, "ABS")], "thermal",
                       cell_mm=2.0, conditions=[
                           ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True,
                                             "fluid": "Water–glycol 50 %"})])
        self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 100.9, delta=1.5)
        self.assertLess(result["iterations"], 35)
        self.assertLess(abs(result["balance_error"]), 0.001)

    def test_hot_bath_under_a_lid(self):
        # 8 W in the cup under a closed plastic lid, the water 10 mm below it: 104.6 °C with
        # cells of 1.5 mm in 21 iterations, 104.7 °C in 18 with cells of 2 mm. (The faces of
        # the lid swung between far too cold, where they took much vapour, and just too warm
        # to take any: 25 K of change left after 60 iterations with cells of 1.5 mm.)
        bath = ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True})
        lid = [((40, 40, 3), (0, 0, 21.5), 0.0, "ABS")]
        for cell in (1.5, 2.0):
            result = solve(cup(40, 40, 40, 3, 8.0) + lid, "thermal", cell_mm=cell, conditions=[bath])
            self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 104.6, delta=0.7)
            self.assertLess(result["iterations"], 35)
            self.assertLess(abs(result["balance_error"]), 0.001)
            self.assertFalse(any("did not fully settle" in message for message in result["messages"]))

    def test_hot_bath_over_time(self):
        # the cup under a lid with a hole of 10 mm, 2 h in 24 steps: it rises to the
        # temperature of the steady state without swinging from step to step, and the heat
        # balance holds at the end. (With the vapour found once per step it was off by 3.3 %
        # with 8 W and by 12.7 % with 12 W, which swung by 0.6 K.)
        bath = ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True})
        lid = [((40, 15, 3), (0, sign * 12.5, 21.5), 0.0, "ABS") for sign in (-1, 1)] + \
            [((15, 10, 3), (sign * 12.5, 0, 21.5), 0.0, "ABS") for sign in (-1, 1)]
        for power, expected in ((8.0, 84.7), (12.0, 92.3)):
            blocks = cup(40, 40, 40, 3, power) + lid
            steady = solve(blocks, "thermal", cell_mm=1.5, conditions=[bath])
            timed = solve(blocks, "thermal", cell_mm=1.5, conditions=[bath], analysis="transient",
                          duration_s=7200.0, time_steps=24)
            self.assertAlmostEqual(steady["liquids"][0]["t_liquid"], expected, delta=1.0)
            self.assertAlmostEqual(timed["liquids"][0]["t_liquid"], steady["liquids"][0]["t_liquid"], delta=0.1)
            self.assertLess(abs(timed["balance_error"]), 0.003)
            course = np.asarray(timed["series"]["max"]).max(0)
            self.assertGreater(np.diff(course).min(), -0.02)

    def test_baths_in_two_cups(self):
        # two cups of 40 mm side by side with the water 10 mm below their rims, under one bath
        # condition or one each: the rim holds back the vapour of each surface by its own size.
        # 62.6 °C under one condition, 62.1 °C under one each. (The size was taken from all the
        # liquid of the condition: under one condition 58.3 °C, the rim held back 1 % of the
        # vapour instead of 40 %.)
        def shifted(dx):
            return [(size, (at[0] + dx, at[1], at[2]), power, material)
                    for size, at, power, material in cup(40, 40, 40, 3, 5.0)]

        def bath(*faces):
            return ("bath", faces, {"fill_auto": False, "fill_z": 10.0, "evaporation": True})

        blocks = shifted(-40.0) + shifted(40.0)
        one = solve(blocks, "thermal", cell_mm=1.5, conditions=[bath((0, TOP), (5, TOP))])
        each = solve(blocks, "thermal", cell_mm=1.5, conditions=[bath((0, TOP)), bath((5, TOP))])
        for result in (one, each):
            self.assertLess(abs(result["balance_error"]), 0.001)
        apart = one["liquids"][0]["t_liquid"]
        self.assertAlmostEqual(apart, 62.9, delta=1.0)
        for bath_each in each["liquids"]:
            self.assertAlmostEqual(bath_each["t_liquid"], apart, delta=1.0)

    def test_bath_in_a_cup_on_a_plate(self):
        # the cup on a large plastic plate: its space is small against the faces of the plate,
        # but the vapour that its rim holds back is the liquid's largest heat path, so the space
        # is still named. (Spaces under 2 % of the faces in the air were left out as screw holes.)
        blocks = [(size, (at[0], at[1], at[2] + 1.5), power, material)
                  for size, at, power, material in cup(40, 40, 40, 3, 5.0)] + \
            [((300, 300, 3), (0, 0, -20), 0.0, "ABS")]
        result = solve(blocks, "thermal", cell_mm=2.5, conditions=[
            ("bath", (TOP,), {"fill_auto": False, "fill_z": 11.5, "evaporation": True})])
        note = [message for message in result["messages"] if message.startswith("Space open at the top")]
        self.assertEqual(len(note), 1, result["messages"])
        self.assertIn("by evaporation", note[0])
        self.assertTrue(any(line.startswith("From the faces in spaces open at the top") for line in result["summary"]))

    def test_bath_in_a_narrow_cup(self):
        # a cup of 20 mm (14 mm inside) with the water 10 mm below the rim takes the rim hold of
        # the narrowest surface fitted, 34 mm: 64.7 °C, Airflow (60 000 cells) 63.0 °C with
        # 0.40 W of evaporation. (Run on to it, the hold read 67.9 °C with 0.27 W.)
        result = solve(cup(20, 20, 40, 3, 1.75), "thermal", cell_mm=1.5, conditions=[
            ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True})])
        bath = result["liquids"][0]
        self.assertAlmostEqual(bath["t_liquid"], 63.5, delta=2.5)
        self.assertAlmostEqual(bath["evaporation"], 0.38, delta=0.06)

    def test_bath_with_a_fixed_coefficient(self):
        # with a fixed coefficient the evaporation follows from that coefficient. (The weights
        # of the surfaces were once set in the branch of the natural convection only: every
        # run with a fixed coefficient and an evaporating liquid in the open air stopped.)
        for level, expected in ((20.0, 55.9), (10.0, 54.7)):
            result = solve(cup(40, 40, 40, 3, 5.0), "thermal", cell_mm=2.0, convection="fixed", h=8.0, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": level, "evaporation": True})])
            bath = result["liquids"][0]
            self.assertAlmostEqual(bath["t_liquid"], expected, delta=1.0)
            self.assertGreater(bath["evaporation"], 1.0)
            self.assertLess(abs(result["balance_error"]), 0.001)

    def test_spaces_with_conditions(self):
        # a plastic cup whose walls are insulated, its aluminium floor gives off 2 W: no face
        # along the rim warms the air that comes in, so it comes in fresh. (The mesh leaves a
        # few faces at the edges of the walls without the condition; while they alone stood
        # for the rim, the floor read 90.2 K above the surroundings instead of 78.6 K.)
        def insulated_cup(wall, **settings):
            blocks = cup(40, 40, 40, wall, 0.0, "ABS")
            blocks[0] = blocks[0][:2] + (2.0, "Aluminium")
            walls = [(block, face) for block in range(1, 5) for face in range(6)]
            return solve(blocks, "thermal", conditions=[("insulated", walls, {})], **settings)

        result = insulated_cup(3, cell_mm=1.5)
        self.assertAlmostEqual(result["bodies"][0]["mean"] - AMBIENT, 78.6, delta=2.0)
        # at -20 °C: with no face of the rim in the air, the air once came in at 0.7 of the
        # way to 0 °C ("counts as -6 °C")
        cold = insulated_cup(4, cell_mm=2.0, ambient_c=-20.0)
        self.assertAlmostEqual(cold["bodies"][0]["mean"] + 20.0, 79.1, delta=2.0)
        for message in cold["messages"]:
            if message.startswith("Space open at the top"):
                self.assertLess(float(message.split("counts as ")[1].split(" °C")[0]), -18.0)
        # a face condition inside a housing with a hole in its lid: its air then stays outside
        # air (the condition says what happens at its faces), free air as it was, and no
        # space open at the top, whose faces would be held back to what the hole exchanges
        # (that read 134.7 °C; 120.5 °C without the condition)
        hole = housing(lid_with_hole(20.0))
        plain = solve(hole, "thermal", cell_mm=2.0)
        marked = solve(hole, "thermal", cell_mm=2.0,
                       conditions=[("flux", (TOP,), {"flux_mode": "total", "power_w": 0.001})])
        self.assertTrue(any("enclosed" in message for message in plain["messages"]))
        self.assertFalse(any("enclosed" in message for message in marked["messages"]))
        self.assertFalse(any("open at the top" in message for message in marked["messages"]))
        self.assertAlmostEqual(hottest(marked), hottest(plain), delta=2.0)

    def test_part_in_rising_air(self):
        # a passive aluminium cube 20 mm above one that gives off 5 W stands in its warm air:
        # the Airflow solver finds it 29 K above the surroundings (115.4 °C below, 54.4 °C
        # above; a third of the rise of the cube below with 60 000 and with 150 000 cells).
        # Conduction solves no air flow and read 25.2 °C before it took the rising air along
        cube = (30, 30, 30)
        pair = solve([(cube, (0, 0, 0), 5.0, "Aluminium"), (cube, (0, 0, 50), 0.0, "Aluminium")],
                     "thermal")
        lower, upper = (body["mean"] for body in pair["bodies"])
        self.assertAlmostEqual(lower, EXPECTED["fem_rising_air"][0], delta=1.5)
        self.assertAlmostEqual(upper, EXPECTED["fem_rising_air"][1], delta=1.5)
        self.assertAlmostEqual((upper - 25.0) / (lower - 25.0), 0.33, delta=0.05)
        note = [message for message in pair["messages"] if "rises from a part below" in message]
        self.assertEqual(len(note), 1)
        self.assertIn("'B1'", note[0])
        self.assertIn("from 'B0'", note[0])
        self.assertLess(abs(pair["balance_error"]), 0.01)
        # the cube below does not notice: no warm air sinks to it (115.7 °C alone)
        alone = solve([(cube, (0, 0, 0), 5.0, "Aluminium")], "thermal")
        self.assertAlmostEqual(lower, alone["bodies"][0]["mean"], delta=0.3)
        # nor does a part beside the warm one that does not reach above it (Airflow: 25.8 °C),
        # and a warm part above a cold one keeps its temperature: its own air counts for it,
        # as before
        for position in ((40, 0, 0), (0, 0, -50)):
            other = solve([(cube, (0, 0, 0), 5.0, "Aluminium"), (cube, position, 0.0, "Aluminium")],
                          "thermal")
            self.assertLess(other["bodies"][1]["mean"], 27.0)
            self.assertAlmostEqual(other["bodies"][0]["mean"], lower, delta=0.5)
            self.assertFalse(any("air that rises from" in message for message in other["messages"]))
        # two plates of 60 × 60 × 3 mm, 20 mm apart, 5 W in each: the warmer air and the
        # better cooling of the upper one nearly cancel (Airflow with 200 000 cells: 107.4 °C
        # below and 107.7 °C above, 106.1 °C for one plate alone)
        plate = (60, 60, 3)
        both = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, 23), 5.0, "Aluminium")],
                     "thermal")
        self.assertAlmostEqual(both["bodies"][0]["mean"], 107.4, delta=2.5)
        self.assertAlmostEqual(both["bodies"][1]["mean"], 107.7, delta=4.5)
        self.assertEqual([far_off(pair), far_off(both)], ["", ""])

    def test_part_beside_rising_air(self):
        # an aluminium plate of 100 × 100 × 3 mm that stands 2 mm beside a strip of
        # 100 × 3 × 10 mm at its foot, 5 W in the strip: the warm air that rises from the
        # strip flows up along the plate. Airflow reads 48.2 °C for the plate with 150 000
        # cells and 49.7 °C with 600 000 (two cells across the gap; 47.3 °C with 60 000).
        # Conduction gave the plate the air of the room and read 31.8 °C. The strip reads
        # 150.2 °C here (147.9 °C before: the plate takes less from it); Airflow finds
        # 150.2 °C with 150 000 cells and 143.4 °C with 600 000, the strip being 3 mm thin
        strip = ((100, 3, 10), (0, 0, -45), 5.0, "Aluminium")

        def beside(gap, height=100, centre=0):
            result = solve([strip, ((100, 3, height), (0, 3 + gap, centre), 0.0, "Aluminium")], "thermal")
            self.assertLess(abs(result["balance_error"]), 0.001)
            return result["bodies"][0]["mean"], result["bodies"][1]["mean"], \
                [message for message in result["messages"] if message.startswith("Beside the warm air")], \
                far_off(result)

        warm, passive, note, poor = beside(2)
        self.assertAlmostEqual(warm, 150.2, delta=3.0)
        self.assertAlmostEqual(passive, 48.2, delta=3.0)
        self.assertEqual(len(note), 1)
        self.assertIn("'B1'", note[0])
        self.assertIn("from 'B0'", note[0])
        # (the warning for the thin strip, which the run with 600 000 cells finds 7 K cooler)
        self.assertIn("'B0' (about 2 mm beside 'B1', which reaches above it) can read up to about 10 K too warm, "
                      "and 'B1' (about 2 mm beside the warm 'B0', and reaching above it) can read up to about "
                      "6 K too cool", poor)
        # further away less of that air reaches the plate, and at 30 mm none: Airflow reads
        # 32.4 °C at 10 mm (150 000 cells) and 25.2 °C at 30 mm (60 000); 25.3 °C and
        # 25.2 °C here before
        warm, passive, note, poor = beside(10)
        self.assertAlmostEqual(passive, 32.4, delta=2.5)
        self.assertEqual(len(note), 1)
        self.assertEqual(poor, "")                            # (next to no heat crosses this gap)
        warm, passive, note, poor = beside(30)
        self.assertAlmostEqual(warm, 146.1, delta=0.5)        # as before
        self.assertLess(passive, 25.5)
        self.assertEqual((note, poor), ([], ""))
        # a plate of 60 mm that begins 20 mm above the strip: the air of the room flows in
        # below it, and less of the warm air reaches it (Airflow with 150 000 and with
        # 600 000 cells: 40.8 and 40.9 °C, against 48.2 and 49.7 °C for the plate from the
        # foot; 25.0 °C here before)
        warm, passive, note, poor = beside(2, 60, 10)
        self.assertAlmostEqual(passive, 40.8, delta=5.0)
        self.assertEqual(len(note), 1)
        # a plate of 100 mm, 3 mm beside a heated one of half its height at its foot: 39.9 °C
        # here, 45.2 °C in Airflow with 150 000 cells and 46.4 °C with 600 000. The warning
        # names the plate; 0.93 of the 5 W cross the gap
        half = solve([((100, 3, 50), (0, 0, -25), 5.0, "Aluminium"), ((100, 3, 100), (0, 6, 0), 0.0, "Aluminium")],
                     "thermal")
        self.assertAlmostEqual(half["bodies"][1]["mean"], 39.9, delta=1.5)
        self.assertIn("'B1' (about 3 mm beside the warm 'B0', and reaching above it) can read up to about "
                      "6 K too cool", far_off(half))
        # … and in a run over time: after 10 minutes the strip has reached 141 °C and the
        # plate beside it, which is warmed through the air, 37.5 °C
        timed = solve([strip, ((100, 3, 100), (0, 5, 0), 0.0, "Aluminium")], "thermal", cell_mm=1.5,
                      analysis="transient", duration_s=600.0, time_steps=6)
        self.assertTrue(any(message.startswith("Beside the warm air") for message in timed["messages"]))
        self.assertAlmostEqual(timed["bodies"][0]["mean"], 140.6, delta=3.0)
        self.assertAlmostEqual(timed["bodies"][1]["mean"], 37.5, delta=3.0)

    def test_wall_beside_rising_air(self):
        # a flat aluminium plate of 60 × 60 × 3 mm that gives off 5 W, and an upright one of
        # 60 × 3 × 80 mm that stands 5 mm beside its edge from 10 mm below it upwards: the
        # air that rises from the flat plate leans over to that wall. Airflow with 150 000
        # cells: 103.6 °C and 30.0 °C for the wall; 25.3 °C here with the air of the room
        flat = ((60, 60, 3), (0, 0, 0), 5.0, "Aluminium")
        wall = solve([flat, ((60, 3, 80), (0, 36.5, 30), 0.0, "Aluminium")], "thermal")
        self.assertAlmostEqual(wall["bodies"][0]["mean"], 103.6, delta=3.5)
        self.assertAlmostEqual(wall["bodies"][1]["mean"], 30.0, delta=2.0)
        self.assertTrue(any(message.startswith("Beside the warm air") and "'B1'" in message
                            for message in wall["messages"]))
        self.assertLess(abs(wall["balance_error"]), 0.001)
        # an upright plate of 60 mm that begins 10 mm above the flat one stays in the air of
        # the room, which flows in below it (Airflow with 150 000 cells: 25.7 °C)
        above = solve([flat, ((60, 3, 60), (0, 36.5, 41.5), 0.0, "Aluminium")], "thermal")
        self.assertLess(above["bodies"][1]["mean"], 26.5)
        self.assertAlmostEqual(above["bodies"][0]["mean"], wall["bodies"][0]["mean"], delta=0.5)

    def test_narrow_gap_between_plates(self):
        # an aluminium plate of 60 × 60 × 3 mm that gives off 5 W, and an unheated one 5 mm
        # above it: the air between them stands still (the Airflow solver shows a straight
        # temperature profile across the gap and no flow, up to 3 mm from the rim), so the top
        # of the heated plate only hands its heat across the gap. Airflow with 200 000 cells:
        # 118.1 °C below and 73.4 °C above, 106.1 °C for the plate alone. Conduction took the
        # gap for free air and read 107.5 °C
        plate = (60, 60, 3)
        alone = solve([(plate, (0, 0, 0), 5.0, "Aluminium")], "thermal")["bodies"][0]["mean"]
        cover = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, 8), 0.0, "Aluminium")],
                      "thermal")
        lower, upper = (body["mean"] for body in cover["bodies"])
        self.assertAlmostEqual(lower, EXPECTED["fem_gap_cover"][0], delta=1.0)
        self.assertAlmostEqual(upper, EXPECTED["fem_gap_cover"][1], delta=1.5)
        self.assertAlmostEqual(lower, 118.1, delta=2.0)
        self.assertGreater(lower, alone + 8.0)
        note = [message for message in cover["messages"] if message.startswith("Air gap of")]
        self.assertEqual(len(note), 1)
        self.assertIn("between 'B0' and 'B1'", note[0])
        self.assertTrue(any("narrow gaps" in line for line in cover["summary"]))
        self.assertLess(abs(cover["balance_error"]), 0.001)
        # the heated plate above the unheated one: Airflow 111.8 °C and 52.0 °C. Its top is
        # free here, and it gets fresher air than that of a plate alone, because the face
        # below it no longer warms the air that passes
        under = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, -8), 0.0, "Aluminium")],
                      "thermal")
        upper, lower = (body["mean"] for body in under["bodies"])
        self.assertAlmostEqual(upper, EXPECTED["fem_gap_under"][0], delta=1.0)
        self.assertAlmostEqual(lower, EXPECTED["fem_gap_under"][1], delta=1.5)
        self.assertAlmostEqual(upper, 111.8, delta=2.5)
        # 2.5 mm above: more heat crosses the thinner air, and the cover spreads it
        # (Airflow: 114.4 °C, cooler than with 5 mm)
        close = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, 5.5), 0.0, "Aluminium")],
                      "thermal")
        self.assertLess(close["bodies"][0]["mean"], cover["bodies"][0]["mean"] - 2.0)
        self.assertAlmostEqual(close["bodies"][0]["mean"], 114.4, delta=2.5)
        # 40 mm apart the air between the plates is free air
        far = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, 43), 0.0, "Aluminium")],
                    "thermal")
        self.assertAlmostEqual(far["bodies"][0]["mean"], alone, delta=1.0)
        self.assertFalse(any(message.startswith("Air gap of") for message in far["messages"]))
        # 5 W in both plates, 10 mm apart: the upper one loses its underside to the gap and
        # stands in the warm air of the lower one without its draught (Airflow with 200 000
        # cells: 116.9 °C below, 132.4 °C above)
        both = solve([(plate, (0, 0, 0), 5.0, "Aluminium"), (plate, (0, 0, 13), 5.0, "Aluminium")],
                     "thermal")
        lower, upper = (body["mean"] for body in both["bodies"])
        self.assertAlmostEqual(lower, EXPECTED["fem_gap_both"][0], delta=1.5)
        self.assertAlmostEqual(upper, EXPECTED["fem_gap_both"][1], delta=1.5)
        self.assertAlmostEqual(lower, 116.9, delta=4.0)
        self.assertAlmostEqual(upper, 132.4, delta=6.0)

    def test_openings_of_housings(self):
        # a housing of 30 × 30 × 20 cells of 1 mm with walls of 2 cells, on a grid with a margin
        from scipy import ndimage

        def housing_grid(lid=True):
            owner = np.full((34, 34, 24), -1)
            owner[2:32, 2:32, 2:22] = 0
            owner[4:30, 4:30, 4:20] = -1
            if not lid:
                owner[4:30, 4:30, 20:22] = -1
            return owner

        def enclose(owner):
            """Mark the air between walls and under a roof as body 1, as the solver does."""
            owner = owner.copy()
            owner[sim._roofed_air(owner == -1, ndimage) & (owner == -1)] = 1
            return owner

        closed = housing_grid()
        self.assertEqual(int(sim._roofed_air(closed == -1, ndimage).sum()), 26 * 26 * 16)
        self.assertIsNone(sim._vent_openings(enclose(closed), 1, 0.001, ndimage))
        # without the lid the air is walled in, but has no roof: outside air
        self.assertEqual(int(sim._roofed_air(housing_grid(lid=False) == -1, ndimage).sum()), 0)
        # the air between two fins and under a table is walled in on no plane
        fins = np.full((20, 20, 20), -1)
        fins[2:18, 2:18, 2] = 0
        fins[2:18, 5, 2:14] = 0
        fins[2:18, 12, 2:14] = 0
        self.assertFalse(sim._walled_air(fins == -1, ndimage)[0].any())
        table = np.full((20, 20, 20), -1)
        table[2:18, 2:18, 12] = 0
        for i, j in ((2, 2), (2, 17), (17, 2), (17, 17)):
            table[i, j, 0:12] = 0
        self.assertEqual(int(sim._roofed_air(table == -1, ndimage).sum()), 0)
        # a slot of 4 × 20 cells low in the -X wall and one of 6 × 10 cells high in the +X wall
        slots = housing_grid()
        slots[2:4, 7:27, 5:9] = -1
        slots[30:32, 12:22, 13:19] = -1
        owner = enclose(slots)
        self.assertEqual(int((owner == 1).sum()), 26 * 26 * 16 + 2 * 20 * 4 + 2 * 10 * 6)
        found = sim._vent_openings(owner, 1, 0.001, ndimage)
        self.assertEqual((found["spaces"], len(found["space"])), (1, 2))
        low, high = np.argsort(found["low"])
        self.assertTrue(np.allclose(found["area"][[low, high]], [80e-6, 60e-6]))
        self.assertTrue(np.allclose(found["low"][[low, high]], [0.005, 0.013]))
        self.assertTrue(np.allclose(found["high"][[low, high]], [0.009, 0.019]))
        self.assertTrue(np.allclose(found["narrow"][[low, high]], [0.004, 0.006]))
        self.assertTrue(np.allclose(found["wall"], 0.002))
        self.assertTrue((found["axis"] == 0).all())
        self.assertTrue(np.allclose([found["bottom"][0], found["top"][0]], [0.004, 0.020]))
        self.assertEqual(int((found["cells"] == 0).sum()), int((owner == 1).sum()))
        # the same slot in the -X wall and one like it in the -Y wall: the air in line with
        # both is walled in on no plane through it, but it lies inside all the same
        corner = housing_grid()
        corner[2:4, 7:27, 5:9] = -1
        corner[7:27, 2:4, 5:9] = -1
        self.assertTrue(sim._walled_air(corner == -1, ndimage)[0][4:30, 4:30, 4:20].all())
        corner = enclose(corner)
        self.assertEqual(int((corner == 1).sum()), 26 * 26 * 16 + 2 * 2 * 20 * 4)
        both = sim._vent_openings(corner, 1, 0.001, ndimage)
        self.assertEqual((both["spaces"], len(both["space"])), (1, 2))
        self.assertTrue(np.allclose(both["area"], 80e-6))
        # the air inside 20 K warmer: what comes in below goes out above, at less than the flow
        # without friction, c_d · A · √(2 · g · ΔT / T · H) with 1 / A² = 1 / A₁² + 1 / A₂²
        mean_k = 308.0
        through, exchanged, flow, pieces = sim._vent_flow(np.array([20.0]), np.array([mean_k]), found)
        ideal = sim.VENT_DISCHARGE * 48e-6 * np.sqrt(2.0 * sim.GRAVITY * 20.0 / mean_k * 0.009)
        self.assertTrue(0.6 * ideal < flow[0] < ideal)
        # (piece by piece: in through the low slot, out through the high one)
        self.assertEqual(pieces.shape, (80 + 60,))
        self.assertTrue((pieces[found["pieces"][0] == low] < 0.0).all())
        self.assertAlmostEqual(float(pieces[found["pieces"][0] == high].sum()), flow[0], delta=1e-3 * flow[0])
        self.assertAlmostEqual(float(pieces.sum()), 0.0, delta=1e-3 * flow[0])
        self.assertAlmostEqual(through[0], sim.AIR_DENSITY * sim.AIR_HEAT_CAPACITY * sim.VENT_THROUGH *
                               flow[0], delta=0.02 * through[0])
        self.assertEqual(exchanged.shape, (2,))                # per opening
        self.assertLess(exchanged.sum(), 0.02 * through[0])
        free = dict(found, friction=np.zeros(2))
        self.assertAlmostEqual(sim._vent_flow(np.array([20.0]), np.array([mean_k]), free)[2][0], ideal,
                               delta=0.03 * ideal)
        # more with warmer air, none with air as cold as outside
        self.assertGreater(sim._vent_flow(np.array([40.0]), np.array([mean_k]), found)[2][0], 1.3 * flow[0])
        self.assertEqual(float(sim._vent_flow(np.array([0.0]), np.array([mean_k]), found)[2][0]), 0.0)
        # the air that comes in meets no part: the opposite wall is 26 cells away, more than
        # VENT_BLOW_REACH widths of either slot, and holds nothing up
        cell, side, share, way = found["blown"]
        self.assertTrue(np.allclose(way, 0.026))
        self.assertTrue((share == 0.0).all())
        self.assertLess(float(found["squeeze"].max()), 0.01)
        self.assertEqual(float(sim._vent_blow(pieces, np.array([20.0]), np.array([mean_k]), found).sum()), 0.0)
        # every cell knows its nearest opening and how far it is: the cells in the slots are
        # at it, the middle of the housing is 13 cells from either wall
        self.assertEqual(float(found["distance"][2, 17, 6]), 0.0)
        self.assertEqual(int(found["near"][5, 17, 6]), int(low))
        self.assertEqual(int(found["near"][28, 17, 16]), int(high))
        self.assertAlmostEqual(float(found["distance"][8, 17, 7]), 0.006)
        # one opening alone, 12 cells high: the air goes in through its lower half and out
        # through the upper one, c_d / 3 · W · √(g · ΔT / T · H³), and takes the heat of the
        # air near the opening along
        single = housing_grid()
        single[30:32, 12:22, 6:18] = -1
        found = sim._vent_openings(enclose(single), 1, 0.001, ndimage)
        self.assertEqual(len(found["space"]), 1)
        through, exchanged, flow, _pieces = sim._vent_flow(np.array([20.0]), np.array([mean_k]),
                                                           dict(found, friction=np.zeros(1)))
        ideal = sim.VENT_DISCHARGE / 3.0 * 0.01 * np.sqrt(sim.GRAVITY * 20.0 / mean_k * 0.012 ** 3)
        self.assertAlmostEqual(flow[0], ideal, delta=0.05 * ideal)
        self.assertLess(through[0], 0.02 * exchanged[0])
        full = sim.AIR_DENSITY * sim.AIR_HEAT_CAPACITY * sim.VENT_EXCHANGE
        self.assertAlmostEqual(exchanged[0], full * flow[0], delta=0.01 * exchanged[0])
        # (less of it through an opening that is low in the wall, where the cold air stays)
        single = housing_grid()
        single[30:32, 12:22, 4:8] = -1
        found = sim._vent_openings(enclose(single), 1, 0.001, ndimage)
        through, exchanged, flow, _pieces = sim._vent_flow(np.array([20.0]), np.array([mean_k]), found)
        self.assertLess(exchanged[0], 0.1 * full * flow[0])
        # a hole in the lid: an opening that looks up, at one height
        hole = housing_grid()
        hole[12:22, 12:22, 20:22] = -1
        found = sim._vent_openings(enclose(hole), 1, 0.001, ndimage)
        self.assertEqual((int(found["axis"][0]), float(found["low"][0]), float(found["high"][0])),
                         (2, 0.022, 0.022))
        self.assertAlmostEqual(float(found["area"][0]), 100e-6)
        self.assertEqual(float(sim._vent_flow(np.array([20.0]), np.array([mean_k]), found)[2][0]), 0.0)
        # a hole of 6 × 6 cells in the floor with a plate 3 cells above it, and the slot high in
        # the +X wall: the air that comes in through the hole blows against the lower face of
        # the plate, 1 - 3 / (VENT_BLOW_REACH · 6) of it. The plate leaves it the way out
        # sideways, 24 × 3 cells for a hole of 36: (36 / 72)² on top of the loss of the hole
        def below_a_plate(gap):
            grid = housing_grid()
            grid[14:20, 14:20, 2:4] = -1
            grid[30:32, 12:22, 13:19] = -1
            grid[10:24, 10:24, 4 + gap] = 2
            return sim._vent_openings(enclose(grid), 1, 0.001, ndimage)

        found = below_a_plate(3)
        hole = int(found["axis"].argmax())
        mine = found["pieces"][0] == hole
        cell, side, share, way = found["blown"]
        self.assertEqual(int(mine.sum()), 36)
        self.assertTrue((cell[mine][:, 2] == 7).all() and (side[mine] == 4).all())
        self.assertTrue(np.allclose(way[mine], 0.003))
        self.assertTrue(np.allclose(share[mine], 1.0 - 3.0 / (sim.VENT_BLOW_REACH * 6.0)))
        self.assertTrue((share[~mine] == 0.0).all())
        self.assertTrue(np.allclose(found["squeeze"][hole], 0.25))
        rise, mean = np.array([20.0]), np.array([mean_k])
        through, exchanged, flow, pieces = sim._vent_flow(rise, mean, found)
        open_flow = sim._vent_flow(rise, mean, dict(found, squeeze=np.zeros(2)))[2][0]
        self.assertTrue(0.9 * open_flow < flow[0] < 0.99 * open_flow)
        # what the faces give to the stream: nothing where the air leaves, and less than the
        # stream carries; more with a faster stream, nothing without one
        blow = sim._vent_blow(pieces, rise, mean, found)
        carries = sim.AIR_DENSITY * sim.AIR_HEAT_CAPACITY * -pieces[mine].sum()
        self.assertTrue((blow[~mine] == 0.0).all())
        self.assertTrue(0.1 * carries < blow[mine].sum() < 0.3 * carries)
        self.assertGreater(float(sim._vent_blow(2.0 * pieces, rise, mean, found).sum()), 1.5 * blow.sum())
        self.assertEqual(float(sim._vent_blow(0.0 * pieces, rise, mean, found).sum()), 0.0)
        # the nearer the plate, the more of the stream arrives and the less passes; nothing
        # arrives 13 cells behind a hole of 6
        nearer = below_a_plate(2)
        self.assertTrue(np.allclose(nearer["blown"][2][mine], 1.0 - 2.0 / (sim.VENT_BLOW_REACH * 6.0)))
        self.assertTrue(np.allclose(nearer["squeeze"][hole], 0.5625))
        self.assertLess(float(sim._vent_flow(rise, mean, nearer)[2][0]), flow[0])
        far = below_a_plate(13)
        self.assertTrue((far["blown"][2][mine] == 0.0).all())
        self.assertEqual(float(sim._vent_blow(sim._vent_flow(rise, mean, far)[3], rise, mean, far).sum()), 0.0)

    def test_faces_of_narrow_gaps(self):
        # two plates of 6 × 6 cells, 3 cells of air between them, and a third part far above
        from scipy import ndimage
        owner = np.full((10, 10, 40), -1)
        owner[2:8, 2:8, 1] = 0
        owner[2:8, 2:8, 5] = 1
        owner[2:8, 2:8, 38] = 2

        def faces(owner):
            I, J, K = np.nonzero(owner >= 0)
            cells, direction = [], []
            for d, (axis, side) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))):
                beside = np.stack([I, J, K], axis=1)
                beside[:, axis] += side
                inside = (beside[:, axis] >= 0) & (beside[:, axis] < owner.shape[axis])
                exposed = np.ones(len(I), bool)
                exposed[inside] = owner[tuple(beside[inside].T)] == -1
                cells.append(np.stack([I, J, K], axis=1)[exposed])
                direction.append(np.full(int(exposed.sum()), d))
            cells, direction = np.concatenate(cells), np.concatenate(direction)
            gap, _facing = sim._facing_gaps(owner, tuple(cells.T), direction, 0.002)
            return tuple(cells.T), direction, gap

        cells, direction, gap = faces(owner)
        found = sim._level_gaps(owner, cells, direction, gap, np.ones(len(gap), bool), 0.002, ndimage)
        self.assertEqual(len(found["lower"]), 36)                  # the 64 mm of air above count as free
        self.assertTrue((direction[found["lower"]] == 5).all() and (direction[found["upper"]] == 4).all())
        self.assertTrue((cells[2][found["lower"]] == 1).all() and (cells[2][found["upper"]] == 5).all())
        self.assertTrue((cells[0][found["lower"]] == cells[0][found["upper"]]).all())
        self.assertTrue(np.allclose(found["width"], 0.006))
        self.assertTrue(np.allclose([found["area"][0], found["gap"][0], found["rim"][0]],
                                    [36 * 4e-6, 0.006, 24 * 3 * 4e-6]))
        # a wall along one side closes a quarter of the rim
        owner[8, 2:8, 1:6] = 0
        cells, direction, gap = faces(owner)
        found = sim._level_gaps(owner, cells, direction, gap, np.ones(len(gap), bool), 0.002, ndimage)
        self.assertAlmostEqual(found["rim"][0], 18 * 3 * 4e-6)
        # faces that exchange no heat with the air (covered, insulated) form no gap
        self.assertIsNone(sim._level_gaps(owner, cells, direction, gap, direction != 4, 0.002, ndimage))
        # how much of the air is exchanged: nearly none in 2 mm between plates of 60 mm,
        # a tenth to a quarter in 5 mm, most of it in 20 mm; more where it is warmer
        area, film, mean_k = 0.0036, 6.0, 330.0
        share = [float(sim._gap_share(np.array([60.0]), np.array([width]), np.array([area]),
                                      np.array([0.24 * width]),
                                      np.array([max(film, 2.0 * sim.AIR_CONDUCTIVITY / width)]),
                                      np.array([mean_k]))[0]) for width in (0.002, 0.005, 0.01, 0.02)]
        self.assertLess(share[0], 0.02)
        self.assertTrue(0.1 < share[1] < 0.25)
        self.assertGreater(share[3], 0.7)
        self.assertEqual(share, sorted(share))
        # air warm above cold stays still; heated from below it turns over above Ra = 1708
        # (Hollands: Nu = 2.39 at Ra = 10 000)
        self.assertEqual(float(sim._layer_nusselt(np.array([-30.0]), np.array([0.02]), 320.0)[0]), 1.0)
        self.assertEqual(float(sim._layer_nusselt(np.array([40.0]), np.array([0.005]), 340.0)[0]), 1.0)
        diffusivity = sim.AIR_CONDUCTIVITY / (sim.AIR_DENSITY * sim.AIR_HEAT_CAPACITY)
        warmer = 1e4 * sim.AIR_VISCOSITY / sim.AIR_DENSITY * diffusivity * 320.0 / (sim.GRAVITY * 0.02 ** 3)
        self.assertAlmostEqual(float(sim._layer_nusselt(np.array([warmer]), np.array([0.02]), 320.0)[0]),
                               2.39, delta=0.01)

    def test_faces_in_rising_air(self):
        # a plate of 12 × 12 cells (body 0) and, 4 cells above it, a part of 4 × 4 × 2 cells in
        # the middle (body 1) and one of 4 × 4 × 2 cells half beside the plate (body 2)
        owner = np.full((24, 16, 12), -1)
        owner[2:14, 2:14, 1] = 0
        owner[6:10, 6:10, 6:8] = 1
        owner[12:16, 6:10, 6:8] = 2
        I, J, K = np.nonzero(owner >= 0)
        cells, direction = [], []
        for d, (axis, side) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))):
            beside = np.stack([I, J, K], axis=1)
            beside[:, axis] += side
            exposed = owner[tuple(beside.T)] == -1
            cells.append(np.stack([I, J, K], axis=1)[exposed])
            direction.append(np.full(int(exposed.sum()), d))
        cells, direction = np.concatenate(cells), np.concatenate(direction)
        body = owner[tuple(cells.T)]
        faces, share, source, beside = sim._rising_air(owner, 3, [0, 1, 2], tuple(cells.T), direction, 0.005)
        warm = np.zeros(len(body))
        warm[faces] = share
        # nothing reaches the plate itself; the air comes from its top cells, and both parts
        # stand in it, not beside it
        self.assertFalse((body[faces] == 0).any())
        self.assertTrue((owner[source] == 0).all())
        self.assertTrue((source[2] == 1).all())
        self.assertFalse(beside.any())
        # the part in the middle: below and at its sides the air has 0.6 / √(1 + z / 85 mm) of
        # the rise of the plate (z = 20 mm below it), on top a fifth of that at most
        under = (body == 1) & (direction == 4)
        self.assertTrue(np.allclose(warm[under], 0.6 / math.sqrt(1.0 + 0.020 / 0.085)))
        sides = (body == 1) & (direction < 4)
        self.assertTrue((warm[sides] > 0.5).all())
        self.assertTrue((warm[sides] < warm[under].max()).all())
        top = (body == 1) & (direction == 5)
        self.assertTrue((warm[top] < 0.2 * warm[under].max()).all())
        # the part half beside the plate: the rising air has drawn in by a quarter of the
        # height (one cell here), so it only touches the cell row furthest in, and what the
        # part does not catch passes it by
        under = (body == 2) & (direction == 4)
        self.assertEqual(sorted(set(cells[under & (warm > 0.5)][:, 0].tolist())), [12])
        self.assertLess(warm[body == 2].mean(), 0.5 * warm[body == 1].mean())
        # a part beside the plate or below it stays in the air of the surroundings
        owner[12:16, 6:10, 6:8] = -1
        owner[16:20, 6:10, 6:8] = 2
        I, J, K = np.nonzero(owner == 2)
        faces = sim._rising_air(owner, 3, [0, 1, 2], (I, J, K), np.full(len(I), 4), 0.005)[0]
        self.assertEqual(len(faces), 0)

    def test_faces_beside_rising_air(self):
        # a bar of 3 × 12 × 3 cells of 2 mm (body 0) and upright walls of one cell along it:
        # body 1 two cells beside it, from its foot to 30 cells above it; body 2 on its
        # other side, as far away, but only from 6 cells above its top; body 3 behind body 1
        def faces_of(owner):
            I, J, K = np.nonzero(owner >= 0)
            cells, direction = [], []
            for d, (axis, side) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))):
                beside = np.stack([I, J, K], axis=1)
                beside[:, axis] += side
                exposed = owner[tuple(beside.T)] == -1
                cells.append(np.stack([I, J, K], axis=1)[exposed])
                direction.append(np.full(int(exposed.sum()), d))
            return np.concatenate(cells), np.concatenate(direction)

        def shares(owner, groups):
            cells, direction = faces_of(owner)
            faces, share, source, beside = sim._rising_air(
                owner, 4, list(groups), tuple(cells.T), direction, 0.002)
            warm = np.zeros(len(direction))
            warm[faces] = share
            self.assertTrue(beside.all())
            self.assertTrue((owner[source] == 0).all())
            self.assertTrue((source[2] == 3).all())          # from the top cells of the bar
            return cells, direction, owner[tuple(cells.T)], warm

        owner = np.full((30, 16, 36), -1)
        owner[12:15, 2:14, 1:4] = 0
        owner[17, 4:12, 1:34] = 1
        owner[9, 4:12, 10:34] = 2
        owner[20, 4:12, 1:34] = 3
        cells, direction, body, warm = shares(owner, (0, 1, 2, 3))
        # body 1: only its faces that look at the bar, above the top of the bar. The rising
        # air begins 2 cells (4 mm) from them in the first 2 layers and, drawn together to
        # the middle column of the bar, 3 cells (6 mm) from them above; it is 6 + 6 mm wide
        # beside the bar and 0.2 of the height more. The middle of the bar lies 4 mm inside
        # its outline, so its air thins out above 4 · 8 mm, and beside a part by the root of
        # that
        looking = (body == 1) & (direction == 0)
        self.assertTrue((warm[(body == 1) & ~looking] == 0).all())
        self.assertTrue((warm[looking & (cells[:, 2] < 4)] == 0).all())
        self.assertTrue((warm[looking & (cells[:, 2] >= 4)] > 0).all())
        for layer, apart in ((4, 0.004), (5, 0.004), (6, 0.006), (30, 0.006)):
            height = (layer - 3.5) * 0.002
            expected = 0.6 / math.sqrt(1.0 + height / 0.085) * min(1.0, 0.032 / height) ** 0.5 * \
                (1.0 - apart / (0.012 + 0.2 * height))
            self.assertTrue(np.allclose(warm[looking & (cells[:, 2] == layer)], expected), layer)
        # body 2 begins 12 mm above the bar: the air of the room comes in below it, the rising
        # air does not lean over to it and is 6 mm wide plus 0.2 of the height
        looking = (body == 2) & (direction == 1)
        self.assertTrue((warm[(body == 2) & ~looking] == 0).all())
        height = 6.5 * 0.002
        expected = 0.6 / math.sqrt(1.0 + height / 0.085) * (1.0 - 0.006 / (0.006 + 0.2 * height))
        self.assertTrue(np.allclose(warm[looking & (cells[:, 2] == 10)], expected))
        self.assertLess(expected, warm[(body == 1) & (direction == 0) & (cells[:, 2] == 10)].max())
        # body 3 stands behind body 1 and does not see the rising air; nothing reaches the bar
        self.assertTrue((warm[(body == 3) | (body == 0)] == 0).all())
        # further away less arrives: a wall 8 cells from the bar (18 mm from its middle) is
        # reached where the air is wider than that, from 30 mm above the bar, and one 20 cells
        # away not within these 60 mm
        totals = [warm[(body == 1) & (direction == 0)].sum()]
        for cells_apart in (5, 8, 20):
            owner = np.full((40, 16, 36), -1)
            owner[12:15, 2:14, 1:4] = 0
            owner[15 + cells_apart, 4:12, 1:34] = 1
            cells, direction, body, warm = shares(owner, (0, 1))
            totals.append(warm.sum())
            if cells_apart == 8:
                self.assertTrue((warm[cells[:, 2] < 19] == 0).all())
                self.assertTrue((warm[(body == 1) & (direction == 0) & (cells[:, 2] >= 24)] > 0).all())
        self.assertTrue(all(far < 0.7 * near for near, far in zip(totals[:-1], totals[1:-1])))
        self.assertEqual(totals[-1], 0.0)
        # parts that touch are one group: the air around them is in their own correlations
        owner = np.full((30, 16, 36), -1)
        owner[12:15, 2:14, 1:4] = 0
        owner[15, 4:12, 1:34] = 1
        cells, direction = faces_of(owner)
        self.assertEqual(len(sim._rising_air(owner, 4, [0, 0], tuple(cells.T), direction, 0.002)[0]), 0)

    def test_air_below_an_opening(self):
        # a box of 20 × 20 × 14 cells with enclosed air (owner 1) and a hole of 6 × 6 cells in
        # its top, above a part of 4 × 4 × 2 cells on the floor
        from scipy import ndimage
        owner = np.full((22, 22, 16), -1)
        owner[1:21, 1:21, 1:15] = 0
        owner[2:20, 2:20, 2:14] = 1
        owner[8:14, 8:14, 14] = 1
        owner[8:12, 8:12, 2:4] = 0
        column, area, width, depth = sim._open_columns(owner, 1, ndimage)
        self.assertEqual(area.tolist(), [36])
        self.assertAlmostEqual(width[0], 6.0, delta=1.0)
        self.assertEqual(int((column >= 0).sum()), 36 * 13 - 16 * 2)      # down to the first part
        self.assertAlmostEqual(depth[0], 13.0 - 32.0 / 36.0)
        self.assertEqual(int(column[:, :, :14][owner[:, :, :14] != 1].max()), -1)
        # with a part above the hole it no longer opens to the top
        owner[6:16, 6:16, 15] = 0
        self.assertIsNone(sim._open_columns(owner, 1, ndimage))
        # the flow through a round hole of 20 mm above deep, 30 K warmer air: 0.04 · √(g·D⁵·ΔT/T)
        # (near the exchange between two rooms of still air, 0.055, Epstein 1988)
        diameter, mean_k = 0.02, 308.0
        flow = sim._column_flow(30.0, math.pi * diameter ** 2 / 4.0, diameter, 0.05, mean_k) / \
            (sim.AIR_DENSITY * sim.AIR_HEAT_CAPACITY)
        self.assertAlmostEqual(flow / math.sqrt(sim.GRAVITY * diameter ** 5 * 30.0 / mean_k), 0.0417,
                               delta=0.0005)
        # air only 5 mm deep drives less, colder air stays where it is
        self.assertAlmostEqual(sim._column_flow(30.0, 1e-4, diameter, 0.005, mean_k) /
                               sim._column_flow(30.0, 1e-4, diameter, 0.05, mean_k), math.sqrt(0.5))
        self.assertEqual(float(sim._column_flow(-5.0, 1e-4, diameter, 0.05, mean_k)), 0.0)

    def test_air_in_a_cavity(self):
        # between a warm and a cold wall the enclosed air carries more than still air; flow
        # solutions give 4.3 at this size (the constant is fitted to housings, see CAVITY_MIXING)
        self.assertAlmostEqual(cavity_nusselt(48.0, "side"), EXPECTED["fem_cavity_side"], delta=0.2)
        self.assertAlmostEqual(cavity_nusselt(48.0, "below"), EXPECTED["fem_cavity_side"], delta=0.3)
        # warm above cold: the air stays still
        self.assertAlmostEqual(cavity_nusselt(48.0, "above"), 1.0, delta=0.03)

    def test_air_in_a_gap(self):
        # a gap of 6 mm, 40 K warmer below (Ra 760): the air barely moves yet
        moving = cavity_nusselt(6.0, "below", difference=40.0, cell=0.5)
        with mock.patch.object(sim, "CAVITY_MIXING", 0.0):
            still = cavity_nusselt(6.0, "below", difference=40.0, cell=0.5)
        self.assertGreater(moving, still)
        self.assertLess(moving, 1.1 * still)

    def test_heat_balance(self):
        result = solve(BLOCK, "conduction")
        self.assertAlmostEqual(sum(body["convection"] + body["radiation"] for body in result["bodies"]),
                               2.0, delta=0.01)


class Airflow(unittest.TestCase):
    """CFD on coarse grids (30 000 … 60 000 cells)."""

    def check(self, blocks, expected, tolerance=1.0, cells=30000, **settings):
        result = solve(blocks, "airflow", flow_max_cells=cells, **settings)
        self.assertTrue(result["converged"], result["messages"])
        self.assertAlmostEqual(hottest(result), expected, delta=tolerance)
        return result

    def test_cube_natural(self):
        result = self.check(CUBE, EXPECTED["cfd_cube"], radiation=False)
        # the two solvers agree on a simple body
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_cube"], delta=4.0)

    def test_source_on_plastic_block_natural(self):
        result = self.check(SOURCE_ON_PLASTIC, EXPECTED["cfd_source_on_plastic"], tolerance=2.0, cells=60000)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_source_on_plastic"], delta=3.0)

    def test_heat_sink_black(self):
        result = self.check(heat_sink(11, 4.5, "Aluminium Black Anodized"),
                            EXPECTED["cfd_heat_sink_black"], tolerance=2.0, cells=250000)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_heat_sink_black"], delta=5.0)

    def test_closed_housing(self):
        # 128.7 °C on a fine grid (250 000 cells; 129.6 °C with 80 000, 132.9 °C with 30 000).
        # The results once moved by 4 K from grid to grid: the rays of the radiation between
        # the parts went in steps of a cell size and missed thin layers of cells
        result = self.check(HOUSING, EXPECTED["cfd_housing"], tolerance=2.0, cells=60000)
        self.assertGreater(between_parts(result), 0.5)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_housing"], delta=8.0)

    def test_contact_resistance(self):
        result = self.check(CHIP_ON_PLATE, EXPECTED["cfd_contact"], tolerance=2.0, cells=60000,
                            contact=JOINT)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_contact"], delta=3.0)
        self.assertAlmostEqual(result["contacts"][0]["jump"], 11.2, delta=1.0)

    def test_package_on_plate(self):
        # θ board ends at the board: the junction is 1.5 K/W above the plate, as in Conduction.
        # (It once ended at the centre of the package's lowest cells, and half a cell of mould
        # compound came on top: 126.5 °C with these cells.)
        result = package_on_plate("airflow", flow_max_cells=60000)
        junction = result["junctions"][0]
        self.assertAlmostEqual(junction["t_j"], EXPECTED["cfd_package"], delta=2.0)
        self.assertAlmostEqual(junction["t_j"], EXPECTED["fem_package"], delta=3.0)
        self.assertAlmostEqual(junction["t_j"] - junction["t_board"], 1.5 * 4.7, delta=0.7)

    def test_package_on_board(self):
        # a board that conducts poorly gets three cells through its thickness under a heat
        # source: the heat spreads sideways in its upper part. With the board one cell thick
        # it had to cross half the thickness first, and the junction read 175 °C
        study = package_on_board()
        plan = sim.plan_flow_grid(sim.study_jobs(study), dict(study["settings"], flow_max_cells=60000))
        x, _y, z = plan["faces"]
        inside = lambda faces, low, high: int(((faces > low - 1e-6) & (faces < high + 1e-6)).sum()) - 1
        self.assertEqual(inside(z, -0.8, 0.8), 3)
        # so does the package (its top and its face on the board are different cells), and its
        # footprint of 4.9 mm, three cells wide otherwise, gets six: 162 °C without these two.
        # Conduction with fine cells gives 149 °C, Airflow with 500 000 cells 150 °C
        self.assertEqual(inside(z, 0.8, 2.3), 3)
        self.assertEqual(inside(x, -2.45, 2.45), 6)
        self.assertLessEqual(plan["cells"], 60000)
        self.assertGreater(plan["cells"], 0.9 * 60000)        # the cells allowed are used
        study["settings"].update(mode="airflow", flow_max_cells=60000)
        junction = sim.solve_study(study)["junctions"][0]
        self.assertAlmostEqual(junction["t_j"], EXPECTED["cfd_package_board"], delta=2.0)
        # an aluminium board spreads the heat anyway and keeps its one cell
        metal = package_on_board("Aluminium")
        plan = sim.plan_flow_grid(sim.study_jobs(metal), dict(metal["settings"], flow_max_cells=60000))
        z = plan["faces"][2]
        self.assertEqual(int(((z > -0.8 - 1e-6) & (z < 0.8 + 1e-6)).sum()), 2)

    def test_chip_on_board(self):
        # a chip of mould compound with 1 W on FR-4: 121.5 °C with 250 000 cells. One cell
        # through the chip and three across it read 131.9 °C
        result = self.check(CHIP_ON_BOARD, EXPECTED["cfd_chip_on_board"], tolerance=2.0, cells=60000)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_chip_on_board"], delta=4.0)

    def test_stacked_blocks(self):
        result = self.check(STACKED_BLOCKS, EXPECTED["cfd_stack"], tolerance=2.0, cells=60000,
                            contact={"kind": "bonded"})
        self.assertAlmostEqual(abs(result["contacts"][0]["heat"]), EXPECTED["fem_stack_heat"], delta=0.2)

    def test_plate_facing_down(self):
        result = solve(PLATE, "airflow", flow_max_cells=60000, radiation=False,
                       conditions=[("insulated", SIDES + (TOP,), {})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertAlmostEqual(hottest(result) - AMBIENT, EXPECTED["fem_plate_down"], delta=3.0)

    def test_fixed_temperature_faces(self):
        # as in Conduction: the held faces exchange heat with their part only …
        hot, cold, _sides = solve(SLAB, "airflow", flow_max_cells=60000,
                                  conditions=HOT_AND_COLD)["conditions"]
        self.assertAlmostEqual(hot["heat"], -1.36, delta=0.03)
        self.assertAlmostEqual(cold["heat"], 1.36, delta=0.03)
        # … unless the air touches them
        in_air = [(kind, faces, dict(values, in_air=True)) for kind, faces, values in HOT_AND_COLD]
        hot, cold, _sides = solve(SLAB, "airflow", flow_max_cells=60000, conditions=in_air)["conditions"]
        self.assertAlmostEqual(hot["heat"], EXPECTED["fem_hot_face_in_air"], delta=0.4)

    def test_coolant_passage(self):
        result = coolant_passage("airflow", flow_max_cells=60000)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_coolant_passage"], delta=1.5)
        # the heat the coolant takes stands with its face condition
        self.assertAlmostEqual(result["conditions"][0]["heat"], 19.8, delta=0.3)

    def test_bath_in_a_cup(self):
        # water in the aluminium cup of 40 mm with 5 W. The solver follows the water vapour in
        # the air, and what evaporates is what the air carries off. Filled to the rim that is
        # 2.44 W, and the water reads 56.4 °C. Under a plastic lid 10 mm above the water with
        # a hole of 10 mm, 1.18 W evaporate: 0.85 W leave through the hole and 0.34 W condense
        # on the lid, which is colder than the water, and hand it their heat of evaporation;
        # the water reads 71.5 °C. Under a closed lid no vapour leaves: the 0.47 W that
        # evaporate all condense on the lid, and the water reads 79.7 °C. (The solver took the
        # evaporation of a free plate of the size of the surface, whatever stood around the
        # water: 2.62 W and 54.7 °C to the rim, 2.66 W and 54.9 °C under the lid with the hole.
        # Then it followed the vapour, but not what condenses: 0.91 W and 72.2 °C with the
        # hole, nothing and 81.5 °C under the closed lid.)
        def lid(hole):
            if not hole:
                return [((40, 40, 3), (0, 0, 21.5), 0.0, "ABS")]
            side = (40 - hole) / 2.0
            return [((40, side, 3), (0, sign * (hole + side) / 2.0, 21.5), 0.0, "ABS") for sign in (-1, 1)] + \
                [((side, hole, 3), (sign * (hole + side) / 2.0, 0, 21.5), 0.0, "ABS") for sign in (-1, 1)]

        def run(extra, fill):
            result = solve(cup(40, 40, 40, 3, 5.0) + extra, "airflow", flow_max_cells=60000,
                           conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": fill,
                                                         "evaporation": True})])
            self.assertTrue(result["converged"], result["messages"])
            self.assertLess(abs(result["balance_error"]), 0.005)
            # the air above these comes to rest (see test_bath_deep_in_a_cup)
            self.assertFalse(any("does not come to rest" in message for message in result["messages"]))
            return result, result["liquids"][0]

        result, bath = run([], 20.0)
        self.assertAlmostEqual(bath["t_liquid"], 57.0, delta=1.0)
        self.assertAlmostEqual(bath["evaporation"], 2.38, delta=0.15)
        self.assertFalse(any("closed container" in line for line in result["summary"]))
        self.assertTrue(any(f"evaporation {bath['evaporation']:.4g} W" in line for line in result["summary"]))
        # what the water takes from its walls leaves by convection, evaporation and radiation
        self.assertGreater(bath["radiation"], 0.1)
        self.assertAlmostEqual(bath["heat"], bath["to_air"] + bath["evaporation"] + bath["radiation"], delta=1e-6)
        self.assertTrue(any(f"radiation {bath['radiation']:.4g} W" in line for line in result["summary"]))
        self.assertEqual(bath["condensed"], 0.0)
        self.assertEqual(result["condensation"], [])
        result, bath = run(lid(10.0), 10.0)
        self.assertAlmostEqual(bath["t_liquid"], 72.1, delta=1.5)
        self.assertAlmostEqual(bath["evaporation"], 1.11, delta=0.15)
        self.assertAlmostEqual(bath["condensed"], 0.33, delta=0.1)
        self.assertAlmostEqual(bath["heat"], bath["to_air"] + bath["evaporation"] + bath["radiation"], delta=1e-6)
        # the four parts of the lid take what condenses, and the liquid's line says so
        self.assertEqual(sorted(entry["name"] for entry in result["condensation"]), ["B5", "B6", "B7", "B8"])
        self.assertAlmostEqual(sum(entry["heat"] for entry in result["condensation"]), bath["condensed"],
                               delta=0.02 * bath["condensed"])
        self.assertTrue(any(f"evaporation {bath['evaporation']:.4g} W (of which {bath['condensed']:.4g} W "
                            "condense on the parts around the air above it)" in line for line in result["summary"]))
        result, bath = run(lid(0.0), 10.0)
        self.assertAlmostEqual(bath["t_liquid"], 79.8, delta=1.0)
        self.assertAlmostEqual(bath["evaporation"], 0.44, delta=0.08)
        # (by the bookkeeping: what the faces of a closed space receive is tied to what its
        # liquids give off)
        self.assertAlmostEqual(bath["condensed"], bath["evaporation"], delta=0.01 * bath["evaporation"])
        self.assertEqual([entry["name"] for entry in result["condensation"]], ["B5"])
        self.assertTrue(any(line.startswith(f"Condensation: {bath['condensed']:.4g} W of the vapour condense "
                                            "on parts") for line in result["summary"]))
        # (what condenses stays in the model: no heat leaves with the liquid)
        self.assertFalse(any("liquids" in line for line in result["summary"] if line.startswith("Heat balance")))

    def test_bath_deep_in_a_cup(self):
        # water 30 mm below the rim of the cup: the air above it is exchanged in bursts and does
        # not come to rest. A run for the steady state goes on with the mean of what the air
        # took off as vapour, and says so. Here after 220 iterations, to keep the test short:
        # in the last 73 of them the air took off between 93 and 106 % of the mean (in a run
        # that settles, within 1 %), and the water reads 59.4 °C; after 800 iterations 59.9 °C
        # with 86 to 118 %.
        result = solve(cup(40, 40, 40, 3, 5.0), "airflow", flow_max_cells=60000, flow_iterations=220,
                       conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": -10.0,
                                                     "evaporation": True})])
        notes = [message for message in result["messages"] if "does not come to rest" in message]
        self.assertEqual(len(notes), 1, result["messages"])
        self.assertIn("The air above the liquid '", notes[0])
        self.assertIn("over the last 73 iterations", notes[0])
        self.assertFalse(result["converged"])
        self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 60.3, delta=2.0)
        self.assertLess(abs(result["balance_error"]), 0.005)

    def test_bath_over_time(self):
        # the cup with water to the rim over 30 minutes, from the temperature of the room: the
        # water reads 48.1 °C by then; of the 5 W, 1.51 W evaporate and 1.37 W still warm the
        # water. (A run over time with a liquid in a container stopped with an error, and so
        # did one with a thermostat: the loop over the wetted faces of the liquid went under
        # the name of the list of the heat sources, which is read again in every time step.)
        result = solve(cup(40, 40, 40, 3, 5.0), "airflow", flow_max_cells=20000, analysis="transient",
                       duration_s=1800.0, time_steps=6,
                       conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 20.0,
                                                     "evaporation": True})])
        bath = result["liquids"][0]
        self.assertAlmostEqual(bath["t_liquid"], 48.2, delta=1.5)
        self.assertAlmostEqual(bath["evaporation"], 1.46, delta=0.2)
        self.assertAlmostEqual(bath["stored"], 1.40, delta=0.25)
        self.assertLess(abs(result["balance_error"]), 0.005)
        self.assertTrue(any("still warming it" in line for line in result["summary"]))

    def test_bath_in_a_sealed_box(self):
        # no side of the air box is open, and three of them are walls held at the temperature
        # of the room: the vapour condenses on them and leaves the air box so, 2.72 W of the
        # 5 W, and the water reads 63.4 °C. (Nothing evaporated in a sealed air box, as in a
        # closed container: 104 °C. Before that the vapour was solved in the sealed air without
        # a way out: with two sides of symmetry the run stopped with an error, with walls all
        # round it did not settle.)
        sides = {"-X": "symmetry", "-Y": "symmetry", "+X": "wall_fixed", "+Y": "wall_fixed",
                 "-Z": "wall_fixed", "+Z": "wall"}
        result = solve(cup(40, 40, 40, 3, 5.0), "airflow", flow_max_cells=20000, flow_sides=sides,
                       flow_space=30.0, flow_below=20.0, flow_above=40.0,
                       conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0,
                                                     "evaporation": True})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.005)
        bath = result["liquids"][0]
        self.assertAlmostEqual(bath["evaporation"], 2.65, delta=0.3)
        self.assertAlmostEqual(bath["t_liquid"], 64.4, delta=1.5)
        self.assertFalse(any("does not come to rest" in message for message in result["messages"]))
        # its heat of evaporation leaves through the walls: named, and counted with their heat
        # (with the walls as the only place for the vapour, the next line holds by the
        # bookkeeping; the heat balance above is what ties it to the 5 W)
        walls = [entry for entry in result["condensation"] if entry.get("leaves")]
        self.assertEqual(len(walls), 1)
        self.assertAlmostEqual(walls[0]["heat"], bath["evaporation"] - bath["condensed"], delta=0.05)
        self.assertTrue(any(line.startswith("Condensation: ") and "where their heat of evaporation leaves" in line
                            for line in result["summary"]))
        self.assertFalse(any("liquids" in line for line in result["summary"] if line.startswith("Heat balance")))

    def test_vapour_between_plates(self):
        # a sealed cell: water on a floor held at 40 °C under a lid held at 30 °C, 6 mm of
        # still air between them and walls of a foam that conducts next to nothing. The vapour
        # diffuses from the water to the lid and condenses there. The exact solution in one
        # dimension, for the water at its 39.38 °C: 0.2105 W of latent heat and 0.0366 W by
        # conduction: the air cannot pass the water nor the lid, so the vapour that diffuses
        # takes the mixture along (Stefan flow, the logarithm in vapour_cell_exact). The
        # walls take 1.4 % of the vapour, whose heat warms the air beside them. The solver:
        # 0.2119 and 0.0353 W. (Without that flow, which the solver did not count at first:
        # 0.2034 and 0.0367 W in one dimension at 39.40 °C, 0.2048 and 0.0353 W by the series
        # solution with such walls, and 0.2047 and 0.0354 W in the solver.)
        result = vapour_cell("airflow", 40.0, 30.0, 6.0)
        bath = result["liquids"][0]
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.001)
        sensible, latent = vapour_cell_exact(bath["t_liquid"], 30.0, 6.0)
        self.assertAlmostEqual(bath["t_liquid"], 39.38, delta=0.05)
        self.assertAlmostEqual(bath["evaporation"] / latent, 1.0064, delta=0.01)
        self.assertAlmostEqual(bath["to_air"] / sensible, 0.965, delta=0.015)
        self.assertAlmostEqual((bath["evaporation"] + bath["to_air"]) / (latent + sensible), 1.0, delta=0.003)
        # all of it condenses, nearly all on the lid (in a closed space the first of these
        # holds by the bookkeeping), and leaves through the held top of the lid with what the
        # air conducts: what enters at the floor
        self.assertAlmostEqual(bath["condensed"], bath["evaporation"], delta=1e-3 * bath["evaporation"])
        self.assertEqual(result["condensation"][0]["name"], "Lid")
        self.assertGreater(result["condensation"][0]["heat"], 0.98 * bath["condensed"])
        held = {entry["name"]: entry["heat"] for entry in result["conditions"] if entry["kind"] == "fixed"}
        self.assertAlmostEqual(held["Cold"], -held["Warm"], delta=0.002)
        self.assertAlmostEqual(held["Cold"], bath["evaporation"] + bath["to_air"], delta=0.03)
        # the lid held on its underside, which the air of the cell touches: the vapour
        # condenses on the held face, and its heat leaves the model there
        inside = vapour_cell("airflow", 40.0, 30.0, 6.0, held_inside=True)
        self.assertTrue(inside["converged"], inside["messages"])
        self.assertLess(abs(inside["balance_error"]), 0.001)
        wet = inside["liquids"][0]
        self.assertAlmostEqual(wet["evaporation"], bath["evaporation"], delta=0.01)
        leaves = [entry for entry in inside["condensation"] if entry.get("leaves")]
        self.assertEqual([entry["name"] for entry in leaves], ["the held face 'Cold'"])
        self.assertGreater(leaves[0]["heat"], 0.95 * wet["evaporation"])
        self.assertLess(wet["condensed"], 0.05 * wet["evaporation"])
        self.assertTrue(any(line.startswith("Condensation: ") and "on the held face 'Cold', where their heat of "
                            "evaporation leaves" in line for line in inside["summary"]))
        # a sealed space knows nothing of the air of the room: with the lid at 5 °C, below
        # the dew point of a room of 25 °C (13.9 °C), 0.097 W condense, as in a room of 5 °C.
        # (The vapour counts above that of the room and was cut off there: 0.055 W.)
        cold = vapour_cell("airflow", 20.0, 5.0, 6.0, ambient_c=25.0)
        self.assertTrue(cold["converged"], cold["messages"])
        bath = cold["liquids"][0]
        self.assertAlmostEqual(bath["evaporation"] / vapour_cell_exact(bath["t_liquid"], 5.0, 6.0)[1], 1.03,
                               delta=0.02)
        # water with glycol at 70 °C under a lid at 60 °C: the air at its surface holds 0.65 of
        # the vapour of water, still more than saturated air at the lid, and 0.0778 W condense
        # whatever the room (one dimension, at its 69.54 °C: 0.0780 W; 0.0693 W for 0.0694 W
        # while the flow that the evaporation drives was not counted). (Counted above the
        # vapour of the room, the mixture gave off 0.10 W in a room of 25 °C and 0.27 W in
        # one of 60 °C.)
        mixed = [vapour_cell("airflow", 70.0, 60.0, 6.0, fluid="Water–glycol 50 %", ambient_c=room)
                 for room in (60.0, 25.0)]
        for run in mixed:
            self.assertTrue(run["converged"], run["messages"])
        glycol = mixed[0]["liquids"][0]
        self.assertAlmostEqual(glycol["evaporation"] / vapour_cell_exact(glycol["t_liquid"], 60.0, 6.0, share=0.65)[1],
                               1.0, delta=0.01)
        self.assertAlmostEqual(mixed[1]["liquids"][0]["evaporation"], mixed[0]["liquids"][0]["evaporation"],
                               delta=0.001)
        # hot water, floor at 80 °C under a lid at 60 °C: the flow that the evaporation drives
        # carries a fifth of the vapour. 2.464 W at 76.9 °C, 1.001 of the exact solution and
        # 1.29 times the one without that flow (which was not counted: 1.994 W at 77.4 °C,
        # 1.001 of the solution without it). And 4.27 W, 0.999, with 90 and 70 °C, 6.07 W,
        # 0.995, with 97 and 80 °C: 1.54 and 2.03 times.
        hot = vapour_cell("airflow", 80.0, 60.0, 6.0)
        self.assertTrue(hot["converged"], hot["messages"])
        bath = hot["liquids"][0]
        self.assertAlmostEqual(bath["evaporation"] / vapour_cell_exact(bath["t_liquid"], 60.0, 6.0)[1], 1.0, delta=0.01)
        self.assertGreater(bath["evaporation"], 1.25 * vapour_cell_exact(bath["t_liquid"], 60.0, 6.0, stefan=False)[1])
        # nothing evaporates under a lid that is warmer than the water, and the line says why
        warm = vapour_cell("airflow", 30.0, 40.0, 6.0)
        self.assertTrue(warm["converged"], warm["messages"])
        self.assertLess(abs(warm["liquids"][0]["evaporation"]), 1e-6)
        self.assertEqual(warm["condensation"], [])
        self.assertTrue(any("evaporation 0 W (none: no vapour leaves a closed container, and nothing in it is "
                            "cold enough for the vapour to condense on it)" in line for line in warm["summary"]))

    def test_flow_driven_by_evaporation(self):
        # the tray of the Conduction test of this name, its floor held at 45, 60 and 72 °C:
        # 1.211, 3.332 and 6.774 W at 44.0, 58.0 and 68.8 °C. The vapour that leaves takes
        # the air at the surface along (Stefan flow), so the level that drives it is
        # ln((1 − W_room) / (1 − W_s)): per unit of it the surface gives 24.27, 28.15 and
        # 30.63 W, what it gave per unit of W_s − W_room while that flow was not counted
        # (24.25, 28.11 and 30.53 W: 1.170, 3.122 and 6.073 W at 44.0, 58.1 and 69.1 °C).
        # That is 1.036, 1.073 and 1.130 times as much at the same temperature.
        room = float(sim._vapour_room(25.0))
        for held, per_level in ((45.0, 24.25), (60.0, 28.11), (72.0, 30.53)):
            result = solve(cup(40, 40, 20, 3, 0.0), "airflow", flow_max_cells=20000, conditions=[
                ("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True}),
                ("fixed", (BOTTOM,), {"temperature_c": held})])
            self.assertTrue(result["converged"], result["messages"])
            self.assertLess(abs(result["balance_error"]), 0.001)
            bath = result["liquids"][0]
            level = math.log((1.0 - room) / (1.0 - saturated_vapour(bath["t_liquid"])))
            self.assertAlmostEqual(bath["evaporation"] / level, per_level, delta=0.01 * per_level)

    def test_hot_bath_in_a_housing(self):
        # a cup with 10 W in a closed plastic housing, the water 2 mm below its rim, under a
        # plastic plate 2 mm above the rim (the Conduction test of this name, 96.0 °C): with
        # the flow that the evaporation drives the vapour carries 7.45 W out of the layer
        # below the plate at 97.8 °C, below the boiling point. (Without that flow, which was
        # not counted: 2.78 W at 149.9 °C, with the warning that boiling is not modelled.)
        housing = [((84, 64, 2), (0, 0, -31), 0.0, "ABS"), ((84, 64, 2), (0, 0, 41), 0.0, "ABS"),
                   ((2, 64, 70), (-41, 0, 5), 0.0, "ABS"), ((2, 64, 70), (41, 0, 5), 0.0, "ABS"),
                   ((80, 2, 70), (0, -31, 5), 0.0, "ABS"), ((80, 2, 70), (0, 31, 5), 0.0, "ABS")]
        result = solve(cup(40, 40, 40, 3, 10.0) + housing + [((40, 40, 2), (0, 0, 23.0), 0.0, "ABS")], "airflow",
                       flow_max_cells=20000, flow_space=20.0, flow_above=40.0, flow_below=15.0, conditions=[
                           ("bath", (TOP,), {"fill_auto": False, "fill_z": 18.0, "evaporation": True})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.001)
        self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 97.8, delta=1.0)
        self.assertAlmostEqual(result["liquids"][0]["evaporation"], 7.45, delta=0.3)
        # an open cup, full to the rim, with 40 W: 92.1 °C (114.4 °C); Conduction 93.2 °C
        result = solve(cup(40, 40, 40, 3, 40.0), "airflow", flow_max_cells=20000, conditions=[
            ("bath", (TOP,), {"fill_auto": False, "fill_z": 20.0, "evaporation": True})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.001)
        self.assertAlmostEqual(result["liquids"][0]["t_liquid"], 92.1, delta=1.0)

    def test_baths_in_one_closed_container(self):
        # a closed plastic container with a partition that ends below the lid: water over a
        # floor with 5 W on one side, over an unheated floor on the other. All that evaporates
        # condenses: 2.21 W leave the warm water (68 °C), 2.20 W of them go to the parts and
        # 0.01 W to the cool water (47 °C), which gives off none, and the liquids' figures add
        # up to the line Condensation. (While the flow that the evaporation drives was not
        # counted, the cool water gave off 0.01 W itself, of the 2.13 W in all.) (Shared by
        # the vapour of each in the air, the cool water was credited with 0.31 W, which its
        # 0.01 W of evaporation cut off: 0.30 W of the 2.13 W belonged to no liquid.)
        blocks = [((38.5, 34, 3), (-20.75, 0, -18.5), 5.0, "Aluminium"), ((38.5, 34, 3), (20.75, 0, -18.5), 0.0, "Aluminium"),
                  ((3, 34, 25), (0, 0, -7.5), 0.0, "ABS"),
                  ((3, 34, 40), (-41.5, 0, 0), 0.0, "ABS"), ((3, 34, 40), (41.5, 0, 0), 0.0, "ABS"),
                  ((86, 3, 40), (0, -18.5, 0), 0.0, "ABS"), ((86, 3, 40), (0, 18.5, 0), 0.0, "ABS"),
                  ((86, 40, 3), (0, 0, 21.5), 0.0, "ABS")]
        result = solve(blocks, "airflow", flow_max_cells=20000,
                       conditions=[("bath", (face,), {"fill_auto": False, "fill_z": 0.0, "evaporation": True})
                                   for face in (TOP, (1, TOP))])
        self.assertTrue(result["converged"], result["messages"])
        warm, cool = result["liquids"]
        on_parts = sum(entry["heat"] for entry in result["condensation"])
        self.assertGreater(warm["t_liquid"], cool["t_liquid"] + 10.0)
        self.assertAlmostEqual(on_parts, warm["evaporation"] + cool["evaporation"], delta=0.01 * on_parts)
        self.assertAlmostEqual(warm["condensed"], warm["evaporation"], delta=0.01 * warm["evaporation"])
        self.assertAlmostEqual(warm["condensed"] + cool["condensed"], on_parts, delta=0.01 * on_parts)

    def test_bath_over_two_air_spaces(self):
        # one bath condition over two cups with 5 W each: one closed by its own lid, the other
        # open under an aluminium plate 3 mm above its rim, where a third cup with a bath of
        # its own stands beside it. The first liquid lies under two air spaces, the closed cup
        # and the open air. Of its vapour 0.70 W condense on the lid and 0.99 W on the plate,
        # of the other liquid's 1.64 W on the plate, and the liquids' figures add up to the
        # line Condensation, whichever of the two cups comes first along x. (The air space of
        # a liquid was that of its first cell: the 0.66 W on the lid belonged to no liquid,
        # and in the mirror image of the model the first liquid read 1.85 W for 1.62 W.)
        def shifted(blocks, dx):
            return [(size, (at[0] + dx, at[1], at[2]), power, material) for size, at, power, material in blocks]

        found = []
        for side in (1.0, -1.0):
            blocks = shifted(cup(40, 40, 40, 3, 5.0), -70.0 * side) + cup(40, 40, 40, 3, 5.0) + \
                shifted(cup(40, 40, 40, 3, 5.0) + [((40, 40, 3), (0, 0, 21.5), 0.0, "ABS")], 70.0 * side) + \
                [((150, 60, 3), (-35.0 * side, 0, 24.5), 0.0, "Aluminium")]
            result = solve(blocks, "airflow", flow_max_cells=20000, flow_space=25.0, flow_above=60.0, flow_below=15.0,
                           conditions=[("bath", (TOP, (10, TOP)), {"fill_auto": False, "fill_z": 10.0, "evaporation": True}),
                                       ("bath", ((5, TOP),), {"fill_auto": False, "fill_z": 20.0, "evaporation": True})])
            self.assertTrue(result["converged"], result["messages"])
            parts = {entry["name"]: entry["heat"] for entry in result["condensation"]}
            self.assertEqual(sorted(parts), ["B15", "B16"])
            double, single = result["liquids"]
            self.assertAlmostEqual(double["condensed"] + single["condensed"], sum(parts.values()),
                                   delta=0.01 * sum(parts.values()))
            # (the lid is reached by the vapour of its own cup alone)
            self.assertGreater(double["condensed"], parts["B15"] + 0.5)
            self.assertLess(double["condensed"], double["evaporation"])
            found.append((double["condensed"], single["condensed"]))
        self.assertAlmostEqual(found[0][0], found[1][0], delta=0.05 * found[0][0])
        self.assertAlmostEqual(found[0][1], found[1][1], delta=0.05 * found[0][1])

    def test_bath_that_gives_and_takes_vapour(self):
        # one bath condition over a cup with 5 W closed by its own lid and over the unheated
        # side of a closed container, whose floor is held at 10 °C; a second liquid with 5 W
        # on the other side of that container. The first liquid gives off 0.74 W under the lid
        # of its cup, all of which condense on that lid, and takes 0.31 W of the vapour of
        # the second one in the container: its evaporation reads the 0.43 W left, and its
        # figure for the condensation the 0.74 W on its lid. (Limited to its evaporation over
        # all its surfaces it read 0.40 W, and the liquids' figures were 0.30 W short of the
        # line Condensation.)
        bath = {"fill_auto": False, "fill_z": 0.0, "evaporation": True}

        def run(in_cup, in_container):
            blocks = [((38.5, 34, 3), (-20.75, 0, -18.5), 0.0, "Aluminium"),
                      ((38.5, 34, 3), (20.75, 0, -18.5), in_container, "Aluminium"),
                      ((3, 34, 25), (0, 0, -7.5), 0.0, "ABS"),
                      ((3, 34, 40), (-41.5, 0, 0), 0.0, "ABS"), ((3, 34, 40), (41.5, 0, 0), 0.0, "ABS"),
                      ((86, 3, 40), (0, -18.5, 0), 0.0, "ABS"), ((86, 3, 40), (0, 18.5, 0), 0.0, "ABS"),
                      ((86, 40, 3), (0, 0, 21.5), 0.0, "ABS")] + \
                [(size, (at[0] - 110.0, at[1], at[2]), power, material)
                 for size, at, power, material in cup(40, 40, 40, 3, in_cup)] + \
                [((40, 40, 3), (-110.0, 0, 21.5), 0.0, "ABS")]
            return solve(blocks, "airflow", flow_max_cells=20000, flow_space=25.0, flow_above=60.0, flow_below=15.0,
                         conditions=[("bath", (TOP, (8, TOP)), dict(bath)), ("bath", ((1, TOP),), dict(bath)),
                                     ("fixed", ((0, BOTTOM),), {"temperature_c": 10.0})])

        result = run(5.0, 5.0)
        self.assertTrue(result["converged"], result["messages"])
        parts = {entry["name"]: entry["heat"] for entry in result["condensation"]}
        double, single = result["liquids"]
        self.assertAlmostEqual(double["condensed"], parts["B13"], delta=0.01 * parts["B13"])
        self.assertGreater(double["condensed"], double["evaporation"] + 0.2)
        self.assertGreater(double["evaporation"], 0.2)
        self.assertAlmostEqual(double["condensed"] + single["condensed"], sum(parts.values()),
                               delta=0.01 * sum(parts.values()))
        line = next(text for text in result["summary"] if text.startswith("Liquid bath 'C0'"))
        self.assertIn("W given off, of which", line)
        self.assertIn("of the vapour of a warmer liquid that it takes", line)
        # with 2 W in the cup and 8 W in the container it takes more than it gives off (0.85
        # against 0.18 W): the line names the condensation left, and still both parts of it.
        # (It gave the net and the 0.18 W on the lid only.)
        result = run(2.0, 8.0)
        double = result["liquids"][0]
        self.assertLess(double["evaporation"], -0.2)
        self.assertGreater(double["condensed"], 0.1)
        line = next(text for text in result["summary"] if text.startswith("Liquid bath 'C0'"))
        self.assertIn("condensation ", line)
        self.assertIn("W given off, of which", line)
        self.assertIn("of the vapour of a warmer liquid that it takes", line)

    def test_baths_under_a_lid_and_open(self):
        # two cups in one room, 70 mm apart: one with 1 W under a plastic lid with a hole of
        # 10 mm, the water 10 mm below it, the other with 10 W, open and filled to the rim.
        # The vapour of the open cup rises past the other: what condenses on that lid, 0.06 W,
        # is vapour of the cup below it. (The air of the room is one air space, and the
        # liquids of a space shared its condensation by what each gives off: the open cup was
        # credited with 0.060 W of the 0.061 W.)
        def shifted(blocks, dx):
            return [(size, (at[0] + dx, at[1], at[2]), power, material) for size, at, power, material in blocks]

        side = 15.0
        lid = [((40, side, 3), (0, sign * 12.5, 21.5), 0.0, "ABS") for sign in (-1, 1)] + \
            [((side, 10, 3), (sign * 12.5, 0, 21.5), 0.0, "ABS") for sign in (-1, 1)]
        blocks = shifted(cup(40, 40, 40, 3, 1.0) + lid, -35.0) + shifted(cup(40, 40, 40, 3, 10.0), 35.0)
        result = solve(blocks, "airflow", flow_max_cells=20000, conditions=[
            ("bath", ((0, TOP),), {"fill_auto": False, "fill_z": 10.0, "evaporation": True}),
            ("bath", ((9, TOP),), {"fill_auto": False, "fill_z": 20.0, "evaporation": True})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.005)
        covered, free = result["liquids"]
        on_lid = sum(entry["heat"] for entry in result["condensation"])
        self.assertEqual(sorted(entry["name"] for entry in result["condensation"]), ["B5", "B6", "B7", "B8"])
        self.assertGreater(on_lid, 0.03)
        self.assertAlmostEqual(covered["condensed"], on_lid, delta=0.1 * on_lid)
        self.assertLess(free["condensed"], 0.1 * on_lid)
        self.assertGreater(free["evaporation"], 5.0)

    def test_bath_under_a_lid_over_time(self):
        # the cup under the closed plastic lid, the water starting at 80 °C, over an hour in
        # 12 steps: the vapour condenses on the lid, which warms from 25 °C to 73 °C, and
        # every step but the first settles. (The level that the liquid evaporates against
        # swung on within each step: 8 of 12 steps did not settle and the run ended as not
        # converged; before the level was damped at all, the heat balance was off by 2 %.)
        result = solve(cup(40, 40, 40, 3, 5.0) + [((40, 40, 3), (0, 0, 21.5), 0.0, "ABS")], "airflow",
                       flow_max_cells=20000, analysis="transient", duration_s=3600.0, time_steps=12,
                       conditions=[("bath", (TOP,), {"fill_auto": False, "fill_z": 10.0, "evaporation": True,
                                                     "bath_start_auto": False, "bath_c": 80.0})])
        self.assertTrue(result["converged"], result["messages"])
        self.assertLess(abs(result["balance_error"]), 0.002)
        self.assertFalse(any(message.startswith("⚠") and "time steps" in message for message in result["messages"]))
        bath = result["liquids"][0]
        self.assertAlmostEqual(bath["t_liquid"], 80.9, delta=1.0)
        self.assertAlmostEqual(bath["condensed"], bath["evaporation"], delta=0.02 * bath["evaporation"])
        self.assertAlmostEqual(bath["evaporation"], 0.52, delta=0.1)
        names = [body["name"] for body in result["bodies"]]
        lid_series = result["series"]["mean"][names.index("B5")]
        self.assertAlmostEqual(lid_series[-1], 72.9, delta=1.5)
        self.assertTrue(all(later > earlier - 0.05 for earlier, later in zip(lid_series, lid_series[1:])))

    def test_liquid_flow_over_time(self):
        # the water in the cup over 30 minutes, once well mixed and once with its flow solved:
        # both store the heat of water and read 55.0 °C. (The solved liquid took the heat
        # capacity of air for its cp and read 76.6 °C.)
        def run(**model):
            result = solve(cup(40, 40, 40, 3, 5.0), "airflow", flow_max_cells=20000, radiation=False,
                           analysis="transient", duration_s=1800.0, time_steps=6,
                           conditions=[("bath", (TOP,), dict({"fill_auto": False, "fill_z": 20.0,
                                                              "evaporation": False}, **model))])
            return result["liquids"][0]

        mixed, solved = run(), run(liquid_model="flow")
        self.assertAlmostEqual(mixed["t_liquid"], 55.0, delta=1.5)
        self.assertAlmostEqual(solved["t_liquid"], mixed["t_liquid"], delta=1.5)

    def test_plate_in_air_stream(self):
        # flat plate in laminar flow, 5 m/s over 100 mm: h = 27.4 W/m²K, 8.9 K above ambient.
        # (The turbulent model once cooled it to 0.5 K above ambient; a frozen flow solve
        # left a block in 1 m/s 36 K too hot.)
        result = self.check(PLATE, EXPECTED["cfd_plate_5ms"], cells=60000, radiation=False,
                            flow_sides=INLET, inlet_speed=5.0)
        self.assertAlmostEqual(hottest(result) - AMBIENT, 8.9, delta=2.0)

    def test_block_with_fan(self):
        # 10 m³/h through a 40 mm fan is 2.2 m/s: a flat-plate estimate gives about 15 K
        result = self.check(BLOCK, EXPECTED["cfd_block_fan"], cells=60000, radiation=False,
                            fan={"flow_m3h": 10.0})
        self.assertAlmostEqual(hottest(result) - AMBIENT, 15.0, delta=5.0)

    def test_block_with_fan_on_curve(self):
        # the working point lies on the straight fan curve from 30 Pa to 15 m³/h
        result = self.check(BLOCK, EXPECTED["cfd_block_fan_curve"], cells=60000, radiation=False,
                            fan={"flow_mode": "curve", "max_m3h": 15.0, "max_pa": 30.0})
        text = " ".join(result["summary"]).split("Fan: ")[1]           # "11.5 m³/h at 7 Pa"
        flow = float(text.split(" m³/h")[0])
        pressure = float(text.split(" at ")[1].split(" Pa")[0])
        self.assertAlmostEqual(pressure, 30.0 * (1.0 - flow / 15.0), delta=1.0)


def colebrook(reynolds):
    """Darcy friction factor of a smooth pipe."""
    f = 0.02
    for _ in range(50):
        f = (-2.0 * math.log10(2.51 / (reynolds * math.sqrt(f)))) ** -2
    return f


def gnielinski(reynolds, prandtl=0.71):
    f = (0.79 * math.log(reynolds) - 1.64) ** -2
    return (f / 8.0) * (reynolds - 1000.0) * prandtl / (1.0 + 12.7 * math.sqrt(f / 8.0) * (prandtl ** (2.0 / 3.0) - 1.0))


def duct(speed, model, gap=20.0, length=1000.0, cell=2.0, power=2.0):
    """Air between two heated plates `gap` mm apart (one cell wide, symmetry on the sides): the
    result, the Reynolds number on the hydraulic diameter 2 · gap, the Darcy friction factor
    over the last 100 mm before the outlet region and the Nusselt number 100 mm before the end."""
    wall = 2.0
    blocks = [((length, cell, wall), (0, 0, sign * (gap + wall) / 2.0), power, "Aluminium") for sign in (-1, 1)]
    sides = {"-X": "inlet", "+X": "open", "-Y": "symmetry", "+Y": "symmetry", "-Z": "symmetry", "+Z": "symmetry"}
    result = solve(blocks, "airflow", flow_sides=sides, inlet_speed=speed, flow_cell_mm=cell,
                   radiation=False, turbulence=model, flow_iterations=1500)
    grid = result["grid"]
    shape, x, z = grid["shape"], grid["xc"], grid["zc"]
    pressure = result["pressure"].reshape(shape)[:, 0, :]
    temperature = result["cell_temperature"].reshape(shape)[:, 0, :]
    u = result["velocity"].reshape(shape + (3,))[:, 0, :, 0]
    solid = grid["solid"].reshape(shape)[:, 0, :]
    inside = np.abs(z) < gap / 2.0
    rho, nu, cp, k = 1.184, 1.562e-5, 1006.0, 0.0259
    dh = 2.0 * gap / 1000.0

    def at(position):
        return int(np.argmin(np.abs(x - position)))

    def bulk(i):
        return float((u[i, inside] * temperature[i, inside]).sum() / u[i, inside].sum())
    mean = float(u[at(0.0), inside].mean())
    first, last = at(length / 2.0 - 120.0), at(length / 2.0 - 20.0)
    drop = float(pressure[first, inside].mean() - pressure[last, inside].mean())
    friction = drop / ((x[last] - x[first]) / 1000.0 / dh * 0.5 * rho * mean ** 2)
    station, before, after = at(length / 2.0 - 100.0), at(length / 2.0 - 150.0), at(length / 2.0 - 50.0)
    flux = rho * cp * mean * gap / 1000.0 * (bulk(after) - bulk(before)) / ((x[after] - x[before]) / 1000.0) / 2.0
    wall_t = float(temperature[station, solid[station]].mean())
    nusselt = flux / (wall_t - bulk(station)) * dh / k
    return result, mean * dh / nu, friction, nusselt


def water_channel(lpm, model="auto", length=160.0, side=20.8, hole=8.0, power=200.0, cell=1.6):
    """An aluminium block with a square water channel through it (flow solved): the result and
    the liquid's entry of it."""
    import manifold3d as m3
    solid = m3.Manifold.cube([length, side, side], True) - m3.Manifold.cube([length + 2.0, hole, hole], True)
    mesh = solid.to_mesh()
    vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    triangles = np.asarray(mesh.tri_verts).astype(int)
    faces = sim.segment_faces(vertices.tolist(), [tuple(t) for t in triangles])
    study = sim.study_new()
    body = sim.thermal_body("Block", vertices.tolist(), [tuple(int(i) for i in t) for t in triangles],
                            faces, material="Aluminium", power_w=power)
    component = sim.cad.assembly_add_component(study, "Block", "block", [body],
                                               shape={"size": [length, side, side]}, source="test")
    body["name"] = component["name"]
    component["pivot"], component["position"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    walls = []
    for index, face in enumerate(faces):
        corner = vertices[triangles[face["tris"][0]]]
        normal = np.cross(corner[1] - corner[0], corner[2] - corner[0])
        centre = corner.mean(0)
        if abs(normal[0]) < 1e-9 and max(abs(centre[1]), abs(centre[2])) < hole / 2.0 + 1e-6:
            walls.append(index)
    channel = sim.condition_new("coolant", "Channel")
    channel.update(faces=[{"component": component["name"], "body": 0, "face": i} for i in walls],
                   liquid_model="flow", flow_lpm=lpm, fluid="Water", inlet_c=20.0)
    study.setdefault("conditions", []).append(channel)
    study["settings"].update(mode="airflow", flow_cell_mm=cell, radiation=False, turbulence=model,
                             flow_sides={name: "symmetry" for name in sim.FLOW_SIDES})
    result = sim.solve_study(study)
    return result, result["liquids"][0]


class Turbulence(unittest.TestCase):
    """k-ω SST with wall functions (Phase 8a): a plane duct on ten cells across. The friction is
    measured against Colebrook's smooth-pipe law with the hydraulic diameter (published values
    for plane channels, Dean 1978, lie about 9 % above it), the heat transfer against Gnielinski."""

    def check(self, speed, model="sst"):
        result, reynolds, friction, nusselt = duct(speed, model)
        self.assertTrue(result["converged"], result["messages"])
        self.assertIn("k-ω SST", " ".join(result["summary"]))
        low, _middle, high = result["turbulence"]["y_plus_range"]
        self.assertGreater(low, 30.0)                     # the wall functions' range
        self.assertLess(high, 300.0)
        self.assertAlmostEqual(friction, colebrook(reynolds), delta=0.05 * colebrook(reynolds))
        self.assertAlmostEqual(nusselt, gnielinski(reynolds), delta=0.10 * gnielinski(reynolds))
        return result

    def test_duct_re_46000(self):
        result = self.check(15.0)
        self.assertFalse(any("buffer layer" in text for text in result["messages"]))

    def test_duct_re_123000(self):
        self.check(40.0)

    def test_automatic_turns_turbulent(self):
        # nothing forces the turbulence: it starts by itself in the fast duct …
        self.check(15.0, "auto")

    def test_automatic_stays_laminar(self):
        # … and not in a slow one (Re 1200): the walls stay laminar, the heat transfer is that
        # of laminar flow between plates with uniform heat flux (Nu = 8.24)
        result, reynolds, friction, nusselt = duct(0.4, "auto")
        self.assertLess(reynolds, 2000.0)
        self.assertLess(float(result["turbulence"]["y_plus"].max()), 5.0)
        self.assertAlmostEqual(nusselt, 8.235, delta=0.8)
        self.assertAlmostEqual(friction, 96.0 / reynolds, delta=0.3 * 96.0 / reynolds)   # (still developing)

    def test_buffer_layer_is_flagged(self):
        result, reynolds, friction, nusselt = duct(5.0, "sst")
        self.assertTrue(any("buffer layer" in text for text in result["messages"]))
        # less accurate there, as the note says, but not wild
        self.assertAlmostEqual(friction, colebrook(reynolds), delta=0.15 * colebrook(reynolds))
        self.assertAlmostEqual(nusselt, gnielinski(reynolds), delta=0.25 * gnielinski(reynolds))

    def test_water_channel(self):
        # 4.8 L/min of water through an 8 mm square channel (Re 10 000) takes 200 W out of an
        # aluminium block: the wall sits q / h above the water, h from Gnielinski (the liquid's
        # entry carries that correlation value). The mixing-length model had the block 1 K
        # above the water instead of 5 K.
        result, liquid = water_channel(4.8)
        self.assertTrue(result["converged"], result["messages"])
        self.assertIn("turbulent liquid (k-ω SST)", " ".join(result["summary"]))
        self.assertAlmostEqual(liquid["heat"], 200.0, delta=2.0)
        self.assertAlmostEqual(liquid["t_out"], 20.0 + 200.0 / (4.8 / 60000.0 * 998.2 * 4182.0), delta=0.05)
        area = 4.0 * 0.008 * 0.160
        expected = 0.5 * (20.0 + liquid["t_out"]) + 200.0 / (liquid["h"] * area)
        rise = expected - 20.0
        self.assertAlmostEqual(hottest(result) - 20.0, rise, delta=0.2 * rise)

    def test_laminar_and_mixing_length_still_run(self):
        for model, text in (("laminar", "laminar flow"), ("mixing", "mixing length")):
            result, _reynolds, _friction, _nusselt = duct(2.0, model, length=300.0)
            self.assertIn(text, " ".join(result["summary"]))
            self.assertIsNone(result["turbulence"])


def laminar_duct(hole, side, lpm=0.01, length=60.0, cell=1.0, curved=True):
    """Water (hardly heated) through a hole (manifold3d solid along X) in an aluminium block:
    the pressure gradient in Pa/m of the developed laminar flow."""
    import manifold3d as m3
    mesh = (m3.Manifold.cube([length, side, side], True) - hole).to_mesh()
    vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    triangles = np.asarray(mesh.tri_verts).astype(int)
    faces = sim.segment_faces(vertices.tolist(), [tuple(t) for t in triangles])
    study = sim.study_new()
    body = sim.thermal_body("Block", vertices.tolist(), [tuple(int(i) for i in t) for t in triangles],
                            faces, material="Aluminium", power_w=0.001)
    component = sim.cad.assembly_add_component(study, "Block", "block", [body],
                                               shape={"size": [length, side, side]}, source="test")
    body["name"] = component["name"]
    component["pivot"], component["position"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    walls = []
    for index, face in enumerate(faces):
        corners = vertices[triangles[face["tris"]]]
        normal = np.cross(corners[0][1] - corners[0][0], corners[0][2] - corners[0][0])
        centre = corners.reshape(-1, 3).mean(0)
        if abs(normal[0]) < 1e-6 * np.linalg.norm(normal) and \
                max(abs(centre[1]), abs(centre[2])) < side / 2.0 - 1e-3:
            walls.append(index)
    channel = sim.condition_new("coolant", "Channel")
    channel.update(faces=[{"component": component["name"], "body": 0, "face": i} for i in walls],
                   liquid_model="flow", flow_lpm=lpm, fluid="Water", inlet_c=20.0)
    study.setdefault("conditions", []).append(channel)
    study["settings"].update(mode="airflow", flow_cell_mm=cell, radiation=False, turbulence="laminar",
                             curved_walls=curved, flow_sides={name: "symmetry" for name in sim.FLOW_SIDES})
    result = sim.solve_study(study)
    grid = result["grid"]
    shape, x = grid["shape"], grid["xc"]
    pressure = result["pressure"].reshape(shape)
    liquid = ~grid["solid"].reshape(shape)
    first, last = int(np.argmin(np.abs(x))), int(np.argmin(np.abs(x - 20.0)))
    mean = lambda i: float(pressure[i][liquid[i]].mean())
    return (mean(first) - mean(last)) / ((x[last] - x[first]) / 1000.0)


class CurvedWalls(unittest.TestCase):
    """Cut cells at round and slanted walls against the exact laminar pressure drop."""
    VISCOSITY = 1.002e-3            # water at 20 °C, Pa·s
    FLOW = 0.01 / 60000.0           # m³/s

    def pipe(self, cell, offset=(0.0, 0.0), curved=True):
        import manifold3d as m3
        hole = m3.Manifold.cylinder(62.0, 4.0, 4.0, 64, True).rotate([0, 90, 0]).translate([0, *offset])
        exact = 128.0 * self.VISCOSITY * self.FLOW / (math.pi * 0.008 ** 4)        # Hagen–Poiseuille
        return laminar_duct(hole, 12.0, cell=cell, curved=curved) / exact

    def slot(self, angle, cell=1.0, gap=4.0, width=16.0):
        import manifold3d as m3
        hole = m3.Manifold.cube([62.0, gap, width], True).rotate([angle, 0, 0])
        a = gap / width          # rectangular duct (Shah & London): f·Re of the Darcy factor
        f_re = 96.0 * (1 - 1.3553 * a + 1.9467 * a ** 2 - 1.7012 * a ** 3 + 0.9564 * a ** 4 - 0.2537 * a ** 5)
        dh = 2.0 * gap * width / (gap + width) / 1000.0
        exact = f_re * self.VISCOSITY * self.FLOW / (gap * width * 1e-6) / (2.0 * dh ** 2)
        return laminar_duct(hole, 22.0, cell=cell) / exact

    def test_round_pipe(self):
        # 8 cells across, on and off the grid lines: within 2 % of Poiseuille
        self.assertAlmostEqual(self.pipe(1.0), 1.0, delta=0.02)
        self.assertAlmostEqual(self.pipe(1.0, (0.3, 0.2)), 1.0, delta=0.02)

    def test_round_pipe_coarse(self):
        # 6 cells across; as a staircase the same pipe is 4 % … 16 % off
        self.assertAlmostEqual(self.pipe(1.3, (0.4, 0.1)), 1.0, delta=0.02)
        self.assertGreater(abs(self.pipe(1.3, (0.4, 0.1), curved=False) - 1.0), 0.03)

    def test_flat_channel(self):
        # walls along the grid, 4 cells across: without the pressure term of the wall shear
        # stress the drop was 12 % low (2 / N²)
        self.assertAlmostEqual(self.slot(0.0), 1.0, delta=0.03)

    def test_slanted_channel(self):
        self.assertAlmostEqual(self.slot(25.0), 1.0, delta=0.04)

    def test_geometry(self):
        # a cylinder Ø 30 × 40 mm in a 2 mm grid: fluid volume and wall area of the cut cells
        study = sim.study_new()
        sim.study_add_primitive(study, "cylinder", {"diameter": 30.0, "height": 40.0}, "C", (0.3, 0.2, 0), 1.0,
                                "Aluminium")
        job = sim.study_jobs(study)[0]
        faces = [np.arange(-20.0, 20.01, 2.0)] * 2 + [np.arange(-30.0, 30.01, 2.0)]
        centres = [(f[1:] + f[:-1]) / 2.0 for f in faces]
        vertices = np.asarray(job["V"], float)
        inside = sim.voxelize_rect(vertices[job["T"]], centres)
        owner = np.where(inside, 0, -1).astype(np.int16)
        body = {"V": vertices, "T": job["T"], "low": vertices.min(0), "high": vertices.max(0)}
        cut = sim._cut_cell_geometry([body], owner, faces)
        cell = 8e-9
        fluid = float((cut["volume"] * cell)[owner < 0].sum())
        exact = 40.0 * 40.0 * 60.0 * 1e-9 - math.pi * 0.015 ** 2 * 0.04
        self.assertAlmostEqual(fluid / exact, 1.0, delta=0.003)
        area = float(cut["wall_area"].sum())
        self.assertAlmostEqual(area / (math.pi * 0.03 * 0.04 + 2 * math.pi * 0.015 ** 2), 1.0, delta=0.04)
        self.assertIsNone(sim._cut_cell_geometry([dict(body, V=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]),
                                                       T=np.array([[0, 1, 2]]))], owner, faces))


def heated_cavity(side, cell, difference=10.0):
    """A square air cavity (side in mm, one cell deep) between a warm and a cold aluminium wall,
    foam above and below, Airflow solver: the Nusselt number and the Rayleigh number."""
    study = sim.study_new()
    study["materials"]["Foam"] = sim.material_settings({"k": 0.0005, "cp": 1400.0, "density": 30.0})
    sim.set_active_study(study)
    wall = 3.0
    mean = AMBIENT + difference / 2.0
    for sign, name in ((-1, "Warm"), (1, "Cold")):
        sim.study_add_primitive(study, "block", {"size": [wall, cell, side + 2 * wall]}, name,
                                [sign * (side + wall) / 2, 0, 0], 0.0, "Aluminium")
        condition = sim.condition_new("fixed", name)
        condition["temperature_c"] = AMBIENT + (difference if name == "Warm" else 0.0)
        condition["in_air"] = True                  # the faces are the walls the air touches
        condition["faces"] = [{"component": name, "body": 0, "face": 1 if sign < 0 else 0}]
        study["conditions"].append(condition)
    for sign in (-1, 1):
        sim.study_add_primitive(study, "block", {"size": [side, cell, wall]}, f"Foam{sign}",
                                [0, 0, sign * (side + wall) / 2], 0.0, "Foam")
    study["settings"].update(mode="airflow", radiation=False, flow_cell_mm=cell, turbulence="laminar",
                             ambient_c=mean, flow_iterations=3000,
                             flow_sides={name: "symmetry" for name in sim.FLOW_SIDES})
    result = sim.solve_study(study)
    heat = sum(abs(condition["heat"]) for condition in result["conditions"]) / 2.0
    viscosity = sim.AIR_KINEMATIC_VISCOSITY
    rayleigh = sim.GRAVITY * difference / (273.15 + mean) * (side / 1000.0) ** 3 * sim.AIR_PRANDTL / viscosity ** 2
    return result, heat / (sim.AIR_CONDUCTIVITY * cell / 1000.0 * difference), rayleigh


def ducted_heat_sink(speed, cell, gap=3.0, fin=1.0, height=20.0, length=50.0, base=4.0, power=1.0):
    """One fin pitch of a plate-fin heat sink in a duct without bypass (symmetry at the middle
    of the gaps and at the fin tips), `speed` m/s between the fins: the result, the rise of the
    base above the inlet and the rise the model of Teertstra et al. (1999) gives."""
    pitch = gap + fin
    blocks = [((length, pitch, base), (0, 0, -base / 2), power, "Aluminium"),
              ((length, fin, height), (0, 0, height / 2), 0.0, "Aluminium")]
    sides = {"-X": "inlet", "+X": "open", "-Y": "symmetry", "+Y": "symmetry", "-Z": "symmetry", "+Z": "symmetry"}
    result = solve(blocks, "airflow", flow_sides=sides, flow_cell_mm=cell, radiation=False,
                   inlet_speed=speed * gap * height / (pitch * (height + base)), turbulence="laminar",
                   flow_iterations=1500)
    b = gap / 1000.0
    reynolds = speed * b / sim.AIR_KINEMATIC_VISCOSITY * gap / length         # channel Reynolds number
    prandtl = sim.AIR_PRANDTL
    nusselt = ((reynolds * prandtl / 2.0) ** -3 + (0.664 * math.sqrt(reynolds) * prandtl ** (1.0 / 3.0) *
                                                   math.sqrt(1.0 + 3.65 / math.sqrt(reynolds))) ** -3) ** (-1.0 / 3.0)
    h = nusselt * sim.AIR_CONDUCTIVITY / b
    m = math.sqrt(2.0 * h / (167.0 * fin / 1000.0)) * height / 1000.0
    area = math.tanh(m) / m * 2.0 * height * length * 1e-6 + gap * length * 1e-6      # fin sides and floor
    return result, result["bodies"][0]["mean"] - AMBIENT, power / (h * area)


def vented_board(flux, cell, gap=10.0, height=100.0, thickness=1.6):
    """A board that stands in an enclosure open below and above, heated evenly (`flux` W/m² on
    each side), insulating walls `gap` mm away on both sides (one cell deep): the study, and the
    rise of its hottest point by Bar-Cohen and Rohsenow (1984), one wall heated."""
    study = sim.study_new()
    study["materials"]["Foam"] = sim.material_settings({"k": 0.0005, "cp": 1400.0, "density": 30.0})
    study["materials"]["Board"] = sim.material_settings({"k": 0.2, "cp": 1100.0, "density": 1850.0})
    sim.set_active_study(study)
    sim.study_add_primitive(study, "block", {"size": [thickness, cell, height]}, "Board", (0, 0, 0),
                            flux * 2 * height / 1000.0 * cell / 1000.0, "Board")
    for sign in (-1, 1):
        sim.study_add_primitive(study, "block", {"size": [3.0, cell, height]}, f"Wall{sign}",
                                (sign * (thickness / 2 + gap + 1.5), 0, 0), 0.0, "Foam")
    sides = {name: "symmetry" for name in sim.FLOW_SIDES}
    sides["-Z"] = sides["+Z"] = "open"
    study["settings"].update(mode="airflow", radiation=False, flow_cell_mm=cell, turbulence="laminar",
                             flow_sides=sides, flow_iterations=3000, flow_below=2 * cell, flow_above=2 * cell)
    s, k, viscosity = gap / 1000.0, sim.AIR_CONDUCTIVITY, sim.AIR_KINEMATIC_VISCOSITY
    rayleigh = sim.GRAVITY / (273.15 + AMBIENT) * flux * s ** 5 * sim.AIR_PRANDTL / \
        (k * viscosity ** 2 * height / 1000.0)
    nusselt = (24.0 / rayleigh + 2.51 / rayleigh ** 0.4) ** -0.5
    return study, flux * s / (k * nusselt)


def serpentine_plate(lpm, cell, power=5.0, width=4.0, legs=4, pitch=10.0, run=50.0, size=(60.0, 50.0, 8.0)):
    """An aluminium cold plate with a square serpentine water channel (sharp turns, inlet and
    outlet on −X): the result and the length of the channel's centre line in mm."""
    import manifold3d as m3

    def box(x0, x1, y0, y1):
        return m3.Manifold.cube([x1 - x0, y1 - y0, width]).translate([x0, y0, -width / 2])
    length, across, _thickness = size
    half = width / 2
    rows = [(index - (legs - 1) / 2) * pitch for index in range(legs)]
    channel = None
    for index, y in enumerate(rows):
        start = -length / 2 - 1 if index in (0, legs - 1) else -run / 2 - half
        piece = box(start, run / 2 + half, y - half, y + half)
        channel = piece if channel is None else channel + piece
        if index < legs - 1:
            end = run / 2 if index % 2 == 0 else -run / 2
            channel = channel + box(end - half, end + half, y - half, rows[index + 1] + half)
    mesh = (m3.Manifold.cube(list(size), True) - channel).to_mesh()
    vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    triangles = np.asarray(mesh.tri_verts).astype(int)
    faces = sim.segment_faces(vertices.tolist(), [tuple(t) for t in triangles])
    study = sim.study_new()
    body = sim.thermal_body("Plate", vertices.tolist(), [tuple(int(i) for i in t) for t in triangles],
                            faces, material="Aluminium", power_w=power)
    component = sim.cad.assembly_add_component(study, "Plate", "block", [body],
                                               shape={"size": list(size)}, source="test")
    body["name"] = component["name"]
    component["pivot"], component["position"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    walls = []
    for index, face in enumerate(faces):
        corners = vertices[triangles[face["tris"]]].reshape(-1, 3)
        if np.abs(corners[:, 2]).max() < size[2] / 2 - 1e-3 and np.abs(corners[:, 1]).max() < across / 2 - 1e-3:
            walls.append(index)
    coolant = sim.condition_new("coolant", "Channel")
    coolant.update(faces=[{"component": component["name"], "body": 0, "face": i} for i in walls],
                   liquid_model="flow", flow_lpm=lpm, fluid="Water", inlet_c=20.0)
    study.setdefault("conditions", []).append(coolant)
    study["settings"].update(mode="airflow", flow_cell_mm=cell, radiation=False, turbulence="laminar",
                             ambient_c=20.0, flow_iterations=2000,
                             flow_sides={name: "symmetry" for name in sim.FLOW_SIDES})
    centre_line = 2 * (length / 2 + run / 2) + (legs - 2) * run + (legs - 1) * pitch
    return sim.solve_study(study), centre_line


class Validation(unittest.TestCase):
    """Cooling cases against correlations and published data (within 10 %)."""

    def test_heated_cavity(self):
        # de Vahl Davis (1983), air between a warm and a cold wall: Nu = 4.519 at Ra = 1e5 and
        # 8.800 at Ra = 1e6
        for side, cell, published in ((47.5, 1.0, 4.519), (102.3, 1.5, 8.800)):
            result, nusselt, rayleigh = heated_cavity(side, cell)
            self.assertTrue(result["converged"], result["messages"])
            self.assertAlmostEqual(rayleigh / 10 ** round(math.log10(rayleigh)), 1.0, delta=0.01)
            self.assertAlmostEqual(nusselt / published, 1.0, delta=0.05)

    def test_heat_sink_in_a_duct(self):
        result, rise, model = ducted_heat_sink(2.0, 0.75)
        self.assertTrue(result["converged"], result["messages"])
        self.assertAlmostEqual(rise / model, 1.0, delta=0.06)          # −2 %; 0.5 mm cells: +0.1 %

    def test_board_in_a_vented_enclosure(self):
        for gap in (10.0, 5.0):
            study, published = vented_board(100.0, 1.0, gap)
            result = sim.solve_study(study)
            self.assertTrue(result["converged"], result["messages"])
            self.assertAlmostEqual((result["bodies"][0]["max"] - AMBIENT) / published, 1.0, delta=0.07)
        # Refine and compare: cells 1.5 times smaller move the result by about 1 %
        finer = sim.refined_study(study, result)
        self.assertAlmostEqual(finer["settings"]["flow_cell_mm"], result["cell_mm"] / 1.5)
        fine = sim.solve_study(finer)
        self.assertGreater(fine["nodes"], 1.8 * result["nodes"])
        lines = sim.compare_runs(result, fine)
        self.assertIn("Maximum temperature", lines[0])
        self.assertAlmostEqual(fine["hot_value"], result["hot_value"], delta=0.03 * (result["hot_value"] - AMBIENT))
        self.assertIn("the grid is fine enough", lines[0])

    def test_serpentine_cold_plate(self):
        # no correlation covers the six sharp corners: the outlet temperature follows from the
        # heat, and at Re 83 the pressure drop is that of a straight square channel as long as
        # the centre line (f · Re = 56.91) plus about 30 % for the corners (about 3 widths of
        # extra length each); cells of 0.5 mm give 6 % less
        lpm, power, width = 0.02, 5.0, 0.004
        result, length = serpentine_plate(lpm, 1.0, power)
        self.assertTrue(result["converged"], result["messages"])
        liquid = result["liquids"][0]
        flow = lpm / 60000.0
        self.assertAlmostEqual(liquid["heat"], power, delta=0.02 * power)
        self.assertAlmostEqual(liquid["t_out"] - 20.0, power / (flow * 998.2 * 4182.0), delta=0.05)
        speed = flow / width ** 2
        reynolds = 998.2 * speed * width / 1.002e-3
        straight = 56.91 / reynolds * (length / 1000.0 / width) * 998.2 * speed ** 2 / 2.0
        self.assertGreater(liquid["dp_pa"] / straight, 1.1)
        self.assertLess(liquid["dp_pa"] / straight, 1.45)


def open_faces(solid):
    """(cells, direction) of the faces of the solid cells of a grid that look at an empty cell."""
    padded = np.pad(solid, 1)
    cells, direction = [], []
    i, j, k = np.nonzero(solid)
    for code in range(6):
        axis, side = divmod(code, 2)
        offset = [0, 0, 0]
        offset[axis] = 1 if side else -1
        free = ~padded[i + 1 + offset[0], j + 1 + offset[1], k + 1 + offset[2]]
        cells.append(np.stack([i[free], j[free], k[free]]))
        direction.append(np.full(int(free.sum()), code))
    return tuple(np.concatenate(cells, axis=1)), np.concatenate(direction)


def exchange(solid, emissivity, block=1, edges=None):
    """(emissivity towards the surroundings per face, Σ g of the pairs, face directions) of
    the faces of a grid of unit cells (or of cells between `edges`, faces counted as 1 each)."""
    cells, direction = open_faces(solid)
    count = len(direction)
    sky, _patch, (_a, _b, g) = sim._radiation_exchange(
        solid, edges or [np.arange(n + 1.0) for n in solid.shape], cells, direction, np.ones(count),
        np.full(count, emissivity), np.zeros(count, np.int64), block=block)
    return sky, float(g.sum()), direction


class Radiation(unittest.TestCase):
    """The rays that find what every face sees: the surroundings and other faces."""

    def plates(self, side, gap):
        solid = np.zeros((side + 4, side + 4, gap + 6), bool)
        solid[2:-2, 2:-2, 1:3] = True
        solid[2:-2, 2:-2, 3 + gap:5 + gap] = True
        x = side / gap                          # view factor between two facing squares
        view = 2.0 / (math.pi * x * x) * (math.log((1 + x * x) / math.sqrt(1 + 2 * x * x)) +
                                          2 * x * math.sqrt(1 + x * x) * math.atan(x / math.sqrt(1 + x * x)) -
                                          2 * x * math.atan(x))
        return solid, view

    def test_facing_plates(self):
        for side, gap in ((40, 20), (40, 8), (40, 3)):
            solid, view = self.plates(side, gap)
            sky, g, direction = exchange(solid, 1.0)
            inner = sky < 0.999                 # the faces that look at the other plate
            self.assertAlmostEqual(g / side ** 2, view, delta=0.03)
            self.assertAlmostEqual(float(sky[inner].sum()) / side ** 2, 2 * (1.0 - view), delta=0.06)

    def test_facing_plates_grey(self):
        solid, view = self.plates(40, 8)
        _sky, g, _direction = exchange(solid, 0.9)
        self.assertAlmostEqual(g / 40 ** 2, view / (2 / 0.9 - 1), delta=0.03)

    def test_thin_layers(self):
        # the rays go from cell to cell: plates made of thin layers of cells exchange what
        # plates of whole cells do. In steps of a cell size the rays ended behind the first
        # layer, where no face is, or passed a plate thinner than a step
        solid, view = self.plates(40, 8)
        thin = [np.arange(n + 1.0) for n in solid.shape]
        thin[2] = np.r_[0.0, np.cumsum(np.where(solid.any(axis=(0, 1)), 0.1, 1.0))]
        sky, g, _direction = exchange(solid, 1.0, edges=thin)
        whole_sky, whole_g, _direction = exchange(solid, 1.0)
        self.assertAlmostEqual(g / 40 ** 2, view, delta=0.03)
        self.assertAlmostEqual(g, whole_g, delta=1e-6)
        self.assertAlmostEqual(float(sky.sum()), float(whole_sky.sum()), delta=1e-6)

    def test_patches(self):
        # one set of rays per patch of 2 × 2 faces gives the same exchange
        solid, view = self.plates(40, 8)
        self.assertAlmostEqual(exchange(solid, 1.0, block=2)[1] / 40 ** 2, view, delta=0.03)

    def test_closed_cavity(self):
        # nothing leaves a closed cavity: every inner face exchanges with the others in full
        solid = np.ones((24, 24, 24), bool)
        solid[2:-2, 2:-2, 2:-2] = False
        sky, g, _direction = exchange(solid, 0.9)
        inner = sky < 0.5
        self.assertEqual(int(inner.sum()), 6 * 20 * 20)
        self.assertAlmostEqual(float(sky[inner].max()), 0.0)
        self.assertAlmostEqual(2 * g / inner.sum(), 1 / (2 / 0.9 - 1), delta=1e-6)

    def test_free_block(self):
        # a block alone radiates with its emissivity from every face, and nothing else
        solid = np.zeros((12, 12, 12), bool)
        solid[3:9, 3:9, 3:9] = True
        sky, g, _direction = exchange(solid, 0.8)
        self.assertAlmostEqual(float(sky.min()), 0.8)
        self.assertEqual(g, 0.0)


EXPECTED = {            # °C of the hottest body (packages: of the junction)
    "fem_cube": 56.7,
    "fem_block": 73.9,
    "fem_plate": 67.1,
    "fem_plate_vertical": 59.4,
    "fem_source_on_plastic": 141.3,
    "fem_chip_on_board": 125.8,
    "fem_heat_sink_6mm": 86.8,
    "fem_heat_sink_3mm": 97.0,
    "fem_heat_sink_black": 79.8,
    "fem_housing": 122.5,
    "fem_housing_open": 118.3,              # (114.8 before the gap under the board counted as one)
    "fem_housing_hole": 121.1,
    "fem_housing_slots": 118.8,             # slots of 10 × 60 mm low and high in opposite walls
    "fem_housing_side": 120.8,              # one opening of 20 × 60 mm in a wall
    "fem_housing_floor_hole": 111.8,        # a hole of 20 mm in the floor below the chip and a slot high in a
    #                                         wall (117.0 before the air that comes in blew against the board)
    "fem_housing_hood": 118.8,              # without its floor
    "fem_tube": 79.4,                       # a square tube that lies
    "fem_cup": 85.0,                        # an aluminium cup open at the top
    "fem_cup_bath": 60.7,                   # °C of the water in it, 20 mm below its rim
    "fem_tray": 64.5,
    "fem_upright_gap": (63.4, 48.1),        # °C of a heated upright plate and of the plate 2 mm beside it
    "fem_board_on_posts": 157.6,            # chip on a board on standoffs above a base plate
    "fem_cover_on_posts": 62.6,             # heated plate under a cover on posts
    "fem_rising_air": (115.7, 53.5),        # °C of the heated cube and of the one above it
    "fem_gap_cover": (117.7, 70.5),         # °C of the heated plate and of the plate 5 mm above it
    "fem_gap_under": (112.8, 55.6),         # °C of the heated plate and of the plate 5 mm below it
    "fem_gap_both": (119.8, 128.2),         # °C of two heated plates 10 mm apart, lower and upper
    "fem_board": 111.1,
    "fem_cavity_side": 2.73,
    "fem_crossed_bars": 97.4,
    "fem_contact": 88.0,
    "fem_coolant_passage": 32.7,
    "fem_package": 89.1,
    "fem_stack_heat": 2.26,             # W through the contact
    "fem_plate_down": 88.2,             # K above the air
    "fem_plate_up": 72.8,
    "fem_hot_face_in_air": -2.61,       # W
    "cfd_contact": 88.2,
    "cfd_package": 88.2,
    "cfd_package_board": 151.6,
    "cfd_chip_on_board": 125.1,
    "cfd_stack": 105.6,
    "cfd_housing": 130.0,
    "cfd_heat_sink_black": 76.9,
    "cfd_cube": 56.1,
    "cfd_source_on_plastic": 141.3,
    "cfd_plate_5ms": 35.3,
    "cfd_block_fan": 42.8,
    "cfd_block_fan_curve": 39.8,     # 9e: the fan jump adds the dynamic pressure through the fan, more flow
}

KICAD_BOARD = """(kicad_pcb (version 20221018) (generator pcbnew)
  (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "GND")
  (gr_rect (start 100 100) (end 150 130) (layer "Edge.Cuts") (width 0.1))
  (via (at 120 115) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 1))
  (zone (net 1) (net_name "GND") (layer "F.Cu") (hatch edge 0.5)
    (polygon (pts (xy 100 100) (xy 150 100) (xy 150 130) (xy 100 130)))
    (filled_polygon (layer "F.Cu") (pts (xy 100 100) (xy 150 100) (xy 150 130) (xy 100 130))))
)
"""


def board_with_parts():
    """(study, board, [parts]) of a 50 × 30 mm board with a DPAK on top, a SOIC-8 below (turned
    45°) and, next to the board, a block that does not belong to it."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "board.kicad_pcb")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(KICAD_BOARD)
        pcb, _place, _messages = sim.pcb_from_description(sim.read_board_file(path))
    study = sim.study_new()
    board = sim.study_add_pcb(study, pcb, "Board")
    top, bottom = pcb["thickness_mm"], 0.0
    below = dict(sim.package_new("SOIC-8"), side="bottom")
    parts = [sim.study_add_package(study, sim.package_new("DPAK (TO-252)"), "Q1", 10.0, 10.0, top, bottom,
                                   1.5, board=board),
             sim.study_add_package(study, below, "U1", 40.0, 5.0, top, bottom, 0.5, angle=45.0, board=board)]
    sim.study_add_primitive(study, "block", {"size": [10, 10, 10]}, "Block", (80, 0, 0), 0.0, "Aluminium")
    return study, board, parts


def on_board(board, part):
    """The corners of a part in the coordinates of a board."""
    return sim.pcb_local(sim.pcb_frame_of(board),
                         sim.cad.assembly_world_vertices(part, part["bodies"][0]["vertices"]))


class Boards(unittest.TestCase):
    """The component packages of a board belong to it: they go with the board, and each is still
    a part of its own."""

    def move_board(self, study, board, position, rotation):
        base = sim.placement_base(study, board)
        board["position"], board["rotation"] = list(position), list(rotation)
        return sim.follow_placement(board, base)

    def test_parts_follow_the_board(self):
        study, board, parts = board_with_parts()
        block = sim.cad.assembly_component(study, "Block")
        self.assertEqual([part["board"] for part in parts], ["Board", "Board"])
        self.assertEqual(sim.board_parts(study, board), parts)
        self.assertIsNone(block.get("board"))
        before = [on_board(board, part) for part in parts]
        # Q1 lies on the top side, U1 hangs below the board
        self.assertAlmostEqual(before[0][:, 2].min(), board["pcb"]["thickness_mm"], places=9)
        self.assertAlmostEqual(before[1][:, 2].max(), 0.0, places=9)
        block_was = (list(block["position"]), list(block["rotation"]))
        # shifted only: the parts keep their angles as they were entered
        self.assertEqual(self.move_board(study, board, (12.0, -5.0, 30.0), (0.0, 0.0, 0.0)), parts)
        self.assertEqual(parts[1]["rotation"], [0.0, 0.0, 45.0])
        self.assertEqual(parts[0]["position"], [22.0, 5.0, 30.0 + before[0][:, 2].mean()])
        # turned and shifted, twice: the parts stay where they are on the board
        for position, rotation in (((40.0, 10.0, -20.0), (30.0, -50.0, 140.0)),
                                   ((-7.0, 3.0, 2.0), (-170.0, 20.0, 90.0))):
            self.move_board(study, board, position, rotation)
            for part, was in zip(parts, before):
                self.assertLess(np.abs(on_board(board, part) - was).max(), 1e-6)
        self.assertEqual((block["position"], block["rotation"]), block_was)
        # a part moved by itself keeps its new place on the board
        parts[0]["position"][0] += 3.0
        before[0] = on_board(board, parts[0])
        self.move_board(study, board, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        for part, was in zip(parts, before):
            self.assertLess(np.abs(on_board(board, part) - was).max(), 1e-6)

    def test_package_placed_on_a_turned_board(self):
        study, board, _parts = board_with_parts()
        self.move_board(study, board, (40.0, 10.0, -20.0), (30.0, -50.0, 140.0))
        part = sim.study_add_package(study, sim.package_new("SOIC-8"), "U2", 25.0, 15.0,
                                     board["pcb"]["thickness_mm"], 0.0, 0.3, board=board)
        local = on_board(board, part)
        self.assertLess(np.abs(local.mean(0)[:2] - (25.0, 15.0)).max(), 1e-6)
        self.assertAlmostEqual(local[:, 2].min(), board["pcb"]["thickness_mm"], places=6)
        self.assertIs(sim.board_under(study, part), board)

    def test_board_of_the_parts_is_kept(self):
        study, board, parts = board_with_parts()
        self.move_board(study, board, (40.0, 10.0, -20.0), (30.0, -50.0, 140.0))
        data = json.loads(json.dumps(sim.study_to_data(study), default=sim.cad._json_default))
        names = lambda s: {c["name"]: c.get("board") for c in s["components"]}      # noqa: E731
        expected = {"Board": None, "Q1": "Board", "U1": "Board", "Block": None}
        self.assertEqual(names(sim.study_from_data(data)), expected)
        self.assertEqual(names(sim.study_from_state(sim.study_state(study))), expected)     # undo steps
        # a study saved before the parts belonged to their board: each joins the board it sits on,
        # a part that sits on none stays free
        for item in data["components"]:
            item.pop("board", None)
        data["components"][2]["position"][2] += 25.0
        self.assertEqual(names(sim.study_from_data(data)), dict(expected, U1=None))
        # the name of the board changes, the board goes
        sim.rename_component_refs(study, "Board", "Controller")
        board["name"] = "Controller"
        self.assertEqual(sim.board_parts(study, board), parts)
        self.assertEqual(sim.with_attached_parts(study, [parts[0], board]), [parts[0], board, parts[1]])
        study["components"].remove(board)
        sim.drop_component_refs(study, "Controller")
        self.assertEqual([part["board"] for part in parts], [None, None])

    def test_sweep_of_a_board_position(self):
        study, board, parts = board_with_parts()
        before = [on_board(board, part) for part in parts]
        sweep = sim.sweep_settings({"parameter": "position", "target": "Board", "axis": 2,
                                    "start": 0.0, "stop": 40.0, "count": 2})
        swept = sim.sweep_apply(study, sweep, 40.0)
        moved = sim.cad.assembly_component(swept, "Board")
        self.assertEqual(moved["position"][2], 40.0)
        for name, was in zip(("Q1", "U1"), before):
            part = sim.cad.assembly_component(swept, name)
            self.assertLess(np.abs(on_board(moved, part) - was).max(), 1e-9)
        self.assertEqual(board["position"][2], 0.0)                 # the study itself is untouched


class AssemblyBoards(unittest.TestCase):
    """A board imported in the Assembly window: its packages go with it as in a study."""

    def assembly(self):
        study, board, parts = board_with_parts()
        rows = [(c["name"], c["package"], c["bodies"][0]["power_w"], x, y, angle, c["shape"]["size"])
                for c, x, y, angle in zip(parts, (10.0, 40.0), (10.0, 5.0), (0.0, 45.0))]
        assembly = sim.cad.assembly_new()
        vertices, triangles, faces = sim.primitive_mesh("block", {"size": [20, 20, 20]})
        block = sim.cad.assembly_add_component(assembly, "Housing", "file", [
            sim.cad.assembly_body("Housing", vertices, triangles, faces)])
        board, parts = sim.assembly_add_pcb(assembly, board["pcb"], rows, "board.kicad_pcb")
        return assembly, block, board, parts

    def check_rigid(self, board, parts, before):
        for part, was in zip(parts, before):
            np.testing.assert_allclose(on_board(board, part), was, atol=1e-6)

    def test_parts_follow_the_board(self):
        cad = sim.cad
        assembly, block, board, parts = self.assembly()
        self.assertGreater(cad.assembly_bounds(board)[0][0], cad.assembly_bounds(block)[1][0])
        before = [on_board(board, part) for part in parts]
        self.assertAlmostEqual(before[0][:, 2].min(), 1.6)               # on top
        self.assertAlmostEqual(before[1][:, 2].max(), 0.0)               # below
        base = cad.assembly_placement_base(board, cad.assembly_following_parts(assembly, board))
        board["position"], board["rotation"] = [5.0, 60.0, -7.0], [30.0, 20.0, 100.0]
        self.assertEqual(cad.assembly_follow_placement(board, base), parts)
        self.check_rigid(board, parts, before)
        # an alignment that moves the board takes the parts along, and what is aligned to them
        cad.assembly_add_mate(assembly, board, block, cad.assembly_world_point(board, [25, 15, 0]),
                              cad.assembly_world_direction(board, [0, 0, -1]), [0, 0, 10], [0, 0, 1])
        self.assertEqual(cad.assembly_solve(assembly), {"board", "Q1", "U1"})
        self.check_rigid(board, parts, before)
        block["position"][2] += 12.0
        self.assertEqual(cad.assembly_solve(assembly, changed={"Housing"}), {"board", "Q1", "U1"})
        self.check_rigid(board, parts, before)
        # a part aligned to something else stays with that
        cad.assembly_add_constraint(assembly, parts[0], block, [0, 0, 0], "point", [0, 0, 0], "point")
        self.assertEqual(cad.assembly_following_parts(assembly, board), parts[1:])

    def test_parts_follow_a_board_in_motion(self):
        import simplecad_motion as mo
        assembly, _block, board, parts = self.assembly()
        ref = {"origin": [0, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
        study = mo.study_new()
        study["joints"].append({"name": "Hinge", "kind": "revolute", "enabled": True, "base": mo.WORLD,
                                "moving": "board", "base_ref": dict(ref), "moving_ref": dict(ref),
                                "angle_limits": None, "slide_limits": None})
        study["drivers"].append({"name": "Motor", "kind": "speed", "enabled": True, "joint": "Hinge",
                                 "coord": "angle", "speed": 45.0, "amplitude": 0, "period": 1, "table": []})
        study = mo.study_settings(study)
        study.update(steps=10, interference=False)
        before = [on_board(board, part) for part in parts]
        result = mo.run_study(assembly, study)
        for component in [board] + parts:
            j = result["movers"].index(component["name"])
            component["position"], component["rotation"] = mo.pose_placement(
                component, result["R"][-1, j], result["t"][-1, j])
        self.assertGreater(abs(board["rotation"][2]), 1.0)
        for part, was in zip(parts, before):
            np.testing.assert_allclose(on_board(board, part), was, atol=1e-4)

    def test_saved_and_taken_into_a_study(self):
        cad = sim.cad
        assembly, _block, board, parts = self.assembly()
        text = json.dumps(cad.assembly_to_data(assembly))
        loaded = cad.assembly_from_data(json.loads(text))
        board = cad.assembly_component(loaded, "board")
        self.assertEqual([c["name"] for c in cad.assembly_board_parts(loaded, board)], ["Q1", "U1"])
        self.assertEqual({cad.assembly_component_status(c, []) for c in loaded["components"][1:]}, {"ok"})
        for item in loaded["components"][1:]:
            component = {"bodies": [sim.thermal_body_from_assembly(b) for b in item["bodies"]]}
            sim.study_component_from_pcb(component, item)
            if item is board:
                self.assertEqual(component["kind"], "pcb")
                self.assertEqual(component["pcb"]["thickness_mm"], 1.6)
            else:
                self.assertEqual(component["kind"], "block")
                self.assertEqual(component["package"]["type"], item["package"]["type"])
                self.assertEqual(component["bodies"][0]["power_w"], {"Q1": 1.5, "U1": 0.5}[item["name"]])


class Assemblies(unittest.TestCase):
    """The parts of an imported assembly stay together: they belong to one assembly row."""

    def grouped(self):
        """A board with its two parts and a block in an assembly, a second block outside."""
        study, board, parts = board_with_parts()
        block = sim.cad.assembly_component(study, "Block")
        sim.study_add_primitive(study, "block", {"size": [5, 5, 5]}, "Free", (0, 90, 0), 0.0, "Aluminium")
        group = sim.study_group_assembly(study, "Case", [board, block])
        return study, group, board, parts, block

    def corners(self, component):
        return sim.cad.assembly_world_vertices(component, component["bodies"][0]["vertices"])

    def test_parts_follow_the_assembly(self):
        study, group, board, parts, block = self.grouped()
        free = sim.cad.assembly_component(study, "Free")
        members = [board] + parts + [block]              # with the parts on the board in it
        self.assertEqual([c["name"] for c in sim.attached_parts(study, group)],
                         ["Board", "Q1", "U1", "Block"])
        low, high = sim.attached_bounds(study, group)
        np.testing.assert_allclose(group["pivot"], (low + high) / 2.0)
        before, free_was = [self.corners(c) for c in members], self.corners(free)
        base = sim.placement_base(study, group)
        group["position"], group["rotation"] = [10.0, -20.0, 30.0], [25.0, -40.0, 110.0]
        sim.follow_placement(group, base)
        for component, was in zip(members, before):
            expected = sim.cad.assembly_world_vertices(group, was)
            self.assertLess(np.abs(self.corners(component) - expected).max(), 1e-6)
        np.testing.assert_array_equal(self.corners(free), free_was)
        # one part moved by itself: the others stay
        base, was = sim.placement_base(study, block), self.corners(board)
        block["position"][0] += 5.0
        self.assertEqual(sim.follow_placement(block, base), [])
        np.testing.assert_array_equal(self.corners(board), was)

    def test_solver_sees_the_parts_only(self):
        study, _group, _board, _parts, _block = self.grouped()
        names = [job["name"] for job in sim.study_jobs(study)]
        self.assertEqual(sorted(names), ["Block", "Board", "Free", "Q1", "U1"])

    def test_assembly_is_kept(self):
        study, group, board, parts, block = self.grouped()
        links = lambda s: {c["name"]: (c.get("group"), c.get("board"), bool(c.get("grouping")))   # noqa: E731
                           for c in s["components"]}
        expected = {"Board": ("Case", None, False), "Q1": (None, "Board", False),
                    "U1": (None, "Board", False), "Block": ("Case", None, False),
                    "Free": (None, None, False), "Case": (None, None, True)}
        data = json.loads(json.dumps(sim.study_to_data(study), default=sim.cad._json_default))
        self.assertEqual(links(sim.study_from_data(data)), expected)
        self.assertEqual(links(sim.study_from_state(sim.study_state(study))), expected)
        sim.rename_component_refs(study, "Case", "Housing")
        group["name"] = "Housing"
        self.assertEqual(sim.assembly_parts(study, group), [board, block])
        # a package goes from the board to the assembly and off again
        sim.set_holder(parts[0], group)
        self.assertIs(sim.holder_of(study, parts[0]), group)
        self.assertEqual(sim.board_parts(study, board), [parts[1]])
        sim.set_holder(parts[0], None)
        self.assertIsNone(sim.holder_of(study, parts[0]))
        # an assembly goes when its last part has gone
        for part in (board, block):
            sim.drop_empty_assemblies(study)
            self.assertIn(group, study["components"])
            study["components"].remove(part)
        sim.drop_empty_assemblies(study)
        self.assertNotIn(group, study["components"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
