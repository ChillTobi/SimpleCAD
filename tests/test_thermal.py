"""Regression tests of the thermal solvers (Conduction / FEM and Airflow + heat / CFD).

Run from the repository folder:   python -m unittest discover -s tests -v
(or:  python tests/test_thermal.py).  Takes a few minutes; the airflow cases use coarse grids.

Every case is a simple body with a known heat source in 25 °C air. The expected temperatures
are those of the solvers at the time the test was written, where possible next to a textbook
value: a change of more than the tolerance means the physics of a solver has changed — check
that this is intended before adjusting the number.
"""
import math
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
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


# a board with a 1.5 W chip on four posts, and the same in a closed ABS housing of
# 70 × 70 × 34 mm with 2 mm walls
BOARD = [((50, 50, 1.6), (0, 0, -8.2), 0.0, "FR-4"), ((15, 15, 2), (0, 0, -6.4), 1.5, "Mould compound")] + \
    [((5, 5, 6), (x, y, -12), 0.0, "ABS") for x in (-21, 21) for y in (-21, 21)]
LID = ((70, 70, 2), (0, 0, 16), 0.0, "ABS")
WALLS = [((2, 70, 34), (-34, 0, 0), 0.0, "ABS"), ((2, 70, 34), (34, 0, 0), 0.0, "ABS"),
         ((70, 2, 34), (0, -34, 0), 0.0, "ABS"), ((70, 2, 34), (0, 34, 0), 0.0, "ABS")]


def housing(lid=(LID,)):
    return BOARD + [((70, 70, 2), (0, 0, -16), 0.0, "ABS")] + list(lid) + WALLS


def lid_with_hole(hole):
    """The lid with a square hole (side in mm) in its middle, as four blocks."""
    rim = (70.0 - hole) / 2.0
    centre = (hole + rim) / 2.0
    return [((70, rim, 2), (0, sign * centre, 16), 0.0, "ABS") for sign in (-1, 1)] + \
        [((rim, hole, 2), (sign * centre, 0, 16), 0.0, "ABS") for sign in (-1, 1)]


HOUSING = housing()


def heat_sink(fins, pitch, material="Aluminium"):
    """50 × 50 mm aluminium heat sink, 10 W: vertical base 4 mm, vertical fins 1.5 × 20 mm."""
    start = -(fins - 1) * pitch / 2.0
    return [((50, 4, 50), (0, 0, 0), 10.0, material)] + \
        [((1.5, 20, 50), (start + index * pitch, 12, 0), 0.0, material) for index in range(fins)]


def solve(blocks, mode, fan=None, **settings):
    """Result of a study of blocks; `fan`: flow settings of a 40 mm fan 50 mm upstream (−X)."""
    study = sim.study_new()
    for index, (size, position, power, material) in enumerate(blocks):
        sim.study_add_primitive(study, "block", {"size": list(size)}, f"B{index}", position,
                                power, material)
    if fan is not None:
        flow = sim.flow_new("fan")
        flow.update(fan)
        sim.study_add_flow_item(study, "fan", flow, "Fan", (-50, 0, 0), [0, 90, 0])
    study["settings"]["mode"] = mode
    study["settings"].update(settings)
    return sim.solve_study(study)


def hottest(result):
    return max(body["mean"] for body in result["bodies"])


def between_parts(result):
    """W handed from part to part by radiation, from the summary of a run."""
    lines = [line for line in result["summary"] if line.startswith("Radiation from part to part")]
    return float(lines[0].split(": ")[1].split(" W")[0]) if lines else 0.0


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
        # the air inside. The Airflow solver gives 126.5 °C on a fine grid (115.2 °C without
        # the housing). Before the parts exchanged radiation the chip read 236 °C here.
        result = self.check(HOUSING, EXPECTED["fem_housing"], tolerance=1.5, cell_mm=1.0)
        self.assertGreater(between_parts(result), 0.6)
        free = self.check(BOARD, EXPECTED["fem_board"], tolerance=1.5, cell_mm=1.0)
        self.assertAlmostEqual(hottest(result) - hottest(free), 12.3, delta=4.0)

    def test_housing_with_openings(self):
        # a cable hole of 6 mm in the lid: the Airflow solver finds no difference to the closed
        # housing (130.6 °C both, on the same grid). The air behind an opening narrower than
        # the space counts as enclosed; taken for free air, the chip once read 6 K cooler.
        hole = self.check(housing(lid_with_hole(6.0)), EXPECTED["fem_housing"], tolerance=1.5,
                          cell_mm=1.0)
        self.assertTrue(any("openings" in message for message in hole["messages"]))
        # without the lid the air inside is free air: 9 K cooler than closed in Airflow
        without = self.check(housing(()), EXPECTED["fem_housing_open"], tolerance=1.5, cell_mm=1.0)
        self.assertFalse(any("enclosed" in message for message in without["messages"]))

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
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_source_on_plastic"], delta=8.0)

    def test_heat_sink_black(self):
        result = self.check(heat_sink(11, 4.5, "Aluminium Black Anodized"),
                            EXPECTED["cfd_heat_sink_black"], tolerance=2.0, cells=250000)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_heat_sink_black"], delta=5.0)

    def test_closed_housing(self):
        # 126.5 °C on a fine grid (250 000 cells)
        result = self.check(HOUSING, EXPECTED["cfd_housing"], tolerance=2.0, cells=60000)
        self.assertGreater(between_parts(result), 0.5)
        self.assertAlmostEqual(hottest(result), EXPECTED["fem_housing"], delta=8.0)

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


def exchange(solid, emissivity, block=1):
    """(emissivity towards the surroundings per face, Σ g of the pairs, face directions) of
    the faces of a grid of unit cells."""
    cells, direction = open_faces(solid)
    count = len(direction)
    sky, _patch, (_a, _b, g) = sim._radiation_exchange(
        solid, [np.arange(n + 1.0) for n in solid.shape], cells, direction, np.ones(count),
        np.full(count, emissivity), np.zeros(count, np.int64), 1.0, block=block)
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


EXPECTED = {            # °C of the hottest body
    "fem_cube": 56.5,
    "fem_block": 74.5,
    "fem_plate": 67.7,
    "fem_plate_vertical": 59.5,
    "fem_source_on_plastic": 137.1,
    "fem_chip_on_board": 124.7,
    "fem_heat_sink_6mm": 86.8,
    "fem_heat_sink_3mm": 97.0,
    "fem_heat_sink_black": 79.8,
    "fem_housing": 123.0,
    "fem_housing_open": 115.8,
    "fem_board": 110.7,
    "fem_cavity_side": 2.73,
    "cfd_housing": 126.3,
    "cfd_heat_sink_black": 76.9,
    "cfd_cube": 56.1,
    "cfd_source_on_plastic": 141.3,
    "cfd_plate_5ms": 35.3,
    "cfd_block_fan": 42.8,
    "cfd_block_fan_curve": 41.0,
}

if __name__ == "__main__":
    unittest.main(verbosity=2)
