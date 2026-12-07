"""Regression tests of the thermal solvers (Conduction / FEM and Airflow + heat / CFD).

Run from the repository folder:   python -m unittest discover -s tests -v
(or:  python tests/test_thermal.py).  Takes a few minutes; the airflow cases use coarse grids.

Every case is a simple body with a known heat source in 25 °C air. The expected temperatures
are those of the solvers at the time the test was written, where possible next to a textbook
value: a change of more than the tolerance means the physics of a solver has changed — check
that this is intended before adjusting the number.
"""
import os
import sys
import types
import unittest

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


EXPECTED = {            # °C of the hottest body
    "fem_cube": 56.5,
    "fem_block": 74.5,
    "fem_plate": 67.7,
    "fem_plate_vertical": 59.5,
    "fem_source_on_plastic": 136.5,
    "fem_chip_on_board": 124.1,
    "fem_heat_sink_6mm": 86.8,
    "fem_heat_sink_3mm": 97.0,
    "fem_heat_sink_black": 78.9,
    "cfd_heat_sink_black": 76.9,
    "cfd_cube": 56.1,
    "cfd_source_on_plastic": 141.3,
    "cfd_plate_5ms": 34.2,
    "cfd_block_fan": 42.8,
    "cfd_block_fan_curve": 41.0,
}

if __name__ == "__main__":
    unittest.main(verbosity=2)
