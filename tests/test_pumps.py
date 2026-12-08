"""Pumps (Phase 9a): the gear pump generator (displacement, leak, power, solids) and its link to
the Coolant channel of a Thermal study. Run with: python -m unittest tests.test_pumps"""
import math
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import SimpleCAD as cad
import simplecad_motion as mo
import simplecad_simulation as sim


def solid(mesh):
    import manifold3d as m3
    vertices, triangles = mesh
    return m3.Manifold(m3.Mesh(np.asarray(vertices, np.float32), np.asarray(triangles, np.uint32)))


class GearPump(unittest.TestCase):
    def test_displacement(self):
        # by hand: module 2, 12 teeth, 15 mm wide: tip radius 14, centre distance 24,
        # base pitch π·2·cos 20°
        base_pitch = math.pi * 2.0 * math.cos(math.radians(20.0))
        by_hand = 2.0 * math.pi * 15.0 * (14.0 ** 2 - 12.0 ** 2 - base_pitch ** 2 / 12.0)
        self.assertAlmostEqual(cad.gear_pump_displacement({}), by_hand, delta=1e-9 * by_hand)
        # the common estimate 2π·m²·z·b lies within a few per cent
        self.assertAlmostEqual(by_hand, 2.0 * math.pi * 4.0 * 12 * 15.0, delta=0.04 * by_hand)
        # twice the width, twice the displacement
        self.assertAlmostEqual(cad.gear_pump_displacement({"width": 30.0}), 2.0 * by_hand, delta=1e-9 * by_hand)

    def test_flow_is_displacement_times_speed(self):
        for speed in (300.0, 1500.0, 3000.0):
            point = cad.gear_pump_solve({}, speed=speed, pressure=0.0)
            litres = cad.gear_pump_displacement({}) * 1e-6 * speed          # mm³ → L, per minute
            self.assertAlmostEqual(point["flow_lpm"], litres, delta=1e-9 * litres)
            self.assertAlmostEqual(point["volumetric"], 1.0, places=12)
            self.assertEqual(point["hydraulic_w"], 0.0)

    def test_leak(self):
        base = cad.gear_pump_solve({"liquid": "water"}, pressure=2.0)
        self.assertGreater(base["leak_lpm"], 0.0)
        self.assertGreater(base["flow_lpm"], 0.0)
        self.assertAlmostEqual(base["flow_lpm"], base["ideal_lpm"] - base["leak_lpm"], places=12)
        # the leak across the gear faces goes with the cube of the side clearance and with the
        # pressure, and falls with the viscosity
        tight = {"liquid": "water", "speed": 300.0, "tip_clearance": 0.005}
        one = cad.gear_pump_solve(dict(tight, side_clearance=0.03), pressure=10.0)["leak_lpm"]
        two = cad.gear_pump_solve(dict(tight, side_clearance=0.06), pressure=10.0)["leak_lpm"]
        self.assertAlmostEqual(two / one, 8.0, delta=0.5)
        double = cad.gear_pump_solve(dict(tight, side_clearance=0.03), pressure=20.0)["leak_lpm"]
        self.assertAlmostEqual(double / one, 2.0, delta=0.1)
        oil = cad.gear_pump_solve(dict(tight, side_clearance=0.03, liquid="oil32"), pressure=10.0)["leak_lpm"]
        self.assertLess(oil, 0.1 * one)
        # by hand: radial gap flow π·s³·Δp / (6·μ·ln(r_root / r_shaft)), half of each face, four faces
        mu = 998.0 * 1.0e-6
        by_hand = 4.0 * 0.5 * math.pi * (0.03e-3) ** 3 * 10e5 / (6.0 * mu * math.log(9.5 / 3.0)) * 60000.0
        self.assertAlmostEqual(one, by_hand, delta=0.25 * by_hand)        # (plus a little over the tips)

    def test_power(self):
        point = cad.gear_pump_solve({})
        ideal_torque = 5e5 * cad.gear_pump_displacement({}) * 1e-9 / (2.0 * math.pi)
        self.assertGreater(point["torque_nm"], ideal_torque)               # plus the shear in the gaps
        self.assertLess(point["torque_nm"], 1.3 * ideal_torque)
        self.assertAlmostEqual(point["power_w"], point["torque_nm"] * 2.0 * math.pi * 25.0, places=9)
        self.assertLess(point["efficiency"], point["volumetric"])
        self.assertGreater(point["efficiency"], 0.7)
        # thin water at a low speed and a high pressure: most of the flow leaks back
        poor = cad.gear_pump_design({"liquid": "water", "speed": 100.0, "pressure": 50.0,
                                     "side_clearance": 0.08})
        self.assertLess(poor["point"]["volumetric"], 0.7)
        self.assertTrue(any("leaks back" in text for text in poor["warnings"]))

    def test_warnings_and_limits(self):
        self.assertEqual(cad.gear_pump_design({})["warnings"], [])
        fast = cad.gear_pump_design({"speed": 12000.0})
        self.assertTrue(any("Tip speed" in text for text in fast["warnings"]))
        self.assertTrue(any("suction port" in text for text in fast["warnings"]))
        for wrong in ({"teeth": 6}, {"shaft_d": 16.0}, {"tip_clearance": 0.0}, {"port_d": 40.0},
                      {"module": 0.0}):
            with self.assertRaises(ValueError, msg=str(wrong)):
                cad.gear_pump_design(wrong)

    def test_solids(self):
        for parameters in ({}, {"teeth": 9, "module": 3.0}, {"teeth": 20, "module": 1.0, "backlash": 0.0}):
            geometry = cad.gear_pump_geometry(parameters)
            meshes = cad.gear_pump_meshes(parameters)
            self.assertEqual(set(meshes), set(cad.GEAR_PUMP_ROLES))
            solids = {role: solid(mesh) for role, mesh in meshes.items()}
            for role, body in solids.items():
                self.assertGreater(body.volume(), 0.0, role)
            roles = list(solids)
            for i, first in enumerate(roles):                   # no part cuts into another
                for second in roles[i + 1:]:
                    self.assertLess((solids[first] ^ solids[second]).volume(), 1e-3, (first, second))
            # the gears: between root and tip circle, on their centres, inside the bore
            for role, x in (("drive gear", -geometry["centre"] / 2.0), ("idler gear", geometry["centre"] / 2.0)):
                vertices = np.asarray(meshes[role][0])
                radius = np.hypot(vertices[:, 0] - x, vertices[:, 1])
                self.assertAlmostEqual(radius.max(), geometry["tip_r"], delta=1e-4)
                self.assertLess(radius.max(), geometry["bore_r"])
                self.assertAlmostEqual(np.ptp(vertices[:, 2]), geometry["width"], places=6)
                area = math.pi * (geometry["tip_r"] ** 2 + geometry["root_r"] ** 2) / 2.0
                self.assertAlmostEqual(solids[role].volume(), area * geometry["width"],
                                       delta=0.2 * area * geometry["width"])
            # the tooth spaces of both gears bound the displacement from above: the root
            # clearance and the backlash carry liquid back through the mesh
            spaces = 2.0 * (math.pi * geometry["tip_r"] ** 2 * geometry["width"] - solids["drive gear"].volume()
                            - math.pi * geometry["shaft_r"] ** 2 * geometry["width"])
            displacement = cad.gear_pump_displacement(parameters)
            self.assertLess(displacement, spaces)
            self.assertGreater(displacement, 0.75 * spaces)

    def test_curve_drives_a_coolant_channel(self):
        data = cad.gear_pump_data({})
        table = data["curve"]
        self.assertEqual(table[0][1], 0.0)
        self.assertTrue(all(a[0] >= b[0] and a[1] < b[1] for a, b in zip(table, table[1:])))
        objects = [{"name": "Gear pump 1 housing", "gear_pump": dict(data, role="housing", set="Gear pump 1")},
                   {"name": "Gear pump 1 lid", "gear_pump": dict(data, role="lid", set="Gear pump 1")}]
        pumps = sim.project_pumps(objects)
        self.assertEqual(list(pumps), ["Gear pump 1"])
        curve, rpm = sim.project_pump_curve(pumps["Gear pump 1"])
        self.assertEqual(rpm, 1500.0)
        flows, pressures = sim.pump_curve({"pump_curve": curve, "pump_density": 0.0, "fluid": "Water"})
        self.assertTrue(np.all(np.diff(flows) >= 0) and np.all(np.diff(pressures) <= 0))
        # operating point against a system that takes Δp = c·Q²: nearly the whole displacement
        # flow, whatever the resistance (a positive-displacement pump)
        ideal = data["displacement"] * 1e-9 * 25.0                         # m³/s
        for at_bar in (0.5, 4.0):
            c = at_bar * 1e5 / ideal ** 2
            q = sim.pump_operating_point((flows, pressures), lambda flow: c * flow * flow)
            self.assertAlmostEqual(q, ideal, delta=0.03 * ideal)
            self.assertLess(q, ideal)

    def test_centrifugal_operating_point(self):
        # straight pump line 20 kPa → 4 L/min against Δp = c·Q²: the root of a quadratic
        flows, pressures = sim.pump_curve({"pump_max_lpm": 4.0, "pump_max_kpa": 20.0})
        q_max, p_max = 4.0 / 60000.0, 20000.0
        c = 15000.0 / (2.0 / 60000.0) ** 2
        q = sim.pump_operating_point((flows, pressures), lambda flow: c * flow * flow)
        slope = p_max / q_max
        by_hand = (-slope + math.sqrt(slope ** 2 + 4.0 * c * p_max)) / (2.0 * c)
        self.assertAlmostEqual(q, by_hand, delta=1e-6 * by_hand)


if __name__ == "__main__":
    unittest.main()
