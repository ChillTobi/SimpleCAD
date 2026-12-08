"""Fans and propellers (Phase 9b): airfoils, blade element momentum theory against measured
propellers, the fan curve, the solids and the link to the Fan of an Airflow study.
Run with: python -m unittest tests.test_fans"""
import math
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import SimpleCAD as cad
import simplecad_simulation as sim

# UIUC Propeller Database, volume 1 (Brandt and Selig): blade sections r/R, c/R, angle in degrees,
# and measured thrust and power coefficients (static at about 5000 rpm; J, CT, CP at 5018 rpm)
APC_THIN_ELECTRIC_10X7 = """
0.15 0.138 37.86
0.20 0.154 45.82
0.25 0.175 44.19
0.30 0.190 38.35
0.35 0.198 33.64
0.40 0.202 29.90
0.45 0.200 27.02
0.50 0.195 24.67
0.55 0.186 22.62
0.60 0.174 20.88
0.65 0.161 19.36
0.70 0.145 17.98
0.75 0.129 16.74
0.80 0.112 15.79
0.85 0.096 14.64
0.90 0.081 13.86
0.95 0.061 12.72
1.00 0.040 11.53"""
APC_SLOW_FLYER_10X47 = """
0.15 0.109 21.11
0.20 0.132 23.90
0.25 0.156 24.65
0.30 0.176 24.11
0.35 0.193 22.78
0.40 0.206 21.01
0.45 0.216 19.00
0.50 0.223 17.06
0.55 0.226 15.33
0.60 0.225 13.82
0.65 0.219 12.51
0.70 0.210 11.36
0.75 0.197 10.27
0.80 0.179 9.32
0.85 0.157 8.36
0.90 0.130 7.27
0.95 0.087 6.15
1.00 0.042 5.04"""
MEASURED = {   # table, airfoil: (static rpm, CT, CP), [(J, CT, CP), …]
    "thin electric": (APC_THIN_ELECTRIC_10X7, "naca4412", (5011, 0.1071, 0.0529),
                      [(0.230, 0.0996, 0.0525), (0.400, 0.0825, 0.0521)]),
    "slow flyer": (APC_SLOW_FLYER_10X47, "naca6409", (5147, 0.1237, 0.0500),
                   [(0.231, 0.0908, 0.0452), (0.408, 0.0597, 0.0383)]),
}


def propeller(table, airfoil, **more):
    return dict(kind="propeller", diameter=254.0, hub_d=38.1, blades=2, pitch_law="table", table=table,
                airfoil=airfoil, bore=4.0, **more)


def closed(mesh):
    import manifold3d as m3
    vertices, triangles = mesh
    solid = m3.Manifold(m3.Mesh(np.asarray(vertices, np.float32), np.asarray(triangles, np.uint32)))
    return solid.status() == m3.Error.NoError and solid.volume() > 0


class Airfoils(unittest.TestCase):
    def test_outline(self):
        upper, lower = cad.airfoil_outline("naca0012", 40)
        self.assertEqual(upper[0], lower[0])
        self.assertEqual(upper[-1], lower[-1])
        thickness = max(u[1] - l[1] for u, l in zip(upper, lower))
        self.assertAlmostEqual(thickness, 0.12, delta=0.002)
        upper, lower = cad.airfoil_outline("naca4412", 40)
        camber = max(0.5 * (u[1] + l[1]) for u, l in zip(upper, lower))
        self.assertAlmostEqual(camber, 0.04, delta=0.002)
        upper, lower = cad.airfoil_outline("flat", 40, plate_t=5.0)
        self.assertAlmostEqual(max(u[1] - l[1] for u, l in zip(upper, lower)), 0.05, delta=1e-6)

    def test_lift(self):
        # thin-airfoil theory: no lift at −4.15° for NACA 4412, at −2 · camber for an arc
        self.assertAlmostEqual(math.degrees(cad.airfoil_zero_lift(0.04, 0.4)), -4.15, delta=0.05)
        self.assertAlmostEqual(cad.airfoil_zero_lift(0.05, 0.5), -0.10, delta=0.002)
        low = cad.airfoil_coefficients("naca0012", math.radians(2.0), 1e6)
        high = cad.airfoil_coefficients("naca0012", math.radians(6.0), 1e6)
        self.assertAlmostEqual((high[0] - low[0]) / math.radians(4.0), 0.9 * 2.0 * math.pi, delta=0.01)
        self.assertAlmostEqual(cad.airfoil_coefficients("naca0012", 0.0, 1e6)[0], 0.0, delta=1e-9)
        self.assertLess(low[1], 0.02)
        # past the stall the lift falls and the drag rises steeply; the curves stay continuous
        values = [cad.airfoil_coefficients("naca4412", math.radians(a), 2e5) for a in np.arange(-30.0, 60.0, 0.5)]
        lifts = [v[0] for v in values]
        self.assertLess(max(abs(b - a) for a, b in zip(lifts, lifts[1:])), 0.06)
        self.assertLess(cad.airfoil_coefficients("naca4412", math.radians(25.0), 2e5)[0], max(lifts))
        self.assertGreater(cad.airfoil_coefficients("naca4412", math.radians(45.0), 2e5)[1], 0.8)
        self.assertGreater(max(lifts), 1.1)
        self.assertLess(max(lifts), 1.6)


class Propellers(unittest.TestCase):
    """Blade element momentum theory against wind-tunnel measurements (no fitted constants)."""

    def test_static(self):
        for name, (table, airfoil, (rpm, ct, cp), _moving) in MEASURED.items():
            point = cad.propeller_solve(propeller(table, airfoil, speed=rpm), advance=0.0)
            self.assertAlmostEqual(point["ct"] / ct, 1.0, delta=0.10, msg=name)        # +4 %, −6 %
            self.assertAlmostEqual(point["cp"] / cp, 1.0, delta=0.15, msg=name)        # −12 %, −11 %
            # thrust and torque in newtons belong to the coefficients
            n, d = rpm / 60.0, 0.254
            self.assertAlmostEqual(point["thrust_n"], point["ct"] * 1.204 * n ** 2 * d ** 4, delta=1e-9)
            self.assertAlmostEqual(point["torque_nm"] * 2.0 * math.pi * n, point["power_w"], delta=1e-9)

    def test_moving(self):
        for name, (table, airfoil, _static, moving) in MEASURED.items():
            for j, ct, cp in moving:
                point = cad.propeller_solve(propeller(table, airfoil, speed=5018), advance=j * 5018 / 60.0 * 0.254)
                self.assertAlmostEqual(point["j"], j, delta=1e-9)
                self.assertAlmostEqual(point["ct"] / ct, 1.0, delta=0.12, msg=(name, j))
                self.assertAlmostEqual(point["cp"] / cp, 1.0, delta=0.13, msg=(name, j))
                self.assertAlmostEqual(point["efficiency"], j * point["ct"] / point["cp"], delta=1e-9)

    def test_laws(self):
        table, airfoil = MEASURED["thin electric"][:2]
        slow = cad.propeller_solve(propeller(table, airfoil, speed=4000), advance=0.0)
        fast = cad.propeller_solve(propeller(table, airfoil, speed=8000), advance=0.0)
        self.assertAlmostEqual(fast["thrust_n"] / slow["thrust_n"], 4.0, delta=0.4)     # thrust ∝ n²
        self.assertAlmostEqual(fast["power_w"] / slow["power_w"], 8.0, delta=1.0)       # power ∝ n³
        # in water the same propeller pushes with the density
        water = cad.propeller_solve(propeller(table, airfoil, speed=600, fluid="water"), advance=0.0)
        self.assertAlmostEqual(water["ct"], slow["ct"], delta=0.02)
        # the thrust falls as the propeller moves faster
        design = cad.fan_design(propeller(table, airfoil, speed=5000, advance=5.0))
        thrusts = [row[1] for row in design["curve"]]
        self.assertTrue(all(b < a for a, b in zip(thrusts[1:], thrusts[2:])))   # (at rest part of the blade stalls)
        self.assertLess(design["point"]["thrust_n"], design["static"]["thrust_n"])

    def test_constant_pitch(self):
        p = cad.fan_parameters(dict(kind="propeller", diameter=254.0, hub_d=25.0, blades=2, pitch_law="pitch",
                                    pitch=120.0, chord_root=22.0, chord_tip=12.0, airfoil="naca4412"))
        for r, _chord, angle in cad.fan_sections(p):
            self.assertAlmostEqual(math.tan(angle) * 2.0 * math.pi * r, 120.0, delta=1e-9)
        # without thrust the propeller advances by about its pitch per turn (a little more:
        # the cambered airfoil still lifts at zero angle)
        design = cad.fan_design(dict(p, speed=6000.0))
        self.assertLessEqual(design["curve"][-1][1], 0.0)
        self.assertAlmostEqual(design["curve"][-1][0] / (0.120 * 100.0), 1.2, delta=0.25)


class AxialFan(unittest.TestCase):
    def test_curve(self):
        design = cad.fan_design({})
        curve = design["curve"]
        self.assertEqual(curve[0][0], 0.0)
        self.assertAlmostEqual(curve[-1][1], 0.0, delta=0.05)
        peak = max(range(len(curve)), key=lambda i: curve[i][1])
        self.assertTrue(all(b[1] < a[1] for a, b in zip(curve[peak:], curve[peak + 1:])))   # falls to the free flow
        self.assertAlmostEqual(design["free_m3h"], curve[-1][0])
        # against a pressure the flow is the point of the falling branch
        flow = cad.fan_working_flow({}, pressure=15.0)
        self.assertAlmostEqual(cad.fan_point({}, flow)["pressure_pa"], 15.0, delta=0.05)
        self.assertLess(flow * 3600.0, design["free_m3h"])
        self.assertEqual(cad.fan_working_flow({}, pressure=10.0 * design["max_pa"]), 0.0)
        point = cad.fan_design({"pressure": 15.0})["point"]
        self.assertAlmostEqual(point["efficiency"], 15.0 * point["flow"] / point["power_w"], delta=1e-9)
        self.assertGreater(point["efficiency"], 0.15)
        self.assertLess(point["efficiency"], 0.6)

    def test_datasheet_fan(self):
        # A 120 × 25 mm device fan with seven blades at 2000 rpm. Datasheets of such fans:
        # Noctua NF-F12 industrialPPC-2000 121.8 m³/h and 3.94 mmH₂O (38.6 Pa, with stator vanes),
        # NF-A12x25 102.1 m³/h and 2.34 mmH₂O (22.9 Pa). Their blade angles are not published,
        # so the default blade of the tool stands in: its flow lies within 20 % of the first,
        # its pressure between the two.
        design = cad.fan_design({"speed": 2000.0})
        self.assertAlmostEqual(design["free_m3h"] / 121.8, 1.0, delta=0.20)
        self.assertGreater(design["max_pa"], 22.9)
        self.assertLess(design["max_pa"], 38.6)
        self.assertLess(design["point"]["power_w"], 3.0)            # a few watts at most

    def test_fan_laws(self):
        slow, fast = cad.fan_design({"speed": 2000.0}), cad.fan_design({"speed": 4000.0})
        self.assertAlmostEqual(fast["free_m3h"] / slow["free_m3h"], 2.0, delta=0.1)       # flow ∝ n
        self.assertAlmostEqual(fast["max_pa"] / slow["max_pa"], 4.0, delta=0.4)           # pressure ∝ n²
        # twice the size at the same speed: flow ∝ D³
        big = cad.fan_design({"speed": 2000.0, "diameter": 220.0, "hub_d": 84.0, "chord_root": 60.0,
                              "chord_tip": 88.0, "tip_gap": 2.0, "hub_length": 32.0, "frame_depth": 50.0})
        self.assertAlmostEqual(big["free_m3h"] / slow["free_m3h"], 8.0, delta=0.8)
        # a wider tip gap costs pressure, steeper blades move more air
        self.assertLess(cad.fan_design({"tip_gap": 3.0})["max_pa"], slow["max_pa"])
        self.assertGreater(cad.fan_design({"angle_root": 48.0, "angle_tip": 30.0, "frame_depth": 30.0})["free_m3h"], slow["free_m3h"])

    def test_warnings_and_errors(self):
        self.assertTrue(any("Reynolds" in text for text in cad.fan_design({"speed": 300.0})["warnings"]))
        self.assertTrue(any("Mach" in text for text in cad.fan_design(
            {"speed": 40000.0, "frame": False})["warnings"]))
        for wrong in ({"blades": 1}, {"hub_d": 105.0}, {"bore": 41.0}, {"blades": 40},
                      {"pitch_law": "table", "table": "nothing"}, {"kind": "centrifugal", "inlet_d": 20.0},
                      {"kind": "centrifugal", "blades": 200}):
            with self.assertRaises(ValueError, msg=wrong):
                cad.fan_design(wrong)


class Wheel(unittest.TestCase):
    def test_curve(self):
        p = {"kind": "centrifugal", "diameter": 120.0, "hub_d": 20.0, "blades": 12, "speed": 3000.0}
        design = cad.fan_design(p)
        u2 = 2.0 * math.pi * 50.0 * 0.06
        # at no flow the Euler pressure with slip is ρ·σ·u₂²; its static share is left
        self.assertAlmostEqual(design["point"]["slip"], 1.0 - math.sqrt(math.sin(math.radians(40.0))) / 12 ** 0.7,
                               delta=1e-9)
        shut = cad.wheel_solve(p, 0.0)
        self.assertAlmostEqual(shut["rotor_pa"], 1.204 * shut["slip"] * u2 ** 2, delta=1e-6)
        self.assertGreater(design["shutoff_pa"], 0.3 * 1.204 * u2 ** 2)
        self.assertLess(design["shutoff_pa"], 0.7 * 1.204 * u2 ** 2)
        pressures = [row[1] for row in design["curve"]]
        self.assertTrue(all(b < a for a, b in zip(pressures[1:], pressures[2:])))   # backward curved: falls steadily
        self.assertLess(max(pressures), 1.01 * pressures[0])
        forward = cad.fan_design(dict(p, blades=30, inlet_d=90.0, angle_in=60.0, angle_out=150.0))
        self.assertGreater(forward["free_m3h"], 2.0 * design["free_m3h"])        # forward curved: much more air
        self.assertGreater(forward["max_pa"], design["max_pa"])
        double = cad.fan_design(dict(p, speed=6000.0))
        self.assertAlmostEqual(double["free_m3h"] / design["free_m3h"], 2.0, delta=0.05)
        self.assertAlmostEqual(double["max_pa"] / design["max_pa"], 4.0, delta=0.1)


class Solids(unittest.TestCase):
    def test_axial_fan(self):
        meshes = cad.fan_meshes({})
        self.assertEqual(sorted(meshes), ["frame", "rotor"])
        self.assertTrue(closed(meshes["rotor"]) and closed(meshes["frame"]))
        rotor = np.asarray(meshes["rotor"][0])
        self.assertAlmostEqual(float(np.hypot(rotor[:, 0], rotor[:, 1]).max()), 55.0, delta=0.05)
        frame = np.asarray(meshes["frame"][0])
        size = 2.0 * (55.0 + 1.0 + 2.5)
        np.testing.assert_allclose(frame.max(0) - frame.min(0), [size, size, 25.0], atol=1e-5)
        with self.assertRaises(ValueError):                           # too shallow for these blades
            cad.fan_meshes({"frame_depth": 20.0})
        # the rotor turns freely inside the frame's bore and in front of the struts
        import manifold3d as m3
        both = [m3.Manifold(m3.Mesh(np.asarray(v, np.float32), np.asarray(t, np.uint32))) for v, t in meshes.values()]
        self.assertLess((both[0] ^ both[1]).volume(), 1e-6)
        # seven equal blades: the rotor repeats every seventh of a turn
        angle = 2.0 * math.pi / 7.0
        turn = np.array([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0, 0, 1.0]])
        from scipy.spatial import cKDTree
        distance, _index = cKDTree(rotor).query(rotor @ turn.T)
        self.assertLess(float(distance.max()), 1.0)
        # the leading edge of a blade lies upstream (−Z) of its trailing edge: it blows towards +Z
        # (two blades, so that the one along +X stands alone)
        for clockwise in (False, True):
            two = np.asarray(cad.fan_meshes({"blades": 2, "frame": False, "clockwise": clockwise})["rotor"][0])
            blade = two[two[:, 0] > 45.0]
            leading, trailing = blade[np.argmax(blade[:, 1])], blade[np.argmin(blade[:, 1])]
            if clockwise:
                leading, trailing = trailing, leading
            self.assertLess(float(leading[2]), float(trailing[2]) - 5.0)

    def test_propeller_and_wheel(self):
        table, airfoil = MEASURED["thin electric"][:2]
        meshes = cad.fan_meshes(propeller(table, airfoil, hub_length=10.0))
        self.assertEqual(sorted(meshes), ["rotor"])
        self.assertTrue(closed(meshes["rotor"]))
        vertices = np.asarray(meshes["rotor"][0])
        self.assertAlmostEqual(float(np.hypot(vertices[:, 0], vertices[:, 1]).max()), 127.0, delta=0.1)
        wheel = cad.fan_meshes({"kind": "centrifugal", "diameter": 120.0, "hub_d": 20.0, "blades": 12})
        self.assertTrue(closed(wheel["rotor"]))
        vertices = np.asarray(wheel["rotor"][0])
        np.testing.assert_allclose(vertices.max(0) - vertices.min(0), [120.0, 120.0, 29.0], atol=1e-4)
        open_wheel = cad.fan_meshes({"kind": "centrifugal", "diameter": 120.0, "hub_d": 20.0, "blades": 12,
                                     "shroud": False})
        self.assertLess(np.asarray(open_wheel["rotor"][0])[:, 2].max(), 28.0)


class Study(unittest.TestCase):
    """A fan of the project as the Fan of an Airflow study."""

    def test_project_fan(self):
        data = cad.fan_data({"speed": 2000.0})
        self.assertEqual(data["curve"], cad.fan_curve({"speed": 2000.0}))
        objects = [{"name": "Fan 1 rotor", "fan": dict(data, role="rotor", set="Fan 1")},
                   {"name": "Fan 1 frame", "fan": dict(data, role="frame", set="Fan 1")},
                   {"name": "Propeller 1 rotor", "fan": dict(cad.fan_data(propeller(
                       MEASURED["thin electric"][0], "naca4412")), role="rotor", set="Propeller 1")},
                   {"name": "Block"}]
        fans = sim.project_fans(objects)
        self.assertEqual(sorted(fans), ["Fan 1"])
        flow = sim.flow_from_project_fan(sim.flow_new("fan"), fans["Fan 1"])
        self.assertEqual((flow["flow_mode"], flow["form"]), ("curve", "disc"))
        self.assertAlmostEqual(flow["diameter"], 112.0)                # blade tips and the gap
        flows, pressures = sim.flow_curve(sim.flow_settings(flow, "fan"))
        self.assertEqual(flows[0], 0.0)
        self.assertAlmostEqual(pressures[0], data["max_pa"], delta=1e-6)
        self.assertAlmostEqual(flows[-1], data["free_m3h"], delta=1e-6)
        self.assertTrue(np.all(np.diff(pressures) < 0))               # falls: the stalled part is left out

    def test_airflow_run(self):
        # the fan blows on a warm block; the working point lies on the fan's curve
        data = cad.fan_data({"speed": 2000.0, "diameter": 38.0, "hub_d": 16.0, "chord_root": 10.0,
                             "chord_tip": 14.0, "hub_length": 8.0, "bore": 2.0, "frame_depth": 12.0})
        flow = sim.flow_from_project_fan(sim.flow_new("fan"), dict(data, role="rotor"))
        study = sim.study_new()
        sim.study_add_primitive(study, "block", {"size": [40.0, 40.0, 10.0]}, "Block", (0, 0, 0), 2.0, "Aluminium")
        sim.study_add_flow_item(study, "fan", flow, "Fan", (-50, 0, 0), [0, 90, 0])
        study["settings"].update(mode="airflow", radiation=False, flow_max_cells=30000)
        result = sim.solve_study(study)
        text = " ".join(result["summary"]).split("Fan: ")[1]
        moved = float(text.split(" m³/h")[0])
        pressure = float(text.split(" at ")[1].split(" Pa")[0])
        flows, pressures = sim.flow_curve(sim.flow_settings(flow, "fan"))
        self.assertGreater(moved, 0.3 * flows[-1])
        self.assertAlmostEqual(pressure, float(np.interp(moved, flows, pressures)), delta=0.1 * pressures[0] + 0.1)


class Dialog(unittest.TestCase):
    def test_dialog(self):
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        dialog = cad.FanDialog(None, {"speed": 1800.0, "blades": 5})
        p = dialog.parameters()
        self.assertEqual((p["kind"], p["speed"], p["blades"]), ("axial", 1800.0, 5))
        self.assertIn("Free flow at 1800 rpm", dialog.info.text())
        ok = dialog.buttons.button(cad.QDialogButtonBox.Ok)
        self.assertTrue(ok.isEnabled())
        for kind, word in (("propeller", "Standing still"), ("centrifugal", "Centrifugal wheel")):
            dialog._inputs["kind"].setCurrentIndex(dialog._inputs["kind"].findData(kind))
            self.assertEqual(dialog.parameters()["kind"], kind)
            self.assertIn(word, dialog.info.text())
            self.assertTrue(ok.isEnabled(), dialog.info.text())
        self.assertFalse(dialog._inputs["airfoil"].isVisibleTo(dialog))        # a wheel has plate blades
        self.assertTrue(dialog._inputs["angle_out"].isVisibleTo(dialog))
        dialog._inputs["inlet_d"].setValue(5.0)                               # smaller than the hub
        self.assertFalse(ok.isEnabled())
        self.assertTrue(dialog.info.text().startswith("⚠"))
        del app


if __name__ == "__main__":
    unittest.main()
