"""Turbine tool (Phase 9c): wind turbine rotors and Kaplan-type runners by blade element momentum.

Reference: the NREL 5 MW reference wind turbine (Jonkman et al., NREL/TP-500-38060, 2009) — a
three-bladed rotor of 126 m whose blade shape is published (chord, twist and airfoil thickness
along the span, as in the OpenFAST AeroDyn input); its report gives the best power coefficient
0.482 at the tip-speed ratio 7.55 with the blades at 0° pitch. That figure is itself computed
(by blade element momentum theory with the real DU and NACA 64 airfoil tables), not measured;
here the sections are NACA 44xx-type of the same thickness and the airfoil model is approximate.
"""
import math
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import SimpleCAD as cad  # noqa: E402

# NREL 5 MW blade: span from the blade root (r = 1.5 m), twist °, chord m, airfoil thickness %
NREL_SPAN = [0.0, 1.3667, 4.1, 6.8333, 10.25, 14.35, 18.45, 22.55, 26.65, 30.75, 34.85, 38.95,
             43.05, 47.15, 51.25, 54.6667, 57.4, 60.1333, 61.5]
NREL_TWIST = [13.308, 13.308, 13.308, 13.308, 13.308, 11.48, 10.162, 9.011, 7.795, 6.544, 5.361,
              4.188, 3.125, 2.319, 1.526, 0.863, 0.37, 0.106, 0.106]
NREL_CHORD = [3.542, 3.542, 3.854, 4.167, 4.557, 4.652, 4.458, 4.249, 4.007, 3.748, 3.502, 3.256,
              3.01, 2.764, 2.518, 2.313, 2.086, 1.419, 1.419]
NREL_THICKNESS = [100, 100, 100, 100, 40.5, 35, 35, 30, 25, 25, 21, 21, 18, 18, 18, 18, 18, 18, 18]
NREL_RADIUS = 63.0
NREL_BEST_CP, NREL_BEST_TSR = 0.482, 7.55


def nrel_5mw(**changes):
    table = "\n".join(f"{(1.5 + s) / NREL_RADIUS:.5f} {c / NREL_RADIUS:.5f} {tw:.3f} {t}"
                      for s, c, tw, t in zip(NREL_SPAN, NREL_CHORD, NREL_TWIST, NREL_THICKNESS))
    p = dict(kind="wind", diameter=2000.0 * NREL_RADIUS, hub_d=3000.0, blades=3, law="table", table=table,
             airfoil="naca4415", hub_length=3000.0, bore=0.0, fluid="air", flow_speed=8.0, speed=9.0)
    p.update(changes)
    return p


def rpm_for(tsr, flow_speed, diameter_mm):
    return tsr * flow_speed / (diameter_mm / 2000.0) * 60.0 / (2.0 * math.pi)


class WindRotor(unittest.TestCase):
    def test_nrel_5mw_power_coefficient(self):
        """The best power coefficient of the NREL 5 MW rotor within 10 % of the published 0.482,
        at a tip-speed ratio near the published 7.55."""
        curve = cad.wind_cp_curve(nrel_5mw(), samples=60)
        tsr, cp = max(curve, key=lambda row: row[1])
        self.assertLess(abs(cp - NREL_BEST_CP) / NREL_BEST_CP, 0.10, (tsr, cp))
        self.assertLess(abs(tsr - NREL_BEST_TSR), 1.2, (tsr, cp))
        at = cad.wind_solve(nrel_5mw(), speed=rpm_for(NREL_BEST_TSR, 8.0, 2000.0 * NREL_RADIUS))
        self.assertLess(abs(at["cp"] - NREL_BEST_CP) / NREL_BEST_CP, 0.10, at["cp"])
        # thrust coefficient of a rotor near its best point: about 0.7–0.85
        self.assertTrue(0.6 < at["ct"] < 0.95, at["ct"])

    def test_betz_limit(self):
        """No rotor takes more than 16/27 of the power in the flow, whatever its shape and speed."""
        rotors = [nrel_5mw()] + [dict(blades=b, design_tsr=tsr, chord_max=cm)
                                 for b, tsr, cm in ((1, 10.0, 12.0), (2, 8.0, 12.0), (3, 6.0, 12.0),
                                                    (3, 6.0, 40.0), (6, 3.0, 30.0), (12, 1.5, 40.0),
                                                    (24, 1.0, 40.0))]
        for p in rotors:
            for tsr, cp in cad.wind_cp_curve(p, samples=40):
                self.assertLess(cp, cad.TURBINE_BETZ, (p.get("blades"), tsr, cp))

    def test_optimum_shape(self):
        """The ideal blade for a tip-speed ratio has its best point near that ratio, with a
        power coefficient of a good small rotor (0.35 … 0.5)."""
        for blades, design in ((2, 8.0), (3, 6.0), (6, 3.0)):
            curve = cad.wind_cp_curve(dict(blades=blades, design_tsr=design))
            tsr, cp = max(curve, key=lambda row: row[1])
            self.assertTrue(0.35 < cp < 0.5, (blades, design, cp))
            self.assertLess(abs(tsr - design) / design, 0.25, (blades, design, tsr))
        sections = cad.turbine_sections(dict(design_tsr=6.0))
        chords = [s[1] for s in sections]
        angles = [s[2] for s in sections]
        self.assertTrue(all(a > b for a, b in zip(angles, angles[1:])), "twist must fall towards the tip")
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(chords, chords[1:])), "chord must fall towards the tip")
        self.assertLessEqual(max(chords), 0.12 * 1200.0 + 1e-9)

    def test_power_laws_and_pitch(self):
        """At the same tip-speed ratio the power grows with the cube of the flow speed (apart from
        the Reynolds number); more blade pitch takes power away."""
        p = dict()
        slow = cad.wind_solve(p, flow_speed=6.0, speed=rpm_for(5.0, 6.0, 1200.0))
        fast = cad.wind_solve(p, flow_speed=12.0, speed=rpm_for(5.0, 12.0, 1200.0))
        self.assertAlmostEqual(fast["power_w"] / slow["power_w"], 8.0, delta=8.0 * 0.06)
        self.assertAlmostEqual(fast["tsr"], 5.0, places=6)
        pitched = cad.wind_solve(dict(blade_pitch=8.0), flow_speed=6.0, speed=rpm_for(5.0, 6.0, 1200.0))
        self.assertLess(pitched["power_w"], 0.8 * slow["power_w"])
        # standing still in the wind there is no power, only torque to start
        start = cad.wind_solve(p, flow_speed=8.0, speed=1e-6)
        self.assertGreater(start["torque_nm"], 0.0)
        self.assertLess(start["power_w"], 1e-3)

    def test_design_and_warnings(self):
        design = cad.turbine_design({})
        self.assertEqual(design["warnings"], [])
        text = "\n".join(cad.turbine_text(design))
        self.assertIn("Betz limit", text)
        self.assertIn("Power coefficient", text)
        slow = cad.turbine_design(dict(speed=150.0))
        self.assertTrue(any("too slowly" in w for w in slow["warnings"]), slow["warnings"])
        driven = cad.turbine_design(dict(speed=3000.0))
        self.assertTrue(any("no power" in w for w in driven["warnings"]), driven["warnings"])
        with self.assertRaises(ValueError):
            cad.turbine_geometry(dict(hub_d=1200.0))
        with self.assertRaises(ValueError):
            cad.turbine_geometry(dict(law="table", table="0.5 0.1"))
        data = cad.turbine_data({})
        self.assertGreater(data["best_cp"], 0.3)
        self.assertGreater(len(data["power_curve"]), 10)


class KaplanRunner(unittest.TestCase):
    def test_working_point(self):
        p = dict(kind="kaplan")
        design = cad.turbine_design(p)
        point = design["point"]
        self.assertAlmostEqual(point["head_m"], 3.0, delta=0.01)
        self.assertTrue(0.6 < point["efficiency"] < 0.95, point["efficiency"])
        water = 998.0 * 9.81 * point["flow"] * point["head_m"]
        self.assertAlmostEqual(point["power_w"], point["efficiency"] * water, delta=1e-6 * water)
        self.assertAlmostEqual(point["torque_nm"] * 2.0 * math.pi * 1000.0 / 60.0, point["power_w"], delta=1e-6)
        # the curve: more flow needs more head and gives more power
        heads = [row[1] for row in design["curve"]]
        powers = [row[2] for row in design["curve"]]
        self.assertTrue(all(a < b for a, b in zip(heads, heads[1:])))
        self.assertTrue(all(a < b for a, b in zip(powers[1:], powers[2:])))
        self.assertLess(abs(powers[0]), 0.01 * max(powers))
        self.assertEqual(design["warnings"], [])

    def test_affinity_laws(self):
        """Twice the speed at twice the flow: four times the head, eight times the power."""
        p = dict(kind="kaplan")
        flow = cad.kaplan_working_flow(p)
        one = cad.kaplan_solve(p, flow)
        two = cad.kaplan_solve(p, 2.0 * flow, speed=2000.0)
        self.assertAlmostEqual(two["head_m"] / one["head_m"], 4.0, delta=4.0 * 0.05)
        self.assertAlmostEqual(two["power_w"] / one["power_w"], 8.0, delta=8.0 * 0.05)

    def test_guide_vanes(self):
        """Guide vanes let the runner take the swirl's energy: a better efficiency than without."""
        with_vanes = cad.turbine_design(dict(kind="kaplan"))
        without = cad.turbine_design(dict(kind="kaplan", guide_angle=0.0))
        self.assertGreater(with_vanes["point"]["efficiency"], without["point"]["efficiency"] + 0.05)
        self.assertTrue(any("guide vanes" in w.lower() for w in without["warnings"]))


class Solids(unittest.TestCase):
    def _solid(self, mesh):
        import manifold3d as m3
        import numpy as np
        vertices, triangles = mesh
        solid = m3.Manifold(m3.Mesh(np.asarray(vertices, np.float32), np.asarray(triangles, np.uint32)))
        self.assertEqual(solid.status(), m3.Error.NoError)
        self.assertGreater(solid.volume(), 0.0)
        return solid

    def test_wind_rotor(self):
        meshes = cad.turbine_meshes({})
        self.assertEqual(set(meshes), {"rotor"})
        solid = self._solid(meshes["rotor"])
        low, high = solid.bounding_box()[:3], solid.bounding_box()[3:]
        self.assertLessEqual(max(high[0], high[1], -low[0], -low[1]), 600.0 + 1e-3)
        self.assertLess(low[2], -40.0 - 74.0)                 # the nose reaches upstream

    def test_blade_faces_downstream(self):
        """A turbine blade's curved (suction) side looks downstream, a fan blade's upstream."""
        import numpy as np
        p = cad.turbine_parameters(dict(blades=1, nose=False, bore=0.0))
        g = cad.turbine_geometry(p)
        sections = g["sections"]
        blade = cad._fan_blade_solid(p, [s[:3] for s in sections], g["hub_r"], g["tip_r"], side=-1.0,
                                     outlines=[cad._turbine_outline(p, s[3]) for s in sections])
        vertices = np.asarray(blade.to_mesh().vert_properties)[:, :3]
        middle = vertices[np.abs(vertices[:, 0] - 0.6 * g["tip_r"]) < 0.06 * g["tip_r"]]
        # the leading edge is ahead in the turning direction (+Y at +X) and upstream (−Z)
        lead = middle[np.argmax(middle[:, 1])]
        trail = middle[np.argmin(middle[:, 1])]
        self.assertLess(lead[2], trail[2])

    def test_kaplan_in_pipe(self):
        p = dict(kind="kaplan")
        meshes = cad.turbine_meshes(p)
        self.assertEqual(set(meshes), {"rotor", "casing"})
        rotor, casing = self._solid(meshes["rotor"]), self._solid(meshes["casing"])
        self.assertLess((rotor ^ casing).volume(), 1e-6)
        box, cbox = rotor.bounding_box(), casing.bounding_box()
        self.assertGreaterEqual(box[2], cbox[2])
        self.assertLessEqual(box[5], cbox[5])
        self.assertAlmostEqual(cbox[3], 100.0 + 1.0 + 3.0, delta=0.5)
        bare = cad.turbine_meshes(dict(p, casing=False))      # the runner alone is the same rotor
        self.assertEqual(set(bare), {"rotor"})
        self.assertAlmostEqual(self._solid(bare["rotor"]).volume(), rotor.volume(), delta=1e-6 * rotor.volume())

    def test_nrel_blade_solid(self):
        """A table with thick and round root sections still gives one clean solid."""
        meshes = cad.turbine_meshes(nrel_5mw())
        solid = self._solid(meshes["rotor"])
        self.assertAlmostEqual(solid.bounding_box()[3], 63000.0, delta=63.0)


class Dialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_kind_switch_and_errors(self):
        dialog = cad.TurbineDialog(None, {})
        self.assertTrue(dialog.buttons.button(cad.QDialogButtonBox.Ok).isEnabled())
        dialog.kind.setCurrentIndex(dialog.kind.findData("kaplan"))
        p = dialog.parameters()
        self.assertEqual((p["kind"], p["fluid"], p["diameter"], p["law"]), ("kaplan", "water", 200.0, "angles"))
        self.assertFalse(dialog._inputs["guide_angle"].isHidden())
        self.assertTrue(dialog._inputs["flow_speed"].isHidden())
        self.assertIn("Kaplan", dialog.info.text())
        dialog._inputs["hub_d"].setValue(195.0)
        self.assertFalse(dialog.buttons.button(cad.QDialogButtonBox.Ok).isEnabled())
        self.assertIn("hub", dialog.info.text().lower())


if __name__ == "__main__":
    unittest.main()
