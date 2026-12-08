"""Wing tool (Phase 9d): lift and drag by a nonlinear lifting line of horseshoe vortices.

Gates: an elliptical wing has exactly the induced drag of lifting-line theory, CDi = CL² / (π·AR),
and the lift slope a / (1 + a / (π·AR)); a thin airfoil's lift slope is near 2π.
"""
import math
import os
import sys
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import SimpleCAD as cad  # noqa: E402

TWO_PI = 2.0 * math.pi


def elliptic(aspect, **changes):
    """An elliptical wing of 1 m span with the aspect ratio `aspect` (area π/4 · span · root chord)."""
    p = dict(planform="elliptic", span=1000.0, chord_root=4.0 * 1000.0 / (math.pi * aspect), airfoil="naca0012")
    p.update(changes)
    return p


class Theory(unittest.TestCase):
    def test_elliptic_induced_drag(self):
        """CDi = CL² / (π·AR): span efficiency 1 within 1 %, for slender and stubby wings."""
        for aspect in (4.0, 8.0, 20.0):
            for alpha in (2.0, 6.0):
                result = cad.wing_solve(elliptic(aspect), alpha=alpha, section_slope=TWO_PI)
                self.assertTrue(result["converged"])
                theory = result["cl"] ** 2 / (math.pi * aspect)
                self.assertLess(abs(result["cdi"] - theory) / theory, 0.01, (aspect, alpha, result["cdi"], theory))
                self.assertAlmostEqual(result["efficiency"], 1.0, delta=0.01)

    def test_elliptic_lift_slope(self):
        """With a thin airfoil's 2π the wing's lift slope is 2π / (1 + 2/AR) within 1 %."""
        for aspect in (4.0, 8.0, 20.0, 100.0):
            result = cad.wing_solve(elliptic(aspect), alpha=4.0, section_slope=TWO_PI)
            slope = result["cl"] / math.radians(4.0)
            theory = TWO_PI / (1.0 + 2.0 / aspect)
            self.assertLess(abs(slope - theory) / theory, 0.01, (aspect, slope, theory))

    def test_thin_airfoil_slope(self):
        """The airfoil model's lift slope is thin-airfoil theory's 2π less 10 % for the boundary
        layer; a very slender wing comes close to it."""
        lifts = [cad.airfoil_coefficients("naca0012", math.radians(a), 1.0e6)[0] for a in (-2.0, 2.0)]
        slope = (lifts[1] - lifts[0]) / math.radians(4.0)
        self.assertLess(abs(slope - TWO_PI) / TWO_PI, 0.11)
        self.assertAlmostEqual(slope, 0.9 * TWO_PI, places=6)
        wing = cad.wing_solve(elliptic(100.0, speed=40.0), alpha=3.0)
        finite = wing["cl"] / math.radians(3.0)
        self.assertLess(abs(finite - slope / (1.0 + slope / (math.pi * 100.0))) / slope, 0.02)

    def test_planforms(self):
        """Classical span efficiencies: a rectangular wing of aspect ratio 6 about 0.95 (Glauert),
        a wing tapered to 0.4 nearly elliptical."""
        rectangle = cad.wing_solve(dict(span=1200.0, chord_root=200.0, taper=1.0, airfoil="naca0012"),
                                   alpha=5.0, section_slope=TWO_PI)
        self.assertTrue(0.93 < rectangle["efficiency"] < 0.98, rectangle["efficiency"])
        tapered = cad.wing_solve(dict(span=1200.0, chord_root=200.0, taper=0.4, airfoil="naca0012"),
                                 alpha=5.0, section_slope=TWO_PI)
        self.assertGreater(tapered["efficiency"], 0.98)

    def test_winglets_cut_induced_drag(self):
        plain = cad.wing_solve({}, alpha=4.0)
        winglets = cad.wing_solve(dict(winglet=True), alpha=4.0)
        k_plain = plain["cdi"] / plain["cl"] ** 2
        k_winglets = winglets["cdi"] / winglets["cl"] ** 2
        self.assertLess(k_winglets, 0.9 * k_plain)
        self.assertGreater(k_winglets, 0.6 * k_plain)

    def test_symmetry_and_zero_lift(self):
        """A symmetric airfoil gives no lift at 0° and equal and opposite lift at ±α; the camber of
        a NACA 2412 shifts the zero lift to about −2°."""
        p = dict(airfoil="naca0012")
        self.assertAlmostEqual(cad.wing_solve(p, alpha=0.0)["cl"], 0.0, delta=1e-6)
        up, down = cad.wing_solve(p, alpha=5.0), cad.wing_solve(p, alpha=-5.0)
        self.assertAlmostEqual(up["cl"], -down["cl"], delta=1e-6)
        design = cad.wing_design({})
        self.assertAlmostEqual(design["zero_alpha"], -2.1, delta=0.3)
        sections = cad.wing_solve({}, alpha=4.0)["sections"]
        lifts = [s[1] for s in sections]
        self.assertTrue(np.allclose(lifts, lifts[::-1], atol=1e-6), "left and right half must carry the same")

    def test_array_model_matches(self):
        for name in ("naca2412", "naca0012", "arc", "flat"):
            angles = np.radians(np.linspace(-180.0, 180.0, 361))
            for reynolds in (8.0e3, 1.0e5, 3.0e6):
                arrays = cad.airfoil_coefficients_array(name, angles, np.full_like(angles, reynolds))
                for k, angle in enumerate(angles):
                    single = cad.airfoil_coefficients(name, float(angle), reynolds)
                    for i in range(3):
                        self.assertAlmostEqual(arrays[i][k], single[i], places=12)


class Stall(unittest.TestCase):
    def test_lift_curve_and_stall(self):
        design = cad.wing_design({})
        self.assertTrue(0.9 < design["cl_max"] < 1.4, design["cl_max"])
        self.assertTrue(9.0 <= design["stall_alpha"] <= 15.0, design["stall_alpha"])
        self.assertEqual(design["warnings"], [])
        past = cad.wing_design(dict(alpha=18.0))
        self.assertTrue(any("stalled" in w for w in past["warnings"]), past["warnings"])
        close = cad.wing_design(dict(alpha=design["stall_alpha"] - 1.0))
        self.assertTrue(close["warnings"], "a warning near the stall")
        # every point of the lift curve is finite and physical, also past the stall
        for alpha, cl, cd, _ok in design["polar"]:
            self.assertTrue(-2.0 < cl < 2.0 and 0.0 < cd < 2.0, (alpha, cl, cd))

    def test_washout_moves_the_stall_inwards(self):
        swept = dict(sweep=30.0, taper=0.3)
        tips = cad.wing_design(swept)
        self.assertTrue(any("tips" in w for w in tips["warnings"]), tips["warnings"])
        stall = cad.wing_solve(swept, alpha=tips["stall_first"])
        washed = cad.wing_solve(dict(swept, twist=-6.0), alpha=tips["stall_first"])
        self.assertLess(washed["stalled"], stall["stalled"] + 1e-9)

    def test_robust_past_the_stall(self):
        for p in (dict(winglet=True, twist=-2.0), dict(sweep=30.0, taper=0.3, twist=-4.0, winglet=True),
                  dict(airfoil="arc", span=600.0, chord_root=120.0)):
            for alpha, cl, cd, _ok in cad.wing_polar(p):
                self.assertTrue(-2.0 < cl < 2.0 and 0.0 < cd < 2.0, (p, alpha, cl, cd))

    def test_errors(self):
        for bad in (dict(span=-1.0), dict(taper=0.0), dict(planform="elliptic", winglet=True), dict(sweep=80.0)):
            with self.assertRaises(ValueError):
                cad.wing_geometry(bad)


class Solids(unittest.TestCase):
    def _solid(self, mesh):
        import manifold3d as m3
        vertices, triangles = mesh
        solid = m3.Manifold(m3.Mesh(np.asarray(vertices, np.float32), np.asarray(triangles, np.uint32)))
        self.assertEqual(solid.status(), m3.Error.NoError)
        self.assertGreater(solid.volume(), 0.0)
        self.assertEqual(solid.genus(), 0)
        return solid

    def test_shapes(self):
        for p in ({}, dict(winglet=True, sweep=15.0, dihedral=4.0, twist=-3.0), dict(planform="elliptic"),
                  dict(airfoil="arc", winglet=True, winglet_cant=-20.0, dihedral=25.0)):
            solid = self._solid(cad.wing_meshes(p)["wing"])
            box = solid.bounding_box()
            self.assertAlmostEqual(box[1], -box[4], delta=1e-3)          # both halves alike
        box = self._solid(cad.wing_meshes({})["wing"]).bounding_box()
        self.assertAlmostEqual(box[4], 500.0, delta=0.5)
        self.assertAlmostEqual(box[0], -50.0, delta=0.5)                 # leading edge a quarter chord ahead
        up = self._solid(cad.wing_meshes(dict(winglet=True))["wing"]).bounding_box()
        self.assertGreater(up[5], 60.0)                                  # the winglets stand up


class Dialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_rows_and_errors(self):
        dialog = cad.WingDialog(None, {})
        self.assertTrue(dialog.buttons.button(cad.QDialogButtonBox.Ok).isEnabled())
        self.assertTrue(dialog._inputs["winglet_height"].isHidden())
        dialog._inputs["winglet"].setChecked(True)
        self.assertFalse(dialog._inputs["winglet_height"].isHidden())
        dialog._inputs["planform"].setCurrentIndex(dialog._inputs["planform"].findData("elliptic"))
        self.assertTrue(dialog._inputs["winglet"].isHidden())
        self.assertTrue(dialog.buttons.button(cad.QDialogButtonBox.Ok).isEnabled())
        self.assertIn("Elliptical", dialog.info.text())
        p = dialog.parameters()
        self.assertEqual(p["planform"], "elliptic")


if __name__ == "__main__":
    unittest.main()
