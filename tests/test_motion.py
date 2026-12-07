"""Springs: the Spring tool's design values and solid, and springs in motion studies
(driver force, static equilibrium). Run with: python -m unittest tests.test_motion"""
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

POINT = np.array([100.0, 50.0])                 # the fixed end of the coil spring
ARM, RATE, FREE = 100.0, 2.0, 30.0              # lever length mm, N/mm, free length mm


def box(size, centre=(0, 0, 0)):
    half, centre = np.asarray(size, float) / 2, np.asarray(centre, float)
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
                        float) * half + centre
    triangles = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return cad.assembly_body("b", vertices, triangles, [])


def lever(springs=(), driver=None, steps=10):
    """A lever along +X hinged at the origin about Z, with a coil spring from its tip to POINT."""
    assembly = cad.assembly_new()
    part = cad.assembly_add_component(assembly, "Lever", "import", [box((ARM, 10, 5), (ARM / 2, 0, 0))])
    part["position"] = [0.0, 0.0, 0.0]
    study = mo.study_new()
    ref = {"origin": [0, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
    study["joints"].append({"name": "Hinge", "kind": "revolute", "enabled": True, "base": mo.WORLD,
                            "moving": "Lever", "base_ref": dict(ref), "moving_ref": dict(ref),
                            "angle_limits": None, "slide_limits": None})
    coil = mo.spring_new("linear", "Coil")
    coil.update(a=mo.WORLD, a_point=[POINT[0], POINT[1], 0.0], b="Lever", b_point=[ARM, 0.0, 0.0],
                rate=RATE, free="value", free_value=FREE)
    study["springs"] += [coil, *springs]
    if driver is not None:
        study["drivers"].append(dict({"name": "Motor", "kind": "speed", "enabled": True,
                                      "joint": "Hinge", "coord": "angle", "speed": 10.0,
                                      "amplitude": 0, "period": 1, "table": []}, **driver))
    study = mo.study_settings(study)
    study["steps"] = steps
    return mo.run_study(assembly, study)


def coil_moment(angle):
    """Length of the coil spring and its moment about the hinge (N·mm) at a lever angle (°)."""
    a = math.radians(angle)
    tip = ARM * np.array([math.cos(a), math.sin(a)])
    d = POINT - tip
    length = float(np.linalg.norm(d))
    force = RATE * (length - FREE) * d / length
    return length, float(tip[0] * force[1] - tip[1] * force[0])


class SpringTool(unittest.TestCase):
    def test_rate_and_stress(self):
        p = cad.spring_parameters({"kind": "compression", "material": "music", "wire_d": 1.0,
                                   "coil_d": 10.0, "turns": 8.0, "free_length": 30.0, "ends": "ground"})
        design = cad.spring_design(p)
        data = cad.spring_data(p)
        # k = G d^4 / (8 D^3 n) with G = 81.5 GPa
        self.assertAlmostEqual(data["rate"], 81500.0 / (8 * 1000 * 8), places=3)
        self.assertAlmostEqual(data["solid_length"], 10.0, places=6)          # (n + 2) d
        self.assertAlmostEqual(data["max_force"], data["rate"] * 20.0, places=6)
        self.assertEqual(design["warnings"], [])

    def test_torsion_rate(self):
        data = cad.spring_data({"kind": "torsion", "material": "music", "wire_d": 1.0,
                                "coil_d": 10.0, "turns": 5.0})
        modulus = data["rate"] * 64 * 10.0 * 5.0 * 180 / math.pi          # E from k per degree
        self.assertTrue(190e3 < modulus < 215e3, modulus)

    def test_too_short(self):
        with self.assertRaises(ValueError):
            cad.spring_design(cad.spring_parameters({"kind": "compression", "wire_d": 1.0,
                                                     "coil_d": 10.0, "turns": 8.0, "free_length": 5.0}))

    def test_solids(self):
        import manifold3d
        for kind, ends in (("compression", "ground"), ("compression", "closed"),
                           ("compression", "open"), ("extension", "ground"), ("torsion", "ground")):
            p = cad.spring_parameters({"kind": kind, "ends": ends})
            vertices, triangles = cad.spring_mesh(p)
            solid = manifold3d.Manifold(manifold3d.Mesh(np.asarray(vertices, np.float32),
                                                        np.asarray(triangles, np.uint32)))
            self.assertEqual(solid.status(), manifold3d.Error.NoError, (kind, ends))
            self.assertGreater(solid.volume(), 0.0)
            if kind == "compression":
                height = np.ptp(np.asarray(vertices)[:, 2])
                self.assertAlmostEqual(height, p["free_length"],
                                       delta=1e-3 if ends == "ground" else 0.2)

    def test_part_gives_values(self):
        data = cad.spring_data({"kind": "compression"})
        solid = ([[0, 0, 0]], [[0, 0, 0]])
        objects = [{"name": "Spring", "type": "imported", "solid": solid, "spring": data},
                   {"name": "Plate", "type": "imported", "solid": solid}]
        component = {"name": "S", "kind": "project", "source_name": "Spring"}
        self.assertEqual(mo.component_spring(component, objects)["rate"], data["rate"])
        self.assertIsNone(mo.component_spring({"name": "P", "kind": "project",
                                               "source_name": "Plate"}, objects))
        spring = mo.spring_new("linear", "S")
        mo.apply_spring_data(spring, data)
        self.assertAlmostEqual(spring["rate"], data["rate"])
        self.assertAlmostEqual(spring["free_value"], data["free_length"])
        self.assertAlmostEqual(spring["min_length"], data["solid_length"])


class MotionSprings(unittest.TestCase):
    def test_driver_torque(self):
        result = lever(driver={}, steps=20)
        self.assertEqual(result["driver_forces"]["Motor"]["unit"], "N·m")
        for k in (0, 10, 20):
            angle = result["coords"]["Hinge"]["angle"][k]
            length, moment = coil_moment(angle)
            self.assertAlmostEqual(result["springs"]["Coil"]["value"][k], length, places=6)
            self.assertAlmostEqual(result["springs"]["Coil"]["force"][k], RATE * (length - FREE), places=5)
            # the motor holds against the spring
            self.assertAlmostEqual(result["driver_forces"]["Motor"]["force"][k], -moment / 1000.0, places=5)
        self.assertAlmostEqual(result["driver_forces"]["Motor"]["force"][0], -4.0, places=6)

    def test_settles_where_moments_balance(self):
        torsion = dict(mo.spring_new("joint", "Torsion"), joint="Hinge", coord="angle", rate=100.0)
        result = lever(springs=[torsion])
        self.assertTrue(result["settling"])
        angle = result["coords"]["Hinge"]["angle"][-1]
        self.assertTrue(5.0 < angle < 15.0, angle)
        _length, moment = coil_moment(angle)
        self.assertAlmostEqual(moment, 100.0 * angle, delta=1e-3 * abs(moment))
        # the torque the torsion spring puts on the joint, in N·m: back towards 0°
        self.assertAlmostEqual(result["springs"]["Torsion"]["force"][-1], -0.1 * angle, delta=1e-5)
        self.assertLess(result["energy"][-1], result["energy"][0])

    def test_table_spring(self):
        """A table with the same line as rate and free length gives the same forces."""
        table = [[10.0, RATE * (10.0 - FREE)], [200.0, RATE * (200.0 - FREE)]]
        plain = lever(driver={}, steps=6)
        import copy
        original = mo.spring_new

        def patched(kind="linear", name="Spring"):
            spring = original(kind, name)
            if name == "Coil":
                spring["table"] = copy.deepcopy(table)
            return spring
        mo.spring_new = patched
        try:
            assembly_result = lever(driver={}, steps=6)
        finally:
            mo.spring_new = original
        coil_table = assembly_result["springs"]["Coil"]["force"]
        np.testing.assert_allclose(coil_table, plain["springs"]["Coil"]["force"], atol=1e-6)
        np.testing.assert_allclose(assembly_result["driver_forces"]["Motor"]["force"],
                                   plain["driver_forces"]["Motor"]["force"], atol=1e-6)

    def test_coil_bind_warning(self):
        result = lever(driver={"speed": 20.0}, steps=10)          # no limit: no warning
        self.assertFalse(any("shortest" in text.lower() or "coil bind" in text.lower()
                             for text in result["messages"] + result["summary"]))
        original = mo.spring_new

        def patched(kind="linear", name="Spring"):
            spring = original(kind, name)
            spring["min_length"] = 45.0
            return spring
        mo.spring_new = patched
        try:
            result = lever(driver={"speed": 20.0}, steps=10)      # the tip comes closer than 45 mm
        finally:
            mo.spring_new = original
        self.assertTrue(any("coil bind" in text.lower() or "shortest" in text.lower()
                            for text in result["messages"] + result["summary"]),
                        result["messages"] + result["summary"])


if __name__ == "__main__":
    unittest.main()
