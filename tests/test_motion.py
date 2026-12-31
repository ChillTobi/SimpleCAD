"""Springs: the Spring tool's design values and solid, and springs in motion studies
(driver force, static equilibrium) and dynamics (mass, inertia, gravity, dampers). Run with: python -m unittest tests.test_motion"""
import math
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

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


def lever(springs=(), driver=None, steps=10, gravity="none", full=False, friction=None):
    """A lever along +X hinged at the origin about Z, with a coil spring from its tip to POINT."""
    assembly = cad.assembly_new()
    part = cad.assembly_add_component(assembly, "Lever", "import", [box((ARM, 10, 5), (ARM / 2, 0, 0))])
    part["position"] = [0.0, 0.0, 0.0]
    study = mo.study_new()
    ref = {"origin": [0, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
    study["joints"].append({"name": "Hinge", "kind": "revolute", "enabled": True, "base": mo.WORLD,
                            "moving": "Lever", "base_ref": dict(ref), "moving_ref": dict(ref),
                            "angle_limits": None, "slide_limits": None})
    if friction:
        study["joints"][0].update(friction=friction[0], friction_radius=friction[1])
    coil = mo.spring_new("linear", "Coil")
    coil.update(a=mo.WORLD, a_point=[POINT[0], POINT[1], 0.0], b="Lever", b_point=[ARM, 0.0, 0.0],
                rate=RATE, free="value", free_value=FREE)
    study["springs"] += [coil, *springs]
    if driver is not None:
        study["drivers"].append(dict({"name": "Motor", "kind": "speed", "enabled": True,
                                      "joint": "Hinge", "coord": "angle", "speed": 10.0,
                                      "amplitude": 0, "period": 1, "table": []}, **driver))
    study["gravity"] = gravity
    study = mo.study_settings(study)
    study["steps"] = steps
    result = mo.run_study(assembly, study)
    return (assembly, study, result) if full else result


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


MASS = 100 * 10 * 5 * 2.7e-9                    # the aluminium lever in t (N·s²/mm)


def body(kind, springs=(), gravity="none", forces="dynamic", steps=200, duration=1.0, driver=None,
         friction=0.0):
    """The lever box on one joint about / along Z at the origin."""
    assembly = cad.assembly_new()
    part = cad.assembly_add_component(assembly, "Part", "import", [box((ARM, 10, 5), (ARM / 2, 0, 0))])
    part["position"] = [0.0, 0.0, 0.0]
    study = mo.study_new()
    ref = {"origin": [0, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
    study["joints"].append({"name": "J", "kind": kind, "enabled": True, "base": mo.WORLD,
                            "moving": "Part", "base_ref": dict(ref), "moving_ref": dict(ref),
                            "angle_limits": None, "slide_limits": None})
    study["joints"][0]["friction"] = friction
    study["springs"] += list(springs)
    if driver is not None:
        study["drivers"].append(dict({"name": "Motor", "kind": "speed", "enabled": True, "joint": "J",
                                      "coord": "angle", "speed": 10.0, "amplitude": 0, "period": 1,
                                      "table": []}, **driver))
    study.update(forces=forces, gravity=gravity, duration_s=duration)
    study = mo.study_settings(study)
    study["steps"] = steps
    return mo.run_study(assembly, study)


def hanging_spring(**values):
    spring = mo.spring_new("linear", "S")
    spring.update(a=mo.WORLD, a_point=[50, 0, 100.0], b="Part", b_point=[50, 0, 0], rate=RATE,
                  free="value", free_value=80.0, **values)
    return spring


def crossings(times, values):
    """Times at which a curve rises through the middle of its range."""
    y = values - (values.max() + values.min()) / 2
    return [times[i] - y[i] * (times[i + 1] - times[i]) / (y[i + 1] - y[i])
            for i in range(len(y) - 1) if y[i] < 0 <= y[i + 1]]


class MotionDynamics(unittest.TestCase):
    def test_mass_properties(self):
        solid = box((100, 10, 5), (50, 0, 0))
        volume, centre, inertia = mo.mesh_mass_properties(solid["vertices"], solid["triangles"])
        self.assertAlmostEqual(volume, 5000.0, places=6)
        np.testing.assert_allclose(centre, [50, 0, 0], atol=1e-9)
        np.testing.assert_allclose(np.diag(inertia), [5000 * (10 ** 2 + 5 ** 2) / 12,
                                                      5000 * (100 ** 2 + 5 ** 2) / 12,
                                                      5000 * (100 ** 2 + 10 ** 2) / 12], rtol=1e-9)
        mass, _centre, _inertia = mo.component_mass({"bodies": [solid]})
        self.assertAlmostEqual(mass, MASS, places=12)

    def test_mass_on_a_spring(self):
        result = body("slider", [hanging_spring()], duration=0.2)
        slide = result["coords"]["J"]["slide"]
        period = float(np.mean(np.diff(crossings(result["times"], slide))))
        self.assertAlmostEqual(period, 2 * math.pi * math.sqrt(MASS / RATE), delta=0.01 * period)
        self.assertAlmostEqual(slide.max(), 40.0, delta=0.5)      # twice the 20 mm stretch
        whole = result["energy"] + result["kinetic"]
        self.assertLess(abs(whole[-1] - whole[0]), 0.05 * whole[0])

    def test_pendulum(self):
        result = body("revolute", gravity="-y", duration=2.0, steps=400)
        angle = result["coords"]["J"]["angle"]
        self.assertAlmostEqual(angle.min(), -180.0, delta=0.5)    # let go level: swings to level
        inertia = MASS * (100 ** 2 + 10 ** 2) / 12 + MASS * 50 ** 2
        small = 2 * math.pi * math.sqrt(inertia / (MASS * mo.GRAVITY_MM_S2 * 50))
        period = float(np.mean(np.diff(crossings(result["times"], angle))))
        self.assertAlmostEqual(period, 1.180341 * small, delta=0.005 * period)   # 90° swings

    def test_damper(self):
        damping = 0.001                                           # N·s/mm
        result = body("slider", [hanging_spring(damping=damping)], duration=0.1, steps=400)
        slide = result["coords"]["J"]["slide"] - 20.0
        peaks = [slide[i] for i in range(1, len(slide) - 1) if slide[i - 1] < slide[i] >= slide[i + 1]]
        zeta = damping / (2 * math.sqrt(RATE * MASS))
        decay = math.exp(-2 * math.pi * zeta / math.sqrt(1 - zeta ** 2))
        self.assertAlmostEqual(peaks[1] / peaks[0], decay, delta=0.03)
        self.assertAlmostEqual(peaks[2] / peaks[1], decay, delta=0.03)

    def test_weight_on_a_driver(self):
        result = body("revolute", gravity="-y", forces="static", steps=9, duration=9.0, driver={})
        for k in (0, 6, 9):                                       # 0°, 60°, 90°
            moment = MASS * mo.GRAVITY_MM_S2 * 50 * math.cos(math.radians(10.0 * k)) / 1000.0
            self.assertAlmostEqual(result["driver_forces"]["Motor"]["force"][k], moment, places=7)

    def test_driver_speeds_the_part_up(self):
        result = body("revolute", steps=200, duration=1.0,
                      driver={"kind": "oscillate", "amplitude": 30.0, "period": 1.0})
        times, angle = result["times"], np.radians(result["coords"]["J"]["angle"])
        inertia = MASS * (100 ** 2 + 10 ** 2) / 12 + MASS * 50 ** 2
        torque = inertia * np.gradient(np.gradient(angle, times), times) / 1000.0
        got = result["driver_forces"]["Motor"]["force"]
        self.assertGreater(np.abs(torque[20:180]).max(), 5e-4)
        np.testing.assert_allclose(got[20:180], torque[20:180], atol=0.03 * np.abs(torque).max())


class JointReactions(unittest.TestCase):
    def test_hinge_carries_the_spring(self):
        result = lever(driver={}, steps=4)
        hinge = result["reactions"]["Hinge"]
        self.assertEqual((hinge["base"], hinge["moving"]), (mo.WORLD, "Lever"))
        for k in range(5):
            a = math.radians(result["coords"]["Hinge"]["angle"][k])
            tip = ARM * np.array([math.cos(a), math.sin(a)])
            d = POINT - tip
            pull = RATE * (np.linalg.norm(d) - FREE) * d / np.linalg.norm(d)
            np.testing.assert_allclose(hinge["force"][k][:2], -pull, atol=1e-7)      # on the lever
            np.testing.assert_allclose(hinge["moment"][k], 0.0, atol=1e-6)           # the motor turns it
            np.testing.assert_allclose(hinge["point"][k], 0.0, atol=1e-9)

    def test_loads_on_a_part_balance(self):
        torsion = dict(mo.spring_new("joint", "Torsion"), joint="Hinge", coord="angle", rate=100.0)
        assembly, study, result = lever(springs=[torsion], driver={}, steps=6, gravity="-y", full=True)
        mass, centre = result["masses"]["Lever"]
        for frame in (0, 3, 6):
            loads = mo.part_loads(assembly, result, "Lever", frame)
            titles = {load["title"] for load in loads}      # (the torsion spring is relaxed at 0°)
            self.assertTrue({"Driver Motor", "Joint Hinge", "Spring Coil"} <= titles, titles)
            self.assertEqual("Spring Torsion" in titles, frame > 0)
            # in the lever's own axes: its weight turns with it
            a = math.radians(result["coords"]["Hinge"]["angle"][frame])
            turn = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
            weight = turn @ (mass * np.asarray(result["gravity"]))
            force = weight + sum(np.asarray(load["force"]) for load in loads)
            moment = np.cross(centre, weight) + sum(
                np.asarray(load["moment"]) + np.cross(load["point"], load["force"]) for load in loads)
            np.testing.assert_allclose(force, 0.0, atol=1e-6)
            np.testing.assert_allclose(moment, 0.0, atol=1e-4)

    def test_pendulum_bearing_load(self):
        # a bar let go level: at the bottom the hinge carries m·g·(1 + 2·m·r²/I)
        result = body("revolute", gravity="-y", duration=0.3, steps=120)
        angle = result["coords"]["J"]["angle"]
        bottom = int(np.argmin(np.abs(angle + 90.0)))
        inertia = MASS * (100 ** 2 + 10 ** 2) / 12 + MASS * 50 ** 2
        expected = MASS * mo.GRAVITY_MM_S2 * (1 + 2 * MASS * 50 ** 2 / inertia)
        force = np.linalg.norm(result["reactions"]["J"]["force"][bottom])
        self.assertAlmostEqual(force, expected, delta=0.01 * expected)
        self.assertTrue(any("carries up to" in line for line in result["summary"]))

    def test_worst_frame_and_record(self):
        assembly, study, result = lever(driver={}, steps=10, full=True)
        frame, total = mo.worst_frame(assembly, result, "Lever")
        sizes = np.linalg.norm(result["reactions"]["Hinge"]["force"], axis=1)
        self.assertEqual(frame, int(np.argmax(sizes)))
        self.assertAlmostEqual(total, sizes.max())
        record = mo.motion_loads_record(assembly, study, result, "Lever", frame)
        self.assertEqual(record["part"], "Lever")
        self.assertAlmostEqual(record["time"], result["times"][frame])
        self.assertTrue(any(load["kind"] == "joint" for load in record["loads"]))


class Friction(unittest.TestCase):
    def test_motor_works_against_hinge_friction(self):
        plain = lever(driver={}, steps=40)
        rough = lever(driver={}, steps=40, friction=(0.2, 5.0))
        for k in (5, 20, 40):
            carried = np.linalg.norm(plain["reactions"]["Hinge"]["force"][k])
            extra = (rough["driver_forces"]["Motor"]["force"][k] -
                     plain["driver_forces"]["Motor"]["force"][k]) * 1000.0
            # turning forwards: μ × hinge force × pin radius more
            self.assertAlmostEqual(extra, 0.2 * carried * 5.0, delta=0.02 * 0.2 * carried * 5.0)
        # the loss is that torque over the angle turned
        angle = np.radians(plain["coords"]["Hinge"]["angle"])
        carried = np.linalg.norm(plain["reactions"]["Hinge"]["force"], axis=1)
        work = float(np.sum(0.2 * 5.0 * carried[1:] * np.diff(angle)))
        self.assertAlmostEqual(rough["friction_loss"][-1], work, delta=0.02 * work)
        self.assertIsNone(plain["friction_loss"])

    def test_sliding_mass_loses_amplitude(self):
        # a mass on a level slide swings on a spring: every half swing is 2·μ·m·g/k shorter
        spring = hanging_spring()
        spring["rate"] = 0.05
        result = body("slider", [spring], gravity="-y", duration=0.2, steps=400, friction=0.5)
        slide = result["coords"]["J"]["slide"]
        loss = 2 * 0.5 * MASS * mo.GRAVITY_MM_S2 / 0.05
        first = int(np.argmax(slide[:300]))
        self.assertAlmostEqual(slide[first], 40.0 - loss, delta=0.1 * loss)
        back = slide[first:].min()
        self.assertAlmostEqual(back, 2 * loss, delta=0.15 * loss)
        self.assertGreater(result["friction_loss"][-1], 0.0)


class CamAndLimits(unittest.TestCase):
    TABLE = [[0, 0], [90, 5], [180, 10], [270, 5]]

    def test_cam_law(self):
        law = mo.cam_law(self.TABLE, 360.0)
        for angle, lift in self.TABLE + [[360, 0], [450, 5], [-90, 5]]:
            self.assertAlmostEqual(law(angle)[0], lift, places=9)
        for angle in (37.0, 90.0, 200.0, 359.0):               # the slope is that of the curve
            slope = (law(angle + 1e-4)[0] - law(angle - 1e-4)[0]) / 2e-4
            self.assertAlmostEqual(law(angle)[1], slope, places=5)
        level = mo.cam_law([[0, 0], [10, 4]])
        self.assertEqual(level(-5)[0], 0.0)
        self.assertEqual(level(50)[0], 4.0)

    def test_cam_moves_its_follower(self):
        assembly = cad.assembly_new()
        for name, centre in (("Cam", (0, 0, 0)), ("Follower", (100, 0, 0))):
            part = cad.assembly_add_component(assembly, name, "import", [box((20, 20, 5), centre)])
            part["position"] = [0.0, 0.0, 0.0]
        study = mo.study_new()
        for name, kind, moving, x in (("Shaft", "revolute", "Cam", 0.0), ("Guide", "slider", "Follower", 100.0)):
            ref = {"origin": [x, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
            study["joints"].append({"name": name, "kind": kind, "enabled": True, "base": mo.WORLD,
                                    "moving": moving, "base_ref": dict(ref), "moving_ref": dict(ref),
                                    "angle_limits": None, "slide_limits": None})
        study["couplings"].append({"name": "Cam", "kind": "cam", "enabled": True, "a": "Shaft",
                                   "a_coord": "angle", "b": "Guide", "b_coord": "slide",
                                   "table": self.TABLE})
        study["drivers"].append({"name": "Motor", "kind": "speed", "enabled": True, "joint": "Shaft",
                                 "coord": "angle", "speed": 360.0})
        study = mo.study_settings(study)
        study.update(duration_s=1.5, steps=108)
        result = mo.run_study(assembly, study)
        self.assertEqual(result["valid"], 109)
        slide = result["coords"]["Guide"]["slide"]
        for step, lift in ((0, 0), (18, 5), (36, 10), (54, 5), (72, 0), (90, 5), (108, 10)):
            self.assertAlmostEqual(slide[step], lift, places=6)
        self.assertTrue(-0.2 < slide.min() and slide.max() < 10.2)
        self.assertTrue(any("Cam 'Cam': lift 0 … 10 mm" in line for line in result["summary"]))

    def test_driver_power_and_limit(self):
        result = lever(driver={"limit": 1.0}, steps=20)
        data = result["driver_forces"]["Motor"]
        np.testing.assert_allclose(data["power"][1:-1], data["force"][1:-1] * math.radians(10.0), rtol=1e-6)
        self.assertTrue(any("more than its limit of 1 N·m" in text for text in result["messages"]))
        calm = lever(driver={"limit": 100.0}, steps=20)
        self.assertFalse(any("limit" in text for text in calm["messages"]))
        self.assertTrue(any("stays within its limit" in line for line in calm["summary"]))


if __name__ == "__main__":
    unittest.main()
