"""Rotating parts in the studies (Phase 9e).

Gates: the natural frequencies of a spinning blade match beam theory (flapwise: stiffened by
the centrifugal tension; lagwise: also softened by the spin); an actuator disk on a fan's curve
blows on that curve; fan and pump curves of the project feed the studies by themselves; the air
force on a part comes out with the right sign and size.

Run from the repository folder:   python -m unittest tests.test_rotors -v   (about 3 minutes)
"""
import json
import math
import os
import sys
import types
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
try:
    import qt_modern_style  # noqa: F401
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "not installed"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import numpy as np  # noqa: E402
import SimpleCAD as cad  # noqa: E402
import simplecad_simulation as sim  # noqa: E402
import simplecad_structural as structural  # noqa: E402

LENGTH, WIDTH, THICK, HUB = 100.0, 20.0, 2.0, 20.0     # blade mm; the hub reaches out to HUB mm


def _face(study, index, normal):
    body = study["components"][index]["bodies"][0]
    V = np.asarray(body["vertices"], float)
    T = np.asarray(body["triangles"], np.int64).reshape(-1, 3)
    for k, item in enumerate(body["faces"]):
        P = V[T[np.asarray(item["tris"], np.int64)]]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).sum(0)
        if np.allclose(n / np.linalg.norm(n), normal, atol=1e-6):
            return k
    raise KeyError(normal)


def rotor_study(rpm, lagwise=False, support=True):
    """A hub with two aluminium blades along ±X, turning about Z. Flapwise: the blades are thin
    along Z (they bend out of the plane of rotation); lagwise: thin along Y (in the plane)."""
    depth = WIDTH if lagwise else THICK
    blade = [LENGTH, THICK, WIDTH] if lagwise else [LENGTH, WIDTH, THICK]
    study = sim.study_new()
    sim.study_add_primitive(study, "block", {"size": [2 * HUB, 30.0, depth]}, "Hub", (0, 0, 0), 0.0, "Aluminium")
    for side in (1, -1):
        sim.study_add_primitive(study, "block", {"size": blade}, "Blade", (side * (HUB + LENGTH / 2), 0, 0),
                                0.0, "Aluminium")
    study["settings"].update(mode="structural", struct_analysis="modal", struct_mesh_mm=5.0, struct_modes=4)
    names = [c["name"] for c in study["components"]]
    if support:
        fix = sim.condition_new("support_fixed", "Clamp")
        fix["faces"] = [{"component": names[0], "body": 0, "face": _face(study, 0, (0, 0, z))} for z in (1, -1)]
        study["conditions"].append(fix)
    if rpm:
        spin = sim.condition_new("rotation", "Spin")
        spin["rpm"] = float(rpm)
        # the top faces of hub and blades together: axis Z through the middle
        spin["faces"] = [{"component": n, "body": 0, "face": _face(study, i, (0, 0, 1))} for i, n in enumerate(names)]
        study["conditions"].append(spin)
    return study


def beam_frequency(rpm, lagwise=False, elements=100):
    """First bending frequency (Hz) of the blade as an Euler–Bernoulli beam clamped at radius HUB,
    with the centrifugal tension T(r) = ρAΩ²(R² − r²)/2 and, lagwise, the spin softening −Ω²m."""
    import scipy.linalg
    mech = structural.mechanical_properties(sim.material_properties("Aluminium"))
    E, rho = mech["E"], mech["rho"]
    A, I = WIDTH * THICK, WIDTH * THICK ** 3 / 12.0
    omega = 2.0 * math.pi * rpm / 60.0
    h = LENGTH / elements
    n = 2 * elements + 2
    K, M = np.zeros((n, n)), np.zeros((n, n))
    k = E * I / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                   [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
    m = rho * A * h / 420.0 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                        [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
    g = np.array([[36, 3 * h, -36, 3 * h], [3 * h, 4 * h * h, -3 * h, -h * h],
                  [-36, -3 * h, 36, -3 * h], [3 * h, -h * h, -3 * h, 4 * h * h]]) / (30.0 * h)
    tip = HUB + LENGTH
    for e in range(elements):
        r = HUB + (e + 0.5) * h
        tension = rho * A * omega ** 2 * (tip ** 2 - r ** 2) / 2.0
        dofs = slice(2 * e, 2 * e + 4)
        K[dofs, dofs] += k + tension * g - (omega ** 2 * m if lagwise else 0.0)
        M[dofs, dofs] += m
    values = scipy.linalg.eigh(K[2:, 2:], M[2:, 2:], eigvals_only=True)
    return math.sqrt(values[0]) / (2.0 * math.pi)


@unittest.skipIf(structural.missing_packages(), "gmsh is not installed")
class SpinningBlade(unittest.TestCase):
    def test_still_blade_matches_beam_theory(self):
        result = sim.solve_study(rotor_study(0))
        mech = structural.mechanical_properties(sim.material_properties("Aluminium"))
        analytic = 1.8751 ** 2 / (2.0 * math.pi) * math.sqrt(
            mech["E"] * WIDTH * THICK ** 3 / 12.0 / (mech["rho"] * WIDTH * THICK * LENGTH ** 4))
        self.assertAlmostEqual(beam_frequency(0), analytic, delta=0.001 * analytic)
        # both blades alike: a pair of modes at the clamped blade's frequency (the plate of
        # 20 mm width a little stiffer than the beam)
        first = result["frequencies"][:2]
        for f in first:
            self.assertLess(abs(f / analytic - 1.0), 0.03, (f, analytic))

    def test_centrifugal_stiffening_flapwise(self):
        still = sim.solve_study(rotor_study(0))["frequencies"][0]
        for rpm in (6000, 12000):
            result = sim.solve_study(rotor_study(rpm))
            f = result["frequencies"][0]
            self.assertLess(abs(f / beam_frequency(rpm) - 1.0), 0.03, (rpm, f, beam_frequency(rpm)))
            # the rise itself, without the small offset of plate against beam, within 1.5 %
            rise = beam_frequency(rpm) / beam_frequency(0)
            self.assertLess(abs(f / still / rise - 1.0), 0.015, (f / still, rise))
            self.assertTrue(any("rpm" in note and "Coriolis" in note for note in result["messages"] +
                                result.get("notes", []) + result["summary"]), result["messages"])

    def test_spin_softening_lagwise(self):
        still = sim.solve_study(rotor_study(0, lagwise=True))["frequencies"][0]
        fast = sim.solve_study(rotor_study(12000, lagwise=True))["frequencies"][0]
        expected = beam_frequency(12000, lagwise=True) / beam_frequency(0, lagwise=True)
        self.assertLess(abs(fast / still / expected - 1.0), 0.015, (fast / still, expected))
        # in the plane of rotation the blade gains less than out of it (by Ω² in ω²)
        self.assertLess(expected, beam_frequency(12000) / beam_frequency(0) - 0.05)

    def test_turning_part_needs_a_support(self):
        with self.assertRaises(sim.ThermalError):
            sim.solve_study(rotor_study(6000, support=False))


SMALL_FAN = {"speed": 4000.0, "diameter": 38.0, "hub_d": 16.0, "chord_root": 10.0, "chord_tip": 14.0,
             "hub_length": 8.0, "bore": 2.0, "frame": False}


def rotor_object(parameters, name="Fan 1 rotor"):
    data = cad.fan_data(parameters)
    vertices, triangles = cad.fan_meshes(parameters)["rotor"]
    return {"type": "imported", "name": name, "tree_item": None, "parent": None, "visible": True,
            "opacity": 1.0, "color": (0.3, 0.55, 0.85), "position": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0], "mesh_vertices": vertices, "triangles": triangles,
            "faces": cad._mesh_face_records([], triangles), "mesh_faces": [], "source_format": "fan",
            "fixed_position": False, "solid": (list(vertices), triangles), "material": "ABS",
            "fan": dict(data, role="rotor", set="Fan 1")}


def study_with(objects, rotation=(0, 90, 0)):
    assembly = cad.assembly_new()
    study = sim.study_new()
    for entry in objects:
        for item in cad.assembly_add_project_components(assembly, entry, objects):
            study["components"].append({
                "name": item["name"], "visible": True, "kind": "project", "position": [0.0, 0.0, 0.0],
                "rotation": list(rotation), "pivot": list(item["pivot"]),
                "bodies": [sim.thermal_body_from_assembly(b, b.get("material")) for b in item["bodies"]],
                "source_name": item["source_name"]})
    return study


def saved_and_loaded(study):
    """The study as it comes back from a .thermal file or the project."""
    return sim.study_from_data(json.loads(json.dumps(sim.study_to_data(study),
                                                     default=sim.cad._json_default)))


class ActuatorDisk(unittest.TestCase):
    def test_disc_follows_the_rotor(self):
        objects = [rotor_object(SMALL_FAN)]
        study = study_with(objects)
        changed, messages = sim.study_rotor_discs(study, objects)
        self.assertEqual(changed, ["Fan 1 rotor disc"])
        disc = next(c for c in study["components"] if c.get("rotor_disc_of"))
        self.assertEqual(disc["flow"]["diameter"], 38.0)
        self.assertEqual(disc["flow"]["flow_mode"], "curve")
        # turned like the rotor: its axis along world X
        self.assertEqual(disc["rotation"], [0.0, 90.0, 0.0])
        # a second call updates the same disc; a removed rotor takes its disc along
        sim.study_rotor_discs(study, objects)
        self.assertEqual(sum(1 for c in study["components"] if c.get("rotor_disc_of")), 1)
        study["components"] = [c for c in study["components"] if c["kind"] != "project"]
        _changed, messages = sim.study_rotor_discs(study, objects)
        self.assertFalse(any(c.get("rotor_disc_of") for c in study["components"]))
        self.assertTrue(any("removed" in m for m in messages))

    def test_disc_is_still_the_rotors_after_loading(self):
        objects = [rotor_object(SMALL_FAN)]
        study = study_with(objects)
        sim.study_rotor_discs(study, objects)
        study = saved_and_loaded(study)
        # the loaded disc is updated, no second one is put on top of it
        sim.study_rotor_discs(study, objects)
        self.assertEqual([c["name"] for c in study["components"]], ["Fan 1 rotor", "Fan 1 rotor disc"])
        self.assertEqual(study["components"][1]["rotor_disc_of"], "Fan 1 rotor")
        # and it still goes with its rotor
        del study["components"][0]
        sim.study_rotor_discs(study, objects)
        self.assertEqual(study["components"], [])

    def test_discs_left_by_an_earlier_version(self):
        """A study loaded by a version that forgot whose disc a disc is got one more disc with
        every run. They are sorted out: one disc per rotor, a fan of another name is left alone."""
        objects = [rotor_object(SMALL_FAN)]
        study = study_with(objects)
        sim.study_rotor_discs(study, objects)
        flow = study["components"][1]["flow"]
        sim.study_add_flow_item(study, "fan", flow, "Fan 1 rotor disc", (0, 0, 0))       # → "… disc (2)"
        sim.study_add_flow_item(study, "fan", flow, "Fan 1", (50, 0, 0))
        for stored in (True, False):               # with the newest disc still known, and with none
            for component in study["components"][1:]:
                component.pop("rotor_disc_of", None)
            if stored:
                study["components"][2]["rotor_disc_of"] = "Fan 1 rotor"
            again = saved_and_loaded(study)
            _changed, messages = sim.study_rotor_discs(again, objects)
            names = [c["name"] for c in again["components"]]
            self.assertEqual(len(names), 3)
            self.assertIn("Fan 1", names)
            self.assertEqual(sum(1 for c in again["components"] if c.get("rotor_disc_of")), 1)
            self.assertEqual(sum("earlier version" in m for m in messages), 1)

    def test_propeller_and_wheel(self):
        propeller = rotor_object(dict(SMALL_FAN, kind="propeller"), "Prop")
        study = study_with([propeller])
        changed, _messages = sim.study_rotor_discs(study, [propeller])
        self.assertEqual(len(changed), 1)
        wheel = rotor_object({"kind": "centrifugal"}, "Wheel")
        study = study_with([wheel])
        changed, messages = sim.study_rotor_discs(study, [wheel])
        self.assertEqual(changed, [])
        self.assertTrue(any("centrifugal" in m for m in messages))

    def test_disc_blows_on_the_curve(self):
        """Free in the room the disc settles on its fan's curve: the static pressure it makes at
        its flow is the curve's within a few %, and the flow is a little below the curve's free
        flow (an open rotor also loses its jet's swirl-free dynamic pressure; momentum theory)."""
        objects = [rotor_object(SMALL_FAN)]
        study = study_with(objects)
        sim.study_rotor_discs(study, objects)
        study["components"] = [c for c in study["components"] if c["kind"] != "project"]
        sim.study_add_primitive(study, "block", {"size": [10.0, 10.0, 10.0]}, "Heater", (150.0, 0.0, 0.0),
                                1.0, "Aluminium")
        study["settings"].update(mode="airflow", flow_max_cells=30000, radiation=False)
        result = sim.solve_study(study)
        line = next(s for s in result["summary"] if "rotor disc:" in s)
        flow = float(line.split("rotor disc: ")[1].split(" m³/h")[0])
        static = float(line.split(" at ")[-1].split(" Pa")[0])
        curve = np.asarray(cad.fan_data(SMALL_FAN)["curve"], float)
        free = curve[-1, 0]
        self.assertTrue(0.8 * free < flow < free, (flow, free))
        on_curve = float(np.interp(flow, curve[:, 0], curve[:, 1]))
        self.assertLess(abs(static - on_curve), 0.05 * curve[0, 1] + 0.5, (static, on_curve))


class ProjectCurves(unittest.TestCase):
    def test_fan_item_follows_the_project_fan(self):
        objects = [rotor_object(SMALL_FAN)]
        study = sim.study_new()
        item = sim.study_add_flow_item(study, "fan", sim.flow_new("fan"), "Fan", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        fans = sim.project_fans(objects)
        flow = sim.flow_from_project_fan(sim.flow_settings(item["flow"], "fan"), fans["Fan 1"])
        flow["source"] = "Fan 1"
        sim.flow_set_shape(item, flow)
        self.assertEqual(sim.study_project_curves(study, objects), [])          # up to date
        faster = [rotor_object(dict(SMALL_FAN, speed=6000.0))]
        messages = sim.study_project_curves(study, faster)
        self.assertEqual(len(messages), 1)
        self.assertGreater(item["flow"]["max_m3h"], 1.4 * flow["max_m3h"])     # Q ∝ n
        self.assertEqual(item["flow"]["source"], "Fan 1")
        # the link survives saving
        self.assertEqual(sim.flow_settings(item["flow"], "fan")["source"], "Fan 1")
        # a fan gone from the project leaves the copy as it is
        self.assertEqual(sim.study_project_curves(study, []), [])

    def test_coolant_follows_the_project_pump(self):
        data = cad.gear_pump_data({})
        objects = [{"name": "Gear pump 1 housing", "gear_pump": dict(data, role="housing", set="Gear pump 1")}]
        study = sim.study_new()
        coolant = sim.condition_new("coolant", "Channel")
        coolant["pump_source"] = "Gear pump 1"
        study["conditions"].append(coolant)
        messages = sim.study_project_curves(study, objects)
        self.assertEqual(len(messages), 1)
        self.assertTrue(coolant["pump_curve"])
        self.assertEqual(sim.study_project_curves(study, objects), [])
        # a wider pump (edited in the project) brings its larger flow along by itself
        wider = cad.gear_pump_data({"width": 2.0 * cad.GEAR_PUMP_DEFAULTS["width"]})
        objects[0]["gear_pump"] = dict(wider, role="housing", set="Gear pump 1")
        before = coolant["pump_curve"][-1][0]
        self.assertEqual(len(sim.study_project_curves(study, objects)), 1)
        self.assertGreater(coolant["pump_curve"][-1][0], 1.8 * before)


class AirForces(unittest.TestCase):
    def test_cube_in_the_wind(self):
        """A cube in the stream: drag along the flow of the order of Cd ≈ 1 (coarse grid), no lift."""
        study = sim.study_new()
        sim.study_add_primitive(study, "block", {"size": [50.0, 50.0, 50.0]}, "Cube", (0, 0, 0), 0.0, "Aluminium")
        sim._wind_tunnel_settings(study, 5.0)
        study["settings"]["flow_max_cells"] = 20000
        result = sim.solve_study(study)
        body = result["bodies"][0]
        reference = 0.5 * 1.2 * 5.0 ** 2 * 0.05 ** 2
        self.assertTrue(0.4 < body["drag"] / reference < 2.0, body["drag"] / reference)
        self.assertLess(abs(body["lift"]), 0.1 * body["drag"])
        self.assertTrue(any("Air force on 'Cube'" in line for line in result["summary"]))

    def test_wing_tunnel_setup(self):
        study = sim.wind_tunnel_study({}, alpha=6.0)
        self.assertEqual(study["settings"]["mode"], "airflow")
        self.assertEqual(study["settings"]["flow_sides"]["-X"], "inlet")
        self.assertEqual(study["settings"]["inlet_speed"], 15.0)
        self.assertAlmostEqual(study["settings"]["flow_cell_mm"], 200.0 * 0.12 / 4.0)   # NACA 2412
        component = study["components"][0]
        self.assertAlmostEqual(sim.wing_tunnel_alpha(component), 6.0, places=9)
        # the nose comes up
        nose = cad.assembly_world_point(component, np.array([-50.0, 0.0, 0.0]))
        self.assertGreater(nose[2], 0.0)

    def test_wings_of_the_project(self):
        data = cad.wing_data({"alpha": 5.0})
        vertices, triangles = cad.wing_meshes({})["wing"]
        wing = {"type": "imported", "name": "Wing 1", "tree_item": None, "parent": None, "visible": True,
                "opacity": 1.0, "color": (0.8, 0.8, 0.8), "position": [0.0, 0.0, 0.0],
                "rotation": [0.0, 0.0, 0.0], "mesh_vertices": vertices, "triangles": triangles,
                "faces": cad._mesh_face_records([], triangles), "mesh_faces": [], "source_format": "wing",
                "fixed_position": False, "solid": (list(vertices), triangles), "material": "ABS",
                "wing": dict(data, set="Wing 1")}
        study = study_with([wing], rotation=(0, 0, 0))
        changed, _messages = sim.study_wind_tunnel(study, [wing])
        self.assertEqual(changed, [study["components"][0]["name"]])
        self.assertAlmostEqual(sim.wing_tunnel_alpha(study["components"][0]), 5.0, places=9)
        self.assertEqual(study["settings"]["flow_sides"]["-X"], "inlet")
        self.assertAlmostEqual(study["settings"]["flow_cell_mm"], 6.0)
        self.assertEqual(sim.study_wind_tunnel(sim.study_new(), [wing]), ([], []))
        # a saved and loaded study still knows its wing (lift and drag of the results need it)
        self.assertEqual(saved_and_loaded(study)["components"][0]["wing_of"],
                         study["components"][0]["wing_of"])


if __name__ == "__main__":
    unittest.main()
