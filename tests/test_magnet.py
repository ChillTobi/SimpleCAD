"""Electromagnets and relays (Phase 7e): coil, magnetic circuit, shapes, and the links to Motion
(force element, pull-in) and Thermal (coil loss). Run with: python -m unittest tests.test_magnet"""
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
import simplecad_simulation as sim

MU0 = 4e-7 * math.pi
IDEAL = {"fringing": 0.0, "leakage": 1.0, "core": "iron"}       # no corrections: the textbook circuit


def volume(mesh):
    return mo.mesh_mass_properties(*mesh)[0]


class Coil(unittest.TestCase):
    def test_resistance_and_power(self):
        p = {"core_d": 8.0, "coil_length": 20.0, "coil_od": 20.0, "wire_d": 0.2, "voltage": 12.0}
        coil = cad.magnet_coil(p)
        # by hand: winding space 18.4 mm long, 0.2 mm wire is 0.23 mm over the enamel
        per_layer = int(18.4 // 0.23)
        inner = 4.0 + 0.8 + 0.2
        layers = int((10.0 - inner) // 0.23)
        self.assertEqual(coil["turns"], per_layer * layers)
        length = coil["turns"] * math.pi * (2 * inner + layers * 0.23)          # mm
        resistance = 1.724e-5 * length / (math.pi * 0.1 ** 2)
        self.assertAlmostEqual(coil["resistance"], resistance, delta=1e-9 * resistance)
        self.assertAlmostEqual(coil["current"], 12.0 / resistance, places=9)
        self.assertAlmostEqual(coil["power"], 144.0 / resistance, places=9)
        self.assertAlmostEqual(coil["mass_g"], length * math.pi * 0.01 * 8.96e-3, places=9)
        self.assertTrue(0.4 < coil["fill"] < 0.75)

    def test_warm_coil_draws_less(self):
        cold, warm = cad.magnet_coil({"temperature": 20.0}), cad.magnet_coil({"temperature": 100.0})
        self.assertAlmostEqual(warm["resistance"] / cold["resistance"], 1.0 + 0.00393 * 80.0, places=9)
        self.assertLess(warm["power"], cold["power"])
        fixed = cad.magnet_coil({"temperature": 100.0, "drive": "current", "current": 0.2})
        self.assertAlmostEqual(fixed["power"], 0.04 * warm["resistance"], places=9)

    def test_given_turns(self):
        coil = cad.magnet_coil({"turns": 500})
        self.assertEqual(coil["turns"], 500)
        self.assertTrue(any("do not fit" in text for text in
                            cad.magnet_design({"turns": 100000})["warnings"]))


class Circuit(unittest.TestCase):
    def test_plunger_force_by_hand(self):
        p = dict(IDEAL, shape="plunger", gap=2.0, residual=0.05, drive="current", current=0.2)
        solved = cad.magnet_solve(p)
        ampere_turns = cad.magnet_coil(p)["turns"] * 0.2
        area = math.pi * 0.004 ** 2
        # working gap and the plunger's guide gap in series, iron neglected
        reluctance = 2.05e-3 / (MU0 * area) + 0.2e-3 / (MU0 * math.pi * 8e-3 * 2e-3)
        force = (ampere_turns / reluctance) ** 2 / (2 * MU0 * area)
        self.assertAlmostEqual(solved["force"], force, delta=0.03 * force)
        # fringing and leakage as usually estimated: within 25 % of the hand calculation
        usual = cad.magnet_solve(dict(p, fringing=1.0, leakage=0.0, core="steel1010"))["force"]
        self.assertLess(abs(usual - force), 0.25 * force)
        self.assertLess(usual, force)

    def test_inductance_is_turns_squared_by_reluctance(self):
        p = dict(IDEAL, shape="pot", gap=1.0, drive="current", current=0.001, core="steel1010")
        solved = cad.magnet_solve(p)
        geometry = cad.magnet_geometry(p)
        turns = cad.magnet_coil(p)["turns"]
        reluctance = sum(length * 1e-3 / (MU0 * 1500.0 * area * 1e-6)
                         for _name, length, area, _part in geometry["sections"])
        inner, outer = math.pi * 0.004 ** 2, math.pi * (0.012 ** 2 - 0.010 ** 2)
        reluctance += 1.05e-3 / (MU0 * inner) + 1.05e-3 / (MU0 * outer)
        self.assertAlmostEqual(solved["reluctance"], reluctance, delta=0.01 * reluctance)
        self.assertAlmostEqual(solved["inductance"], turns ** 2 / reluctance, delta=0.01 * solved["inductance"])

    def test_saturation_limits_the_force(self):
        p = dict(IDEAL, shape="pot", gap=0.0, drive="current", core="steel1010")
        low, high = cad.magnet_solve(dict(p, current=0.02)), cad.magnet_solve(dict(p, current=2.0))
        self.assertLess(high["force"], 50 * low["force"])            # not 10 000 ×
        self.assertTrue(high["saturated"])
        self.assertLess(max(b for _name, b, _share in high["sections"]), 2.6)
        self.assertFalse(low["saturated"])

    def test_ampere_turns_for_a_force(self):
        p = {"shape": "relay", "gap": 1.0}
        need = cad.magnet_ampere_turns(p, 2.0)
        self.assertAlmostEqual(cad.magnet_solve(p, ampere_turns=need)["force"], 2.0, delta=0.01)
        self.assertEqual(cad.magnet_ampere_turns(p, 1e6), math.inf)

    def test_force_falls_with_the_gap(self):
        for shape in cad.MAGNET_SHAPES:
            gaps, forces = cad.magnet_curve({"shape": shape})
            self.assertTrue((np.diff(forces) < 0).all(), shape)

    def test_air_coil(self):
        design = cad.magnet_design({"core": "air"})
        self.assertEqual(design["open"]["force"], 0.0)
        self.assertGreater(design["open"]["inductance"], 0.0)
        self.assertIsNone(cad.magnet_meshes({"core": "air"})["core"])

    def test_pull_in_by_hand(self):
        # ideal pot magnet against a spring that is relaxed when open: the curves touch where
        # the armature has closed a third of (gap + rest gap): U² = 4/27 · k · (g + r)³ / C
        p = dict(IDEAL, shape="pot", gap=1.0, residual=0.05, spring_force=0.0, spring_rate=0.5,
                 voltage=24.0)
        switching = cad.magnet_switching(p)
        coil = cad.magnet_coil(p)
        inner, outer = math.pi * 0.004 ** 2, math.pi * (0.012 ** 2 - 0.010 ** 2)
        per_metre = (1.0 / inner + 1.0 / outer) / MU0                # gap reluctance per m of gap
        c = (coil["turns"] / coil["resistance"]) ** 2 / (2.0 * per_metre)        # F = c U² / gap²
        voltage = math.sqrt(4.0 / 27.0 * 500.0 * (1.05e-3) ** 3 / c)
        self.assertAlmostEqual(switching["pull_in"], voltage, delta=0.03 * voltage)
        self.assertAlmostEqual(switching["pull_in_at"], 1.0 - 1.05 / 3.0, delta=0.05)
        # drop-out: the magnet just holds the closed spring (0.5 N) across the rest gap; the
        # iron path counts there, so a little more than the gap alone asks for
        hold = math.sqrt(0.5 * (0.05e-3) ** 2 / c)
        self.assertTrue(hold < switching["drop_out"] < 1.2 * hold, (hold, switching["drop_out"]))


    def test_switching_time(self):
        # the armature starts when the rising current i = U/R·(1 − e^(−t/τ)), τ = L/R, gives the
        # pull that beats the spring's force in the open position
        p = dict(IDEAL, shape="pot", gap=1.0, voltage=12.0)
        opened = cad.magnet_solve(p)
        coil = cad.magnet_coil(p)
        p["spring_force"] = 0.25 * opened["force"]               # reached at half the full current
        timing = cad.magnet_switching_time(p)
        tau = opened["inductance"] / coil["resistance"]
        self.assertAlmostEqual(timing["start"], tau * math.log(2.0), delta=0.03 * tau)
        self.assertGreater(timing["close"], timing["start"])
        self.assertAlmostEqual(timing["gaps"][-1], 0.0)
        # a heavier armature and a lower voltage both take longer; too little voltage: never
        self.assertGreater(cad.magnet_switching_time(p, mass_g=10 * timing["mass_g"])["close"],
                           timing["close"])
        self.assertGreater(cad.magnet_switching_time(dict(p, voltage=8.0))["close"], timing["close"])
        self.assertIsNone(cad.magnet_switching_time(dict(p, voltage=5.0)))


class Shapes(unittest.TestCase):
    def test_solids_carry_the_circuit(self):
        p = {"core_d": 8.0, "coil_length": 20.0, "coil_od": 20.0, "frame_t": 2.0, "gap": 1.5}
        for shape, pole_top in (("plunger", 6.0), ("pot", 20.0), ("ei", 20.0)):
            meshes = cad.magnet_meshes(dict(p, shape=shape))
            armature = np.asarray(meshes["armature"][0])
            self.assertAlmostEqual(armature[:, 2].min() - pole_top, 1.5, places=5, msg=shape)
            for mesh in meshes.values():
                self.assertGreater(volume(mesh), 0.0)
        pot = cad.magnet_meshes(dict(p, shape="pot"))
        self.assertAlmostEqual(volume(pot["armature"]), math.pi * 12.0 ** 2 * 2.0, delta=2.0)
        geometry = cad.magnet_geometry(dict(p, shape="pot"))
        sections = {name: (length, area) for name, length, area, _part in geometry["sections"]}
        self.assertAlmostEqual(sections["Centre pole"][1], math.pi * 16.0, places=9)
        self.assertAlmostEqual(sections["Wall"][1], math.pi * (144.0 - 100.0), places=9)
        self.assertEqual(sections["Centre pole"][0], 20.0)
        # iron of the pot: bottom + wall + pole, as built
        iron = math.pi * 144.0 * 2.0 + math.pi * 44.0 * 20.0 + math.pi * 16.0 * 20.0
        self.assertAlmostEqual(volume(pot["core"]), iron, delta=0.01 * iron)

    def test_relay_armature_rocks_on_the_yoke(self):
        p = {"shape": "relay", "gap": 1.0}
        armature = np.asarray(cad.magnet_meshes(p)["armature"][0])
        self.assertAlmostEqual(armature[:, 2].min(), 20.0, places=5)        # on the yoke's top edge
        hinge = armature[np.argmin(armature[:, 2])]
        far = armature[armature[:, 0] < 0]
        tip = far[np.argmin(far[:, 2])]                                     # the underside's far end
        over_core = hinge[2] + (tip[2] - hinge[2]) * (0.0 - hinge[0]) / (tip[0] - hinge[0])
        self.assertAlmostEqual(over_core, 21.0, places=4)                   # 1 mm over the core

    def test_parts_keep_their_data(self):
        data = cad.magnet_data({"shape": "relay", "spring_force": 0.5})
        self.assertGreater(data["force_closed"], data["force_open"])
        self.assertEqual(cad.magnet_parameters(data)["spring_force"], 0.5)


class Links(unittest.TestCase):
    def relay(self, voltage):
        """An armature block on a slider over a fixed pole, its return spring relaxed when
        open; the pull of an ideal pot magnet between pole and armature."""
        gap = 1.0
        data = cad.magnet_data(dict(IDEAL, shape="pot", gap=gap, residual=0.05, voltage=voltage))
        assembly = cad.assembly_new()
        vertices = np.array([[x, y, z] for x in (-5, 5) for y in (-5, 5) for z in (10 + gap, 15 + gap)], float)
        triangles = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                              [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        part = cad.assembly_add_component(assembly, "Armature", "import",
                                          [cad.assembly_body("b", vertices, triangles, [])])
        part["position"] = [0.0, 0.0, 0.0]
        study = mo.study_new()
        ref = {"origin": [0, 0, 0], "axis": [0, 0, 1], "perp": [1, 0, 0], "label": ""}
        study["joints"].append({"name": "Guide", "kind": "slider", "enabled": True, "base": mo.WORLD,
                                "moving": "Armature", "base_ref": dict(ref), "moving_ref": dict(ref),
                                "angle_limits": None, "slide_limits": None})
        back = dict(mo.spring_new("joint", "Return"), joint="Guide", coord="slide", rate=0.5)
        pull = mo.spring_new("linear", "Magnet")
        pull.update(a=mo.WORLD, a_point=[0, 0, 0.0], b="Armature", b_point=[0, 0, 10.0 + gap])
        opened, closed = mo.apply_magnet_data(pull, data, 10.0 + gap)
        self.assertAlmostEqual(opened, data["force_open"], delta=1e-6 * opened)
        self.assertAlmostEqual(closed, data["force_closed"], delta=1e-6 * closed)
        study["springs"] += [back, pull]
        return mo.run_study(assembly, mo.study_settings(study)), cad.magnet_switching(
            dict(data, spring_rate=0.5, spring_force=0.0))

    def test_relay_pulls_in_above_its_pull_in_voltage(self):
        _result, switching = self.relay(12.0)
        result, _switching = self.relay(1.08 * switching["pull_in"])
        self.assertAlmostEqual(result["coords"]["Guide"]["slide"][-1], -1.0, delta=0.01)
        self.assertTrue(any("closes" in text for text in result["messages"]), result["messages"])
        result, _switching = self.relay(0.92 * switching["pull_in"])
        slide = result["coords"]["Guide"]["slide"][-1]
        self.assertTrue(-0.35 < slide < 0.0, slide)                 # rests before a third of the way
        self.assertFalse(any("closes" in text for text in result["messages"]))

    def test_coil_loss_as_heat(self):
        data = dict(cad.magnet_data({"voltage": 12.0}), role="coil")
        objects = [{"name": "Coil", "type": "imported", "solid": ([[0, 0, 0]], [(0, 0, 0)]),
                    "visible": True, "magnet": data}]
        self.assertIsNotNone(cad.assembly_find_source("Coil", objects))
        study = {"settings": {"ambient_c": 25.0},
                 "components": [{"name": "Coil", "kind": "project", "source_name": "Coil",
                                 "bodies": [{"name": "Coil", "power_w": 0.0}]}]}
        rows, messages = sim.study_heat_from_coils(study, objects)
        cold = cad.magnet_coil(dict(data, temperature=25.0))
        self.assertAlmostEqual(study["components"][0]["bodies"][0]["power_w"], cold["power"], places=9)
        self.assertEqual(messages, [])
        # the solved coil is warm: more resistance, less loss; above its class it is flagged
        rows, messages = sim.study_heat_from_coils(study, objects, {"bodies": [{"name": "Coil", "mean": 140.0}]})
        warm = cad.magnet_coil(dict(data, temperature=140.0))
        self.assertAlmostEqual(rows[0][1], warm["power"], places=9)
        self.assertLess(warm["power"], cold["power"])
        self.assertTrue(any("insulation" in text for text in messages))

    def test_temperature_estimate_against_the_thermal_study(self):
        temperature, power, _current = cad.magnet_warm({}, ambient=20.0)
        side = math.sqrt(cad.magnet_geometry({})["surface"] / 6.0)   # a block with the same outside
        study = sim.study_new()
        sim.study_add_primitive(study, "block", {"size": [side] * 3}, "Magnet", (0, 0, 0), power, "Steel")
        study["settings"].update(mode="conduction", ambient_c=20.0)
        solved = sim.solve_study(study)["bodies"][0]["mean"]
        self.assertLess(abs((temperature - 20.0) - (solved - 20.0)), 0.25 * (solved - 20.0))


if __name__ == "__main__":
    unittest.main()
