"""Regression tests of the Structural solver (simplecad_structural.py).

Run from the repository folder:   python -m unittest discover -s tests -v
(or:  python tests/test_structural.py).  Takes a few seconds; needs gmsh.

The cases are an aluminium cantilever (100 × 10 × 10 mm, fixed at −X) against beam theory, and
the parameter sweep of a Structural study.
"""
import math
import os
import sys
import types
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
try:
    import qt_modern_style  # noqa: F401  (styling only; not needed by the solvers)
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "not installed"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import numpy as np  # noqa: E402
import simplecad_simulation as sim  # noqa: E402
import simplecad_structural as structural  # noqa: E402

LENGTH, SIDE = 100.0, 10.0
INERTIA = SIDE ** 4 / 12.0


def face(study, axis, side):
    """Index of the flat face of the first body whose normal is ± the world axis."""
    body = study["components"][0]["bodies"][0]
    V = np.asarray(body["vertices"], float)
    T = np.asarray(body["triangles"], np.int64).reshape(-1, 3)
    for index, item in enumerate(body["faces"]):
        P = V[T[np.asarray(item["tris"], np.int64)]]
        normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).sum(0)
        normal /= np.linalg.norm(normal)
        if abs(normal[axis] - side) < 1e-6:
            return index
    raise KeyError((axis, side))


def cantilever(material="Aluminium", **settings):
    """A study of the beam, fixed at its −X end; returns (study, reference of its +X face)."""
    study = sim.study_new()
    sim.study_add_primitive(study, "block", {"size": [LENGTH, SIDE, SIDE]}, "Beam", (0, 0, 0), 0.0,
                            material)
    study["settings"].update(mode="structural", struct_mesh_mm=5.0, **settings)
    name = study["components"][0]["name"]
    fixed = sim.condition_new("support_fixed", "Fix")
    fixed["faces"] = [{"component": name, "body": 0, "face": face(study, 0, -1)}]
    study["conditions"].append(fixed)
    return study, {"component": name, "body": 0, "face": face(study, 0, 1)}


def modulus(material="Aluminium"):
    return structural.mechanical_properties(sim.material_properties(material))["E"]


@unittest.skipIf(structural.missing_packages(), "gmsh is not installed")
class RemoteLoad(unittest.TestCase):
    def solve(self, rigid, force=(0, 0, -100.0), moment=(0, 0, 0), point=(150.0, 0, 0)):
        study, end = cantilever()
        load = sim.condition_new("remote", "Arm")
        load.update(faces=[end], remote_f=list(force), remote_m=list(moment),
                    remote_at_centre=False, remote_point=list(point), remote_rigid=rigid)
        study["conditions"].append(load)
        return sim.solve_study(study)

    def test_force_on_an_arm(self):
        # 100 N on an arm 100 mm beyond the end: a force and a moment F·a at the end
        EI = modulus() * INERTIA
        tip = 100.0 * LENGTH ** 3 / (3 * EI) + 100.0 * 100.0 * LENGTH ** 2 / (2 * EI)
        turn = 100.0 * LENGTH ** 2 / (2 * EI) + 100.0 * 100.0 * LENGTH / EI
        for rigid in (False, True):
            result = self.solve(rigid)
            self.assertAlmostEqual(result["disp_max"] / tip, 1.0, delta=0.01)
            self.assertLess(result["balance_error"], 1e-8)
        entry = next(line for line in result["summary"] if "rigid connection" in line)
        self.assertIn("rigid connection", entry)
        # the point itself: the end's deflection plus the arm times its turn
        moved = float(entry.split("moves by (")[1].split(")")[0].split(",")[2])
        turned = float(entry.split("turns by (")[1].split(")")[0].split(",")[1])
        self.assertAlmostEqual(-moved / (tip + 100.0 * turn), 1.0, delta=0.01)
        self.assertAlmostEqual(turned / math.degrees(turn), 1.0, delta=0.01)

    def test_moment(self):
        EI = modulus() * INERTIA
        result = self.solve(True, force=(0, 0, 0), moment=(0, 1.0, 0), point=(50.0, 0, 0))
        self.assertAlmostEqual(result["disp_max"] / (1000.0 * LENGTH ** 2 / (2 * EI)), 1.0, delta=0.01)

    def test_rigid_setting_is_saved(self):
        study, end = cantilever()
        load = sim.condition_new("remote", "Arm")
        load.update(faces=[end], remote_rigid=True)
        study["conditions"].append(load)
        again = sim.study_from_state(sim.study_state(study))
        self.assertTrue(again["conditions"][-1]["remote_rigid"])
        self.assertFalse(sim.condition_settings({"kind": "remote"})["remote_rigid"])


@unittest.skipIf(structural.missing_packages(), "gmsh is not installed")
class LoadsFromMotion(unittest.TestCase):
    """Loads a motion study kept with a part become Remote loads of a Structural study."""

    def study(self, loads):
        study, end = cantilever()
        component = study["components"][0]
        component.update(kind="project", source_name="Beam part")
        objects = [{"name": "Beam part", "type": "imported", "visible": True,
                    "solid": ([[0, 0, 0]], [(0, 0, 0)]),
                    "motion_loads": {"study": "Motion 1", "part": "Beam", "time": 0.25,
                                     "dynamic": False, "gravity": True, "loads": loads}}]
        return study, end, objects

    def test_force_at_the_end(self):
        loads = [{"title": "Joint Hinge", "kind": "joint", "force": [0.0, 0.0, -100.0],
                  "moment": [0.0, 500.0, 0.0], "point": [50.0, 0.0, 0.0], "axis": None}]
        study, end, objects = self.study(loads)
        added, messages = sim.study_loads_from_motion(study, objects)
        self.assertEqual(len(added), 1)
        load = added[0]
        self.assertEqual(load["kind"], "remote")
        self.assertEqual([(ref["body"], ref["face"]) for ref in load["faces"]], [(0, end["face"])])
        self.assertEqual(load["remote_f"], [0.0, 0.0, -100.0])
        self.assertEqual(load["remote_m"], [0.0, 0.5, 0.0])               # N·m
        self.assertTrue(any("support" in text and "weight" in text for text in messages), messages)
        # applying again adds nothing
        self.assertEqual(sim.study_loads_from_motion(study, objects)[0], [])
        study["components"][0]["kind"] = "primitive"
        result = sim.solve_study(study)
        EI = modulus() * INERTIA
        tip = 100.0 * LENGTH ** 3 / (3 * EI) + 500.0 * LENGTH ** 2 / (2 * EI)
        self.assertAlmostEqual(result["disp_max"] / tip, 1.0, delta=0.01)

    def test_load_goes_onto_the_bore(self):
        # a plate with a hole: the load of a joint whose axis runs through it lands on the bore
        import manifold3d as m3
        solid = m3.Manifold.cube([40.0, 20.0, 6.0]).translate([-20.0, -10.0, -3.0]) - \
            m3.Manifold.cylinder(10.0, 4.0, 4.0, 48).translate([10.0, 0.0, -5.0])
        mesh = solid.to_mesh()
        vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float)
        triangles = [tuple(int(i) for i in tri) for tri in np.asarray(mesh.tri_verts)]
        T = np.asarray(triangles)
        normals = np.cross(vertices[T[:, 1]] - vertices[T[:, 0]], vertices[T[:, 2]] - vertices[T[:, 0]])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        groups = {}                                  # the bore as one round face, the rest flat
        for index, normal in enumerate(normals):
            round_face = abs(normal[2]) < 0.5 and np.allclose(
                np.linalg.norm(vertices[T[index]][:, :2] - [10.0, 0.0], axis=1), 4.0, atol=1e-3)
            groups.setdefault("bore" if round_face else tuple(np.round(normal, 3)), []).append(index)
        faces = [{"kind": "mesh", "planar": key != "bore", "tris": tris} for key, tris in groups.items()]
        component = {"name": "Plate", "kind": "project", "source_name": "Plate", "visible": True,
                     "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "pivot": [0.0, 0.0, 0.0],
                     "bodies": [sim.cad.assembly_body("Plate", vertices, triangles, faces)]}
        found = sim._motion_load_faces(component, np.array([10.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        self.assertTrue(found)
        body = component["bodies"][0]
        for _body, index in found:
            self.assertFalse(body["faces"][index].get("planar"))
            ids = np.unique(np.asarray(body["triangles"]).reshape(-1, 3)[list(body["faces"][index]["tris"])])
            radius = np.linalg.norm(np.asarray(body["vertices"])[ids][:, :2] - [10.0, 0.0], axis=1)
            np.testing.assert_allclose(radius, 4.0, atol=1e-3)
        # without an axis: the face nearest to the point
        near = sim._motion_load_faces(component, np.array([-20.0, 0.0, 0.0]), None)
        self.assertEqual(len(near), 1)


@unittest.skipIf(structural.missing_packages(), "gmsh is not installed")
class Sweep(unittest.TestCase):
    def study(self, **settings):
        study, end = cantilever("PLA", **settings)
        load = sim.condition_new("force", "Push")
        load.update(faces=[end], fx=0.0, fy=0.0, fz=-10.0)
        study["conditions"].append(load)
        return study

    def run_sweep(self, study, **sweep):
        return sim.run_sweep(study, sim.sweep_settings(sweep))

    def test_load(self):
        # linear: twice the load, twice the stress and displacement, half the safety factor
        result = self.run_sweep(self.study(), parameter="load", target="Push", values=[10, 20])
        first, second = (run["bodies"]["Beam"] for run in result["runs"])
        self.assertAlmostEqual(second["vm"] / first["vm"], 2.0, places=6)
        self.assertAlmostEqual(second["disp"] / first["disp"], 2.0, places=6)
        self.assertAlmostEqual(first["safety"] / second["safety"], 2.0, places=6)
        columns, rows, _bodies, _probes = sim.sweep_table(result)
        self.assertEqual(columns, ["Load 'Push' (N)", "Beam max MPa", "Beam max mm", "Beam safety"])
        self.assertEqual(len(rows), 2)
        _xs, curves, _labels, _order = sim.sweep_plot_data(result, quantity="disp")
        self.assertAlmostEqual(curves[0][1][1] / curves[0][1][0], 2.0, places=6)

    def test_infill_of_a_printed_body(self):
        study = self.study()
        study["components"][0]["bodies"][0]["print"] = sim.print_settings({"axis": "Z"})
        target = [study["components"][0]["name"], 0]
        result = self.run_sweep(study, parameter="infill", target=target, values=[10, 100])
        soft, solid = (run["bodies"]["Beam"]["disp"] for run in result["runs"])
        self.assertGreater(soft, 1.5 * solid)
        tip = 10.0 * LENGTH ** 3 / (3 * structural.printed_values(sim.material_properties("PLA"))[0]
                                    * INERTIA)
        self.assertAlmostEqual(solid / tip, 1.0, delta=0.03)

    def test_natural_frequencies(self):
        result = self.run_sweep(self.study(struct_analysis="modal"), parameter="material",
                                target=[self.study()["components"][0]["name"], 0],
                                values=["PLA", "Aluminium"])
        columns, rows, _bodies, _probes = sim.sweep_table(result)
        self.assertEqual(columns[1], "Mode 1 Hz")
        plastic, metal = (run["frequencies"][0] for run in result["runs"])
        self.assertGreater(metal, 2.0 * plastic)

    def test_thermal_parameter_is_refused(self):
        with self.assertRaises(sim.ThermalError):
            self.run_sweep(self.study(), parameter="power",
                           target=[self.study()["components"][0]["name"], 0], values=[1, 2])
        # a failing run is listed, the others still run
        result = self.run_sweep(self.study(), parameter="material",
                                target=[self.study()["components"][0]["name"], 0],
                                values=["PLA", "No such material"])
        self.assertIsNone(result["runs"][0]["error"])
        self.assertIn("Unknown material", result["runs"][1]["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
