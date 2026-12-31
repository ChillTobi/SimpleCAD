"""Tests of the OpenFOAM case export and result import (simplecad_openfoam.py).

OpenFOAM itself is not run here: the tests check the written case (files, dictionary syntax,
closed surfaces, boundary conditions) and read VTK files written the way foamToVTK writes them.

Run from the repository folder:   python -m unittest tests.test_openfoam -v
"""
import base64
import math
import os
import re
import struct
import sys
import tempfile
import types
import unittest
import zlib

import numpy as np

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

import simplecad_simulation as sim  # noqa: E402
import simplecad_openfoam as foam  # noqa: E402


def air_study(in_air=False):
    """A heat sink block with a coil on it, a fan, a vent and a fixed-temperature face;
    `in_air`: the air touches that face."""
    study = sim.study_new()
    sim.study_add_primitive(study, "block", {"size": [60, 40, 10]}, "Heat sink", (0, 0, 0), 5.0, "Aluminium")
    sim.study_add_primitive(study, "cylinder", {"diameter": 20.0, "height": 15.0}, "Coil", (0, 0, 12.5), 2.0,
                            "Copper")
    sim.study_add_flow_item(study, "fan", sim.flow_new("fan"), "Fan", (-60, 0, 5), [0, 90, 0])
    sim.study_add_flow_item(study, "vent", sim.flow_new("vent"), "Grille", (50, 0, 5), [0, 90, 0])
    face = sim.condition_new("fixed", "Cold face")
    face["faces"] = [{"component": study["components"][0]["name"], "body": 0, "face": 0}]
    face["temperature_c"] = 20.0
    face["in_air"] = in_air
    study["conditions"].append(face)
    study["settings"].update(mode="airflow", flow_cell_mm=2.0)
    return study


def plate_study(lpm=2.0):
    """An aluminium block of 80 × 20 × 20 mm, 50 W, with a round water channel Ø 8 mm."""
    import manifold3d as m3
    length, side, hole = 80.0, 20.0, 8.0
    mesh = (m3.Manifold.cube([length, side, side], True) -
            m3.Manifold.cylinder(length + 2, hole / 2, hole / 2, 48, True).rotate([0, 90, 0])).to_mesh()
    vertices = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    triangles = np.asarray(mesh.tri_verts).astype(int)
    faces = sim.segment_faces(vertices.tolist(), [tuple(t) for t in triangles])
    study = sim.study_new()
    body = sim.thermal_body("Block", vertices.tolist(), [tuple(int(i) for i in t) for t in triangles],
                            faces, material="Aluminium", power_w=50.0)
    component = sim.cad.assembly_add_component(study, "Block", "block", [body],
                                               shape={"size": [length, side, side]}, source="test")
    body["name"] = component["name"]
    component["pivot"], component["position"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    walls = []
    for index, face in enumerate(faces):
        corners = vertices[triangles[face["tris"]]]
        normal = np.cross(corners[0][1] - corners[0][0], corners[0][2] - corners[0][0])
        centre = corners.reshape(-1, 3).mean(0)
        if abs(normal[0]) < 1e-6 * np.linalg.norm(normal) and max(abs(centre[1]), abs(centre[2])) < side / 2 - 1e-3:
            walls.append(index)
    channel = sim.condition_new("coolant", "Water channel")
    channel.update(faces=[{"component": component["name"], "body": 0, "face": i} for i in walls],
                   liquid_model="flow", flow_lpm=lpm, fluid="Water", inlet_c=20.0)
    study["conditions"].append(channel)
    study["settings"].update(mode="airflow", flow_cell_mm=1.0, radiation=False,
                             flow_sides={name: "symmetry" for name in sim.FLOW_SIDES})
    return study


def text_of(folder, name):
    with open(os.path.join(folder, *name.split("/")), "r", encoding="utf-8") as handle:
        return handle.read()


def dictionaries(folder):
    for directory, _dirs, files in os.walk(folder):
        if "triSurface" in directory or os.sep + "VTK" in directory:
            continue
        for name in files:
            path = os.path.join(directory, name)
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            if "FoamFile" in text:
                yield os.path.relpath(path, folder), text


def closed(path):
    """True when every edge of the triangles of an STL file is used by exactly two of them,
    once in each direction (a closed surface with consistent normals)."""
    points = []
    with open(path, "r", encoding="ascii") as handle:
        for line in handle:
            if line.lstrip().startswith("vertex"):
                points.append([float(x) for x in line.split()[1:4]])
    triangles = np.round(np.array(points).reshape(-1, 3, 3) / 1e-7).astype(np.int64)
    edges = {}
    for triangle in triangles:
        keys = [tuple(corner) for corner in triangle]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges[(keys[a], keys[b])] = edges.get((keys[a], keys[b]), 0) + 1
    return all(count == 1 and edges.get((b, a)) == 1 for (a, b), count in edges.items())


def write_vtu(path, centres, size, fields, form="ascii"):
    """Cubes of edge `size` around `centres` with cell data, as foamToVTK writes a region."""
    corners = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float) - 0.5
    points = (centres[:, None, :] + corners[None, :, :] * size).reshape(-1, 3)
    order = np.array([0, 1, 3, 2, 4, 5, 7, 6])
    connectivity = (np.arange(len(centres))[:, None] * 8 + order[None, :]).ravel()
    offsets = (np.arange(len(centres)) + 1) * 8
    types_ = np.full(len(centres), 12)
    arrays, appended = [], b""

    def array(name, values, kind, components=1):
        nonlocal appended
        values = np.asarray(values)
        head = f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" '
        dtype = {"Float32": "<f4", "Int64": "<i8", "UInt8": "<u1"}[kind]
        raw = values.astype(dtype).tobytes()
        if form == "ascii":
            return head + 'format="ascii">' + " ".join(repr(float(v)) if kind == "Float32" else str(int(v))
                                                        for v in values.ravel()) + "</DataArray>"
        if form == "binary":           # inline base64, zlib-compressed
            packed = zlib.compress(raw)
            header = struct.pack("<4I", 1, len(raw), len(raw), len(packed))
            return head + 'format="binary">' + base64.b64encode(header).decode() + \
                base64.b64encode(packed).decode() + "</DataArray>"
        offset = len(appended)
        appended += struct.pack("<I", len(raw)) + raw
        return head + f'format="appended" offset="{offset}"/>'

    points_xml = array("Points", points, "Float32", 3)
    cells_xml = array("connectivity", connectivity, "Int64") + array("offsets", offsets, "Int64") + \
        array("types", types_, "UInt8")
    data_xml = "".join(array(name, values, "Float32", 1 if np.ndim(values) == 1 else 3)
                       for name, values in fields.items())
    compressor = ' compressor="vtkZLibDataCompressor"' if form == "binary" else ""
    text = ('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" '
            f'byte_order="LittleEndian" header_type="UInt32"{compressor}>\n<UnstructuredGrid>'
            f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(centres)}">'
            f"<Points>{points_xml}</Points><Cells>{cells_xml}</Cells><CellData>{data_xml}</CellData>"
            "</Piece></UnstructuredGrid>\n").encode()
    if form == "appended":
        text += b'<AppendedData encoding="raw">\n_' + appended + b"\n</AppendedData>\n"
    text += b"</VTKFile>\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(text)


def write_vtp(path, centre, normal, side, fields):
    """One square face (a patch) with cell data."""
    normal = np.asarray(normal, float)
    u = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    points = np.array([centre + side / 2 * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    data = "".join(f'<DataArray type="Float32" Name="{name}" NumberOfComponents="{len(np.atleast_1d(value))}" '
                   f'format="ascii">{" ".join(str(float(x)) for x in np.atleast_1d(value))}</DataArray>'
                   for name, value in fields.items())
    text = ('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">'
            '<PolyData><Piece NumberOfPoints="4" NumberOfPolys="1"><Points><DataArray type="Float32" '
            'Name="Points" NumberOfComponents="3" format="ascii">' +
            " ".join(str(float(x)) for x in points.ravel()) + "</DataArray></Points><Polys>"
            '<DataArray type="Int64" Name="connectivity" format="ascii">0 1 2 3</DataArray>'
            '<DataArray type="Int64" Name="offsets" format="ascii">4</DataArray></Polys>'
            f"<CellData>{data}</CellData></Piece></PolyData></VTKFile>\n")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii") as handle:
        handle.write(text)


class Export(unittest.TestCase):
    def check_syntax(self, folder):
        count = 0
        for name, text in dictionaries(folder):
            count += 1
            self.assertEqual(text.count("{"), text.count("}"), name)
            self.assertEqual(text.count("("), text.count(")"), name)
            body = text.split("}", 1)[1]
            for line in body.splitlines():
                line = line.strip()
                if line and not line.startswith(("//", "#", "/*", "\\*", "|")) and \
                        line not in ("{", "}", "(", ")", ");") and " " in line and not line.endswith(")"):
                    self.assertTrue(line.endswith(";"), f"{name}: {line}")
        self.assertGreater(count, 10)

    def test_writer(self):
        text = foam.foam_text({"a": 1, "b": {"c": True, "d": [1.5, 2, 3]}, "list": foam.Block(["x", {"y": 2}])})
        self.assertIn("a 1;", text)
        self.assertIn("c true;", text)
        self.assertIn("d (1.5 2 3);", text)
        self.assertIn("list\n(\n    x\n    {\n        y 2;\n    }\n);", text)
        used = set()
        self.assertEqual(foam.safe_name("Heat sink / 2", used), "Heat_sink_2")
        self.assertEqual(foam.safe_name("Heat sink / 2", used), "Heat_sink_2_2")
        self.assertEqual(foam.safe_name("4 fins", used), "part_4_fins")
        ordered = list(foam._patch_order({'".*_to_.*"': 1, "inlet": 2, '".*"': 3}))
        self.assertEqual(ordered, ["inlet", '".*"', '".*_to_.*"'])       # the last pattern wins

    def test_air_cooling_case(self):
        with tempfile.TemporaryDirectory() as folder:
            report = foam.export_case(sim, air_study(), folder)
            self.assertEqual(report["kind"], "cht")
            self.assertEqual(report["regions"], ["air", "Heat_sink", "Coil"])
            self.check_syntax(folder)
            for name in ("Allrun", "Allclean", "README.txt", "case.foam", "system/controlDict",
                         "system/snappyHexMeshDict", "system/blockMeshDict", "constant/regionProperties",
                         "constant/g", "0.orig/air/T", "0.orig/air/U", "0.orig/air/p_rgh", "0.orig/air/omega",
                         "0.orig/Heat_sink/T", "constant/Heat_sink/thermophysicalProperties",
                         "constant/air/fvOptions", "system/air/topoSetDict", "system/Heat_sink/createPatchDict"):
                self.assertTrue(os.path.isfile(os.path.join(folder, *name.split("/"))), name)
            self.assertTrue(os.access(os.path.join(folder, "Allrun"), os.X_OK))
            read = lambda name: text_of(folder, name)
            self.assertIn("fluid (air)", read("constant/regionProperties"))
            self.assertIn("solid (Heat_sink Coil)", read("constant/regionProperties"))
            self.assertTrue(closed(os.path.join(folder, "constant", "triSurface", "Coil.stl")))
            # the heat sources, the fan (10 m³/h through Ø 40 mm) and the vent
            self.assertIn("explicit 5;", read("constant/Heat_sink/fvOptions"))
            self.assertIn("explicit 2;", read("constant/Coil/fvOptions"))
            options = read("constant/air/fvOptions")
            speed = 10.0 / 3600.0 / (math.pi * 0.02 ** 2)
            self.assertIn(f"Ubar ({speed:.9g} 0 0);", options)
            self.assertIn("DarcyForchheimer", options)
            aluminium = sim.material_properties("Aluminium")
            thermo = read("constant/Heat_sink/thermophysicalProperties")
            self.assertIn(f"kappa {float(np.mean(aluminium['k'])):.9g};", thermo)
            self.assertIn(f"rho {aluminium['density']:.9g};", thermo)
            # the fixed face: a patch of the solid at 20 °C, and its air side
            solid_t = read("0.orig/Heat_sink/T")
            self.assertRegex(solid_t, r"Cold_face\s*\{\s*type fixedValue;\s*value uniform 293.15;")
            self.assertLess(solid_t.index('".*"'), solid_t.index('".*_to_.*"'))
            # … which is covered by what holds the face: it hands no heat to the air beside it
            self.assertRegex(read("0.orig/air/T"), r"Cold_face_air\s*\{\s*type zeroGradient;")
            self.assertTrue(any("Cold_face" in line and "covered" in line
                                for line in read("README.txt").splitlines()))
            self.assertIn("patch Heat_sink_to_air;", read("system/Heat_sink/topoSetDict"))
            allrun = read("Allrun")
            for word in ("blockMesh", "snappyHexMesh -overwrite", "splitMeshRegions -cellZones",
                         "topoSet -region air", "createPatch -region Heat_sink", "chtMultiRegionSimpleFoam",
                         "foamToVTK"):
                self.assertIn(word, allrun)
            self.assertTrue(any("Radiation" in note for note in report["notes"]))
        # with "The air touches the faces" the air side is a wall at that temperature
        with tempfile.TemporaryDirectory() as folder:
            foam.export_case(sim, air_study(in_air=True), folder)
            self.assertRegex(text_of(folder, "0.orig/air/T"),
                             r"Cold_face_air\s*\{\s*type fixedValue;\s*value uniform 293.15;")
            self.assertRegex(text_of(folder, "0.orig/Heat_sink/T"),
                             r"Cold_face\s*\{\s*type fixedValue;\s*value uniform 293.15;")

    def test_sides(self):
        study = air_study()
        study["settings"]["flow_sides"] = {"-X": "inlet", "+X": "open", "-Y": "symmetry", "+Y": "symmetry",
                                           "-Z": "wall", "+Z": "wall_fixed"}
        study["settings"].update(inlet_speed=3.0, wall_c=40.0, turbulence="laminar")
        with tempfile.TemporaryDirectory() as folder:
            foam.export_case(sim, study, folder, {"processes": 4})
            read = lambda name: text_of(folder, name)
            self.assertRegex(read("0.orig/air/U"), r"xMin\s*\{\s*type fixedValue;\s*value uniform \(3 0 0\);")
            self.assertRegex(read("0.orig/air/T"), r"zMax\s*\{\s*type fixedValue;\s*value uniform 313.15;")
            self.assertRegex(read("0.orig/air/T"), r"yMin\s*\{\s*type symmetry;")
            self.assertIn("type symmetry;", read("system/blockMeshDict"))
            self.assertIn("simulationType laminar;", read("constant/air/turbulenceProperties"))
            self.assertFalse(os.path.exists(os.path.join(folder, "0.orig", "air", "omega")))
            self.assertIn("runParallel chtMultiRegionSimpleFoam", read("Allrun"))
            self.assertIn("numberOfSubdomains 4;", read("system/decomposeParDict"))

    def test_cold_plate_case(self):
        with tempfile.TemporaryDirectory() as folder:
            report = foam.export_case(sim, plate_study(), folder)
            self.assertEqual(report["regions"], ["air", "Water_channel", "Block"])
            self.check_syntax(folder)
            read = lambda name: text_of(folder, name)
            self.assertTrue(closed(os.path.join(folder, "constant", "triSurface", "Water_channel.stl")))
            self.assertIn("fluid (air Water_channel)", read("constant/regionProperties"))
            velocity = read("0.orig/Water_channel/U")
            self.assertIn(f"volumetricFlowRate {2.0 / 60000.0:.9g};", velocity)
            self.assertRegex(read("0.orig/Water_channel/T"), r"inlet\s*\{\s*type fixedValue;\s*value uniform 293.15;")
            self.assertIn("equationOfState rhoConst;", read("constant/Water_channel/thermophysicalProperties"))
            topo = read("system/Water_channel/topoSetDict")
            self.assertIn("patch Water_channel_to_air;", topo)
            self.assertIn("(-0.0406 -0.0046 -0.0046) (-0.0394 0.0046 0.0046)", topo)      # the inlet cap
            self.assertIn('patches ("air_to_Water_channel");', read("system/air/createPatchDict"))
            self.assertIn("Water_channel_inlet_p", read("system/controlDict"))
            self.assertTrue(any("closed box" in note for note in report["notes"]))

    def test_flow_case(self):
        with tempfile.TemporaryDirectory() as folder:
            report = foam.export_case(sim, plate_study(), folder, {"physics": "flow"})
            self.assertEqual(report["kind"], "flow")
            self.check_syntax(folder)
            read = lambda name: text_of(folder, name)
            self.assertIn("application simpleFoam;", read("system/controlDict"))
            self.assertIn("nSurfaceLayers 3;", read("system/snappyHexMeshDict"))
            self.assertIn("addLayers true;", read("system/snappyHexMeshDict"))
            self.assertIn("RASModel kOmegaSST;", read("constant/turbulenceProperties"))       # Re 5200
            self.assertIn(f"nu {1.002e-3 / 998.2:.6g}", read("constant/transportProperties")[:2000].replace(
                f"nu {1.002e-3 / 998.2:.9g}", f"nu {1.002e-3 / 998.2:.6g}"))
            self.assertTrue(closed(os.path.join(folder, "constant", "triSurface", "channel.stl")))
        with tempfile.TemporaryDirectory() as folder:           # slow: laminar
            foam.export_case(sim, plate_study(0.2), folder, {"physics": "flow"})
            self.assertIn("simulationType laminar;", text_of(folder, "constant/turbulenceProperties"))
        with self.assertRaises(foam.FoamError):
            foam.export_case(sim, air_study(), tempfile.mkdtemp(), {"physics": "flow"})

    def test_rotating_zone(self):
        with tempfile.TemporaryDirectory() as folder:
            report = foam.export_case(sim, air_study(), folder,
                                      {"rotating": [{"body": "Coil", "rpm": 3000.0, "axis": "Z"}]})
            self.check_syntax(folder)
            spin = text_of(folder, "constant/air/MRFProperties")
            self.assertIn("cellZone Coil_zone;", spin)
            self.assertIn(f"omega {3000.0 * 2.0 * math.pi / 60.0:.9g};", spin)
            self.assertIn("axis (0 0 1);", spin)
            self.assertIn("origin (0 0 0.0125);", spin)
            self.assertRegex(text_of(folder, "system/air/topoSetDict"),
                             r"name Coil_zone;\s*type cellZoneSet;\s*action new;\s*source cylinderToCell;")
            self.assertEqual(report["regions"], ["air", "Heat_sink", "Coil"])
        with tempfile.TemporaryDirectory() as folder:           # the flow-only case of a pump
            foam.export_case(sim, plate_study(), folder,
                             {"physics": "flow", "rotating": [{"body": "Block", "rpm": -1500.0, "axis": "-X"}]})
            self.check_syntax(folder)
            spin = text_of(folder, "constant/MRFProperties")
            self.assertIn("axis (-1 0 0);", spin)
            self.assertIn(f"omega {-1500.0 * 2.0 * math.pi / 60.0:.9g};", spin)
            self.assertIn("source cylinderToCell;", text_of(folder, "system/topoSetDict"))
            self.assertIn("runApplication topoSet", text_of(folder, "Allrun"))

    def test_loops_and_caps(self):
        ring = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        triangles = []
        for i in range(12):
            (x0, y0), (x1, y1) = ring[i], ring[(i + 1) % 12]
            triangles += [[(x0, y0, 0), (x1, y1, 0), (x1, y1, 2)], [(x0, y0, 0), (x1, y1, 2), (x0, y0, 2)]]
        loops = foam.open_loops(np.array(triangles, float))
        self.assertEqual(len(loops), 2)
        self.assertEqual(sorted(len(points) for points, _inner in loops), [12, 12])
        for points, inner in loops:
            cap = foam.cap_triangles(points, inner)
            normal = np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0]).sum(0)
            self.assertLess(float(normal @ (inner - points.mean(0))), 0.0)       # faces outwards


class Import(unittest.TestCase):
    def test_vtk_files(self):
        centres = np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
        fields = {"T": np.array([300.0, 310.0, 320.0]), "U": np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]])}
        with tempfile.TemporaryDirectory() as folder:
            for form in ("ascii", "binary", "appended"):
                path = os.path.join(folder, f"{form}.vtu")
                write_vtu(path, centres, 0.01, fields, form)
                data = foam.read_vtk(path)
                np.testing.assert_allclose(foam._centres(data), centres, atol=1e-6, err_msg=form)
                np.testing.assert_allclose(data["cell"]["T"], fields["T"], err_msg=form)
                np.testing.assert_allclose(data["cell"]["U"], fields["U"], err_msg=form)
            legacy = os.path.join(folder, "old.vtk")
            with open(legacy, "w", encoding="ascii") as handle:
                handle.write("# vtk DataFile Version 2.0\ntest\nASCII\nDATASET POLYDATA\nPOINTS 4 float\n"
                             "0 0 0 2 0 0 2 1 0 0 1 0\nPOLYGONS 1 5\n4 0 1 2 3\nCELL_DATA 1\n"
                             "FIELD attributes 2\nT 1 1 float\n350\nU 3 1 float\n0 0 4\n")
            data = foam.read_vtk(legacy)
            np.testing.assert_allclose(foam._face_areas(data), [[0, 0, 2.0]])
            np.testing.assert_allclose(data["cell"]["U"], [[0, 0, 4.0]])

    def fake_results(self, folder):
        """VTK files of a finished cold-plate case: water 20 → 26 °C, block at 40 °C."""
        base = os.path.join(folder, "VTK", "case_1500")
        x = np.linspace(-0.039, 0.039, 40)
        axis = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
        water_t = 293.15 + 6.0 * (x + 0.04) / 0.08
        write_vtu(os.path.join(base, "Water_channel", "internal.vtu"), axis, 0.002,
                  {"T": water_t, "U": np.tile([0.66, 0.0, 0.0], (40, 1)), "p": 1e5 + 300.0 * (0.04 - x) / 0.08})
        ring = np.array([[xi, 0.008 * math.cos(a), 0.008 * math.sin(a)] for xi in x for a in np.arange(8) * math.pi / 4])
        write_vtu(os.path.join(base, "Block", "internal.vtu"), ring, 0.002, {"T": np.full(len(ring), 313.15)})
        outside = np.array([[xi, yi, zi] for xi in (-0.05, 0.0, 0.05) for yi in (-0.02, 0.02) for zi in (-0.02, 0.02)])
        write_vtu(os.path.join(base, "air", "internal.vtu"), outside, 0.004,
                  {"T": np.full(len(outside), 300.0), "U": np.zeros((len(outside), 3)), "p": np.full(len(outside), 1e5)})
        area_side = math.sqrt(math.pi) * 0.004           # a square with the area of the Ø 8 mm bore
        write_vtp(os.path.join(base, "Water_channel", "boundary", "inlet.vtp"), np.array([-0.04, 0, 0]),
                  [-1, 0, 0], area_side, {"U": [0.6631, 0, 0], "p": 100300.0, "T": 293.15})
        write_vtp(os.path.join(base, "Water_channel", "boundary", "outlet.vtp"), np.array([0.04, 0, 0]),
                  [1, 0, 0], area_side, {"U": [0.6631, 0, 0], "p": 100000.0, "T": 299.15})
        write_vtp(os.path.join(base, "Block", "boundary", "Block_to_Water_channel.vtp"), np.array([0, 0, 0.004]),
                  [0, 0, -1], 0.05, {"wallHeatFlux": 20000.0, "T": 310.0})
        old = os.path.join(folder, "VTK", "case_500", "Block", "internal.vtu")
        write_vtu(old, ring, 0.002, {"T": np.full(len(ring), 999.0)})

    def test_results_of_a_case(self):
        with tempfile.TemporaryDirectory() as folder:
            study = plate_study()
            foam.export_case(sim, study, folder)
            self.fake_results(folder)
            results = foam.read_results(folder)
            self.assertEqual(results["time"], 1500.0)
            self.assertEqual(sorted(results["regions"]), ["Block", "Water_channel", "air"])
            values = results["values"]
            self.assertAlmostEqual(values["Water_channel: pressure drop"], 300.0, delta=0.5)
            self.assertAlmostEqual(values["Water_channel: flow"] * 60000.0, 2.0, delta=0.01)
            self.assertAlmostEqual(values["Block: T max"], 40.0, delta=0.01)
            # ṁ·cp·ΔT of 2 L/min of water warmed by 6 K, and the heat through the block's wall
            self.assertAlmostEqual(values["Water_channel: heat"], 998.2 * 2.0 / 60000.0 * 4182.0 * 6.0, delta=5.0)
            self.assertAlmostEqual(values["Block / Block_to_Water_channel: heat"], 50.0, delta=0.01)
            self.assertTrue(any("pressure drop" in line for line in results["summary"]))
            # shown on the study's own grid, like a run of SimpleCAD
            model = foam.collect(sim, study)
            result = sim.show_fields(study, foam.grid_fields(results, model))
            self.assertAlmostEqual(result["hot_value"], 40.0, delta=0.1)
            block = result["bodies"][0]
            self.assertAlmostEqual(block["mean"], 40.0, delta=0.1)
            shape = result["grid"]["shape"]
            liquid = ~result["grid"]["solid"].reshape(shape)
            temperature = result["cell_temperature"].reshape(shape)
            self.assertGreater(float(temperature[-2][liquid[-2]].mean()) - float(temperature[1][liquid[1]].mean()), 4.0)
            speed = np.linalg.norm(result["velocity"].reshape(shape + (3,)), axis=-1)
            self.assertAlmostEqual(float(speed[shape[0] // 2][liquid[shape[0] // 2]].max()), 0.66, delta=0.05)

    def test_worker(self):
        """The panel's import: the worker reads the case and gives a result to show."""
        with tempfile.TemporaryDirectory() as folder:
            study = plate_study()
            foam.export_case(sim, study, folder)
            self.fake_results(folder)
            got, failed = [], []
            worker = sim.FoamWorker(study, folder)
            worker.succeeded.connect(got.append)
            worker.failed.connect(failed.append)
            worker.run()
            self.assertEqual(failed, [])
            self.assertAlmostEqual(got[0]["result"]["hot_value"], 40.0, delta=0.1)
            self.assertTrue(any("pressure drop" in line for line in got[0]["result"]["summary"]))
            self.assertTrue(got[0]["result"]["summary"][0].startswith("Grid"))
        with tempfile.TemporaryDirectory() as folder:
            got, failed = [], []
            worker = sim.FoamWorker(plate_study(), folder)
            worker.succeeded.connect(got.append)
            worker.failed.connect(failed.append)
            worker.run()
            self.assertEqual(got, [])
            self.assertTrue(failed[0])

    def test_missing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(foam.FoamError):
                foam.read_results(folder)

    def test_curve_point(self):
        study = plate_study()
        condition = study["conditions"][0]
        foam.add_curve_point(condition, 2.0 / 60000.0, 300.0)
        foam.add_curve_point(condition, 4.0 / 60000.0, 1100.0)
        foam.add_curve_point(condition, 2.0 / 60000.0, 310.0)          # replaces the first point
        self.assertEqual(condition["pump_curve"], [[2.0, 0.31], [4.0, 1.1]])
        fan = sim.flow_new("fan")
        foam.add_curve_point(fan, 10.0 / 3600.0, 12.0, fan=True)
        self.assertEqual(fan["curve"], [[10.0, 12.0]])


if __name__ == "__main__":
    unittest.main()
