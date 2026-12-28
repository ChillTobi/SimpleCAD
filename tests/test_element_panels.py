"""The Machine element panel: bearing, spring, electromagnet, fan, turbine, wing and fastener are set
up in a panel at the right with a preview in the 3-D view.

Run from the repository folder:   python -m unittest tests.test_element_panels
"""
import json
import math
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifold3d  # noqa: E402
import numpy as np  # noqa: E402
import test_fasteners as fasteners  # noqa: E402
from test_fasteners import cad  # noqa: E402
from PyQt5.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PyQt5.QtGui import QWheelEvent  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog  # noqa: E402

APP = QApplication.instance() or QApplication([])
KINDS = tuple(cad.ELEMENT_PANELS)


def mesh_of(part):
    return np.asarray(part["mesh"][0], float), np.asarray(part["mesh"][1])


class Case(unittest.TestCase):
    def setUp(self):
        self.window = cad.MainWindow()
        self.window._proj_hist.reset(self.window._project_state())
        self.addCleanup(self.window.deleteLater)
        # a window of its own would stop the tests here
        patch = mock.patch.object(QDialog, "exec_", side_effect=AssertionError("a window opened"))
        patch.start(); self.addCleanup(patch.stop)

    @property
    def objects(self):
        return self.window.state["objects"]

    @property
    def panel(self):
        return self.window._element_preview["panel"]

    def open(self, kind):
        getattr(self.window, f"_create_{kind}")()
        self.assertEqual(self.window._element_preview["kind"], kind)
        return self.panel

    def update(self):
        """what the timers do a moment after a change"""
        self.window._update_element_preview()
        if self.window._element_results_timer.isActive():
            self.window._update_element_results()

    def keep_faces(self, body):
        """as an import does, for a move and for undo"""
        V, T = np.asarray(body["solid"][0], float), np.asarray(body["solid"][1], int)
        for face in body["faces"]:
            a, b, c = V[T[list(face["tris"])[0]]]
            u = (b - a) / np.linalg.norm(b - a)
            n = np.cross(b - a, c - a) / np.linalg.norm(np.cross(b - a, c - a))
            face.setdefault("frame", [a.tolist(), u.tolist(), np.cross(n, u).tolist(), n.tolist()])
            face.setdefault("boundary", [])
        body["mesh_faces"] = body["faces"]

    def add_block(self, *args, **kwargs):
        body = fasteners.block(*args, **kwargs)
        self.keep_faces(body)
        self.window._cache_normals(body)
        self.objects.append(body)
        self.window._rebuild_tree()
        self.window._mark_dirty()
        return body

    def put(self, objects):
        """these are the project's objects now"""
        self.window.state.update(selected=None, selected_entry_ids=set(), sel_face=None, sel_faces=[])
        self.window.state["objects"][:] = objects
        self.window._rebuild_tree()
        self.window._mark_dirty()

    def click_hole(self, body):
        round_faces = [i for i, f in enumerate(body["faces"]) if not f.get("planar")]
        fitted = [i for i in round_faces if (cad._fit_curved_surface(body, i) or [None])[0] == "cylinder"]
        self.window._select_face(body, (fitted or round_faces)[0])   # (not its chamfer)


class Tools(Case):
    def test_preview_create_and_undo(self):
        """every tool: a preview that is no part of the project, one part of the project per Create"""
        for kind in KINDS:
            with self.subTest(kind):
                before, steps = list(self.objects), self.window._project_state()
                self.open(kind)
                self.assertFalse(self.window._dock_element.isHidden())
                self.assertEqual(self.window.dockWidgetArea(self.window._dock_element), Qt.RightDockWidgetArea)
                preview = [o for o in self.objects if not any(o is b for b in before)]
                self.assertTrue(preview and all(o["preview"] for o in preview))
                self.assertEqual(self.window._project_state(), steps)
                self.assertEqual(cad.measure_entries(preview), [])
                self.update()
                self.assertTrue(self.panel.info.text())
                self.window.btn_element_ok.click()
                self.assertIsNone(self.window._element_preview)
                self.assertTrue(self.window._dock_element.isHidden())
                made = [o for o in self.objects if not any(o is b for b in before)]
                self.assertEqual(len(made), len(preview))
                for entry in made:
                    self.assertNotIn("preview", entry)
                    self.assertIn(kind, entry)                     # its data
                    self.assertEqual(entry["source_format"], kind)
                    self.assertIsNotNone(entry["tree_item"])
                self.assertIs(self.window.state["selected"], made[0])
                self.window._undo()
                self.assertEqual(len(self.objects), len(before))
                self.window._redo()
                self.assertEqual([o["name"] for o in self.objects[len(before):]], [o["name"] for o in made])

    def test_cancel(self):
        for kind in KINDS:
            with self.subTest(kind):
                self.open(kind)
                self.assertTrue(self.objects)
                if kind == "fan":
                    QTest.keyClick(self.window, Qt.Key_Escape)
                else:
                    self.window._cancel_element()
                self.assertEqual(self.objects, [])
                self.assertTrue(self.window._dock_element.isHidden())
                self.assertFalse(self.window._busy())
                self.assertFalse(self.window._dirty)

    def test_values_that_do_not_change_the_shape(self):
        """a value in WORKING keeps the preview's meshes: it must not change them"""
        other = {"speed": 1234.0, "fluid": "water", "pressure": 3.0, "advance": 7.0, "flow_speed": 5.5, "head": 2.2,
                 "alpha": 7.0, "material": "stainless", "load_case": "outer_normal", "residual": 0.2, "wire_d": 0.3,
                 "turns": 77, "drive": "current", "voltage": 5.0, "current": 0.3, "temperature": 90.0,
                 "insulation": "H", "fringing": 0.4, "leakage": 1.5, "spring_force": 0.3, "spring_rate": 0.2,
                 "target_force": 3.0}
        variants = {"fan": [{"kind": k} for k in cad.FAN_KINDS],
                    "turbine": [{"kind": "wind"}, {"kind": "kaplan"}, {"kind": "kaplan", "law": "optimum"}],
                    "magnet": [{"shape": k} for k in cad.MAGNET_SHAPES], "wing": [{}, {"winglet": True}],
                    "spring": [{"kind": k} for k in cad.SPRING_TYPES], "bearing": [None]}
        for kind, starts in variants.items():
            for start in starts:
                panel = cad.ELEMENT_PANELS[kind](start)
                p = panel.parameters()
                parts = panel.build(p)
                for key in panel.WORKING:
                    changed = dict(p, **{key: other[key] if p[key] != other[key] else "air"})
                    self.assertNotEqual(changed, p, (kind, key))
                    self.assertEqual(panel.shape_key(changed), panel.shape_key(p))
                    for a, b in zip(parts, panel.build(changed), strict=True):
                        for x, y in zip(mesh_of(a), mesh_of(b)):
                            np.testing.assert_array_equal(x, y, err_msg=f"{kind} {start} {key}")

    def test_preview_follows_the_values(self):
        panel = self.open("spring")
        height = cad.entry_bounds(self.objects[0])[1][2]
        first = self.objects[0]
        panel._inputs["free_length"].setValue(60.0)
        self.assertTrue(self.window._element_timer.isActive())
        self.update()
        self.assertGreater(cad.entry_bounds(self.objects[0])[1][2], height + 25.0)
        shown = self.objects[0]
        self.assertIsNot(shown, first)
        panel._inputs["material"].setCurrentIndex(3)                 # not the shape: the same meshes
        self.update()
        self.assertIs(self.objects[0], shown)
        self.window.btn_element_ok.click()
        self.assertEqual(self.objects[0]["material"], "Bronze")

    def test_impossible_values(self):
        """no preview and no Create until the values make a part again"""
        panel = self.open("fan")
        panel._inputs["hub_d"].setValue(500.0)
        self.update()
        self.assertEqual(self.objects, [])
        self.assertFalse(self.window.btn_element_ok.isEnabled())
        self.assertTrue(panel.message.text().startswith("⚠"))
        self.window._confirm_element()
        self.assertEqual(self.objects, [])
        panel._inputs["hub_d"].setValue(40.0)
        self.update()
        self.assertEqual(len(self.objects), 2)
        self.assertTrue(self.window.btn_element_ok.isEnabled())
        self.assertIn("Free flow", panel.info.text())

    def test_values_the_formulas_cannot_take(self):
        """the results fail after the shape was built: Create is off and the reason is shown"""
        panel = self.open("turbine")
        self.window._element_results_timer.stop()
        with mock.patch.object(type(panel), "results", side_effect=OverflowError("too large")):
            self.window._update_element_results()
        self.assertEqual(self.objects, [])
        self.assertFalse(self.window.btn_element_ok.isEnabled())
        self.assertIn("too large", panel.message.text())
        self.update()
        self.assertTrue(self.objects and self.window.btn_element_ok.isEnabled())

    def test_create_takes_the_last_change(self):
        """also when it comes before the preview was updated"""
        panel = self.open("wing")
        panel._inputs["span"].setValue(700.0)
        self.window.btn_element_ok.click()
        self.assertEqual(self.objects[0]["wing"]["span"], 700.0)
        lo, hi = cad.entry_bounds(self.objects[0])
        self.assertAlmostEqual(hi[1] - lo[1], 700.0, delta=1.0)
        self.assertEqual(self.open("wing").parameters()["span"], 700.0)          # and is remembered
        self.window._cancel_element()

    def test_other_tools_wait(self):
        self.open("bearing")
        self.window._create_fan()
        self.assertEqual(self.window._element_preview["kind"], "bearing")
        self.assertIn("Bearing", self.window.statusBar().currentMessage())
        self.window._create_pump()
        self.assertIsNone(self.window._pump_preview)
        self.window._undo()
        self.assertEqual(len(self.objects), 1)
        self.window._set_measure_mode(True)
        self.assertFalse(self.window.view3d._measure_mode)
        self.window._reset_session()
        self.assertIsNone(self.window._element_preview)
        self.assertEqual(self.objects, [])

    def test_names(self):
        for expected in ("Fan 1", "Fan 2"):
            self.open("fan"); self.window._confirm_element()
            self.assertEqual([o["name"] for o in self.objects[-2:]], [f"{expected} rotor", f"{expected} frame"])
            self.assertEqual({o["fan"]["set"] for o in self.objects[-2:]}, {expected})
        for expected in ("Bearing 6000", "Bearing 6000 (2)"):
            self.open("bearing"); self.window._confirm_element()
            self.assertEqual(self.objects[-1]["name"], expected)

    def tree_names(self):
        tree = self.window.obj_tree
        return [tree.topLevelItem(i).text(0).split(" ", 1)[1] for i in range(tree.topLevelItemCount())]

    def test_explorer_leaves_the_preview_out(self):
        """also when it is built anew while the panel is open (it kept rows of a cancelled preview)"""
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        for kind in KINDS:
            with self.subTest(kind):
                self.open(kind)
                self.window._rename_entry(plate, f"Plate {kind}")
                self.assertEqual(self.tree_names(), [f"Plate {kind}"])
                self.window.state["selected"] = next(o for o in self.objects if o.get("preview"))
                self.window._cancel_element()
                self.assertIsNone(self.window.state["selected"])
                self.window._rebuild_tree()
                self.assertEqual(self.tree_names(), [f"Plate {kind}"])

    def test_reason_stays_in_sight(self):
        """errors and warnings stand above the buttons, not at the end of the scrolled fields"""
        panel = self.open("fan")
        self.update()
        self.assertFalse(panel.isAncestorOf(panel.message))
        self.assertFalse(panel.message.isHidden())                   # (a warning with the first values)
        panel._inputs["blades"].setValue(12)
        self.update()
        self.assertTrue(panel.message.text().startswith("⚠"))
        self.assertFalse(panel.message.isHidden())
        panel = (self.window._cancel_element(), self.open("wing"))[1]
        self.assertTrue(panel.message.isHidden())

    def test_wheel_scrolls_the_panel(self):
        panel = self.open("wing")
        for key in ("span", "fluid"):
            box = panel._inputs[key]
            before = box.value() if key == "span" else box.currentIndex()
            event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, -120), QPoint(0, -120), Qt.NoButton,
                                Qt.NoModifier, Qt.NoScrollPhase, False)
            QApplication.sendEvent(box, event)
            self.assertEqual(box.value() if key == "span" else box.currentIndex(), before)

    def test_part_around_the_preview_is_transparent(self):
        self.add_block("Around", (200, 200, 100), -50, 5.0)
        aside = self.add_block("Aside", (20, 20, 20), 300, 5.0)
        view = self.window.view3d
        self.open("bearing")
        self.assertEqual(view.see_through, {id(self.objects[0])})
        self.assertNotIn(id(aside), view.see_through)
        self.assertEqual(self.objects[0].get("opacity", 1.0), 1.0)   # (only drawn so)
        self.window._cancel_element()
        self.assertEqual(view.see_through, set())

    def test_collapsed_panel_opens_again(self):
        window = self.window
        self.open("bearing")
        window._dock_collapse_buttons[window._dock_element].click()
        window._cancel_element()
        self.open("spring")
        self.assertFalse(window._dock_collapse_states[window._dock_element]["collapsed"])

    def test_tab_goes_from_the_last_field_to_create(self):
        for kind in KINDS:
            with self.subTest(kind):
                panel, window = self.open(kind), self.window
                before = window.btn_element_ok.previousInFocusChain()
                while not before.focusPolicy() & Qt.TabFocus or before.isHidden():
                    before = before.previousInFocusChain()
                self.assertTrue(panel.isAncestorOf(before))
                self.assertIs(window.btn_element_ok.nextInFocusChain(), window.btn_element_cancel)
                window._cancel_element()

    def test_pressed_button_is_not_held_up(self):
        """a slow part built while an arrow is pressed would let it step twice"""
        panel = self.open("spring")
        panel._inputs["turns"].setValue(20.0)
        with mock.patch.object(QApplication, "mouseButtons", return_value=Qt.LeftButton), \
                mock.patch.object(self.window, "_update_element_preview") as update:
            self.window._element_timer.timeout.emit()
            update.assert_not_called()
        self.assertTrue(self.window._element_timer.isActive())


class Fastener(Case):
    def test_hole_chosen_before_and_after(self):
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        other = self.add_block("Other", (30, 30, 8), 40, 9.0)
        self.click_hole(plate)
        panel = self.open("fastener")
        self.assertEqual((panel.fit["host"], panel.size.currentData()), ("Plate", 6.0))
        self.assertEqual(len([o for o in self.objects if o.get("preview")]), 2)          # screw and nut
        panel.washer.setChecked(True)
        self.click_hole(plate)                                       # the same hole: nothing is reset
        self.assertTrue(panel.washer.isChecked())
        self.click_hole(other)
        self.update()
        self.assertEqual((panel.fit["host"], panel.size.currentData()), ("Other", 8.0))
        preview = [o for o in self.objects if o.get("preview")]
        for entry in preview:
            low, high = cad.entry_bounds(entry)
            self.assertGreater(low[2], 20.0)                         # (the plate ends at 10)
        self.window._confirm_element()
        made = [o for o in self.objects if o.get("fastener")]
        self.assertEqual({o["fastener"]["host"] for o in made}, {"Other"})
        self.assertIn("joint", made[0]["fastener"])
        self.assertEqual(len({o["name"] for o in made}), len(made))

    def test_no_hole(self):
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        panel = self.open("fastener")
        self.assertIsNone(panel.fit)
        self.assertIn("click the face of a hole", panel.target.text())
        self.window._select_face(plate, next(i for i, f in enumerate(plate["faces"]) if f.get("planar")))
        self.assertIsNone(panel.fit)
        self.assertIn("not the inside of a hole", panel.target.text())
        self.click_hole(plate)
        self.assertEqual(panel.fit["host"], "Plate")
        self.assertNotIn("not the inside of a hole", panel.target.text())
        self.window._deselect()                                      # the hole stays chosen
        self.assertEqual(panel.fit["host"], "Plate")

    def test_follows_the_part(self):
        """the part with the hole is moved, renamed or gone while the panel is open"""
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        self.click_hole(plate)
        panel = self.open("fastener")
        panel.length.setValue(25.0)
        plate["solid"] = ([[x + 100.0, y, z] for x, y, z in plate["solid"][0]], plate["solid"][1])
        plate["name"] = "Moved"
        self.window._mark_dirty()
        self.assertTrue(self.window._element_timer.isActive())
        self.update()
        screw = next(o for o in self.objects if o.get("preview"))
        self.assertAlmostEqual(screw["position"][0], 100.0, places=3)
        self.assertEqual((panel.fit["host"], panel.length.value()), ("Moved", 25.0))
        self.objects.remove(plate)
        self.update()
        self.assertIsNone(panel.fit)
        self.window._confirm_element()
        self.assertNotIn("host", self.objects[0]["fastener"])

    def test_part_moved_in_the_properties(self):
        """the preview goes along at once, and moving is an undo step of its own"""
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        for face in plate["faces"]:                                  # as an imported STEP part has them
            if face.get("planar"):
                face.update(frame=[[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], boundary=[])
        plate.update(mesh_vertices=[list(v) for v in plate["solid"][0]], mesh_faces=plate["faces"],
                     triangles=plate["solid"][1], position=[0.0] * 3, rotation=[0.0] * 3)
        self.window._proj_hist.reset(self.window._project_state())
        self.click_hole(plate)
        self.open("fastener")
        self.window._select_entry(plate)
        self.window.import_position[0].setValue(40.0)
        self.assertEqual(plate["position"][0], 40.0)
        self.assertTrue(self.window._element_timer.isActive())
        self.update()
        for entry in (o for o in self.objects if o.get("preview")):
            self.assertAlmostEqual(entry["position"][0], 40.0, places=3)
        self.window._confirm_element()
        self.assertEqual(len(self.objects), 3)
        self.window._undo()
        self.assertEqual([o["position"][0] for o in self.objects], [40.0])

    def test_head_stays_on_its_side(self):
        """of a part that is turned over; and a surface that is one face has no holes to choose"""
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        self.click_hole(plate)
        self.open("fastener")
        top = self.window._element_preview["entries"][0]["position"][2]
        turn = cad._import_rotation_matrix([180.0, 0.0, 0.0])
        plate["solid"] = ((np.asarray(plate["solid"][0]) @ turn.T).tolist(), plate["solid"][1])
        plate["rotation"] = [180.0, 0.0, 0.0]
        self.update()
        self.assertAlmostEqual(self.window._element_preview["entries"][0]["position"][2], -top, places=3)
        plate["faces"] = [{"kind": "mesh", "planar": False, "tris": range(len(plate["triangles"]))}]
        self.window._deselect()
        self.window._cancel_element()
        panel = self.open("fastener")
        self.window._select_face(plate, 0)
        self.assertIn("cannot be recognised", panel.target.text())
        self.window._deselect()
        self.assertNotIn("⚠", panel.target.text())

    def test_click_goes_through_the_preview(self):
        plate = self.add_block("Plate", (30, 30, 10), 0, 6.6)
        self.click_hole(plate)
        self.open("fastener")
        view, down = self.window.view3d, np.array([0.0, 0.0, -1.0])
        for start in ([0.0, 0.0, 50.0], [4.0, 0.0, 50.0]):               # on the screw's head
            hit = view._pick_face(np.array(start), down)
            self.assertTrue(hit is None or hit[1] is plate)
        self.window._confirm_element()
        self.assertIsNot(view._pick_face(np.array([4.0, 0.0, 50.0]), down)[1], plate)


class Edit(Case):
    """A finished part opens its panel again; its parts are changed in place."""

    def make(self, kind, change=None):
        before = list(self.objects)
        self.open(kind)
        if change is not None:
            change(self.panel)
        self.update()
        self.window.btn_element_ok.click()
        self.assertIsNone(self.window._element_preview)
        return [o for o in self.objects if not any(o is b for b in before)]

    def edit(self, entry):
        self.window._edit_entry_obj(entry)
        self.assertIsNotNone(self.window._element_preview, self.window.statusBar().currentMessage())
        return self.panel

    def apply(self):
        self.update()
        self.window.btn_element_ok.click()
        self.assertIsNone(self.window._element_preview, self.window.statusBar().currentMessage())

    def set(self, key, value):
        self.panel._inputs[key].setValue(value)

    def choose(self, key, value):
        box = self.panel._inputs[key]
        box.setCurrentIndex(box.findData(value))

    CHANGES = {"spring": ("coil_d", 14.0), "fan": ("diameter", 150.0), "turbine": ("diameter", 400.0),
               "wing": ("chord_root", 210.0), "magnet": ("coil_length", 33.0)}

    def test_values_come_back(self):
        """every tool: the panel has the values the part was made with, also after saving"""
        for kind in KINDS:
            with self.subTest(kind):
                def change(panel):
                    if kind in self.CHANGES:
                        self.set(*self.CHANGES[kind])
                self.make(kind, change)
                data = self.window._project_data()
                self.put(self.window._objects_from_data(json.loads(json.dumps(data))))
                part = next(o for o in self.objects if kind in o)
                was = self.window._last_elements[kind]
                panel = self.edit(part)
                self.assertEqual(self.window.btn_element_ok.text(), "✔ Apply")
                now = panel.parameters()
                for key, value in was.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(now[key], value, 3, key)
                    else:
                        self.assertEqual(now[key], value, key)
                self.window._cancel_element()

    def test_nothing_changed(self):
        """opening, cancelling and applying without a change leave the project as it was"""
        for kind in KINDS:
            with self.subTest(kind):
                part = self.make(kind)[0]
                state, objects, last = self.window._project_state(), list(self.objects), \
                    dict(self.window._last_elements)
                for end in (self.window._cancel_element, self.window.btn_element_ok.click):
                    self.edit(part); self.update()
                    self.assertEqual(self.window._project_state(), state)        # also while it is open
                    end()
                    self.assertIsNone(self.window._element_preview)
                    self.assertEqual(self.window._project_state(), state)
                    self.assertTrue(all(a is b for a, b in zip(self.objects, objects)))
                    self.assertEqual(self.window.view3d.replaced, set())
                self.assertEqual(self.window._last_elements, last)

    def test_changed_in_place(self):
        """place, name, look and number of objects stay; one step back undoes it"""
        for kind, (key, value) in self.CHANGES.items():
            with self.subTest(kind):
                parts = self.make(kind)
                for index, part in enumerate(parts):
                    part.update(position=[10.0, 20.0, 5.0 + index], rotation=[90.0, 0.0, 30.0])
                    part["name"] = f"mine {kind} {index}"
                    world = np.asarray(part["mesh_vertices"], float) @ \
                        cad._import_rotation_matrix(part["rotation"]).T + part["position"]
                    part["solid"] = (world.tolist(), part["triangles"])
                parts[0].update(color=(0.1, 0.9, 0.1), opacity=0.6, material="Copper")
                self.window._mark_dirty()
                before, count, names = self.window._project_state(), len(self.objects), [o["name"] for o in parts]
                sets = [p[kind].get("set") for p in parts]
                meshes = [np.asarray(p["mesh_vertices"], float) for p in parts]
                self.edit(parts[0]); self.set(key, value); self.apply()
                self.assertEqual(len(self.objects), count)
                self.assertTrue(all(any(o is p for o in self.objects) for p in parts))
                self.assertEqual([p["name"] for p in parts], names)
                self.assertEqual([p[kind].get("set") for p in parts], sets)
                self.assertTrue(all("role" not in p and "_look" not in p and "preview" not in p for p in parts))
                self.assertEqual((tuple(parts[0]["color"]), parts[0]["opacity"], parts[0]["material"]),
                                 ((0.1, 0.9, 0.1), 0.6, "Copper"))
                self.assertAlmostEqual(parts[0][kind][key], value)
                changed = [np.asarray(p["mesh_vertices"], float) for p in parts]
                self.assertTrue(any(a.shape != b.shape or not np.allclose(a, b) for a, b in zip(meshes, changed)))
                for index, part in enumerate(parts):
                    self.assertEqual(list(part["position"]), [10.0, 20.0, 5.0 + index])
                    self.assertEqual(list(part["rotation"]), [90.0, 0.0, 30.0])
                    world = changed[index] @ cad._import_rotation_matrix(part["rotation"]).T + part["position"]
                    np.testing.assert_allclose(np.asarray(part["solid"][0], float), world, atol=1e-6)
                self.window._undo()
                self.assertEqual(self.window._project_state(), before)
                self.window._redo()
                self.assertAlmostEqual(next(o for o in self.objects if o["name"] == names[0])[kind][key], value)

    def test_names_with_the_size_follow(self):
        spring = self.make("spring", lambda p: self.set("coil_d", 10.0))[0]
        self.assertEqual(spring["name"], "Compression spring 1×11")
        self.edit(spring); self.set("coil_d", 12.0); self.apply()
        self.assertEqual(spring["name"], "Compression spring 1×13")
        spring["name"] = "Return spring"
        self.edit(spring); self.set("coil_d", 14.0); self.apply()
        self.assertEqual(spring["name"], "Return spring")

    def test_parts_go_and_come(self):
        """a frame switched off goes, one switched on is added; one deleted before stays away"""
        rotor, frame = self.make("fan")
        self.edit(frame); self.panel._inputs["frame"].setChecked(False); self.apply()
        self.assertEqual([o for o in self.objects if "fan" in o], [rotor])
        self.assertIs(self.window.state["selected"], rotor)
        self.assertFalse(rotor["fan"]["frame"])
        self.edit(rotor); self.panel._inputs["frame"].setChecked(True); self.apply()
        fan = [o for o in self.objects if "fan" in o]
        self.assertEqual([o["name"] for o in fan], ["Fan 1 rotor", "Fan 1 frame"])
        self.assertEqual({o["fan"]["set"] for o in fan}, {"Fan 1"})
        self.put([o for o in self.objects if o is not fan[1]])
        self.edit(rotor)
        self.assertFalse(self.panel._inputs["frame"].isChecked())
        self.set("diameter", 140.0); self.apply()
        self.assertEqual([o for o in self.objects if "fan" in o], [rotor])
        core, coil, armature = self.make("magnet")
        self.put([o for o in self.objects if o is not armature])
        self.edit(coil); self.set("coil_length", 40.0); self.apply()
        self.assertEqual([o for o in self.objects if "magnet" in o], [core, coil])

    def test_another_kind_gets_another_name(self):
        rotor, _frame = self.make("fan")
        self.edit(rotor); self.choose("kind", "propeller"); self.apply()
        fan = [o for o in self.objects if "fan" in o]
        self.assertEqual(len(fan), 1)
        self.assertIs(fan[0], rotor)
        self.assertEqual(rotor["name"], "Propeller 1 rotor")
        self.assertEqual(rotor["fan"]["set"], "Propeller 1")

    def test_two_sets_stay_apart(self):
        first, second = self.make("fan"), self.make("fan")
        self.edit(second[0]); self.set("diameter", 90.0); self.apply()
        self.assertTrue(all(o["fan"]["diameter"] == 90.0 for o in second))
        self.assertTrue(all(o["fan"]["diameter"] != 90.0 for o in first))

    def test_part_others_are_built_on_does_not_go(self):
        rotor, frame = self.make("fan")
        sketch = cad.Sketch("XY", "on the frame")
        self.objects.append({"type": "sketch", "name": sketch.name, "sketch": sketch, "parent": frame,
                             "visible": True, "tree_item": None})
        self.edit(rotor); self.panel._inputs["frame"].setChecked(False); self.update()
        self.window.btn_element_ok.click()
        self.assertIsNotNone(self.window._element_preview)
        self.assertIn("other objects are built on it", self.panel.message.text())
        self.window._cancel_element()
        self.assertIn(frame["name"], [o["name"] for o in self.objects])

    def test_renamed_set_is_not_taken_for_another(self):
        """a renamed fan and a new one may have the same set name (in older projects): an edit
        changes the parts that belong together, by place and values"""
        first = self.make("fan")
        for part, name in zip(first, ("Rotor A", "Frame A")):
            part["name"] = name
        second = self.make("fan")
        self.assertNotEqual(second[0]["fan"]["set"], first[0]["fan"]["set"])           # new ones differ
        for values in (True, False):                                 # equal values, then other ones
            for part in second:
                part["name"], part["fan"]["set"] = f"Fan 1 {part['fan']['role']}", "Fan 1"
            for mine, others in ((first, second), (second, first)):
                for part in mine:
                    self.edit(part)
                    members = self.window._element_preview["edit"]["members"].values()
                    self.assertEqual({id(o) for o in members}, {id(o) for o in mine})
                    self.window._cancel_element()
            self.edit(second[0]); self.set("diameter", 90.0); self.apply()
            self.assertEqual([o["fan"]["diameter"] for o in second], [90.0, 90.0])
            self.assertTrue(all(o["fan"]["diameter"] != 90.0 for o in first))
        self.edit(second[1]); self.panel._inputs["frame"].setChecked(False); self.apply()
        self.assertEqual([o["name"] for o in self.objects], ["Rotor A", "Frame A", "Fan 1 rotor"])

    def test_what_is_built_on_it_follows(self):
        spring = self.make("spring")[0]
        surface = {"type": "surface", "name": "Surface 1", "parent": spring, "reference_face": 0,
                   "offset": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "tangent_position": None, "width": 20.0,
                   "height": 20.0, "visible": True, "tree_item": None}
        surface["frame"] = self.window._surface_frame(spring, 0, surface["offset"], surface["rotation"], None)
        self.put([spring, surface])
        before = np.asarray(surface["frame"][0], float)
        self.edit(spring); self.set("free_length", 80.0); self.apply()
        after = np.asarray(surface["frame"][0], float)
        self.assertGreater(float(np.linalg.norm(after - before)), 10.0)
        state = self.window._project_state()
        self.put(self.window._objects_from_data(json.loads(state)))
        np.testing.assert_allclose(np.asarray(self.objects[1]["frame"][0], float), after, atol=1e-6)

    def test_what_is_built_on_it_cannot_follow(self):
        """then nothing is changed at all, and the parts are drawn anew"""
        spring = self.make("spring")[0]
        sketch = cad.Sketch("XY", "on the spring")
        child = {"type": "sketch", "name": sketch.name, "sketch": sketch, "parent": spring,
                 "visible": True, "tree_item": None}
        self.put([spring, child])
        state = self.window._project_state()

        def half_done(_entry, *_args):
            sketch.name = "changed"
            child["visible"] = False
            raise ValueError("no such face")
        for _twice in range(2):
            self.edit(spring); self.set("coil_d", 14.0); self.update()
            spring["_vbo_id"] = 7
            with mock.patch.object(self.window, "_regenerate", half_done):
                self.window.btn_element_ok.click()
            self.assertIsNone(self.window._element_preview)
            self.assertEqual(self.window._project_state(), state)
            self.assertNotIn("_vbo_id", spring)
            self.assertIn("stays as it was", self.window.statusBar().currentMessage())
        self.window.view3d._pending_buffer_deletes.clear()

    def test_value_without_a_new_shape(self):
        """what is built on the part need not follow then"""
        rotor, _frame = self.make("fan")
        self.edit(rotor); self.set("speed", 1234.0); self.update()
        with mock.patch.object(self.window, "_regenerate", side_effect=ValueError("no such face")):
            self.window.btn_element_ok.click()
        self.assertEqual(rotor["fan"]["speed"], 1234.0)

    def test_nothing_left(self):
        """only parts that were deleted before would be made: a reason, and no Apply"""
        _rotor, frame = self.make("fan")
        self.put([frame])
        self.edit(frame); self.panel._inputs["frame"].setChecked(False); self.update()
        self.assertFalse(self.window.btn_element_ok.isEnabled())
        self.assertIn("deleted from the project", self.panel.message.text())
        self.panel._inputs["frame"].setChecked(True); self.update()
        self.assertTrue(self.window.btn_element_ok.isEnabled())

    def test_studies_follow_the_new_set(self):
        rotor, _frame = self.make("fan")
        fan = {"name": "Blower", "kind": "fan", "flow": {"source": "Fan 1"}}
        self.window._thermal_study = {"components": [fan]}
        self.addCleanup(setattr, self.window, "_thermal_study", None)
        self.edit(rotor); self.choose("kind", "centrifugal"); self.apply()
        self.assertEqual(fan["flow"]["source"], "Fan wheel 1")
        self.window._undo()
        self.assertEqual(fan["flow"]["source"], "Fan 1")
        self.window._redo()
        self.assertEqual(fan["flow"]["source"], "Fan wheel 1")

    def test_open_assembly_after_undo(self):
        spring = self.make("spring", lambda p: self.set("coil_d", 10.0))[0]
        component = {"name": "s", "kind": "project", "source_name": spring["name"]}
        self.window._assembly["components"].append(component)
        self.addCleanup(self.window._assembly["components"].clear)
        for coil in (12.0, 14.0):
            self.edit(spring); self.set("coil_d", coil); self.apply()
        self.assertEqual(component["source_name"], "Compression spring 1×15")
        for step, name in ((self.window._undo, "1×13"), (self.window._undo, "1×11"), (self.window._redo, "1×13")):
            step()
            self.assertEqual(component["source_name"], f"Compression spring {name}")
            self.assertIn(component["source_name"], [o["name"] for o in self.objects])

    def test_names_used_again(self):
        """undo and redo take back the renaming of their step, no other one"""
        first, second = self.make("spring", lambda p: self.set("coil_d", 10.0))[0], \
            self.make("spring", lambda p: self.set("coil_d", 12.0))[0]
        first["spring"]["free_length"] = 31.0                       # (to tell it from the other one)
        self.window._mark_dirty()
        component = {"name": "s", "kind": "project", "source_name": first["name"]}
        self.window._assembly["components"].append(component)
        self.addCleanup(self.window._assembly["components"].clear)
        self.window._rename_entry(first, "B")
        self.window._rename_entry(second, "Compression spring 1×11")
        for step in (self.window._undo, self.window._undo, self.window._redo, self.window._redo,
                     self.window._undo, self.window._redo):
            step()
            named = next(o for o in self.objects if o["name"] == component["source_name"])
            self.assertEqual(named["spring"]["free_length"], 31.0)

    def test_name_of_a_deleted_part(self):
        """a part gets the name of a deleted one: undo gives each component its own part back"""
        first, second = self.make("bearing")[0], self.make("spring")[0]
        names = [first["name"], second["name"]]
        components = [{"name": name, "kind": "project", "source_name": name} for name in names]
        self.window._assembly["components"].extend(components)
        self.addCleanup(self.window._assembly["components"].clear)
        self.put([second])
        self.window._rename_entry(second, names[0])
        self.assertEqual(components[1]["source_name"], names[0])
        self.window._undo(); self.window._undo()
        self.assertEqual([c["source_name"] for c in components], names)

    def test_deleted_source_stays_missing(self):
        """a new part that gets the old name of a deleted one is not taken for it"""
        bearing = self.make("bearing")[0]
        name = bearing["name"]
        component = {"name": "b", "kind": "project", "source_name": name}
        self.window._assembly["components"].append(component)
        self.addCleanup(self.window._assembly["components"].clear)
        self.window._rename_entry(bearing, "Front")
        self.put([])
        self.assertEqual(self.make("bearing")[0]["name"], name)
        self.make("spring")
        self.window._undo()
        self.assertEqual(component["source_name"], "Front")

    def test_parts_of_equal_sets_moved_apart(self):
        sets = [self.make("magnet"), self.make("magnet")]
        for side, parts in zip(("Left", "Right"), sets):
            for part in parts:
                part["name"] = f"{side} {part['magnet']['role']}"
                part["magnet"]["set"] = "Plunger solenoid 1"
                part["position"] = [60.0 * (side == "Right"), 0.0, 2.0 * (part["magnet"]["role"] == "armature")]
        for together in (False, True):
            for part in sets[0] + sets[1]:
                part["position"] = [0.0, 0.0, 0.0] if together else part["position"]
            for parts in sets:
                for part in parts:
                    found = self.window._element_edit(part, "magnet")["members"].values()
                    self.assertEqual({id(o) for o in found}, {id(o) for o in parts})

    def test_other_part_of_the_same_name(self):
        """the assembly means the first of two parts called the same: it does not follow the second"""
        first, second = self.make("spring")[0], self.make("spring")[0]
        second["name"] = first["name"]
        component = {"name": "s", "kind": "project", "source_name": first["name"]}
        self.window._assembly["components"].append(component)
        self.addCleanup(self.window._assembly["components"].clear)
        self.edit(second); self.set("coil_d", 14.0); self.apply()
        self.assertNotEqual(second["name"], first["name"])
        self.assertEqual(component["source_name"], first["name"])

    def test_look_changed_while_open(self):
        rotor, frame = self.make("fan")
        self.edit(rotor); self.update()
        rotor["color"], frame["visible"] = (0.9, 0.1, 0.1), False
        self.window._mark_dirty(); self.update()
        made = self.window._element_preview["entries"]
        self.assertEqual(tuple(made[0]["color"]), (0.9, 0.1, 0.1))
        self.assertEqual([o["visible"] for o in made], [True, False])
        self.window.btn_element_ok.click()
        self.assertIn("unchanged", self.window.statusBar().currentMessage())

    def test_long_name(self):
        bearing = self.make("bearing")[0]
        bearing["name"] = "b" * 90
        self.edit(bearing)
        self.assertLess(len(self.window._dock_element.windowTitle()), 50)

    def test_check_box_clicked_twice(self):
        spring = self.make("spring")[0]
        for state in (Qt.Unchecked, Qt.Checked):
            spring["tree_item"].setCheckState(0, state)
        self.window._on_tree_double_click(spring["tree_item"], 0)
        self.assertIsNone(self.window._element_preview)

    def test_originals_are_out_of_the_way(self):
        rotor, frame = self.make("fan")
        self.edit(rotor); self.update()
        self.assertEqual(self.window.view3d.replaced, {id(rotor), id(frame)})
        self.assertFalse(self.window.view3d._shown(rotor))
        self.assertTrue(cad.entry_visible(rotor))
        self.window._cancel_element()
        self.assertTrue(self.window.view3d._shown(rotor))

    def test_menu_and_tree(self):
        """a double-click in the explorer opens it; screws keep their joint check there"""
        spring = self.make("spring")[0]
        self.window._on_tree_double_click(spring["tree_item"], 0)
        self.assertEqual(self.window._element_preview["edit"]["clicked"], spring)
        self.window._cancel_element()
        screw = self.make("fastener")[0]
        with mock.patch.object(self.window, "_joint_check_entry") as check:
            self.window._on_tree_double_click(screw["tree_item"], 0)
        check.assert_called_once_with(screw)
        self.assertIsNone(self.window._element_preview)


class EditFastener(Case):
    """A screw with washers and nut in a hole is found again by where the parts are."""

    def place(self, washer=False, nut=False, flip=False, body=None):
        body = body or self.add_block("Plate", (60, 40, 10), 0, 6.6)
        self.open("fastener"); self.click_hole(body)
        for box, value in ((self.panel.washer, washer), (self.panel.nut, nut), (self.panel.flip, flip)):
            if box.isChecked() != value:
                box.click()
        self.update(); self.window.btn_element_ok.click()
        return body, [o for o in self.objects if "fastener" in o]

    def places(self, parts):
        return [(list(p["position"]), list(p["rotation"])) for p in parts]

    def test_all_combinations_are_found(self):
        for washer in (False, True):
            for nut in (False, True):
                for flip in (False, True):
                    with self.subTest(washer=washer, nut=nut, flip=flip):
                        self.put([])
                        body, parts = self.place(washer, nut, flip)
                        self.assertEqual(len(parts), 1 + nut + washer * (1 + nut))
                        state = self.window._project_state()
                        for part in parts:
                            self.window._edit_element(part); self.update()
                            panel = self.panel
                            self.assertEqual((panel.washer.isChecked(), panel.nut.isChecked()), (washer, nut))
                            self.assertEqual(len(self.window._element_preview["edit"]["members"]), len(parts))
                            made = self.window._element_preview["entries"]
                            for a, b in zip(self.places(parts), self.places(made)):
                                np.testing.assert_allclose(a[0], b[0], atol=1e-3)
                            self.window.btn_element_ok.click()
                            self.assertEqual(self.window._project_state(), state)

    def test_length_and_nut(self):
        _body, (screw, _washer, _nut, _far) = self.sorted_place()
        screw["fastener"]["joint"]["torque_nm"] = 7.5
        screw["fastener"]["joint"]["mode"] = "torque"
        self.window._mark_dirty()
        self.window._edit_element(screw)
        self.panel.length.setValue(40.0)
        self.panel.nut.click()
        self.apply_now()
        parts = [o for o in self.objects if "fastener" in o]
        self.assertEqual({o["fastener"]["kind"] for o in parts}, {"cap", "washer"})
        self.assertEqual(screw["fastener"]["length"], 40.0)
        joint = screw["fastener"]["joint"]
        self.assertEqual((joint["torque_nm"], joint["mode"]), (7.5, "torque"))       # set by hand
        self.assertEqual(joint["thread"], "tapped")                                  # follows the parts

    def apply_now(self):
        self.update(); self.window.btn_element_ok.click()
        self.assertIsNone(self.window._element_preview)

    def sorted_place(self, flip=False):
        body, parts = self.place(True, True, flip)
        kinds = [o["fastener"]["kind"] for o in parts]
        return body, (parts[0], parts[1], parts[kinds.index("nut")],
                      next(o for o in parts[2:] if o["fastener"]["kind"] == "washer"))

    def test_plate_moved(self):
        """screw and plate moved together are still a joint; a screw alone stays where it is"""
        body, (screw, washer, nut, far) = self.sorted_place()
        self.window._edit_element(washer)
        self.assertEqual(len(self.window._element_preview["edit"]["members"]), 4)
        self.window._cancel_element()
        screw["position"] = [100.0, 0.0, 0.0]
        self.window._edit_element(screw); self.update()
        self.assertEqual(list(self.window._element_preview["edit"]["members"]), ["main"])
        self.panel.length.setValue(50.0)
        self.apply_now()
        self.assertEqual(list(screw["position"]), [100.0, 0.0, 0.0])
        self.assertEqual(len([o for o in self.objects if "fastener" in o]), 4)

    def test_hidden_host(self):
        """the plate is hidden: the joint is found all the same, or the screw keeps its place"""
        body, (screw, *_rest) = self.sorted_place()
        where = list(screw["position"])
        body["visible"] = False
        self.window._edit_element(screw); self.update()
        self.panel.length.setValue(50.0)
        self.apply_now()
        np.testing.assert_allclose(screw["position"], where, atol=1e-3)

    def test_renamed_plate(self):
        body, (screw, *_rest) = self.sorted_place()
        with mock.patch.object(cad.QInputDialog, "getText", return_value=("Base", True)):
            self.window._rename_entry(body)
        self.assertEqual(screw["fastener"]["host"], "Base")
        self.assertEqual(screw["fastener"]["joint"]["host"], "Base")


    HAND = {"mode": "torque", "torque_nm": 8.5, "axial_n": 1200.0, "shear_n": 300.0, "k_factor": 0.14}

    def test_settings_by_hand_stay(self):
        """also when the screw was in no hole before"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        self.open("fastener"); self.update(); self.window.btn_element_ok.click()
        screw = self.objects[-1]
        screw["fastener"]["joint"] = cad.joint_settings(self.HAND)
        self.window._mark_dirty()
        self.window._edit_element(screw); self.click_hole(body); self.panel.nut.click()
        self.apply_now()
        joint = screw["fastener"]["joint"]
        self.assertEqual({key: joint[key] for key in self.HAND}, self.HAND)
        self.assertEqual((joint["thread"], joint["host"]), ("nut", "Plate"))
        joint["engagement"] = 3.3                                       # made by hand too
        self.window._mark_dirty()
        self.window._edit_element(screw); self.panel.length.setValue(45.0); self.apply_now()
        self.assertEqual(screw["fastener"]["joint"]["engagement"], 3.3)

    def test_hidden_plate_in_the_stack(self):
        """a plate hidden since then is still clamped, and the parts keep the host they had"""
        for hidden in (0, 1):
            with self.subTest(hidden):
                self.put([])
                lower = self.add_block("A", (60, 40, 10), 0, 6.6)
                upper = self.add_block("B", (60, 40, 6), 10, 6.6)
                _body, parts = self.place(True, True, body=lower)
                where = self.places(parts)
                (lower, upper)[hidden]["visible"] = False
                self.window._mark_dirty()
                self.window._edit_element(parts[0])
                self.assertEqual(len(self.window._element_preview["edit"]["members"]), 4)
                self.panel.grade.setCurrentIndex(self.panel.grade.findData("10.9")); self.apply_now()
                self.assertEqual({o["fastener"]["host"] for o in parts}, {"A"})
                self.assertEqual(parts[0]["fastener"]["joint"]["host"], "A")
                for a, b in zip(where, self.places(parts)):
                    np.testing.assert_allclose(a[0], b[0], atol=1e-6)

    def test_deleted_washer(self):
        """the others still belong together; the deleted one stays away until its box is ticked anew"""
        for gone in ("washer", "far washer"):
            with self.subTest(gone):
                self.put([])
                body, parts = self.sorted_place()
                roles = dict(zip(("main", "washer", "nut", "far washer"), parts))
                self.put([o for o in self.objects if o is not roles[gone]])
                count = len(self.objects)
                self.window._edit_element(roles["nut"])
                self.assertEqual(set(self.window._element_preview["edit"]["members"]), set(roles) - {gone})
                self.assertTrue(self.panel.nut.isChecked() and self.panel.washer.isChecked())
                self.panel.size.setCurrentIndex(self.panel.size.findData(5.0)); self.apply_now()
                self.assertEqual(len(self.objects), count)
                self.assertEqual({o["fastener"]["size"] for o in self.objects if "fastener" in o}, {5.0})
                self.assertEqual(roles["nut"]["name"], "Nut M5")
                self.window._edit_element(roles["main"])
                self.panel.washer.click(); self.panel.washer.click(); self.apply_now()
                self.assertEqual(len(self.objects), count + 1)

    def test_plate_thicker_since(self):
        body, (screw, washer, nut, far) = self.sorted_place()
        thick = fasteners.block("Plate", (60, 40, 14), -4, 6.6)
        body.update({key: thick[key] for key in ("solid", "faces")}); self.window._cache_normals(body)
        self.window._mark_dirty()
        self.window._edit_element(screw); self.update()
        self.assertEqual(len(self.window._element_preview["edit"]["members"]), 4)
        self.apply_now()
        self.assertAlmostEqual(far["position"][2], -4.0)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 14.0)
        self.assertLess(nut["position"][2], -5.0)

    def resize(self, body, low, high, pocket=None):
        """`pocket`: (width, height of its floor, corners) of one on the lower side"""
        new = fasteners.block(body["name"], (60, 40, high - low), low, 6.6)
        if pocket:
            m3 = fasteners.manifold3d
            solid = m3.Manifold.cube([60, 40, high - low]).translate([-30, -20, low])
            solid -= m3.Manifold.cylinder(high - low + 2, 3.3, 3.3, 48).translate([0, 0, low - 1])
            radius = pocket[0] / 2 / math.cos(math.pi / pocket[2])
            solid -= m3.Manifold.cylinder(pocket[1] - low + 1, radius, radius, pocket[2]).translate([0, 0, low - 1])
            mesh = solid.to_mesh()
            V = np.asarray(mesh.vert_properties, float)[:, :3].tolist()
            T = [tuple(int(i) for i in t) for t in np.asarray(mesh.tri_verts)]
            new.update(solid=(V, T), faces=fasteners.sim.segment_faces(V, T))
        V, T = new["solid"]
        body.update(solid=(V, T), triangles=T, mesh_vertices=V, faces=new["faces"],
                    position=[0, 0, 0], rotation=[0, 0, 0])
        self.keep_faces(body)
        self.window._cache_normals(body)

    def test_plate_thinner_since(self):
        """the nut's side has moved up: its parts follow, and values set by hand stay"""
        for lower_plate in (False, True):
            for file in (False, True):          # (a project from before "placed" was kept)
                with self.subTest(lower_plate=lower_plate, file=file):
                    self.put([])
                    if lower_plate:
                        below = self.add_block("Below", (60, 40, 5), -5, 6.6)
                    body, (screw, washer, nut, far) = self.sorted_place(flip=lower_plate)
                    self.assertGreater(screw["position"][2], 10.0)
                    screw["fastener"]["joint"]["clamped_material"] = "Steel"
                    if file:
                        del screw["fastener"]["placed"]
                    if lower_plate:
                        self.objects.remove(below)
                    else:
                        self.resize(body, 2, 10)
                    self.window._mark_dirty()
                    self.window._edit_element(screw)
                    self.assertEqual(len(self.window._element_preview["edit"]["members"]), 4)
                    self.panel.grade.setCurrentIndex(self.panel.grade.findData("12.9")); self.apply_now()
                    face = 0.0 if lower_plate else 2.0
                    self.assertAlmostEqual(far["position"][2], face)
                    self.assertAlmostEqual(nut["position"][2], face - 1.6, 4)
                    joint = screw["fastener"]["joint"]
                    self.assertEqual((joint["thread"], joint["clamped_material"]), ("nut", "Steel"))
                    self.assertAlmostEqual(joint["clamped"], 10.0 - face)
                    joint["clamped"] = 5.0                              # now by hand: it stays
                    self.window._mark_dirty()
                    self.window._edit_element(screw)
                    self.panel.grade.setCurrentIndex(self.panel.grade.findData("10.9")); self.apply_now()
                    self.assertEqual(screw["fastener"]["joint"]["clamped"], 5.0)

    def test_pocket_for_the_nut(self):
        """cut after the joint was made: the nut goes to its floor; and it stays there when a plate
        between is deleted"""
        for shape in ((10.3, 4, 6), (13.0, 4, 48)):
            self.put([])
            body, (screw, nut) = self.place(False, True)
            self.resize(body, 0, 10, shape); self.window._mark_dirty()
            self.window._edit_element(screw); self.apply_now()
            self.assertAlmostEqual(nut["position"][2], 4.0, 4)
            self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 6.0, 4)
        self.put([])
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        middle = self.add_block("Middle", (60, 40, 10), -10, 6.6)
        bottom = self.add_block("Bottom", (60, 40, 10), -20, 6.6)
        self.resize(bottom, -20, -10, (10.3, -14, 6))
        _body, (screw, nut) = self.place(False, True, True, body=body)
        self.assertAlmostEqual(nut["position"][2], -14.0, 4)
        self.objects.remove(middle)
        self.window._mark_dirty()
        state = self.window._project_state()
        for part in (screw, nut):
            self.window._edit_element(part); self.apply_now()
            self.assertEqual(self.window._project_state(), state)

    def test_nut_behind_a_gap(self):
        """it belongs to the joint: it gets the new size, moves along, and follows its plate later"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        middle = self.add_block("Middle", (60, 40, 10), -10, 6.6)
        bottom = self.add_block("Bottom", (60, 40, 10), -20, 6.6)
        _body, parts = self.place(True, True, True, body=body)
        screw, nut = parts[0], next(o for o in parts if o["fastener"]["kind"] == "nut")
        self.objects.remove(middle); self.window._mark_dirty()
        self.window._edit_element(screw)
        self.assertEqual(len(self.window._element_preview["edit"]["members"]), 4)
        self.panel.size.setCurrentIndex(self.panel.size.findData(5.0)); self.apply_now()
        self.assertEqual({o["fastener"]["size"] for o in parts}, {5.0})
        self.assertAlmostEqual(nut["position"][2], -21.0, 4)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 30.0, 4)
        self.resize(bottom, -10, 0); self.window._mark_dirty()              # the gap is closed
        self.window._edit_element(screw); self.apply_now()
        self.assertAlmostEqual(nut["position"][2], -11.0, 4)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 20.0, 4)
        self.resize(bottom, -15, -5)                                          # the nut inside it, then a gap
        self.window._edit_element(screw); self.apply_now()
        other = self.add_block("Other", (60, 40, 20), 50, 5.5)
        self.window._edit_element(screw); self.click_hole(other); self.apply_now()
        self.assertGreater(screw["position"][2], 69.0)
        self.assertEqual({o["fastener"]["host"] for o in parts if o["position"][2] > 45.0}, {"Other"})

    def stack(self):
        """three plates from 10 down to -20 on one joint with washers"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        middle = self.add_block("Middle", (60, 40, 10), -10, 6.6)
        bottom = self.add_block("Bottom", (60, 40, 10), -20, 6.6)
        _body, parts = self.place(True, True, True, body=body)
        nut = next(o for o in parts if o["fastener"]["kind"] == "nut")
        self.assertAlmostEqual(nut["position"][2], -21.6, 4)
        return body, middle, bottom, parts[0], nut

    def assert_nut_side(self, screw, nut, low):
        self.assertAlmostEqual(nut["position"][2], low - 1.6, 4)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 10.0 - low, 4)

    def test_plate_behind_a_gap_changes(self):
        """the nut follows it, and does not jump to the plate at the head"""
        for low in (-19, -22):
            for hidden in (False, True):
                with self.subTest(low=low, hidden=hidden):
                    self.put([])
                    _body, middle, bottom, screw, nut = self.stack()
                    if hidden:                               # it is still there, but not counted as a gap
                        middle["visible"] = False
                    else:
                        self.objects.remove(middle)
                    self.resize(bottom, low, -10); self.window._mark_dirty()
                    self.window._edit_element(screw); self.apply_now()
                    self.assert_nut_side(screw, nut, low)
                    state = self.window._project_state()
                    self.window._edit_element(nut); self.apply_now()
                    self.assertEqual(self.window._project_state(), state)

    def test_hidden_plate_at_the_nut_changes(self):
        _body, _middle, bottom, screw, nut = self.stack()
        bottom["visible"] = False
        self.resize(bottom, -18, -10); self.window._mark_dirty()
        self.window._edit_element(screw); self.apply_now()
        self.assert_nut_side(screw, nut, -18)

    def test_plate_moved_while_the_panel_is_open(self):
        """with a gap: the nut stays on its plate, wherever that is"""
        for name, low in (("Plate", -20), ("Bottom", -25)):
            with self.subTest(name):
                self.put([])
                body, middle, bottom, screw, nut = self.stack()
                self.objects.remove(middle); self.window._mark_dirty()
                self.window._edit_element(screw)
                moved = body if name == "Plate" else bottom
                self.resize(moved, *((5, 15) if name == "Plate" else (-25, -15)))
                self.window._mark_dirty(); self.apply_now()
                self.assertAlmostEqual(nut["position"][2], low - 1.6, 4)
                self.assertAlmostEqual(screw["position"][2], (15 if name == "Plate" else 10) + 1.6, 4)

    def move(self, body, z=None, turn=None):
        """with the fields of the properties, as the user does"""
        self.window._select_entry(body); self.window._update_info()
        if turn is not None:
            self.window.import_rotation[0].setValue(turn)
        if z is not None:
            self.window.import_position[2].setValue(z)

    def test_stack_moved_while_the_panel_is_open(self):
        """a hidden plate or a gap in it: the nut goes along with the plate it is on"""
        for hidden in ("Middle", "Bottom", None):
            for z, turn in ((-25.0, None), (None, 180.0)):
                with self.subTest(hidden=hidden, z=z, turn=turn):
                    self.put([])
                    body, middle, bottom, screw, nut = self.stack()
                    plates = [body, middle, bottom]
                    if hidden is None:
                        self.objects.remove(middle); plates.remove(middle)
                    else:
                        next(o for o in plates if o["name"] == hidden)["visible"] = False
                    self.window._mark_dirty(); self.window._edit_element(screw)
                    for plate in plates:
                        self.move(plate, z, turn)
                    self.apply_now()
                    ends = [f(np.asarray(o["solid"][0])[:, 2]) for o, f in
                            ((body, max if turn is None else min), (bottom, min if turn is None else max))]
                    side = 1.0 if turn is None else -1.0
                    self.assertAlmostEqual(screw["position"][2], ends[0] + 1.6 * side, 3)
                    self.assertAlmostEqual(nut["position"][2], ends[1] - 1.6 * side, 3)
                    self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 30.0, 3)

    def test_plate_moved_away_does_not_turn_the_joint(self):
        body, _middle, _bottom, screw, nut = self.stack()
        self.window._edit_element(screw)
        self.move(body, 4.0); self.apply_now()
        self.assertAlmostEqual(screw["position"][2], 15.6, 3)
        self.assertAlmostEqual(nut["position"][2], -21.6, 3)

    def test_one_plate_turned_over(self):
        """the joint stays as it is, whichever plate has the hole that was clicked"""
        for clicked in range(3):
            with self.subTest(clicked):
                self.put([])
                plates = [self.add_block(name, (60, 40, 10), -5, 6.6) for name in ("Low", "Middle", "Top")]
                for index, plate in enumerate(plates):
                    self.move(plate, 10.0 * index)
                _body, parts = self.place(True, True, body=plates[clicked])
                before = self.places(parts)
                self.window._edit_element(parts[0]); self.move(plates[clicked], turn=180.0); self.apply_now()
                np.testing.assert_allclose([p for p, _turn in self.places(parts)], [p for p, _turn in before], atol=1e-6)

    def test_tube_made_higher(self):
        """the nut goes to its outer face, not into the tube"""
        m3 = fasteners.manifold3d

        def tube(low, high):
            solid = m3.Manifold.cube([40, 80, high - low]).translate([-20, -40, low])
            solid -= m3.Manifold.cube([34, 90, high - low - 6]).translate([-17, -45, low + 3])
            solid -= m3.Manifold.cylinder(high - low + 2, 3.3, 3.3, 48).translate([0, 0, low - 1])
            mesh = solid.to_mesh()
            V = np.asarray(mesh.vert_properties, float)[:, :3].tolist()
            T = [tuple(int(i) for i in t) for t in np.asarray(mesh.tri_verts)]
            return dict(solid=(V, T), triangles=T, mesh_vertices=V, faces=fasteners.sim.segment_faces(V, T))
        for washer in (False, True):
            with self.subTest(washer=washer):
                self.put([])
                body = self.add_block("Plate", (60, 40, 8), 40, 6.6)
                part = self.add_block("Tube", (40, 80, 40), 0, 6.6)
                part.update(tube(0, 40)); self.keep_faces(part); self.window._cache_normals(part)
                _body, parts = self.place(washer, True, True, body=body)
                nut = next(o for o in parts if o["fastener"]["kind"] == "nut")
                self.assertAlmostEqual(nut["position"][2], -1.6 * washer, 4)
                part.update(tube(-5, 40)); self.keep_faces(part); self.window._cache_normals(part)
                self.window._mark_dirty()
                self.window._edit_element(parts[0]); self.apply_now()
                self.assertAlmostEqual(nut["position"][2], -5.0 - 1.6 * washer, 4)

    def test_nut_on_a_narrow_sleeve(self):
        """narrower than the washer: it still carries the nut"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        sleeve = self.add_block("Sleeve", (8, 8, 10), -10, 6.6)
        _body, parts = self.place(True, True, True, body=body)
        screw, nut = parts[0], next(o for o in parts if o["fastener"]["kind"] == "nut")
        self.assertAlmostEqual(nut["position"][2], -11.6, 4)
        new = fasteners.block("Sleeve", (8, 8, 8), -8, 6.6)
        sleeve.update({key: new[key] for key in ("solid", "faces")}); self.window._cache_normals(sleeve)
        self.window._mark_dirty()
        self.window._edit_element(screw); self.apply_now()
        self.assert_nut_side(screw, nut, -8)

    def test_material_under_the_head_of_a_hidden_plate(self):
        """turned round, the head is on the hidden plate: the joint check takes its material"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        below = self.add_block("Below", (60, 40, 10), -10, 6.6)
        body["material"], below["material"] = "Steel", "ABS"
        _body, parts = self.place(False, True, True, body=body)
        below["visible"] = False
        self.window._mark_dirty()
        self.window._edit_element(parts[0]); self.panel.flip.click(); self.apply_now()
        self.assertAlmostEqual(parts[0]["position"][2], -10.0, 4)
        self.assertEqual(parts[0]["fastener"]["joint"]["clamped_material"], "ABS")

    def test_much_smaller_size_and_back(self):
        """the hole is then wider than the nut, and the joint is still one"""
        body, parts = self.place(False, True)
        for size in (3.0, 6.0):
            self.window._edit_element(parts[0])
            self.assertEqual(len(self.window._element_preview["edit"]["members"]), 2)
            self.panel.size.setCurrentIndex(self.panel.size.findData(size)); self.apply_now()
            self.assertEqual({o["fastener"]["size"] for o in parts}, {size})

    def test_joint_with_a_gap_to_another_hole(self):
        """all its parts move there, without the gap; back in its own hole it is as before"""
        body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
        middle = self.add_block("Middle", (60, 40, 10), -10, 6.6)
        self.add_block("Bottom", (60, 40, 10), -20, 6.6)
        _body, parts = self.place(True, True, True, body=body)
        self.objects.remove(middle)
        other = self.add_block("Other", (60, 40, 20), 50, 6.6)
        self.window._mark_dirty()
        state = self.window._project_state()
        self.window._edit_element(parts[0]); self.click_hole(other); self.update()
        self.click_hole(body); self.apply_now()
        self.assertEqual(self.window._project_state(), state)
        self.window._edit_element(parts[0]); self.click_hole(other); self.apply_now()
        np.testing.assert_allclose(sorted(o["position"][2] for o in parts), [48.4, 50.0, 70.0, 71.6], atol=1e-4)
        self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], 20.0, 4)

    def test_plate_added_under_the_nut(self):
        body, (screw, washer, nut, far) = self.sorted_place()
        self.add_block("Below", (60, 40, 5), -5, 6.6)
        self.window._mark_dirty()
        self.window._edit_element(screw); self.apply_now()
        self.assertAlmostEqual(far["position"][2], -5.0)
        self.assertAlmostEqual(nut["position"][2], -6.6, 4)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 15.0)

    def test_two_joints_on_one_axis(self):
        """each screw keeps its own nut when its plate gets thicker or thinner"""
        for low in (-4, 2):
            with self.subTest(low):
                self.put([])
                other = self.add_block("Other", (60, 40, 10), 100, 6.6)
                _other, theirs = self.place(True, True, body=other)
                body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
                before = {id(o) for o in self.objects}
                self.place(True, True, body=body)
                own = [o for o in self.objects if "fastener" in o and id(o) not in before]
                self.resize(body, low, 10)
                self.window._mark_dirty()
                places = self.places(theirs)
                self.window._edit_element(own[0])
                found = self.window._element_preview["edit"]["members"].values()
                self.assertEqual({id(o) for o in found}, {id(o) for o in own})
                self.panel.grade.setCurrentIndex(self.panel.grade.findData("12.9")); self.apply_now()
                self.assertEqual(self.places(theirs), places)
                self.assertAlmostEqual(own[0]["fastener"]["joint"]["clamped"], 10.0 - low)
                self.assertAlmostEqual(min(o["position"][2] for o in own), low - 1.6, 4)

    def test_nut_that_still_rests_on_a_plate(self):
        """a plate between gets thinner or is deleted, or the nut was put on a plate further away: the
        nut is right where it is, and so are the settings"""
        for case in ("thinner", "deleted", "by hand"):
            for washer in (False, True):
                with self.subTest(case=case, washer=washer):
                    self.put([])
                    body = self.add_block("Plate", (60, 40, 10), 0, 6.6)
                    if case != "by hand":
                        middle = self.add_block("Middle", (60, 40, 10), -10, 6.6)
                        self.add_block("Bottom", (60, 40, 10), -20, 6.6)
                    _body, parts = self.place(washer, True, case != "by hand", body=body)
                    screw = parts[0]
                    self.assertGreater(screw["position"][2], 9.9)
                    joint = screw["fastener"]["joint"]
                    if case == "thinner":
                        self.resize(middle, -9, 0)
                    elif case == "deleted":
                        self.objects.remove(middle)
                    else:
                        self.add_block("Bottom", (60, 40, 10), -20, 6.6)
                        for part in parts:
                            if part["position"][2] < 5.0:
                                part["position"][2] -= 20.0
                        joint["clamped"] = 30.0
                    self.assertAlmostEqual(joint["clamped"], 30.0)
                    for old in (False, True):
                        if old:
                            screw["fastener"].pop("placed", None)
                        self.window._mark_dirty()
                        state, places = self.window._project_state(), self.places(parts)
                        for part in parts:
                            self.window._edit_element(part); self.apply_now()
                            self.assertEqual(self.window._project_state(), state)
                        self.window._edit_element(screw)
                        self.panel.grade.setCurrentIndex(self.panel.grade.findData("10.9" if old else "12.9"))
                        self.apply_now()
                        np.testing.assert_allclose([p[0] for p in self.places(parts)], [p[0] for p in places], atol=1e-9)
                        after = screw["fastener"]["joint"]
                        self.assertEqual((after["thread"], round(after["clamped"], 4)), ("nut", 30.0))

    def test_deleted_nut_keeps_settings(self):
        body, (screw, _washer, nut, far) = self.sorted_place()
        screw["fastener"]["joint"]["clamped_material"] = "Steel"
        self.put([o for o in self.objects if o is not nut and o is not far])
        self.window._edit_element(screw)
        self.panel.grade.setCurrentIndex(self.panel.grade.findData("12.9")); self.apply_now()
        self.assertEqual(screw["fastener"]["joint"]["clamped_material"], "Steel")

    def test_damaged_record(self):
        """a file in which what the placement gave is damaged: as if it was not there"""
        self.sorted_place()
        for damaged in ({}, {"clamped": 3.0}, {"clamped": "x", "thread": 5}, [], None,
                        {"thread": [1], "clamped_material": {}}):
            data = json.loads(json.dumps(self.window._project_data()))
            text = json.dumps(data)
            objects = self.window._objects_from_data(data)
            good = next(o["fastener"]["placed"] for o in objects if o.get("fastener", {}).get("placed"))
            text = text.replace(json.dumps(good), json.dumps(damaged))
            self.assertNotEqual(text, json.dumps(data))
            objects = self.window._objects_from_data(json.loads(text))
            self.assertFalse(any((o.get("fastener") or {}).get("placed") for o in objects))

    def test_moved_to_another_hole(self):
        """with its own size, length, side and parts; another face of its hole changes nothing"""
        body, parts = self.place(False, True, True)
        self.window._edit_element(parts[0])
        self.panel.size.setCurrentIndex(self.panel.size.findData(5.0)); self.panel.length.setValue(40.0)
        self.apply_now()
        axis = cad.fastener_frame(parts[0])[1]
        other = self.add_block("Other", (60, 40, 20), 50, 6.6)
        self.window._edit_element(parts[0]); self.click_hole(other); self.apply_now()
        self.assertEqual((parts[0]["fastener"]["size"], parts[0]["fastener"]["length"]), (5.0, 40.0))
        np.testing.assert_allclose(cad.fastener_frame(parts[0])[1], axis, atol=1e-9)
        self.assertEqual({o["fastener"]["host"] for o in parts}, {"Other"})
        self.assertAlmostEqual(parts[0]["position"][2], 50.0)
        self.assertEqual(len([o for o in self.objects if "fastener" in o]), 2)
        self.window._edit_element(parts[0])
        self.panel.nut.click(); self.apply_now()
        self.window._edit_element(parts[0]); self.click_hole(body); self.apply_now()
        self.assertEqual(len([o for o in self.objects if "fastener" in o]), 1)

    def test_moved_there_and_back(self):
        """back in its own hole before Apply: what was set by hand stays"""
        body, (screw, *_rest) = self.sorted_place()
        other = self.add_block("Other", (60, 40, 20), 50, 6.6)
        screw["fastener"]["joint"].update(clamped=7.0, clamped_material="Steel")
        self.window._mark_dirty()
        self.window._edit_element(screw)
        self.click_hole(other); self.update(); self.click_hole(body)
        self.panel.grade.setCurrentIndex(self.panel.grade.findData("10.9")); self.apply_now()
        joint = screw["fastener"]["joint"]
        self.assertEqual((joint["clamped"], joint["clamped_material"], joint["host"]), (7.0, "Steel", "Plate"))

    def test_loose_nut_elsewhere(self):
        """a nut in another plate on the same axis, and one pulled off by hand, stay where they are"""
        body, (screw, washer, nut, far) = self.sorted_place()
        for host in ("Plate", "Other"):
            for part, z in ((far, -20.0), (nut, -30.0)):
                part["position"] = [0.0, 0.0, z]; part["fastener"]["host"] = host
            self.window._mark_dirty()
            for part in (screw, nut, far):
                state = self.window._project_state()
                self.window._edit_element(part); self.update()
                members = self.window._element_preview["edit"]["members"].values()
                self.assertFalse(any(o is nut or o is far for o in members) and any(o is screw for o in members))
                self.apply_now()
                self.assertEqual(self.window._project_state(), state)

    def test_thread_set_by_hand(self):
        body, (screw, *_rest) = self.sorted_place()
        screw["fastener"]["joint"].update(thread="insert", engagement=8.0, clamped_material="Steel")
        self.put(self.window._objects_from_data(json.loads(json.dumps(self.window._project_data()))))
        screw = next(o for o in self.objects if o.get("fastener", {}).get("kind") == "cap")
        self.window._edit_element(screw)
        self.panel.grade.setCurrentIndex(self.panel.grade.findData("10.9")); self.apply_now()
        joint = screw["fastener"]["joint"]
        self.assertEqual((joint["thread"], joint["engagement"], joint["clamped_material"]), ("insert", 8.0, "Steel"))

    def test_joint_check_closed_with_ok(self):
        """its rounded values are not taken for ones set by hand"""
        self.add_block("Lid", (60, 40, 3.175), 10, 6.6)
        body, parts = self.place(False, False, body=self.add_block("Plate", (60, 40, 10), 0, 5.0))
        screw, joint = parts[0], parts[0]["fastener"]["joint"]
        joint.update(clamped=round(joint["clamped"], 2), engagement=round(joint["engagement"], 2))
        before = joint["engagement"]
        self.window._mark_dirty()
        self.window._edit_element(screw)
        self.panel.length.setValue(screw["fastener"]["length"] - 4.0); self.apply_now()
        self.assertNotAlmostEqual(screw["fastener"]["joint"]["engagement"], before, 2)
        self.assertAlmostEqual(screw["fastener"]["joint"]["clamped"], 3.175, 4)

    def test_to_countersunk(self):
        body, parts = self.place(True, True)
        self.window._edit_element(parts[0])
        self.panel.kind.setCurrentIndex(self.panel.kind.findData("countersunk")); self.apply_now()
        self.assertAlmostEqual(parts[0]["position"][2], 10.0)
        self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], 10.0)
        self.assertEqual(len([o for o in self.objects if "fastener" in o]), 2)

    def test_own_turn_stays(self):
        body, parts = self.place()
        parts[0]["rotation"] = [0.0, 0.0, 15.0]
        self.window._mark_dirty()
        self.window._edit_element(parts[0]); self.panel.length.setValue(50.0); self.apply_now()
        np.testing.assert_allclose(parts[0]["rotation"], [0.0, 0.0, 15.0])

    def test_chamfered_hole(self):
        """an unchanged joint stays as it is; one of an older version, at the bottom of the
        chamfers, is found and lifted to the surface"""
        for old in (False, True):
            for washer in (False, True):
                for flip in (False, True):
                    with self.subTest(old=old, washer=washer, flip=flip):
                        self.put([])
                        body = self.add_block("Plate", (60, 40, 10), 0, 6.6, chamfer=1.0)
                        deep = mock.patch.object(cad, "fastener_seat", side_effect=lambda fit, _bearing, far=False:
                                                 fit["behind"] if far else fit["clamped"])
                        if old:
                            deep.start()
                        try:
                            _body, parts = self.place(washer, True, flip, body=body)
                        finally:
                            if old:
                                deep.stop()
                        if old:
                            parts[0]["fastener"].pop("placed")
                            self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], 8.0, 4)
                        state = self.window._project_state()
                        self.window._edit_element(parts[-1])
                        self.assertEqual(len(self.window._element_preview["edit"]["members"]), 2 + 2 * washer)
                        self.apply_now()
                        if not old:
                            self.assertEqual(self.window._project_state(), state)
                        self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], 10.0, 4)
                        height = 1.6 * washer
                        ends = sorted(p["position"][2] for p in parts if p["fastener"]["kind"] != "washer")
                        np.testing.assert_allclose(ends, [-height, 10.0 + height], atol=1e-4)

    def older_joint(self, plates, host, washer=False):
        """as versions before made it: [the parts], without "placed\""""
        fit = cad.fastener_fit
        with mock.patch.object(cad, "fastener_fit", side_effect=lambda *args: fit(*args[:4], older=True)):
            _body, parts = self.place(washer, True, body=next(o for o in plates if o["name"] == host))
        parts[0]["fastener"].pop("placed")
        return parts

    def test_older_joint_of_several_plates(self):
        """found again although plates were missed or chamfers left out, and put right: also the
        thickness, a length that was the suggested one and the name"""
        def two(chamfer):
            return [("Bottom", 0, 10, chamfer), ("Top", 10, 20, chamfer)]
        three = [("C", 16, 20, 0.0), ("B", 10, 16, 0.0), ("A", 0, 10, 0.0)]
        for sizes, host, wrong in ((two(0.5), "Bottom", 19.5), (two(0.5), "Top", 19.5), (two(1.0), "Bottom", 8.0),
                                   (two(1.0), "Top", 8.0), (three, "A", 16.0)):
            for washer in (False, True):
                with self.subTest(plates=len(sizes), host=host, wrong=wrong, washer=washer):
                    self.put([])
                    plates = [self.add_block(name, (60, 40, high - low), low, 6.6, chamfer=chamfer)
                              for name, low, high, chamfer in sizes]
                    parts = self.older_joint(plates, host, washer)
                    self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], wrong, 4)
                    self.window._edit_element(parts[0])
                    self.assertEqual(len(self.window._element_preview["edit"]["members"]), 2 + 2 * washer)
                    self.apply_now()
                    self.assertAlmostEqual(parts[0]["fastener"]["joint"]["clamped"], 20.0, 4)
                    ends = sorted(p["position"][2] for p in parts if p["fastener"]["kind"] != "washer")
                    np.testing.assert_allclose(ends, [-1.6 * washer, 20.0 + 1.6 * washer], atol=1e-4)
                    length = 35.0 if washer else 30.0
                    self.assertEqual(parts[0]["fastener"]["length"], length)
                    self.assertEqual(parts[0]["name"], f"Socket head cap M6×{length:g}")
                    state = self.window._project_state()
                    self.window._edit_element(parts[0]); self.apply_now()
                    self.assertEqual(self.window._project_state(), state)

    def test_length_follows_a_larger_size(self):
        """also when the length before is shorter than the new head"""
        self.open("fastener"); self.click_hole(self.add_block("Plate", (60, 40, 10), 0, 13.5))
        panel = self.panel
        panel.size.setCurrentIndex(panel.size.findData(3.0))
        panel.length.blockSignals(True); panel.length.setValue(3.0); panel.length.blockSignals(False)
        panel.kind.setCurrentIndex(panel.kind.findData("countersunk"))
        for size in (3.0, 6.0, 12.0):
            panel.size.setCurrentIndex(panel.size.findData(size)); self.update()
            self.assertGreater(panel.length.value(), size)
            self.assertTrue(self.window.btn_element_ok.isEnabled(), panel.message.text())
        self.window._cancel_element()

    def test_shank_of_an_older_screw(self):
        """with a shank like a funnel gets the right shape, one that was cut stays"""
        body = self.add_block("Plate", (60, 40, 20), 0, 6.6)
        _body, parts = self.place(False, True, body=body)
        screw = parts[0]
        self.assertEqual(screw["fastener"]["length"], 30.0)
        right = screw["solid"]
        V, T = np.asarray(right[0], float), np.asarray(right[1])
        mesh = manifold3d.Manifold(manifold3d.Mesh64(V, T.astype(np.uint64)))
        funnel = manifold3d.Manifold.cylinder(6.0, 3.0, 5.0, 48).translate([0, 0, 14.0])     # (the head sits on 20)
        cut = mesh.trim_by_plane([0.0, 1.0, 0.0], 0.0)
        for shape, repaired in ((mesh + funnel, True), (cut, False)):
            with self.subTest(repaired=repaired):
                made = shape.to_mesh64()
                points = np.asarray(made.vert_properties)[:, :3].tolist()
                triangles = [tuple(int(i) for i in t) for t in made.tri_verts]
                own = (np.asarray(points) - screw["position"]).tolist()
                screw.update(solid=(points, triangles), triangles=triangles, mesh_vertices=own)
                volume = cad.mesh_volume(points, triangles)
                self.window._edit_element(screw); self.apply_now()
                self.assertAlmostEqual(cad.mesh_volume(*screw["solid"][:2]),
                                       cad.mesh_volume(*right[:2]) if repaired else volume, 3)

    def test_length_by_hand_of_an_older_joint(self):
        """stays, with a note when the screw does not reach through the nut"""
        plates = [self.add_block("Bottom", (60, 40, 10), 0, 6.6, chamfer=1.0),
                  self.add_block("Top", (60, 40, 10), 10, 6.6, chamfer=1.0)]
        parts = self.older_joint(plates, "Top")
        self.window._edit_element(parts[0]); self.panel.length.setValue(12.0); self.update()
        self.assertIn("too short for the nut", self.panel.message.text())
        self.window._cancel_element()
        parts[0]["fastener"]["length"] = 12.0
        self.window._edit_element(parts[0]); self.update()
        self.assertEqual(self.panel.length.value(), 12.0)
        self.window._cancel_element()

    def test_chamfered_plate_changes(self):
        """the nut follows its new face; its chamfer is not taken for the end of the plate"""
        for low in (-14, -26):
            with self.subTest(low=low):
                self.put([])
                body = self.add_block("Plate", (60, 40, 10), 0, 6.6, chamfer=1.0)
                bottom = self.add_block("Bottom", (60, 40, 20), -20, 6.6, chamfer=1.0)
                _body, parts = self.place(True, True, True, body=body)
                nut = next(o for o in parts if o["fastener"]["kind"] == "nut")
                self.assert_nut_side(parts[0], nut, -20)
                other = fasteners.block("Bottom", (60, 40, -low), low, 6.6, chamfer=1.0)
                V, T = other["solid"]
                bottom.update(solid=(V, T), triangles=T, mesh_vertices=V, faces=other["faces"])
                self.keep_faces(bottom); self.window._mark_dirty()
                self.window._edit_element(parts[0]); self.apply_now()
                self.assert_nut_side(parts[0], nut, low)


class BearingWindow(unittest.TestCase):
    def test_seat_of_a_drawing(self):
        """the Technical Drawing still asks for a seat in a window"""
        dialog = cad.BearingDialog(None, "Bearing seat", diameter=25.0, button_text="Apply")
        self.assertIn(25.0, (dialog.bearing()["d"], dialog.bearing()["D"]))
        self.assertIn("Shaft seat", dialog.panel.info.text())
        dialog.panel.kind.setCurrentIndex(dialog.panel.kind.findData("plain"))
        self.assertEqual(dialog.bearing()["type"], "plain")
        self.assertFalse(dialog.panel.load.isEnabled())
        self.assertIn(dialog.bearing()["name"], dialog.panel.info.text())

    def test_window_grows_with_the_text(self):
        dialog = cad.BearingDialog(None, "Bearing seat", diameter=25.0, button_text="Apply")
        dialog.show()
        APP.processEvents()
        height, info = dialog.height(), dialog.panel.info
        with mock.patch.object(dialog.panel, "results", return_value=(["a longer text "] * 40, [])):
            dialog.panel.kind.setCurrentIndex(1)
            for _ in range(3):
                APP.processEvents()
        self.assertGreater(dialog.height(), height)
        self.assertGreaterEqual(info.height(), info.heightForWidth(info.width()))
        dialog.close()


if __name__ == "__main__":
    unittest.main()
