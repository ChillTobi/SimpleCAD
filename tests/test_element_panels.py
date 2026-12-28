"""The Machine element panel: bearing, spring, electromagnet, fan, turbine, wing and fastener are set
up in a panel at the right with a preview in the 3-D view.

Run from the repository folder:   python -m unittest tests.test_element_panels
"""
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

    def add_block(self, *args, **kwargs):
        body = fasteners.block(*args, **kwargs)
        self.window._cache_normals(body)
        self.objects.append(body)
        self.window._rebuild_tree()
        self.window._mark_dirty()
        return body

    def click_hole(self, body):
        face = next(i for i, f in enumerate(body["faces"]) if not f.get("planar"))
        self.window._select_face(body, face)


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
