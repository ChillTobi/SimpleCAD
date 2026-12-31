"""Regression tests of the CAM add-on's place in the main window: the "CAM" entries of the project
(create, save, load, undo, rename, delete), the questions about unsaved changes, projects opened
without the add-on, and the build script.

Run from the repository folder:   python -m unittest tests.test_cam_project -v
(or:  python tests/test_cam_project.py).  Takes less than a minute.

The tests drive the real MainWindow offscreen with the real add-on; what is tested here is
SimpleCAD's side of the interface.
"""
import gc
import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import types
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
try:
    import qt_modern_style  # noqa: F401  (styling only)
except ImportError:
    stub = types.ModuleType("qt_modern_style")
    stub.__version__ = "not installed"
    stub.get_stylesheet = lambda *args, **kwargs: ""
    stub.get_package_dir = lambda: "."
    sys.modules["qt_modern_style"] = stub

import SimpleCAD as cad  # noqa: E402
from PyQt5 import sip  # noqa: E402
from PyQt5.QtCore import QEvent, QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

SAVE, DISCARD, CANCEL = QMessageBox.Save, QMessageBox.Discard, QMessageBox.Cancel


def project_data(extra=()):
    """A plate of 40 x 30 x 8 mm: sketch "outline" and the extrusion "plate" made from it."""
    sketch = cad.Sketch("XY", "outline")
    corners = [cad.Vertex(x, y) for x, y in ((0, 0), (40, 0), (40, 30), (0, 30))]
    sketch.vertices += corners
    sketch.segments += [cad.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
    return {"format": cad.PROJECT_FORMAT, "version": 1, "objects": [
        {"type": "sketch", "name": "outline", "visible": True, "parent": None, "face": None,
         "sketch": cad.sketch_to_dict(sketch)},
        {"type": "extrusion", "name": "plate", "visible": True, "parent": 0, "height": 8.0},
        *extra]}


def plain(data):
    """As it reads from a file."""
    return json.loads(json.dumps(data, default=cad._json_default))


class Questions:
    """Answers the message boxes one after the other and keeps what was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, _parent, title, *_args, **_kwargs):
        self.asked.append(title)
        if not self.answers:
            raise AssertionError(f"unexpected question: {title}")
        return self.answers.pop(0)


class CamProjectCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.addon = cad.load_addon("simplecad_cam")
        if cls.addon is None:
            raise AssertionError("simplecad_cam.py is there but cannot be loaded: see simplecad_error.txt")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "project.obj")
        self.window = self.new_window()
        self.write(project_data())
        self.window._load_project(self.path)

    def new_window(self):
        window = cad.MainWindow()
        window._settings_path = os.path.join(os.path.dirname(self.path), ".settings")   # not the user's
        self.addCleanup(self.discard, window)
        return window

    def discard(self, window):
        window._drop_cam_job()
        window._dirty = False
        window.close()
        self.app.processEvents()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)     # (closed CAM windows; the main loop does it in the program)

    def write(self, data):
        with open(self.path, "w", encoding="utf-8") as file:
            json.dump(data, file, default=cad._json_default)

    def saved(self):
        """The CAM entries in the project file."""
        with open(self.path, encoding="utf-8") as file:
            return [item for item in json.load(file)["objects"] if item["type"] == "cam"]

    def answers(self, *answers):
        questions = Questions(*answers)
        patcher = mock.patch.object(QMessageBox, "question", questions)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: self.assertEqual(questions.answers, [], "a question was not asked"))
        return questions

    def entries(self):
        return [entry for entry in self.window.state["objects"] if entry["type"] == "cam"]

    def named(self, name):
        return next(entry for entry in self.window.state["objects"] if entry["name"] == name)

    def new_job(self, clearance=11.0):
        """A saved job of the plate in the open CAM window, with a pocket in the sketch "outline"."""
        self.window._cam_entry = None
        self.addon.open_window(self.window)
        dialog = self.window._cam_dialog
        dialog.load_job(self.addon.job_new(), "")
        objects = self.window.state["objects"]
        cad.assembly_add_project_component(dialog.job, cad.assembly_find_source("plate", objects), objects)
        dialog.job["sketches"].append({"name": "outline", "frame": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                       "loops": [], "points": [], "signature": "x"})
        dialog.job["operations"].append(
            {"uid": "a1", "kind": "pocket", "name": "Pocket 1", "enabled": False, "tool": None,
             "geometry": [{"kind": "sketch", "name": "outline", "loop": None}, {"kind": "outline"}]})
        dialog.job["setup"]["clearance"] = clearance
        self.assertTrue(dialog._save())
        return dialog

    def clearance(self, data):
        return self.addon.job_from_data(data)["setup"]["clearance"]


class Entries(CamProjectCase):
    def test_toolbar_menus_and_about(self):
        window = self.window
        self.assertFalse(window.act_cam.icon().isNull())
        self.assertEqual(window.act_cam.text(), "CAM")
        for menu in ("&File", "&Edit"):
            top = next(item for item in window._menu_bar.findChildren(QMenu) if item.title() == menu)
            self.assertIn("&CAM", [action.text() for action in top.actions()])
        self.assertIn("(simplecad_cam)", window._addon_versions_html())
        # hidden while sketching, usable only when no tool is active
        self.assertTrue(window.act_cam.isVisible() and window.act_cam.isEnabled())
        window._edit_entry_obj(self.named("outline"))
        self.assertFalse(window.act_cam.isVisible())
        window._cancel_sketch()
        self.assertTrue(window.act_cam.isVisible() and window.act_cam.isEnabled())

    def test_a_job_gets_its_entry_and_opens_again(self):
        dialog = self.new_job(12.5)
        entry, = self.entries()
        self.assertEqual(entry["name"], "CAM 1")
        self.assertIsNone(entry["parent"])
        self.assertIsNotNone(entry["tree_item"])                    # has a row of its own
        self.assertEqual(entry["tree_item"].text(0), "\u2699 CAM 1")
        self.assertIsNone(entry["tree_item"].parent())
        self.assertTrue(self.window._dirty)
        self.window._select_entry(entry)
        self.assertEqual(self.window.p_type.text(), "CAM job")
        self.assertIn("1 part(s): plate · 1 operation(s)", self.window.p_extra.text())
        self.window._rebuild_tree()
        self.assertEqual(entry["tree_item"].text(0), "\u2699 CAM 1")
        self.assertTrue(dialog.close())                            # nothing unsaved: no question
        self.assertIsNone(self.window._cam_dialog)
        self.window._on_tree_double_click(entry["tree_item"], 0)
        self.assertEqual(self.window._cam_dialog.job["setup"]["clearance"], 12.5)
        self.assertIs(self.window._bound_cam_entry(), entry)
        self.assertTrue(self.window._cam_dialog.close())
        QApplication.processEvents()                               # (the closed window is really gone then)
        self.window._open_cam()                                    # the button shows the project's job
        self.assertEqual(self.window._cam_dialog.job["setup"]["clearance"], 12.5)
        self.assertEqual(len(self.entries()), 1)

    def test_names_count_up_and_uids_differ(self):
        self.new_job(); self.new_job(); self.new_job()
        self.window._rename_entry(self.entries()[1], "Lid")
        self.new_job()
        self.assertEqual([entry["name"] for entry in self.entries()], ["CAM 1", "Lid", "CAM 3", "CAM 2"])
        self.assertEqual(len({entry["uid"] for entry in self.entries()}), 4)

    def test_switching_jobs_asks_about_the_open_one(self):
        first = self.new_job(21.0)
        second = self.new_job(22.0)
        self.assertIs(first, second)                               # one window
        second.job["setup"]["clearance"] = 23.0
        asked = self.answers(CANCEL, SAVE)
        self.window._edit_entry_obj(self.entries()[0])
        self.assertEqual(second.job["setup"]["clearance"], 23.0)   # Cancel: nothing happened
        self.assertIs(self.window._bound_cam_entry(), self.entries()[1])
        self.window._edit_entry_obj(self.entries()[0])
        self.assertEqual(second.job["setup"]["clearance"], 21.0)
        self.assertEqual([self.clearance(entry["cam_data"]) for entry in self.entries()], [21.0, 23.0])
        self.assertIs(self.window._bound_cam_entry(), self.entries()[0])
        self.assertIn("CAM 1", second.windowTitle())
        self.assertEqual(len(asked.asked), 2)

    def test_delete_takes_the_window_along(self):
        dialog = self.new_job(31.0)
        dialog.job["setup"]["clearance"] = 99.0
        self.answers(QMessageBox.Yes)                              # only "Delete?", nothing to save
        self.window._delete_entry(self.entries()[0])
        self.assertEqual(self.entries(), [])
        self.assertIsNone(self.window._cam_dialog)
        self.window._open_cam()                                    # a new job, not the deleted one
        self.assertEqual(self.window._cam_dialog.job["components"], [])
        self.window._cam_dialog.close()
        self.window._undo()
        self.window._open_cam()
        self.assertEqual(self.window._cam_dialog.job["setup"]["clearance"], 31.0)

    def test_data_that_is_no_json_changes_nothing(self):
        self.new_job(5.0)
        entry, = self.entries()
        before = self.window._project_state()
        with self.assertRaises(TypeError):
            self.window._store_cam_in_entry(entry, {"setup": {1, 2}})
        with self.assertRaises(TypeError):
            self.window._create_cam_entry({"setup": {1, 2}})
        self.assertEqual(self.window._project_state(), before)


class SaveAndLoad(CamProjectCase):
    def test_round_trip(self):
        self.new_job(13.0)
        self.entries()[0]["visible"] = False
        self.assertTrue(self.window._save_to(self.path))
        item, = self.saved()
        self.assertEqual(set(item), {"type", "name", "visible", "parent", "uid", "cam"})
        self.assertIsNone(item["parent"])
        self.assertIs(item["visible"], False)
        # the part of the job is the plate: 40 x 30 x 8 mm, in millimetres
        points = [point for body in item["cam"]["components"][0]["bodies"] for point in body["vertices"]]
        self.assertEqual([round(max(axis) - min(axis), 6) for axis in zip(*points)], [40.0, 30.0, 8.0])
        self.window._drop_cam_job()
        self.window._load_project(self.path)
        self.assertFalse(self.window._dirty)
        entry, = self.entries()
        self.assertEqual((entry["name"], entry["uid"]), (item["name"], item["uid"]))
        self.window._open_cam()
        self.assertEqual(self.window._cam_dialog.job["setup"]["clearance"], 13.0)
        self.assertFalse(self.window._cam_dialog.has_unsaved_changes())
        self.assertFalse(self.window._dirty)                       # looking at a job changes nothing
        # saved again without a change: the same job
        self.window._save_to(self.path)
        self.assertEqual(self.saved()[0], item)

    def test_file_save_takes_in_unsaved_window_edits(self):
        dialog = self.new_job(14.0)
        self.window._save_to(self.path)
        dialog.job["setup"]["clearance"] = 15.0
        self.answers()                                             # no question
        self.assertTrue(self.window._file_save())
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 15.0)
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertFalse(self.window._dirty)

    def test_file_save_stores_a_job_without_an_entry(self):
        self.window._open_cam()
        self.window._cam_dialog.job["setup"]["clearance"] = 16.0
        self.window._file_save()
        self.assertEqual([self.clearance(item["cam"]) for item in self.saved()], [16.0])

    def test_file_save_while_the_window_calculates(self):
        dialog = self.new_job(17.5)
        dialog.job["setup"]["clearance"] = 18.5
        with mock.patch.object(dialog, "_worker", object()):                  # (it works on a snapshot)
            self.assertTrue(self.window._save_to(self.path))
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 18.5)
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertEqual(len(self.entries()), 1)

    def test_a_failing_window_does_not_stop_the_save(self):
        dialog = self.new_job(17.0)
        dialog.job["setup"]["clearance"] = 18.0
        with mock.patch.object(dialog, "_save", side_effect=RuntimeError("no")), \
                mock.patch.object(QMessageBox, "warning") as warning, mock.patch.object(cad, "_trace"):
            self.assertTrue(self.window._save_to(self.path))
        warning.assert_called_once()
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 17.0)
        self.assertTrue(dialog.has_unsaved_changes())              # still asked for at the end

    def test_without_the_addon_the_job_survives(self):
        cam = {"version": 1, "future": {"b": [1, 2.5, None], "a": "ü"}, "components": [], "operations": [{}]}
        item = {"type": "cam", "name": "CAM 7", "visible": False, "parent": None, "uid": "abc123", "cam": cam}
        self.write(project_data([item]))
        addon = cad._ADDONS["simplecad_cam"]
        cad._ADDONS["simplecad_cam"] = None
        self.addCleanup(cad._ADDONS.__setitem__, "simplecad_cam", addon)
        window = self.window = self.new_window()
        self.assertIsNone(window.act_cam)
        window._load_project(self.path)
        self.assertEqual(self.entries()[0]["tree_item"].text(0), "\u2699 CAM 7")
        window._select_entry(self.entries()[0])
        with mock.patch.object(QMessageBox, "information") as information:
            window._on_tree_double_click(self.entries()[0]["tree_item"], 0)
        information.assert_called_once()
        window._open_cam()                                         # (does nothing)
        window._rename_entry(self.named("plate"), "base")
        window._undo(); window._redo()
        self.assertEqual(self.named("base")["type"], "extrusion")
        window._save_to(self.path)
        self.assertEqual(self.saved(), [item])
        # and New / closing work without it
        window._file_new()
        self.assertEqual(window.state["objects"], [])

    def test_a_damaged_job_does_not_keep_the_project_from_opening(self):
        for damaged in (5, "text", [1], {"components": 3, "operations": ["x"], "setup": None}, None):
            with self.subTest(cam=damaged):
                self.write(project_data([{"type": "cam", "name": "CAM 1", "parent": None, "cam": damaged}]))
                self.window._load_project(self.path)
                self.assertEqual(len(self.window.state["objects"]), 3)
                self.window._select_entry(self.entries()[0])
                with mock.patch.object(QMessageBox, "critical"):
                    self.window._open_cam_entry(self.entries()[0])
                self.window._drop_cam_job()
                self.window._rename_entry(self.named("plate"), "base")
                self.window._rename_entry(self.named("outline"), "shape")
                self.window._save_to(self.path)
                self.assertEqual(self.saved()[0]["cam"], damaged)
                self.assertTrue(self.saved()[0]["uid"])

    def test_a_closed_window_stays_until_qt_deletes_it(self):
        """Python must not collect it before: Qt may still be handing events to its widgets."""
        self.window._open_cam()
        view, before = self.window._cam_dialog.view, len(cad._KEPT_WINDOWS)
        self.window._drop_cam_job()
        gc.collect()
        self.assertFalse(sip.isdeleted(view))
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        self.assertTrue(sip.isdeleted(view))
        self.assertEqual(len(cad._KEPT_WINDOWS), before - 1)

    def test_two_entries_with_one_uid_are_told_apart(self):
        item = {"type": "cam", "name": "CAM 1", "parent": None, "uid": "same", "cam": None}
        self.write(project_data([item, dict(item, name="CAM 2")]))
        self.window._load_project(self.path)
        first, second = self.entries()
        self.assertEqual(first["uid"], "same")
        self.assertNotEqual(second["uid"], "same")

    def test_the_text_of_a_job_is_made_once(self):
        self.new_job()
        entry, = self.entries()
        self.window._project_state()
        whole = json.dumps(self.window._project_data(), sort_keys=True, default=cad._json_default)
        with mock.patch.object(cad.json, "dumps", wraps=json.dumps) as dumps:
            state = self.window._project_state()
        self.assertFalse(any(call.args[0] is entry["cam_data"] for call in dumps.call_args_list))
        self.assertEqual(state, whole)                             # and is what a full dump gives


class Undo(CamProjectCase):
    def test_a_renamed_entry_stays_bound(self):
        dialog = self.new_job(41.0)
        self.window._rename_entry(self.entries()[0], "Lid")
        self.assertIn("Lid", dialog.windowTitle())
        self.window._undo()
        self.assertIs(self.window._bound_cam_entry(), self.entries()[0])
        self.assertIn("CAM 1", dialog.windowTitle())
        dialog.job["setup"]["clearance"] = 42.0
        dialog._save()
        self.assertEqual([entry["name"] for entry in self.entries()], ["CAM 1"])       # no second one
        self.assertEqual(self.clearance(self.entries()[0]["cam_data"]), 42.0)

    def test_window_without_changes_follows_undo_and_redo(self):
        dialog = self.new_job(43.0)
        dialog.job["setup"]["clearance"] = 44.0
        dialog._save()
        self.window._undo()
        self.assertEqual(dialog.job["setup"]["clearance"], 43.0)
        self.assertFalse(dialog.has_unsaved_changes())
        self.window._redo()
        self.assertEqual(dialog.job["setup"]["clearance"], 44.0)

    def test_window_with_changes_keeps_them(self):
        dialog = self.new_job(45.0)
        dialog.job["setup"]["clearance"] = 46.0
        dialog._save()
        dialog.job["setup"]["clearance"] = 47.0
        self.window._undo()
        self.assertEqual(dialog.job["setup"]["clearance"], 47.0)
        self.assertTrue(dialog.has_unsaved_changes())
        # back at what was saved before the undo: the project now holds something else
        dialog.job["setup"]["clearance"] = 46.0
        self.assertTrue(dialog.has_unsaved_changes())

    def test_other_steps_leave_the_window_alone(self):
        dialog = self.new_job(48.0)
        self.window._rename_entry(self.named("outline"), "shape")
        dialog.job["_results"] = marker = object()                 # what the window has calculated
        self.window._undo()                                        # changes names in the job: read again
        self.assertEqual(dialog.job["operations"][0]["geometry"][0]["name"], "outline")
        self.window.state["objects"].append(dict(self.named("plate"), name="plate 2", tree_item=None))
        self.window._rebuild_tree(); self.window._mark_dirty()
        dialog.job["_results"] = marker
        self.window._undo()                                        # has nothing to do with the job
        self.assertIs(dialog.job.get("_results"), marker)
        self.assertFalse(dialog.has_unsaved_changes())

    def test_undone_creation_is_not_lost(self):
        dialog = self.new_job(49.0)
        self.window._undo()
        self.assertEqual(self.entries(), [])
        self.assertTrue(dialog.has_unsaved_changes())              # the project does not have it any more
        self.assertIn("Untitled", dialog.windowTitle())
        self.window._redo()
        self.assertIs(self.window._bound_cam_entry(), self.entries()[0])
        self.window._undo()
        self.window._save_to(self.path)
        self.assertEqual([self.clearance(item["cam"]) for item in self.saved()], [49.0])

    def test_undo_with_the_window_closed(self):
        dialog = self.new_job(51.0)
        dialog.job["setup"]["clearance"] = 52.0
        dialog._save(); dialog.close()
        self.window._undo()
        self.window._open_cam()
        self.assertEqual(self.window._cam_dialog.job["setup"]["clearance"], 51.0)
        self.window._cam_dialog.close()
        self.window._undo()                                        # the entry itself is gone
        self.window._open_cam()
        self.assertEqual(self.window._cam_dialog.job["components"], [])


class WhileSketching(CamProjectCase):
    def wide(self, sketch):
        return max(vertex.x for vertex in sketch.vertices)

    def test_half_a_sketch_does_not_become_an_undo_step(self):
        for save in ("window", "file"):
            for open_outline in (False, True):
                with self.subTest(save=save, open_outline=open_outline):
                    self.write(project_data())
                    self.window._drop_cam_job()
                    self.window._load_project(self.path)
                    dialog = self.new_job()
                    self.window._save_to(self.path)
                    self.window._edit_entry_obj(self.named("outline"))
                    sketch = self.window.state["active_sketch"]
                    self.assertIsNotNone(sketch)
                    if open_outline:
                        sketch.segments.pop()
                    for vertex in sketch.vertices:
                        vertex.x = min(vertex.x * 3.0, 100.0)
                    dialog.job["setup"]["clearance"] = 33.0
                    dialog._changed()
                    if save == "window":
                        dialog._save()
                    else:
                        with mock.patch.object(self.window, "_file", self.path):
                            self.window._save_cam_changes()
                    self.window._cancel_sketch()
                    self.assertEqual(self.wide(self.named("outline")["sketch"]), 40.0)
                    self.assertEqual(self.entries()[-1]["cam_data"]["setup"]["clearance"], 33.0)
                    self.window._undo()                        # only the change in the CAM window
                    self.assertNotEqual(self.entries()[-1]["cam_data"]["setup"]["clearance"], 33.0)
                    self.assertEqual(self.wide(self.named("outline")["sketch"]), 40.0)
                    self.assertAlmostEqual(max(p[0] for p in self.named("plate")["solid"][0]), 40.0)
                    self.window._redo()
                    self.assertEqual(self.entries()[-1]["cam_data"]["setup"]["clearance"], 33.0)

    def test_a_state_that_cannot_be_restored_does_not_block_undo(self):
        self.window._mark_dirty()
        self.window._rename_entry(self.named("plate"), "base")
        self.window._rename_entry(self.named("base"), "last")
        history = self.window._proj_hist
        history.undo_stack[-1] = history.undo_stack[-1].replace('"parent": 0', '"parent": 7')
        with mock.patch.object(cad, "_trace"):
            self.window._undo()
        self.assertIn("left out", self.window.statusBar().currentMessage())
        self.assertIsNotNone(self.named("last"))
        self.window._undo()
        self.assertIsNotNone(self.named("plate"))
        self.window._redo()
        self.assertIsNotNone(self.named("last"))


class Rename(CamProjectCase):
    def test_part(self):
        other = self.new_job()
        dialog = self.new_job()
        self.assertIs(other, dialog)
        self.window._rename_entry(self.named("plate"), "base")
        self.assertEqual(dialog.job["components"][0]["source_name"], "base")
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertEqual(cad.assembly_component_status(dialog.job["components"][0],
                                                       self.window.state["objects"]), "ok")
        self.window._save_to(self.path)
        self.assertEqual([item["cam"]["components"][0]["source_name"] for item in self.saved()], ["base"] * 2)
        # the undo states too (the kept text of the job was made again)
        self.window._undo(); self.window._redo()
        self.assertEqual([entry["cam_data"]["components"][0]["source_name"] for entry in self.entries()],
                         ["base"] * 2)
        self.window._undo()
        self.assertEqual([entry["cam_data"]["components"][0]["source_name"] for entry in self.entries()],
                         ["plate"] * 2)
        self.assertEqual(dialog.job["components"][0]["source_name"], "plate")

    def check_sketch(self, dialog, name):
        for job in (dialog.job, self.window._cam_saved, self.entries()[0]["cam_data"]):
            self.assertEqual(job["sketches"][0]["name"], name)
            self.assertEqual(job["operations"][0]["geometry"][0]["name"], name)
            self.assertEqual(job["components"][0]["source_name"], "plate")
        self.assertFalse(dialog.has_unsaved_changes())
        self.window._undo(); self.window._redo()
        self.assertEqual(self.entries()[0]["cam_data"]["sketches"][0]["name"], name)

    def test_sketch(self):
        dialog = self.new_job()
        self.window._rename_entry(self.named("outline"), "shape")
        self.check_sketch(dialog, "shape")

    def test_sketch_in_the_sketch_editor(self):
        dialog = self.new_job()
        self.window._edit_entry_obj(self.named("outline"))
        self.window.sketch_panel.ed_name.setText("contour")
        self.window._accept_sketch()
        self.assertEqual(self.named("contour")["type"], "sketch")
        self.check_sketch(dialog, "contour")

    def test_undo_in_the_window_does_not_bring_old_names_back(self):
        dialog = self.new_job(73.0)
        dialog.load_job(self.addon.job_state(dialog.job), "")
        dialog.job["setup"]["clearance"] = 74.0
        dialog._changed()
        self.window._rename_entry(self.named("outline"), "shape")
        self.window._rename_entry(self.named("plate"), "base")
        dialog.job["setup"]["clearance"] = 75.0
        dialog._changed()
        dialog._undo(); dialog._undo(); dialog._undo()
        self.assertEqual(dialog.job["setup"]["clearance"], 74.0)
        self.assertEqual(dialog.job["components"][0]["source_name"], "base")
        self.assertEqual(dialog.job["sketches"][0]["name"], "shape")
        self.assertEqual(dialog.job["operations"][0]["geometry"][0]["name"], "shape")

    def test_a_sketch_and_a_part_of_one_name(self):
        dialog = self.new_job()
        self.window._rename_entry(self.named("outline"), "plate")       # both are called "plate" now
        part = next(entry for entry in self.window.state["objects"] if entry["type"] == "extrusion")
        self.window._rename_entry(part, "base")
        self.assertEqual(dialog.job["components"][0]["source_name"], "base")
        self.assertEqual(dialog.job["sketches"][0]["name"], "plate")
        self.assertEqual(dialog.job["operations"][0]["geometry"][0]["name"], "plate")

    def two_sketches(self):
        """Profile 1 on "small", Profile 2 on "big"."""
        def square(name, low, high):
            sketch = cad.Sketch("XY", name)
            corners = [cad.Vertex(x, y) for x, y in ((low, low), (high, low), (high, high), (low, high))]
            sketch.vertices += corners
            sketch.segments += [cad.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
            entry = {"type": "sketch", "name": name, "visible": True, "parent": None, "face": None,
                     "sketch": sketch, "tree_item": None}
            self.window.state["objects"].append(entry)
            return entry
        small, big = square("small", 5.0, 10.0), square("big", 12.0, 25.0)
        dialog = self.new_job()
        dialog.job["operations"] = []
        for entry in (small, big):
            dialog._selected = "stock"
            dialog._add_operation("profile")
            dialog._add_sketch(entry, None)
        self.assertTrue(dialog._save())
        return dialog, small, big

    def contours(self, job):
        """Corners of the contour every operation cuts."""
        sketches = {}
        for sketch in job["sketches"]:
            self.assertNotIn(sketch["name"], sketches, "two sketches of one name")
            sketches[sketch["name"]] = sketch
        return [sorted(sketches[op["geometry"][0]["name"]]["loops"][0]["pts"])[0][0] for op in job["operations"]]

    def test_sketch_gets_a_name_the_job_uses_already(self):
        dialog, small, big = self.two_sketches()
        self.assertEqual(self.contours(dialog.job), [5.0, 12.0])
        for entry, back in ((big, "big"), (small, "small")):
            other = "small" if entry is big else "big"
            self.window._rename_entry(entry, other)
            self.assertIn("in use twice", self.window.statusBar().currentMessage())
            for job in (dialog.job, self.window._cam_saved, self.entries()[-1]["cam_data"]):
                self.assertEqual(self.contours(job), [5.0, 12.0])
            # the job goes on with its own copy; nothing is read from the wrong sketch
            dialog._update_sources()
            self.assertEqual(self.contours(dialog.job), [5.0, 12.0])
            self.window._rename_entry(entry, back)
            for job in (dialog.job, self.window._cam_saved, self.entries()[-1]["cam_data"]):
                self.assertEqual(self.contours(job), [5.0, 12.0])
            dialog._refresh_status()
            self.assertEqual(set(dialog._sketch_state.values()), {"ok"})
        self.window._edit_entry_obj(big)                       # the same in the editor of the sketch
        self.window.sketch_panel.ed_name.setText("small")
        self.window._accept_sketch()
        self.assertEqual(self.contours(dialog.job), [5.0, 12.0])

    def test_two_sketches_of_one_name_cannot_be_chosen(self):
        dialog, small, big = self.two_sketches()
        big["name"] = big["sketch"].name = "small"
        with mock.patch.object(QMessageBox, "warning", Questions(QMessageBox.Ok)) as box:
            dialog._add_sketch(big, None)
        self.assertEqual(len(box.asked), 1)
        self.assertEqual(self.contours(dialog.job), [5.0, 12.0])
        # a project of an earlier version may hold such a job: no G-code
        dialog.job["sketches"][1]["name"] = "small"
        self.assertIn(("error", "sketch-name"), [(item["severity"], item["code"])
                                                 for item in self.addon.advice_issues(dialog.job)])

    def test_the_other_part_of_the_same_name(self):
        def box(name, size):
            import manifold3d as m3
            mesh = m3.Manifold.cube(list(size)).to_mesh64()
            vertices = [tuple(p) for p in mesh.vert_properties[:, :3].tolist()]
            triangles = [tuple(t) for t in mesh.tri_verts.tolist()]
            entry = {"type": "imported", "name": name, "parent": None, "visible": True, "opacity": 1.0,
                     "color": (0.5, 0.8, 1.0), "mesh_vertices": vertices, "triangles": triangles,
                     "solid": (vertices, triangles), "faces": self.addon.segment_faces(vertices, triangles),
                     "tree_item": None}
            self.window.state["objects"].append(entry)
            return entry
        first, second = box("body", (40, 30, 8)), box("body", (20, 20, 5))
        dialog = self.new_job()
        dialog.job["components"] = []
        added = cad.assembly_add_project_components({"components": []}, first, self.window.state["objects"])
        dialog._import_done(added, [])
        source = lambda: dialog.job["components"][0]["source_name"]
        def status():
            dialog._refresh_status()
            return dialog._status[id(dialog.job["components"][0])]
        self.window._rename_entry(second, "second")
        self.assertEqual((source(), status()), ("body", "ok"))
        self.window._rename_entry(second, "body")
        self.window._rename_entry(first, "first")
        self.assertEqual((source(), status()), ("first", "ok"))
        # renamed to an existing name by mistake, and back
        self.window._rename_entry(second, "first")
        self.window._rename_entry(second, "body")
        self.assertEqual((source(), status()), ("first", "ok"))
        # the part has changed and there are two of its name: Update does not guess
        self.window._rename_entry(first, "body")
        dialog.job["components"][0]["signature"] = ["older"]
        dialog._update_sources()
        self.assertIn("give them different names", dialog.status.text())
        size = lambda: [max(p[k] for p in dialog.job["components"][0]["bodies"][0]["vertices"]) for k in range(3)]
        self.assertEqual(size(), [40, 30, 8])

    def test_the_tree_shows_the_new_name(self):
        dialog = self.new_job()
        component = dialog.job["components"][0]
        component["name"] = "plate"                            # as the import names it
        face = {"kind": "face", "component": "plate", "body": 0, "face": 0, "signature": [0.0] * 5 + [1.0, 1200.0]}
        dialog.job["operations"][0]["geometry"].append(face)
        dialog._changed()
        self.assertTrue(dialog._save())
        dialog._refresh_all()
        def shown():
            return dialog.tree.topLevelItem(0).child(0).text(0)
        self.assertEqual(shown(), "plate")
        self.window._rename_entry(self.named("plate"), "base")
        self.assertEqual(shown(), "base")
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertEqual(self.entries()[-1]["cam_data"]["components"][0]["name"], "base")
        self.assertEqual(dialog.job["operations"][0]["geometry"][-1]["component"], "base")
        self.assertEqual(self.window._cam_saved["operations"][0]["geometry"][-1]["component"], "base")
        dialog.job["components"][0]["name"] = "My workpiece"   # the user's own name stays
        dialog._refresh_all()
        self.window._rename_entry(self.named("base"), "plate 3")
        self.assertEqual((shown(), dialog.job["components"][0]["source_name"]), ("My workpiece", "plate 3"))
        # split parts and second copies keep what tells them apart
        job = {"components": [{"kind": "project", "source_name": "a.b", "name": name}
                              for name in ("a.b part 1", "a.b part 2", "a.b part 1 (2)", "axb")]}
        self.window._cam_rename_part(job, "a.b", "c")
        self.assertEqual([c["name"] for c in job["components"]], ["c part 1", "c part 2", "c part 1 (2)", "axb"])

    def test_assembly_in_the_undo_states(self):
        data = plain(cad.assembly_to_data(cad.assembly_new(), keep_empty=True))
        data["components"] = [{"kind": "project", "source_name": "plate", "name": "plate"}]
        self.window.state["objects"].append({"type": "assembly", "name": "Assembly 1", "parent": None,
                                             "visible": True, "tree_item": None, "assembly_data": data})
        self.window._mark_dirty()
        self.window._rename_entry(self.named("plate"), "base")
        self.assertIn('"source_name": "base"', self.window._project_state())


class Questioning(CamProjectCase):
    def test_new_asks_first(self):
        dialog = self.new_job(61.0)
        self.window._save_to(self.path)
        dialog.job["setup"]["clearance"] = 62.0
        self.assertFalse(self.window._dirty)                       # the project itself is saved
        self.answers(CANCEL)
        self.window._file_new()
        self.assertEqual(len(self.entries()), 1)
        self.assertEqual(dialog.job["setup"]["clearance"], 62.0)
        asked = self.answers(DISCARD)
        self.window._file_new()
        self.assertEqual(self.window.state["objects"], [])
        self.assertEqual(len(asked.asked), 1)
        self.assertIsNone(self.window._cam_dialog)
        self.assertIsNone(self.window._cam_job)
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 61.0)
        self.window._open_cam()
        self.assertEqual(self.window._cam_dialog.job["components"], [])

    def test_save_while_the_window_calculates_goes_on_with_new(self):
        dialog = self.new_job(66.0)
        dialog.job["setup"]["clearance"] = 67.0
        dialog.job["operations"][0]["enabled"] = True
        dialog._changed()
        gate, real = threading.Event(), self.addon.paths.generate
        def slow(*args, **kwargs):
            gate.wait(5.0)
            return real(*args, **kwargs)
        stored = []
        keep = self.window._store_cam_in_entry
        def store(entry, data):
            stored.append(data["setup"]["clearance"]); keep(entry, data)
        with mock.patch.object(self.addon.paths, "generate", slow), \
                mock.patch.object(self.window, "_store_cam_in_entry", store), \
                mock.patch.object(QMessageBox, "question", Questions(SAVE, DISCARD)):
            dialog._start()
            self.assertIsNotNone(dialog._worker)
            QTimer.singleShot(50, gate.set)
            threading.Timer(0.3, gate.set).start()
            self.window._file_new()
        self.assertEqual(stored, [67.0])
        self.assertEqual(self.window.state["objects"], [])
        self.assertIsNone(self.window._cam_dialog)

    def test_save_before_new_reaches_the_file(self):
        dialog = self.new_job(63.0)
        self.window._save_to(self.path)
        dialog.job["setup"]["clearance"] = 64.0
        self.answers(SAVE, SAVE)                                   # the job into the project, then the file
        self.window._file_new()
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 64.0)
        self.assertEqual(self.window.state["objects"], [])

    def test_discard_then_cancel_shows_the_saved_job(self):
        dialog = self.new_job(65.0)                                # (the project is unsaved as well)
        dialog.job["setup"]["clearance"] = 66.0
        with mock.patch.object(dialog, "load_job", wraps=dialog.load_job) as load_job:
            self.answers(DISCARD, CANCEL)
            self.window._file_new()
        load_job.assert_called_once()                              # the window shows what it has
        self.assertIs(self.window._cam_dialog, dialog)
        self.assertEqual(dialog.job["setup"]["clearance"], 65.0)
        self.assertFalse(dialog.has_unsaved_changes())
        self.assertEqual(len(self.entries()), 1)

    def test_open_asks_first(self):
        dialog = self.new_job(67.0)
        self.window._save_to(self.path)
        dialog.job["setup"]["clearance"] = 68.0
        self.answers(CANCEL)
        self.window._open_recent_file(self.path)
        self.assertIs(self.window._cam_dialog, dialog)
        self.answers(CANCEL)
        with mock.patch.object(cad.QFileDialog, "getOpenFileName") as chooser:
            self.window._file_open()
        chooser.assert_not_called()
        self.answers(DISCARD)
        self.window._open_recent_file(self.path)
        self.assertIsNone(self.window._cam_dialog)
        self.assertEqual(self.clearance(self.entries()[0]["cam_data"]), 67.0)

    def test_a_file_that_cannot_be_opened_changes_nothing(self):
        dialog = self.new_job(69.0)
        self.window._save_to(self.path)
        with mock.patch.object(QMessageBox, "critical") as critical:
            self.window._load_project(os.path.join(os.path.dirname(self.path), "missing.obj"))
        critical.assert_called_once()
        self.assertIs(self.window._cam_dialog, dialog)
        self.assertEqual(len(self.entries()), 1)

    def test_closing_the_program(self):
        dialog = self.new_job(71.0)
        self.window._save_to(self.path)
        self.window.show()
        dialog.job["setup"]["clearance"] = 72.0
        self.answers(CANCEL)
        self.assertFalse(self.window.close())
        self.assertIs(self.window._cam_dialog, dialog)
        self.answers(SAVE, SAVE)
        self.assertTrue(self.window.close())
        self.assertIsNone(self.window._cam_dialog)                 # no window is left behind
        self.assertEqual(self.clearance(self.saved()[0]["cam"]), 72.0)


class Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("simplecad_build", ROOT / "build.py")
        cls.build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.build)

    def command(self, *files):
        """The PyInstaller command of a folder with these files."""
        with tempfile.TemporaryDirectory() as folder:
            for name in files:
                (Path(folder) / name).write_text("")
            with mock.patch.object(self.build, "SRC", Path(folder)), \
                    mock.patch.object(self.build, "check_requirements"), \
                    mock.patch.object(self.build, "run") as run, mock.patch("builtins.print"):
                self.build.build_exe("linux")
            return list(run.call_args.args)

    def test_addon_lists_agree(self):
        self.assertEqual(set(self.build.ADDONS), set(cad.KNOWN_ADDONS))
        self.assertEqual(self.build.ADDONS["simplecad_cam"], {})             # no package of its own

    def test_the_addon_is_bundled_with_its_modules(self):
        command = self.command("SimpleCAD.py", "simplecad_cam.py")
        hidden = [command[index + 1] for index, word in enumerate(command) if word == "--hidden-import"]
        self.assertEqual(hidden, ["simplecad_cam", "simplecad_cam_paths", "simplecad_cam_cone",
                                  "simplecad_cam_gcode", "simplecad_cam_import", "simplecad_cam_laser",
                                  "simplecad_cam_clamps", "simplecad_cam_sheet", "simplecad_cam_sim", "simplecad_cam_thread"])
        # (whatever one of them imports has to be named: PyInstaller does not see add-ons)
        modules = {path.stem for path in (ROOT / "src").glob("simplecad_cam*.py")}
        self.assertEqual(set(hidden), modules)
        self.assertNotIn("simplecad_cam", self.command("SimpleCAD.py"))


class Documentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "doc" / "SimpleCAD_Documentation.html").read_text(encoding="utf-8")

    def test_links_and_icons(self):
        ids = re.findall(r'\bid="([^"]+)"', self.text)
        self.assertEqual(len(ids), len(set(ids)), "an id is there twice")
        self.assertEqual(set(re.findall(r'href="#([^"]+)"', self.text)) - set(ids), set())
        self.assertIn("cam", ids)
        for source in set(re.findall(r'src="([^"]+)"', self.text)):
            self.assertTrue((ROOT / "doc" / source).is_file(), source)

    def test_tags_are_closed(self):
        open_tags, problems = [], []

        class Parser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag not in ("img", "br", "meta", "link", "hr", "input"):
                    open_tags.append((tag, self.getpos()))

            def handle_endtag(self, tag):
                if not open_tags or open_tags[-1][0] != tag:
                    problems.append((tag, self.getpos()))
                else:
                    open_tags.pop()

        chapter = re.search(r'<section id="cam">.*?</section>', self.text, re.S).group(0)
        Parser().feed(chapter)
        self.assertEqual((problems, open_tags), ([], []))


if __name__ == "__main__":
    unittest.main()
