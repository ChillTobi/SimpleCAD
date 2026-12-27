"""From a sketch to an engraving: the outlines of sketch texts, sketches with open lines, and a name that is typed into
a sketch, V-carved and written as G-code. The G-code is read back here with a few lines of its own, so that nothing of
the add-on judges its own work.

Run from the repository folder:   python -m unittest tests.test_cam_text -v     Takes about a quarter of a minute.
"""
import math
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cam_window as base  # noqa: E402  (the library for tests, the message boxes)
from test_cam_window import Boxes, QFileDialog, QMessageBox, cad, cam, np, paths  # noqa: E402
from test_cam_project import project_data  # noqa: E402
from PyQt5.QtCore import QEvent  # noqa: E402
from PyQt5.QtGui import QFont, QPainterPath, QTransform  # noqa: E402

APP = base.QApplication.instance() or base.QApplication([])
STYLE = {"label": "Anna", "font_family": "Arial", "font_size": 9.0, "bold": False, "italic": False, "underline": False,
         "align": "center"}


def text_sketch(label, size, family="Arial", **style):
    sketch = cad.Sketch("XY")
    sketch.add_text_label((0.0, 0.0), label, {"font_family": family, "font_size": size, **style})
    return sketch


def outline_distance(points, loops):
    """Distance of every point to the nearest of the closed loops."""
    best = np.full(len(points), np.inf)
    for loop in loops:
        a = np.asarray(loop, float)
        d = np.roll(a, -1, axis=0) - a
        for start, way in zip(a, d):
            t = np.clip((points - start) @ way / max(way @ way, 1e-18), 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(points - start - t[:, None] * way).T))
    return best


def inside(points, loops):
    """Even-odd: the hole of an A is outside."""
    odd = np.zeros(len(points), bool)
    x, y = points.T
    for loop in loops:
        a = np.asarray(loop, float)
        for (x0, y0), (x1, y1) in zip(a, np.roll(a, -1, axis=0)):
            if y0 != y1:
                odd ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return odd


def read_gcode(text):
    """[(rapid, start, end, centre or None, clockwise)] of a program in the units and modes these files use."""
    assert "G21" in text and "G90" in text and "G17" in text
    pos, mode, moves, spindle, feed = [math.nan] * 3, None, [], False, 0.0
    for line in text.splitlines():
        words = re.findall(r"([A-Z])\s*(-?\d+\.?\d*|-?\.\d+)", re.sub(r"\(.*?\)|;.*", "", line))
        numbers = {letter: float(value) for letter, value in words if letter not in "GM"}
        for letter, value in words:
            if letter == "G" and float(value) in (0, 1, 2, 3):
                mode = int(float(value))
            if letter == "M":
                spindle = {3: True, 5: False}.get(int(float(value)), spindle)
        feed = numbers.get("F", feed)
        if not set(numbers) & set("XYZ") or "G53" in line:
            continue
        end = [numbers.get(letter, old) for letter, old in zip("XYZ", pos)]
        centre = (pos[0] + numbers.get("I", 0.0), pos[1] + numbers.get("J", 0.0)) if mode in (2, 3) else None
        if mode:
            assert spindle and feed > 0.0, line
        moves.append((mode == 0, tuple(pos), tuple(end), centre, mode == 2))
        pos = end
    assert not spindle
    return moves


def tip_places(moves, step=0.02):
    """Where the tip of the tool is all along the cutting moves, (n, 3)."""
    out = []
    for rapid, a, b, centre, clockwise in moves:
        if rapid:
            continue
        if centre is None:
            way = [np.linspace(a[k], b[k], max(2, int(math.dist(a, b) / step) + 1)) for k in range(3)]
        else:
            r, begin = math.dist(a[:2], centre), math.atan2(a[1] - centre[1], a[0] - centre[0])
            assert abs(math.dist(b[:2], centre) - r) < 0.005
            turn = math.atan2(b[1] - centre[1], b[0] - centre[0]) - begin
            turn = -((-turn) % math.tau) if clockwise else turn % math.tau
            angle = np.linspace(begin, begin + turn, max(3, int(abs(turn) * r / step) + 1))
            way = [centre[0] + r * np.cos(angle), centre[1] + r * np.sin(angle), np.linspace(a[2], b[2], len(angle))]
        out.append(np.column_stack(way))
    return np.vstack(out)


class TextOutlineCase(unittest.TestCase):
    def test_outlines_follow_the_font(self):
        """within 0.02 mm at every size, 2.4 is not 2, and every letter is closed"""
        for family, size in (("Arial", 2.4), ("Times New Roman", 6.0), ("Lucida Handwriting", 12.0), ("Arial", 40.0)):
            sketch = text_sketch("R&g8", size, family)
            loops = [np.array(loop) for loop in sketch.profile_loops()]
            self.assertTrue(sketch.profile_closed())
            font = QFont(family)
            font.setPixelSize(4000)                      # (a much finer drawing of the same letters)
            font.setHintingPreference(QFont.PreferNoHinting)
            path = QPainterPath()
            path.addText(0.0, 0.0, font, "R&g8")
            fine = [np.array([(p.x(), -p.y()) for p in polygon])
                    for polygon in path.toSubpathPolygons(QTransform())]
            self.assertEqual(len(loops), len(fine))
            low, high = np.vstack(fine).min(0), np.vstack(fine).max(0)
            scale = size / 4000.0
            fine = [(loop - [low[0], (low[1] + high[1]) / 2]) * scale for loop in fine]
            fine = [np.vstack((loop, (loop + np.roll(loop, -1, axis=0)) / 2)) for loop in fine]
            self.assertLess(outline_distance(np.vstack(fine), loops).max(), 0.025, (family, size))
            box = np.vstack(loops)
            self.assertAlmostEqual(np.ptp(box[:, 1]), (high[1] - low[1]) * scale, delta=0.02)

    def test_stored_texts_are_never_made_anew(self):
        """a project of before opens with the letters it was saved with, also when they were coarser"""
        old = text_sketch("Anna", 8.0)
        for segment in old.segments:                                 # (some corner no font has)
            segment.v0.x = round(segment.v0.x, 1)
        data = cad.sketch_to_dict(old)
        with mock.patch.object(cad, "text_contours", side_effect=AssertionError("made anew")):
            again = cad.sketch_from_dict(data)
            self.assertEqual(again.text_groups[0].label, "Anna")
            self.assertEqual(cad.sketch_to_dict(again), data)
            self.assertEqual(again.profile_loops(), old.profile_loops())

    def test_letters_can_be_extruded(self):
        sketch = text_sketch("B8&", 10.0)
        mesh = cad.extrude_profile(sketch.profile_loop_edges(), 2.0, sketch.frame)
        solid = base.m3.Manifold
        points, index = np.unique(np.round(np.array(mesh[0], float), 6), axis=0, return_inverse=True)
        body = solid(base.m3.Mesh(points.astype(np.float32), index.ravel()[np.array(mesh[1])].astype(np.uint32)))
        loops = sketch.profile_loops()
        x, y = np.array([p for loop in loops for p in loop]).T
        grid = np.stack(np.meshgrid(np.arange(x.min(), x.max(), 0.05), np.arange(y.min(), y.max(), 0.05)), -1)
        area = inside(grid.reshape(-1, 2), loops).sum() * 0.05 ** 2
        self.assertAlmostEqual(body.volume(), 2.0 * area, delta=0.02 * area)


class MainWindowCase(unittest.TestCase):
    """The real main window with a plate of 40 x 30 x 8 mm."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.boxes = Boxes(self)
        self.window = self.new_window()
        path = os.path.join(self.folder, "plate.obj")
        Path(path).write_text(cad.json.dumps(project_data(), default=cad._json_default), encoding="utf-8")
        self.window._load_project(path)

    def new_window(self):
        window = cad.MainWindow()
        window._settings_path = os.path.join(self.folder, ".settings")            # not the user's
        self.addCleanup(self.discard, window)
        return window

    def discard(self, window):
        if window._cam_dialog is not None:
            self.boxes.answers["Unsaved CAM job"] = QMessageBox.Discard
            window._cam_dialog.close()
        window._drop_cam_job()
        window._dirty = False
        window.close()
        APP.processEvents()
        APP.sendPostedEvents(None, QEvent.DeferredDelete)     # (closed CAM windows; the main loop does it in the program)

    def named(self, name, window=None):
        return next(entry for entry in (window or self.window).state["objects"] if entry["name"] == name)

    def sketch_on_top(self):
        """A new sketch on the upper face of the plate; returns it and the way from x, y of the plate into it."""
        body = self.named("plate")
        face = next(k for k, face in enumerate(body["faces"]) if face["planar"] and
                    np.allclose(face["frame"][3], (0, 0, 1)) and abs(face["frame"][0][2] - 8.0) < 1e-6)
        self.window._on_face_selected(body, face)
        sketch = self.window.state["active_sketch"]
        O, u, v = (np.asarray(vector, float) for vector in sketch.frame[:3])
        place = lambda x, y: (float((np.array([x, y, 8.0]) - O) @ u), float((np.array([x, y, 8.0]) - O) @ v))
        return sketch, place

    def accept(self, name):
        panel = self.window.sketch_panel
        panel.refresh(self.window.state["active_sketch"])
        panel.ed_name.setText(name)
        self.assertTrue(panel.btn_accept.isEnabled(), panel.lbl_issues.text())
        panel.btn_accept.click()
        self.assertIsNone(self.window.state["active_sketch"])
        return self.named(name)

    def lines(self, sketch, place, *ways):
        for way in ways:
            for a, b in zip(way, way[1:]):
                sketch.segments.append(cad.Segment(sketch.get_or_merge(*place(*a), 1e-6),
                                                   sketch.get_or_merge(*place(*b), 1e-6)))


class CutTextCase(MainWindowCase):
    def test_a_text_cut_into_a_body_can_be_edited(self):
        """The outline of the face then has a line for every line of the letters. The sketch takes them over as
        references after each edit, which must not keep the window waiting (it took more than half a minute)."""
        def volume(entry):
            points, index = np.asarray(entry["solid"][0], float), np.asarray(entry["solid"][1])
            a, b, c = (points[index[:, k]] for k in range(3))
            return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

        full = volume(self.named("plate"))
        sketch, place = self.sketch_on_top()
        sketch.add_text_label(place(20, 15), "The quick brown fox 26", {"font_family": "Times New Roman",
                                                                        "font_size": 3.5, "align": "center"})
        letters = self.accept("letters")
        self.window._select_entry(letters)
        self.window._open_extrude_panel()
        self.window._set_ext_widgets(height=-1.0, cut=True)
        self.window._do_live_update_extrusion()
        self.window._confirm_extrude()
        cut = self.window.state["objects"][-1]
        first = volume(cut)
        self.assertGreater(first, 5.0)
        self.assertAlmostEqual(volume(self.named("plate")), full - first, delta=0.01)
        # another text
        self.window._edit_entry_obj(letters)
        sketch = self.window.state["active_sketch"]
        self.window.view3d.text_style_dialog = lambda init, title="": dict(init, label="over the lazy dog 2026")
        self.assertTrue(self.window.view3d._edit_text_group(sketch, sketch.text_groups[0]))
        began = time.time()
        self.accept("letters")
        self.assertLess(time.time() - began, 8.0)                        # (about 1 s)
        self.assertNotAlmostEqual(volume(cut), first, delta=0.1)
        self.assertAlmostEqual(volume(self.named("plate")), full - volume(cut), delta=0.01)
        # its references are the outline of the face as it is now
        body = self.named("plate")
        top = next(face for face in body["faces"] if face["planar"] and
                   np.allclose(face["frame"][3], (0, 0, 1)) and abs(face["frame"][0][2] - 8.0) < 1e-6
                   and len(face["boundary"]) > 100)
        kept = [edge for edge in sketch.segments + sketch.circles + sketch.arcs if hasattr(edge, "reference_boundary")]
        self.assertEqual(len(kept), len(top["boundary"]))


class OpenSketchCase(MainWindowCase):
    def test_a_line_drawing_can_be_accepted_but_not_extruded(self):
        sketch, place = self.sketch_on_top()
        panel = self.window.sketch_panel
        self.assertFalse(panel.btn_accept.isEnabled())                            # (nothing is drawn yet)
        self.lines(sketch, place, ((5, 5), (20, 9), (35, 5)))
        panel.refresh(sketch)
        self.assertIn("Profile not closed (accept still allowed: for Engrave", panel.lbl_issues.text())
        drawing = self.accept("wave")
        self.assertIn("an extrusion needs closed contours", self.window.statusBar().currentMessage())
        # neither an extrusion nor a ring is made from it, and a message says why
        count = len(self.window.state["objects"])
        for ring in (False, True):
            self.boxes.said.clear()
            self.window._select_entry(drawing)
            self.window._open_extrude_panel(ring=ring)
            self.assertEqual([box[:2] for box in self.boxes.said], [("warning", "Profile not closed")])
            self.assertIsNone(self.window._ext_pending)
        self.assertEqual(len(self.window.state["objects"]), count)
        # it is saved, opened and edited like any other sketch
        path = os.path.join(self.folder, "drawing.obj")
        self.window._save_to(path)
        other = self.new_window()
        other._load_project(path)
        self.assertEqual(cad.sketch_to_dict(self.named("wave", other)["sketch"]), cad.sketch_to_dict(drawing["sketch"]))
        self.window._edit_entry_obj(drawing)
        self.lines(sketch, place, ((35, 5), (5, 5)))
        self.assertIs(self.accept("triangle"), drawing)
        self.window._select_entry(drawing)
        self.window._open_extrude_panel()
        self.assertIsNotNone(self.window._ext_pending)
        self.window._cancel_extrude()

    def test_the_profile_of_a_solid_has_to_stay_closed(self):
        self.window._edit_entry_obj(self.named("outline"))
        sketch, panel = self.window.state["active_sketch"], self.window.sketch_panel
        removed = sketch.segments.pop()
        panel.refresh(sketch)
        self.assertFalse(panel.btn_accept.isEnabled())
        self.assertIn("closed contours are needed for plate", panel.lbl_issues.text())
        self.window._accept_sketch()
        self.assertIs(self.window.state["active_sketch"], sketch)
        sketch.segments.append(removed)
        panel.refresh(sketch)
        self.assertTrue(panel.btn_accept.isEnabled())
        self.window._cancel_sketch()

    def test_a_loose_line_does_not_take_its_contour_apart(self):
        square = ((10, 10), (20, 10), (20, 20), (10, 20), (10, 10))
        for first in (True, False):
            sketch, tail = cad.Sketch("XY"), ((20, 20), (30, 25))
            self.lines(sketch, lambda x, y: (x, y), *((tail, square) if first else (square, tail)))
            loop, = sketch.profile_loops()
            self.assertEqual(sorted(loop), sorted(square[:4]))
            snapshot = paths.sketch_snapshot({"name": "S", "sketch": sketch})
            self.assertEqual([len(snapshot["loops"]), len(snapshot["chains"])], [1, 1])

    def test_what_an_operation_leaves_out_of_a_drawing_is_named(self):
        sketch = cad.Sketch("XY")
        self.lines(sketch, lambda x, y: (x, y), ((10, 10), (20, 10), (20, 20), (10, 20), (10, 10)), ((25, 5), (31, 13)))
        job = base.job_of(base.m3.Manifold.cube([40, 30, 8]))
        job["setup"]["stock"]["margin"][5] = 0.0
        job["sketches"] = [paths.sketch_snapshot({"name": "S", "sketch": sketch})]
        geometry = paths.PartGeometry(job)
        whole, contour = ({"kind": "sketch", "name": "S", "loop": loop} for loop in (None, 0))
        for kind, tool, ref, values, told in (
                ("pocket", "flat-3", whole, {"bottom": "value", "depth": 1.0}, True),
                ("pocket", "flat-3", contour, {"bottom": "value", "depth": 1.0}, False),
                ("profile", "flat-3", whole, {"bottom": "value", "depth": 1.0}, True),
                ("engrave", "vbit-60-6", whole, {"mode": "carve"}, True),
                ("engrave", "vbit-60-6", whole, {"mode": "line"}, False)):
            path = paths.generate(job, base.add(job, kind, tool, [ref], **values), geometry)
            self.assertTrue(path["moves"], path["messages"])
            texts = [text for _severity, code, text in path["messages"] if code == "open"]
            self.assertEqual(len(texts), told, (kind, texts))
            if told:
                self.assertIn("10.0 mm of the sketch 'S' are left out", texts[0])


class NameToGcodeCase(MainWindowCase):
    def wait(self, dialog):
        end = time.time() + 120
        while dialog._worker is not None and time.time() < end:
            APP.processEvents()
            time.sleep(0.002)
        self.assertIsNone(dialog._worker, "the calculation does not end")
        APP.processEvents()

    def test_name_typed_into_a_sketch_becomes_a_v_carve(self):
        # the text tool of the sketch, with what is entered in its window; then it is changed once
        sketch, place = self.sketch_on_top()
        view = self.window.view3d
        with mock.patch.object(view, "text_style_dialog", lambda *_args, **_kwargs: dict(STYLE, label="An")):
            view._draw_text(sketch, place(20.0, 15.0))
        with mock.patch.object(view, "text_style_dialog", lambda *_args, **_kwargs: dict(STYLE)):
            self.assertIsNot(view._edit_text_group(sketch, sketch.text_groups[0]), False)
        self.assertEqual([group.label for group in sketch.text_groups], ["Anna"])
        self.accept("name")
        # the part into the CAM window, an engraving with this sketch, and everything else left as it is
        self.window._open_cam()
        dialog = self.window._cam_dialog
        with mock.patch.object(dialog, "_choose", lambda title, text, labels: list(range(len(labels)))):
            dialog._import_project_parts()
        dialog._on_stock_edited("margin5", 0.0)                                 # (no material above the part)
        dialog._add_operation("engrave")
        menu = dialog.forms["engrave"].sketch_menu
        dialog._fill_sketch_menu(menu)
        action = next(action for action in menu.actions() if action.text() == "name")
        action.menu().actions()[0].trigger()                                     # "The whole text"
        op = dialog._operation()
        self.assertEqual((op["mode"], cam.job_tool(dialog.job, op["tool"])["uid"]), ("carve", "vbit-60-6"))
        with mock.patch.object(QFileDialog, "getSaveFileName",
                               staticmethod(lambda *a, **k: (os.path.join(self.folder, "name.nc"), ""))):
            dialog.act_export.trigger()
            self.wait(dialog)
        self.assertEqual([issue["code"] for issue in dialog._shown_issues if issue["severity"] == "error"], [])
        self.assertIn("into the solid part", next(text for kind, _t, text in self.boxes.said if kind == "warning"))
        text = Path(self.folder, "name.nc").read_text(encoding="ascii")
        self.assertIn("V-bit 60 deg, 6 mm, tip 0.1 mm", text)
        # read back: the zero point is the front left corner of the stock, 10 mm beside the part, at its top
        moves = read_gcode(text)
        self.assertTrue(all(b[2] > 0.0 or rapid is False for rapid, _a, b, *_ in moves))
        for rapid, a, b, *_ in moves:                          # beside the material only straight up and down
            if rapid and min(a[2], b[2]) < 1.0:
                self.assertEqual(a[:2], b[:2])
        tips = tip_places(moves) - [10.0, 10.0, 0.0]
        entry = self.named("name")["sketch"]
        O, u, v = (np.asarray(vector, float) for vector in entry.frame[:3])
        loops = [[(O + p[0] * u + p[1] * v)[:2] for p in loop] for loop in entry.profile_loops()]
        self.assertEqual(len(loops), 6)                        # A n n a, and the holes of A and a
        box = np.vstack(loops)
        self.assertTrue(8.0 < box[:, 0].min() and box[:, 0].max() < 32.0)
        # A cone of 60 degrees lies on both edges of the letter: every place is as deep as its distance to the
        # outline says, but for the flat tip of 0.1 mm in the middle
        grid = np.stack(np.meshgrid(np.arange(box[:, 0].min() - 0.5, box[:, 0].max() + 0.5, 0.11),
                                    np.arange(box[:, 1].min() - 0.5, box[:, 1].max() + 0.5, 0.11)), -1).reshape(-1, 2)
        depth, slope = np.zeros(len(grid)), math.tan(math.radians(30.0))
        for part in np.array_split(tips[tips[:, 2] < 0.0], 40):
            away = np.hypot(grid[:, :1] - part[:, 0], grid[:, 1:] - part[:, 1])
            depth = np.maximum(depth, (-part[:, 2] - np.maximum(away - 0.05, 0.0) / slope).max(axis=1))
        distance, letter = outline_distance(grid, loops), inside(grid, loops)
        self.assertGreater(letter.sum(), 500)
        self.assertLess(depth[~letter].max(), 0.02)                              # nothing beside the letters
        off = depth[letter] - distance[letter] / slope
        self.assertLess(off.max(), 0.02)                                         # never deeper than the letter wants
        self.assertGreater(off.min(), -0.05 / slope - 0.02)
        self.assertLess(-tips[:, 2].min(), 0.5 * 9.0)


def load_tests(loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for case in list(globals().values()):
        if isinstance(case, type) and case.__module__ == __name__ and issubclass(case, unittest.TestCase):
            suite.addTests(loader.loadTestsFromTestCase(case))                   # (not those of the other files)
    return suite


if __name__ == "__main__":
    unittest.main()
