"""Toolbars of all windows: they can be moved, keep their place, and show all their buttons in a narrow window."""
import base64
import gc
import json
import os
import sys
import tempfile
import unittest
import unittest.mock as mock
import weakref
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PyQt5.QtGui import QMouseEvent  # noqa: E402
import test_cam_window as base  # noqa: E402  (the application and the message boxes)
from test_cam_window import cad, cam  # noqa: E402

APP = base.QApplication.instance() or base.QApplication([])
Qt = cad.Qt
EDGES = Qt.TopToolBarArea | Qt.BottomToolBarArea

# saveState() of the main window while its modelling tools, views and add-ons were one toolbar
OLD_LAYOUT = zlib.decompress(base64.b64decode("""
eNqFkztOw0AQhsfhIUSBEEIRRQqEEKLhABwCCdFRRX7hhNhx5HUCl6BDcBQuQkXNHSgIMv+Md9EYbLLSvuLvn9dOiKgiIu8LS49keGc4vi351v
vEckAR5RTShIbYA7qlGLeSjIePj8zKXlUV08eKNlhjkCGNcEtxXmCm+J0HBOz6iurdIzvE8zbbOlS2Mih9KOdU4MS3KSwrO8+rIzA4+ZjzZgTX
TqkzjekeZAE2wlnR7210HdcNrIcN2vtwtM4lBF3+p3pwqpOGagQyAx9DNcQ+Ri1TyU9pn5z2VGl9VCsRVmdmYCHHF5Xdq1MPlDqR2rPPQmKdaH
8vTtFXihKxFqKKNHvh2D3FzhBJhlVFcVn3xOa57a51O7d4LrFs2HblptmBt0A6xEc+U0/ZccOhA4uWcJ6jHIFNK8E+6xKuYe7++MilH9I2eN9C
xjZs/rt12sFIqnpHHe55HjUEoTyakUeUlPnPuNpPAnzceI8/9elbwQJgjJC6KvMNmOb59g==
"""))

# the same of the Technical Drawing window, its tools dragged to the bottom, while they were one toolbar
OLD_DRAWING = zlib.decompress(base64.b64decode("""
eJyFkOEKgkAQhMeuoKeIguhX9EqSeWlUXnhSUL967TJslu4gUM+F3Z31nM9bATQA1Icl+mX0YOb1SKaaZSsj+5NnixcF5Ei9WZZIYbDDETFVyVdvOKBA
xvlKpTlbwaJhsMUixLkJOFOqM70FLJWR3skIfd0iJ0Gjajm5zd1tNHY5lZRVJ245Mc1QIekg76lO0P9cH9667rFWvK6hOeHTknPGfgmBVj0g/28HEBLK
oeYDd7ItyBf35mle
""")).hex()


def hidden_buttons(toolbar):
    """what is behind the arrow at the end of a toolbar"""
    return [button.toolTip() for button, _full in cad.toolbar_buttons(toolbar)
            if not button.isVisible() or button.mapTo(toolbar, cad.QPoint(button.width(), 0)).x() > toolbar.width()]


def drag(toolbar, x):
    """drag a docked toolbar by its handle to this place in its row (px of the window)"""
    window, at = toolbar.parentWidget(), cad.QPoint(6, toolbar.height() // 2)
    to = window.mapToGlobal(cad.QPoint(x, toolbar.y() + at.y()))
    for kind, place, button in ((cad.QEvent.MouseButtonPress, toolbar.mapToGlobal(at), Qt.LeftButton),
                                (cad.QEvent.MouseButtonRelease, to, Qt.LeftButton)):
        APP.sendEvent(toolbar, QMouseEvent(kind, cad.QPointF(toolbar.mapFromGlobal(place)), cad.QPointF(place), button,
                                           Qt.NoButton, Qt.NoModifier))
    window._tb_drag_end.stop()
    window._on_toolbar_dropped()
    for _ in range(10):
        APP.processEvents()


def drop(toolbar, place):
    """the end of a drag of a floating toolbar"""
    event = QMouseEvent(cad.QEvent.MouseButtonRelease, cad.QPointF(5, 5), cad.QPointF(place), Qt.LeftButton,
                            Qt.NoButton, Qt.NoModifier)
    APP.sendEvent(toolbar, event)
    for _ in range(5):
        APP.processEvents()


class ToolbarCase(unittest.TestCase):
    def setUp(self):
        self.window = cad.MainWindow()
        self.saves = []
        self.window._save_settings = lambda: self.saves.append(1)
        self.window._settings["session"]["window_toolbars"] = {}
        self.windows = []

    def tearDown(self):
        for window in (*self.windows, self.window):
            window.blockSignals(True)
            window.hide()
            window.deleteLater()
        APP.sendPostedEvents(None, cad.QEvent.DeferredDelete)

    def settle(self):
        for _ in range(10):
            APP.processEvents()

    def names(self, toolbar):
        return [button.defaultAction().text() for button, _full in cad.toolbar_buttons(toolbar)]

    def open(self, kind):
        window = {"assembly": lambda: cad.AssemblyDialog(self.window), "cam": lambda: cam.CamDialog(self.window),
                  "simulation": lambda: cad.load_addon("simplecad_simulation").ThermalDialog(self.window)}[kind]()
        self.windows.append(window)
        window.show()
        self.settle()
        return window


class MainWindowToolbars(ToolbarCase):
    def test_four_groups_of_tools(self):
        model, elements, views, tools = self.window._tb_model_row
        names = self.names(model)
        self.assertEqual(names[names.index("Fillet") + 1], "Measurement")
        self.assertEqual(len(self.names(elements)), 10)
        self.assertTrue({"Gear", "Fan / propeller"} & set(self.names(elements)))
        self.assertEqual(self.names(views)[0], "Isometric")
        self.assertEqual(self.names(tools), ["Technical Drawing", "Assembly", "Simulation", "CAM"])

    def test_all_can_be_moved(self):
        for bar in (self.window._tb_main, *self.window._tb_model_row, *self.window._sk_toolbars):
            self.assertTrue(bar.isMovable() and bar.isFloatable(), bar.windowTitle())
            self.assertEqual(int(bar.allowedAreas()), int(EDGES))

    def test_a_layout_of_an_older_version(self):
        self.window._settings["session"]["toolbar_state"] = OLD_LAYOUT.hex()
        self.window._restore_session_settings()
        self.window._set_mode(cad.MODE_NORMAL)
        self.window.resize(1900, 900)
        self.window.show()
        self.settle()
        row = self.window._tb_model_row
        self.assertEqual(len({bar.y() for bar in row}), 1)
        self.assertEqual([bar.x() for bar in row], sorted({bar.x() for bar in row}))
        self.assertGreater(row[0].y(), self.window._tb_main.y())

    def test_every_button_is_seen_in_a_narrow_window(self):
        sizes = []
        for width in (2600, 1366, 1100):
            self.window.resize(width, 760)
            self.window.show()
            self.settle()
            for bar in (self.window._tb_main, *self.window._tb_model_row):
                self.assertEqual(hidden_buttons(bar), [], (width, bar.windowTitle()))
            sizes.append(cad.toolbar_buttons(self.window._tb_model_row[0])[0][0].height())
        self.assertTrue(sizes[0] > sizes[1] > sizes[2], sizes)

    def test_a_toolbar_switched_off_stays_off_after_a_sketch(self):
        self.window.show()
        elements = self.window._tb_model_row[1]
        elements.toggleViewAction().trigger()
        for mode in (cad.MODE_SKETCH, cad.MODE_NORMAL):
            self.window._set_mode(mode)
        self.assertEqual([bar.isVisible() for bar in self.window._tb_model_row], [True, False, True, True])
        elements.toggleViewAction().trigger()
        self.window._set_mode(cad.MODE_NORMAL)
        self.assertTrue(elements.isVisible())

    def restarted(self, closed):
        """a new main window with the settings another one has saved"""
        with tempfile.TemporaryDirectory() as folder:
            closed._settings_path = os.path.join(folder, ".settings")
            self.assertTrue(cad.MainWindow._save_settings(closed))
            closed.hide()
            window = cad.MainWindow()
            self.windows.append(window)
            window._settings_path = closed._settings_path
            window._settings = window._load_settings()
        window._save_settings = lambda: None
        window._restore_session_settings()
        window._set_mode(cad.MODE_NORMAL)
        window.show()
        self.settle()
        return window

    def test_a_toolbar_switched_off_stays_off_after_a_restart(self):
        rows = lambda window: [bar.isVisible() for bar in (window._tb_main, *window._tb_model_row)]
        self.window.show()
        for bar in (self.window._tb_main, self.window._tb_model_row[1], self.window._tb_model_row[3]):
            bar.toggleViewAction().trigger()
        self.window._set_mode(cad.MODE_SKETCH)              # (closed while sketching: then none of the row is shown)
        again = self.restarted(self.window)
        self.assertEqual(rows(again), [False, True, False, True, False])
        self.assertFalse(again._tb_model_row[1].toggleViewAction().isChecked())
        for mode in (cad.MODE_SKETCH, cad.MODE_NORMAL):
            again._set_mode(mode)
        self.assertEqual(rows(again), [False, True, False, True, False])
        for bar in (again._tb_main, again._tb_model_row[1], again._tb_model_row[3]):
            bar.toggleViewAction().trigger()
        self.assertEqual(rows(self.restarted(again)), [True] * 5)

    def test_damaged_settings(self):
        for value in ("tb_elements", [1, None, ["x"], "unknown"], {"a": 1}):
            with tempfile.TemporaryDirectory() as folder:
                self.window._settings_path = os.path.join(folder, ".settings")
                with open(self.window._settings_path, "w", encoding="utf-8") as f:
                    json.dump({"session": {"hidden_toolbars": value}}, f)
                self.window._settings = self.window._load_settings()
            self.window._restore_session_settings()
            self.assertEqual(self.window._tb_hidden, set())

    def test_a_closed_window_is_freed(self):
        window = cad.MainWindow()
        kept = weakref.ref(window)
        window._save_settings = lambda: True
        window.close()
        del window
        for _ in range(2):
            APP.sendPostedEvents(None, cad.QEvent.DeferredDelete)
            APP.processEvents()                              # (timers of its start)
            gc.collect()
        self.assertIsNone(kept())


def bars_of(window):
    return window._workspace._toolbars


class WindowToolbars(ToolbarCase):
    def test_sections_of_the_assembly_window(self):
        window = self.open("assembly")
        main, tools, views, extra = bars_of(window)
        self.assertEqual(self.names(main)[0], "New assembly")
        self.assertEqual(self.names(tools)[:2], ["Align", "Measure"])
        self.assertEqual((self.names(views)[0], self.names(views)[-1]), ("Isometric", "Show all"))
        self.assertEqual(self.names(extra), ["Motion"])
        for width in (1900, 1250, 1000):
            window.resize(width, 800)
            self.settle()
            self.assertEqual(len({bar.y() for bar in bars_of(window)}), 1, width)       # one row, in their order
            self.assertEqual([bar.x() for bar in bars_of(window)], sorted(bar.x() for bar in bars_of(window)))
            self.assertEqual([hidden_buttons(bar) for bar in bars_of(window)], [[]] * 4, width)

    def test_a_section_goes_where_it_is_dropped_in_its_row(self):
        for bars, window in ((lambda: bars_of(assembly), "assembly"), (lambda: self.window._tb_model_row, "main")):
            if window == "assembly":
                assembly = self.open("assembly")
            else:
                self.window.resize(1300, 760)
                self.window.show()
                self.settle()
            start = bars()
            order = lambda: [start.index(bar) for bar in sorted(start, key=lambda bar: bar.x())]
            spot = lambda index, part: int(start[index].x() + part * start[index].width())
            for moved, over, part, wanted in ((2, 0, 0.1, [2, 0, 1, 3]), (2, 1, 0.9, [0, 1, 2, 3]), (0, 3, 0.9, [1, 2, 3, 0]),
                                              (0, 0, 0.1, [1, 2, 3, 0]), (3, 2, 0.3, [1, 3, 2, 0]), (0, 1, 0.2, [0, 1, 3, 2])):
                drag(start[moved], spot(over, part))
                self.assertEqual(order(), wanted, (window, moved, over))
                self.assertEqual(len({bar.y() for bar in start}), 1)
                self.assertEqual([hidden_buttons(bar) for bar in start], [[]] * 4)

    def test_one_section_is_moved(self):
        window = self.open("assembly")
        window._workspace.insertToolBar(bars_of(window)[0], bars_of(window)[2])          # View comes first
        window._workspace.addToolBar(Qt.BottomToolBarArea, bars_of(window)[1])
        self.settle()
        window.hide()
        self.assertEqual(len(self.saves), 1)
        main, tools, views, extra = bars_of(self.open("assembly"))
        self.assertTrue(views.x() < main.x() < extra.x())
        self.assertGreater(tools.y(), main.y() + 100)
        for bar in (main, tools, views, extra):
            self.assertEqual(hidden_buttons(bar), [], bar.windowTitle())

    def test_the_place_is_kept(self):
        for kind in ("assembly", "simulation", "cam"):
            window = self.open(kind)
            bar, space = bars_of(window)[0], window._workspace
            self.assertTrue(bar.isMovable() and bar.isFloatable(), kind)
            window.hide()
            self.assertEqual(self.saves, [], kind)                      # never moved: nothing to keep
            window.show()
            space.addToolBar(Qt.BottomToolBarArea, bar)
            self.settle()
            window.hide()
            self.assertEqual(len(self.saves), 1, kind)
            again = self.open(kind)
            self.assertEqual(again._workspace.toolBarArea(bars_of(again)[0]), Qt.BottomToolBarArea, kind)
            self.assertEqual(hidden_buttons(bars_of(again)[0]), [], kind)
            self.saves.clear()

    def test_a_floating_toolbar_goes_with_its_window(self):
        window = self.open("cam")
        bar, space = bars_of(window)[0], window._workspace
        bar.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint)          # (what Qt does when it is dragged off)
        bar.move(300, 300)
        bar.show()
        self.settle()
        self.assertTrue(bar.isFloating())
        space._fit_toolbars()
        self.assertEqual(hidden_buttons(bar), [])
        window.hide()
        self.assertFalse(bar.isVisible())
        window.show()
        self.assertTrue(bar.isVisible())
        drop(bar, space.mapToGlobal(cad.QPoint(200, space.height() // 2)))
        self.assertTrue(bar.isFloating())
        drop(bar, space.mapToGlobal(cad.QPoint(200, space.height() - 25)))
        self.assertFalse(bar.isFloating())
        self.assertEqual(space.toolBarArea(bar), Qt.BottomToolBarArea)

    def drawing(self, state=None):
        if state is not None:
            self.window._settings["session"]["drawing_layout"] = state
        window = cad.TechnicalDrawingDialog(self.window)
        self.windows.append(window)
        window.resize(1500, 850)
        window.show()
        self.settle()
        return window

    def test_sections_of_the_drawing_window(self):
        window = self.drawing("")
        file, tools, views, dimensions, grid = window.tool_bars
        self.assertEqual(len(self.names(views)), len(window.view_actions))
        self.assertEqual([button.toolTip().split()[0] for button, _full in cad.toolbar_buttons(dimensions)],
                         ["Length", "Radius", "Diameter", "Angle", "More"])
        self.assertTrue(grid.isAncestorOf(window.sp_grid) and grid.isAncestorOf(window.sp_snap))
        self.assertEqual(self.names(grid), ["Snap to Grid"])
        for width in (1900, 1300, 1050):
            window.resize(width, 800)
            self.settle()
            row = window.tool_bars[1:]
            self.assertEqual(len({bar.y() for bar in row}), 1, width)
            self.assertLess(file.y(), tools.y())
            self.assertEqual([bar.x() for bar in row], sorted(bar.x() for bar in row))
            self.assertEqual([hidden_buttons(bar) for bar in window.tool_bars], [[]] * 5, width)

    def test_a_section_of_the_drawing_is_moved(self):
        window = self.drawing("")
        row = window.tool_bars[1:]
        order = lambda: [row.index(bar) for bar in sorted(row, key=lambda bar: bar.x())]
        for moved, over, part, wanted in ((3, 0, 0.1, [3, 0, 1, 2]), (1, 2, 0.9, [3, 0, 2, 1]), (3, 1, 0.9, [0, 2, 1, 3])):
            drag(row[moved], int(row[over].x() + part * row[over].width()))
            self.assertEqual(order(), wanted)
            self.assertEqual([hidden_buttons(bar) for bar in row], [[]] * 4)
        window._workspace.addToolBar(Qt.BottomToolBarArea, window.tb_grid)
        self.settle()
        window.done(0)
        cad.TechnicalDrawingDialog._workspace_state = None
        again = self.drawing(self.window._settings["session"]["drawing_layout"])
        self.assertEqual(again._workspace.toolBarArea(again.tb_grid), Qt.BottomToolBarArea)
        self.assertEqual(again._workspace.toolBarArea(again.tb_place), Qt.TopToolBarArea)
        self.assertLess(again.tb_dimensions.x(), again.tb_place.x())

    def test_a_drawing_layout_of_an_older_version(self):
        """kept while tools, views, dimensions and grid were one toolbar"""
        window = self.drawing(OLD_DRAWING)
        row = window.tool_bars[1:]
        self.assertTrue(all(bar.isVisible() for bar in window.tool_bars))
        self.assertEqual({window._workspace.toolBarArea(bar) for bar in row}, {Qt.BottomToolBarArea})
        self.assertEqual([bar.x() for bar in row], sorted(bar.x() for bar in row))

    def test_motion_tools_fit_too(self):
        window = self.open("assembly")
        window.resize(1250, 800)
        self.settle()
        motion = next(action for action in window.findChildren(cad.QAction) if action.text() == "Motion")
        for tool in ("Joint", "Align"):
            motion.trigger()
            self.settle()
            self.assertEqual([hidden_buttons(bar) for bar in bars_of(window)], [[]] * 4)
            self.assertEqual(self.names(bars_of(window)[1])[0], tool)

    def test_settings_keep_only_texts(self):
        with mock.patch.object(cad.json, "load", return_value={"session": {"window_toolbars": {"cam": "00ff", "x": 3}}}), \
                mock.patch("builtins.open", mock.mock_open(read_data="{}")):
            settings = self.window._load_settings()
        self.assertEqual(settings["session"]["window_toolbars"], {"cam": "00ff"})


if __name__ == "__main__":
    unittest.main()
