"""Toolbars of all windows: they can be moved, keep their place, and show all their buttons in a narrow window."""
import base64
import sys
import unittest
import unittest.mock as mock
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


def hidden_buttons(toolbar):
    """what is behind the arrow at the end of a toolbar"""
    return [button.toolTip() for button, _full in cad.toolbar_buttons(toolbar)
            if not button.isVisible() or button.mapTo(toolbar, cad.QPoint(button.width(), 0)).x() > toolbar.width()]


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


class WindowToolbars(ToolbarCase):
    def test_the_place_is_kept(self):
        for kind in ("assembly", "simulation", "cam"):
            window = self.open(kind)
            bar, space = window._toolbar, window._workspace
            self.assertTrue(bar.isMovable() and bar.isFloatable(), kind)
            window.hide()
            self.assertEqual(self.saves, [], kind)                      # never moved: nothing to keep
            window.show()
            space.addToolBar(Qt.BottomToolBarArea, bar)
            self.settle()
            window.hide()
            self.assertEqual(len(self.saves), 1, kind)
            again = self.open(kind)
            self.assertEqual(again._workspace.toolBarArea(again._toolbar), Qt.BottomToolBarArea, kind)
            self.assertEqual(hidden_buttons(again._toolbar), [], kind)
            self.saves.clear()

    def test_a_floating_toolbar_goes_with_its_window(self):
        window = self.open("cam")
        bar, space = window._toolbar, window._workspace
        bar.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint)          # (what Qt does when it is dragged off)
        bar.move(300, 300)
        bar.show()
        self.settle()
        self.assertTrue(bar.isFloating())
        space._fit()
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

    def test_motion_tools_fit_too(self):
        window = self.open("assembly")
        window.resize(1250, 800)
        self.settle()
        motion = next(action for action in window.findChildren(cad.QAction) if action.text() == "Motion")
        for _ in range(2):
            motion.trigger()
            self.settle()
            self.assertEqual(hidden_buttons(window._toolbar), [])

    def test_settings_keep_only_texts(self):
        with mock.patch.object(cad.json, "load", return_value={"session": {"window_toolbars": {"cam": "00ff", "x": 3}}}), \
                mock.patch("builtins.open", mock.mock_open(read_data="{}")):
            settings = self.window._load_settings()
        self.assertEqual(settings["session"]["window_toolbars"], {"cam": "00ff"})


if __name__ == "__main__":
    unittest.main()
