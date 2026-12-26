"""Setup sheet of the CAM add-on (simplecad_cam_sheet.py). The numbers are worked out by hand from the plate of
test_cam_window: 80 x 50 x 12 mm, in a stock of 100 x 70 x 13 mm (10 mm at the sides, 1 mm above)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cam_window as base  # noqa: E402  (sets the application up)

import numpy as np  # noqa: E402
from PyQt5.QtGui import QDesktopServices  # noqa: E402
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import simplecad_cam_gcode as gcode  # noqa: E402
import simplecad_cam_sheet as sheets  # noqa: E402

cam = base.cam


def texts_of(sheet):
    """(all texts of the sheet in their order, number of pages)"""
    said, write = [], sheets._Page.text
    def text(page, x, y, width, words, *args, **kwargs):
        said.append(words)
        return write(page, x, y, width, words, *args, **kwargs)
    with mock.patch.object(sheets._Page, "text", text):
        _data, pages = sheets.sheet_pdf(sheet)
    return said, pages


def plate_job(**output):
    """Face and Pocket with T7, Drill with T21, Profile with T7 again"""
    job = base.job_of(base.plate())
    job["material"] = "MDF"
    job["output"].update(output)
    geometry = base.paths.PartGeometry(job)
    body = job["components"][0]["bodies"][0]
    floor = next(k for k in range(len(body["faces"]))
                 if abs(cam.face_signature(body, k)[2] - 6) < 1e-3 and cam.face_signature(body, k)[5] > 0.99)
    base.add(job, "face", "flat-6")
    base.add(job, "pocket", "flat-6", [geometry.face_ref("Plate", 0, floor)])
    base.add(job, "drill", "drill-5", [base.hole(x, y) for x, y in base.HOLES])
    base.add(job, "profile", "flat-6", [{"kind": "outline"}], tabs={"count": 4, "width": 6, "height": 2})
    for op, name in zip(job["operations"], ("Top", "Hollow", "Holes", "Outline")):
        op["name"] = name
    return job


def sheet_of(job, files=None, **more):
    result = cam.calculate(cam.job_state(job), stage="check", title="Plate")
    return sheets.new_sheet(job, result["programs"], result["geometry"], result["op_times"], **{"title": "Plate", **more},
                            files=files, seconds=result["time"]), result


class SheetCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_rows_say_what_the_programs_do(self):
        for split in ("tool", "pause"):
            sheet, result = sheet_of(plate_job(split=split))
            rows = sheet["rows"]
            self.assertEqual([row["program"] for row in rows], [0, 1, 2] if split == "tool" else [0, 0, 0])
            self.assertEqual([row["tool"]["number"] for row in rows], [7, 21, 7])
            self.assertEqual([row["operations"] for row in rows], [["Top", "Hollow"], ["Holes"], ["Outline"]])
            # 1 mm above the part is milled off by the first tool; zero is on top of the raw stock
            self.assertEqual([row["faced"] for row in rows], [False, True, True])
            np.testing.assert_allclose([row["surface"] for row in rows], [0.0, -1.0, -1.0], atol=1e-6)
            self.assertAlmostEqual(rows[0]["lowest"], -7.0, places=3)      # the floor of the pocket
            for row in rows:
                self.assertAlmostEqual(row["below"], max(0.0, -13.0 - row["lowest"]), places=6)
                self.assertAlmostEqual(row["reach"], -row["lowest"], places=6)
            self.assertAlmostEqual(sum(row["seconds"] for row in rows), sum(result["op_times"].values()), places=6)
            # and the G-code itself says the same
            moves = [gcode.interpret(program["text"]).moves for program in result["programs"]]
            for index in range(len(moves)):
                mine = [row for row in rows if row["program"] == index]
                cutting = [move for move in moves[index] if move[0] != 0]
                self.assertAlmostEqual(min(row["lowest"] for row in mine), min(m[2][2] for m in cutting), places=3)
                self.assertEqual(max(row["feed"] for row in mine), max(m[4] for m in cutting))
                self.assertEqual({speed for row in mine for speed in row["speeds"]}, {m[5] for m in cutting})

    def test_page_names_files_zero_and_the_milled_surface(self):
        sheet, _result = sheet_of(plate_job(), ["plate_1_T7.nc", "plate_2_T21.nc", "plate_3_T7.nc"],
                                  warnings=["Holes: something to think of"])
        said, pages = texts_of(sheet)
        self.assertEqual(pages, 1)
        whole = "\n".join(said)
        for text in ("Setup sheet — Plate", "MDF", "100.00 × 70.00 × 13.00 mm", "80.00 × 50.00 × 12.00 mm",
                     "Z zero, for EVERY tool", "The top of the raw stock, before any milling",
                     "plate_1_T7.nc", "plate_2_T21.nc", "plate_3_T7.nc", "−1.00, milled",
                     "From No. 2 (T21) on, the top of the stock has been milled away. If you touch the new surface, set Z to "
                     "−1.00, NOT to 0.", "Warnings of the check (1)", "Holes: something to think of",
                     "NO clamp or screw in the orange area. ", "Anywhere else: none higher than 10 mm",
                     "Dry run"):
            self.assertIn(text, whole)
        self.assertNotIn("not written yet", whole)
        self.assertNotIn("M0", whole)

    def test_page_of_one_program_with_pauses(self):
        job = plate_job(split="pause")
        job["setup"]["origin"].update(x="centre", y="back", z="bottom")
        said, _pages = texts_of(sheet_of(job)[0])
        whole = "\n".join(said)
        for text in ("G-code not written yet", "same file, after stop (M0)", "GRBL does not let you jog during M0",
                     "The underside of the stock, where it lies on the table. The top of the raw stock is Z 13.00",
                     "X middle, Y back edge of the stock", "12.00, milled", "set Z to 12.00, NOT to 0."):
            self.assertIn(text, whole)

    def test_one_tool_needs_no_words_about_the_next(self):
        job = base.job_of(base.plate())
        base.add(job, "profile", "flat-6", [{"kind": "outline"}])
        said, _pages = texts_of(sheet_of(job, ["plate.nc"])[0])
        whole = "\n".join(said)
        self.assertNotIn("EVERY tool", whole)
        self.assertNotIn("SAME height", whole)
        self.assertIn("Warnings of the check: none", whole)

    def test_the_end_of_a_long_file_name_can_be_read(self):
        """It has no spaces to wrap at, and only its end tells the files apart"""
        names = [f"Bracket_left_side_of_the_machine_rev_B_{k}_T7.nc" for k in (1, 2, 3)]
        sheet, _result = sheet_of(plate_job(), names)
        heights, draw = {}, sheets._Page.text
        def seen(page, x, y, width, words, *args, **kwargs):
            heights[words] = draw(page, x, y, width, words, *args, **kwargs)
            if words in names:                      # all of it lies inside its column
                metrics, lines = sheets.QFontMetricsF(page.font(7.5), page.writer), page.fitted(words, width, 7.5).split("\n")
                self.assertEqual("".join(lines), words)
                self.assertTrue(all(metrics.horizontalAdvance(line) <= width * sheets.MM for line in lines), lines)
            self.assertEqual(page.fitted("milled Hollow", 20.0, 7.5), "milled Hollow")   # other words stay whole
            return heights[words]
        with mock.patch.object(sheets._Page, "text", seen):
            sheets.sheet_pdf(sheet)
        self.assertTrue(all(heights[name] > 1.8 * heights["MDF"] * 7.5 / 8.5 for name in names))

    def test_every_speed_of_a_tool(self):
        job = base.job_of(base.plate())
        base.add(job, "face", "flat-6", speed=9000.0)
        base.add(job, "profile", "flat-6", [{"kind": "outline"}], speed=8000.0)
        sheet, result = sheet_of(job)
        self.assertEqual(sheet["rows"][0]["speeds"], [9000, 8000])
        self.assertTrue(all(f"S{speed}" in result["programs"][0]["text"] for speed in (9000, 8000)))
        whole = "\n".join(texts_of(sheet)[0])
        self.assertIn("9000 / 8000", whole)
        self.assertRegex(whole, r"\(9000 rpm\), .*\(8000 rpm\)")

    def test_clamps_stay_out_of_the_way_of_the_holder(self):
        job = base.job_of(base.plate())
        base.add(job, "profile", "flat-6", [{"kind": "outline"}])
        tool = job["tools"][0]
        said = {}
        for length in (60.0, 20.0, 14.0):
            tool["length"] = length
            sheet, _result = sheet_of(job)
            said[length] = "\n".join(texts_of(sheet)[0])
            self.assertIn("NO clamp or screw in the orange area", said[length])
        reach = sheet["rows"][0]["reach"]           # 13 mm of stock and a little of the board
        self.assertTrue(13.0 < reach < 14.0, reach)
        self.assertNotIn("where the holder comes down", said[60.0])
        self.assertIn("Within 20 mm of it, where the holder comes down: none higher than 5 mm above", said[20.0])
        self.assertIn("none that is higher than the stock", said[14.0])
        self.assertIn("14 mm; 15 to stay above the raw stock", said[14.0])

    def test_very_many_operations_and_a_very_narrow_stock(self):
        sheet, _result = sheet_of(plate_job(), title="Plate " * 40)
        sheet["rows"][1]["operations"] = [f"Drill the holes of row {k}" for k in range(100)]
        sheet["rows"][1]["speeds"] = [5000] * 100
        said, pages = texts_of(sheet)
        self.assertIn("and 90 more", "\n".join(said))
        self.assertLessEqual(pages, 2)
        job, sizes = base.job_of(base.m3.Manifold.cube([3.0, 1500.0, 41.0])), []
        base.add(job, "profile", "flat-6", [{"kind": "outline"}], side="on", lead=0.0)
        job["setup"]["stock"]["margin"] = [0.0] * 6
        geometry, front = base.paths.PartGeometry(job), sheets._from_front
        def seen(*args):
            sizes.append(args[-2:])
            return front(*args)
        sheet["geometry"] = geometry
        with mock.patch.object(sheets, "_from_front", seen):
            sheets.sheet_pdf(sheet)
        self.assertLessEqual(max(sizes[0]), 1400)

    def test_long_lists_go_on_over_further_pages(self):
        sheet, _result = sheet_of(plate_job(), warnings=[f"Warning {k} " + "with many words " * 20 for k in range(40)])
        said, pages = texts_of(sheet)
        self.assertGreater(pages, 1)
        whole = "\n".join(said)
        self.assertTrue(all(f"Warning {k} " in whole for k in range(40)))
        self.assertEqual([f"Page {k}" in said for k in range(1, pages + 2)], [True] * pages + [False])

    def test_the_area_of_the_tools(self):
        """Orange is where the tool passes low: around the outline by the radius on both sides, nothing outside"""
        job = base.job_of(base.plate())
        base.add(job, "profile", "flat-6", [{"kind": "outline"}], lead=0.0)
        sheet, _result = sheet_of(job)
        low, high = sheets._reach_of(sheets._swept(sheet))
        # (approach included: it stays within the 10 mm of the stock, else the travel would say so)
        self.assertTrue((low <= [-5.99, -5.99]).all() and (high >= [85.99, 55.99]).all(), (low, high))
        self.assertTrue((low > [-13, -13]).all() and (high < [93, 63]).all(), (low, high))

    def test_places_of_the_zero_point_and_shapes(self):
        """No place of the zero point and no shape of the stock leaves the page or fails"""
        m3 = base.m3
        for size, origin in (((300, 24, 4), {"x": "right", "y": "back"}), ((24, 300, 4), {"y": "back"}),
                             ((40, 30, 60), {"z": "bottom"}),
                             ((40, 30, 20), {"x": "point", "y": "point", "z": "point", "point": [500., -300., 200.]})):
            job = base.job_of(m3.Manifold.cube(list(size)))
            job["machine"] = base.copy.deepcopy(cam.LIBRARY["machines"][-1])
            job["setup"]["origin"].update(origin)
            base.add(job, "profile", "flat-6", [{"kind": "outline"}])
            sheet, spots, text = sheet_of(job)[0], [], sheets._Page.text
            def seen(page, x, y, width, words, *args, **kwargs):
                spots.append((x, y, words))
                return text(page, x, y, width, words, *args, **kwargs)
            with mock.patch.object(sheets._Page, "text", seen):
                self.assertEqual(sheets.sheet_pdf(sheet)[1], 1)
            head = next(y for _x, y, words in spots if words.startswith("From above"))
            for x, y, words in spots:
                self.assertTrue(sheets.MARGIN - 1 <= x < 200 and sheets.MARGIN <= y < 290, (size, words, x, y))
                if words in ("X", "Y", "Z 0"):
                    self.assertGreater(y, head + 2, (size, words))
                    self.assertLess(x + 3, 210 - 12 - 62, (size, words))   # not in the texts beside the drawing

    def test_a_file_is_replaced_as_a_whole_or_not_at_all(self):
        sheet, _result = sheet_of(plate_job())
        with base.tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plate_setup.pdf")
            self.assertEqual(sheets.write_sheet(path, sheet), 1)
            first = Path(path).read_bytes()
            self.assertTrue(first.startswith(b"%PDF") and first.rstrip().endswith(b"%%EOF"))
            with mock.patch.object(os, "replace", side_effect=PermissionError(13, "in use")):
                self.assertRaises(PermissionError, sheets.write_sheet, path, sheet)
            self.assertEqual(Path(path).read_bytes(), first)
            self.assertEqual(os.listdir(folder), ["plate_setup.pdf"])


class SheetWindowCase(unittest.TestCase):
    setUpClass = classmethod(base.WindowCase.setUpClass.__func__)
    for _name in ("setUp", "discard", "import_plate", "look", "wait", "four_operations", "export", "type"):
        locals()[_name] = getattr(base.WindowCase, _name)
    del _name

    def there(self):
        return sorted(name for name in os.listdir(self.folder) if name.startswith("plate"))

    def test_export_writes_the_sheet_beside_the_files(self):
        self.four_operations()
        dialog, seen = self.dialog, []
        with mock.patch.object(sheets, "write_sheet", side_effect=lambda path, sheet: seen.append((path, sheet))):
            files = self.export()
        path, sheet = seen[0]
        self.assertEqual(path, os.path.join(self.folder, "plate_setup.pdf"))
        self.assertEqual(sheet["files"], files)
        self.assertEqual(sheet["seconds"], dialog._time)
        # every warning of the window stands on it, one text once, with the names of its operations
        warnings = [item for item in dialog._shown_issues if item["severity"] == "warning"]
        for item in warnings:
            self.assertTrue(any(dialog._work_text(item["text"]) in text for text in sheet["warnings"]), item)
        self.assertEqual(len(sheet["warnings"]), len({item["text"] for item in warnings}))
        self.assertIn("plate_setup.pdf", self.boxes.said[-1][2])
        self.export()                                                   # really, and again over the old one
        self.assertIn("plate_setup.pdf", self.there())

    def test_export_without_the_sheet(self):
        self.four_operations()
        dialog = self.dialog
        self.export()
        os.remove(os.path.join(self.folder, "plate_setup.pdf"))
        key = dialog._program_key()
        dialog._select("machine")
        dialog.forms["machine"].fields["sheet"][1].setChecked(False)
        self.assertIs(dialog.job["output"]["sheet"], False)
        self.assertEqual(dialog._program_key(), key)                    # the G-code is not outdated by that
        self.export()
        self.assertNotIn("plate_setup.pdf", self.there())
        Path(self.folder, "plate_setup.pdf").write_bytes(b"old")
        self.export()
        self.assertIn("EARLIER export", self.boxes.said[-1][2])
        dialog.act_undo.trigger()
        self.assertIs(dialog.job["output"]["sheet"], True)
        # and it is kept in the project; jobs of older versions get a sheet
        data = cam.job_to_data(dialog.job)
        self.assertIs(cam.job_from_data(data)["output"]["sheet"], True)
        data["output"]["sheet"] = False
        self.assertIs(cam.job_from_data(data)["output"]["sheet"], False)
        del data["output"]["sheet"]
        self.assertIs(cam.job_from_data(data)["output"]["sheet"], True)

    def test_a_locked_sheet_does_not_stop_the_gcode(self):
        self.four_operations()
        Path(self.folder, "plate_setup.pdf").write_bytes(b"old")
        with mock.patch.object(sheets, "write_sheet", side_effect=PermissionError(13, "in use")):
            files = self.export()
        self.assertEqual(len(files), 3)
        kind, _title, text = self.boxes.said[-1]
        self.assertEqual(kind, "warning")
        self.assertIn("setup sheet is NOT", text)
        self.assertIn("OLD: do not use it", text)
        self.assertIn("not the setup sheet", self.dialog.status.text())

    def test_a_foreign_file_is_asked_for(self):
        self.four_operations()
        Path(self.folder, "plate_setup.pdf").write_bytes(b"mine")
        self.boxes.answers["Export G-code"] = QMessageBox.Yes
        asked = []
        def no(_parent, _title, text, *_args):
            asked.append(text)
            return QMessageBox.No
        with mock.patch.object(QMessageBox, "question", no):
            self.assertEqual(self.export(), [])
        self.assertIn("plate_setup.pdf", asked[0])
        self.assertEqual(Path(self.folder, "plate_setup.pdf").read_bytes(), b"mine")

    def test_whatever_fails_in_the_drawing_is_said(self):
        self.four_operations()
        with mock.patch.object(sheets, "write_sheet", side_effect=ValueError("strange")):
            files = self.export()
        self.assertEqual(len(files), 3)
        self.assertIn("could not be drawn (ValueError: strange)", self.boxes.said[-1][2])
        self.assertIn(files[0], self.boxes.said[-1][2])

    def test_files_that_are_gone_are_not_named(self):
        self.four_operations()
        files = self.export()
        self.assertEqual(self.sheet()[0][0]["files"], files)
        with mock.patch.object(cam, "write_programs", side_effect=OSError("disk full")):
            self.export()
        self.assertIsNone(self.sheet()[0][0]["files"])
        files = self.export()
        os.remove(os.path.join(self.folder, files[1]))
        self.assertIsNone(self.sheet()[0][0]["files"])

    def test_a_name_without_its_ending_is_asked_for(self):
        self.four_operations()
        Path(self.folder, "only.pdf").write_bytes(b"mine")
        with mock.patch.object(QMessageBox, "question", lambda *_args: QMessageBox.No):
            self.assertEqual(self.sheet("only"), ([], []))
        self.assertEqual(Path(self.folder, "only.pdf").read_bytes(), b"mine")

    def sheet(self, name="only.pdf"):
        """The button of the toolbar; returns (sheets that were written, files that were opened)"""
        written, opened, write = [], [], sheets.write_sheet
        def keep(path, sheet):
            written.append(sheet)
            return write(path, sheet)
        with mock.patch.object(QFileDialog, "getSaveFileName",
                               staticmethod(lambda *a, **k: (name and os.path.join(self.folder, name), ""))), \
                mock.patch.object(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())), \
                mock.patch.object(sheets, "write_sheet", keep):
            self.dialog.act_sheet.trigger()
            self.wait()
        return written, opened

    def test_the_sheet_alone(self):
        self.four_operations()
        written, opened = self.sheet("only")
        self.assertEqual(opened, [os.path.join(self.folder, "only.pdf")])
        self.assertTrue(os.path.getsize(opened[0]) > 1000)
        self.assertIsNone(written[0]["files"])                          # there is no G-code yet
        self.assertFalse([name for name in os.listdir(self.folder) if name.endswith(".nc")])
        files = self.export()
        self.assertEqual(self.sheet()[0][0]["files"], files)
        # after a change the files are not those of the job any more
        self.dialog._select("stock")
        self.type(self.dialog.forms["stock"].fields["setup.retract"][1], "3")
        self.assertIsNone(self.sheet()[0][0]["files"])
        self.assertEqual(self.sheet("")[0], [])                         # cancelled
        self.assertIn("not written", self.dialog.status.text())

    def test_no_sheet_for_a_job_with_errors(self):
        self.four_operations()
        self.dialog.job["machine"]["travel"] = [50.0, 50.0, 40.0]
        self.assertEqual(self.sheet(), ([], []))
        self.assertEqual(self.boxes.said[-1][:2], ("critical", "Setup sheet not written"))


if __name__ == "__main__":
    unittest.main()
