import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import numpy as np
import pymupdf
from openpyxl import load_workbook

from direct_recognize import PageOCR, _append_source_page, text_rows, recognize_image, recognize_pdf
from field_export import export_rows


class DirectRecognizeTests(unittest.TestCase):
    def test_coarse_ruled_grid_preserves_confirmed_column_layout(self):
        from direct_recognize import _table_geometry
        image = np.full((600, 400, 3), 255, np.uint8)
        grid = (image, [20, 80, 140, 210, 300], [20, 60, 100, 560], 0, [])
        table = {"columns": [20, 80, 140, 210, 300], "body_top": 100}
        with patch("scanned_grid.detect_scanned_grid", return_value=grid), \
             patch("table_excel.detect_column_table", return_value=table):
            self.assertEqual(_table_geometry(image), (None, table))
        with patch("scanned_grid.detect_scanned_grid", return_value=grid), \
             patch("table_excel.detect_column_table", return_value=None):
            self.assertIs(_table_geometry(image)[0], grid)

    def test_page_rotation_requires_confidence_or_text_geometry(self):
        image = np.full((100, 180, 3), 255, np.uint8)
        model = SimpleNamespace(json={"res": {"label_names": ["90"], "scores": [.94]}})
        pipeline = SimpleNamespace(predict=lambda image: [])
        ocr = PageOCR(pipeline)
        ocr._orientation_model = SimpleNamespace(predict=lambda image: [model])
        rotated, angle, _ = ocr.orient_page(image)
        self.assertEqual((rotated.shape[:2], angle), ((180, 100), 90))
        model.json["res"]["scores"] = [.80]
        rotated, angle, _ = ocr.orient_page(image)
        self.assertEqual((rotated.shape[:2], angle), ((100, 180), 0))

    def test_default_and_legacy_image_commands(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "测试.jpg"
            image.touch()
            (root / "templates").mkdir()
            (root / "templates" / "log.pdf").touch()
            for options in ([], ["--no-template"]):
                with self.subTest(options=options), \
                     patch.object(sys, "argv", ["main.py", "--image", str(image), *options]), \
                     patch.object(main, "ROOT", root), \
                     patch("direct_recognize.recognize_image") as direct:
                    main.main()
                    direct.assert_called_once_with(image, root / "output" / "无模板测试" / image.stem)

    def test_open_excel_fails_before_recognition(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "测试.jpg"
            image.touch()
            (root / "result.xlsx").touch()
            with patch.object(sys, "argv", ["main.py", "--image", str(image), "--no-template", "--output", str(root)]), \
                 patch.object(Path, "open", side_effect=PermissionError), \
                 patch("direct_recognize.recognize_image") as direct, \
                 self.assertRaises(SystemExit) as error:
                main.main()
            self.assertEqual(error.exception.code, 2)
            direct.assert_not_called()

    def test_excel_only_preserves_existing_json_and_word(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("result.json", "fields.json", "result.docx"):
                (root / name).write_bytes(b"original")
            with patch("direct_recognize.read_image", return_value=np.full((50, 50, 3), 255, np.uint8)), \
                 patch("paddleocr.PaddleOCR") as model, patch("direct_recognize.write_image"):
                model.return_value.predict.return_value = []
                recognize_image("not-used.jpg", root, excel_only=True)
            for name in ("result.json", "fields.json", "result.docx"):
                self.assertEqual((root / name).read_bytes(), b"original")

    def test_reading_order_and_text_values(self):
        rows = text_rows([
            {"text": "001", "x": 90, "y": 40, "height": 10},
            {"text": "=1+1", "x": 80, "y": 10, "height": 10},
            {"text": "名称", "x": 10, "y": 12, "height": 10}])
        self.assertEqual(rows, [["名称", "=1+1"], ["001"]])
        with tempfile.TemporaryDirectory() as folder:
            export_rows(rows, folder)
            self.assertEqual(json.loads((Path(folder) / "result.json").read_text(encoding="utf-8")), rows)
            workbook = load_workbook(Path(folder) / "result.xlsx")
            self.assertEqual(workbook.active["B1"].value, "=1+1")
            self.assertEqual(workbook.active["B1"].data_type, "s")
            self.assertEqual(workbook.active["A2"].value, "001")
            workbook.close()

    def test_empty_recognition_still_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("direct_recognize.read_image", return_value=np.full((50, 50, 3), 255, np.uint8)), \
                 patch("paddleocr.PaddleOCR") as model, patch("direct_recognize.write_image"):
                model.return_value.predict.return_value = []
                self.assertEqual(recognize_image("not-used.jpg", folder), [])
            self.assertEqual(json.loads((Path(folder) / "result.json").read_text(encoding="utf-8")), [])
            self.assertTrue((Path(folder) / "result.docx").is_file())

    def test_mixed_spread_keeps_the_page_with_a_detected_table(self):
        from openpyxl import Workbook

        image = np.full((220, 400, 3), 255, np.uint8)
        prediction = SimpleNamespace(json={"res": {
            "rec_texts": ["示例"] * 8,
            "rec_polys": [[[x, y], [x + 28, y], [x + 28, y + 12], [x, y + 12]]
                          for x in (35, 260) for y in (40, 70, 100, 130)]}})
        workbook = Workbook()
        workbook.remove(workbook.active)
        table = {"image": image[:, :180], "columns": [0, 90, 180], "body_top": 40,
                 "data": [[], []], "figures": [], "review": {}}
        with tempfile.TemporaryDirectory() as folder, \
                patch("direct_recognize._table_geometry", side_effect=[(None, table), (None, None), (None, None)]), \
                patch("table_excel.recognize_tables", return_value=[]) as recognize, \
                patch("direct_recognize._create_ocr") as create:
            ocr = create.return_value
            ocr.predict.side_effect = [[prediction], [], []]
            _, reports = _append_source_page(workbook, image, ocr, Path(folder), 1)
            recognize.assert_called_once_with([table], ocr, Path(folder), first_page=1)
        self.assertEqual(workbook.sheetnames, ["左页", "右页"])
        self.assertEqual(workbook["左页"].max_column, 2)
        self.assertEqual([report["sheet"] for report in reports], ["左页", "右页"])
        workbook.close()

    def test_picture_and_pdf_both_reread_the_same_handwritten_cell(self):
        image = np.full((300, 240, 3), 255, np.uint8)
        xs, ys = [10, 110, 220], [15, 65, 125, 185]
        bounds = [(row, col, row + 1, col + 1) for row in range(3) for col in range(2)]
        grid = image, xs, ys, 1, bounds

        def prediction(values):
            return SimpleNamespace(json={"res": {
                "rec_texts": [text for text, _, _, _ in values],
                "rec_scores": [score for _, _, _, score in values],
                "rec_polys": [[[x, y], [x+32, y], [x+32, y+18], [x, y+18]]
                              for _, x, y, _ in values]}})

        def predict(value):
            if isinstance(value, list):
                return [prediction([("8:30", 16, 16, .99)]) for _ in value]
            return [prediction([("时/分", 20, 25, .99), ("830", 25, 80, .74)])]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pdf = root / "source.pdf"
            with pymupdf.open() as document:
                document.new_page()
                document.save(pdf)
            with patch("direct_recognize.read_image", return_value=image), \
                 patch("pdf_input.render_page", return_value=image), \
                 patch("scanned_grid.detect_scanned_grid", return_value=grid), \
                 patch("direct_recognize._create_ocr") as create_ocr:
                create_ocr.return_value.predict.side_effect = predict
                recognize_image("source.jpg", root / "photo")
                recognize_pdf(pdf, root / "pdf")
            for output in (root / "photo", root / "pdf"):
                workbook = load_workbook(output / "result.xlsx")
                self.assertEqual(workbook.active["A2"].value, "8:30")
                self.assertIn("830", workbook.active["A2"].comment.text)
                workbook.close()
                report = json.loads((output / "ocr_review.json").read_text(encoding="utf-8"))
                self.assertEqual(report["pages"][0]["cells"][0]["selected"], "8:30")


if __name__ == "__main__":
    unittest.main()
