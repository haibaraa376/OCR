import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np
from openpyxl import load_workbook

from direct_recognize import text_rows, recognize_image
from field_export import export_rows


class DirectRecognizeTests(unittest.TestCase):
    def test_image_mode_bypasses_template_loading(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "测试.jpg"
            image.touch()
            (root / "templates").mkdir()
            (root / "templates" / "log.pdf").touch()
            for options in (["--no-template"],):
                with self.subTest(options=options), \
                     patch.object(sys, "argv", ["main.py", "--image", str(image), *options]), \
                     patch.object(main, "ROOT", root), \
                     patch.object(main, "build_template") as template, \
                     patch.object(main, "run_alignment") as alignment, \
                     patch("direct_recognize.recognize_image") as direct:
                    main.main()
                    direct.assert_called_once_with(image, root / "output" / "无模板测试" / image.stem)
                    template.assert_not_called()
                    alignment.assert_not_called()

    def test_default_template_outputs_are_separated_from_no_template(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "templates").mkdir()
            pdf = root / "templates" / "log.pdf"
            pdf.touch()
            for source in ("--image", "--pdf"):
                image = root / ("测试.jpg" if source == "--image" else "测试.pdf")
                image.touch()
                output = root / "output" / "有模板测试" / image.stem
                output.mkdir(parents=True, exist_ok=True)
                options = ["--template", str(pdf)] if source == "--image" else []
                with self.subTest(source=source), \
                     patch.object(sys, "argv", ["main.py", source, str(image), *options]), \
                     patch.object(main, "ROOT", root), \
                     patch.object(main, "build_template", return_value={}), \
                     patch.object(main, "run_alignment", return_value={"pages": []}), \
                     patch.object(main, "run_pdf_alignment", return_value={"pages": []}), \
                     patch.object(main, "recognize", return_value={"pages": []}), \
                     patch.object(main, "export_fields") as fields, \
                     patch.object(main, "export_word"), \
                     patch.object(main, "export_template_excel"), \
                     patch("direct_recognize.recognize_image"):
                    main.main()
                    fields.assert_called_once_with({"pages": []}, output)

    def test_explicit_template_uses_template_coordinates_for_excel(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, pdf, output = root / "测试.jpg", root / "template.pdf", root / "out"
            image.touch()
            pdf.touch()
            output.mkdir()
            with patch.object(sys, "argv", ["main.py", "--image", str(image), "--template", str(pdf), "--output", str(output)]), \
                 patch.object(main, "build_template", return_value={}), \
                 patch.object(main, "run_alignment", return_value={"pages": []}), \
                 patch.object(main, "recognize", return_value={"pages": []}), \
                 patch.object(main, "export_fields"), patch.object(main, "export_word"), \
                 patch.object(main, "export_template_excel") as excel, \
                 patch("direct_recognize.recognize_image") as direct:
                main.main()
                excel.assert_called_once_with({"pages": []}, {"pages": []}, {}, pdf.parent, output)
                direct.assert_not_called()

    def test_auto_template_classification_uses_match_result(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "测试.jpg"
            image.touch()
            (root / "templates").mkdir()
            pdf = root / "templates" / "log.pdf"
            pdf.touch()
            for matched in (True, False):
                alignment = {"pages": [{"side": "left", "status": "success" if matched else "failed",
                                        "line_overlap": .8, "template_page": 3, "reason": "不匹配"}]}
                output = root / "output" / ("有模板测试" if matched else "无模板测试") / image.stem
                output.mkdir(parents=True, exist_ok=True)
                with self.subTest(matched=matched), \
                     patch.object(sys, "argv", ["main.py", "--image", str(image)]), \
                     patch.object(main, "ROOT", root), \
                     patch.object(main, "build_template", return_value={}), \
                     patch.object(main, "run_alignment", return_value=alignment) as probe, \
                     patch.object(main, "save_alignment"), \
                     patch.object(main, "recognize", return_value={"pages": []}), \
                     patch.object(main, "export_fields"), patch.object(main, "export_word"), \
                     patch.object(main, "export_template_excel") as excel, \
                     patch("direct_recognize.recognize_image") as direct:
                    main.main()
                    probe.assert_called_once_with(image, {}, pdf.parent, root / "output", persist=False)
                    if matched:
                        excel.assert_called_once_with({"pages": []}, alignment, {}, pdf.parent, output)
                        direct.assert_not_called()
                    else:
                        direct.assert_called_once_with(image, output)
                        excel.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
