from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import load_workbook
from zipfile import ZipFile

from image_io import write_image
from template_excel import export_template_excel


class TemplateExcelTests(unittest.TestCase):
    def test_excel_uses_existing_field_assignment_and_embeds_only_section(self):
        image = np.full((600, 400, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "images").mkdir()
            write_image(root / "ref.png", image)
            write_image(root / "images/page.png", image)
            fields = [{"id": "right.section", "name": "柱状剖面", "bbox": [20, 160, 100, 560]},
                      {"id": "right.depth", "name": "层深", "bbox": [104, 160, 180, 560]},
                      {"id": "right.notes", "name": "备注", "bbox": [184, 160, 380, 560]}]
            alignment = {"pages": [{"status": "success", "template_page": 1, "aligned_image": "images/page.png"}]}
            template = {"pages": [{"pdf_page": 1, "image": "ref.png", "fields": fields, "printed_words": []}]}
            recognized = {"pages": [{"fields": [
                {"field_id": "right.section", "source_header": "柱状\n剖面\n1:100", "items": []},
                {"field_id": "right.depth", "items": [{"text_raw": "001.20", "bbox_template": [110, 300, 160, 330]}]},
                {"field_id": "right.notes", "items": [{"text_raw": "同深度记录", "bbox_template": [190, 300, 300, 330]}]}]}]}
            export_template_excel(recognized, alignment, template, root, root)
            workbook = load_workbook(root / "result.xlsx")
            sheet = workbook.active
            values = {c.value: c for row in sheet for c in row if c.value is not None}
            self.assertEqual(values["001.20"].column, 2)
            self.assertEqual(values["同深度记录"].column, 3)
            self.assertEqual(values["001.20"].row, values["同深度记录"].row)
            self.assertEqual(len(sheet._images), 1)
            self.assertEqual(sheet._images[0].anchor._from.col, 0)
            workbook.close()

    def test_template_section_without_source_heading_preserves_text_without_image(self):
        # 模板字段和模板印刷字都不能证明原页存在此列，包括旧识别结果缺少核对记录的情况。
        for source_header in (None, "工作时间时分", "剖面", "柱状", ""):
            with self.subTest(source_header=source_header), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "images").mkdir()
                image = np.full((600, 400, 3), 255, np.uint8)
                write_image(root / "ref.png", image)
                write_image(root / "images/page.png", image)
                field = {"id": "right.section", "name": "柱状剖面", "bbox": [20, 160, 380, 560]}
                template = {"pages": [{"pdf_page": 1, "image": "ref.png", "fields": [field],
                                       "printed_words": [{"text": "柱状剖面", "bbox": [10, 10, 40, 30]}]}]}
                entry = {"field_id": field["id"], "items": [
                    {"text_raw": "13:30", "bbox_template": [30, 300, 90, 330]},
                    {"text_raw": "班长：张三", "bbox_template": [30, 400, 180, 430]}]}
                if source_header is not None:
                    entry["source_header"] = source_header
                recognized = {"pages": [{"fields": [entry]}]}
                alignment = {"pages": [{"status": "success", "template_page": 1,
                                        "aligned_image": "images/page.png"}]}
                export_template_excel(recognized, alignment, template, root, root)
                self.assertFalse(list((root / "images").glob("column_section_*.png")))
                with ZipFile(root / "result.xlsx") as archive:
                    self.assertFalse([n for n in archive.namelist() if n.startswith("xl/media/")])
                workbook = load_workbook(root / "result.xlsx")
                values = [cell.value for row in workbook.active for cell in row]
                self.assertIn("13:30", values)
                self.assertIn("班长：张三", values)
                workbook.close()
