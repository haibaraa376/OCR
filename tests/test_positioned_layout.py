import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from openpyxl import Workbook

from positioned_excel import append_positioned
from positioned_text import refine_positioned_text


def box(text, x0, y0, x1, y1, confidence=.99):
    return {"text": text, "confidence": confidence, "x": x0, "y": (y0 + y1) / 2,
            "height": y1 - y0, "bbox": [x0, y0, x1, y1]}


class PositionedLayoutTests(unittest.TestCase):
    def test_visible_rules_make_a_two_column_table_on_a_clipped_page(self):
        image = np.full((660, 500, 3), 255, np.uint8)
        for x in (145, 438):
            cv2.line(image, (x, 4), (x, 657), (20, 20, 20), 2)
        for y in (80, 121, 479):
            cv2.line(image, (0 if y < 150 else 145, y), (438, y), (20, 20, 20), 2)
        items = [box("参考说明", 6, 19, 115, 43), box("故障记录", 176, 18, 338, 46),
                 box("备注一", 5, 175, 119, 205), box("岩芯管：2.95", 174, 155, 355, 185),
                 box("机高：1.30", 174, 206, 360, 236), box("注：核对原记录", 181, 510, 350, 532)]
        workbook = Workbook()
        sheet, = append_positioned(workbook, items, (500, 660), [], source_image=image)
        self.assertEqual(sheet.max_column, 2)
        self.assertEqual(sheet["A1"].value, "参考说明")
        self.assertEqual(sheet["B1"].value, "故障记录")
        self.assertEqual(sheet["B3"].value, "岩芯管：2.95\n机高：1.30")
        self.assertIn("注：核对原记录", [cell.value for row in sheet for cell in row])
        workbook.close()

    def test_confirmed_cover_recovers_title_and_missed_numeric_value(self):
        image = np.full((600, 450, 3), 255, np.uint8)
        items = [box("钻探口志", 85, 110, 360, 180), box("设计孔深", 25, 210, 95, 231),
                 box("工程名称示例", 245, 232, 400, 255), box("钻孔位置草图", 100, 370, 345, 402)]
        enhanced = SimpleNamespace(json={"res": {"rec_texts": ["设计孔深35"], "rec_scores": [.99],
                                "rec_polys": [[[25, 210], [155, 210], [155, 231], [25, 231]]]}})
        ocr = Mock()
        ocr.predict.return_value = [enhanced]
        result = refine_positioned_text(image, items, ocr)
        self.assertIn("钻探日志", [item["text"] for item in result])
        [value] = [item for item in result if item["text"] == "35"]
        self.assertEqual(value["layout_role"], "value")
        self.assertEqual(value["field_review"]["field"], "设计孔深")
        ocr.predict.return_value = []
        ordinary = refine_positioned_text(image, [items[0]], ocr)
        self.assertEqual(ordinary[0]["text"], "钻探口志")

    def test_single_column_prose_keeps_paragraph_boundaries(self):
        prose = ["First paragraph begins and spans the next line.",
                 "The next line belongs with the first paragraph.",
                 "Second paragraph begins after a larger gap.",
                 "The final line stays inside the second paragraph."]
        items = [box(text, 40, y, 410, y + 14) for text, y in zip(prose, (95, 117, 173, 195))]
        workbook = Workbook()
        sheet, = append_positioned(workbook, items, (500, 600), [])
        self.assertEqual(sheet.max_column, 1)
        self.assertEqual(sheet["A1"].value, "\n".join(prose[:2]))
        self.assertEqual(sheet["A2"].value, "\n".join(prose[2:]))
        workbook.close()
