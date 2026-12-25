import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from openpyxl import Workbook

from log_fields import refine_calendar_header, reread_signatures
from scanned_grid import append_scanned_grid, split_crossing_items


def box(text, left, top, right, bottom, score=.99):
    return {"text": text, "confidence": score, "x": left,
            "y": (top + bottom) / 2, "height": bottom - top,
            "bbox": [left, top, right, bottom]}


class LogFieldTests(unittest.TestCase):
    def setUp(self):
        image = np.full((300, 260, 3), 255, np.uint8)
        xs = [10, 58, 106, 162, 242]
        ys = [10, 45, 170, 200, 255]
        bounds = [(0, 0, 1, 3), (0, 3, 2, 4), (1, 0, 2, 1), (1, 1, 2, 2),
                  (1, 2, 2, 3), (2, 0, 3, 2), (2, 2, 3, 3), (2, 3, 3, 4)]
        bounds += [(3, col, 4, col + 1) for col in range(4)]
        cv2.line(image, (10, 79), (106, 79), (0, 0, 0), 2)
        self.grid = image, xs, ys, 3, [list(cell) for cell in bounds]

    def test_year_spans_month_and_day_and_preserves_adjacent_vertical_header(self):
        items = [box("工作时间", 20, 13, 145, 40), box("2021年", 13, 51, 102, 76),
                 box("月日", 19, 145, 99, 165), box("时/分", 109, 86, 150, 130),
                 box("2", 25, 217, 48, 238), box("3", 71, 217, 97, 238)]
        grid, items, date_columns = refine_calendar_header(self.grid, items)
        self.assertEqual(date_columns, {0: "month", 1: "day"})
        workbook = Workbook()
        sheet = append_scanned_grid(workbook, grid, items, "第1页")
        self.assertIn("A2:B2", {str(merge) for merge in sheet.merged_cells.ranges})
        self.assertIn("C2:C3", {str(merge) for merge in sheet.merged_cells.ranges})
        self.assertEqual([sheet[key].value for key in ("A2", "A3", "B3", "A5", "B5")],
                         ["2021年", "月", "日", "2", "3"])
        workbook.close()

    def test_name_stays_together_and_disagreeing_reading_is_a_comment(self):
        item = box("班长：卢红辉", 110, 215, 219, 245, score=.76)
        alternative = SimpleNamespace(json={"res": {"rec_texts": ["班长：卢红军"], "rec_scores": [.98],
                                      "rec_polys": [[[1, 1], [60, 1], [60, 20], [1, 20]]]}})
        ocr = Mock()
        ocr.predict.side_effect = [[alternative], [alternative]]
        items, reviews = reread_signatures(self.grid, [item], ocr)
        items = split_crossing_items(self.grid, items, ocr)
        self.assertEqual(ocr.predict.call_count, 2)
        workbook = Workbook()
        sheet = append_scanned_grid(workbook, self.grid, items, "第1页")
        self.assertEqual(sheet["C4"].value, "班长：卢红辉")
        self.assertIsNone(sheet["D4"].value)
        self.assertEqual(reviews[0]["excel_cell"], "C4")
        self.assertIn("卢红军", sheet["C4"].comment.text)
        workbook.close()
