import unittest

import cv2
import numpy as np
from openpyxl import Workbook

from scanned_grid import append_scanned_grid, detect_scanned_grid


class ScannedGridTests(unittest.TestCase):
    def test_reuses_printed_rows_columns_and_merged_note_area(self):
        image = np.full((1200, 800, 3), 255, np.uint8)
        xs = [60, 135, 210, 285, 360, 430, 740]
        ys = list(range(220, 1061, 42))
        for x in xs:
            cv2.line(image, (x, 120), (x, ys[-1]), (0, 0, 0), 2)
        cv2.line(image, (xs[0], 120), (xs[-1], 120), (0, 0, 0), 2)
        for y in ys:
            right = xs[-1] if y in (ys[0], ys[-1]) else xs[-2]
            cv2.line(image, (xs[0], y), (right, y), (0, 0, 0), 2)

        grid = detect_scanned_grid(image)
        self.assertIsNotNone(grid)
        self.assertEqual(len(grid[1]), len(xs))
        self.assertEqual(len(grid[2]), len(ys) + 1)

        def entry(text, x, y):
            return {"text": text, "x": x, "y": y, "height": 12, "bbox": [x, y - 6, x + 20, y + 6]}

        workbook = Workbook()
        append_scanned_grid(workbook, grid, [entry("001.20", 80, 240), entry("2.30", 165, 244),
                                             entry("记录", 445, 290)], "第1页")
        sheet = workbook["第1页"]
        self.assertEqual(sheet["A2"].value, "001.20")
        self.assertEqual(sheet["B2"].value, "2.30")
        self.assertIn("F2:F21", {str(merged) for merged in sheet.merged_cells.ranges})
        self.assertIn("记录", sheet["F2"].value)
        workbook.close()
