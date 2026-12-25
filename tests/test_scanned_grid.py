import unittest

import cv2
import numpy as np
from openpyxl import Workbook

from scanned_grid import append_scanned_grid, detect_scanned_grid, table_spans_center


class ScannedGridTests(unittest.TestCase):
    def test_heading_blocks_read_down_then_across(self):
        from scanned_grid import _heading_lines

        def item(value, x, y):
            return dict(text=value, x=x, y=y, height=16, bbox=[x,y-8,x+44,y+8])

        boxes = [item("第一",10,20),item("第二",10,40),item("另一栏",100,30)]
        self.assertEqual(_heading_lines(boxes),["第一","第二","另一栏"])

    def test_paired_forms_detect_partial_right_rows_and_short_header_rule(self):
        from scanned_grid import paired_grids
        image = np.full((900, 1480, 3), 255, np.uint8)
        ink = (20,20,20)
        for left in (70,790):
            for x in (0,100,240,400,600):
                cv2.line(image,(left+x,80),(left+x,780),ink,2)
            for y in (80,160,240,780):
                cv2.line(image,(left,y),(left+600,y),ink,2)
            for y in range(285,780,45):
                cv2.line(image,(left,y),(left+(100 if left>700 else 600),y),ink,2)
        cv2.line(image,(70,200),(170,200),ink,2)
        left, right = paired_grids(image)
        self.assertEqual((left[3],right[3]), (3,2))
        self.assertIn([1,1,3,2],left[4])
        self.assertIn([2,1,len(right[2])-1,2],right[4])
        self.assertEqual(len(right[2])-1,14)
        self.assertIsNone(paired_grids(image[:,:740]))
        cv2.line(image,(670,240),(790,240),ink,2)
        for y in range(285,780,45):
            cv2.line(image,(670,y),(790,y),ink,2)
        self.assertIsNone(paired_grids(image))

    def test_fit_text_respects_merged_area_and_excel_height_limit(self):
        from excel_layout import fit_cells, _text_height
        sheet = Workbook().active
        sheet.merge_cells("A1:C2")
        sheet["A1"] = "长标题及分行内容\n" * 12
        sheet["B3"] = "地层描述" * 120
        fit_cells(sheet)
        width = sum(sheet.column_dimensions[c].width for c in "ABC")
        self.assertGreaterEqual(sum(sheet.row_dimensions[r].height for r in (1,2)),
                                _text_height(sheet["A1"],width))
        self.assertLessEqual(sheet.row_dimensions[3].height,405)
        self.assertGreaterEqual(sheet.row_dimensions[3].height,
                                _text_height(sheet["B3"],sheet.column_dimensions["B"].width))

    def test_sparse_grid_on_wide_page_ignores_scan_edges(self):
        from scanned_grid import detect_local_grid
        image = np.full((840, 1280, 3), 255, np.uint8)
        for y in (90, 145, 580, 730):
            cv2.line(image, (105,y), (605,y), (0,0,0), 2)
        for x in (105, 605):
            cv2.line(image, (x,90), (x,730), (0,0,0), 2)
        for x in (160, 220, 280):
            cv2.line(image, (x,90), (x,580), (0,0,0), 2)
        cv2.line(image, (35,40), (35,780), (0,0,0), 2)
        cv2.line(image, (30,20), (660,20), (0,0,0), 2)
        grid = detect_local_grid(image)
        self.assertIsNotNone(grid)
        self.assertEqual((len(grid[1]),len(grid[2])), (5,4))
        self.assertEqual(grid[4][-1], [2,0,3,4])
        self.assertEqual(len(grid[4]),9)

    def test_headerless_irregular_three_column_table(self):
        image = np.full((480, 680, 3), 255, np.uint8)
        xs, ys = [50, 190, 360, 630], [45, 105, 220, 265, 430]
        for x in xs:
            cv2.line(image, (x, ys[0]), (x, ys[-1]), (0, 0, 0), 2)
        for y in ys:
            cv2.line(image, (xs[0], y), (xs[-1], y), (0, 0, 0), 2)
        grid = detect_scanned_grid(image)
        self.assertIsNotNone(grid)
        self.assertEqual((len(grid[1])-1, len(grid[2])-1, grid[3], len(grid[4])), (3, 4, 0, 12))
        self.assertTrue(table_spans_center(image))

    def test_spread_with_separate_tables_has_no_continuous_center_rules(self):
        image = np.full((480, 960, 3), 255, np.uint8)
        for left in (20, 520):
            for y in (30, 100, 210, 440):
                cv2.line(image, (left, y), (left+420, y), (0, 0, 0), 2)
        self.assertFalse(table_spans_center(image))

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
