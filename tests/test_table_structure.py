import unittest
from unittest.mock import Mock

import numpy as np
from openpyxl import Workbook

from table_structure import append_model_table, parse_model_cells, recover_model_table


def text_box(text, x, y):
    return {"text": text, "x": x, "y": y+7, "height": 14, "bbox": [x, y, x+25, y+14]}


class TableStructureTests(unittest.TestCase):
    def test_model_preserves_spans_and_original_ocr_text(self):
        image = np.full((300, 360, 3), 255, np.uint8)
        structure = ['<table><tbody><tr><td colspan="3"></td></tr>',
                     '<tr><td></td><td></td><td></td></tr>',
                     '<tr><td></td><td></td><td></td></tr>',
                     '<tr><td></td><td></td><td></td></tr></tbody></table>']
        boxes = [[0, 0, 360, 60]] + [[x, y, x+120, y+60] for y in (60, 120, 180) for x in (0, 120, 240)]
        items = [text_box("标题", 60, 20)] + [text_box(f"{r}{c}", c*120+15, r*60+15)
                                             for r in (1, 2, 3) for c in range(3)]
        items.append(text_box("页脚", 40, 270))
        ocr = Mock()
        ocr.predict_table_structure.return_value = {"structure": structure, "structure_score": .99, "bbox": boxes}
        recovered = recover_model_table(image, items, ocr)
        self.assertIsNotNone(recovered)
        workbook = Workbook()
        sheet = workbook.active
        append_model_table(sheet, recovered)
        self.assertIn("A1:C1", [str(r) for r in sheet.merged_cells.ranges])
        self.assertEqual(sheet["A1"].value, "标题")
        self.assertEqual(sheet["B3"].value, "21")
        self.assertEqual(sheet["A5"].value, "页脚")
        self.assertEqual(sheet["B3"].data_type, "s")
        workbook.close()

    def test_invalid_structure_or_unmatched_boxes_cannot_create_table(self):
        self.assertIsNone(parse_model_cells(['<table><tr><td></td></tr></table>'], [[0,0,10,10]], (90, 90)))
        image = np.full((200, 300, 3), 255, np.uint8)
        items = [text_box("正文", 15, y) for y in range(10, 190, 20)]
        ocr = Mock()
        self.assertIsNone(recover_model_table(image, items, ocr))
        ocr.predict_table_structure.assert_not_called()

    def test_small_missing_positions_from_model_are_preserved_as_blank_cells(self):
        markup = '<table><tr><td></td><td></td></tr><tr><td></td></tr></table>'
        cells, rows, cols = parse_model_cells(markup, [[0,0,50,50], [50,0,100,50], [0,50,50,100]], (100,100))
        self.assertEqual((rows, cols, len(cells)), (2, 2, 4))
        self.assertEqual(cells[-1]["bounds"], (1, 1, 2, 2))
        self.assertEqual(cells[-1]["bbox"], (0., 0., 0., 0.))

    def test_repeated_ocr_columns_can_refine_single_column_model(self):
        image = np.full((300, 360, 3), 255, np.uint8)
        structure = '<table>' + '<tr><td></td></tr>'*5 + '</table>'
        boxes = [[0, r*60, 360, (r+1)*60] for r in range(5)]
        items = [text_box(f"{r}{c}", 15 + c*120, r*60+15) for r in range(5) for c in range(3)]
        ocr = Mock()
        ocr.predict_table_structure.return_value = {"structure_score": .99, "structure": structure, "bbox": boxes}
        recovered = recover_model_table(image, items, ocr)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered[1:3], (5, 3))
        self.assertIn("text_columns", recovered[-1])
