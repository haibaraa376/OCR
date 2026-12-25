from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from positioned_excel import export_positioned, page_ranges


def item(text, box):
    x0, y0, x1, y1 = box
    return {"text": text, "bbox": box, "x": x0, "y": (y0+y1)/2, "height": y1-y0}


class PositionedExcelTests(unittest.TestCase):
    def test_blank_fields_do_not_shift_right_hand_values_left(self):
        items = [item("孔号", (20, 100, 80, 120)), item("00123", (280, 100, 380, 120)),
                 item("日期", (20, 160, 80, 180)), item("=1+1", (280, 160, 380, 180))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.xlsx"
            export_positioned(items, (500, 600), [], path)
            workbook = load_workbook(path)
            cells = {c.value: c for row in workbook.active for c in row if c.value is not None}
            self.assertEqual(cells["孔号"].row, cells["00123"].row)
            self.assertEqual(cells["日期"].row, cells["=1+1"].row)
            self.assertGreater(cells["00123"].column - cells["孔号"].column, 10)
            self.assertGreater(cells["日期"].row, cells["孔号"].row)
            self.assertEqual(cells["=1+1"].data_type, "s")
            self.assertEqual(workbook.active.page_setup.fitToWidth, 1)
            workbook.close()

    def test_two_pages_are_not_interleaved(self):
        left = [item(str(i), (10, i*50, 300, i*50+20)) for i in range(4)]
        right = [item(str(i+4), (700, i*50, 950, i*50+20)) for i in range(4)]
        self.assertEqual(page_ranges(left+right, 1000), [(0, 500), (500, 1000)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.xlsx"
            export_positioned(left+right, (1000, 600), [], path)
            workbook = load_workbook(path)
            values = [{c.value for row in s for c in row if c.value is not None} for s in workbook]
            self.assertEqual(values, [{"0", "1", "2", "3"}, {"4", "5", "6", "7"}])
            workbook.close()
