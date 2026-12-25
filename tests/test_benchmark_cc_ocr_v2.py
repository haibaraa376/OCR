import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from openpyxl import Workbook
from openpyxl.styles import Border, Side

from benchmark_cc_ocr_v2 import score_sample, table_text, workbook_to_html


class BenchmarkTests(unittest.TestCase):
    def test_excel_table_preserves_merge_and_blank_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.xlsx"
            book = Workbook()
            sheet = book.active
            sheet["A1"] = "Outside the table"
            thin = Side(style="thin")
            border = Border(left=thin, right=thin, top=thin, bottom=thin)
            for row in range(3, 5):
                for col in range(1, 3):
                    sheet.cell(row, col).border = border
            sheet["A3"] = "日期"
            sheet.merge_cells("A3:B3")
            sheet["A4"] = "2&3"
            book.save(path)
            self.assertEqual(workbook_to_html(path),
                             '<table><tbody><tr><td colspan="2">日期</td></tr>'
                             '<tr><td>2&amp;3</td><td></td></tr></tbody></table>')

    def test_table_detection_failure_still_scores_recognized_text(self):
        recognition = SimpleNamespace(text_normalize_and_tokenize=lambda s, *_: list(s),
                                      evaluate_single_sample=lambda gt, pred: 1)
        parsing = SimpleNamespace(evaluate_single_table_ccocr=lambda gt, pred: 0.)
        distance = SimpleNamespace(distance=lambda gt, pred: 0 if gt == pred else 1)
        reference = "<table><tbody><tr><td>3</td></tr></tbody></table>"
        result = score_sample({"task": "table"}, reference, "", "3", recognition, parsing, distance)
        self.assertEqual(table_text(reference), "3")
        self.assertEqual(result["f1"], 1.)
        self.assertEqual(result["cer"], 0.)
        self.assertEqual(result["teds"], 0.)
        self.assertFalse(result["table_detected"])


if __name__ == "__main__":
    unittest.main()
