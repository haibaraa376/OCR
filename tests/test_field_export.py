"""验证导出保真、异常页面和 Excel 文本安全；无需 OCR/GPU。"""
import json
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from field_export import export_fields


class FieldExportTests(unittest.TestCase):
    def test_only_original_fields_and_values(self):
        result = {
            "source_pdf": "测试.pdf", "model": "test", "pages": [
                {"side": "left", "source_page": 3, "alignment_status": "success",
                 "fields": [
                     {"field_id": "left.code", "name": "编号", "type": "number", "status": "recognized",
                      "items": [{"text_raw": "00123", "confidence": .97, "review_status": "ok"},
                                {"text_raw": "=1+1", "confidence": .5, "review_status": "low_confidence_review"}]},
                     {"field_id": "left.empty", "name": "空字段", "type": "text",
                      "status": "empty_or_not_detected", "items": []},
                     {"field_id": "left.error", "name": "失败字段", "type": "text",
                      "status": "ocr_failed", "items": [], "reason": "测试错误"}],
                 "unassigned": [{"text_raw": "未归属文字", "confidence": .4,
                                 "review_status": "unassigned_cross_column"}]},
                {"side": "unknown", "source_page": 4, "alignment_status": "failed",
                 "reason": "空白页", "fields": [], "unassigned": []}]}
        with tempfile.TemporaryDirectory() as folder:
            export_fields(result, folder)
            data = json.loads((Path(folder) / "fields.json").read_text(encoding="utf-8"))
            self.assertEqual(data, [{"编号": "00123\n=1+1", "空字段": "", "失败字段": ""}])
            self.assertEqual(data, json.loads((Path(folder) / "result.json").read_text(encoding="utf-8")))
            book = load_workbook(Path(folder) / "result.xlsx")
            self.assertEqual(book.sheetnames, ["表格1"])
            self.assertEqual([cell.value for cell in book.active[1]], list(data[0]))
            self.assertEqual(book.active["A2"].value, "00123\n=1+1")
            self.assertEqual(book.active["A2"].data_type, "s")
            self.assertEqual(book.active.max_row, 2)
            book.close()

    def test_legacy_photo_and_empty_result(self):
        for pages in ([], [{"side": "left", "alignment_status": "failed", "reason": "配准失败"}]):
            with self.subTest(pages=pages), tempfile.TemporaryDirectory() as folder:
                export_fields({"source_image": "旧照片.JPG", "pages": pages}, folder)
                data = json.loads((Path(folder) / "fields.json").read_text(encoding="utf-8"))
                self.assertEqual(data, [])
                book = load_workbook(Path(folder) / "result.xlsx")
                self.assertEqual(book.active["A1"].value, None)
                book.close()


if __name__ == "__main__":
    unittest.main()
