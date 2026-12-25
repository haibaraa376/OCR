import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from openpyxl import Workbook
from unittest.mock import patch

from direct_recognize import PageOCR
from handwriting_review import review_numeric_cells
from scanned_grid import append_scanned_grid


class HandwritingReviewTests(unittest.TestCase):
    def test_recovered_value_disagreement_and_arithmetic_review(self):
        image = np.full((220, 400, 3), 255, np.uint8)
        xs = [0, 70, 140, 210, 280, 400]
        ys = [0, 40, 80, 140, 220]
        headers = [(0, 0, 2, 1), (0, 1, 1, 4), (0, 4, 2, 5)]
        headers += [(1, col, 2, col + 1) for col in range(1, 4)]
        body = [(row, col, row + 1, col + 1) for row in (2, 3) for col in range(5)]
        grid = image, xs, ys, 2, headers + body
        cv2.putText(image, "1.70", (222, 116), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 2)
        noise = np.random.default_rng(42).normal(233, 7, (70, 60))
        image[145:215, 5:65] = np.clip(noise, 0, 255).astype(np.uint8)[:, :, None]

        def box(text, x, y, confidence=.99):
            return {"text": text, "x": x, "y": y, "height": 16, "confidence": confidence,
                    "bbox": [x, y - 8, x + 26, y + 8]}

        items = [box("时/分", 17, 18), box("钻进深度", 143, 18), box("岩层备注", 291, 18),
                 box("由(米)", 87, 58), box("至(米)", 158, 58), box("共计(米)", 228, 58),
                 box("8.30", 18, 108, .81), box("12.00", 89, 108, .63), box("13.70", 158, 108),
                 box("停钻", 294, 108), box("1.0", 86, 171), box("3.0", 158, 171), box("5.0", 227, 171)]

        def prediction(text):
            return SimpleNamespace(json={"res": {"rec_texts": [text], "rec_scores": [.99],
                                                 "rec_polys": [[[1, 1], [40, 1], [40, 15], [1, 15]]]}})

        ocr = Mock()
        ocr.predict.side_effect = [[prediction("8:30"), prediction("17.00"), prediction("1.70")]] * 2
        recognized, review = review_numeric_cells(grid, items, ocr)
        self.assertEqual(review["rechecked"], 3)
        self.assertEqual(review["accepted"], 2)
        self.assertEqual(ocr.predict.call_count, 2)
        self.assertTrue(all(len(call.args[0]) == 3 for call in ocr.predict.call_args_list))

        workbook = Workbook()
        sheet = append_scanned_grid(workbook, grid, recognized, "第1页", review["cells"])
        self.assertEqual(sheet["A3"].value, "8:30")
        self.assertEqual(sheet["B3"].value, "12.00")
        self.assertIn("17.00", sheet["B3"].comment.text)
        self.assertEqual(sheet["B3"].fill.fgColor.rgb[-6:], "FFF2CC")
        self.assertEqual(sheet["D3"].value, "1.70")
        self.assertIsNone(sheet["E3"].comment)
        self.assertIsNone(sheet["A4"].comment)
        self.assertEqual(sheet["D4"].value, "5.0")
        self.assertIn("不一致", sheet["D4"].comment.text)
        self.assertIn("B3", {entry["excel_cell"] for entry in review["cells"]})
        workbook.close()

    def test_clipped_time_needs_a_corroborated_direct_reading(self):
        image = np.full((145, 150, 3), 255, np.uint8)
        xs, ys = [10, 70, 140], [10, 60, 125]
        bounds = [(row, col, row + 1, col + 1) for row in range(2) for col in range(2)]
        grid = image, xs, ys, 1, bounds
        items = [
            {"text": "时/分", "x": 16, "y": 28, "height": 14, "bbox": [16, 21, 56, 35], "confidence": .99},
            {"text": "16:0", "x": 18, "y": 81, "height": 22, "bbox": [18, 70, 69, 92], "confidence": .96},
        ]

        def detected(text):
            return SimpleNamespace(json={"res": {
                "rec_texts": [text], "rec_scores": [.99],
                "rec_polys": [[[1, 1], [45, 1], [45, 16], [1, 16]]]}})

        for edge_read, expected, review_required in (("16:00", "16:00", False), ("16:0", "16:0", True)):
            with self.subTest(edge_read=edge_read), patch("paddleocr.TextRecognition") as model:
                pipeline = Mock()
                pipeline.predict.side_effect = [[detected("16:0")], [detected("16:0")], [detected(edge_read)]]
                model.return_value.predict.return_value = [
                    SimpleNamespace(json={"res": {"rec_text": "16:00", "rec_score": .98}})]
                recognized, review = review_numeric_cells(grid, items, PageOCR(pipeline))
                self.assertEqual(recognized[-1]["text"], expected)
                self.assertEqual(review["cells"][0]["needs_review"], review_required)
                self.assertEqual(model.call_count, 1)
                self.assertEqual(model.return_value.predict.call_count, 2)
                widths = [call.args[0][0].shape[1] for call in pipeline.predict.call_args_list]
                self.assertGreater(widths[-1], widths[0])
