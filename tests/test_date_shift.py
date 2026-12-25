import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from date_shift import _compact_clock, is_date_shift_header, review_date_shift
from direct_recognize import PageOCR, REC_MODEL


class DateShiftTests(unittest.TestCase):
    def test_compact_clock_keeps_hour_digits_supported_by_repeated_readings(self):
        observations = [
            {"text": "1730", "confidence": .85},
            {"text": "1730", "confidence": .81},
            {"text": "1730", "confidence": .85},
            {"text": "130", "confidence": .98},
            {"text": "130", "confidence": .91},
        ]
        self.assertEqual(_compact_clock(observations), "17:30")

    def test_reconstructed_date_uses_both_written_numbers_and_replaces_fragments(self):
        image = np.full((220, 40, 3), 240, np.uint8)
        strip = np.full((220, 80, 3), 240, np.uint8)
        cv2.line(strip, (0, 30), (79, 30), (30, 30, 30), 2)
        fragment = {"text": "8", "confidence": .7, "x": 4, "y": 55,
                    "height": 14, "bbox": [4, 48, 25, 62]}
        table = {"image": image, "columns": [0, 40], "body_top": 30}
        ocr = PageOCR(Mock())

        def read(jobs, _):
            result = {}
            for (key, variant), _ in jobs:
                if key[1] == "date":
                    value = ("28", "10")[key[2]]
                    result[key, variant] = [
                        {"text": value, "confidence": .98, "model": REC_MODEL, "variant": variant}
                        for variant in ("original", "contrast")]
            return result

        with patch("date_shift._strip", return_value=strip), \
                patch("date_shift._date_parts", return_value=[[strip[40:55]], [strip[56:70]]]), \
                patch("date_shift.read_line_candidates", side_effect=read):
            result = review_date_shift(table, 0, [fragment], ocr)
        self.assertEqual([item["text"] for item in result], ["28/10"])
        self.assertEqual(result[0]["field_review"]["original"], "8")
        self.assertFalse(result[0]["field_review"]["needs_review"])
        self.assertTrue(is_date_shift_header("月\n日及班次时间"))
        self.assertTrue(is_date_shift_header("日期班次"))
        self.assertFalse(is_date_shift_header("钻进深度"))
