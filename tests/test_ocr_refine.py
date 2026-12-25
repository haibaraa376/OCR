import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from direct_recognize import PageOCR, REC_MODEL
from ocr_refine import enhance_image, review_text_boxes, variant_agreement


def item(text, score, x=10):
    return {"text": text, "confidence": score, "x": x, "y": 25,
            "height": 18, "bbox": [x, 16, x + 70, 34]}


def reading(text, variant, score=.98):
    return {"text": text, "confidence": score, "model": REC_MODEL, "variant": variant, "source": "text_recognition"}


class OCRRefineTests(unittest.TestCase):
    def test_enhancement_preserves_geometry_and_original(self):
        original = np.tile(np.linspace(95, 210, 180, dtype=np.uint8), (80, 1))
        image = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
        cv2.putText(image, "8.70", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (52, 52, 52), 2)
        saved = image.copy()
        improved = enhance_image(image)
        self.assertEqual(improved.shape, image.shape)
        np.testing.assert_array_equal(image, saved)
        self.assertFalse(np.array_equal(improved, saved))

    def test_two_variants_can_correct_text_and_restore_a_missing_line(self):
        image = np.full((60, 200, 3), 230, np.uint8)
        ocr = PageOCR(Mock())
        original = [item("新黄士", .71)]
        enhanced = [item("新黄土", .99), item("7.40", .98, x=110)]
        candidates = {
            0: [reading("新黄土", variant) for variant in ("original", "contrast")],
            1: [reading("7.40", variant) for variant in ("original", "contrast")],
        }
        with patch("ocr_refine.read_line_candidates", return_value=candidates):
            result = review_text_boxes(image, original, enhanced, ocr)
        self.assertEqual([v["text"] for v in result], ["新黄土", "7.40"])
        self.assertTrue(all(not v["field_review"]["needs_review"] for v in result))

    def test_repeated_readings_cannot_replace_existing_numeric_value(self):
        image = np.full((60, 100, 3), 230, np.uint8)
        ocr = PageOCR(Mock())
        original = [item("8.70", .70)]
        enhanced = [item("8.10", .99)]
        for candidates in ([reading("8.10", "original"), reading("8.70", "contrast")],
                           [reading("8.10", "original"), reading("8.10", "original")],
                           [reading("8.10", "original"), reading("8.10", "contrast")]):
            with self.subTest(candidates=candidates), patch("ocr_refine.read_line_candidates", return_value={0: candidates}):
                [result] = review_text_boxes(image, original, enhanced, ocr)
                self.assertEqual(result["text"], "8.70")
                self.assertTrue(result["field_review"]["needs_review"])
        self.assertIsNone(variant_agreement([reading("8.10", "original"), reading("8.10", "original")]))

    def test_conflicting_or_weak_variant_does_not_confirm(self):
        for other in (reading("12", "contrast"), reading("10", "contrast", .45),
                      reading("10", "original")):
            self.assertIsNone(variant_agreement([reading("10", "original"), other]))

    def test_unconfirmed_crops_keep_source_text(self):
        image = np.full((60, 100, 3), 230, np.uint8)
        original = [item("新黄士", .71)]
        candidates = [reading("新黄土", "original"), reading("新黄土", "contrast")]
        with patch("ocr_refine.read_line_candidates", return_value={0: candidates}):
            [result] = review_text_boxes(image, original, [], PageOCR(Mock()))
        self.assertEqual(result["text"], "新黄士")
        self.assertTrue(result["field_review"]["needs_review"])

    def test_page_and_crops_use_ppv6_without_extra_services(self):
        from direct_recognize import _create_ocr
        from ocr_refine import read_line_candidates
        from types import SimpleNamespace

        image = np.full((40, 80, 3), 230, np.uint8)
        with patch("paddleocr.PaddleOCR") as pipeline, patch("paddleocr.TextRecognition") as model:
            model.return_value.predict.return_value = [
                SimpleNamespace(json={"res": {"rec_text": "12", "rec_score": .95}})]
            ocr = _create_ocr()
            candidates = read_line_candidates([(0, image)], ocr)[0]
            self.assertEqual(pipeline.call_args.kwargs["text_recognition_model_name"], REC_MODEL)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(model.call_args.kwargs["model_name"], REC_MODEL)
            self.assertEqual([v["variant"] for v in candidates], ["original", "contrast"])
            self.assertEqual({v["model"] for v in candidates}, {REC_MODEL})
            self.assertEqual(ocr.model_status()[REC_MODEL], "loaded")
            self.assertEqual(variant_agreement(candidates)["text"], "12")
