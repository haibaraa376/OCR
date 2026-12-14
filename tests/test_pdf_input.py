"""验证 PDF 页序、单双页分流及空白页记录。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pymupdf

from pdf_input import run_pdf_alignment
from image_io import read_image, write_image


class PdfInputTests(unittest.TestCase):
    def test_blank_single_and_double_pages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pdf = root / "input.pdf"
            with pymupdf.open() as doc:
                doc.new_page(width=250, height=400)
                single = doc.new_page(width=250, height=400)
                single.draw_rect(pymupdf.Rect(20, 20, 230, 380), width=2)
                double = doc.new_page(width=600, height=400)
                double.draw_rect(pymupdf.Rect(20, 20, 580, 380), width=2)
                doc.save(pdf)
            ref = np.full((400, 250, 3), 255, dtype=np.uint8)
            write_image(root / "left.png", ref)
            write_image(root / "right.png", ref)
            template = {"pages": [
                {"pdf_page": 1, "reference_page": 1, "type": "left", "image": "left.png"},
                {"pdf_page": 2, "reference_page": 2, "type": "right", "image": "right.png"}]}
            aligned = {"score": .9, "aligned": ref, "matrix": np.eye(3).tolist(),
                       "matches": 20, "inliers": 20, "method": "test",
                       "local_x_knots_target_to_base": [], "local_correction": "test"}
            with patch("pdf_input.align_one", return_value=(aligned, None)):
                result = run_pdf_alignment(pdf, template, root, root / "out")
            self.assertEqual(result["source_pdf"], str(pdf.resolve()))
            self.assertEqual([p["source_page"] for p in result["pages"]], [1, 2, 3, 3])
            self.assertEqual(result["pages"][0]["status"], "failed")
            self.assertEqual([p["side"] for p in result["pages"]], ["unknown", "left", "left", "right"])
            for page in result["pages"][1:]:
                self.assertTrue((root / "out" / page["aligned_image"]).is_file())
                self.assertTrue((root / "out" / page["overlay_image"]).is_file())
                self.assertIsNotNone(read_image(root / "out" / page["aligned_image"]))


if __name__ == "__main__":
    unittest.main()
