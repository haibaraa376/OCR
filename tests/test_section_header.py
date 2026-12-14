import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from recognize import recognize_source_header
from table_excel import is_section_header


class SectionHeaderTests(unittest.TestCase):
    def test_requires_complete_heading(self):
        self.assertTrue(is_section_header("柱 状\n剖 面\n1:50"))
        for text in ("", "工作时间", "剖面", "柱状", "岩心长度"):
            self.assertFalse(is_section_header(text))

    def test_header_ocr_reads_source_pixels_above_body(self):
        source = np.full((600, 400, 3), 255, np.uint8)
        source[40:160, 20:100] = 73
        reference = np.zeros_like(source)
        ocr = Mock()
        ocr.predict.return_value = [SimpleNamespace(json={"res": {
            "rec_texts": ["工作时间"], "rec_polys": [[[5, 5], [100, 5], [100, 30], [5, 30]]]
        }})]
        field = {"bbox": [20, 160, 100, 560]}
        with patch("align._table_corners", return_value=np.float32([[0, 40], [400, 40], [400, 560], [0, 560]])):
            text = recognize_source_header(ocr, source, reference, field)
        crop = ocr.predict.call_args.args[0]
        self.assertEqual(crop.shape, (240, 160, 3))
        self.assertTrue(np.all(crop == 73))
        self.assertEqual(text, "工作时间")
        self.assertFalse(is_section_header(text))
