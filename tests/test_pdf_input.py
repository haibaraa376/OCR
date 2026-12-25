import unittest

import pymupdf

from pdf_input import render_page


class PdfInputTests(unittest.TestCase):
    def test_render_page_preserves_size_and_bgr_colors(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=72, height=144)
            page.draw_rect(page.rect, fill=(1, 0, 0))
            image = render_page(page)
            self.assertEqual(image.shape, (400, 200, 3))
            self.assertEqual(image[100, 100].tolist(), [0, 0, 255])
