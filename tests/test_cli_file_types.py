from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

import main


class CliFileTypeTests(unittest.TestCase):
    def test_pdf_passed_as_image_uses_pdf_pipeline_and_output_category(self):
        for flag, filename in (("--image", "测试.pdf"), ("--image", "测试 文件.PDF"), ("--pdf", "测试.pdf")):
            with self.subTest(flag=flag, filename=filename), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pdf = root / filename
                with pymupdf.open() as doc:
                    doc.new_page()
                    doc.save(pdf)
                for options in ([], ["--no-template"]):
                    with self.subTest(options=options), \
                         patch.object(sys, "argv", ["main.py", flag, str(pdf), *options]), \
                         patch.object(main, "ROOT", root), \
                         patch("direct_recognize.recognize_image") as photo, \
                         patch("direct_recognize.recognize_pdf") as direct_pdf:
                        main.main()
                        direct_pdf.assert_called_once_with(pdf, root / "output/无模板测试" / pdf.stem)
                        photo.assert_not_called()

    def test_removed_template_option_is_rejected(self):
        with patch.object(sys, "argv", ["main.py", "--pdf", "test.PDF", "--template", "log.pdf"]), \
             self.assertRaises(SystemExit) as error:
            main.main()
        self.assertEqual(error.exception.code, 2)
