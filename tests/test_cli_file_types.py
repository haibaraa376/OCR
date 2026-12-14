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
                (root / "templates").mkdir()
                template = root / "templates/log.pdf"
                template.touch()
                output = root / "output/有模板测试" / pdf.stem

                def align_pdf(path, data, template_dir, destination):
                    with pymupdf.open(path) as doc:
                        self.assertEqual(len(doc), 1)
                    destination.mkdir(parents=True)
                    return {"pages": []}

                with patch.object(sys, "argv", ["main.py", flag, str(pdf)]), \
                     patch.object(main, "ROOT", root), \
                     patch.object(main, "build_template", return_value={}), \
                     patch.object(main, "run_pdf_alignment", side_effect=align_pdf) as alignment, \
                     patch.object(main, "run_alignment") as photo_alignment, \
                     patch.object(main, "recognize", return_value={"pages": []}), \
                     patch.object(main, "export_fields") as fields, \
                     patch.object(main, "export_word"), patch.object(main, "export_template_excel"), \
                     patch("direct_recognize.recognize_image") as direct:
                    main.main()
                    alignment.assert_called_once_with(pdf, {}, template.parent, output)
                    fields.assert_called_once_with({"pages": []}, output)
                    photo_alignment.assert_not_called()
                    direct.assert_not_called()

    def test_no_template_pdf_skips_loading_and_alignment(self):
        for flag in ("--pdf", "--image"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                source = root / "测试 文件.PDF"
                source.touch()
                with patch.object(sys, "argv", ["main.py", flag, str(source), "--no-template"]), \
                     patch.object(main, "ROOT", root), \
                     patch.object(main, "build_template") as template, \
                     patch.object(main, "run_pdf_alignment") as alignment, \
                     patch("direct_recognize.recognize_image") as photo, \
                     patch("direct_recognize.recognize_pdf") as direct_pdf:
                    main.main()
                    direct_pdf.assert_called_once_with(source, root / "output/无模板测试" / source.stem)
                    photo.assert_not_called()
                    alignment.assert_not_called()
                    template.assert_not_called()

    def test_no_template_conflicts_with_explicit_template(self):
        with patch.object(sys, "argv", ["main.py", "--pdf", "test.PDF", "--no-template", "--template", "log.pdf"]), \
             patch.object(main, "run_alignment") as alignment, \
             patch.object(main, "build_template") as template, \
             self.assertRaises(SystemExit) as error:
            main.main()
        self.assertEqual(error.exception.code, 2)
        alignment.assert_not_called()
        template.assert_not_called()
