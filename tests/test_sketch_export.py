from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from field_export import export_rows
from image_io import read_image
from sketch_export import extract_sketches


class SketchExportTests(unittest.TestCase):
    def test_crop_between_heading_and_signature_is_embedded(self):
        image = np.zeros((800, 1200, 3), np.uint8)
        image[300:650, 600:1100] = (25, 75, 150)
        items = [{"text": "钻 孔 位 置 草 图", "bbox": [700, 250, 1000, 290]},
                 {"text": "机长张三", "bbox": [750, 700, 900, 730]}]
        with tempfile.TemporaryDirectory() as folder:
            sketches = extract_sketches(image, items, folder)
            self.assertEqual(len(sketches), 1)
            crop = read_image(sketches[0]["path"])
            self.assertEqual(crop.shape[:2], (402, 540))
            export_rows([["钻孔位置草图"]], folder, sketches=sketches)
            path = Path(folder) / "result.xlsx"
            with ZipFile(path) as archive:
                media = [name for name in archive.namelist() if name.startswith("xl/media/")]
                self.assertEqual(len(media), 1)
                self.assertEqual(archive.read(media[0]), sketches[0]["path"].read_bytes())
            sketches[0]["path"].unlink()
            workbook = load_workbook(path)
            self.assertEqual(workbook.sheetnames, ["识别结果", "钻孔位置草图"])
            workbook.close()

    def test_without_sketch_heading_no_image_exported(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(extract_sketches(np.zeros((100, 100, 3), np.uint8), [], folder), [])


if __name__ == "__main__":
    unittest.main()
