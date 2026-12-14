from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from image_io import write_image
from table_excel import detect_tables, export_tables, _aligned_rows


def entry(text, box):
    return {"text": text, "bbox": box, "y": (box[1]+box[3])/2}


class TableExcelTests(unittest.TestCase):
    def test_columns_and_depth_positions_and_embedded_profile(self):
        image = np.full((900, 600, 3), 240, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            header = folder / "header.png"
            profile = folder / "profile.png"
            write_image(header, image[:200])
            write_image(profile, image[200:, :100])
            table = {"image": image, "columns": [0, 100, 200, 600], "body_top": 200,
                     "header_cells": [{"column_start": 0, "column_end": 1, "top": 0, "bottom": 200, "text": "柱状剖面"},
                                      {"column_start": 1, "column_end": 3, "top": 0, "bottom": 200, "text": "深度"}],
                     "figures": [{"path": profile, "column": 0}],
                     "data": [[], [entry("001", [110, 300, 150, 330]),
                                   entry("=1+1", [110, 600, 160, 630])],
                              [entry("同深度记录", [220, 303, 400, 333])]]}
            path = folder / "result.xlsx"
            export_tables([table], path)
            with ZipFile(path) as archive:
                media = [name for name in archive.namelist() if name.startswith("xl/media/")]
                self.assertEqual(len(media), 1)
                self.assertIn(profile.read_bytes(), [archive.read(name) for name in media])
            workbook = load_workbook(path)
            sheet = workbook.active
            self.assertEqual(sheet["B101"].value, "001")
            self.assertEqual(sheet["C101"].value, "同深度记录")
            self.assertEqual(sheet["B201"].value, "=1+1")
            self.assertEqual(sheet["B201"].data_type, "s")
            self.assertTrue(all(sheet.cell(row, 1).value is None for row in range(68, 301)))
            self.assertEqual(sheet["A1"].value, "柱状剖面")
            self.assertEqual(sheet["B1"].value, "深度")
            self.assertIn("B1:C66", [str(r) for r in sheet.merged_cells.ranges])
            self.assertEqual(sheet._images[0].anchor._from.col, 0)
            workbook.close()

    def test_no_table_does_not_change_existing_layout_mode(self):
        self.assertEqual(detect_tables(np.full((600, 900, 3), 255, np.uint8)), [])

    def test_vertical_description_does_not_move_depth_upwards(self):
        depth = entry("6.80", [110, 500, 150, 530])
        description = entry("钻进正常", [220, 200, 300, 830])
        table = {"image": np.zeros((900, 600, 3), np.uint8), "data": [[depth], [description]]}
        self.assertEqual(_aligned_rows(table, 300)[id(depth)], 167)
