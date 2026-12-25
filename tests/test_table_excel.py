from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import cv2
import numpy as np
from openpyxl import load_workbook

from image_io import write_image
from table_excel import detect_column_table, export_tables, _aligned_rows


def entry(text, box):
    return {"text": text, "bbox": box, "y": (box[1]+box[3])/2}


class TableExcelTests(unittest.TestCase):
    def test_partial_rules_recover_cells_and_read_each_anchor_once(self):
        from column_layout import logical_cells, reading_order

        image = np.full((520, 300, 3), 245, np.uint8)
        cv2.line(image,(0,230),(200,230),(20,20,20),2)
        cv2.line(image,(0,360),(99,360),(20,20,20),2)
        table = dict(image=image, columns=[0,100,200,300], body_top=80,
                     header_cells=[dict(top=0,bottom=80,column_start=0,column_end=3,text="表头")],
                     data=[[entry("甲",[5,100,40,120]), entry("乙",[5,270,40,290])],
                           [entry("1",[130,110,150,130]),entry("2",[130,160,150,180])],
                           [entry("说明",[210,310,250,330])]], figures=[])
        table["layout"] = logical_cells(table)
        self.assertEqual(table["layout"][0],[0,80,230,520])
        self.assertEqual(reading_order(table),[["表头"],["甲","1\n2","说明"],["乙"]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"result.xlsx"
            export_tables([table],path)
            book = load_workbook(path)
            self.assertEqual(book.active.max_row,3)
            self.assertIn("C2:C3",book.active.merged_cells)
            self.assertEqual(book.active["B2"].value,"1\n2")
            book.close()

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
        self.assertIsNone(detect_column_table(np.full((600, 900, 3), 255, np.uint8)))

    def test_curved_header_keeps_continuous_columns_and_rejects_dashes(self):
        image = np.full((900, 650, 3), 238, np.uint8)
        ink = (35, 35, 35)
        cv2.rectangle(image, (45, 45), (605, 850), ink, 3)
        for x in (138, 220, 319, 408, 510):
            cv2.line(image, (x, 45), (x, 850), ink, 2)
        for y in (162, 207):
            cv2.line(image, (45, y), (605, y), ink, 2)
        for y in range(235, 795, 83):
            cv2.line(image, (85, y), (85, y + 39), ink, 2)
        x, y = np.meshgrid(np.arange(650, dtype=np.float32), np.arange(900, dtype=np.float32))
        curved = cv2.remap(image, x, y + 11 * np.sin((x - 45) * np.pi / 560), cv2.INTER_LINEAR)

        table = detect_column_table(curved)
        self.assertIsNotNone(table)
        self.assertEqual(len(table["columns"]) - 1, 6)
        self.assertAlmostEqual(table["body_top"], 162, delta=10)

    def test_table_cut_at_photo_edge_keeps_visible_columns(self):
        image = np.full((900, 650, 3), 238, np.uint8)
        ink = (35, 35, 35)
        for y in (45, 162, 207, 850):
            cv2.line(image, (45, y), (649, y), ink, 3)
        for x in (45, 138, 220, 319, 408, 510):
            cv2.line(image, (x, 45), (x, 850), ink, 2)
        table = detect_column_table(image)
        self.assertIsNotNone(table)
        self.assertEqual(len(table["columns"]) - 1, 6)

    def test_vertical_description_does_not_move_depth_upwards(self):
        depth = entry("6.80", [110, 500, 150, 530])
        description = entry("钻进正常", [220, 200, 300, 830])
        table = {"image": np.zeros((900, 600, 3), np.uint8), "data": [[depth], [description]]}
        self.assertEqual(_aligned_rows(table, 300)[id(depth)], 167)
