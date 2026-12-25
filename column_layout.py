"""Recover logical cells in column forms with partial horizontal rules."""
from itertools import groupby
import re

import cv2
import numpy as np


def body_rules(table):
    """Keep dividers spanning adjacent columns. Ignore hatching inside a profile."""
    from table_excel import _clusters

    image, xs, top = table["image"], table["columns"], table["body_top"]
    height = image.shape[0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 35, 7)
    length = max(18, round(min(np.diff(xs)) * .55))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    candidates = _clusters(np.flatnonzero(np.count_nonzero(lines, axis=1) >= length))
    rules = {}
    for y in candidates:
        if not top + 20 < y < height - 20:
            continue
        band = lines[y-8:y+9]
        mask = np.any(band, axis=0)
        walls = [np.mean(mask[a+5:b-5]) > .65 for a,b in zip(xs,xs[1:])]
        if any(a and b for a,b in zip(walls,walls[1:])):
            rules[y] = walls
    return rules


def logical_cells(table):
    headers = table.get("header_cells", [])
    rules = body_rules(table) if headers else {}
    if not rules:
        return None
    xs, top = table["columns"], table["body_top"]
    ys = sorted({0, top, table["image"].shape[0], *rules,
                 *(cell["top"] for cell in headers), *(cell["bottom"] for cell in headers)})
    cells = []
    for cell in headers:
        cells.append(dict(row=ys.index(cell["top"]), end=ys.index(cell["bottom"]),
                          col=cell["column_start"], right=cell["column_end"],
                          text=cell["text"], reviews=cell.get("reviews", []), header=True))
    for col, entries in enumerate(table["data"]):
        edges = [top, *(y for y in sorted(rules) if rules[y][col]), ys[-1]]
        for start, stop in zip(edges,edges[1:]):
            items = [item for item in entries if start <= item["y"] < stop]
            items.sort(key=lambda item: (item["y"], item["bbox"][0]))
            # Unreadable placeholders belong in review notes, not OCR text.
            lines = [item["text"] for item in items if not (
                "field_review" in item and re.fullmatch(r"(?:日期|时间|班次)?待核对",item["text"]))]
            cells.append(dict(row=ys.index(start), end=ys.index(stop), col=col, right=col+1,
                              text="\n".join(lines),
                              reviews=[i["field_review"] for i in items if "field_review" in i],
                              header=False))
    cells.sort(key=lambda cell: (cell["row"],cell["col"]))
    # A malformed or overlapping header must not silently overwrite another cell.
    occupied = set()
    for cell in cells:
        for row in range(cell["row"],cell["end"]):
            for col in range(cell["col"],cell["right"]):
                if (row,col) in occupied:
                    return None
                occupied.add((row,col))
    if len(occupied) != (len(ys)-1)*(len(xs)-1):
        return None
    return ys, cells


def read_margin(table, ocr):
    """Read text above the upper rule in the same rectified coordinates."""
    from ocr_refine import recognize_region

    if "source_transform" not in table:
        return []
    source, transform = table["source_transform"]
    height, width = table["image"].shape[:2]
    margin = round(height * .08)
    shift = np.float64([[1,0,0],[0,1,margin],[0,0,1]])
    crop = cv2.warpPerspective(source, shift @ transform, (width, margin-4),
                               borderValue=(255,255,255))
    items = recognize_region(crop, ocr)
    return [item for item in items if item["y"] < margin-12 and item["confidence"] is not None
            and item["confidence"] >= .55]


def reading_order(table):
    """Emit each logical cell once, including multiline text before the next cell."""
    from direct_recognize import text_rows

    _, cells = table["layout"]
    rows = text_rows(table.get("margin", []))
    for _, group in groupby(cells, key=lambda cell: cell["row"]):
        line = [cell["text"] for cell in group if cell["text"]]
        if line:
            rows.append(line)
    rows.extend(text_rows(table.get("footer", [])))
    return rows


def write_cells(sheet, table):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    from scanned_grid import _add_review_notes, _set_text, _write_margins

    ys, cells = table["layout"]
    xs = table["columns"]
    scale = 1000 / xs[-1]
    first = 1 + _write_margins(sheet, table.get("margin", []), xs, 1, heading=True)
    for col, (left, right) in enumerate(zip(xs,xs[1:]),1):
        sheet.column_dimensions[get_column_letter(col)].width = max(7, (right-left)*scale/7)
    for row, (upper, lower) in enumerate(zip(ys,ys[1:]),first):
        sheet.row_dimensions[row].height = min(405, max(18,(lower-upper)*scale*.75))
    edge = Side(style="thin", color="808080")
    for cell in cells:
        row, col = first+cell["row"], cell["col"]+1
        anchor = sheet.cell(row,col)
        anchor.border = Border(left=edge,right=edge,top=edge,bottom=edge)
        if cell["end"] > cell["row"]+1 or cell["right"] > col:
            sheet.merge_cells(start_row=row, start_column=col,
                              end_row=first+cell["end"]-1, end_column=cell["right"])
        _set_text(anchor,cell["text"])
        anchor.font = Font(name="Microsoft YaHei", size=9 if cell["header"] else 8, bold=cell["header"])
        anchor.alignment = Alignment(horizontal="center" if cell["header"] else "left",
                                     vertical="center" if cell["header"] else "top", wrap_text=True)
        _add_review_notes(anchor,cell["reviews"])
    body_row = first+ys.index(table["body_top"])
    for figure in table["figures"]:
        from openpyxl.drawing.image import Image
        from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, TwoCellAnchor

        col = figure["column"]
        picture = Image(str(figure["path"]))
        picture.anchor = TwoCellAnchor(_from=AnchorMarker(col=col,row=body_row-1),
                                       to=AnchorMarker(col=col+1,row=first+len(ys)-2))
        sheet.add_image(picture)
    last = first+len(ys)-2
    last += _write_margins(sheet,table.get("footer", []),xs,last+1)
    sheet.freeze_panes = f"A{body_row}"
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 75
    sheet.page_setup.orientation = "portrait"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    sheet.print_area = f"A1:{get_column_letter(len(xs)-1)}{last}"
