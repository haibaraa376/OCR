"""Recover logical table cells with a dedicated structure model and existing OCR boxes."""
from collections import defaultdict
from statistics import median

import cv2
import numpy as np
from lxml import etree, html


TABLE_STRUCTURE_MODEL = "SLANet_plus"


def looks_tabular(image, items):
    """Require repeated aligned text positions or visible rules before model inference."""
    if len(items) < 6:
        return False
    from positioned_excel import _lines
    from scanned_grid import _line_masks
    from table_excel import _clusters

    h, w = image.shape[:2]
    lines = _lines(items)
    multi = [row["items"] for row in lines if len(row["items"]) >= 2]
    if len(multi) < 2:
        return False
    tolerance = max(8, w * .025)
    aligned = 0
    for row in multi:
        for other in multi:
            if row is other:
                continue
            if sum(any(abs(item["x"] - candidate["x"]) < tolerance for candidate in other)
                   for item in row) >= 2:
                aligned += 1
                break
    horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    horizontal_rules = _clusters(np.flatnonzero(np.count_nonzero(horizontal, axis=1) > w * .25))
    vertical_rules = _clusters(np.flatnonzero(np.count_nonzero(vertical, axis=0) > h * .16))
    if len(horizontal_rules) >= 2 or len(vertical_rules) >= 2:
        return True
    return len(multi) >= 3 and aligned >= 3 and any(len(row) >= 3 for row in multi)


def parse_model_cells(structure, boxes, image_shape):
    """Decode model HTML into non-overlapping logical cells and input pixel boxes."""
    markup = "".join(structure) if isinstance(structure, (tuple, list)) else structure
    if not isinstance(markup, str) or "</table>" not in markup.lower():
        return None
    try:
        root = html.fromstring(markup)
    except (etree.ParserError, ValueError):
        return None
    tables = root.xpath("//table")
    if len(tables) != 1:
        return None
    rows = tables[0].xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")
    if len(rows) < 2:
        return None
    boxes = list(boxes) if boxes is not None else []
    occupied, cells = set(), []
    for r, row in enumerate(rows):
        c = 0
        for node in row.xpath("./td|./th"):
            while (r, c) in occupied:
                c += 1
            try:
                rs, cs = int(node.get("rowspan", 1)), int(node.get("colspan", 1))
            except ValueError:
                return None
            if not 0 < rs <= len(rows)*2 or not 0 < cs <= 100 or len(cells) >= len(boxes):
                return None
            rs = min(rs, len(rows)-r)
            area = {(rr, cc) for rr in range(r, r+rs) for cc in range(c, c+cs)}
            if occupied & area:
                return None
            occupied.update(area)
            raw = np.asarray(boxes[len(cells)], dtype=float).reshape(-1)
            if raw.size not in (4, 8) or not np.all(np.isfinite(raw)):
                return None
            xs, ys = raw[::2], raw[1::2]
            h, w = image_shape[:2]
            bbox = (max(0., float(xs.min())), max(0., float(ys.min())),
                    min(float(w), float(xs.max())), min(float(h), float(ys.max())))
            cells.append({"bounds": (r, c, r+rs, c+cs), "bbox": bbox})
            c += cs
    if not cells or len(cells) != len(boxes):
        return None
    columns = max(cell["bounds"][3] for cell in cells)
    if columns < 1 or columns > 100 or len(cells) < 2:
        return None
    missing = len(rows) * columns - len(occupied)
    if missing > max(2, len(rows) * columns * .12):
        return None
    # A truncated trailing span may omit blank positions. Complete only a
    # small number of holes without inventing text or model coordinates.
    for r in range(len(rows)):
        for c in range(columns):
            if (r, c) not in occupied:
                cells.append({"bounds": (r, c, r+1, c+1), "bbox": (0., 0., 0., 0.)})
    return cells, len(rows), columns


def _valid_box(box):
    return box[2] - box[0] >= 3 and box[3] - box[1] >= 3


def _match_score(item_box, cell_box):
    x0, y0, x1, y1 = item_box
    a, b, c, d = cell_box
    if not _valid_box(cell_box) or x1 <= x0 or y1 <= y0:
        return 0.
    overlap = max(0, min(x1, c)-max(x0, a)) * max(0, min(y1, d)-max(y0, b))
    return overlap / ((x1-x0)*(y1-y0))


def _text_column_grid(cells, items, image_shape):
    """Recover repeatedly aligned columns when the structure model finds only rows."""
    from table_excel import _clusters

    valid = [(i, cell) for i, cell in enumerate(cells) if _valid_box(cell["bbox"])]
    if len(valid) < 3:
        return None
    row_items = defaultdict(list)
    for item in items:
        _, y0, _, y1 = item["bbox"]
        if y1 <= y0:
            continue
        score, index = max((max(0., min(y1, cell["bbox"][3])-max(y0, cell["bbox"][1])) / (y1-y0), i)
                           for i, cell in valid)
        if score >= .35:
            row_items[index].append(item)
    repeated = [i for i in sorted(row_items) if len(row_items[i]) >= 2]
    if len(repeated) < 4:
        return None
    first, last = repeated[0], repeated[-1]
    core = [item for i in range(first, last+1) for item in row_items[i]]
    if not core:
        return None
    width = image_shape[1]
    votes = np.zeros(width+1, dtype=int)
    occupied = np.zeros_like(votes)
    min_gap = max(10, median(item["height"] for item in core)*.45)
    for index in repeated:
        entries = sorted(row_items[index], key=lambda item: item["bbox"][0])
        for item in entries:
            a, _, b, _ = item["bbox"]
            left, right = max(0, int(a)), min(width, int(np.ceil(b)))
            if left < right:
                occupied[left] += 1
                occupied[right] -= 1
        for left_item, right_item in zip(entries, entries[1:]):
            a = max(0, int(np.ceil(left_item["bbox"][2]))+2)
            b = min(width, int(right_item["bbox"][0])-2)
            if b-a >= min_gap:
                votes[a] += 1
                votes[b] -= 1
    support = np.cumsum(votes[:-1])
    overlap = np.cumsum(occupied[:-1])
    gaps = np.flatnonzero((support >= max(3, len(repeated)*.42)) & (overlap <= max(1, len(repeated)*.12)))
    cuts = _clusters(gaps)
    if not 2 <= len(cuts) <= 30:
        return None
    left = max(0, int(min(item["bbox"][0] for item in core))-3)
    right = min(width, int(np.ceil(max(item["bbox"][2] for item in core)))+3)
    xs = [left, *[x for x in cuts if left < x < right], right]
    if len(xs) < 4:
        return None
    # Each proposed column must contain text in several independent rows.
    populated = [set() for _ in xs[1:]]
    for index in repeated:
        for item in row_items[index]:
            x = (item["bbox"][0]+item["bbox"][2])/2
            c = int(np.searchsorted(xs, x, side="right"))-1
            if 0 <= c < len(populated):
                populated[c].add(index)
    if any(len(rows) < 3 for rows in populated):
        return None
    grid = []
    for r, index in enumerate(range(first, last+1)):
        _, y0, _, y1 = cells[index]["bbox"]
        if y1 <= y0:
            return None
        for c, (x0, x1) in enumerate(zip(xs, xs[1:])):
            grid.append({"bounds": (r, c, r+1, c+1), "bbox": (x0, y0, x1, y1)})
    return grid, last-first+1, len(xs)-1


def recover_model_table(image, items, ocr):
    if not looks_tabular(image, items):
        return None
    prediction = ocr.predict_table_structure(image)
    if not prediction or float(prediction.get("structure_score") or 0) < .85:
        return None
    parsed = parse_model_cells(prediction.get("structure"), prediction.get("bbox"), image.shape)
    if parsed is None:
        return None
    cells, rows, columns = parsed
    method = TABLE_STRUCTURE_MODEL
    if columns == 1:
        inferred = _text_column_grid(cells, items, image.shape)
        if inferred is None:
            return None
        cells, rows, columns = inferred
        method = TABLE_STRUCTURE_MODEL + "_text_columns"
    if len(cells) > max(18, len(items) * 5) or sum(_valid_box(c["bbox"]) for c in cells) < .6 * len(cells):
        return None
    assignments = defaultdict(list)
    unmatched = []
    for item in items:
        score, index = max((_match_score(item["bbox"], cell["bbox"]), index)
                           for index, cell in enumerate(cells))
        if score >= .32:
            assignments[index].append(item)
        else:
            unmatched.append(item)
    total = sum(len(item["text"].strip()) for item in items)
    matched = total - sum(len(item["text"].strip()) for item in unmatched)
    if total == 0 or matched / total < .76 or len(assignments) < min(4, len(cells)):
        return None
    # A structure prediction can otherwise place all recognized text into a
    # single merged cell. Require occupied cells in multiple rows and columns.
    if len({cells[i]["bounds"][0] for i in assignments}) < 2 or len({cells[i]["bounds"][1] for i in assignments}) < 2:
        return None
    return cells, rows, columns, assignments, unmatched, method


def append_model_table(sheet, recovered):
    """Export model cells and merges while keeping unmatched page text editable."""
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    from scanned_grid import _add_review_notes, _group_lines, _set_text, _write_margins

    cells, rows, columns, assignments, unmatched, method = recovered
    valid = [cell["bbox"] for cell in cells if _valid_box(cell["bbox"])]
    left, top = min(b[0] for b in valid), min(b[1] for b in valid)
    right = max(b[2] for b in valid)
    positions = np.linspace(left, right, columns+1).tolist()
    top_items = [item for item in unmatched if item["y"] < top]
    rest = [item for item in unmatched if item["y"] >= top]
    first = _write_margins(sheet, top_items, positions, 1, heading=True) + 1
    scale = 900 / max(right-left, 1)
    for col in range(columns):
        widths = [b["bbox"][2]-b["bbox"][0] for b in cells if b["bounds"][1:4:2] == (col, col+1)
                  and _valid_box(b["bbox"])]
        sheet.column_dimensions[get_column_letter(col+1)].width = max(2, min(80, scale * (median(widths) if widths else (right-left)/columns) / 7))
    thin = Side(style="thin", color="69727B")
    for index, entry in enumerate(cells):
        r0, c0, r1, c1 = entry["bounds"]
        cell = sheet.cell(first+r0, c0+1)
        cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        if r1-r0 > 1 or c1-c0 > 1:
            sheet.merge_cells(start_row=first+r0, start_column=c0+1, end_row=first+r1-1, end_column=c1)
        boxes = assignments.get(index, [])
        if boxes:
            _set_text(cell, "\n".join(_group_lines(boxes)))
            _add_review_notes(cell, [item["field_review"] for item in boxes if "field_review" in item])
        cell.font = Font(name="Microsoft YaHei", size=9)
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        if _valid_box(entry["bbox"]) and r1-r0 == 1:
            box_height = (entry["bbox"][3]-entry["bbox"][1])*scale*.75
            dim = sheet.row_dimensions[first+r0]
            dim.height = max(dim.height or 12, min(120, box_height))
    _write_margins(sheet, rest, positions, first+rows)
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = 1
    sheet.ocr_structure_method = method
