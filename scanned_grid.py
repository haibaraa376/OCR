"""Recover editable cells from the ruled grid of a scanned PDF page."""
from bisect import bisect_right
from collections import defaultdict

import cv2
import numpy as np

from table_excel import _clusters


def _line_masks(gray):
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 35, 7)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(16, width // 22)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(16, height // 45), 1), np.uint8))
    return horizontal, vertical


def _deskew(image, gray):
    height, width = gray.shape
    scale = min(1., 600 / width)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    slopes = []
    for mask, swap in zip(_line_masks(small), (False, True)):
        lines = cv2.HoughLinesP(mask, 1, np.pi / 1000, 45, minLineLength=60, maxLineGap=16)
        slope = 0.
        if lines is not None:
            dx, dy = np.diff(lines[:, 0].reshape(-1, 2, 2), axis=1)[:, 0].T
            run, rise = (dy, dx) if swap else (dx, dy)
            valid = np.abs(rise) < .055 * np.abs(run)
            if valid.sum() >= 4:
                slope = float(np.median(rise[valid] / run[valid]))
        slopes.append(slope)
    sy, sx = slopes
    matrix = np.float32([[1, -sx, sx * height / 2], [-sy, 1, sy * width / 2]])
    return cv2.warpAffine(image, matrix, (width, height), borderValue=(255, 255, 255))


def _regular_rows(candidates, height):
    """Find a run of ruled rows, bridging up to two faint lines in the run."""
    deltas = np.diff(candidates)
    ordinary = deltas[(deltas >= height * .012) & (deltas <= height * .055)]
    if len(ordinary) < 6:
        return []
    pitch = float(np.median(ordinary))
    best = []
    for index, start in enumerate(candidates):
        run = [start]
        for y in candidates[index + 1:]:
            gap = y - run[-1]
            steps = round(gap / pitch)
            if steps > 3:
                break
            if steps and abs(gap - steps * pitch) <= pitch * .22:
                prev = run[-1]
                run.extend(round(prev + gap * step / steps) for step in range(1, steps + 1))
        if len(run) > len(best):
            best = run
    return best if len(best) >= 8 else []


def _axes(horizontal, vertical):
    height, width = horizontal.shape
    coverage = np.count_nonzero(horizontal, axis=1)
    candidates = _clusters(np.flatnonzero(coverage > width * .18))
    body = _regular_rows(candidates, height)
    if not body:
        return None
    pitch = float(np.median(np.diff(body)))
    above = [y for y in candidates if pitch * .35 < body[0] - y < pitch * 6]
    if not above:
        return None
    top = above[0]
    spans = []
    for y in [*above, *body]:
        ink = np.flatnonzero(np.any(horizontal[max(0, y - 6):y + 7], axis=0))
        if len(ink) > width * .18:
            spans.append((int(ink[0]), int(ink[-1])))
    if len(spans) < 6:
        return None
    left = round(float(np.median([a for a, _ in spans])))
    # Some forms have a tall notes column with no horizontal lines between its edges.
    right = round(float(np.median(sorted(b for _, b in spans)[-4:])))
    if right - left < width * .35:
        return None
    profile = np.count_nonzero(vertical[body[0]:body[-1]], axis=0)
    columns = _clusters(np.flatnonzero(profile > (body[-1] - body[0]) * .12))
    for border in ("left", "right"):
        edge = left if border == "left" else right
        nearby = [x for x in columns if abs(x - edge) <= 18]
        if nearby:
            edge = min(nearby, key=lambda x: abs(x - edge))
        if border == "left":
            left = edge
        else:
            right = edge
    xs = [left, *[x for x in columns if left + 20 < x < right - 20], right]
    if len(xs) < 5:
        return None
    header = _clusters(np.flatnonzero(coverage > (right - left) * .12))
    ys = [top, *[y for y in header if top + 15 < y < body[0] - 15], *body]
    return xs, ys, ys.index(body[0])


def _grid_cells(horizontal, vertical, xs, ys, header_rows):
    """Merge adjacent bands where the corresponding divider is absent."""
    table = []
    active = {}
    body_dividers = [
        sum(_horizontal_wall(horizontal, y, a, b) for y in ys[header_rows + 1:-1])
        >= .76 * (len(ys) - header_rows - 2)
        for a, b in zip(xs, xs[1:])
    ]
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        borders = [0]
        for col, x in enumerate(xs[1:-1], 1):
            strip = vertical[top + 4:bottom - 4, x - 11:x + 12]
            if row >= header_rows or (strip.size and np.mean(np.any(strip, axis=1)) >= .35):
                borders.append(col)
        borders.append(len(xs) - 1)
        next_active = {}
        for c0, c1 in zip(borders, borders[1:]):
            key = (c0, c1)
            wall = _horizontal_wall(horizontal, top, xs[c0], xs[c1])
            if row > header_rows and all(body_dividers[c0:c1]):
                wall = True
            if key in active and not wall:
                cell = active[key]
                cell[2] = row + 1
            else:
                cell = [row, c0, row + 1, c1]
                table.append(cell)
            next_active[key] = cell
        active = next_active
    return table


def _horizontal_wall(mask, y, left, right):
    strip = mask[max(0, y - 8):y + 9, left + 6:right - 6]
    return bool(strip.size and np.mean(np.any(strip, axis=0)) >= .58)


def detect_scanned_grid(image):
    """Rectify the page if needed and measure the actual grid in pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    horizontal, vertical = _line_masks(gray)
    axes = _axes(horizontal, vertical)
    if axes is None:
        image = _deskew(image, gray)
        horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        axes = _axes(horizontal, vertical)
    if axes is None:
        return None
    xs, ys, header_rows = axes
    cells = _grid_cells(horizontal, vertical, xs, ys, header_rows)
    return image, xs, ys, header_rows, cells


def _group_lines(items):
    from direct_recognize import text_rows

    return [" ".join(row) for row in text_rows(items)]


def split_crossing_items(grid, items, ocr):
    """Re-read text boxes spanning multiple actual cells through the cell borders."""
    from direct_recognize import _ocr_items

    image, xs, ys, _, bounds = grid
    by_row = defaultdict(list)
    for r0, c0, r1, c1 in bounds:
        for row in range(r0, r1):
            by_row[row].append((xs[c0], xs[c1]))
    crops, sources = [], []
    for index, item in enumerate(items):
        x0, y0, x1, y1 = item["bbox"]
        row = bisect_right(ys, item["y"]) - 1
        spans = [(left, right) for left, right in by_row[row]
                 if min(x1, right) - max(x0, left) >= 18]
        if len(spans) < 2:
            continue
        for left, right in spans:
            x = max(left + 2, int(x0) - 3)
            y = max(ys[0], int(y0) - 4)
            end = min(right - 2, int(x1) + 4)
            crop = image[y:min(image.shape[0], int(y1) + 5), x:end]
            if not crop.size:
                continue
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            crops.append(crop)
            sources.append((index, x, y))

    recognized = defaultdict(list)
    for start in range(0, len(crops), 24):
        batch = crops[start:start + 24]
        predictions = list(ocr.predict(batch))
        if len(predictions) != len(batch):
            continue
        for prediction, (index, x, y) in zip(predictions, sources[start:start + 24]):
            reading = _ocr_items([prediction])
            if not reading:
                continue
            for item in reading:
                a, b, c, d = item["bbox"]
                item["bbox"] = [x + (a-12)/2, y + (b-12)/2, x + (c-12)/2, y + (d-12)/2]
                item["x"] = item["bbox"][0]
                item["y"] = (item["bbox"][1] + item["bbox"][3])/2
                item["height"] /= 2
            recognized[index].append(reading)
    updated = []
    for index, item in enumerate(items):
        readings = recognized.get(index, [])
        if len(readings) >= 2:
            updated.extend(entry for reading in readings for entry in reading)
        else:
            updated.append(item)
    return updated


def _write_margins(sheet, items, columns, row):
    """Keep printed page metadata and signatures outside the table."""
    from openpyxl.styles import Alignment, Font

    if not items:
        return 0
    groups = []
    for item in sorted(items, key=lambda item: item["y"]):
        if groups and abs(groups[-1][0]["y"] - item["y"]) <= max(9, item["height"] * .65):
            groups[-1].append(item)
        else:
            groups.append([item])
    for offset, group in enumerate(groups):
        starts = defaultdict(list)
        for item in group:
            col = min(len(columns) - 1, max(1, bisect_right(columns, item["x"] + 4)))
            starts[col].append(item)
        groups_by_column = sorted(starts)
        sheet.row_dimensions[row + offset].height = 20
        for col, stop in zip(groups_by_column, groups_by_column[1:] + [len(columns)]):
            if stop > col + 1:
                sheet.merge_cells(start_row=row + offset, start_column=col,
                                  end_row=row + offset, end_column=stop - 1)
            cell = sheet.cell(row + offset, col)
            _set_text(cell, " ".join(_group_lines(starts[col])))
            cell.font = Font(name="Microsoft YaHei", size=9)
            cell.alignment = Alignment(vertical="center", shrink_to_fit=True)
    return len(groups)


def _set_text(cell, text):
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    cell.value = ILLEGAL_CHARACTERS_RE.sub("", text)
    cell.data_type = "s"


def append_scanned_grid(workbook, grid, items, title):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    _, xs, ys, header_rows, bounds = grid
    sheet = workbook.create_sheet(title)
    sheet.sheet_view.showGridLines = False
    scale = 950 / (xs[-1] - xs[0])
    for col, (left, right) in enumerate(zip(xs, xs[1:]), 1):
        sheet.column_dimensions[get_column_letter(col)].width = max(2, (scale * (right - left) - 5) / 7)
    top_items = [item for item in items if item["y"] < ys[0] - 4]
    bottom_items = [item for item in items if item["y"] > ys[-1] + 4]
    first = 1 + _write_margins(sheet, top_items, xs, 1)
    for row, (top, bottom) in enumerate(zip(ys, ys[1:]), first):
        sheet.row_dimensions[row].height = max(10, (bottom - top) * scale * .75)
    locations = { (row, col): index for index, (r0, c0, r1, c1) in enumerate(bounds)
                  for row in range(r0, r1) for col in range(c0, c1) }
    entries = defaultdict(list)
    for item in items:
        if not ys[0] - 4 <= item["y"] <= ys[-1] + 4:
            continue
        x0, _, x1, _ = item["bbox"]
        x = (x0 + x1) / 2
        if not xs[0] - 12 <= x <= xs[-1] + 12:
            continue
        row = min(len(ys) - 2, max(0, bisect_right(ys, item["y"]) - 1))
        col = min(len(xs) - 2, max(0, bisect_right(xs, x) - 1))
        entries[locations[row, col]].append(item)
    thin = Side(style="thin", color="69727B")
    for index, (r0, c0, r1, c1) in enumerate(bounds):
        sheet_row, sheet_col = first + r0, c0 + 1
        cell = sheet.cell(sheet_row, sheet_col)
        cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        if r1 > r0 + 1 or c1 > c0 + 1:
            sheet.merge_cells(start_row=sheet_row, start_column=sheet_col,
                              end_row=first + r1 - 1, end_column=c1)
        boxes = entries.get(index, [])
        if boxes:
            lines = _group_lines(boxes)
            if r0 >= header_rows and r1 - r0 > 2:
                lines = []
                last_y = ys[r0]
                pitch = float(np.median(np.diff(ys[header_rows:])))
                for chunk in sorted(boxes, key=lambda item: (item["y"], item["x"])):
                    y = chunk["bbox"][1]
                    lines.extend([""] * max(0, round((y - last_y) / pitch) - 1))
                    lines.append(chunk["text"])
                    last_y = max(y, last_y)
            _set_text(cell, "\n".join(lines))
        header = r0 < header_rows
        cell.font = Font(name="Microsoft YaHei", size=9 if header else 8, bold=header)
        cell.alignment = Alignment(horizontal="center" if header or (xs[c1] - xs[c0] < 170) else "left",
                                   vertical="top" if r1 - r0 > 2 and not header else "center", wrap_text=True)
    last = first + len(ys) - 1
    footer_rows = _write_margins(sheet, bottom_items, xs, last)
    sheet.freeze_panes = f"A{first + header_rows}"
    sheet.page_setup.orientation = "portrait"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    sheet.print_area = f"A1:{get_column_letter(len(xs) - 1)}{last + footer_rows - 1}"
