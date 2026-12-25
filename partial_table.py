"""Export the visible bands of a ruled page when a full grid is unavailable."""
from bisect import bisect_right
from collections import defaultdict

import cv2
import numpy as np

from scanned_grid import _add_review_notes, _group_lines, _line_masks, _set_text
from table_excel import _clusters


def _straight_rules(gray):
    """Measure straight, dark rules; reject long Hough segments made of text."""
    scale = min(1., 750 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    width = small.shape[1]
    enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(small)
    candidates = []
    for lower, upper in ((35, 105), (26, 78)):
        lines = cv2.HoughLinesP(cv2.Canny(enhanced, lower, upper), 1, np.pi / 360, 30,
                                minLineLength=max(25, round(width * .25)), maxLineGap=18)
        candidates.extend(_measure_rules(small, scale, lines))
    groups = []
    for candidate in sorted(candidates):
        if groups and candidate[0] - groups[-1][0][0] <= max(8, round(gray.shape[0] * .009)):
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    return [(round(np.median([y for y, _, _ in group])), min(left for _, left, _ in group),
             max(right for _, _, right in group)) for group in groups]


def _measure_rules(small, scale, lines):
    height, width = small.shape
    for x0, y0, x1, y1 in () if lines is None else lines[:, 0]:
        dx, dy = int(x1 - x0), int(y1 - y0)
        if abs(dx) < width * .27 or abs(dy) > abs(dx) * .12:
            continue
        xs = np.rint(np.linspace(x0, x1, 100)).astype(int)
        ys = np.rint(np.linspace(y0, y1, 100)).astype(int)
        if min(ys) < 5 or max(ys) >= height - 5:
            continue
        line = np.min([small[ys + offset, xs] for offset in (-1, 0, 1)], axis=0)
        paper = (small[ys - 4, xs].astype(float) + small[ys + 4, xs]) / 2
        if np.mean(paper - line > 13) < .78:
            continue
        center = (y0 + dy * (width / 2 - x0) / dx) / scale
        yield round(center), round(min(x0, x1) / scale), round(max(x0, x1) / scale)


def detect_partial_table(image):
    height, width = image.shape[:2]
    if min(height, width) < 150:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, vertical = _line_masks(gray)
    axes = _clusters(np.flatnonzero(np.count_nonzero(vertical, axis=0) > height * .18))
    rules = [rule for rule in _straight_rules(gray) if height * .025 < rule[0] < height * .96]
    layout = _table_layout(axes, rules, width)
    if layout:
        return layout

    # Long vertical rules can be missed by directional morphology on a skewed
    # photo. Measure their contrast along the slant, as with horizontal rules.
    tilted = [x for x, top, bottom in _straight_rules(cv2.transpose(gray))
              if bottom - top >= height * .26 and all(abs(x - axis) > width * .025 for axis in axes)]
    return _table_layout(sorted(axes + tilted), rules, width)


def _table_layout(axes, rules, width):
    if len(axes) < 2 or len(rules) < 2:
        return None
    first = min(start for _, start, _ in rules)
    left_edges = [x for x in axes if first - width * .24 < x < first + width * .025]
    left = min(left_edges, default=first)
    last = max(stop for _, _, stop in rules)
    if last - left < width * .45:
        return None
    edges = [x for x in axes if abs(x - last) < width * .06]
    if not edges:
        return None
    right = min(edges, key=lambda x: abs(x - last))
    dividers = [x for x in axes if left + width * .10 < x < right - width * .10
                and sum(start - width * .035 <= x <= stop + width * .035 for _, start, stop in rules) >= 2]
    if not dividers or len(dividers) > 5:
        return None
    # A ruled segment seen on both sides of a divider can stop short of its
    # outer intersections under uneven lighting. Use nearby confirmed edges.
    measured = [(y, left if a < dividers[0] and a - left < width * .24 else a,
                 right if b > dividers[-1] and right - b < width * .16 else b)
                for y, a, b in rules]
    return [left, *dividers, right], measured


def append_partial_table(sheet, layout, items, height):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    xs, rules = layout
    first_y, first_left, first_right = rules[0]
    if (items and first_y < height * .2 and first_right - first_left >= .75 * (xs[-1] - xs[0])
            and min(item["y"] for item in items) > first_y):
        rules = rules[1:]
    else:
        first_y = 0
    ys = [first_y, *[y for y, _, _ in rules], height]
    left_edge, right_edge = xs[0], xs[-1]
    # A header rule crossing a divider can lose parts of both ends in a
    # tilted or shadowed photo. Keep a shared boundary when both sides show it.
    shared = {index for index, (y, a, b) in enumerate(rules, 1)
              if len(xs) == 3 and y < height * .24
              and xs[1] - a > (xs[1] - left_edge) * .20
              and b - xs[1] > (right_edge - xs[1]) * .20}
    thin = Side(style="thin", color="A7B1BA")
    sheet.sheet_view.showGridLines = False
    widths = [max(20, (right - left) / (xs[-1] - xs[0]) * 112) for left, right in zip(xs, xs[1:])]
    row_heights = [max(23., min(260., (b - a) * .07)) for a, b in zip(ys, ys[1:])]
    for col, (left, right) in enumerate(zip(xs, xs[1:]), 1):
        sheet.column_dimensions[get_column_letter(col)].width = widths[col - 1]
        boundaries = [0] + [index for index, (_, a, b) in enumerate(rules, 1)
                            if index in shared or min(b, right) - max(a, left) >= .52 * (right - left)] + [len(ys) - 1]
        entries = defaultdict(list)
        for item in items:
            x0, _, x1, _ = item["bbox"]
            mid = (x0 + x1) / 2
            if (col > 1 and mid < left) or (col < len(xs) - 1 and mid >= right):
                continue
            index = bisect_right([ys[j] for j in boundaries], item["y"]) - 1
            entries[max(0, min(len(boundaries) - 2, index))].append(item)
        for index, (top, bottom) in enumerate(zip(boundaries, boundaries[1:])):
            cell = sheet.cell(top + 1, col)
            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
            if bottom > top + 1:
                sheet.merge_cells(start_row=top + 1, start_column=col, end_row=bottom, end_column=col)
            boxes = entries[index]
            lines = _group_lines(boxes)
            if lines:
                _set_text(cell, "\n".join(lines))
            lengths = [sum(2 if ord(ch) > 255 else 1 for ch in line) for line in lines]
            wrapped = sum(max(1, (int(length) + int(widths[col - 1]) - 1) // int(widths[col - 1]))
                          for length in lengths)
            minimum = 18 + 15 * wrapped
            row_heights[top] = min(390., max(row_heights[top], minimum - sum(row_heights[top + 1:bottom])))
            header = top == 0 and ys[bottom] < height * .22
            cell.font = Font(name="Microsoft YaHei", size=11, bold=header)
            short_index = bool(lines) and all(line.isdecimal() for line in lines)
            cell.alignment = Alignment(horizontal="center" if header or short_index else "left",
                                       vertical="center" if header or short_index else "top", wrap_text=True)
            if header:
                cell.fill = PatternFill(fill_type="solid", fgColor="EAF1F7")
            _add_review_notes(cell, [item["field_review"] for item in boxes if "field_review" in item])
    for row, height_pt in enumerate(row_heights, 1):
        sheet.row_dimensions[row].height = height_pt
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    sheet.print_area = f"A1:{get_column_letter(len(widths))}{len(row_heights)}"
