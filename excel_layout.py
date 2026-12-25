"""Size visible text using the final Excel cell and merge spans."""
from copy import copy
from math import ceil
from unicodedata import east_asian_width
from openpyxl.utils import get_column_letter


def _line_width(text, font_size):
    # Excel widths are in Normal-font digit widths (roughly seven pixels).
    units = sum(2 if east_asian_width(ch) in "WFA" else 1 for ch in text)
    return units * font_size / 10


def _text_height(cell, width):
    size = cell.font.sz or 11
    available = max(1, width - 1.6)
    lines = sum(max(1, ceil(_line_width(line, size) / available)) for line in str(cell.value).split("\n"))
    return 6 + lines * (size * 1.55 + 1)


def fit_cells(sheet):
    """Grow narrow columns and distribute required height across merged rows."""
    spans = {(m.min_row, m.min_col): (m.max_row, m.max_col) for m in sheet.merged_cells.ranges}
    widths = {i: sheet.column_dimensions[get_column_letter(i)].width for i in range(1, sheet.max_column+1)}
    cells = []
    for row in sheet:
        for cell in row:
            if cell.value is None or not str(cell.value).strip():
                continue
            bottom, right = spans.get((cell.row,cell.column),(cell.row,cell.column))
            cells.append((cell,bottom,right))
            if right == cell.column:
                size = cell.font.sz or 11
                longest = max(_line_width(line,size) for line in str(cell.value).split("\n"))
                widths[right] = max(widths[right], min(30, longest+2))
    for cell,bottom,right in cells:
        cols = range(cell.column,right+1)
        width = sum(widths[c] for c in cols)
        if _text_height(cell,width) > 405*(bottom-cell.row+1):
            # Excel limits individual row heights. Use more horizontal space
            # before considering a smaller font for unusually long text.
            while _text_height(cell,width)>405*(bottom-cell.row+1) and min(widths[c] for c in cols)<255:
                for c in cols:
                    widths[c] = min(255,widths[c]+4)
                width = sum(widths[c] for c in cols)
    for col,width in widths.items():
        sheet.column_dimensions[get_column_letter(col)].width = width
    for cell,bottom,right in sorted(cells,key=lambda c:c[1]-c[0].row):
        width = sum(widths[c] for c in range(cell.column,right+1))
        needed = _text_height(cell,width)
        if needed>405*(bottom-cell.row+1):
            font = copy(cell.font)
            while font.sz>6 and needed>405*(bottom-cell.row+1):
                font.sz -= .5
                cell.font = font
                needed = _text_height(cell,width)
        alignment = copy(cell.alignment)
        alignment.wrap_text = True
        alignment.shrink_to_fit = False
        cell.alignment = alignment
        rows = range(cell.row,bottom+1)
        heights = [sheet.row_dimensions[r].height or 15 for r in rows]
        if needed>sum(heights):
            extra = (needed-sum(heights))/len(heights)
            for row,height in zip(rows,heights):
                sheet.row_dimensions[row].height = min(405,height+extra)
