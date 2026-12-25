"""按图片坐标重建 Excel 页面，保留字段的相对位置和空白。"""
from pathlib import Path
from statistics import median


def page_ranges(items, width):
    """通过两组文字之间的大幅留白识别双页，不读取外部模板。"""
    intervals = sorted((item["bbox"][0], item["bbox"][2]) for item in items)
    if not intervals:
        return [(0, width)]
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    gaps = [(b[0] - a[1], (a[1] + b[0]) / 2) for a, b in zip(merged, merged[1:])]
    for gap, middle in sorted(gaps, reverse=True):
        if gap < width * .1 or not width * .3 < middle < width * .7:
            continue
        left_count = sum(item["bbox"][2] <= middle for item in items)
        right_count = sum(item["bbox"][0] >= middle for item in items)
        if min(left_count, right_count) >= 4:
            return [(0, int(middle)), (int(middle), width)]
    return [(0, width)]


def _lines(items):
    rows = []
    for item in sorted(items, key=lambda v: v["y"]):
        if rows and abs(item["y"] - rows[-1]["y"]) <= .45 * min(item["height"], rows[-1]["height"]):
            row = rows[-1]
            row["items"].append(item)
            row["height"] = min(row["height"], item["height"])
            row["y"] = sum(i["y"] for i in row["items"]) / len(row["items"])
        else:
            rows.append({"y": item["y"], "height": item["height"], "items": [item]})
    return rows


def _append_text_blocks(sheet, items):
    """Use wrapped paragraphs for clearly single-column prose."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from scanned_grid import _add_review_notes

    lines = _lines(items)
    body = []
    for line in lines:
        entries = sorted(line["items"], key=lambda item: item["x"])
        if any(b["bbox"][0] - a["bbox"][2] > line["height"] * 2.5
               for a, b in zip(entries, entries[1:])):
            return False
        line["items"] = entries
        line["text"] = " ".join(item["text"] for item in entries)
        line["left"] = entries[0]["bbox"][0]
        line["title"] = any(item.get("layout_role") == "title" for item in entries)
        text_width = sum(2 if ord(char) > 255 else 1 for char in line["text"])
        line["wraps"] = max(1, (text_width + 87) // 88)
        if not line["title"]:
            body.append(line)
    if len(body) < 4:
        return False
    size = median(line["height"] for line in body)
    margin = median(line["left"] for line in body)
    if (sum(len(line["text"]) >= 16 for line in body) < len(body) * .75 or
            any(abs(line["left"] - margin) > size * 1.6 for line in body)):
        return False
    spacing = median(b["y"] - a["y"] for a, b in zip(body, body[1:]))
    blocks = []
    previous = None
    wrapped_lines = 0
    for line in lines:
        if (previous is None or line["title"] or previous["title"] or wrapped_lines + line["wraps"] > 20
                or line["y"] - previous["y"] > spacing * 1.65
                or line["left"] - previous["left"] > size * .9):
            blocks.append([])
            wrapped_lines = 0
        blocks[-1].append(line)
        wrapped_lines += line["wraps"]
        previous = line
    sheet.column_dimensions["A"].width = 96
    for index, block in enumerate(blocks, 1):
        title = block[0]["title"]
        text = "\n".join(line["text"] for line in block)
        cell = sheet.cell(index, 1, ILLEGAL_CHARACTERS_RE.sub("", text))
        cell.data_type = "s"
        cell.font = Font(name="Microsoft YaHei", size=18 if title else 11, bold=title)
        cell.alignment = Alignment(horizontal="center" if title else "left", vertical="center", wrap_text=True)
        wrapped_lines = sum(line["wraps"] for line in block)
        sheet.row_dimensions[index].height = min(390, 12 + wrapped_lines * (24 if title else 17))
        _add_review_notes(cell, [item["field_review"] for line in block for item in line["items"]
                                 if "field_review" in item])
    sheet.print_area = f"A1:A{len(blocks)}"
    return True


def export_positioned(items, image_size, sketches, output_path):
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.remove(workbook.active)
    append_positioned(workbook, items, image_size, sketches)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def append_positioned(workbook, items, image_size, sketches, page_title=None, ranges=None, source_image=None,
                      side_title=None, ocr=None):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.drawing.image import Image
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from partial_table import append_partial_table, detect_partial_table
    from scanned_grid import _add_review_notes

    width, height = image_size
    sheets = []
    if ranges is None:
        ranges = page_ranges(items, width)
    for index, (left, right) in enumerate(ranges):
        page_items = [item for item in items if left <= (item["bbox"][0] + item["bbox"][2]) / 2 < right]
        page_sketches = [s for s in sketches if left <= (s["bbox"][0] + s["bbox"][2]) / 2 < right]
        cover = bool(page_sketches) or any(item.get("layout_role") == "label" for item in page_items)
        name = "封面" if cover else (side_title or ("左页" if len(ranges) == 2 and index == 0 else f"第{index+1}页"))
        if page_title:
            name = page_title if len(ranges) == 1 else f"{page_title} {'左' if index == 0 else '右'}"
        sheet = workbook.create_sheet(name)
        sheets.append(sheet)
        if cover and not page_title:
            workbook.active = len(workbook.worksheets) - 1
        if source_image is not None and not cover:
            region = source_image[:, left:right]
            local = [{**item, "x": item["x"] - left,
                      "bbox": [item["bbox"][0] - left, item["bbox"][1],
                               item["bbox"][2] - left, item["bbox"][3]]} for item in page_items]
            from direct_recognize import PageOCR
            if isinstance(ocr, PageOCR):
                from table_structure import recover_model_table, append_model_table
                recovered = recover_model_table(region, local, ocr)
                if recovered is not None:
                    append_model_table(sheet, recovered)
                    continue
            layout = detect_partial_table(region)
            if layout:
                append_partial_table(sheet, layout, local, height)
                sheet.ocr_structure_method = "partial_table"
                continue
        sheet.sheet_view.showGridLines = False
        if not cover and _append_text_blocks(sheet, page_items):
            continue
        lines = _lines(page_items)
        columns = max(40, max((len(line["items"]) for line in lines), default=0))
        rows = max(100, len(lines) * 3)
        page_width = right - left
        display_width = 800
        scale = display_width / page_width
        display_height = height * scale
        row_height = display_height / rows * .75
        column_width = (display_width / columns - 5) / 7
        for column in range(1, columns + 1):
            sheet.column_dimensions[get_column_letter(column)].width = column_width
        for row in range(1, rows + 1):
            sheet.row_dimensions[row].height = row_height
        sheet.sheet_view.zoomScale = 85
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "portrait"
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
        sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
        sheet.print_options.horizontalCentered = True
        sheet.print_area = f"A1:{get_column_letter(columns)}{rows}"
        sheet.page_margins.left = sheet.page_margins.right = .25
        sheet.page_margins.top = sheet.page_margins.bottom = .25
        # 草图中的标注由原图保留，不再在图上叠加重复的 OCR 文字。
        text_items = [item for item in page_items if not any(
            s["bbox"][0] <= (item["bbox"][0]+item["bbox"][2])/2 <= s["bbox"][2]
            and s["bbox"][1] <= item["y"] <= s["bbox"][3] for s in page_sketches)]
        lines = _lines(text_items)
        used = set()
        thin = Side(style="thin", color="B8C2CC")
        previous_bottom = 0
        for line_index, line in enumerate(lines):
            entries = sorted(line["items"], key=lambda i: i["x"])
            top = min(i["bbox"][1] for i in entries)
            bottom = max(i["bbox"][3] for i in entries)
            r0 = max(previous_bottom + 1, int(top / height * rows) + 1)
            r1 = min(rows, max(r0, int(bottom / height * rows) + 1))
            if line_index + 1 < len(lines):
                next_top = min(i["bbox"][1] for i in lines[line_index+1]["items"])
                r1 = max(r0, min(r1, int(next_top / height * rows)))
            previous_bottom = r1
            previous_right = 0
            for entry_index, item in enumerate(entries):
                x0, y0, x1, y1 = item["bbox"]
                if item.get("layout_role") == "title" and len(entries) == 1:
                    x0, x1 = left + page_width * .06, right - page_width * .06
                if entry_index:
                    x0 = max(x0, (entries[entry_index-1]["bbox"][2] + x0) / 2)
                if entry_index + 1 < len(entries):
                    x1 = min(x1, (x1 + entries[entry_index+1]["bbox"][0]) / 2)
                last_available = columns - (len(entries)-entry_index-1)
                c0 = max(previous_right + 1, min(last_available, int((x0-left) / page_width * columns) + 1))
                c1 = min(last_available,
                         max(c0, int((x1-left) / page_width * columns) + 1))
                # 邻近 OCR 框可能重叠，优先缩短合并范围，禁止覆盖已写入的字段。
                while c0 <= c1 and any((r, c0) in used for r in range(r0, r1+1)):
                    c0 += 1
                if c0 > c1:
                    raise ValueError("字段位置重叠，无法在 Excel 中安全放置")
                cells = {(r, c) for r in range(r0, r1+1) for c in range(c0, c1+1)}
                if used.intersection(cells):
                    raise ValueError("字段位置重叠，无法在 Excel 中安全放置")
                used.update(cells)
                previous_right = c1
                if c0 != c1 or r0 != r1:
                    sheet.merge_cells(start_row=r0, end_row=r1, start_column=c0, end_column=c1)
                cell = sheet.cell(r0, c0, ILLEGAL_CHARACTERS_RE.sub("", item["text"]))
                cell.data_type = "s"
                is_title = item.get("layout_role") == "title" or (y1-y0) > height * .09
                is_header = item["y"] < height * .13 and len(item["text"]) >= 5
                text_size = 22 if is_title else (16 if is_header else 11)
                # 单元格宽度优先容纳完整字段，较长的公司名等按可用宽度收缩。
                text_width = sum(1 if ord(char) > 255 else .55 for char in item["text"])
                fit_size = (c1-c0+1) * display_width / columns * .75 / max(1, text_width)
                text_size = min(text_size, max(8, fit_size))
                cell.font = Font(name="Microsoft YaHei", size=round(text_size, 1), bold=is_title or is_header)
                cell.alignment = Alignment(horizontal="center" if is_title or is_header else "left",
                                           vertical="center", wrap_text=True)
                if "field_review" in item:
                    _add_review_notes(cell, [item["field_review"]])
                if cover and (item.get("layout_role") == "value" or
                              item.get("layout_role") is None and any(label in item["text"] for label in
                                  ("孔号", "孔号数", "工程名称", "孔深", "深度", "标高", "钻机", "日期", "里程", "座标"))):
                    cell.border = Border(bottom=thin)
        for sketch in page_sketches:
            x0, y0, x1, y1 = sketch["bbox"]
            picture = Image(str(sketch["path"]))
            picture.width = round((x1-x0) * scale)
            picture.height = round((y1-y0) * scale)
            c = max(1, int((x0-left)/page_width*columns)+1)
            r = max(1, int(y0/height*rows)+1)
            sheet.add_image(picture, f"{get_column_letter(c)}{r}")
    return sheets
