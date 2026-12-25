"""从照片自身的表格线恢复日志列，保留原表头和柱状剖面。"""
from pathlib import Path
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from align import _table_corners
from image_io import write_image


def _clusters(indices):
    if not len(indices):
        return []
    return [int(round(float(np.mean(group)))) for group in
            np.split(indices, np.flatnonzero(np.diff(indices) > 8) + 1) if len(group)]


def header_cells(image, xs, body_top):
    """从表头实际分隔线恢复分组及纵横合并关系。"""
    gray = cv2.cvtColor(image[:body_top], cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 35, 10)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                 np.ones((1, max(25, image.shape[1]//40)), np.uint8))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((20, 1), np.uint8))
    ys = _clusters(np.flatnonzero(np.count_nonzero(horizontal, axis=1) > image.shape[1]*.06))
    ys = [0] + [y for y in ys if 15 < y < body_top-15] + [body_top]
    cells = []
    for top, bottom in zip(ys, ys[1:]):
        starts = [0]
        for col, x in enumerate(xs[1:-1], 1):
            tolerance = min(24, max(8, min(x-xs[col-1], xs[col+1]-x)//3))
            strip = vertical[top+3:bottom-3, max(0,x-tolerance):x+tolerance+1]
            if strip.size and np.mean(np.any(strip, axis=1)) > .5:
                starts.append(col)
        starts.append(len(xs)-1)
        for c0, c1 in zip(starts, starts[1:]):
            x0, x1 = xs[c0], xs[c1]
            strip = horizontal[max(0,top-8):min(body_top,top+9), x0+5:x1-5]
            has_line = bool(strip.size and np.mean(np.any(strip, axis=0)) > .5)
            previous = next((c for c in reversed(cells)
                             if c["column_start"] == c0 and c["column_end"] == c1 and c["bottom"] == top), None)
            if previous is not None and not has_line:
                previous["bottom"] = bottom
            else:
                cells.append({"column_start": c0, "column_end": c1, "top": top, "bottom": bottom})
    return cells


def _horizontal_header(crop):
    """将窄列中逐字竖排的印刷字临时横向拼接供 OCR，输出仍为文字。"""
    if crop.shape[0] <= crop.shape[1]*2.4:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(30, crop.shape[0]//3), 1), np.uint8))
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(15, crop.shape[1]//2)), np.uint8))
    ink = cv2.subtract(ink, cv2.bitwise_or(v, h))
    active = np.flatnonzero(np.count_nonzero(ink, axis=1) > max(2, crop.shape[1]*.06))
    if not len(active):
        return crop
    groups = np.split(active, np.flatnonzero(np.diff(active)>4)+1)
    if len(groups) < 3:
        return crop
    pieces = []
    for group in groups:
        if len(group) < 4:
            continue
        strip = ink[group[0]:group[-1]+1]
        columns = np.flatnonzero(np.any(strip, axis=0))
        if not len(columns):
            continue
        glyph = 255-strip[:, columns[0]:columns[-1]+1]
        pieces.append(cv2.resize(glyph, (max(8, round(glyph.shape[1]*40/glyph.shape[0])), 40)))
    if not pieces:
        return crop
    result = np.full((48, sum(p.shape[1]+6 for p in pieces)+6), 255, np.uint8)
    x = 6
    for piece in pieces:
        result[4:44, x:x+piece.shape[1]] = piece
        x += piece.shape[1]+6
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def _header_text(text):
    # 仅纠正印刷表头的近似识别，不修改正文数据或限定字段位置。
    text = re.sub(r"\s+", "", text).translate(str.maketrans({"（": "(", "）": ")"}))
    labels = ("月日及班次时间", "作业名称及纯钻时间", "钻进深度(m)(取原样及试验深度)",
              "钻头直径mm", "岩心", "岩心长度(m)", "采取率%", "同次编号", "岩层名称及特征",
              "柱状剖面1:50或1:100", "层深和层厚(m)", "钻进情况(卡钻、漏水、涌升等)",
              "套管加固", "直径mm", "累计深度(m)", "标贯试验", "贯入击数(次)", "钻杆长度(m)",
              "校正击数(次)", "含水量", "初见水位(m)", "稳定水位(m)", "稳定时间(h)",
              "送试验件", "水样号数", "岩土号数")
    scores = sorted(((SequenceMatcher(None, text, label).ratio(), label) for label in labels), reverse=True)
    if scores[0][0] >= .84 and scores[0][0]-scores[1][0] >= .06:
        return scores[0][1]
    return text


def is_section_header(text):
    """只接受原页表头中完整的字段名称，不凭模板名称或单个词判断。"""
    return "柱状剖面" in re.sub(r"\s+", "", text)


def _display_header(text, vertical):
    if vertical:
        match = re.fullmatch(r"(.*?)(\([^()]*\)|mm|%)", text)
        return "\n".join(list(match[1])+[match[2]]) if match else "\n".join(text)
    return {"柱状剖面1:50或1:100": "柱状剖面\n1:50\n或1:100",
            "作业名称及纯钻时间": "作业名称\n及\n纯钻时间",
            "钻进深度(m)(取原样及试验深度)": "钻进深度\n(m)\n(取原样及\n试验深度)",
            "钻进情况(卡钻、漏水、涌升等)": "钻进情况\n(卡钻、\n漏水、涌升\n等)",
            "岩层名称及特征": "岩层名称\n及特征"}.get(text, text)


def _clipped_table_corners(page, gray):
    """Close a contour at the photo edge when long rules visibly run out of frame."""
    from partial_table import _straight_rules

    height, width = gray.shape
    rules = _straight_rules(gray)
    for edge in (0, width - 1):
        touching = [y for y, start, end in rules
                    if end - start > width * .45 and min(abs(start - edge), abs(end - edge)) < width * .025]
        if len(touching) < 3 or touching[0] > height * .22 or touching[-1] < height * .72:
            continue
        # The temporary stroke only connects the contour. OCR and line
        # detection still use the original pixels up to the frame edge.
        outlined = page.copy()
        x = 7 if edge == 0 else width - 8
        inset = max(4, round(height * .009))
        cv2.line(outlined, (x, touching[0] + inset), (x, touching[-1] - inset), (15, 15, 15), 7)
        corners = _table_corners(outlined)
        side = [0, 3] if edge == 0 else [1, 2]
        if corners is not None and np.all(np.abs(corners[side, 0] - edge) < width * .03):
            return corners
    return None


def detect_column_table(page):
    """Recover one table even when the paper bows between its outer corners."""
    from scanned_grid import _line_masks

    corners = _table_corners(page)
    if corners is None:
        corners = _clipped_table_corners(page, cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
        if corners is None:
            return None
    w = round(max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])))
    h = round(max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1])))
    if min(w, h) < 80:
        return None
    matrix = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
    picture = cv2.warpPerspective(page, matrix, (w, h))
    horizontal, vertical = _line_masks(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    # Count support across a narrow band so a curved line still has a single
    # position. The header separators must span most of the measured table.
    connected = cv2.dilate(horizontal, np.ones((max(7, round(h * .015)) | 1, 1), np.uint8))
    coverage = np.count_nonzero(connected, axis=1)
    header_lines = [y for y in _clusters(np.flatnonzero(coverage > w * .52)) if h * .08 < y < h * .30]
    if len(header_lines) < 2:
        return None
    body_top = header_lines[-1]
    body = vertical[body_top:round(h * .97)]
    candidates = _clusters(np.flatnonzero(np.count_nonzero(body, axis=0) > len(body) * .14))
    columns = [0]
    tolerance = max(6, round(w * .008))
    for x in candidates:
        if not 12 < x < w - 12:
            continue
        alongside = np.any(body[:, max(0, x - tolerance):x + tolerance + 1], axis=1)
        transitions = np.flatnonzero(np.diff(np.r_[False, alongside, False]))
        # Dashed strokes inside a profile can be dark enough to produce
        # peaks, but a column boundary is continuous across the body.
        if max(transitions[1::2] - transitions[::2], default=0) > len(body) * .36:
            columns.append(x)
    columns.append(w)
    if len(columns) < 6:
        return None
    footer_matrix = np.float64([[1, 0, 0], [0, 1, -h], [0, 0, 1]]) @ matrix
    footer = cv2.warpPerspective(page, footer_matrix, (w, max(24, round(h * .09))),
                                 borderValue=(255, 255, 255))
    return {"image": picture, "columns": columns, "body_top": body_top, "footer_image": footer,
            "source_transform": (page, matrix)}


def recognize_tables(tables, ocr, output_dir, first_page=1):
    """逐列 OCR，不让相邻列数据串列；所有坐标以矫正后的表格为准。"""
    from direct_recognize import _ocr_items, text_rows
    from handwriting_review import review_column_fields
    from log_fields import _signature, reread_unruled_signatures
    from ocr_refine import recognize_region
    from column_layout import logical_cells, read_margin

    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    all_items = []
    for ordinal, table in enumerate(tables):
        index = first_page + ordinal
        image, xs, body_top = table["image"], table["columns"], table["body_top"]
        write_image(images_dir / f"table_{index:02d}.png", image)
        headers = _ocr_items(ocr.predict(image[:body_top]))
        table["headers"] = headers
        table["header_cells"] = header_cells(image, xs, body_top)
        for cell in table["header_cells"]:
            x0, x1 = xs[cell["column_start"]], xs[cell["column_end"]]
            inset = max(1, min(5, (x1 - x0) // 40))
            crop = image[cell["top"] + 4:cell["bottom"] - 3, x0 + inset:x1 - inset]
            pieces = []
            if crop.size:
                crop = _horizontal_header(crop)
                crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                pieces = recognize_region(crop, ocr)
            if not pieces:
                pieces = [item for item in headers if
                          x0 <= (item["bbox"][0]+item["bbox"][2])/2 <= x1
                          and cell["top"] <= item["y"] <= cell["bottom"]]
            cell["text"] = _header_text("".join(text for row in text_rows(pieces) for text in row))
            cell["reviews"] = [item["field_review"] for item in pieces if "field_review" in item]
        table["data"] = []
        table["figures"] = []
        print(f"正在按原表列识别第 {index} 页，共 {len(xs)-1} 列", flush=True)
        for column, (x0, x1) in enumerate(zip(xs, xs[1:])):
            # 先在列内识别表头，识别竖排分行的“柱状 / 剖面”。
            header_items = _ocr_items(ocr.predict(image[:body_top, x0:x1])) if column == 0 else []
            header = re.sub(r"\s+", "", "".join(item["text"] for item in header_items))
            if is_section_header(header) or any(
                cell["column_start"] == column and cell["column_end"] == column + 1
                and is_section_header(cell["text"]) for cell in table["header_cells"]):
                path = images_dir / f"column_section_{index:02d}.png"
                write_image(path, image[body_top:, x0:x1])
                table["figures"].append({"name": "柱状剖面", "path": path, "column": column})
                table["data"].append([])
                print(f"柱状剖面：{path}", flush=True)
                continue
            # 内缩边框，避免相邻列内容进入当前字段。
            pad = min(3, max(0, (x1-x0)//10))
            crop = image[body_top+2:, x0+pad:x1-pad]
            entries = recognize_region(crop, ocr)
            for item in entries:
                item["x"] += x0 + pad
                item["bbox"][0] += x0 + pad
                item["bbox"][2] += x0 + pad
                item["bbox"][1] += body_top+2
                item["bbox"][3] += body_top+2
                item["y"] += body_top+2
            table["data"].append(sorted(entries, key=lambda item: item["y"]))
        table["review"] = review_column_fields(table, ocr)
        table["review"]["header_cells"] = [review for cell in table["header_cells"]
                                           for review in cell.get("reviews", [])]
        table["footer"] = []
        if "footer_image" in table:
            footer = table["footer_image"]
            names = [item for item in recognize_region(footer, ocr) if _signature(item["text"])]
            table["footer"], table["review"]["signature_cells"] = reread_unruled_signatures(footer, names, ocr)
        for item in table["footer"]:
            top = image.shape[0]
            item["y"] += top
            item["bbox"][1] += top
            item["bbox"][3] += top
        table["layout"] = logical_cells(table)
        if table["layout"]:
            table["margin"] = read_margin(table, ocr)
            table["review"]["logical_rows"] = len(table["layout"][0])-1
        # JSON 保持纯识别文字；Excel 的行列位置由专用表格导出处理。
        offset = sum(t["image"].shape[1] + 100 for t in tables[:ordinal])
        for item in headers + [item for column in table["data"] for item in column] + table["footer"]:
            shifted = dict(item, bbox=list(item["bbox"]))
            shifted["x"] += offset
            shifted["bbox"][0] += offset
            shifted["bbox"][2] += offset
            all_items.append(shifted)
    return all_items


def _aligned_rows(table, rows):
    """消除同一手写行不同列文字框的细小高低差，不合并同列的两条记录。"""
    groups = []
    entries = [(col, item) for col, column in enumerate(table["data"]) for item in column]
    for col, item in sorted(entries, key=lambda pair: pair[1]["y"]):
        item_height = item["bbox"][3]-item["bbox"][1]
        candidates = [group for group in groups[-5:] if col not in group["columns"] and
                      max(item_height, group["height"]) <= 1.5*max(1, min(item_height, group["height"])) and
                      abs(item["y"]-group["y"]) <= .45*min(item["bbox"][3]-item["bbox"][1], group["height"])]
        if candidates:
            group = min(candidates, key=lambda g: abs(item["y"]-g["y"]))
            group["items"].append(item)
            group["columns"].add(col)
            group["y"] = sum(i["y"] for i in group["items"])/len(group["items"])
        else:
            groups.append({"y": item["y"], "height": item["bbox"][3]-item["bbox"][1],
                           "columns": {col}, "items": [item]})
    return {id(item): int(min(i["bbox"][1] for i in group["items"])/table["image"].shape[0]*rows)+1
            for group in groups for item in group["items"]}


def export_tables(tables, output_path):
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.remove(workbook.active)
    sheets = append_tables(workbook, tables)
    workbook.save(output_path)
    return sheets


def append_tables(workbook, tables, page_title=None):
    from openpyxl.drawing.image import Image
    from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
    from openpyxl.drawing.xdr import XDRPositiveSize2D
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from scanned_grid import _add_review_notes, _write_margins
    from date_shift import is_date_shift_header

    sheets = []
    for index, table in enumerate(tables):
        name = ("左页" if index == 0 else "右页") if len(tables) == 2 else "表格"
        if page_title:
            name = page_title if len(tables) == 1 else f"{page_title} {name}"
        sheet = workbook.create_sheet(name)
        sheets.append(sheet)
        if table.get("layout"):
            from column_layout import write_cells
            write_cells(sheet, table)
            continue
        image, xs, body_top = table["image"], table["columns"], table["body_top"]
        height, width = image.shape[:2]
        scale = 1000/width
        rows = 300
        header_row = int(body_top/height*rows)+1
        row_points = height*scale/rows*.75
        aligned_rows = _aligned_rows(table, rows)
        date_columns = {col for header in table.get("header_cells", [])
                        if is_date_shift_header(header.get("text", ""))
                        for col in range(header["column_start"], header["column_end"])}
        thin = Side(style="thin", color="808080")
        for row in range(1, rows+1):
            sheet.row_dimensions[row].height = row_points
        for col, (x0, x1) in enumerate(zip(xs, xs[1:]), 1):
            is_date = col - 1 in date_columns
            sheet.column_dimensions[get_column_letter(col)].width = max(12 if is_date else 1, ((x1-x0)*scale-5)/7)
            for row in range(header_row, rows+1):
                sheet.cell(row, col).border = Border(left=thin, right=thin,
                    top=thin if row==header_row else Side(), bottom=thin if row==rows else Side())
            entries = table["data"][col-1]
            previous_bottom = header_row-1
            for item_index, item in enumerate(entries):
                top = max(previous_bottom+1, header_row, aligned_rows[id(item)])
                bottom = max(top, min(rows, int(item["bbox"][3]/height*rows)+1))
                if item_index+1 < len(entries):
                    next_top = int(entries[item_index+1]["bbox"][1]/height*rows)
                    bottom = max(top, min(bottom, next_top))
                previous_bottom = bottom
                if top != bottom:
                    sheet.merge_cells(start_row=top, end_row=bottom, start_column=col, end_column=col)
                cell = sheet.cell(top, col, ILLEGAL_CHARACTERS_RE.sub("", item["text"]))
                cell.data_type = "s"
                units = sum(1 if ord(char)>255 else .55 for char in item["text"])
                text_size = 10 if is_date else min(10, max(7, (x1-x0)*scale*.75/max(1, units)))
                cell.font = Font(name="Microsoft YaHei", size=round(text_size, 1))
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                if "field_review" in item:
                    _add_review_notes(cell, [item["field_review"]])
        # 表头始终为可编辑的文字和合并单元格；只有图形字段嵌入图片。
        from openpyxl.styles import PatternFill
        for header in table.get("header_cells", []):
            c0, c1 = header["column_start"]+1, header["column_end"]
            r0 = int(header["top"]/height*rows)+1
            r1 = max(r0, int(header["bottom"]/height*rows))
            for rr in range(r0, r1+1):
                for cc in range(c0, c1+1):
                    sheet.cell(rr, cc).border = Border(left=thin, right=thin, top=thin, bottom=thin)
            if c0 != c1 or r0 != r1:
                sheet.merge_cells(start_row=r0, end_row=r1, start_column=c0, end_column=c1)
            vertical = (header["bottom"]-header["top"]) > (xs[c1]-xs[c0-1])*2.4
            value = _display_header(ILLEGAL_CHARACTERS_RE.sub("", header.get("text", "")), vertical)
            cell = sheet.cell(r0, c0, value)
            cell.data_type = "s"
            cell.font = Font(name="Microsoft YaHei", size=10, bold=True)
            cell.fill = PatternFill("solid", fgColor="F2F4F6")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            _add_review_notes(cell, header.get("reviews", []))
        for figure in table["figures"]:
            col = figure["column"]
            picture = Image(str(figure["path"]))
            picture.width = round((xs[col+1]-xs[col])*scale)
            picture.height = round((height-body_top)*scale)
            # 像素偏移保留正文起点，不因行号取整导致图形与深度列错位。
            picture.anchor = OneCellAnchor(
                _from=AnchorMarker(col=col, row=header_row-1,
                    rowOff=round((body_top*scale-(header_row-1)*row_points/.75)*9525)),
                ext=XDRPositiveSize2D(cx=picture.width*9525, cy=picture.height*9525))
            sheet.add_image(picture)
        sheet.sheet_view.showGridLines = False
        sheet.sheet_view.zoomScale = 75
        sheet.freeze_panes = f"A{header_row}"
        sheet.page_setup.orientation = "portrait"
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
        last_row = max(rows, sheet.max_row)
        last_row += _write_margins(sheet, table.get("footer", []), xs, last_row + 1)
        sheet.print_area = f"A1:{get_column_letter(len(xs)-1)}{last_row}"
        sheet.page_margins.left = sheet.page_margins.right = .2
        sheet.page_margins.top = sheet.page_margins.bottom = .2
    return sheets
