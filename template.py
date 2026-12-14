"""初始化电子 PDF 模板，并复用已审核配置。"""
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from image_io import write_image

DPI = 200
VERSION = 2


def _layout_id(page):
    # 只使用几何结构。表头、页码和字段名称不参与版式分组。
    geometry = [page["size_pt"], [
        [t["bbox_pt"], t["row_count"], t["column_count"],
         [[list(map(lambda v: round(v, 1), cell)) if cell else None for cell in row]
          for row in t["cells_pt"]]]
        for t in page["tables"]]]
    if not page["tables"]:
        geometry.append(page["pdf_page"])
    return "layout_" + hashlib.sha256(json.dumps(geometry).encode()).hexdigest()[:12]


def _page_metadata(pages):
    for page in pages:
        page["layout_id"] = _layout_id(page)
    for page in pages:
        # 已有角色由用户确认或调整时，保留已有值。
        if "page_role" in page:
            continue
        text = "".join("".join(w["text"].split()) for w in page["printed_words"])
        page_area = page["size_px"][0] * page["size_px"][1]
        blank_area = sum((x1-x0)*(y1-y0) for f in page["fields"]
                         if f.get("review_status") != "review_required"
                         for x0, y0, x1, y1 in [f["bbox"]])
        pt_area = page["size_pt"][0] * page["size_pt"][1]
        table_ratio = max(((r[2]-r[0])*(r[3]-r[1])/pt_area for r in
                           (t["bbox_pt"] for t in page["tables"])), default=0)
        repeated = sum(p["layout_id"] == page["layout_id"] for p in pages) > 1
        if any(word in text for word in ("使用说明", "填写说明", "供记录参考")) and blank_area < .30*page_area:
            role, reason = "instruction", "说明文字且可靠填写区较少"
        elif (page["type"] == "cover" or ("钻探日志" in text and "工程名称" in text and not page["tables"])):
            role, reason = "cover", "日志标题与封面信息"
        elif (page["type"] in ("left", "right") or
              (table_ratio > .12 and blank_area > (.13 if repeated else .18)*page_area
               and sum(f.get("review_status") != "review_required" for f in page["fields"]) >= 2)):
            role, reason = "fillable", "存在表头和大面积空白填写区"
        else:
            role, reason = "unknown", "填写区或页面角色证据不足"
        page.update(page_role=role, fillable=role == "fillable",
                    review_required=role == "unknown", classification_basis=reason)


def _fields_digest(pages):
    fields = [page["fields"] for page in pages]
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _field(prefix, name, rect, matrix, multiple, review=False, kind=None):
    px = list(pymupdf.Rect(rect) * matrix)
    bbox = [round(v) + (1 if i < 2 else -1) for i, v in enumerate(px)]
    numeric = re.search(r"[(（](?:mm|cm|m|h|次|%)\s*[)）]|(?:mm|%)$|深度[由至共]", name)
    return {"id": prefix, "name": name or "未识别表头", "bbox": bbox,
            "bbox_pt": list(rect), "type": kind or ("number" if numeric else "text"),
            "multiple_records": multiple, "source": "automatic",
            "review_status": "review_required" if review or not name else "auto_detected"}


def _table_fields(table, prefix, matrix):
    rows = table.extract()
    populated = [(cell, "".join((value or "").split()))
                 for row, values in zip(table.rows, rows)
                 for cell, value in zip(row.cells, values) if cell]
    # 连续列号行属于表头索引，名称从其上方的合并单元格提取。
    ordinal = set()
    for row, values in zip(table.rows, rows):
        values = [v.strip() for v in values if v and v.strip()]
        if len(values) >= 2 and all(v.isdecimal() for v in values):
            numbers = list(map(int, values))
            if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
                ordinal.update(cell for cell in row.cells if cell)
    fields = []
    for cell, value in populated:
        if value:
            continue
        x0, y0, x1, y1 = cell
        center = (x0 + x1) / 2
        headers = [(box, label) for box, label in populated if label and box not in ordinal
                   and box[3] <= y0 + .5 and box[0] <= center <= box[2]]
        headers.sort(key=lambda item: item[0][1])
        name = " / ".join(dict.fromkeys(label for _, label in headers))
        leaf = headers[-1][0] if headers else None
        # 叶子表头跨多个填写列时，中心归属不足以确定列含义。
        ambiguous = not leaf or leaf[0] > x0 + 2 or leaf[2] < x1 - 2 or leaf[2]-leaf[0] > x1-x0+4
        # 大块空白旁若是成段印刷说明，难以确定它是否是表格填写区。
        ambiguous = ambiguous or any(len(label) > 40 and box[1] < y1 and box[3] > y0
                                     for box, label in populated)
        fields.append(_field(f"{prefix}.f{len(fields)+1:02}", name, cell, matrix,
                             y1-y0 > 45, ambiguous))
    return fields


def _outside_fields(words, lines, tables, prefix, matrix):
    fields = []
    for (x0, y0), (x1, y1) in lines:
        x0, x1 = sorted((x0, x1))
        if abs(y0-y1) > .6 or x1-x0 < 24 or any(
                t[0]-2 <= (x0+x1)/2 <= t[2]+2 and t[1]-2 <= y0 <= t[3]+2 for t in tables):
            continue
        labels = [(b, w) for b, w in words if 0 <= x0-b[2] < 30 and b[1]-2 <= y0 <= b[3]+6]
        if labels:
            box, label = max(labels, key=lambda item: item[0][2])
            same_line = [w for b, w in words if abs(b[3]-box[3]) < 2 and b[2] <= box[2]
                         and box[2]-b[0] <= 55]
            fields.append(_field(f"{prefix}.line{len(fields)+1:02}", "".join(same_line) or label,
                                 (x0, y0-15, x1, y0), matrix, False, True))
    return fields


def _parse_page(page):
    matrix = page.rotation_matrix * pymupdf.Matrix(DPI/72, DPI/72)
    pix = page.get_pixmap(dpi=DPI, alpha=False)
    words = [(list(w[:4]), w[4]) for w in page.get_text("words")]
    lines, rectangles = [], []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                lines.append([list(item[1]), list(item[2])])
            elif item[0] == "re":
                rectangles.append(list(item[1]))
    tables, fields = [], []
    prefix = f"p{page.number+1:02}"
    for i, table in enumerate(page.find_tables().tables, 1):
        tables.append({"bbox_pt": list(table.bbox), "row_count": table.row_count,
                       "column_count": table.col_count, "cells_pt": [row.cells for row in table.rows],
                       "cell_text": table.extract()})
        fields.extend(_table_fields(table, f"{prefix}.t{i}", matrix))
    fields.extend(_outside_fields(words, lines, [t["bbox_pt"] for t in tables], prefix, matrix))
    if page.rotation:
        for field in fields:
            field["review_status"] = "review_required"
    return {"pdf_page": page.number+1, "type": "table" if tables else "other",
            "size_pt": [page.rect.width, page.rect.height], "size_px": [pix.width, pix.height],
            "dpi": DPI, "pdf_to_pixel": list(matrix),
            "printed_words": [{"bbox": bbox, "text": text} for bbox, text in words],
            "printed_lines": lines, "printed_rectangles": rectangles, "tables": tables,
            "fields": fields}, pix


def _build_named_template(template_dir, rebuild=False):
    template_dir = Path(template_dir)
    source = template_dir / "source.pdf"
    manifest = template_dir / "template.json"
    if not source.is_file():
        raise ValueError(f"找不到模板 PDF：{source}")
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    if manifest.exists():
        try:
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            valid = (cached["template_id"] == template_dir.name and cached["pages"] and
                     all((template_dir / p["image"]).is_file() for p in cached["pages"] if p.get("image")))
            locked = cached.get("locked") or any(
                f.get("source") == "manual" or f.get("locked") or f.get("review_status") == "approved"
                for p in cached["pages"] for f in p["fields"])
            # 手工编辑字段但未打标签时，也保护现有字段免于重建覆盖。
            if cached.get("generated_fields_sha256"):
                locked = locked or cached["generated_fields_sha256"] != _fields_digest(cached["pages"])
            locked = locked or any(p.get("classification_source") == "manual" for p in cached["pages"])
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"模板配置无效，请修正或移走配置后初始化：{manifest}") from error
        if not rebuild and valid and cached.get("source_sha256") == fingerprint:
            if cached.get("version", 1) >= VERSION:
                return cached
            if locked:
                # 旧版锁定配置只补分类和版式元数据。
                _page_metadata(cached["pages"])
                cached["version"] = VERSION
                manifest.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
                return cached
            rebuild = True
        if locked:
            raise ValueError(f"模板配置已锁定或含人工字段，请备份后移走配置再初始化：{manifest}")
        if not rebuild:
            raise ValueError(f"PDF 已变化或缓存不完整，请检查后使用 --rebuild-template：{manifest}")
    if template_dir.name == "log":
        raise ValueError("原模板 log 需要随项目提供的已验证配置和参考图。")

    rendered = template_dir / "rendered"
    rendered.mkdir(exist_ok=True)
    pages = []
    with pymupdf.open(source) as pdf:
        for pdf_page in pdf:
            page, pix = _parse_page(pdf_page)
            name = f"page_{page['pdf_page']:02}"
            page.update(image=f"rendered/{name}.png", field_preview=f"rendered/{name}_fields.png")
            path = template_dir / page["image"]
            pix.save(path)
            preview = cv2.imread(str(path))
            for table in page["tables"]:
                box = pymupdf.Rect(table["bbox_pt"]) * pymupdf.Matrix(*page["pdf_to_pixel"])
                cv2.rectangle(preview, tuple(map(round, box.tl)), tuple(map(round, box.br)), (255, 100, 0), 2)
            for field in page["fields"]:
                x0, y0, x1, y1 = field["bbox"]
                color = (0, 90, 255) if field["review_status"] == "review_required" else (0, 130, 0)
                cv2.rectangle(preview, (x0, y0), (x1, y1), color, 2)
                cv2.putText(preview, field["id"], (x0+2, y0+17), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1)
            write_image(template_dir / page["field_preview"], preview)
            pages.append(page)
    _page_metadata(pages)
    references = {}
    for page in pages:
        if page["fillable"]:
            page["reference_page"] = references.setdefault(page["layout_id"], page["pdf_page"])
        else:
            page["reference_page"] = page["pdf_page"]
    data = {"template_id": template_dir.name, "version": VERSION, "source_pdf": source.name,
            "source_sha256": fingerprint, "dpi": DPI, "coordinate_system": "rendered_pixels_200dpi",
            "pdf_coordinate_system": "unrotated_pdf_points_top_left",
            "generated_fields_sha256": _fields_digest(pages), "pages": pages}
    manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _fields(kind):
    # 固定日志表格的 200 DPI 像素坐标；边界留白以避开印刷线
    columns = (
        [("date_shift", "日期班次", 99, 154, "text"), ("operation", "作业名称及纯钻时间", 156, 379, "text"),
         ("depth_from", "钻进深度由", 382, 454, "number"), ("depth_to", "钻进深度至", 457, 529, "number"),
         ("depth_total", "钻进深度共", 532, 605, "number"), ("bit_diameter", "钻头直径", 609, 680, "number"),
         ("core_length", "岩心长度", 684, 777, "number"), ("recovery", "采取率", 780, 876, "number"),
         ("run_number", "回次编号", 879, 974, "text"), ("lithology", "岩层名称及特征", 978, 1553, "long_text")]
        if kind == "left" else
        [("section", "柱状剖面", 99, 304, "text"), ("layer_depth", "层深和层厚", 307, 379, "number"),
         ("drilling_condition", "钻进情况", 382, 568, "long_text"), ("casing_diameter", "套管直径", 572, 646, "number"),
         ("casing_depth", "套管累计深度", 649, 729, "number"), ("penetration_count", "标贯贯入击数", 733, 810, "number"),
         ("rod_length", "钻杆长度", 814, 883, "number"), ("corrected_hits", "校正击数", 886, 953, "number"),
         ("initial_water_level", "初见水位", 957, 1025, "number"), ("stable_water_level", "稳定水位", 1029, 1102, "number"),
         ("stable_time", "稳定时间", 1106, 1178, "number"), ("water_sample_number", "水样号数", 1182, 1250, "text"),
         ("soil_sample_number", "岩土号数", 1254, 1324, "text"), ("remarks", "注", 1328, 1553, "long_text")])
    y0, y1 = (478, 1991) if kind == "left" else (514, 2027)
    return [{"id": f"{kind}.{key}", "name": name, "bbox": [x0, y0, x1, y1],
             "type": field_type, "multiple_records": True} for key, name, x0, x1, field_type in columns]


def _ink_profile(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = (gray < 205).astype(np.uint8)
    # 表格页有贯穿大部分页面的竖线；扫描版也适用
    vertical = np.sum(binary, axis=0)
    return int(np.sum(vertical > image.shape[0] * 0.43))


def _build_legacy_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    output_dir = pdf_path.parent
    rendered = output_dir / "rendered"
    rendered.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "template.json"
    if manifest.exists():
        cached = json.loads(manifest.read_text(encoding="utf-8"))
        if Path(cached.get("source_pdf", "")) == pdf_path.resolve() and all(
                (output_dir / p["image"]).exists() for p in cached["pages"] if p.get("image")):
            return cached
    doc = pymupdf.open(pdf_path)
    pages = []
    images = []
    for index, page in enumerate(doc):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(200 / 72, 200 / 72), alpha=False)
        image = cv2.imdecode(np.frombuffer(pix.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
        images.append(image)
        words = [{"text": w[4], "bbox": [round(v, 2) for v in w[:4]]} for w in page.get_text("words")]
        lines = []
        for drawing in page.get_drawings():
            for item in drawing["items"]:
                if item[0] == "l":
                    lines.append([[round(item[1].x, 2), round(item[1].y, 2)],
                                  [round(item[2].x, 2), round(item[2].y, 2)]])
        pages.append({"pdf_page": index + 1, "size_pt": [page.rect.width, page.rect.height],
                      "size_px": [image.shape[1], image.shape[0]], "dpi": 200,
                      "printed_words": words, "printed_lines": lines,
                      "type": "unknown", "fields": []})

    # 按竖线结构找出表格页；首张非表格页不能仅凭页序猜测为封面
    scores = [_ink_profile(im) for im in images]
    table_indices = [i for i, score in enumerate(scores) if score >= 8]
    groups = {}
    for i in table_indices:
        im = cv2.resize(cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY), (240, 340))
        mask = (im < 205).astype(np.uint8)
        key = tuple(np.sum(mask, axis=0) > 125)
        groups.setdefault(key, []).append(i)
    # 同一版式按页面顺序复用代表页；左右类别由表格结构和交替位置共同确认
    ordered = sorted(groups.values(), key=lambda g: min(g))
    if len(ordered) == 2 and all(len(g) >= 2 for g in ordered):
        for kind, group in zip(("left", "right"), ordered):
            for i in group:
                pages[i]["type"] = kind
                pages[i]["reference_page"] = group[0] + 1
    # 标题“钻探日志”是封面识别依据
    for i, page in enumerate(pages):
        if page["type"] == "unknown" and "钻探日志" in "".join(w["text"] for w in page["printed_words"]):
            page["type"] = "cover"
            page["reference_page"] = i + 1

    for page, image in zip(pages, images):
        kind = page["type"]
        if kind in ("left", "right"):
            page["fields"] = _fields(kind)
            page["image"] = f"rendered/{kind}.png"
            if page["reference_page"] == page["pdf_page"]:
                write_image(output_dir / page["image"], image)
        elif kind == "cover":
            page["image"] = "rendered/cover.png"
            write_image(output_dir / page["image"], image)
        else:
            page["image"] = None
    data = {"template_id": "log", "source_pdf": str(pdf_path.resolve()), "coordinate_system": "rendered_pixels_200dpi",
            "pages": pages}
    (output_dir / "template.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def build_template(template_path, rebuild=False):
    path = Path(template_path)
    if path.suffix.lower() == ".pdf":
        if rebuild:
            raise ValueError("--rebuild-template 仅用于命名模板目录")
        return _build_legacy_pdf(path)
    return _build_named_template(path, rebuild)
