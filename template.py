"""初始化电子 PDF 模板，并复用已审核配置。"""
import hashlib
import json
import re
from pathlib import Path

import cv2
import pymupdf

DPI = 200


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


def build_template(template_dir, rebuild=False):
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
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"模板配置无效，请修正或移走配置后初始化：{manifest}") from error
        if not rebuild and valid and cached.get("source_sha256") == fingerprint:
            return cached
        if locked:
            raise ValueError(f"模板配置已锁定或含人工字段，请备份后移走配置再初始化：{manifest}")
        if not rebuild:
            raise ValueError(f"PDF 已变化或缓存不完整，请检查后使用 --rebuild-template：{manifest}")
    if template_dir.name == "log":
        raise ValueError("原模板 log 需要随项目提供的已验证配置和参考图。")

    rendered = template_dir / "rendered"
    rendered.mkdir(exist_ok=True)
    pages, layouts = [], {}
    with pymupdf.open(source) as pdf:
        for pdf_page in pdf:
            page, pix = _parse_page(pdf_page)
            # 比较表格几何与表头，忽略页码等表格外印刷内容。
            signature = json.dumps([page["size_pt"], page["tables"],
                                    [(f["name"], f["bbox"], f["review_status"]) for f in page["fields"]]],
                                   ensure_ascii=False)
            previous = layouts.get(signature) if page["tables"] else None
            if previous:
                for key in ("reference_page", "image", "field_preview", "fields"):
                    page[key] = previous[key]
            else:
                name = f"page_{page['pdf_page']:02}"
                page.update(reference_page=page["pdf_page"], image=f"rendered/{name}.png",
                            field_preview=f"rendered/{name}_fields.png")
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
                cv2.imwrite(str(template_dir / page["field_preview"]), preview)
                layouts[signature] = page
            pages.append(page)
    data = {"template_id": template_dir.name, "version": 1, "source_pdf": source.name,
            "source_sha256": fingerprint, "dpi": DPI, "coordinate_system": "rendered_pixels_200dpi",
            "pdf_coordinate_system": "unrotated_pdf_points_top_left",
            "generated_fields_sha256": _fields_digest(pages), "pages": pages}
    manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data
