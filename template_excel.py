"""使用已匹配模板的字段坐标导出原位表格，不再执行无模板 OCR。"""
from pathlib import Path

from align import _table_corners
from image_io import read_image, write_image
from table_excel import header_cells, _header_text, export_tables, is_section_header


def export_template_excel(recognized, alignment, template, template_dir, output_dir):
    from direct_recognize import text_rows

    output_dir = Path(output_dir)
    tables = []
    for index, (page, aligned_page) in enumerate(zip(recognized["pages"], alignment["pages"]), 1):
        if aligned_page["status"] != "success" or page.get("ocr_status") == "skipped":
            continue
        definition = next(p for p in template["pages"] if p["pdf_page"] == aligned_page["template_page"])
        entries = {field["field_id"]: field for field in page["fields"]}
        fields = sorted((f for f in definition["fields"] if f["id"] in entries),
                        key=lambda f: f["bbox"][0])
        if not fields:
            continue
        ref = read_image(Path(template_dir) / definition["image"])
        image = read_image(output_dir / aligned_page["aligned_image"])
        corners = _table_corners(ref)
        left, right = fields[0]["bbox"][0], fields[-1]["bbox"][2]
        body_y = min(field["bbox"][1] for field in fields)
        bottom = max(field["bbox"][3] for field in fields)
        top = int(min(corners[:, 1])) if corners is not None else max(0, body_y-350)
        xs = [0] + [round((a["bbox"][2]+b["bbox"][0])/2)-left for a,b in zip(fields,fields[1:])] + [right-left]
        table = {"image": image[top:bottom, left:right], "columns": xs,
                 "body_top": body_y-top, "data": [], "figures": []}
        table["header_cells"] = header_cells(ref[top:bottom, left:right], xs, body_y-top)
        words = []
        for word in definition.get("printed_words", []):
            a,b,c,d = [value*200/72 for value in word["bbox"]]
            words.append({"text": word["text"], "x": a-left, "y": (b+d)/2-top,
                          "height": d-b, "bbox": [a-left,b-top,c-left,d-top]})
        for cell in table["header_cells"]:
            contents = [w for w in words if xs[cell["column_start"]] <= (w["bbox"][0]+w["bbox"][2])/2 < xs[cell["column_end"]]
                        and cell["top"] <= w["y"] < cell["bottom"]]
            cell["text"] = _header_text("".join(text for row in text_rows(contents) for text in row))
        for column, field in enumerate(fields):
            entry = entries[field["id"]]
            section_candidate = field["id"].endswith(".section") or "柱状剖面" in field["name"]
            if section_candidate and is_section_header(entry.get("source_header", "")):
                x0, y0, x1, y1 = field["bbox"]
                path = output_dir / "images" / f"column_section_{index:02d}.png"
                write_image(path, image[y0:y1, x0:x1])
                table["figures"].append({"name": "柱状剖面", "path": path, "column": column})
                table["data"].append([])
                continue
            if section_candidate:
                print(f"第 {index} 页原页表头未确认柱状剖面，保留该列为可编辑文字。", flush=True)
            data = []
            for item in entry["items"]:
                a,b,c,d = item["bbox_template"]
                data.append({"text": item["text_raw"], "x": a-left, "y": (b+d)/2-top,
                             "bbox": [a-left,b-top,c-left,d-top]})
            table["data"].append(sorted(data, key=lambda i: i["y"]))
        tables.append(table)
    if tables:
        export_tables(tables, output_dir / "result.xlsx")
    return tables
