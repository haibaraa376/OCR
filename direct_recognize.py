"""无模板图片及 PDF OCR，按原页表格或文字位置输出。"""
import json
from pathlib import Path

import cv2
import numpy as np

from image_io import read_image, write_image
from field_export import export_rows
from sketch_export import extract_sketches
from positioned_excel import page_ranges


def _ocr_items(predictions, offset=0):
    items = []
    for prediction in predictions:
        data = prediction.json.get("res", {})
        for text, polygon in zip(data.get("rec_texts", []), data.get("rec_polys", [])):
            if not str(text).strip():
                continue
            points = np.asarray(polygon, dtype=np.float32) + [offset, 0]
            items.append({"text": str(text), "x": float(points[:, 0].min()),
                          "y": float((points[:, 1].min() + points[:, 1].max()) / 2),
                          "height": max(1., float(np.ptp(points[:, 1]))),
                          "bbox": [float(points[:, 0].min()), float(points[:, 1].min()),
                                   float(points[:, 0].max()), float(points[:, 1].max())]})
    return items


def text_rows(items):
    """按文本框中心聚合同一行，再从左向右排序。"""
    rows = []
    for item in sorted(items, key=lambda v: (v["y"], v["x"])):
        candidates = [row for row in rows
                      if abs(item["y"] - row["y"]) <= .45 * min(item["height"], row["height"])]
        if candidates:
            row = min(candidates, key=lambda r: abs(item["y"] - r["y"]))
            row["items"].append(item)
            row["y"] = sum(v["y"] for v in row["items"]) / len(row["items"])
            row["height"] = min(row["height"], item["height"])
        else:
            rows.append({"y": item["y"], "height": item["height"], "items": [item]})
    return [[item["text"] for item in sorted(row["items"], key=lambda v: v["x"])]
            for row in sorted(rows, key=lambda r: r["y"])]


def _create_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det",
                    text_recognition_model_name="PP-OCRv6_medium_rec", device="gpu:0",
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False,
                    text_det_limit_side_len=2400, text_det_limit_type="max")


def _recognize_page(image, ocr, output_dir, allow_split=True):
    from table_excel import detect_tables, recognize_tables

    tables = detect_tables(image)
    if tables:
        items = recognize_tables(tables, ocr, output_dir)
        print(f"表格识别完成：{len(tables)} 页，按原表列位置导出", flush=True)
        return text_rows(items), tables, [], []
    predictions = list(ocr.predict(image))
    items = _ocr_items(predictions)
    ranges = page_ranges(items, image.shape[1]) if allow_split else [(0, image.shape[1])]
    if len(ranges) > 1:
        # 双页分别识别可提高小字精度，并避免两页字段交叉拼接。
        items = []
        for left, right in ranges:
            items.extend(_ocr_items(ocr.predict(image[:, left:right]), left))
    preview = image.copy()
    for item in items:
        x0, y0, x1, y1 = map(int, item["bbox"])
        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 170, 0), 2)
    sketches = extract_sketches(image, items, output_dir)
    for sketch in sketches:
        print(f"草图：{sketch['path']}", flush=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    write_image(images_dir / "ocr_boxes.png", preview)
    print(f"识别完成：{len(items)} 个文字片段", flush=True)
    return text_rows(items), [], items, sketches


def recognize_image(image_path, output_dir, excel_only=False):
    from docx import Document
    from positioned_excel import export_positioned
    from table_excel import export_tables

    output_dir = Path(output_dir)
    image = read_image(image_path)
    if image is None:
        raise ValueError(f"无法读取图片：{image_path}")
    print("正在直接识别图片（无模板）", flush=True)
    rows, tables, items, sketches = _recognize_page(image, _create_ocr(), output_dir)
    if tables:
        if not excel_only:
            export_rows(rows, output_dir)
        export_tables(tables, output_dir / "result.xlsx")
    elif excel_only:
        export_positioned(items, (image.shape[1], image.shape[0]), sketches, output_dir / "result.xlsx")
    else:
        export_rows(rows, output_dir, sketches=sketches, items=items,
                    image_size=(image.shape[1], image.shape[0]))
    if not excel_only:
        document = Document()
        for row in rows:
            document.add_paragraph("\t".join(row))
        document.save(output_dir / "result.docx")
    return rows


def recognize_pdf(pdf_path, output_dir):
    import pymupdf
    from docx import Document
    from openpyxl import Workbook
    from pdf_input import render_page
    from positioned_excel import append_positioned
    from scanned_grid import append_scanned_grid, detect_scanned_grid, split_crossing_items
    from table_excel import append_tables

    output_dir = Path(output_dir)
    workbook = Workbook()
    workbook.remove(workbook.active)
    word = Document()
    page_rows = []
    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError("待识别 PDF 已加密，请先解密")
        ocr = _create_ocr()
        for index, page in enumerate(pdf, 1):
            print(f"正在直接识别 PDF 第 {index}/{len(pdf)} 页（无模板）", flush=True)
            image = render_page(page)
            height, width = image.shape[:2]
            allow_split = width > height * 1.2
            title = f"第{index}页"
            grid = None if allow_split else detect_scanned_grid(image)
            if grid is not None:
                items = _ocr_items(ocr.predict(grid[0]))
                items = split_crossing_items(grid, items, ocr)
                append_scanned_grid(workbook, grid, items, title)
                rows = text_rows(items)
                print(f"按原表格线导出，共 {len(grid[1]) - 1} 列、{len(grid[2]) - 1} 行", flush=True)
            else:
                rows, tables, items, sketches = _recognize_page(
                    image, ocr, output_dir / f"page_{index:03d}", allow_split=allow_split)
                if tables:
                    append_tables(workbook, tables, page_title=title)
                else:
                    ranges = None if allow_split else [(0, width)]
                    append_positioned(workbook, items, (width, height), sketches, page_title=title, ranges=ranges)
            page_rows.append(rows)
            if index > 1:
                word.add_page_break()
            for row in rows:
                word.add_paragraph("\t".join(row))

    output_dir.mkdir(parents=True, exist_ok=True)
    workbook.save(output_dir / "result.xlsx")
    word.save(output_dir / "result.docx")
    content = json.dumps(page_rows, ensure_ascii=False, indent=2)
    for name in ("result.json", "fields.json"):
        (output_dir / name).write_text(content, encoding="utf-8")
