"""无模板图片及 PDF OCR，按原页表格或文字位置输出。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from image_io import read_image, write_image
from sketch_export import extract_sketches
from positioned_excel import page_ranges


def _ocr_items(predictions, offset=0):
    items = []
    for prediction in predictions:
        data = prediction.json.get("res", {})
        scores = data.get("rec_scores")
        for index, (text, polygon) in enumerate(zip(data.get("rec_texts", []), data.get("rec_polys", []))):
            if not str(text).strip():
                continue
            points = np.asarray(polygon, dtype=np.float32) + [offset, 0]
            score = scores[index] if scores is not None and index < len(scores) else None
            items.append({"text": str(text), "confidence": float(score) if score is not None else None,
                          "x": float(points[:, 0].min()),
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


REC_MODEL = "PP-OCRv6_medium_rec"
OCR_DEVICE = "gpu:0"
ORIENTATION_MODEL = "PP-LCNet_x1_0_doc_ori"


class PageOCR:
    """Keep page detection and the lazily loaded crop recognizer in one OCR run."""

    def __init__(self, pipeline):
        self._pipeline = pipeline
        self._line_model = None
        self._line_model_failed = False
        self._table_model = None
        self._table_model_failed = False
        self._orientation_model = None
        self._orientation_failed = False

    def predict(self, image):
        return self._pipeline.predict(image)

    def recognize_lines(self, images):
        """Use the same PP-OCRv6 weights for crops without running detection again."""
        if self._line_model_failed or not len(images):
            return []
        try:
            if self._line_model is None:
                from paddleocr import TextRecognition

                self._line_model = TextRecognition(model_name=REC_MODEL, device=OCR_DEVICE)
            return list(self._line_model.predict(images, batch_size=8))
        except Exception as error:
            self._line_model_failed = True
            print(f"裁片复识不可用，保留页面识别结果：{error}", file=sys.stderr, flush=True)
            return []

    def model_status(self):
        from table_structure import TABLE_STRUCTURE_MODEL

        status = {REC_MODEL: ("unavailable" if self._line_model_failed else
                              "loaded" if self._line_model is not None else "not_used")}
        status[TABLE_STRUCTURE_MODEL] = ("unavailable" if self._table_model_failed else
                                         "loaded" if self._table_model is not None else "not_used")
        status[ORIENTATION_MODEL] = ("unavailable" if self._orientation_failed else
                                     "loaded" if self._orientation_model is not None else "not_used")
        return status

    def orient_page(self, image):
        """Correct page rotation before deciding whether a wide photo is a two-page spread."""
        if self._orientation_failed or min(image.shape[:2]) < 80:
            return image, 0, None
        try:
            if self._orientation_model is None:
                from paddleocr import DocImgOrientationClassification

                self._orientation_model = DocImgOrientationClassification(model_name=ORIENTATION_MODEL, device="cpu")
            result = next(iter(self._orientation_model.predict(image)), None)
            if result is None:
                return image, 0, None
            prediction = result.json["res"]
            angle = int(prediction["label_names"][0])
            score = float(prediction["scores"][0])
            if angle not in (90, 180, 270) or score < .75:
                return image, 0, score
            if score < .90:
                # Medium-confidence sideways predictions need agreement from
                # the actual text geometry, especially on a two-page photograph.
                if angle == 180:
                    return image, 0, score
                items = _ocr_items(self.predict(image))
                total = sum(len(item["text"]) for item in items)
                vertical = sum(len(item["text"]) for item in items
                               if item["bbox"][3]-item["bbox"][1] > 1.35*(item["bbox"][2]-item["bbox"][0]))
                if total == 0 or vertical / total < .60:
                    return image, 0, score
            rotation = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_CLOCKWISE}[angle]
            print(f"校正页面方向 {angle}°", flush=True)
            return cv2.rotate(image, rotation), angle, score
        except Exception as error:
            self._orientation_failed = True
            print(f"页面方向模型不可用，按原图继续：{error}", file=sys.stderr, flush=True)
            return image, 0, None

    def predict_table_structure(self, image):
        """Load the lightweight structure model on CPU only when table geometry is ambiguous."""
        if self._table_model_failed:
            return None
        try:
            if self._table_model is None:
                from paddleocr import TableStructureRecognition
                from table_structure import TABLE_STRUCTURE_MODEL

                self._table_model = TableStructureRecognition(model_name=TABLE_STRUCTURE_MODEL, device="cpu")
                print(f"使用 {TABLE_STRUCTURE_MODEL} 补充恢复表格结构", flush=True)
            result = next(iter(self._table_model.predict(image)), None)
            return result.json.get("res", {}) if result is not None else None
        except Exception as error:
            self._table_model_failed = True
            print(f"表格结构模型不可用，继续使用原有排版识别：{error}", file=sys.stderr, flush=True)
            return None


def _create_ocr():
    from paddleocr import PaddleOCR

    return PageOCR(PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det",
                             text_recognition_model_name=REC_MODEL, device=OCR_DEVICE,
                             use_doc_orientation_classify=False, use_doc_unwarping=False,
                             use_textline_orientation=False,
                             text_det_limit_side_len=2400, text_det_limit_type="max"))


def _recognize_positioned(image, ocr, output_dir, items, ranges):
    from positioned_text import refine_positioned_text

    refined = []
    for left, right in ranges:
        page = image[:, left:right]
        page_items = _ocr_items(ocr.predict(page)) if len(ranges) > 1 else items
        for item in refine_positioned_text(page, page_items, ocr):
            x0, y0, x1, y1 = item["bbox"]
            refined.append({**item, "x": item["x"] + left, "bbox": [x0 + left, y0, x1 + left, y1]})
    items = refined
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
    return items, sketches


def _table_geometry(image):
    from scanned_grid import detect_scanned_grid
    from table_excel import detect_column_table

    scale = min(1., 2400 / max(image.shape[:2]))
    page = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    grid = detect_scanned_grid(page)
    if grid is not None:
        _, _, ys, header_rows, _ = grid
        # A long ruled-column body can contain many independent handwritten
        # records without printed horizontal separators. Prefer the existing
        # column-aware export when its header and vertical rules are confirmed.
        if not header_rows and max(np.diff(ys)) > .30 * (ys[-1]-ys[0]):
            column_table = detect_column_table(page)
            if column_table is not None:
                return None, column_table
        return grid, None
    return None, detect_column_table(page)


def _append_structured_page(workbook, image, geometry, ocr, output_dir, source_page, title, side=1,
                            *, measured_header=False):
    from handwriting_review import review_numeric_cells
    from log_fields import refine_calendar_header, reread_signatures
    from ocr_refine import recognize_region
    from scanned_grid import append_scanned_grid, grid_text_entries, split_crossing_items, recognize_local_grid
    from table_excel import append_tables, detect_column_table, is_section_header, recognize_tables

    grid, table = geometry
    if grid is not None and table == "local_grid":
        items, rows = recognize_local_grid(grid, ocr)
        sheet = append_scanned_grid(workbook, grid, items, title or f"第{source_page}页")
        reviews = [item["field_review"] for item in items if "field_review" in item]
        return rows, [{"source_page": source_page, "sheet": sheet.title, "structure_method": "local_grid",
                       "cells": reviews, "signature_cells": [], "calendar_header": [],
                       "accepted": sum(not review["needs_review"] for review in reviews),
                       "rechecked": len(reviews), "target_columns": {}}]
    if grid is not None:
        items = recognize_region(grid[0], ocr)
        headers = grid_text_entries(grid, items)
        if any(is_section_header("".join(item["text"] for item in headers.get(index, ())))
               for index, (row, _, _, _) in enumerate(grid[4]) if row < grid[3]):
            # Use the column exporter to retain a confirmed profile drawing.
            table = detect_column_table(image)
        if table is None:
            if measured_header:
                from scanned_grid import reread_header_cells
                items = split_crossing_items(grid, items, ocr, header_only=True)
                items = reread_header_cells(grid, items, ocr)
                date_columns = {}
            else:
                grid, items, date_columns = refine_calendar_header(grid, items, ocr)
            calendar = [item["field_review"] for item in items
                        if item.get("field_review", {}).get("field") == "year"]
            items, signatures = reread_signatures(grid, items, ocr, date_columns=date_columns)
            items = split_crossing_items(grid, items, ocr)
            items, review = review_numeric_cells(grid, items, ocr, date_columns=date_columns)
            sheet = append_scanned_grid(workbook, grid, items, title or f"第{source_page}页", review["cells"])
            text_reviews = [item["field_review"] for item in items
                            if item.get("field_review", {}).get("field") == "文字"]
            print(f"按原表格线导出，共 {len(grid[1]) - 1} 列、{len(grid[2]) - 1} 行", flush=True)
            return text_rows(items), [{"source_page": source_page, "sheet": sheet.title, **review,
                                       "structure_method": "ruled_grid",
                                       "calendar_header": calendar, "signature_cells": signatures,
                                       "text_cells": text_reviews}]
    items = recognize_tables([table], ocr, output_dir, first_page=side)
    sheet, = append_tables(workbook, [table], page_title=title)
    if table.get("layout"):
        from column_layout import reading_order
        rows = reading_order(table)
        method = "column_grid"
    else:
        rows = text_rows(items)
        method = "column_table"
    return rows, [{"source_page": source_page, "sheet": sheet.title, **table["review"],
                   "structure_method": method}]


def _append_positioned_pages(workbook, image, ocr, output_dir, source_page, page_title, items, ranges,
                             side_title=None):
    from log_fields import reread_unruled_signatures
    from positioned_excel import append_positioned

    height, width = image.shape[:2]
    items, sketches = _recognize_positioned(image, ocr, output_dir, items, ranges)
    layout = [item["field_review"] for item in items if "field_review" in item]
    items, signatures = reread_unruled_signatures(image, items, ocr)
    sheets = append_positioned(workbook, items, (width, height), sketches, page_title=page_title,
                                ranges=ranges, source_image=image, side_title=side_title, ocr=ocr)
    return text_rows(items), [
        {"source_page": source_page, "sheet": sheet.title, "target_columns": {}, "rechecked": 0,
         "structure_method": getattr(sheet, "ocr_structure_method", "positioned"),
         "accepted": 0, "cells": [], "calendar_header": [],
         "layout_cells": [event for event in layout if event.get("sheet") == sheet.title],
         "signature_cells": [event for event in signatures if event.get("sheet") == sheet.title]}
        for sheet in sheets]


def _append_source_page(workbook, image, ocr, output_dir, source_page, page_title=None):
    """Select each page's layout using the same path for photos and rendered PDFs."""
    from excel_layout import fit_cells

    first = len(workbook.worksheets)
    angle, score = 0, None
    if isinstance(ocr, PageOCR):
        image, angle, score = ocr.orient_page(image)
    rows, reports = _append_oriented_page(workbook, image, ocr, output_dir, source_page, page_title)
    for sheet in workbook.worksheets[first:]:
        fit_cells(sheet)
    for report in reports:
        report.update(orientation_angle=angle, orientation_score=score)
    return rows, reports


def _append_oriented_page(workbook, image, ocr, output_dir, source_page, page_title=None):
    from align import split_pages
    from scanned_grid import paired_grids, table_spans_center

    height, width = image.shape[:2]
    items = None
    ranges = [(0, width)]
    if width > height * 1.2 and table_spans_center(image):
        geometry = _table_geometry(image)
        if any(geometry):
            return _append_structured_page(workbook, image, geometry, ocr, output_dir, source_page, page_title)
        # A clearly continuous table can still have incomplete or curved rules.
        # Preserve its full width for the structure model and positioned fallback.
        items = _ocr_items(ocr.predict(image))
        return _append_positioned_pages(workbook, image, ocr, output_dir, source_page, page_title, items, ranges)
    if width > height * 1.2:
        pair = paired_grids(image)
        if pair is not None:
            halves = [grid[0] for grid in pair]
            geometries = [(grid, None) for grid in pair]
        else:
            regions, _ = split_pages(image)
            halves = [page for page, _ in regions]
            geometries = [_table_geometry(page) for page in halves]
        if not all(any(geometry) for geometry in geometries):
            items = _ocr_items(ocr.predict(image))
            ranges = page_ranges(items, width)
            if len(ranges) == 2:
                # Use the text gutter for the unconfirmed side. A table on
                # one page remains usable even if the other is a cover.
                for index, (left, right) in enumerate(ranges):
                    if not any(geometries[index]):
                        halves[index] = image[:, left:right]
                        geometries[index] = _table_geometry(halves[index])
        spread = all(any(geometry) for geometry in geometries) or (len(ranges) == 2 and any(map(any, geometries)))
        if spread:
            rows, reviews = [], []
            for index, (page, geometry) in enumerate(zip(halves, geometries)):
                side = ("左", "右")[index]
                title = f"{page_title} {side}页" if page_title else f"{side}页"
                if any(geometry):
                    page_rows, report = _append_structured_page(
                        workbook, page, geometry, ocr, output_dir, source_page, title, side=index + 1,
                        measured_header=pair is not None)
                else:
                    page_rows, report = _append_positioned_pages(
                        workbook, page, ocr, output_dir, source_page, title if page_title else None,
                        _ocr_items(ocr.predict(page)), [(0, page.shape[1])], side_title=title)
                rows.extend(page_rows)
                reviews.extend(report)
            return rows, reviews
    if len(ranges) == 1:
        geometry = _table_geometry(image)
        if not any(geometry):
            from scanned_grid import detect_local_grid
            local_grid = detect_local_grid(image)
            if local_grid is not None:
                geometry = local_grid, "local_grid"
        if any(geometry):
            return _append_structured_page(workbook, image, geometry, ocr, output_dir, source_page, page_title)
    if items is None:
        items = _ocr_items(ocr.predict(image))
    return _append_positioned_pages(workbook, image, ocr, output_dir, source_page, page_title, items, ranges)


def _write_direct_data(output_dir, rows, review_pages, ocr):
    content = json.dumps(rows, ensure_ascii=False, indent=2)
    for name in ("result.json", "fields.json"):
        (output_dir / name).write_text(content, encoding="utf-8")
    (output_dir / "ocr_review.json").write_text(
        json.dumps({"pages": review_pages,
                    "models": ocr.model_status() if isinstance(ocr, PageOCR) else {}},
                   ensure_ascii=False, indent=2), encoding="utf-8")


def recognize_image(image_path, output_dir, excel_only=False, *, ocr=None):
    from docx import Document
    from openpyxl import Workbook

    output_dir = Path(output_dir)
    image = read_image(image_path)
    if image is None:
        raise ValueError(f"无法读取图片：{image_path}")
    print("正在直接识别图片（无模板）", flush=True)
    workbook = Workbook()
    workbook.remove(workbook.active)
    if ocr is None:
        ocr = _create_ocr()
    rows, review = _append_source_page(workbook, image, ocr, output_dir, 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook.save(output_dir / "result.xlsx")
    if not excel_only:
        _write_direct_data(output_dir, rows, review, ocr)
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
    output_dir = Path(output_dir)
    workbook = Workbook()
    workbook.remove(workbook.active)
    word = Document()
    page_rows = []
    review_pages = []
    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError("待识别 PDF 已加密，请先解密")
        ocr = _create_ocr()
        for index, page in enumerate(pdf, 1):
            print(f"正在直接识别 PDF 第 {index}/{len(pdf)} 页（无模板）", flush=True)
            image = render_page(page)
            rows, reviews = _append_source_page(workbook, image, ocr, output_dir / f"page_{index:03d}",
                                                index, page_title=f"第{index}页")
            review_pages.extend(reviews)
            page_rows.append(rows)
            if index > 1:
                word.add_page_break()
            for row in rows:
                word.add_paragraph("\t".join(row))

    output_dir.mkdir(parents=True, exist_ok=True)
    workbook.save(output_dir / "result.xlsx")
    word.save(output_dir / "result.docx")
    _write_direct_data(output_dir, page_rows, review_pages, ocr)
