"""将待识别 PDF 渲染并配准到现有钻探日志模板。"""
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from align import align_one, split_pages
from image_io import read_image, write_image


def _content_box(image):
    # 扫描 PDF 常把单页照片放在大幅白纸的一侧，先去掉外围空白再判断单双页。
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = gray < 245
    xs = np.flatnonzero(np.count_nonzero(ink, axis=0) > max(5, image.shape[0] * .005))
    ys = np.flatnonzero(np.count_nonzero(ink, axis=1) > max(5, image.shape[1] * .005))
    if not len(xs) or not len(ys):
        return None
    return (max(0, int(xs[0])-15), max(0, int(ys[0])-15),
            min(image.shape[1], int(xs[-1])+16), min(image.shape[0], int(ys[-1])+16))


def render_page(page):
    pix = page.get_pixmap(dpi=200, alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def run_pdf_alignment(pdf_path, template_data, template_dir, output_dir):
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    refs = [(p, read_image(Path(template_dir) / p["image"]))
            for p in template_data["pages"]
            if p.get("reference_page") == p["pdf_page"] and p["type"] in ("left", "right")]
    if not refs or any(image is None for _, image in refs):
        raise ValueError("模板缺少可读取的左右页参考图像")
    records = []
    with pymupdf.open(pdf_path) as document:
        if document.needs_pass:
            raise ValueError("待识别 PDF 已加密，请先解密")
        for page_number, page in enumerate(document, 1):
            print(f"正在配准 PDF 第 {page_number}/{len(document)} 页", flush=True)
            image = render_page(page)
            box = _content_box(image)
            if box is None:
                records.append({"source_page": page_number, "side": "unknown", "status": "failed",
                                "reason": "空白页或未检测到有效内容"})
                continue
            x0, y0, x1, y1 = box
            content = image[y0:y1, x0:x1]
            if content.shape[1] > content.shape[0] * 1.15:
                split, _ = split_pages(content)
                crops = [(side, crop, (x0+b[0], y0+b[1], x0+b[2], y0+b[3]))
                         for side, (crop, b) in zip(("left", "right"), split)]
            else:
                crops = [(None, content, box)]
            for side, crop, crop_box in crops:
                candidates, failures = [], []
                for definition, ref in refs:
                    if side is not None and definition["type"] != side:
                        continue
                    aligned, error = align_one(crop, crop_box, ref, legacy=True)
                    if aligned:
                        candidates.append((definition, ref, aligned))
                    else:
                        failures.append(error)
                record = {"source_page": page_number, "side": side or "unknown", "status": "failed",
                          "source_size": [image.shape[1], image.shape[0]],
                          "crop_box_original": list(crop_box)}
                if candidates:
                    definition, ref, aligned = max(candidates, key=lambda c: c[2]["score"])
                    index = len(records) + 1
                    image_path = f"images/page_{index:02d}.png"
                    overlay_path = f"images/overlay_{index:02d}.png"
                    write_image(output_dir / image_path, aligned["aligned"])
                    write_image(output_dir / overlay_path,
                                cv2.addWeighted(aligned["aligned"], .5, ref, .5, 0))
                    record.update({"side": definition["type"], "status": "success",
                                   "template_type": definition["type"],
                                   "template_page": definition["pdf_page"],
                                   "template_image": definition["image"], "aligned_image": image_path,
                                   "overlay_image": overlay_path, "line_overlap": aligned["score"],
                                   "matrix_original_to_template": aligned["matrix"],
                                   "feature_matches": aligned["matches"], "ransac_inliers": aligned["inliers"],
                                   "method": aligned["method"],
                                   "local_x_knots_target_to_base": aligned["local_x_knots_target_to_base"],
                                   "local_correction": aligned["local_correction"]})
                else:
                    record["reason"] = "; ".join(failures) or "没有匹配的模板"
                records.append(record)
    return {"source_pdf": str(Path(pdf_path).resolve()),
            "coordinate_system": "rendered_pdf_pixels_200dpi_to_template_pixels_200dpi", "pages": records}
