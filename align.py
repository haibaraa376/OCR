"""双页分割、模板匹配和原图到标准模板的坐标变换。"""
from pathlib import Path

import cv2
import numpy as np
from image_io import read_image, write_image


def split_pages(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # 中缝通常是一条较宽的浅色带；只在画面中央搜索。
    col = np.mean(gray[int(h * .12):int(h * .88)], axis=0)
    smooth = cv2.GaussianBlur(col.reshape(1, -1), (151, 1), 0).ravel()
    lo, hi = int(w * .42), int(w * .58)
    seam = int(lo + np.argmax(smooth[lo:hi]))
    margin = max(12, int(w * .015))
    boxes = [(0, 0, min(w, seam + margin), h), (max(0, seam - margin), 0, w, h)]
    return [(photo[y0:y1, x0:x1], (x0, y0, x1, y1)) for x0, y0, x1, y1 in boxes], seam


def _structure(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2, (8, 8)).apply(gray)
    return gray


def _line_mask(im):
    # 仅用长直线评估模板与照片表格是否重合，避免手写字影响判断。
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 41, 12)
    v = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(35, im.shape[0] // 12))))
    h = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, im.shape[1] // 12), 1)))
    return cv2.bitwise_or(v, h)


def _geometry_score(warped, template):
    a, b = _line_mask(warped), _line_mask(template)
    if cv2.countNonZero(a) < 100 or cv2.countNonZero(b) < 100:
        return 0.0
    near = cv2.dilate(a, np.ones((17, 17), np.uint8))
    return float(cv2.countNonZero(cv2.bitwise_and(near, b)) / cv2.countNonZero(b))


def _table_corners(image):
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 30, 100)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(contour) < image.shape[0] * image.shape[1] * .35:
            continue
        points = cv2.approxPolyDP(contour, .015 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(points) == 4 and cv2.isContourConvex(points.astype(np.float32)):
            points = points.astype(np.float32)
            order = np.argsort(points[:, 1])
            top = points[order[:2]][np.argsort(points[order[:2], 0])]
            bottom = points[order[2:]][np.argsort(points[order[2:], 0])]
            return np.array([top[0], top[1], bottom[1], bottom[0]], np.float32)
    return None


def _vertical_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 100)
    profile = np.mean(edges[int(image.shape[0] * .27):int(image.shape[0] * .83)] > 0, axis=0).astype(np.float32)
    smooth = cv2.GaussianBlur(profile.reshape(1, -1), (9, 1), 0).ravel()
    maxima = cv2.dilate(smooth.reshape(1, -1), np.ones((1, 17), np.uint8)).ravel()
    return np.where((smooth >= maxima - 1e-5) & (smooth > .13))[0].astype(np.float32)


def _refine_lines(warped, template):
    source, target = _vertical_lines(warped), _vertical_lines(template)
    pairs = []
    for x in target:
        if len(source):
            nearest = source[np.argmin(abs(source - x))]
            if abs(nearest - x) <= 35:
                pairs.append((float(x), float(nearest)))
    if len(pairs) < 5:
        return warped, [], "insufficient_internal_lines"
    x_target, x_source = zip(*pairs)
    width, height = template.shape[1], template.shape[0]
    grid = np.arange(width, dtype=np.float32)
    mapped = np.interp(grid, [0, *x_target, width - 1],
                       [x_source[0] - x_target[0], *x_source,
                        x_source[-1] + width - 1 - x_target[-1]]).astype(np.float32)
    if np.any(np.diff(mapped) < .5):
        return warped, [], "non_monotonic_correction"
    map_x = np.tile(mapped, (height, 1))
    map_y = np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))
    corrected = cv2.remap(warped, map_x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return corrected, [[round(a, 2), round(b, 2)] for a, b in pairs], "applied"


def align_one(crop, box, template, legacy=True):
    detector = cv2.SIFT_create(nfeatures=6000)
    k1, d1 = detector.detectAndCompute(_structure(crop), None)
    k2, d2 = detector.detectAndCompute(_structure(template), None)
    good = []
    H = None
    inlier_count = 0
    if d1 is not None and d2 is not None:
        pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
        good = [a for a, b in pairs if a.distance < .76 * b.distance]
        if len(good) >= 12:
            src = np.float32([k1[m.queryIdx].pt for m in good])
            dst = np.float32([k2[m.trainIdx].pt for m in good])
            H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            inlier_count = int(inliers.sum()) if inliers is not None else 0
    th, tw = template.shape[:2]
    ch, cw = crop.shape[:2]
    candidates = []
    if H is not None and inlier_count >= 10:
        corners = cv2.perspectiveTransform(np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]]), H)[0]
        area = abs(cv2.contourArea(corners)) / (tw * th)
        if .45 < area < 1.8 and cv2.isContourConvex(corners.astype(np.float32)):
            candidates.append((H, "features"))
    # 印刷表格外框提供四个稳定角点，扫描模板与电子模板均可使用。
    source_corners, target_corners = _table_corners(crop), _table_corners(template)
    if source_corners is not None and target_corners is not None:
        candidates.append((cv2.getPerspectiveTransform(source_corners, target_corners), "table_frame"))
    if not candidates:
        return None, "特征配准和表格外框定位均失败"
    evaluated = []
    for transform, method in candidates:
        picture = cv2.warpPerspective(crop, transform, (tw, th), borderValue=(255, 255, 255))
        evaluated.append((_geometry_score(picture, template), transform, picture, method))
    score, H, warped, method = max(evaluated, key=lambda c: c[0])
    if score < .25 and legacy:
        return None, f"表格线重合度不足（{score:.3f}）"
    corrected, knots, correction_status = _refine_lines(warped, template)
    corrected_score = _geometry_score(corrected, template)
    if correction_status == "applied" and corrected_score >= score:
        warped, score = corrected, corrected_score
    else:
        knots = []
        correction_status = "rejected_no_improvement"
    # crop 像素坐标加上裁剪偏移，得到完整照片坐标；矩阵组合后可直接映射原图。
    x0, y0 = box[:2]
    offset = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    full_H = H @ offset
    full_H /= full_H[2, 2]
    return {"matrix": full_H.tolist(), "aligned": warped, "score": score,
            "matches": len(good), "inliers": inlier_count, "method": method,
            "local_x_knots_target_to_base": knots, "local_correction": correction_status}, None


def _segments(image, vertical):
    """输出线的位置、起止范围；合并粗线的两侧和断续线段。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if not vertical:
        gray = gray.T
    edges = cv2.Canny(gray, 18, 55)
    length = max(35, int(gray.shape[0] * .035))
    found = cv2.HoughLinesP(edges, 1, np.pi/720, 30, minLineLength=length, maxLineGap=35)
    if found is None:
        return []
    merged = []
    for x0, y0, x1, y1 in sorted(found.reshape(-1, 4), key=lambda v: -abs(int(v[3])-int(v[1]))):
        lo, hi = sorted((int(y0), int(y1)))
        x = (int(x0)+int(x1))/2
        if hi-lo < length or abs(int(x0)-int(x1)) > .025*(hi-lo):
            continue
        for i, (pos, a, b) in enumerate(merged):
            if abs(pos-x) <= 7 and lo <= b+28 and a <= hi+28:
                merged[i] = (pos, min(a, lo), max(b, hi))
                break
        else:
            merged.append((x, lo, hi))
    return [(x, a, b) for x, a, b in merged if b-a >= gray.shape[0]*.075]


def _match_segments(expected, observed, tolerance):
    # 位置接近且覆盖同一段填写区才算匹配，每条照片线只计一次。
    pairs = []
    for i, (x, a, b) in enumerate(expected):
        for j, (y, c, d) in enumerate(observed):
            overlap = max(0, min(b, d)-max(a, c))
            error = abs(x-y)
            if error <= tolerance and overlap >= .48*(b-a) and overlap >= .40*(d-c):
                pairs.append((error, -overlap, i, j))
    matched, used, errors = set(), set(), []
    for error, _, i, j in sorted(pairs):
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
            errors.append(error)
    return matched, used, errors


def _body_tracks(image, top, bottom):
    # 用多个高度带验证竖线，减少一段手写笔画或断线造成的误判。
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = (cv2.Canny(gray, 25, 75) > 0) & (np.abs(dx) > 2*np.abs(dy))
    bands = np.linspace(top, bottom, 13, dtype=int)
    tracks = []
    for peak in _vertical_lines(image):
        x = int(peak)
        strip = edges[:, max(0, x-7):x+8]
        if np.mean(np.any(strip[top:bottom], axis=1)) < .48:
            continue
        hits = [i for i, (a, b) in enumerate(zip(bands, bands[1:]))
                if b > a and np.mean(np.any(strip[a:b] > 0, axis=1)) >= .43]
        if len(hits) >= 8 and hits[-1]-hits[0] >= 8:
            tracks.append((x, int(bands[hits[0]]), int(bands[hits[-1]+1])))
    return tracks


def _quality(result, reference, page):
    aligned = result["aligned"]
    width, height = page["size_px"]
    # 校准样例在 200 DPI 下，同版式的列线允许少量纸张变形，明显移列单独检查。
    tolerance = max(9, round(width*.009))
    target_v, photo_v = [_segments(im, True) for im in (reference, aligned)]
    target_h, photo_h = [_segments(im, False) for im in (reference, aligned)]
    vi, _, ve = _match_segments(target_v, photo_v, tolerance)
    matched_horizontal, _, he = _match_segments(target_h, photo_h, max(tolerance, round(height*.009)))
    # 只有大填写区的内部边界是关键列线。先匹配长线，再寻找实际移列证据。
    body = [f["bbox"] for f in page["fields"] if f["bbox"][3]-f["bbox"][1] > height*.25]
    missing, moved = [], []
    if body:
        top, bottom = min(f[1] for f in body), max(f[3] for f in body)
        left, right = min(f[0] for f in body), max(f[2] for f in body)
        expected = sorted((x, a, b) for x, a, b in _body_tracks(reference, top, bottom)
                          if left+8 < x < right-8 and any(
                              abs(x-f[0]) < 7 or abs(x-f[2]) < 7 for f in body))
        observed = [line for line in _body_tracks(aligned, top, bottom) if left+8 < line[0] < right-8]
        ki, kj, _ = _match_segments(expected, observed, tolerance)
        missing = [x for i, (x, _, _) in enumerate(expected) if i not in ki]
        extra = set(range(len(observed))) - kj
        for i, (x, a, b) in enumerate(expected):
            if i in ki:
                continue
            lo = max((expected[k][0] for k in ki if k < i), default=left)
            hi = min((expected[k][0] for k in ki if k > i), default=right)
            alternatives = [(abs(x-y), j, y) for j in extra for y, c, d in [observed[j]]
                            if lo+tolerance < y < hi-tolerance and tolerance < abs(x-y) <= width*.12
                            and min(b,d)-max(a,c) > .55*(b-a)]
            if alternatives:
                distance, j, y = min(alternatives)
                extra.remove(j)
                moved.append({"template_x": x, "photo_x": y, "error_px": distance})
    source_mask, target_mask = _line_mask(aligned), _line_mask(reference)
    kernel = np.ones((17, 17), np.uint8)
    reverse = cv2.countNonZero(cv2.bitwise_and(cv2.dilate(target_mask, kernel), source_mask))/max(1, cv2.countNonZero(source_mask))
    vertical = len(vi)/len(target_v) if target_v else None
    horizontal = len(matched_horizontal)/len(target_h) if target_h else None
    errors = ve + he
    ref_corners, photo_corners = _table_corners(reference), _table_corners(aligned)
    frame_error = None if ref_corners is None or photo_corners is None else float(
        np.max(np.linalg.norm(ref_corners-photo_corners, axis=1)))
    quality = {"line_overlap": result["score"], "template_line_coverage": result["score"],
               "photo_line_coverage": reverse, "vertical_match_ratio": vertical,
               "horizontal_match_ratio": horizontal, "matched_vertical_count": len(vi),
               "template_vertical_count": len(target_v), "matched_horizontal_count": len(matched_horizontal),
               "template_horizontal_count": len(target_h),
               "median_line_error_px": float(np.median(errors)) if errors else None,
               "p90_line_error_px": float(np.percentile(errors, 90)) if errors else None,
               "frame_max_error_px": frame_error,
               "unmatched_vertical_lines": sorted({round(x) for i, (x, _, _) in enumerate(target_v) if i not in vi}),
               "unmatched_key_vertical_lines": missing,
               "moved_key_vertical_lines": moved}
    return quality


def _assess(quality):
    q = quality
    v, h = q["vertical_match_ratio"], q["horizontal_match_ratio"]
    score = (.35*q["line_overlap"] + .25*q["photo_line_coverage"]
             + .25*(v or 0) + .15*(h or 0))
    if q["moved_key_vertical_lines"]:
        return score, "failed", "关键列分界有长线对应，但位置明显变化"
    if q["line_overlap"] < .60 or q["photo_line_coverage"] < .48:
        return score, "failed", "双向表格线覆盖不足"
    if q["frame_max_error_px"] is not None and q["frame_max_error_px"] > 25:
        return score, "failed", "表格外框位置不一致"
    if len(q["unmatched_key_vertical_lines"]) > 1:
        return score, "failed", "多条关键列分界未能验证"
    # 回归照片右页的短横线容易断开。只有外框及所有关键列线均有证据时才允许横线偏少。
    strong_columns = (not q["unmatched_key_vertical_lines"] and (v or 0) >= .70
                      and q["line_overlap"] >= .80 and q["photo_line_coverage"] >= .60
                      and q["frame_max_error_px"] is not None and q["frame_max_error_px"] <= 15)
    horizontal_ok = h is not None and (h >= .40 or (h >= .30 and strong_columns))
    if (v is None or v < .60 or not horizontal_ok
            or q["median_line_error_px"] is None or q["median_line_error_px"] > 9
            or q["p90_line_error_px"] > 14):
        return score, "uncertain", "内部横竖线匹配证据不足"
    return score, "success", None


def _print_signature(page):
    return (tuple(sorted(w["text"] for w in page["printed_words"])),
            tuple((f["name"], f["type"], tuple(f["bbox"])) for f in page["fields"]))


def run_alignment(photo_path, template_data, template_dir, output_dir, persist=True):
    photo = read_image(photo_path)
    if photo is None:
        raise ValueError(f"无法读取照片：{photo_path}")
    output_dir = Path(output_dir)
    if persist:
        output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    if persist:
        images_dir.mkdir(exist_ok=True)
    crops, seam = split_pages(photo)
    legacy = template_data.get("template_id", "log") == "log"
    groups = {}
    if legacy:
        refs = [p for p in template_data["pages"] if p.get("reference_page") == p["pdf_page"]
                and p["type"] in ("left", "right")]
    else:
        for p in template_data["pages"]:
            if p.get("fillable") and not p.get("review_required"):
                groups.setdefault(p["layout_id"], []).append(p)
        refs = [pages[0] for pages in groups.values()]
    input_layout = "spread_candidate"
    sides = ("left", "right")
    if not legacy and photo.shape[1] / photo.shape[0] < 1.1:
        crops, seam = [(photo, (0, 0, photo.shape[1], photo.shape[0]))], None
        input_layout, sides = "single_candidate", ("single",)
    results = []
    for side, (crop, box) in zip(sides, crops):
        candidates = []
        failures = []
        diagnostics = []
        n = len(results) + 1
        for page in refs:
            ref = read_image(Path(template_dir) / page["image"])
            result, error = align_one(crop, box, ref, legacy)
            if not result:
                failures.append(f"PDF 第 {page['pdf_page']} 页：{error}")
            elif legacy:
                candidates.append((result["score"], page, result, ref))
            else:
                quality = _quality(result, ref, page)
                score, status, reason = _assess(quality)
                result.update(quality=quality, status=status, reason=reason)
                diagnostics.append((score, page, result, ref))
        record = {"side": side, "crop_box_original": list(box), "status": "failed"}
        if legacy:
            candidates = [c for c in candidates if c[1]["type"] == side]
        elif diagnostics:
            diagnostics.sort(key=lambda c: c[0], reverse=True)
            viable = [c for c in diagnostics if c[2]["status"] != "failed"]
            best = (viable or diagnostics)[0]
            score, page, result, ref = best
            variants = groups[page["layout_id"]]
            margin = score-viable[1][0] if len(viable) > 1 else None
            status, reason = result["status"], result["reason"]
            if margin is not None and margin < .045:
                status, reason = "uncertain", "多个可用版式候选得分接近"
            elif status == "success" and len({_print_signature(p) for p in variants}) > 1:
                status, reason = "uncertain", "同一几何版式有不同印刷内容，无法确认实际 PDF 页"
            record.update(status=status, reason=reason, quality=result["quality"],
                          best_candidate_page=page["pdf_page"], layout_id=page["layout_id"],
                          candidate_pdf_pages=[p["pdf_page"] for p in variants], candidate_score_gap=margin,
                          top_score_gap=diagnostics[0][0]-diagnostics[1][0] if len(diagnostics) > 1 else None,
                          actual_pdf_page=page["pdf_page"] if status == "success" and len(variants) == 1 else None,
                          candidates=[{"reference_page": p["pdf_page"], "layout_id": p["layout_id"],
                                       "score": s, "status": r["status"], "reason": r["reason"],
                                       "quality": r["quality"]} for s, p, r, _ in diagnostics],
                          candidates_without_transform=failures)
            if status == "success":
                candidates = [best]
            elif persist:
                overlay = cv2.addWeighted(result["aligned"], .5, ref, .5, 0)
                for line in result["quality"]["moved_key_vertical_lines"]:
                    for x, color in ((line["template_x"], (0, 128, 255)), (line["photo_x"], (255, 130, 0))):
                        cv2.line(overlay, (x, 0), (x, overlay.shape[0]-1), color, 2)
                record["diagnostic_image"] = f"images/diagnostic_{n:02d}.png"
                write_image(output_dir / record["diagnostic_image"], overlay)
        if candidates:
            _, page, result, ref = max(candidates, key=lambda c: c[0])
            if persist:
                write_image(images_dir / f"page_{n:02d}.png", result["aligned"])
                overlay = cv2.addWeighted(result["aligned"], .5, ref, .5, 0)
                write_image(images_dir / f"overlay_{n:02d}.png", overlay)
            else:
                record["_aligned_pixels"] = result["aligned"]
            record.update({"status": "success", "template_type": page["type"],
                           "template_page": page["pdf_page"], "template_image": page["image"],
                           "matrix_original_to_template": result["matrix"],
                           "line_overlap": result["score"], "feature_matches": result["matches"],
                           "ransac_inliers": result["inliers"], "aligned_image": f"images/page_{n:02d}.png",
                           "method": result["method"],
                           "local_x_knots_target_to_base": result["local_x_knots_target_to_base"],
                           "local_correction": result["local_correction"],
                           "overlay_image": f"images/overlay_{n:02d}.png"})
        elif "reason" not in record:
            record["reason"] = "; ".join(failures) or "没有合适的表格参考页"
        results.append(record)
    layout = ("single" if seam is None else "spread") if all(p["status"] == "success" for p in results) else "uncertain"
    return {"template_id": template_data.get("template_id", "log"), "input_layout": layout,
            "input_layout_candidate": input_layout,
            "source_image": str(Path(photo_path).resolve()), "source_size": [photo.shape[1], photo.shape[0]],
            "seam_x_original": seam, "coordinate_system": "original_photo_to_rendered_template_pixels_200dpi",
            "pages": results}


def save_alignment(alignment, template_dir, output_dir):
    """模式判定后再保存探测时生成的图像，避免在错误分类下创建输出。"""
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    for page in alignment["pages"]:
        image = page.pop("_aligned_pixels", None)
        if image is not None:
            ref = read_image(Path(template_dir) / page["template_image"])
            write_image(output_dir / page["aligned_image"], image)
            write_image(output_dir / page["overlay_image"], cv2.addWeighted(image, .5, ref, .5, 0))
