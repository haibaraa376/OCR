"""Improve OCR and field grouping on pages without a complete table grid."""
import re
from unicodedata import normalize

import cv2
import numpy as np

from table_excel import _clusters


LABELS = ("钻孔编号", "钻孔号数", "钻孔号", "工程名称", "项目名称", "设计孔深", "实钻深度",
          "孔口标高", "钻机类型", "开工日期", "完工日期", "记录日期", "施工单位", "里程", "座标", "坐标")
FIELD = re.compile(r"^(?:(m)\s+)?(" + "|".join(LABELS) + r")\s*[:：]?\s*(.*)$")
NUMERIC_LABELS = {"设计孔深", "实钻深度", "孔口标高"}
TITLE_VARIANT = re.compile(r"钻探[日口曰目]志")


def _compact_text(text):
    return "".join(normalize("NFKC", text).split())


def _overlaps(a, b):
    x0, y0, x1, y1 = a["bbox"]
    u0, v0, u1, v1 = b["bbox"]
    intersection = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return intersection >= .35 * max(1, min((x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0)))


def _has_cover_fields(items):
    labels = {match[2] for item in items if (match := FIELD.match(item["text"]))}
    return len(labels) >= 2 and any(
        "钻孔位置草图" in _compact_text(item["text"]) or TITLE_VARIANT.fullmatch(_compact_text(item["text"]))
        for item in items)


def _piece(item, text, left, right, role=None):
    _, y0, _, y1 = item["bbox"]
    part = {**item, "text": text, "x": left, "bbox": [left, y0, right, y1]}
    if role:
        part["layout_role"] = role
    return part


def _supplement(items, enhanced, review_new=False):
    """Add clear new fragments; never replace a conflicting existing reading."""
    result = list(items)
    for candidate in enhanced:
        if (candidate.get("confidence") or 0) < .92:
            continue
        hits = [item for item in result if _overlaps(candidate, item)]
        if not hits:
            if review_new:
                candidate = {**candidate, "field_review": {
                    "field": "文字", "original": "", "selected": candidate["text"],
                    "candidates": [{"text": candidate["text"], "confidence": candidate["confidence"],
                                    "source": "enhanced_detection"}],
                    "reasons": ["增强图补读，请核对原件"], "needs_review": True}}
            result.append(candidate)
            continue
        match = FIELD.match(candidate["text"])
        if len(hits) != 1 or not match:
            continue
        _, label, value = match.groups()
        if (_compact_text(hits[0]["text"]) != label or label not in NUMERIC_LABELS or
                not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?\s*m?", normalize("NFKC", value))):
            continue
        # The enhanced image read a value in the continuation of a printed field.
        left, right = hits[0]["bbox"][2] + 2, candidate["bbox"][2]
        if right - left < 10:
            continue
        value_item = _piece(candidate, value, left, right, "value")
        value_item["field_review"] = {"field": label, "original": "", "selected": value,
                                      "candidates": [{"text": value, "confidence": candidate["confidence"]}],
                                      "reasons": ["局部增强补读填写值"], "needs_review": review_new}
        result.append(value_item)
    return result


def _compact_title_image(crop):
    """Reduce large gaps between printed glyphs before reading the entire title."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 20 or w < h * 1.8:
        return crop
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 51, 12)
    active = np.flatnonzero(np.count_nonzero(ink, axis=0) > h * .09)
    if not len(active):
        return crop
    breaks = np.split(active, np.flatnonzero(np.diff(active) > h * .21) + 1)
    spans = [(max(0, int(group[0]) - 4), min(w, int(group[-1]) + 5))
             for group in breaks if len(group) >= h * .14]
    if len(spans) < 3:
        return crop
    margin = np.full((h, max(5, round(h * .055)), 3), 255, np.uint8)
    panels = [img for start, stop in spans for img in (crop[:, start:stop], margin)]
    return np.concatenate(panels[:-1], axis=1)


def _review_title(image, item, ocr, cover):
    from direct_recognize import PageOCR
    from ocr_refine import read_line_candidates, variant_agreement

    x0, y0, x1, y1 = map(round, item["bbox"])
    ypad = max(3, round((y1 - y0) * .07))
    crop = image[max(0, y0 + ypad):y1 - ypad, max(0, x0):x1]
    candidates = []
    if isinstance(ocr, PageOCR) and crop.size:
        compact = _compact_title_image(crop)
        candidates = read_line_candidates([(0, compact)], ocr).get(0, [])
    original = _compact_text(item["text"])
    selected = item["text"]
    reason = None
    # A known printed title can be normalized only on a confirmed drilling
    # cover. Do not replace similar characters in arbitrary body text.
    if cover and TITLE_VARIANT.fullmatch(original):
        selected = "钻探日志"
        if original != selected:
            reason = ("分隔字形复识确认印刷标题" if any(_compact_text(v["text"]) == selected for v in candidates)
                      else "结合封面表单字段校正固定印刷标题")
    else:
        agreement = variant_agreement(candidates, .96)
        if agreement and (item.get("confidence") or 0) < .88:
            alternative = _compact_text(agreement["text"])
            if abs(len(original) - len(alternative)) <= 1 and alternative != original:
                selected, reason = alternative, "两次紧凑标题复识一致"
    revised = {**item, "text": selected, "layout_role": "title"}
    if reason:
        revised["field_review"] = {"field": "印刷标题", "original": item["text"], "selected": selected,
                                    "candidates": candidates, "reasons": [reason], "needs_review": False}
    return revised


def _split_form_item(item):
    match = FIELD.match(item["text"])
    if not match:
        return [item]
    pieces = [(text, role) for text, role in zip(match.groups(), ("unit", "label", "value")) if text]
    widths = [sum(1 if ord(char) > 255 else .6 for char in text) for text, _ in pieces]
    left, _, right, _ = item["bbox"]
    scale = (right - left) / sum(widths)
    result = []
    for (text, role), span in zip(pieces, widths):
        end = left + span * scale
        result.append(_piece(item, text, left, end, role))
        left = end
    return result


def refine_positioned_text(image, items, ocr):
    from direct_recognize import PageOCR, _ocr_items
    from ocr_refine import enhance_image, read_line_candidates, review_text_boxes, variant_agreement

    height, width = image.shape[:2]
    if min(height, width) < 120:
        return items
    review_new = isinstance(ocr, PageOCR)
    balanced = enhance_image(image)
    enhanced = _ocr_items(ocr.predict(balanced))
    if review_new:
        # Straight CLAHE retains faint pencil strokes that shadow correction
        # can attenuate. Keep the extra detector reading when it differs.
        contrast_only = enhance_image(image, correct_lighting=False)
        if not np.array_equal(balanced, contrast_only):
            enhanced.extend(_ocr_items(ocr.predict(contrast_only)))
    items = review_text_boxes(image, items, enhanced, ocr)
    items = _supplement(items, enhanced, review_new=review_new)
    if review_new:
        jobs = []
        for index, item in enumerate(items):
            if (item.get("layout_role") == "value" and
                    item.get("field_review", {}).get("field") in NUMERIC_LABELS):
                a, b, c, d = map(round, item["bbox"])
                crop = image[max(0, b - 3):d + 4, max(0, a - 2):c + 3]
                if crop.size:
                    jobs.append((index, crop))
        for index, candidates in read_line_candidates(jobs, ocr).items():
            review = items[index]["field_review"]
            review["candidates"].extend(candidates)
            agreement = variant_agreement(candidates)
            if agreement and _compact_text(agreement["text"]) == _compact_text(review["selected"]):
                review["reasons"].append("原图和增强裁片复识均确认填写值")
                review["needs_review"] = False
    cover = _has_cover_fields(items)
    revised = []
    for item in items:
        text = _compact_text(item["text"])
        cover_title = cover and TITLE_VARIANT.fullmatch(text) and item["y"] < height * .55
        large_title = item["y"] < height * .48 and item["height"] > height * .072 and 3 <= len(text) <= 16
        if cover_title or large_title:
            revised.append(_review_title(image, item, ocr, cover))
        elif cover:
            revised.extend(_split_form_item(item))
        else:
            revised.append(item)
    return revised
