"""Shared image enhancement and PP-OCRv6 crop review."""
import re
from collections import defaultdict
from unicodedata import normalize

import cv2
import numpy as np


def enhance_image(image, *, local=False, correct_lighting=True):
    """Correct darker or uneven paper while preserving pixel coordinates."""
    if min(image.shape[:2]) < 8:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if correct_lighting:
        size = min(71, max(9, (min(gray.shape) // 5) | 1))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        background = cv2.GaussianBlur(background, (0, 0), max(3, size / 5))
        low, high = np.percentile(background, (10, 90))
        if high - low > 28 or high < 155:
            gray = cv2.divide(gray, np.maximum(background, 32), scale=235)
    contrast = cv2.createCLAHE(clipLimit=1.7 if local else 2.0,
                               tileGridSize=(3, 3) if local else (8, 8)).apply(gray)
    return cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)


def prepare_line(crop, enhanced=False):
    if enhanced:
        crop = enhance_image(crop, local=True)
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def normalized(text):
    return "".join(normalize("NFKC", text).split())


def confidence(reading):
    return reading.get("confidence") or 0


def read_line_candidates(jobs, ocr):
    """Read original and contrast-enhanced crops with PP-OCRv6."""
    from direct_recognize import PageOCR, REC_MODEL

    if not isinstance(ocr, PageOCR):
        return {}
    result = defaultdict(list)
    for start in range(0, len(jobs), 24):
        batch = jobs[start:start + 24]
        for variant in ("original", "contrast"):
            crops = [prepare_line(crop, variant == "contrast") for _, crop in batch]
            readings = ocr.recognize_lines(crops)
            if len(readings) != len(batch):
                continue
            for (index, _), reading in zip(batch, readings):
                data = reading.json.get("res", {})
                text = str(data.get("rec_text") or "").strip()
                if text:
                    score = data.get("rec_score")
                    result[index].append({
                        "text": text, "confidence": float(score) if score is not None else None,
                        "source": "text_recognition", "model": REC_MODEL, "variant": variant})
    return result


def variant_agreement(readings, minimum=.90):
    """Require both crop variants to agree. Duplicate reads of one variant do not count."""
    groups = defaultdict(list)
    for reading in readings:
        if reading and confidence(reading) >= minimum:
            groups[normalized(reading["text"])].append(reading)
    matches = [group for group in groups.values()
               if {"original", "contrast"} <= {v.get("variant") for v in group}]
    if len(matches) != 1:
        return None
    preferred = max(matches[0], key=confidence)
    if any(v and confidence(v) >= minimum and normalized(v["text"]) != normalized(preferred["text"])
           for v in readings):
        return None
    return preferred


def _overlap(a, b):
    x0, y0, x1, y1 = a["bbox"]
    u0, v0, u1, v1 = b["bbox"]
    shared = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return shared / max(1, min((x1 - x0)*(y1 - y0), (u1 - u0)*(v1 - v0)))


def _same_extent(a, b):
    aw = a["bbox"][2] - a["bbox"][0]
    bw = b["bbox"][2] - b["bbox"][0]
    return _overlap(a, b) >= .65 and max(aw, bw) <= 1.45 * max(1, min(aw, bw))


def _readable(text):
    return bool(re.search(r"[\w\u3400-\u9fff]", text))


def _line_crop(image, box):
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if min(h, w) < 7 or h > w * 1.65:
        return None
    pad = max(2, min(6, round(h * .12)))
    return image[max(0, int(y0) - pad):min(image.shape[0], int(y1) + pad + 1),
                 max(0, int(x0) - pad):min(image.shape[1], int(x1) + pad + 1)]


def _review(original, chosen, candidates, reason, needs_review):
    return {"field": "文字", "original": original["text"] if original else "",
            "original_confidence": original.get("confidence") if original else None,
            "selected": chosen["text"], "candidates": candidates, "reasons": [reason],
            "needs_review": needs_review}


def review_text_boxes(image, items, enhanced_items, ocr, *, recover_missing=True):
    """Compare spatially compatible readings, preserving source text on disagreement."""
    from direct_recognize import PageOCR, REC_MODEL
    from log_fields import _signature

    if not isinstance(ocr, PageOCR):
        return items
    jobs, targets = [], {}
    for index, item in enumerate(items):
        matching = [candidate for candidate in enhanced_items if _same_extent(item, candidate)]
        alternate = max(matching, key=confidence, default=None)
        disagreement = any(confidence(v) >= .94 and normalized(v["text"]) != normalized(item["text"])
                           for v in matching)
        if item.get("field_review") or not (confidence(item) < .93 or disagreement and confidence(alternate) >= .94):
            continue
        crop = _line_crop(image, item["bbox"])
        if crop is not None and crop.size:
            key = len(jobs)
            jobs.append((key, crop))
            targets[key] = (index, item, matching)
    if recover_missing:
        for item in enhanced_items:
            if confidence(item) < .94 or not _readable(item["text"]) or any(
                    _overlap(item, old) >= .25 for old in items):
                continue
            crop = _line_crop(image, item["bbox"])
            if crop is not None and crop.size:
                key = len(jobs)
                jobs.append((key, crop))
                targets[key] = (None, item, [item])
    results = read_line_candidates(jobs, ocr)
    updated = list(items)
    for key, (index, item, matching) in targets.items():
        readings = results.get(key, [])
        agreement = variant_agreement(readings)
        alternate = max(matching, key=confidence, default=None)
        detector = [{"text": v["text"], "confidence": v["confidence"],
                     "model": REC_MODEL, "source": "enhanced_detection"} for v in matching]
        candidates = detector + readings
        if index is None:
            if agreement and normalized(agreement["text"]) == normalized(item["text"]) and not any(
                    _overlap(item, old) >= .25 for old in updated):
                review = _review(None, item, candidates, "增强图检测到新文字，原图和增强裁片复识一致", False)
                updated.append({**item, "field_review": review})
            continue
        text = normalized(item["text"])
        agreeing_text = normalized(agreement["text"]) if agreement else None
        # Numeric values and named signatures get their own more restrictive
        # review. Never replace a plausible number because another is plausible.
        numeric = bool(re.fullmatch(r"[0-9.:/,+\-%]+", text))
        signature = bool(_signature(item["text"]))
        detector_agrees = alternate and agreeing_text == normalized(alternate["text"]) and not any(
            confidence(v) >= .94 and normalized(v["text"]) != agreeing_text for v in matching)
        if (agreement and agreeing_text != text and confidence(item) < .90 and
                detector_agrees and _readable(agreement["text"]) and
                abs(len(agreeing_text) - len(text)) <= max(1, len(text) // 4) and not numeric and not signature):
            chosen = {**item, "text": agreement["text"], "confidence": agreement["confidence"]}
            updated[index] = {**chosen, "field_review": _review(
                item, chosen, candidates, "增强图检测与两次裁片复识一致，已更新", False)}
        elif agreement and agreeing_text == text and not any(
                confidence(v) >= .94 and normalized(v["text"]) != text for v in matching):
            if confidence(item) < .93:
                updated[index] = {**item, "field_review": _review(
                    item, item, candidates, "原图和增强裁片复识均符合原读法", False)}
        elif candidates and (confidence(item) < .85 or any(
                confidence(reading) >= .90 and normalized(reading["text"]) != text for reading in candidates)):
            updated[index] = {**item, "field_review": _review(
                item, item, candidates, "识别候选存在疑问，请核对原件", True)}
    return updated


def recognize_region(image, ocr):
    """Recognize original pixels and an enhanced copy of one page or field."""
    from direct_recognize import PageOCR, _ocr_items

    if not image.size:
        return []
    items = _ocr_items(ocr.predict(image))
    if isinstance(ocr, PageOCR) and min(image.shape[:2]) >= 12:
        enhanced = _ocr_items(ocr.predict(enhance_image(image)))
        items = review_text_boxes(image, items, enhanced, ocr)
    return items
