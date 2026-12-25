"""Re-read doubtful handwritten numbers from their original table cells."""
import re
from decimal import Decimal
from unicodedata import normalize

import cv2
import numpy as np

from scanned_grid import grid_text_entries
from ocr_refine import confidence as _score, prepare_line as _prepare, read_line_candidates, variant_agreement


RECHECK_SCORE = .94
ACCEPT_SCORE = .90
DECIMAL_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
TIME = re.compile(r"([0-9]{1,2}):([0-5][0-9])")
DEPTH_ROLES = ("depth_from", "depth_to", "depth_total")
DATE_LIMITS = {"month": 12, "day": 31}


def _normalize(text):
    return "".join(normalize("NFKC", text).split())


def _target_columns(grid, entries):
    _, _, _, header_rows, bounds = grid
    columns = {}
    headers = []
    for index, (r0, c0, _, c1) in enumerate(bounds):
        if r0 < header_rows:
            parts = sorted(entries.get(index, ()), key=lambda item: (item["y"], item["x"]))
            headers.append((c0, c1, _normalize("".join(item["text"] for item in parts))))
    clock_ends = {c1 - 1 for c0, c1, text in headers if c1 - c0 >= 2 and "工作时间" in text}
    for c0, c1, text in headers:
        if "钻进深度" in text or "进尺深度" in text:
            for col in range(c0, c1):
                columns[col] = "depth"
    for c0, c1, text in headers:
        if c1 != c0 + 1:
            continue
        if re.fullmatch(r"(?:时/?分|时间(?:\((?:时|时分)\))?)", text) or (c0 in clock_ends and text.endswith("分")):
            columns[c0] = "clock"
        elif text.startswith(("纯钻", "辅助")):
            columns[c0] = "duration"
        elif columns.get(c0) == "depth":
            for label, role in zip(("由", "至", "共"), DEPTH_ROLES):
                if text.startswith(label):
                    columns[c0] = role
                    break
    return columns


def _valid(text, kind):
    value = _normalize(text)
    if kind in DATE_LIMITS:
        return bool(re.fullmatch(r"[0-9]{1,2}", value) and 1 <= int(value) <= DATE_LIMITS[kind])
    time = TIME.fullmatch(value)
    if kind == "clock":
        return bool(time and int(time[1]) < 24)
    if kind == "duration" and time:
        return True
    return bool(DECIMAL_NUMBER.fullmatch(value))


def _ink_in_cell(crop):
    """Filter empty cells before OCR, ignoring long marks left by the table grid."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[2:-2, 2:-2]
    if min(gray.shape) < 8:
        return False
    gray = cv2.GaussianBlur(gray, (3, 3), .8)
    shade = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    _, _, stats, _ = cv2.connectedComponentsWithStats((shade >= 24).astype(np.uint8))
    return any(w >= 3 and h >= 5 and area >= 26 and w < gray.shape[1] * .8 and h <= w * 6
               for _, _, w, h, area in stats[1:])


def _cell_crop(image, left, top, right, bottom, *, include_right_edge=False):
    h, w = bottom - top, right - left
    if min(w, h) < 16:
        return None
    px, py = min(5, w // 12), min(4, h // 12)
    right_padding = 0 if include_right_edge else px
    return image[top + py:bottom - py, left + px:right - right_padding]


def _recheck(jobs, ocr, enhance=False):
    from direct_recognize import PageOCR, REC_MODEL, _ocr_items

    readings = {}
    for start in range(0, len(jobs), 24):
        batch = jobs[start:start + 24]
        predictions = list(ocr.predict([_prepare(crop, enhance) for _, crop in batch]))
        if len(predictions) != len(batch):
            continue
        for (index, _), prediction in zip(batch, predictions):
            boxes = _ocr_items([prediction])
            if len(boxes) == 1:
                box = boxes[0]
                readings[index] = {"text": box["text"], "confidence": box["confidence"]}
                if isinstance(ocr, PageOCR):
                    readings[index].update(model=REC_MODEL, source="primary_pipeline",
                                           variant="contrast" if enhance else "original")
    return readings


def _read_variants(jobs, originals, kinds, ocr):
    first = _recheck(jobs, ocr)
    unresolved = [(index, crop) for index, crop in jobs
                  if not (originals[index] and first.get(index) and
                          _valid(first[index]["text"], kinds[index]) and
                          _normalize(first[index]["text"]) == _normalize(originals[index]["text"]) and
                          _score(first[index]) >= RECHECK_SCORE)]
    return first, _recheck(unresolved, ocr, enhance=True)


def _interpret(original, kind, first, second):
    original_text = original["text"] if original else ""
    is_valid = _valid(original_text, kind)
    candidate = [reading for reading in (first, second) if reading and _valid(reading["text"], kind)]
    uncertain_date = (kind in DATE_LIMITS and original and
                      (_score(original) < RECHECK_SCORE or original.get("split_from_joined_box")))
    if ((not is_valid or uncertain_date) and len(candidate) == 2 and
            _normalize(candidate[0]["text"]) == _normalize(candidate[1]["text"]) and
            min(map(_score, candidate)) >= ACCEPT_SCORE):
        preferred = max(candidate, key=_score)
        if _normalize(preferred["text"]) != _normalize(original_text):
            return preferred, ["两种逐格读法一致，已补录" if not original else "两种逐格读法一致，已更新"]
    if any(_normalize(reading["text"]) != _normalize(original_text) for reading in candidate):
        return None, ["初次识别与复识候选不同" if original else "格内有笔迹，复识尚未确认"]
    if not original:
        return None, ["格内有笔迹，未识别出有效数值"]
    if not is_valid:
        return None, ["数值或时间格式异常"]
    if max([_score(original)] + [_score(reading) for reading in candidate]) < RECHECK_SCORE:
        return None, ["识别置信分数偏低"]
    return None, []


def _numeric_readings(jobs, originals, kinds, ocr, edge_crops=None):
    from direct_recognize import PageOCR

    first, second = _read_variants(jobs, originals, kinds, ocr)
    results = {}
    followups, edge_jobs = [], []
    edge_crops = edge_crops or {}
    for index, crop in jobs:
        a, b = first.get(index), second.get(index)
        chosen, reasons = _interpret(originals[index], kinds[index], a, b)
        results[index] = chosen, reasons, [a, b]
        if reasons and not chosen:
            extended = edge_crops.get(index) if isinstance(ocr, PageOCR) else None
            if extended is not None:
                edge_jobs.append((index, extended))
                followups.append((index, extended))
            else:
                followups.append((index, crop))
    for index, reading in _recheck(edge_jobs, ocr).items():
        results[index][2].append({**reading, "source": "full_cell_width"})
    for index, alternatives in read_line_candidates(followups, ocr).items():
        _, reasons, candidates = results[index]
        kind = kinds[index]
        original = originals[index]["text"] if originals[index] else ""
        readings = [reading for reading in alternatives if _valid(reading["text"], kind)]
        preferred = variant_agreement(readings, ACCEPT_SCORE)
        if preferred:
            text = _normalize(preferred["text"])
            # Require corroboration from the original detector + OCR pipeline
            # before an uncertain blank or malformed field can be changed.
            detected = {_normalize(c["text"]) for c in candidates if c and _valid(c["text"], kind)}
            if not _valid(original, kind) and detected == {text}:
                results[index] = preferred, ["直接识别与原复识一致，已更新"], candidates + alternatives
                continue
        if any(_normalize(c["text"]) != _normalize(original) for c in readings):
            reasons = [*reasons, "有裁片直接识别候选，请对照原件"]
        results[index] = None, reasons, candidates + alternatives
    return results


def _grid_item(reading, xs, ys, row, col):
    left, right, top, bottom = xs[col], xs[col + 1], ys[row], ys[row + 1]
    pad_x, pad_y = (right - left) * .12, (bottom - top) * .18
    return {**reading, "x": left + pad_x, "y": (top + bottom) / 2,
            "height": bottom - top - 2 * pad_y,
            "bbox": [left + pad_x, top + pad_y, right - pad_x, bottom - pad_y]}


def _record(row, col, kind, original, candidates, selected, reasons, needs_review):
    return {"grid_row": row, "grid_column": col, "field": kind,
            "original": original["text"] if original else "",
            "original_confidence": original.get("confidence") if original else None,
            "candidates": candidates, "selected": selected,
            "reasons": reasons, "needs_review": needs_review}


def _mark_depth_discrepancies(values, records):
    by_row = {}
    for (row, col), (kind, item) in values.items():
        if kind in DEPTH_ROLES and _valid(item["text"], kind):
            by_row.setdefault(row, {})[kind] = (col, item)
    for row, fields in by_row.items():
        if len(fields) != 3:
            continue
        start, end, total = (Decimal(_normalize(fields[kind][1]["text"])) for kind in DEPTH_ROLES)
        # Allow for the rounding implied by the least precise written value.
        tolerance = sum(Decimal(1).scaleb(value.as_tuple().exponent)
                        for value in (start, end, total)) / 2
        if abs(end - start - total) <= tolerance:
            continue
        for kind, (col, item) in fields.items():
            key = row, col
            record = records.get(key) or _record(row, col, kind, item, [], item["text"], [], True)
            record["needs_review"] = True
            record["reasons"].append("同一行的「至－由」与「共计」不一致")
            records[key] = record


def review_numeric_cells(grid, items, ocr, date_columns=None):
    """Leave plausible readings as entered; record disagreements for human review."""
    image, xs, ys, header_rows, bounds = grid
    entries = grid_text_entries(grid, items)
    columns = _target_columns(grid, entries)
    columns.update(date_columns or {})
    jobs, originals, values, edge_crops = [], {}, {}, {}
    for index, (row, col, r1, c1) in enumerate(bounds):
        if row < header_rows or r1 != row + 1 or c1 != col + 1 or col not in columns:
            continue
        boxes = entries.get(index, ())
        if len(boxes) > 1:
            continue
        kind = columns[col]
        original = boxes[0] if boxes else None
        if original:
            # Shift notes can cross a numeric column; preserve actual text.
            text = _normalize(original["text"])
            if kind in DATE_LIMITS:
                if re.search(r"[\u3400-\u9fff]", text):
                    continue
            elif not re.fullmatch(r"[0-9.:,;=OoIlSB|/+-]+", text):
                continue
            values[row, col] = kind, original
            if (_valid(original["text"], kind) and _score(original) >= RECHECK_SCORE and
                    not (kind in DATE_LIMITS and original.get("split_from_joined_box"))):
                continue
        crop = _cell_crop(image, xs[col], ys[row], xs[c1], ys[r1])
        if crop is None or (not original and not _ink_in_cell(crop)):
            continue
        jobs.append((index, crop))
        originals[index] = original
        if (kind == "clock" and original and not _valid(original["text"], kind) and
                original["bbox"][2] >= xs[c1] - (xs[c1] - xs[col]) * .15):
            edge_crops[index] = _cell_crop(image, xs[col], ys[row], xs[c1], ys[r1], include_right_edge=True)

    readings = _numeric_readings(jobs, originals, {index: columns[bounds[index][1]] for index, _ in jobs},
                                 ocr, edge_crops=edge_crops)
    records, replacements, additions = {}, {}, []
    for index, _ in jobs:
        row, col, _, _ = bounds[index]
        kind, original = columns[col], originals[index]
        chosen, reasons, candidates = readings[index]
        if chosen:
            item = _grid_item(chosen, xs, ys, row, col)
            if original:
                replacements[id(original)] = item
            else:
                additions.append(item)
            values[row, col] = kind, item
        if reasons:
            selected = chosen or original or {"text": ""}
            records[row, col] = _record(row, col, kind, original, candidates,
                                        selected["text"], reasons, chosen is None)
            if original and "field_review" in original:
                records[row, col]["previous_review"] = original["field_review"]
    _mark_depth_discrepancies(values, records)
    summary = {"target_columns": columns, "rechecked": len(jobs),
               "accepted": len(replacements) + len(additions),
               "cells": [records[key] for key in sorted(records)]}
    return [replacements.get(id(item), item) for item in items] + additions, summary


def _reread_stacked_counts(image, left, right, body_top, entries, ocr):
    """Split tall OCR boxes in a blow-count column using the original ink."""
    from direct_recognize import PageOCR

    if not isinstance(ocr, PageOCR):
        return entries
    width = right - left
    tall = [item for item in entries if item["height"] > width * 2.1 and _score(item) < .9]
    if width < 24 or body_top >= image.shape[0]:
        return entries
    inset = max(3, round(width * .07))
    crop = image[body_top:, left + inset:right - inset]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), .65)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    ink = cv2.morphologyEx((dark >= 9).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # Ignore thin strokes such as a slash extending into the following line.
    active = np.flatnonzero(ink.sum(axis=1) >= max(5, round(crop.shape[1] * .18)))
    bands = [(int(group[0]), int(group[-1])) for group in np.split(active, np.flatnonzero(np.diff(active) > 6) + 1)
             if group.size and group[-1] - group[0] >= 7]
    jobs, boxes = [], {}
    for index, (top, bottom) in enumerate(bands):
        start = max(0, top - 10, (bands[index - 1][1] + top) // 2 if index else 0)
        end = min(len(crop), bottom + 11,
                  (bottom + bands[index + 1][0]) // 2 if index + 1 < len(bands) else len(crop))
        if end - start > width * 1.5:
            continue
        jobs.append((index, crop[start:end]))
        boxes[index] = [left + inset, body_top + start, right - inset, body_top + end]
    candidates = read_line_candidates(jobs, ocr)
    replacements = {}
    for item in tall:
        split = []
        for index, box in boxes.items():
            _, top, _, bottom = box
            y = (top + bottom) / 2
            if not item["bbox"][1] <= y <= item["bbox"][3]:
                continue
            readings = candidates.get(index, [])
            agreement = variant_agreement(readings, .76)
            value = _normalize(agreement["text"]) if agreement else ""
            if not value:
                from date_shift import _select
                value, _ = _select(readings, lambda text: bool(re.fullmatch(r"[标动][0-9]+", text)),
                                   threshold=.85, minimum=.6)
            plausible = bool(re.fullmatch(r"[0-9]+/[0-9]+|[标动][0-9]*", value))
            confirmed = plausible and variant_agreement(readings, ACCEPT_SCORE) is not None
            reason = "逐行复识一致" if confirmed else "已分隔笔迹，读数待核对"
            text = value if plausible else "待核对"
            review = {"field": "贯入击数", "original": item["text"], "selected": text,
                      "candidates": readings, "reasons": [reason], "needs_review": not confirmed}
            split.append({**item, "text": text, "x": box[0], "y": y, "height": bottom - top,
                          "bbox": box, "field_review": review})
        if sum(line["text"] != "待核对" for line in split) >= 2 and any(
                not line["field_review"]["needs_review"] for line in split):
            replacements[id(item)] = split
        else:
            item["field_review"] = {"field": "贯入击数", "original": item["text"], "selected": item["text"],
                                    "candidates": [], "reasons": ["多行笔迹未能可靠拆分"], "needs_review": True}
    result = [line for item in entries for line in replacements.get(id(item), [item])]
    for index, box in boxes.items():
        _, top, _, bottom = box
        center = (top + bottom) / 2
        if any(item["bbox"][1] - 4 <= center <= item["bbox"][3] + 4 or
               min(bottom, item["bbox"][3]) - max(top, item["bbox"][1]) >= .35 * (bottom - top)
               for item in result):
            continue
        readings = candidates.get(index, [])
        selected = variant_agreement(readings, .94)
        if not selected or not re.fullmatch(r"[0-9]+/[0-9]+|[标动][0-9]*", _normalize(selected["text"])):
            continue
        value = _normalize(selected["text"])
        review = {"field": "贯入击数", "original": "", "selected": value, "candidates": readings,
                  "reasons": ["从原列笔迹补读未检测到的一行"], "needs_review": True}
        result.append({"text": value, "confidence": selected["confidence"], "x": box[0],
                       "y": center, "height": bottom - top, "bbox": box, "field_review": review})
    return sorted(result, key=lambda item: item["y"])


def _read_near_column_edges(image, left, right, body_top, entries, ocr):
    """Re-read doubtful numbers with room for strokes close to the rules."""
    from direct_recognize import PageOCR, _ocr_items

    if not isinstance(ocr, PageOCR) or (
            entries and all(item.get("field_review", {}).get("field") not in (None, "文字") or
                            _score(item) >= .77 for item in entries)):
        return entries
    pad = min(8, (right - left) // 8)
    start = max(0, left - pad)
    crop = image[body_top:, start:right + pad]
    result = list(entries)
    for candidate in _ocr_items(ocr.predict(crop), start):
        a, top, b, bottom = candidate["bbox"]
        if (not left <= (a + b) / 2 < right or min(b, right) - max(a, left) < .65 * (b - a)
                or not _valid(candidate["text"], "number") or _score(candidate) < .88):
            continue
        top, bottom = top + body_top, bottom + body_top
        matches = [item for item in result if
                   min(bottom, item["bbox"][3]) - max(top, item["bbox"][1]) > .45 * min(
                       bottom - top, item["height"])]
        if not matches and _score(candidate) >= .95:
            original = None
        elif (len(matches) == 1 and matches[0].get("field_review", {}).get("field") in (None, "文字")
              and _score(matches[0]) < .72
              and _normalize(matches[0]["text"]) != _normalize(candidate["text"])):
            original = matches[0]
            result.remove(original)
        else:
            continue
        field_review = {"field": "数值", "original": original["text"] if original else "",
                        "selected": candidate["text"], "candidates": [candidate],
                        "reasons": ["放宽列边缘后复读"], "needs_review": True}
        if original and "field_review" in original:
            field_review["previous_review"] = original["field_review"]
        result.append({**candidate, "bbox": [a, top, b, bottom], "y": (top + bottom) / 2,
                       "field_review": field_review})
    return sorted(result, key=lambda item: item["y"])


def review_column_fields(table, ocr):
    """Review existing numeric boxes when the form has columns but no ruled body rows."""
    from date_shift import is_date_shift_header, review_date_shift

    image, xs = table["image"], table["columns"]
    columns, jobs, originals, positions = {}, [], {}, {}
    records = []
    for col, items in enumerate(table["data"]):
        label = "".join(_normalize(cell["text"]) for cell in table["header_cells"]
                        if cell["column_start"] <= col < cell["column_end"])
        if is_date_shift_header(label):
            table["data"][col] = review_date_shift(table, col, items, ocr)
            records.extend(item["field_review"] for item in table["data"][col] if "field_review" in item)
            continue
        if "贯入击数" in label:
            items = _reread_stacked_counts(image, xs[col], xs[col + 1], table["body_top"], items, ocr)
            table["data"][col] = items
        if re.search(r"时/?分", label) and "月日" not in label:
            kind = "clock"
        elif re.search(r"纯钻|辅助", label) and "作业名称" not in label:
            kind = "duration"
        elif re.search(r"钻进深度|层深|层厚|深度|进尺|直径|长度|采取率|击数|水位|稳定时间", label):
            kind = "number"
        else:
            records.extend(item["field_review"] for item in items if "field_review" in item)
            continue
        if any(figure["column"] == col for figure in table["figures"]):
            continue
        if kind == "number" and "击数" not in label:
            items = _read_near_column_edges(image, xs[col], xs[col + 1], table["body_top"], items, ocr)
            table["data"][col] = items
        columns[col] = kind
        for position, item in enumerate(items):
            previous = item.get("field_review")
            if previous and previous.get("field") != "文字":
                records.append(previous)
                continue
            value = _normalize(item["text"])
            if not re.fullmatch(r"[0-9.:,;=OoIlSB|/+\-%m]+", value):
                if previous:
                    records.append(previous)
                elif kind == "number" and _score(item) < .55:
                    review = _record(None, col, kind, item, [], item["text"], ["数值栏中存在低置信文字"], True)
                    item["field_review"] = review
                    records.append(review)
                continue
            # Units remain part of the original string; avoid guessing their value.
            if value.endswith(("%", "m")) or (_valid(value, kind) and _score(item) >= RECHECK_SCORE):
                if previous:
                    records.append(previous)
                continue
            x0, y0, x1, y1 = item["bbox"]
            left = max(xs[col] + 2, int(x0) - 5)
            right = min(xs[col + 1] - 2, int(x1) + 6)
            top = max(table["body_top"], int(y0) - 5)
            bottom = min(image.shape[0], int(y1) + 6)
            if right - left < 10 or bottom - top < 10:
                if previous:
                    records.append(previous)
                continue
            index = len(jobs)
            jobs.append((index, image[top:bottom, left:right]))
            originals[index], positions[index] = item, (col, position)
    readings = _numeric_readings(jobs, originals, {index: columns[col] for index, (col, _) in positions.items()}, ocr)
    accepted = sum(not entry["needs_review"] for entry in records)
    rechecked = len(records) + len(jobs)
    for index, _ in jobs:
        col, position = positions[index]
        item, kind = originals[index], columns[col]
        chosen, reasons, candidates = readings[index]
        if not reasons:
            if "field_review" in item:
                records.append(item["field_review"])
            continue
        selected = chosen or item
        review = _record(None, col, kind, item, candidates, selected["text"], reasons, chosen is None)
        if "field_review" in item:
            review["previous_review"] = item["field_review"]
        records.append(review)
        table["data"][col][position] = {**item, **selected, "field_review": review}
        accepted += chosen is not None
    return {"target_columns": columns, "rechecked": rechecked, "accepted": accepted,
            "cells": records, "calendar_header": [], "signature_cells": []}
