"""Recover calendar headers and keep handwritten signatures together."""
import re
from bisect import bisect_right
from unicodedata import normalize

import cv2
import numpy as np

from scanned_grid import _clusters, grid_text_entries


YEAR = re.compile(r"(?<![0-9])([12][0-9]{3})\s*年")
SIGNATURE = re.compile(r"(钻探技术人员|小班记录|地质人员|班组长|班长|机长|记录员|记录人|记录)\s*:?\s*([\u3400-\u9fff·]{0,5})")


def _text(text):
    return "".join(normalize("NFKC", text).split())


def _date_divider(image, left, right, top, bottom):
    """Find the short year line covering just the month and day subcolumns."""
    crop = image[top:bottom, left:right]
    h, w = crop.shape[:2]
    if h < 45 or w < 32:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 25, 7)
    ruled = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, round(w * .70)), np.uint8))
    hits = np.flatnonzero(np.mean(ruled != 0, axis=1) >= .78)
    candidates = [y for y in _clusters(hits) if .12 * h <= y <= .58 * h]
    return top + candidates[0] if len(candidates) == 1 else None


def _header_item(text, xs, ys, row, col, stop):
    left, right = xs[col] + 4, xs[stop] - 4
    top, bottom = ys[row] + 3, ys[row + 1] - 3
    return {"text": text, "x": left, "y": (top + bottom) / 2, "height": bottom - top,
            "bbox": [left, top, right, bottom], "confidence": None}


def refine_calendar_header(grid, items, ocr=None):
    """Use the detected short divider to restore one year cell above two date cells."""
    image, xs, ys, header_rows, bounds = grid
    if header_rows < 2:
        return grid, items, {}
    bounds = [tuple(cell) for cell in bounds]
    entries = grid_text_entries(grid, items)
    for index, (_, left, band, stop) in enumerate(bounds):
        if band >= header_rows or stop - left != 3:
            continue
        label = "".join(_text(item["text"]) for item in entries.get(index, ()))
        if label != "工作时间":
            continue
        month, day = (band, left, band + 1, left + 1), (band, left + 1, band + 1, stop - 1)
        if month not in bounds or day not in bounds:
            continue
        date_items = entries.get(bounds.index(month), []) + entries.get(bounds.index(day), [])
        divider = _date_divider(image, xs[left], xs[stop - 1], ys[band], ys[band + 1])
        if divider is None:
            continue
        year_items = [item for item in date_items if item["y"] <= divider + 4]
        year_item = _read_year(image, xs, ys[band], divider, left, stop - 1, year_items, ocr)
        insert = band + 1
        rows = [*ys[:insert], divider, *ys[insert:]]
        rebuilt = [(r0 + (r0 >= insert), c0, r1 + (r1 >= insert), c1)
                   for r0, c0, r1, c1 in bounds if (r0, c0, r1, c1) not in (month, day)]
        rebuilt.extend(((band, left, insert, stop - 1), (insert, left, insert + 1, left + 1),
                        (insert, left + 1, insert + 1, stop - 1)))
        removed = {id(item) for item in date_items}
        updated = [item for item in items if id(item) not in removed]
        updated.extend(({**_header_item(year_item["text"], xs, rows, band, left, stop - 1), **year_item},
                        _header_item("月", xs, rows, insert, left, left + 1),
                        _header_item("日", xs, rows, insert, left + 1, stop - 1)))
        return (image, xs, rows, header_rows + 1, sorted(rebuilt)), updated, {left: "month", left + 1: "day"}
    return grid, items, {}


def _read_year(image, xs, top, bottom, left, right, items, ocr):
    from handwriting_review import _cell_crop, _ink_in_cell, _recheck

    for item in items:
        match = YEAR.search(_text(item["text"]))
        if match:
            return {"text": f"{match[1]}年"}
    original = "".join(item["text"] for item in sorted(items, key=lambda item: item["x"]))
    candidates = []
    crop = _cell_crop(image, xs[left], top, xs[right], bottom)
    if ocr is not None and crop is not None:
        for enhanced in (False, True):
            reading = _recheck([(0, crop)], ocr, enhance=enhanced).get(0)
            if reading:
                candidates.append(reading)
        years = [(match[1], reading["confidence"] or 0) for reading in candidates
                 if (match := YEAR.search(_text(reading["text"])))]
        if years and (len(years) == 2 and years[0][0] == years[1][0] and min(v for _, v in years) >= .85
                      or len(years) == 1 and years[0][1] >= .97):
            return {"text": f"{years[0][0]}年"}
    # Some pages have only the printed 年 at the right of an empty space.
    # Do not borrow a year from another page or from the neighboring time cell.
    if crop is not None and not re.search(r"[0-9]", _text(original)):
        handwritten = crop[:, :round(crop.shape[1] * .53)]
        if handwritten.shape[1] >= 16 and not _ink_in_cell(handwritten):
            return {"text": "年"}
    return {"text": original, "field_review": {"field": "year", "original": original,
            "candidates": candidates, "selected": original,
            "reasons": ["年份未完整读出，请核对原件"], "needs_review": True}}


def _signature(text):
    return SIGNATURE.fullmatch(_text(text))


def _person_name(text):
    return bool(re.fullmatch(r"[\u3400-\u9fff]{2,4}(?:·[\u3400-\u9fff]+)?", text))


def reread_signatures(grid, items, ocr, date_columns=None):
    """Keep detected name fields intact and review their cropped source text."""
    return _reread_signatures(grid[0], items, ocr, grid, date_columns)


def reread_unruled_signatures(image, items, ocr):
    """Read named signature fields whose text boxes need no row boundaries."""
    return _reread_signatures(image, items, ocr)


def _reread_signatures(image, items, ocr, grid=None, date_columns=None):
    from handwriting_review import _recheck, read_line_candidates
    from ocr_refine import confidence

    if grid is not None:
        _, xs, ys, header_rows, _ = grid
    jobs, name_jobs, anchors = [], [], {}
    for index, item in enumerate(items):
        match = _signature(item["text"])
        if not match or (grid is not None and
                         not ys[header_rows] <= item["y"] <= ys[-1] + image.shape[0] * .1):
            continue
        role, original = match.groups()
        a, b, c, d = item["bbox"]
        footer = grid is None or item["y"] >= ys[-1]
        top_limit, bottom_limit = 0, image.shape[0]
        if grid is not None:
            if not footer and (a > xs[-2] or role == "机长"):
                continue
            row = bisect_right(ys, item["y"]) - 1
            top_limit = ys[-1] if footer else ys[row]
            bottom_limit = image.shape[0] if footer else ys[row + 1]
        left = max(0, round(a) - 4)
        width = max(round(c - a), 30)
        right = min(image.shape[1], round(c) + (8 if original else width))
        top, bottom = max(top_limit + 3, round(b) - 4), min(bottom_limit - 3, round(d) + 4)
        if bottom - top < 16 or right - left < 20:
            continue
        anchors[index] = role, original, footer, bool(original and _person_name(original))
        jobs.append((index, image[top:bottom, left:right]))
        # In the confirmed calendar layout, the shift leader's label spans two
        # narrow cells and the recorder's label spans one. Read the name alone
        # as a second candidate; the original whole-field reading stays intact.
        if date_columns and not footer and role in ("班长", "班组长", "记录", "记录人"):
            marker = bisect_right(xs, a + min((c - a) * .20, 22)) - 1
            offset = 2 if role in ("班长", "班组长") else 1
            if 0 <= marker < marker + offset < len(xs) - 1:
                name_left = xs[marker + offset]
                if a + width * .20 < name_left < c - 20:
                    name_jobs.append((index, image[top:bottom, name_left + 2:right]))

    first, second = _recheck(jobs, ocr), _recheck(jobs, ocr, enhance=True)
    name_first = _recheck(name_jobs, ocr)
    name_second = _recheck(name_jobs, ocr, enhance=True)
    name_crops = dict(name_jobs)
    followups = []
    for index, crop in jobs:
        role, original, _, name_present = anchors[index]
        original_confirmed = any(reading and (match := _signature(reading["text"])) and
                                 match.groups() == (role, original) and (reading["confidence"] or 0) >= .94
                                 for reading in (first.get(index), second.get(index)))
        if not name_present or (items[index].get("confidence") or 0) < .94 or not original_confirmed:
            followups.append((index, name_crops.get(index, crop)))
    direct = read_line_candidates(followups, ocr)
    updated, reviews = list(items), []
    for index, (role, original, footer, name_present) in anchors.items():
        item = dict(items[index], keep_together=True)
        if not footer:
            width = item["bbox"][2] - item["bbox"][0]
            item["placement_x"] = item["bbox"][0] + min(width * .20, 22)
        candidates = [reading for reading in (first.get(index), second.get(index)) if reading]
        names = []
        for reading in candidates:
            match = _signature(reading["text"])
            if match and match[1] == role and _person_name(match[2]):
                names.append((match[2], reading["confidence"] or 0))
        for reading in (name_first.get(index), name_second.get(index)):
            if reading and _person_name(_text(reading["text"])):
                name = _text(reading["text"])
                names.append((name, confidence(reading)))
                candidates.append({**reading, "text": f"{role}：{name}"})
        detected_names = {name for name, score in names if score >= .94}
        for reading in direct.get(index, ()):
            if index in name_crops:
                name = _text(reading["text"])
            else:
                match = _signature(reading["text"])
                name = match[2] if match and match[1] == role else ""
            if _person_name(name):
                names.append((name, confidence(reading)))
                candidates.append({**reading, "text": f"{role}：{name}"})
        needed = (not name_present or (item.get("confidence") or 0) < .94 or
                  any(name != original for name, _ in names))
        reasons = []
        if (not name_present and len(detected_names) == 1 and len({name for name, _ in names}) == 1 and
                sum(score >= .94 for _, score in names) >= 2):
            item["text"] = f"{role}：{names[0][0]}"
            needed = False
            reasons.append("两次整段复识一致，已补录姓名")
        elif needed:
            reasons.append("姓名读法不一致，请核对原件" if any(name != original for name, _ in names)
                           else "手写姓名未确认，请核对原件")
        if reasons:
            event = {"field": role, "original": items[index]["text"], "candidates": candidates,
                     "selected": item["text"], "reasons": reasons, "needs_review": needed,
                     "source_bbox_px": item["bbox"]}
            if "field_review" in item:
                event["previous_review"] = item["field_review"]
            item["field_review"] = event
            reviews.append(event)
        updated[index] = item
    return updated, reviews
