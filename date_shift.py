"""Read the narrow date, shift and clock column of handwritten log tables."""
from collections import defaultdict
import re

import cv2
import numpy as np

from ocr_refine import confidence, normalized, read_line_candidates, variant_agreement


def is_date_shift_header(text):
    text = normalized(text)
    return "班次" in text and ("月日" in text or "日期" in text)


def _strip(table, column):
    image, xs = table["image"], table["columns"]
    left, right = xs[column:column + 2]
    width = right - left
    margin = max(20, round(width))
    # The outer border can bow outside the rectangular table warp. Read a
    # wider strip from the same source transform before following both rules.
    if "source_transform" in table:
        source, transform = table["source_transform"]
        shift = np.float64([[1, 0, margin - left], [0, 1, 0], [0, 0, 1]])
        wider = cv2.warpPerspective(source, shift @ transform, (width + 2 * margin, image.shape[0]),
                                    borderValue=(255, 255, 255))
    else:
        start, stop = max(0, left - margin), min(image.shape[1], right + margin)
        wider = cv2.copyMakeBorder(image[:, start:stop], 0, 0, start - left + margin,
                                   right + margin - stop, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    gray = cv2.cvtColor(wider, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 7)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
    h = wider.shape[0]
    positions = np.arange(0, h, 40)
    traces = []
    for guess in (margin, margin + width):
        radius = max(8, round(width * .33))
        candidates = np.arange(guess - radius, guess + radius + 1)
        measured = []
        for y in positions:
            profile = np.mean(vertical[max(0, y - 36):min(h, y + 37)], axis=0) / 255
            score = profile[candidates] - .07 * abs(candidates - guess) / radius
            measured.append(int(candidates[np.argmax(score)]) if max(profile[candidates]) >= .22 else guess)
        traces.append(np.interp(np.arange(h), positions, measured))
    left_trace, right_trace = traces
    if np.median(right_trace - left_trace) < width * .60:
        left_trace = np.full(h, margin)
        right_trace = np.full(h, margin + width)
    target_width = max(30, width * 2)
    xmap = (left_trace[:, None] + 1 + np.linspace(0, 1, target_width)[None, :]
            * (right_trace - left_trace - 2)[:, None]).astype(np.float32)
    ymap = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], xmap.shape).copy()
    return cv2.remap(wider, xmap, ymap, cv2.INTER_CUBIC)


def _stroke_images(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), .65)
    dark = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, np.ones((17, 17), np.uint8))
    light = np.clip((gray.astype(float) - np.percentile(gray, 90)) * 3 + 235, 0, 255).astype(np.uint8)
    white = 255 - np.clip((dark.astype(float) - 3) * 7, 0, 255).astype(np.uint8)
    return gray, dark, [light, white, cv2.createCLAHE(3, (2, 2)).apply(gray)]


def _date_parts(crop):
    """Use the painted diagonal separator to isolate the two written numbers."""
    gray, dark, variants = _stroke_images(crop)
    h, width = gray.shape
    lines = cv2.HoughLinesP(cv2.Canny(gray, 20, 60), 1, np.pi / 180, 9,
                            minLineLength=max(13, round(width * .26)), maxLineGap=8)
    diagonals = []
    for a, b, c, d in () if lines is None else lines[:, 0]:
        dx, dy = int(c - a), int(d - b)
        if dx * dy < 0 and .40 < abs(dy / dx) < 2.5 and min(b, d) <= width * .34 and max(b, d) >= width * .40:
            diagonals.append((float(np.hypot(dx, dy)), (a, b, c, d)))
    if not diagonals:
        return None
    _, (a, b, c, d) = max(diagonals, key=lambda diagonal: diagonal[0])
    yy, xx = np.indices(gray.shape)
    separator = a + (yy - b) * (c - a) / (d - b)
    masks = [(xx < separator - 3) & (yy < width * .48) & (xx > 3),
             (xx > separator + 3) & (yy > width * .13) & (yy < width * .76) & (xx < width - 3)]
    parts = []
    for mask in masks:
        ys, xs = np.nonzero((dark >= 8) & mask)
        if not len(xs):
            parts.append([])
            continue
        bounds = (slice(max(0, ys.min() - 2), min(h, ys.max() + 3)),
                  slice(max(0, xs.min() - 3), min(width, xs.max() + 4)))
        crops = []
        for variant in variants:
            isolated = variant.copy()
            isolated[~mask] = 255
            crops.append(cv2.cvtColor(isolated[bounds], cv2.COLOR_GRAY2BGR))
        parts.append(crops)
    return parts


def _select(readings, valid, *, threshold=.85, minimum=.60):
    groups = defaultdict(list)
    for reading in readings:
        text = normalized(reading["text"])
        if valid(text) and confidence(reading) >= minimum:
            groups[text].append(reading)
    ranked = sorted(groups.items(), key=lambda group: sum(confidence(v) for v in group[1]), reverse=True)
    if not ranked:
        return "", False
    text, support = ranked[0]
    if len(support) < 2 or max(confidence(v) for v in support) < threshold:
        return "", False
    if len(ranked) > 1 and sum(confidence(v) for v in ranked[1][1]) >= sum(
            confidence(v) for v in support) * .8:
        return "", False
    confirmed = (variant_agreement(support) is not None and
                 not any(confidence(v) >= .85 for _, alternatives in ranked[1:] for v in alternatives))
    return text, confirmed


def _clock(text):
    return bool(re.fullmatch(r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]", text))


def _number(text):
    return bool(re.fullmatch(r"[0-9]{1,2}", text) and 1 <= int(text) <= 31)


def _date(text):
    return bool(re.fullmatch(r"(?:[1-9]|[12][0-9]|3[01])/(?:[1-9]|[12][0-9]|3[01])", text)
                and min(map(int, text.split("/"))) <= 12)


def _shift_label(text):
    return bool(re.fullmatch(r"[合白夜中早晚甲乙丙丁一二三0-9]{1,2}班", text))


def _compact_clock(readings):
    """Only restore punctuation after the actual hour/minute digits are read."""
    groups = defaultdict(list)
    for reading in readings:
        text = normalized(reading["text"])
        if re.fullmatch(r"[0-9]{3,4}", text) and confidence(reading) >= .72:
            time = text[:-2] + ":" + text[-2:]
            if _clock(time):
                groups[time].append(reading)
    ranked = sorted(groups.items(), key=lambda group: sum(confidence(v) for v in group[1]), reverse=True)
    if not ranked:
        return ""
    time, support = ranked[0]
    if len(support) >= 2 and max(confidence(v) for v in support) >= .83:
        if len(ranked) > 1 and sum(confidence(v) for v in ranked[1][1]) >= sum(
                confidence(v) for v in support) * .85:
            return ""
        return time
    return ""


def _read_shift_bands(strip, dark, cuts, entries, ocr):
    """Read separated ink bands when the slash detector misses a shift."""
    width = strip.shape[1]
    jobs, positions = [], {}
    for top, bottom in zip(cuts, cuts[1:]):
        active = np.flatnonzero(np.sum(dark[top+5:bottom-5,3:-3] >= 12, axis=1) > width*.12)
        groups = [g for g in np.split(active, np.flatnonzero(np.diff(active)>4)+1) if len(g)>4]
        for group in groups:
            a, b = top+5+int(group[0]), top+6+int(group[-1])
            if b-a > width*.72 or a-top < width*.34:
                continue
            key = len(positions)
            positions[key] = (a,b)
            crop = strip[max(top+4,a-4):min(bottom-4,b+5),2:-2]
            _, _, variants = _stroke_images(crop)
            jobs.extend(((key,i),cv2.cvtColor(v,cv2.COLOR_GRAY2BGR))
                        for i,v in enumerate(variants[:2]))
            jobs.append(((key,2),crop))
    readings = read_line_candidates(jobs,ocr)
    for key,(a,b) in positions.items():
        candidates = [r for i in range(3) for r in readings.get((key,i),[])]
        value, verified = _select(candidates, lambda text: _clock(text) or _shift_label(text),
                                  threshold=.76, minimum=.5)
        if not value:
            continue
        overlapping = [item for item in entries if a-4 <= item["y"] <= b+4]
        if any(_clock(normalized(item["text"])) or _shift_label(normalized(item["text"]))
               for item in overlapping):
            continue
        original = " ".join(item["text"] for item in overlapping)
        entries = [item for item in entries if item not in overlapping]
        review = dict(field="班次时间" if _clock(value) else "班次", original=original, selected=value,
                      candidates=candidates, reasons=["按窄栏笔迹分行复识"], needs_review=not verified)
        entries.append(dict(text=value, confidence=None, x=2, y=(a+b)/2, height=b-a,
                            bbox=[2,a,width//2-2,b], field_review=review))
    return entries


def review_date_shift(table, column, entries, ocr):
    from direct_recognize import PageOCR

    if not isinstance(ocr, PageOCR):
        return entries
    left, right = table["columns"][column:column + 2]
    if right - left < 18:
        return entries
    strip = _strip(table, column)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    body = table["body_top"]
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 7)
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, round(width * .65)), np.uint8))
    edge_rows = np.flatnonzero(np.count_nonzero(horizontal, axis=1) > width * .65)
    rules = [int(np.median(group)) for group in np.split(edge_rows, np.flatnonzero(np.diff(edge_rows) > 5) + 1)
             if group.size]
    first = min((y for y in rules if abs(y - body) < width * .30), key=lambda y: abs(y - body), default=body)
    cuts = [first, *[y for y in rules if first + width * 2 < y < height - width * .4], height]
    _, dark, _ = _stroke_images(strip)
    ink = cv2.morphologyEx((dark >= 8).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink[:, :4] = ink[:, -4:] = 0
    ink[horizontal > 0] = 0
    active = np.flatnonzero((ink.sum(axis=1) >= width * .15) & (np.arange(height) > first + 3))
    bands = [(int(g[0]), int(g[-1])) for g in np.split(active, np.flatnonzero(np.diff(active) > 5) + 1)
             if g.size and 6 <= g[-1] - g[0] <= width * .90]
    dense = np.flatnonzero((ink.sum(axis=1) >= width * .20) & (np.arange(height) > first + 3))
    dense_bands = [(int(g[0]), int(g[-1])) for g in np.split(dense, np.flatnonzero(np.diff(dense) > 5) + 1)
                   if g.size and 8 <= g[-1] - g[0] <= width * .75]
    jobs = []
    sources = {}

    def add(key, crops, top, bottom):
        sources[key] = (top, bottom)
        jobs.extend(((key, index), crop) for index, crop in enumerate(crops) if crop.size)

    for index, (top, bottom) in enumerate(zip(cuts, cuts[1:])):
        parts = _date_parts(strip[top + 4:min(bottom, top + round(width * .85) + 4)])
        if parts is None:
            continue
        for part, crops in enumerate(parts):
            add((index, "date", part), crops, top + 4, top + round(width * .62))
        add((index, "date_whole", 0),
            [strip[top + 3:top + round(width * .69)], strip[top + 1:top + round(width * .76)]],
            top + 3, top + round(width * .69))
        clock_bands = [(a, b) for a, b in bands if top + width * .93 <= a < bottom - 5]
        shift_end = min((a - 3 for a, _ in clock_bands if a < top + width * 2), default=top + round(width * 1.28))
        shift_top = top + round(width * .65)
        original_shift_top, original_shift_end = shift_top, shift_end
        possible = [(a, b) for a, b in dense_bands if a >= shift_top - 6 and b < shift_end]
        if possible:
            a, b = possible[-1]
            shift_top, shift_end = max(shift_top, a - 4), min(shift_end, b + 5)
        if shift_end - shift_top >= 12:
            crop = strip[shift_top:shift_end]
            _, _, variants = _stroke_images(crop)
            clean = cv2.cvtColor(variants[1], cv2.COLOR_GRAY2BGR)
            crops = [crop[:, 2:-2], clean[:, 2:-2]]
            alternative = strip[original_shift_top:original_shift_end]
            _, _, more = _stroke_images(alternative)
            crops.extend([alternative[:, 2:-2], cv2.cvtColor(more[1][:, 2:-2], cv2.COLOR_GRAY2BGR)])
            alternate_top = top + round(width * .70)
            alternate_end = min(original_shift_end, top + round(width * 1.26))
            if alternate_end - alternate_top > 12:
                alternative = strip[alternate_top:alternate_end]
                _, _, more = _stroke_images(alternative)
                crops.append(cv2.cvtColor(more[1][:, 2:-2], cv2.COLOR_GRAY2BGR))
            add((index, "shift", 0), crops, shift_top, shift_end)
            add((index, "shift_left", 0), [clean[:, 2:width // 2 + 2]], shift_top, shift_end)
            add((index, "shift_right", 0), [clean[:, width // 2:-2]], shift_top, shift_end)
        for a, b in clock_bands:
            start, stop = max(top, a - 6), min(bottom, b + 6)
            crop = strip[start:stop]
            _, _, variants = _stroke_images(crop)
            crops = [crop[:, 2:-2], *[cv2.cvtColor(v[:, 2:-2], cv2.COLOR_GRAY2BGR) for v in variants[:2]]]
            crops.append(strip[max(top, a - 2):min(bottom, b + 5), 2:-2])
            add((index, "clock", a), crops, start, stop)
    if not jobs:
        return entries
    readings = defaultdict(list)
    for (key, variant), candidates in read_line_candidates(jobs, ocr).items():
        readings[key].extend({**candidate, "crop_variant": variant} for candidate in candidates)
    result = list(entries)
    for index, (top, bottom) in enumerate(zip(cuts, cuts[1:])):
        day_key, month_key = (index, "date", 0), (index, "date", 1)
        if day_key not in sources:
            continue
        day, day_confirmed = _select(readings[day_key], _number)
        month, month_confirmed = _select(readings[month_key], _number)
        whole_key = (index, "date_whole", 0)
        whole, whole_confirmed = _select(readings[whole_key], _date, threshold=.90, minimum=.78)
        if whole:
            whole_day, whole_month = whole.split("/")
            if (not day or day == whole_day) and (not month or month == whole_month):
                day, month = whole_day, whole_month
                day_confirmed = day_confirmed or whole_confirmed
                month_confirmed = month_confirmed or whole_confirmed
        if day and month and min(int(day), int(month)) > 12:
            month = ""
        clock_values = []
        for key in sources:
            if key[:2] != (index, "clock"):
                continue
            value, verified = _select(readings[key], _clock, threshold=.84, minimum=.70)
            if value:
                clock_values.append((key, value, verified))
            elif sources[key][0] > top + (bottom - top) * .65:
                # End times may be written with faint punctuation. Preserve
                # a candidate with its review mark when all digits are seen.
                time = _compact_clock(readings[key])
                if time:
                    clock_values.append((key, time, False))
                else:
                    if any(re.fullmatch(r"[0-9A-Za-z/.:]{2,6}", normalized(v["text"])) and
                           any(c.isdigit() for c in v["text"]) and confidence(v) >= .84
                           for v in readings[key]):
                        clock_values.append((key, "时间待核对", False))
        if not (day or month or clock_values):
            continue
        replaced = [item for item in result if top <= item["y"] < bottom]
        original = " ".join(item["text"] for item in replaced)
        result = [item for item in result if item not in replaced]

        def place(value, bounds, candidates, verified, field):
            a, b = bounds
            review = {"field": field, "original": original, "selected": value, "candidates": candidates,
                      "reasons": ["沿实际列线校正后按日期、班次和时间分段复识"], "needs_review": not verified}
            result.append({"text": value, "confidence": None, "x": left + 2, "y": (a + b) / 2,
                           "height": b - a, "bbox": [left + 2, a, right - 2, b], "field_review": review})

        if not (day and month):
            previous_dates = [normalized(item["text"]) for item in replaced
                              if _date(normalized(item["text"]))]
            if len(set(previous_dates)) == 1:
                old_day, old_month = previous_dates[0].split("/")
                if (not day or day == old_day) and (not month or month == old_month):
                    day, month = old_day, old_month
        if day or month:
            place(f"{day or '待核对'}/{month or '待核对'}", sources[day_key],
                  readings[day_key] + readings[month_key] + readings[whole_key],
                  day_confirmed and month_confirmed, "月日")
        else:
            place("日期待核对", sources[day_key], readings[day_key] + readings[month_key] + readings[whole_key],
                  False, "月日")
        shift_key = (index, "shift", 0)
        if shift_key in sources:
            left_readings = readings[(index, "shift_left", 0)]
            right_readings = readings[(index, "shift_right", 0)]
            shift, shift_confirmed = _select(readings[shift_key], _shift_label, threshold=.60, minimum=.45)
            if not shift:
                # A loose written 班 may be broken into two boxes. Use the
                # separate glyphs as corroboration, retaining the review mark.
                for reading in sorted(readings[shift_key], key=lambda v: -confidence(v)):
                    text = normalized(reading["text"])
                    if (_shift_label(text) and confidence(reading) >= .55 and
                            any(normalized(v["text"]) == text[:-1] and confidence(v) >= .80 for v in left_readings) and
                            any("班" in normalized(v["text"]) and confidence(v) >= .30 for v in right_readings)):
                        shift = text
                        break
                if not shift:
                    previous_shifts = {normalized(item["text"]) for item in replaced
                                       if _shift_label(normalized(item["text"]))}
                    if len(previous_shifts) == 1:
                        shift = next(iter(previous_shifts))
            if shift:
                place(shift, sources[shift_key], readings[shift_key] + left_readings + right_readings,
                      shift_confirmed, "班次")
            elif any(normalized(v["text"]) in "合白夜中早晚甲乙丙丁" and confidence(v) >= .80
                     for v in left_readings):
                place("班次待核对", sources[shift_key], readings[shift_key] + left_readings + right_readings,
                      False, "班次")
        for key, value, verified in clock_values:
            place(value, sources[key], readings[key], verified, "班次时间")
        # Preserve valid original entries that are outside recovered crops,
        # including pages where a handwritten divider is not detected.
        for old in replaced:
            text = normalized(old["text"])
            field = "班次时间" if _clock(text) else "月日" if _date(text) else "班次" if _shift_label(text) else None
            if field and not any(
                    item.get("field_review", {}).get("field") == field
                    and abs(item["y"] - old["y"]) < width for item in result):
                result.append(old)
    if len(cuts)>2:
        result = _read_shift_bands(strip,dark,cuts,result,ocr)
    return sorted(result, key=lambda item: item["y"])
