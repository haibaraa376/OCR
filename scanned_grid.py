"""Recover editable cells from a ruled table in a photo or rendered PDF."""
from bisect import bisect_right
from collections import defaultdict

import cv2
import numpy as np

from table_excel import _clusters


def _line_masks(gray):
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 35, 7)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(16, width // 22)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(16, height // 45), 1), np.uint8))
    return horizontal, vertical


def _deskew(image, gray):
    height, width = gray.shape
    scale = min(1., 600 / width)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    slopes = []
    for mask, swap in zip(_line_masks(small), (False, True)):
        lines = cv2.HoughLinesP(mask, 1, np.pi / 1000, 45, minLineLength=60, maxLineGap=16)
        slope = 0.
        if lines is not None:
            dx, dy = np.diff(lines[:, 0].reshape(-1, 2, 2), axis=1)[:, 0].T
            run, rise = (dy, dx) if swap else (dx, dy)
            valid = np.abs(rise) < .055 * np.abs(run)
            if valid.sum() >= 4:
                slope = float(np.median(rise[valid] / run[valid]))
        slopes.append(slope)
    sy, sx = slopes
    matrix = np.float32([[1, -sx, sx * height / 2], [-sy, 1, sy * width / 2]])
    return cv2.warpAffine(image, matrix, (width, height), borderValue=(255, 255, 255))


def _regular_rows(candidates, height):
    """Find a run of ruled rows, bridging up to two faint lines in the run."""
    deltas = np.diff(candidates)
    ordinary = deltas[(deltas >= height * .012) & (deltas <= height * .055)]
    if len(ordinary) < 6:
        return []
    pitch = float(np.median(ordinary))
    best = []
    for index, start in enumerate(candidates):
        run = [start]
        for y in candidates[index + 1:]:
            gap = y - run[-1]
            steps = round(gap / pitch)
            if steps > 3:
                break
            if steps and abs(gap - steps * pitch) <= pitch * .22:
                prev = run[-1]
                run.extend(round(prev + gap * step / steps) for step in range(1, steps + 1))
        if len(run) > len(best):
            best = run
    return best if len(best) >= 8 else []


def _axes(horizontal, vertical):
    height, width = horizontal.shape
    coverage = np.count_nonzero(horizontal, axis=1)
    candidates = _clusters(np.flatnonzero(coverage > width * .18))
    body = _regular_rows(candidates, height)
    if not body:
        return None
    pitch = float(np.median(np.diff(body)))
    above = [y for y in candidates if pitch * .35 < body[0] - y < pitch * 6]
    if not above:
        return None
    top = above[0]
    spans = []
    for y in [*above, *body]:
        ink = np.flatnonzero(np.any(horizontal[max(0, y - 6):y + 7], axis=0))
        if len(ink) > width * .18:
            spans.append((int(ink[0]), int(ink[-1])))
    if len(spans) < 6:
        return None
    left = round(float(np.median([a for a, _ in spans])))
    # Some forms have a tall notes column with no horizontal lines between its edges.
    right = round(float(np.median(sorted(b for _, b in spans)[-4:])))
    if right - left < width * .35:
        return None
    profile = np.count_nonzero(vertical[body[0]:body[-1]], axis=0)
    columns = _clusters(np.flatnonzero(profile > (body[-1] - body[0]) * .12))
    for border in ("left", "right"):
        edge = left if border == "left" else right
        nearby = [x for x in columns if abs(x - edge) <= 18]
        if nearby:
            edge = min(nearby, key=lambda x: abs(x - edge))
        if border == "left":
            left = edge
        else:
            right = edge
    xs = [left, *[x for x in columns if left + 20 < x < right - 20], right]
    if len(xs) < 5:
        return None
    header = _clusters(np.flatnonzero(coverage > (right - left) * .12))
    ys = [top, *[y for y in header if top + 15 < y < body[0] - 15], *body]
    return xs, ys, ys.index(body[0])


def _grid_cells(horizontal, vertical, xs, ys, header_rows):
    """Merge adjacent bands where the corresponding divider is absent."""
    table = []
    active = {}
    body_dividers = [
        sum(_horizontal_wall(horizontal, y, a, b) for y in ys[header_rows + 1:-1])
        >= .76 * (len(ys) - header_rows - 2)
        for a, b in zip(xs, xs[1:])
    ]
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        borders = [0]
        for col, x in enumerate(xs[1:-1], 1):
            strip = vertical[top + 4:bottom - 4, x - 11:x + 12]
            if row >= header_rows or (strip.size and np.mean(np.any(strip, axis=1)) >= .35):
                borders.append(col)
        borders.append(len(xs) - 1)
        next_active = {}
        for c0, c1 in zip(borders, borders[1:]):
            key = (c0, c1)
            wall = _horizontal_wall(horizontal, top, xs[c0], xs[c1])
            if row > header_rows and all(body_dividers[c0:c1]):
                wall = True
            if key in active and not wall:
                cell = active[key]
                cell[2] = row + 1
            else:
                cell = [row, c0, row + 1, c1]
                table.append(cell)
            next_active[key] = cell
        active = next_active
    return table


def _horizontal_wall(mask, y, left, right):
    strip = mask[max(0, y - 8):y + 9, left + 6:right - 6]
    return bool(strip.size and np.mean(np.any(strip, axis=0)) >= .58)


def _axis_candidates(mask, horizontal, minimum_support):
    support = np.count_nonzero(mask, axis=1 if horizontal else 0)
    return _clusters(np.flatnonzero(support >= minimum_support))


def _wall_support(mask, fixed, start, end, horizontal, radius=5):
    """Measure a divider within one cell band, including short and narrow cells."""
    if end <= start:
        return 0.
    if not horizontal:
        mask = mask.T
    margin = min(5, max(1, (end - start) // 6))
    strip = mask[max(0, fixed - radius):fixed + radius + 1, start + margin:end - margin]
    return float(np.mean(np.any(strip, axis=0))) if strip.size else 0.


def _general_cells(horizontal, vertical, xs, ys):
    """Recover rectangular merges from local walls without requiring a prescribed header."""
    cells, active = [], {}
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        borders = [0, *[col for col, x in enumerate(xs[1:-1], 1)
                        if _wall_support(vertical, x, top, bottom, False,
                                         min(8, max(2, min(x-xs[col-1], xs[col+1]-x)//3))) >= .48], len(xs) - 1]
        next_active = {}
        for c0, c1 in zip(borders, borders[1:]):
            key = (c0, c1)
            if key in active and _wall_support(horizontal, top, xs[c0], xs[c1], True,
                                               min(8, max(2, min(top-ys[row-1], bottom-top)//3))) < .42:
                cell = active[key]
                cell[2] = row + 1
            else:
                cell = [row, c0, row + 1, c1]
                cells.append(cell)
            next_active[key] = cell
        active = next_active
    return cells


def _general_grid(horizontal, vertical):
    """Find a connected, locally supported grid even with irregular or headerless rows."""
    height, width = horizontal.shape
    connected = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    for left, top, w, h, _ in sorted(stats[1:], key=lambda s: s[2] * s[3], reverse=True):
        if w < max(65, width * .15) or h < max(45, height * .045):
            continue
        hm = horizontal[top:top+h, left:left+w]
        vm = vertical[top:top+h, left:left+w]
        xs = [left + x for x in _axis_candidates(vm, False, max(15, h * .085))]
        ys = [top + y for y in _axis_candidates(hm, True, max(18, w * .085))]
        # Closely adjacent peaks from thick rules are not independent axes.
        xs = [x for i, x in enumerate(xs) if not i or x - xs[i-1] > 5]
        ys = [y for i, y in enumerate(ys) if not i or y - ys[i-1] > 5]
        if len(xs) < 3 or len(ys) < 3 or (len(xs)-1) * (len(ys)-1) > 5000:
            continue
        if xs[-1] - xs[0] < .65 * w or ys[-1] - ys[0] < .65 * h:
            continue
        intersections = 0
        for y in ys:
            for x in xs:
                window = (slice(max(0, y - 5), y + 6), slice(max(0, x - 5), x + 6))
                if horizontal[window].any() and vertical[window].any():
                    intersections += 1
        if intersections < max(6, len(xs) * len(ys) * .32):
            continue
        cells = _general_cells(horizontal, vertical, xs, ys)
        if len(cells) < max(4, (len(xs)-1) * .55 * (len(ys)-1)):
            continue
        return xs, ys, 0, cells
    return None


def detect_local_grid(image):
    """Locate a sparse ruled form by its own perimeter, even on a mostly blank page."""
    height, width = image.shape[:2]
    horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    columns = _axis_candidates(vertical, False, max(30, height * .12))
    rows = _axis_candidates(horizontal, True, max(30, width * .10))
    if not 3 <= len(columns) <= 40 or not 3 <= len(rows) <= 80:
        return None
    # Require a connected perimeter. Page edges and scan streaks commonly
    # have only one orientation and fail the intersection checks.
    candidates = []
    for i, left in enumerate(columns):
        for end in columns[i+2:]:
            if end-left < width*.18:
                continue
            ys = [y for y in rows if _wall_support(horizontal,y,left,end,True,8) >= .78
                  and all(horizontal[y-8:y+9,x-12:x+13].any() for x in (left,end))
                  and all(_wall_support(vertical,x,y-24,y+24,False,8) > .24 for x in (left,end))]
            if len(ys)<3 or ys[-1]-ys[0]<height*.12:
                continue
            if any(_wall_support(vertical,x,ys[0],ys[-1],False,8)<.65 for x in (left,end)):
                continue
            xs = [x for x in columns if left<=x<=end and
                  sum(_wall_support(vertical,x,y-24,y+24,False,8)>.3 for y in ys)>=2 and
                  _wall_support(vertical,x,ys[0],ys[-1],False,8)>.35]
            if len(xs)<3 or xs[0]!=left or xs[-1]!=end:
                continue
            cells = _general_cells(horizontal,vertical,xs,ys)
            if len(cells)<len(xs):
                continue
            candidates.append(((end-left)*(ys[-1]-ys[0]), xs,ys,cells))
    if not candidates:
        return None
    _, xs, ys, cells = max(candidates,key=lambda item:item[0])
    return image, xs, ys, 1, cells


def recognize_local_grid(grid, ocr):
    """Keep outside text and read each bounded cell separately to prevent cross-column joins."""
    from direct_recognize import _ocr_items, text_rows
    from ocr_refine import recognize_region

    image, xs, ys, _, bounds = grid
    outside = [item for item in recognize_region(image, ocr)
               if item["y"] < ys[0] or item["y"] > ys[-1] or
               not xs[0] <= (item["bbox"][0]+item["bbox"][2])/2 <= xs[-1]]
    items = list(outside)
    rows = text_rows([item for item in outside if item["y"] < ys[0]])
    for row in range(len(ys)-1):
        line = []
        for r0, c0, r1, c1 in sorted(bounds):
            if r0 != row:
                continue
            x, y = xs[c0]+4, ys[r0]+4
            crop = image[y:ys[r1]-4, x:xs[c1]-4]
            boxes = recognize_region(crop, ocr)
            if not boxes and crop.shape[0] > crop.shape[1]*3:
                # A single character in a tall column can be missed by the detector.
                padded = cv2.copyMakeBorder(crop,0,0,24,24,cv2.BORDER_CONSTANT,value=(255,255,255))
                boxes = _ocr_items(ocr.predict(padded))
                for item in boxes:
                    item["x"] -= 24
                    item["bbox"][0] -= 24
                    item["bbox"][2] -= 24
            for item in boxes:
                item["x"] += x
                item["y"] += y
                item["bbox"] = [v+offset for v,offset in zip(item["bbox"],(x,y,x,y))]
                item["placement_x"] = (xs[c0]+xs[c1])/2
            items.extend(boxes)
            if boxes:
                line.append("\n".join(_group_lines(boxes)))
        if line:
            rows.append(line)
    rows.extend(text_rows([item for item in outside if item["y"] >= ys[0]]))
    return items, rows


def _banded_grid(image):
    """Measure a form whose regular row rules may cover just one of its columns."""
    height, width = image.shape[:2]
    horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    axes = _axis_candidates(vertical, False, height * .22)
    if len(axes) < 3:
        return None
    # Require two real junctions per rule. This rejects the scan boundary and
    # paper edges outside the form, even when they are longer than the grid.
    rules = {}
    for y in _axis_candidates(horizontal, True, max(20, width*.035)):
        joints = [x for x in axes if horizontal[y-9:y+10, max(0,x-10):x+11].any()
                  and _wall_support(vertical,x,y-24,y+24,False,8)>.25]
        if len(joints) >= 2 and _wall_support(horizontal,y,joints[0],joints[-1],True,9)>.6:
            rules[y] = joints
    pitch_candidates = np.diff(list(rules))
    pitch_candidates = pitch_candidates[(pitch_candidates>=height*.012) & (pitch_candidates<=height*.055)]
    if len(pitch_candidates)<6:
        return None
    pitch = float(np.median(pitch_candidates))
    # The two outer rules must bound the same columns. Short separators within
    # the header are retained as local walls, even if they only span two cells.
    frames = [y for y, joints in rules.items() if joints[-1]-joints[0] > width*.35]
    if len(frames)<2:
        return None
    top, bottom = frames[0], frames[-1]
    left, right = rules[top][0], rules[top][-1]
    if abs(rules[bottom][0]-left)>pitch or abs(rules[bottom][-1]-right)>pitch:
        return None
    xs = [x for x in axes if left<=x<=right and _wall_support(vertical,x,top,bottom,False,8)>.5]
    if len(xs)<3 or xs[0]!=left or xs[-1]!=right:
        return None
    # Avoid extrapolating the body pitch backwards through a multi-tier heading.
    regular = [y for y in rules if top<y<=bottom]
    starts = [a for a,b,c in zip(regular,regular[1:],regular[2:])
              if a in frames and abs(b-a-pitch)<pitch*.10 and abs(c-b-pitch)<pitch*.10]
    if not starts:
        return None
    first = starts[0]
    body = _regular_rows([y for y in regular if y>=first],height)
    if len(body)<6:
        return None
    header = [y for y in rules if top<=y<first-pitch*.25]
    ys = header + [first] + [y for y in body if first+pitch*.45<y<bottom-pitch*.45] + [bottom]
    if len(header)>6 or min(np.diff(ys))<pitch*.25:
        return None
    cells = _grid_cells(horizontal,vertical,xs,ys,len(header))
    return image, xs, ys, len(header), cells


def paired_grids(image):
    """Find two independent ruled forms separated by a gutter, without an OCR text gap."""
    height, width = image.shape[:2]
    if width <= height*1.2:
        return None
    horizontal, vertical = _line_masks(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    axes = _axis_candidates(vertical,False,height*.22)
    gaps = [(b-a,(a+b)//2) for a,b in zip(axes,axes[1:]) if
            b-a>width*.025 and width*.3<(a+b)/2<width*.7]
    for gap, seam in sorted(gaps,reverse=True):
        middle = horizontal[:,seam-gap//4:seam+gap//4]
        crossing = _clusters(np.flatnonzero(np.mean(middle>0,axis=1)>.8))
        if len(crossing)>=3:
            continue
        left = _banded_grid(image[:,:seam])
        right = _banded_grid(image[:,seam:])
        if left is not None and right is not None:
            return left, right
    return None


def table_spans_center(image):
    """Distinguish a wide ruled table from two pages separated by a gutter."""
    height, width = image.shape[:2]
    if width <= height * 1.2:
        return False
    scale = min(1., 1200 / width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    h, w = small.shape[:2]
    horizontal, vertical = _line_masks(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    band = horizontal[:, round(w * .34):round(w * .66)]
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    support = np.count_nonzero(band, axis=1)
    continuous = []
    for y in np.flatnonzero(support > band.shape[1] * .88):
        transitions = np.flatnonzero(np.diff(np.r_[False, band[y] > 0, False]))
        if max(transitions[1::2] - transitions[::2], default=0) > band.shape[1] * .8:
            continuous.append(y)
    rows = _clusters(np.asarray(continuous, dtype=int))
    if len(rows) >= 3 and rows[-1] - rows[0] > h * .12:
        return True
    # A connected grid can cross the center even if its rules are curved.
    general = _general_grid(horizontal, vertical)
    if general is None:
        return False
    xs = general[0]
    return xs[0] < w * .30 and xs[-1] > w * .70 and xs[-1] - xs[0] > w * .55


def detect_scanned_grid(image):
    """Rectify the page if needed and measure the actual grid in pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    horizontal, vertical = _line_masks(gray)
    axes = _axes(horizontal, vertical)
    if axes is None:
        general = _general_grid(horizontal, vertical)
        if general is not None:
            return image, *general
    original = image
    if axes is None:
        image = _deskew(image, gray)
        horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        axes = _axes(horizontal, vertical)
        if axes is None:
            general = _general_grid(horizontal, vertical)
            if general is not None:
                return image, *general
    if axes is None:
        image = _rectify_table(original)
        if image is None:
            return None
        horizontal, vertical = _line_masks(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        axes = _axes(horizontal, vertical)
        if axes is None:
            general = _general_grid(horizontal, vertical)
            if general is not None:
                return image, *general
    if axes is None:
        return None
    xs, ys, header_rows = axes
    cells = _grid_cells(horizontal, vertical, xs, ys, header_rows)
    return image, xs, ys, header_rows, cells


def _rectify_table(image):
    from align import _table_corners

    corners = _table_corners(image)
    if corners is None:
        return None
    width = round(max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])))
    height = round(max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1])))
    if min(width, height) < 40:
        return None
    # Keep room around the table for printed metadata and handwritten signatures.
    x, y = round(width * .08), round(height * .12)
    target = np.float32([[x, y], [x + width - 1, y],
                         [x + width - 1, y + height - 1], [x, y + height - 1]])
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, transform, (width + 2 * x, height + 2 * y),
                               borderValue=(255, 255, 255))


def _group_lines(items):
    from direct_recognize import text_rows

    return [" ".join(row) for row in text_rows(items)]


def _heading_lines(items):
    """Read separated heading blocks independently, including stacked labels."""
    if not items:
        return []
    groups = []
    for item in sorted(items,key=lambda i:i["bbox"][0]):
        if not groups or item["bbox"][0]-groups[-1][0]>max(4,item["height"]*.5):
            groups.append([item["bbox"][2],[]])
        groups[-1][0] = max(groups[-1][0],item["bbox"][2])
        groups[-1][1].append(item)
    lines = []
    for _, group in groups:
        lines.extend(_group_lines(group))
    return lines


def reread_header_cells(grid, items, ocr):
    """Read each printed heading inside its measured borders, including narrow vertical ones."""
    from direct_recognize import _ocr_items
    from ocr_refine import prepare_line

    image, xs, ys, header_rows, bounds = grid
    entries = grid_text_entries(grid, items)
    jobs = []
    for index, (r0,c0,r1,c1) in enumerate(bounds):
        if r0>=header_rows:
            continue
        x, y = xs[c0]+3, ys[r0]+3
        crop = image[y:ys[r1]-3,x:xs[c1]-3]
        if crop.size:
            jobs.append((index,x,y,prepare_line(crop)))
    replaced = set()
    added = []
    for start in range(0,len(jobs),16):
        batch = jobs[start:start+16]
        results = list(ocr.predict([job[3] for job in batch]))
        if len(results)!=len(batch):
            continue
        for (index,x,y,_), prediction in zip(batch,results):
            boxes = _ocr_items([prediction])
            if not boxes:
                continue
            unique = []
            for box in sorted(boxes,key=lambda i: -(i["confidence"] or 0)):
                if any(box["text"]==other["text"] for other in unique):
                    continue
                unique.append(box)
            boxes = unique
            original = entries.get(index, [])
            for item in original:
                item["keep_together"] = True
                item["measured_header"] = True
            _, c0, _, c1 = bounds[index]
            inside = [item for item in original if item["bbox"][0]>=xs[c0]-4 and item["bbox"][2]<=xs[c1]+4]
            if inside and sum(len(i["text"].strip()) for i in boxes)<.75*sum(len(i["text"].strip()) for i in inside):
                continue
            replaced.update(map(id,original))
            for item in boxes:
                item["bbox"] = [(v-14)/2+offset for v,offset in zip(item["bbox"],(x,y,x,y))]
                item["x"] = item["bbox"][0]
                item["y"] = (item["bbox"][1]+item["bbox"][3])/2
                item["height"] /= 2
                item["placement_x"] = (xs[c0]+xs[c1])/2
                item["keep_together"] = True
                item["measured_header"] = True
                added.append(item)
    return [item for item in items if id(item) not in replaced]+added


def split_crossing_items(grid, items, ocr, *, header_only=False):
    """Re-read text boxes spanning multiple actual cells through the cell borders."""
    from direct_recognize import _ocr_items

    image, xs, ys, _, bounds = grid
    by_row = defaultdict(list)
    for r0, c0, r1, c1 in bounds:
        for row in range(r0, r1):
            by_row[row].append((xs[c0], xs[c1]))
    crops, sources = [], []
    for index, item in enumerate(items):
        if item.get("keep_together"):
            continue
        x0, y0, x1, y1 = item["bbox"]
        row = bisect_right(ys, item["y"]) - 1
        if header_only and not 0 <= row < grid[3]:
            continue
        spans = [(left, right) for left, right in by_row[row]
                 if min(x1, right) - max(x0, left) >= 18]
        if len(spans) < 2:
            continue
        for left, right in spans:
            x = max(left + 2, int(x0) - 3)
            y = max(ys[0], int(y0) - 4)
            end = min(right - 2, int(x1) + 4)
            crop = image[y:min(image.shape[0], int(y1) + 5), x:end]
            if not crop.size:
                continue
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            crops.append(crop)
            sources.append((index, x, y))

    recognized = defaultdict(list)
    for start in range(0, len(crops), 24):
        batch = crops[start:start + 24]
        predictions = list(ocr.predict(batch))
        if len(predictions) != len(batch):
            continue
        for prediction, (index, x, y) in zip(predictions, sources[start:start + 24]):
            reading = _ocr_items([prediction])
            if not reading:
                continue
            for item in reading:
                a, b, c, d = item["bbox"]
                item["bbox"] = [x + (a-12)/2, y + (b-12)/2, x + (c-12)/2, y + (d-12)/2]
                item["x"] = item["bbox"][0]
                item["y"] = (item["bbox"][1] + item["bbox"][3])/2
                item["height"] /= 2
                item["split_from_joined_box"] = True
            recognized[index].append(reading)
    updated = []
    for index, item in enumerate(items):
        readings = recognized.get(index, [])
        if len(readings) >= 2:
            updated.extend(entry for reading in readings for entry in reading)
        else:
            updated.append(item)
    return updated


def _write_margins(sheet, items, columns, row, *, heading=False):
    """Keep printed page metadata and signatures outside the table."""
    from openpyxl.styles import Alignment, Font

    if not items:
        return 0
    groups = []
    for item in sorted(items, key=lambda item: item["y"]):
        if groups and abs(groups[-1][0]["y"] - item["y"]) <= max(9, item["height"] * .65):
            groups[-1].append(item)
        else:
            groups.append([item])
    for offset, group in enumerate(groups):
        if heading and len(group)==1:
            item = group[0]
            left, _, right, _ = item["bbox"]
            width = columns[-1]-columns[0]
            center = (right+left)/2
            if abs(center-(columns[-1]+columns[0])/2)<width*.12:
                if len(columns)>2:
                    sheet.merge_cells(start_row=row+offset,start_column=1,
                                      end_row=row+offset,end_column=len(columns)-1)
                cell = sheet.cell(row+offset,1)
                _set_text(cell,item["text"])
                cell.font = Font(name="Microsoft YaHei",size=12,bold=True)
                cell.alignment = Alignment(horizontal="center",vertical="center",wrap_text=True)
                sheet.row_dimensions[row+offset].height = 26
                _add_review_notes(cell,[item["field_review"]] if "field_review" in item else [])
                continue
        starts = defaultdict(list)
        for item in group:
            col = min(len(columns) - 1, max(1, bisect_right(columns, item["x"] + 4)))
            starts[col].append(item)
        groups_by_column = sorted(starts)
        sheet.row_dimensions[row + offset].height = 20
        for col, stop in zip(groups_by_column, groups_by_column[1:] + [len(columns)]):
            if stop > col + 1:
                sheet.merge_cells(start_row=row + offset, start_column=col,
                                  end_row=row + offset, end_column=stop - 1)
            cell = sheet.cell(row + offset, col)
            _set_text(cell, " ".join(_group_lines(starts[col])))
            cell.font = Font(name="Microsoft YaHei", size=9)
            cell.alignment = Alignment(vertical="center", shrink_to_fit=True)
            _add_review_notes(cell, [item["field_review"] for item in starts[col]
                                     if "field_review" in item])
    return len(groups)


def _set_text(cell, text):
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    cell.value = ILLEGAL_CHARACTERS_RE.sub("", text)
    cell.data_type = "s"


def _add_review_notes(cell, reviews):
    from openpyxl.comments import Comment
    from openpyxl.styles import PatternFill

    if not reviews:
        return
    notes = []
    for review in reviews:
        review["excel_cell"] = cell.coordinate
        review["sheet"] = cell.parent.title
        previous = review.get("previous_review")
        while previous:
            previous["excel_cell"] = cell.coordinate
            previous["sheet"] = cell.parent.title
            previous = previous.get("previous_review")
        candidates = [reading["text"] + (f" ({reading['model']})" if reading.get("model") else "")
                      for reading in review["candidates"] if reading]
        reasons = "；".join(review["reasons"])
        notes.append(f"{reasons}\n初次识别：{review['original'] or '（空）'}\n"
                     f"复识候选：{' / '.join(candidates) or '（无）'}")
    cell.comment = Comment("\n\n".join(notes), "OCR")
    if any(review["needs_review"] for review in reviews):
        cell.fill = PatternFill(fill_type="solid", fgColor="FFF2CC")


def grid_text_entries(grid, items):
    """Assign recognized boxes to the same cells for review and for export."""
    _, xs, ys, _, bounds = grid
    locations = {(row, col): index for index, (r0, c0, r1, c1) in enumerate(bounds)
                 for row in range(r0, r1) for col in range(c0, c1)}
    entries = defaultdict(list)
    for item in items:
        if not ys[0] - 4 <= item["y"] <= ys[-1] + 4:
            continue
        x0, _, x1, _ = item["bbox"]
        x = item.get("placement_x", (x0 + x1) / 2)
        if not xs[0] - 12 <= x <= xs[-1] + 12:
            continue
        row = min(len(ys) - 2, max(0, bisect_right(ys, item["y"]) - 1))
        col = min(len(xs) - 2, max(0, bisect_right(xs, x) - 1))
        entries[locations[row, col]].append(item)
    return entries


def append_scanned_grid(workbook, grid, items, title, review_records=()):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    _, xs, ys, header_rows, bounds = grid
    sheet = workbook.create_sheet(title)
    sheet.sheet_view.showGridLines = False
    scale = 950 / (xs[-1] - xs[0])
    for col, (left, right) in enumerate(zip(xs, xs[1:]), 1):
        sheet.column_dimensions[get_column_letter(col)].width = max(2, (scale * (right - left) - 5) / 7)
    top_items = [item for item in items if item["y"] < ys[0] - 4]
    bottom_items = [item for item in items if item["y"] > ys[-1] + 4]
    first = 1 + _write_margins(sheet, top_items, xs, 1, heading=True)
    for row, (top, bottom) in enumerate(zip(ys, ys[1:]), first):
        sheet.row_dimensions[row].height = min(405, max(10, (bottom - top) * scale * .75))
    entries = grid_text_entries(grid, items)
    reviews = {(entry["grid_row"], entry["grid_column"]): entry for entry in review_records}
    thin = Side(style="thin", color="69727B")
    for index, (r0, c0, r1, c1) in enumerate(bounds):
        sheet_row, sheet_col = first + r0, c0 + 1
        cell = sheet.cell(sheet_row, sheet_col)
        cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        if r1 > r0 + 1 or c1 > c0 + 1:
            sheet.merge_cells(start_row=sheet_row, start_column=sheet_col,
                              end_row=first + r1 - 1, end_column=c1)
        boxes = entries.get(index, [])
        if boxes:
            lines = _heading_lines(boxes) if any(box.get("measured_header") for box in boxes) else _group_lines(boxes)
            if r0 >= header_rows and r1 - r0 > 2:
                lines = []
                last_y = ys[r0]
                pitch = float(np.median(np.diff(ys[header_rows:])))
                for chunk in sorted(boxes, key=lambda item: (item["y"], item["x"])):
                    y = chunk["bbox"][1]
                    lines.extend([""] * max(0, round((y - last_y) / pitch) - 1))
                    lines.append(chunk["text"])
                    last_y = max(y, last_y)
            _set_text(cell, "\n".join(lines))
        header = r0 < header_rows
        cell.font = Font(name="Microsoft YaHei", size=9 if header else 8, bold=header)
        cell.alignment = Alignment(horizontal="center" if header or (xs[c1] - xs[c0] < 170) else "left",
                                   vertical="top" if r1 - r0 > 2 and not header else "center", wrap_text=True)
        review = reviews.get((r0, c0))
        notes = [box["field_review"] for box in boxes if "field_review" in box]
        if review:
            notes.append(review)
        _add_review_notes(cell, notes)
    last = first + len(ys) - 1
    footer_rows = _write_margins(sheet, bottom_items, xs, last)
    sheet.freeze_panes = f"A{first + header_rows}"
    sheet.page_setup.orientation = "portrait"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    sheet.print_area = f"A1:{get_column_letter(len(xs) - 1)}{last + footer_rows - 1}"
    return sheet
