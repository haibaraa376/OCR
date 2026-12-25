"""双页分割与表格外框检测。"""
import cv2
import numpy as np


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
