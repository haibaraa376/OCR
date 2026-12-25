"""将 PDF 页面渲染为 OCR 输入图像。"""
import cv2
import numpy as np
import pymupdf


def render_page(page):
    pix = page.get_pixmap(dpi=200, alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
