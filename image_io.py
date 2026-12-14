"""兼容 Windows 中文路径的 OpenCV 图像读写。"""
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    path = Path(path)
    if not path.is_file():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path, image):
    path = Path(path)
    success, data = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"无法编码图像：{path}")
    data.tofile(path)
