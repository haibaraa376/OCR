"""根据 OCR 标题定位草图区域，将原图裁片嵌入 Excel。"""
from pathlib import Path
import re

from image_io import write_image


def extract_sketches(image, items, output_dir):
    height, width = image.shape[:2]
    sketches = []
    for item in items:
        name = re.sub(r"\s+", "", item["text"])
        if "草图" not in name:
            continue
        x0, y0, x1, y1 = item["bbox"]
        # 标题通常比草图窄，左右扩展至草图所在区域，不使用固定模板坐标。
        field_width = max((x1 - x0) * 1.8, width * .35)
        center = (x0 + x1) / 2
        left = max(0, int(center - field_width / 2))
        right = min(width, int(center + field_width / 2))
        top = min(height, int(y1 + max(4, height * .005)))
        bottom = height - int(max(4, height * .02))
        # 本类封面草图位于标题下、签名栏上，保留完整草图及图中文字。
        for other in items:
            a, b, c, d = other["bbox"]
            text = re.sub(r"\s+", "", other["text"])
            if b > top and a < right and c > left and any(
                    marker in text for marker in ("钻探技术人员", "机长", "地质人员", "记录人员", "审核人员")):
                bottom = min(bottom, int(b - max(4, height * .005)))
        if right <= left or bottom <= top:
            continue
        relative_path = f"images/sketch_{len(sketches) + 1:02d}.png"
        path = Path(output_dir) / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_image(path, image[top:bottom, left:right])
        sketches.append({"name": name, "path": path, "bbox": [left, top, right, bottom]})
    return sketches


def embed_sketches(workbook, sketches):
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Font

    for sketch in sketches:
        # 图片作为工作簿媒体嵌入，不依赖外部图片链接。
        title = re.sub(r"[\\/*?:\[\]]", "", sketch["name"])[:31] or "草图"
        sheet = workbook.create_sheet(title)
        sheet["A1"] = sketch["name"]
        sheet["A1"].data_type = "s"
        sheet["A1"].font = Font(name="Microsoft YaHei", size=12, bold=True)
        sheet.row_dimensions[1].height = 26
        picture = Image(str(sketch["path"]))
        scale = min(1., 900 / picture.width, 600 / picture.height)
        picture.width = round(picture.width * scale)
        picture.height = round(picture.height * scale)
        sheet.column_dimensions["A"].width = (picture.width + 20) / 7
        # 单行高度上限 409 磅，图片较高时使用多行承载。
        remaining = picture.height * .75 + 12
        row = 2
        while remaining > 0:
            size = min(409, remaining)
            sheet.row_dimensions[row].height = size
            remaining -= size
            row += 1
        sheet.add_image(picture, "A2")
