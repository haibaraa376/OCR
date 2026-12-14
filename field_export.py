"""从原始 OCR 结果导出可直接使用的字段 JSON 和 Excel。"""
import json
from pathlib import Path


def field_data(result):
    """每页只保留原表字段名及内容，不输出识别元数据。"""
    return [{field["name"]: "\n".join(item["text_raw"] for item in field.get("items", []))
             for field in page.get("fields", [])}
            for page in result["pages"] if page.get("fields")]


def _append(sheet, values):
    # OCR 文本即使以 = 开头也应作为文本保存，防止被 Excel 当作公式。
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    row = []
    for value in values:
        if isinstance(value, str):
            value = ILLEGAL_CHARACTERS_RE.sub("", value)
            if len(value) > 32767:
                raise ValueError("字段内容超出 Excel 单元格 32767 字符限制，请查看 JSON 结果")
        row.append(value)
    sheet.append(row)
    for cell, value in zip(sheet[sheet.max_row], row):
        if isinstance(value, str):
            cell.data_type = "s"


def export_excel(data, output_path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    for index, fields in enumerate(data):
        sheet = workbook.active if index == 0 else workbook.create_sheet()
        sheet.title = f"表格{index + 1}"
        _append(sheet, list(fields))
        _append(sheet, list(fields.values()))
        sheet.freeze_panes = "A2"
        for row in sheet:
            for cell in row:
                cell.font = Font(name="Microsoft YaHei", size=10)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for cell in sheet[1]:
            cell.font = Font(name="Microsoft YaHei", size=10, bold=True)
            cell.fill = PatternFill("solid", fgColor="E7EBEF")
        for column, (name, value) in enumerate(fields.items(), 1):
            width = 55 if len(name) >= 7 else 18
            sheet.column_dimensions[get_column_letter(column)].width = width
        sheet.row_dimensions[1].height = 42
        lines = max((len(value.splitlines()) for value in fields.values()), default=1)
        sheet.row_dimensions[2].height = min(409, max(30, lines * 15))
    if not data:
        workbook.active.title = "表格1"
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def export_fields(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = field_data(result)
    content = json.dumps(data, ensure_ascii=False, indent=2)
    for name in ("result.json", "fields.json"):
        (output_dir / name).write_text(content, encoding="utf-8")
    export_excel(data, output_dir / "result.xlsx")


def export_rows(rows, output_dir, sketches=None, items=None, image_size=None):
    """导出纯文字 JSON；有坐标时按图片位置生成 Excel。"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    content = json.dumps(rows, ensure_ascii=False, indent=2)
    for name in ("result.json", "fields.json"):
        (output_dir / name).write_text(content, encoding="utf-8")
    if items is not None and image_size is not None:
        from positioned_excel import export_positioned

        export_positioned(items, image_size, sketches or [], output_dir / "result.xlsx")
        return
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "识别结果"
    for row in rows:
        _append(sheet, row)
    for row in sheet:
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for column in range(1, sheet.max_column + 1):
        sheet.column_dimensions[get_column_letter(column)].width = 25
    if sketches:
        from sketch_export import embed_sketches

        embed_sketches(workbook, sketches)
    workbook.save(output_dir / "result.xlsx")
