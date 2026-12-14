"""钻探日志照片/PDF 配准、识别及 Word、JSON、Excel 导出。"""
import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Paddle 的 C++ 推理引擎无法从含中文的路径加载模型（本机用户目录为中文），
# 因此把 paddlex 模型缓存固定到项目内的 ASCII 目录，必须在导入 paddleocr 之前设置。
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex_cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from align import run_alignment, save_alignment
from template import build_template
from recognize import recognize
from word_export import export_word
from field_export import export_fields
from pdf_input import run_pdf_alignment
from template_excel import export_template_excel


def matches_template(alignment):
    pages = alignment.get("pages", [])
    return bool(pages) and all(p["status"] == "success" and p.get("line_overlap", 0) >= .35 for p in pages)


def _template_location(option):
    if option:
        if re.fullmatch(r"log\d*", option):
            return ROOT / "templates" / option
        path = Path(option)
        if path.suffix.lower() != ".pdf":
            raise ValueError("模板应为 log、log 加数字，或 PDF 文件路径")
        return path
    named = ROOT / "templates" / "log"
    return named if (named / "source.pdf").is_file() else ROOT / "templates" / "log.pdf"


def main():
    parser = argparse.ArgumentParser(description="钻探日志照片/PDF 识别与字段导出")
    parser.add_argument("--template", default=None, help="模板名称（如 log、log1）或 PDF 文件路径")
    parser.add_argument("--no-template", action="store_true", help="直接识别图片或 PDF，不读取模板")
    parser.add_argument("--rebuild-template", action="store_true", help="重新初始化未锁定的命名模板")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="图片路径；误传 PDF 时自动切换到 PDF 流程")
    source.add_argument("--pdf", help="待识别 PDF 路径，支持多页单页扫描或双页照片")
    parser.add_argument("--output", default=None, help="显式指定输出目录；默认按有模板/无模板分类保存")
    args = parser.parse_args()
    # 在模式判定、模板探测和输出分类前统一文件类型，避免将 PDF 交给 OpenCV 读图。
    if args.image and Path(args.image).suffix.lower() == ".pdf":
        args.pdf, args.image = args.image, None
        print("检测到 PDF 文件，自动切换到 PDF 识别流程。", flush=True)
    if args.no_template and (args.template or args.rebuild_template):
        parser.error("--no-template 不能与 --template 或 --rebuild-template 同时使用")
    try:
        template_path = _template_location(args.template)
    except ValueError as error:
        parser.error(str(error))
    named = template_path.suffix.lower() != ".pdf"
    template_dir = template_path if named else template_path.parent
    template_pdf = template_dir / "source.pdf" if named else template_path
    if args.pdf and named and template_dir.name != "log" and not args.no_template:
        parser.error("PDF 模板模式当前支持 log 或 PDF 模板路径；其他扫描 PDF 可使用 --no-template")

    def load_template():
        try:
            if args.rebuild_template:
                return build_template(template_path, rebuild=True)
            return build_template(template_path)
        except ValueError as error:
            parser.error(str(error))
    input_path = Path(args.pdf or args.image)
    if not input_path.is_file():
        parser.error(f"输入文件不存在：{input_path}")
    data, result = None, None
    use_template = not args.no_template and bool(args.template or args.pdf or args.rebuild_template)
    if use_template and not template_pdf.is_file():
        parser.error(f"模板文件不存在：{template_pdf}")
    if args.image and not args.template and not args.no_template and not args.rebuild_template and template_pdf.is_file():
        print("正在校验图片与默认模板的匹配情况……", flush=True)
        data = load_template()
        probe = run_alignment(input_path, data, template_dir, ROOT / "output", persist=False)
        if matches_template(probe):
            use_template, result = True, probe
            print("默认模板匹配成功，使用模板字段坐标识别和导出。", flush=True)
        else:
            print("默认模板匹配未通过，使用无模板识别。", flush=True)
    category = "有模板测试" if use_template else "无模板测试"
    out = Path(args.output) if args.output else ROOT / "output" / category / input_path.stem
    if out.resolve().is_relative_to((ROOT / "templates").resolve()):
        parser.error("输出目录不能位于 templates 内。")
    # Excel 正在打开时先报错，不能让一次失败运行留下新 JSON 和旧 Excel。
    excel_path = out / "result.xlsx"
    if excel_path.exists():
        try:
            with excel_path.open("r+b"):
                pass
        except PermissionError:
            parser.error(f"无法更新 Excel，请先关闭该文件或更换 --output 目录：{excel_path.resolve()}")
    if not use_template:
        from direct_recognize import recognize_image, recognize_pdf

        if args.pdf:
            recognize_pdf(input_path, out)
        else:
            print("图片识别：按原图排版，可编辑表头，仅图形字段使用截图。", flush=True)
            recognize_image(input_path, out)
        for name in ("result.json", "fields.json", "result.xlsx", "result.docx", "images/ocr_boxes.png"):
            if (out / name).exists():
                print(f"结果：{(out / name).resolve()}")
        return
    if not template_pdf.is_file():
        parser.error(f"模板文件不存在：{template_pdf}")
    if data is None:
        data = load_template()
    if result is not None:
        save_alignment(result, template_dir, out)
    else:
        alignment = run_pdf_alignment if args.pdf else run_alignment
        result = alignment(input_path, data, template_dir, out)
    (out / "alignment.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    recognized = recognize(result, data, template_dir, out)
    export_fields(recognized, out)
    (out / "ocr_details.json").write_text(json.dumps(recognized, ensure_ascii=False, indent=2), encoding="utf-8")
    skipped_all = bool(recognized["pages"]) and all(page.get("ocr_status") == "skipped" for page in recognized["pages"])
    if skipped_all:
        (out / "result.docx").unlink(missing_ok=True)
    else:
        export_word(recognized, result, data, template_dir, out / "result.docx")
    if data.get("template_id", "log") == "log" and not skipped_all:
        print("Excel 导出：使用模板字段坐标，可编辑表头，仅图形字段使用截图。", flush=True)
        export_template_excel(recognized, result, data, template_dir, out)
    for page in result["pages"]:
        print(f"{page['side']}: {page['status']} " +
              (f"PDF 第 {page['template_page']} 页，线条重合度 {page['line_overlap']:.3f}" if page['status'] == "success" else page["reason"]))
    for page in recognized["pages"]:
        if page.get("ocr_status") == "skipped":
            print(f"{page['side']} 跳过 OCR：{page['reason']}")
    for name in ("alignment.json", "result.json", "fields.json", "result.xlsx", "result.docx", "ocr_details.json"):
        if (out / name).is_file():
            print(f"结果：{(out / name).resolve()}")
    return int(skipped_all)


if __name__ == "__main__":
    raise SystemExit(main())
