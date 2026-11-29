"""选择 PDF 模板，配准照片并导出识别结果。"""
import argparse
import json
import re
from pathlib import Path

from align import run_alignment
from template import build_template
from recognize import recognize
from word_export import export_word


def main():
    parser = argparse.ArgumentParser(description="钻探日志模板解析与双页配准")
    parser.add_argument("--template", default="log", help="模板名称，例如 log 或 log1")
    parser.add_argument("--image", required=True, help="双页日志照片路径")
    parser.add_argument("--output", default=None, help="输出目录")
    parser.add_argument("--rebuild-template", action="store_true", help="重新初始化未锁定的模板")
    args = parser.parse_args()
    if not re.fullmatch(r"log\d*", args.template):
        parser.error("模板名称应为 log 或 log 加数字，例如 log1。")
    root = Path(__file__).resolve().parent
    template_dir = root / "templates" / args.template
    image = Path(args.image)
    out = Path(args.output) if args.output else root / "output" / args.template / image.stem
    if out.resolve().is_relative_to((root / "templates").resolve()):
        parser.error("输出目录不能位于 templates 内。")
    try:
        data = build_template(template_dir, args.rebuild_template)
    except ValueError as error:
        parser.error(str(error))
    result = run_alignment(image, data, template_dir, out)
    (out / "alignment.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    recognized = recognize(result, data, template_dir, out)
    (out / "result.json").write_text(json.dumps(recognized, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(p.get("ocr_status") != "skipped" for p in recognized["pages"]):
        export_word(recognized, result, data, template_dir, out / "result.docx")
    else:
        (out / "result.docx").unlink(missing_ok=True)
    for page in result["pages"]:
        print(f"{page['side']}: {page['status']} " +
              (f"PDF 第 {page['template_page']} 页，线条重合度 {page['line_overlap']:.3f}" if page['status'] == "success" else page["reason"]))
    print(f"结果：{out / 'alignment.json'}")
    for page in recognized["pages"]:
        if page.get("ocr_status") == "skipped":
            print(f"{page['side']} 跳过 OCR：{page['reason']}")
    return int(all(p.get("ocr_status") == "skipped" for p in recognized["pages"]))


if __name__ == "__main__":
    raise SystemExit(main())
