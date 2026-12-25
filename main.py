"""钻探日志照片/PDF 识别及 Word、JSON、Excel 导出。"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Paddle 的 C++ 推理引擎无法从含中文的路径加载模型（本机用户目录为中文），
# 因此把 paddlex 模型缓存固定到项目内的 ASCII 目录，必须在导入 paddleocr 之前设置。
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex_cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def main():
    parser = argparse.ArgumentParser(description="钻探日志照片/PDF 识别与导出")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="图片路径，传入 PDF 时自动按 PDF 处理")
    source.add_argument("--pdf", help="待识别 PDF 路径，支持多页单页扫描或双页照片")
    parser.add_argument("--output", help="指定输出目录，默认使用 output/无模板测试/输入文件名")
    # 兼容旧命令，所有输入均直接识别。
    parser.add_argument("--no-template", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    input_path = Path(args.pdf or args.image)
    if not input_path.is_file():
        parser.error(f"输入文件不存在：{input_path}")
    out = Path(args.output) if args.output else ROOT / "output" / "无模板测试" / input_path.stem
    excel_path = out / "result.xlsx"
    if excel_path.exists():
        try:
            with excel_path.open("r+b"):
                pass
        except PermissionError:
            parser.error(f"无法更新 Excel，请先关闭该文件或更换 --output 目录：{excel_path.resolve()}")

    from direct_recognize import recognize_image, recognize_pdf

    if args.pdf or input_path.suffix.lower() == ".pdf":
        recognize_pdf(input_path, out)
    else:
        recognize_image(input_path, out)
    for name in ("result.json", "fields.json", "result.xlsx", "result.docx", "images/ocr_boxes.png", "ocr_review.json"):
        if (out / name).exists():
            print(f"结果：{(out / name).resolve()}", flush=True)


if __name__ == "__main__":
    main()
