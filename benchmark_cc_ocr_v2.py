"""Evaluate the existing image-to-Excel pipeline on CC-OCR V2 public labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from statistics import mean
from unicodedata import normalize


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "output" / "cc_ocr_v2"
DATA_REVISION = "f80226d958d748daa0bf805ed6f69c2d41823e80"
CODE_REVISION = "f61d60263f3666ffc3e647b16e16ef40eed104a2"
DATA_URL = f"https://huggingface.co/datasets/Eioss/CC-OCR-V2/resolve/{DATA_REVISION}/"
CODE_URL = f"https://raw.githubusercontent.com/Eioss/CC-OCR-V2/{CODE_REVISION}/"
OFFICIAL_FILES = {
    "classification_taxonomy.csv": "db111ba7c42d050e127b135a002290b488f7ece86e6b18910e7f2d297e7b85fa",
    "src/evaluate_recognition.py": "5d1b7da9147e4b86947ad999ee73b951a40771dc0e236e57bf163b976196f68e",
    "src/evaluate_doc_parsing.py": "ba09c421c9dc412c84d1384a02830a23f5d6bbc246a350dd2420c9f8898a2bc0",
}
GROUPS = ("zh_handwriting", "zh_photo_table", "zh_scan_table")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url, path, expected_hash=None):
    import requests

    if path.is_file() and path.stat().st_size:
        if expected_hash is None or sha256(path) == expected_hash:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if not temporary.stat().st_size:
                raise ValueError(f"Empty download: {url}")
            if expected_hash is not None and sha256(temporary) != expected_hash:
                raise ValueError(f"Official file checksum changed: {url}")
            temporary.replace(path)
            return path
        except (requests.RequestException, OSError) as error:
            if attempt == 2 or getattr(getattr(error, "response", None), "status_code", None) == 404:
                raise
            time.sleep(2)


def prepare_official(cache):
    official = cache / "_official"
    for name, checksum in OFFICIAL_FILES.items():
        download(CODE_URL + name, official / name, checksum)
    return official


def load_metrics(official):
    deps = official / "deps"
    sys.path.insert(0, str(deps))
    sys.path.insert(0, str(official / "src"))
    try:
        import apted
        import nltk
        import rapidfuzz
    except ImportError:
        print("Installing benchmark-only dependencies in the project cache...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(deps),
                        "apted==1.0.3", "nltk==3.9.2", "rapidfuzz==3.14.5"], check=True)
        import importlib
        importlib.invalidate_caches()
    import evaluate_recognition
    import evaluate_doc_parsing
    from rapidfuzz.distance import Levenshtein

    if evaluate_doc_parsing.TEDS is None:
        raise RuntimeError("Official TEDS dependencies failed to load")
    return evaluate_recognition, evaluate_doc_parsing, Levenshtein


def sample_metadata(row):
    source = PurePosixPath(row["L2"])
    group = source.parent.name
    capture = row["A-2 Imaging Method"]
    handwriting = row["A-2 Font and Text Form"]
    if row["A-2 Language"] != "East Asian Text":
        return None
    if "zh_handwriting" in group and capture == "Photograph":
        category = GROUPS[0]
        prefix = "recognition/natural_scene_recognition"
        task = "recognition"
    elif "table_table_photo" in group and capture == "Photograph":
        category = GROUPS[1]
        prefix = "parsing/complex_table_parsing"
        task = "table"
    elif "table_table_scan" in group and capture == "Scanned Image":
        category = GROUPS[2]
        prefix = "parsing/complex_table_parsing"
        task = "table"
    else:
        return None
    return {"id": source.stem, "group": category, "task": task, "capture": capture,
            "text_form": handwriting, "layout": row["A-2 Layout Structure"],
            "official_subset": group, "image": f"{prefix}/images/{group}/{source.name}",
            "answer": f"{prefix}/answer/{group}/{source.stem}.txt"}


def contains_chinese(text):
    # The table metadata groups East Asian scripts together; retain Han text,
    # excluding answers with Japanese kana or Korean hangul.
    return bool(re.search(r"[\u3400-\u9fff]", text)) and not bool(
        re.search(r"[\u3040-\u30ff\uac00-\ud7af]", text))


def select_dataset(cache, official, per_group, seed):
    import requests

    with (official / "classification_taxonomy.csv").open(encoding="utf-8-sig", newline="") as stream:
        candidates = [sample for row in csv.DictReader(stream) if (sample := sample_metadata(row))]
    selected = []
    excluded = []
    for group in GROUPS:
        pool = [s for s in candidates if s["group"] == group]
        # Handwritten tables are rare and the most relevant to drilling logs.
        # Rank their official IDs first, then use the fixed seed within each stratum.
        pool.sort(key=lambda s: (group == GROUPS[1] and not s["text_form"].startswith("Handwriting"),
                                 hashlib.sha256(f"{seed}/{s['id']}".encode()).hexdigest()))
        count = 0
        for sample in pool:
            if per_group and count >= per_group:
                break
            try:
                gt_path = download(DATA_URL + sample["answer"], cache / "dataset" / sample["answer"])
                if not contains_chinese(gt_path.read_text(encoding="utf-8-sig")):
                    excluded.append({"id": sample["id"], "reason": "reference has no Chinese Han text"})
                    continue
                image_path = download(DATA_URL + sample["image"], cache / "dataset" / sample["image"])
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 404:
                    raise
                excluded.append({"id": sample["id"], "reason": "official file missing"})
                continue
            sample.update(image_sha256=sha256(image_path), answer_sha256=sha256(gt_path))
            selected.append(sample)
            count += 1
            print(f"Prepared {group}: {count}/{per_group or len(pool)}  {sample['id']}", flush=True)
        if count == 0:
            raise RuntimeError(f"No public images available for {group}")
    return {"dataset": "Eioss/CC-OCR-V2", "dataset_revision": DATA_REVISION, "code_revision": CODE_REVISION, "seed": seed,
            "per_group": per_group, "official_file_sha256": OFFICIAL_FILES,
            "samples": selected, "excluded": excluded}


def sheet_table_bounds(sheet):
    """Find the logical table grid exported by the project's bordered cells."""
    cells = set()
    for row in sheet.iter_rows():
        for cell in row:
            if all(side is not None and side.style for side in
                   (cell.border.left, cell.border.right, cell.border.top, cell.border.bottom)):
                cells.add((cell.row, cell.column))
    if not cells:
        return None
    rows, cols = zip(*cells)
    top, left, bottom, right = min(rows), min(cols), max(rows), max(cols)
    for merged in sheet.merged_cells.ranges:
        if (merged.min_row, merged.min_col) in cells:
            bottom = max(bottom, merged.max_row)
            right = max(right, merged.max_col)
    return top, left, bottom, right


def workbook_to_html(path):
    """Serialize the first real table, preserving blank cells and Excel merges."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, data_only=False)
    try:
        for sheet in workbook.worksheets:
            bounds = sheet_table_bounds(sheet)
            if bounds is None:
                continue
            top, left, bottom, right = bounds
            spans, covered = {}, set()
            for merged in sheet.merged_cells.ranges:
                if (top <= merged.min_row <= merged.max_row <= bottom and
                        left <= merged.min_col <= merged.max_col <= right):
                    anchor = (merged.min_row, merged.min_col)
                    spans[anchor] = (merged.max_row - merged.min_row + 1,
                                     merged.max_col - merged.min_col + 1)
                    covered.update((r, c) for r in range(merged.min_row, merged.max_row + 1)
                                   for c in range(merged.min_col, merged.max_col + 1) if (r, c) != anchor)
            parts = ["<table><tbody>"]
            for r in range(top, bottom + 1):
                parts.append("<tr>")
                for c in range(left, right + 1):
                    if (r, c) in covered:
                        continue
                    rs, cs = spans.get((r, c), (1, 1))
                    attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
                    value = sheet.cell(r, c).value
                    parts.append(f"<td{attrs}>{html.escape(str(value) if value is not None else '')}</td>")
                parts.append("</tr>")
            return "".join(parts) + "</tbody></table>"
        return ""
    finally:
        workbook.close()


def table_text(markup):
    from lxml import html as lxml_html

    if not markup.strip():
        return ""
    root = lxml_html.fromstring(markup)
    return "\n".join(cell.text_content() for cell in root.xpath("//table//td|//table//th"))


def strict_text(text):
    return "".join(normalize("NFKC", text).split())


def text_scores(reference, prediction, recognition, distance):
    gt = recognition.text_normalize_and_tokenize(reference.strip(), False, True, False)
    pred = recognition.text_normalize_and_tokenize(prediction.strip(), False, True, False)
    right = recognition.evaluate_single_sample(gt, pred)
    ref, hyp = strict_text(reference), strict_text(prediction)
    errors = distance.distance(ref, hyp)
    return {"gt_tokens": len(gt), "pred_tokens": len(pred), "correct_tokens": right,
            "f1": 2 * right / (len(gt) + len(pred)) if gt or pred else 1.,
            "gt_chars": len(ref), "edit_errors": errors,
            "cer": errors / len(ref) if ref else None,
            "ned_similarity": 1 - errors / max(len(ref), len(hyp), 1), "exact_match": ref == hyp}


def score_sample(sample, reference, prediction, text_prediction, recognition, parsing, distance):
    if sample["task"] == "recognition":
        return text_scores(reference, prediction, recognition, distance)
    # Text may still be recognized when the pipeline fails to build a logical
    # table. Keep that text score independent from the official table score.
    metrics = text_scores(table_text(reference), text_prediction, recognition, distance)
    metrics["table_detected"] = bool(prediction)
    metrics["teds"] = parsing.evaluate_single_table_ccocr(reference, prediction)
    if prediction:
        gt = parsing.convert_to_halfwidth(parsing.extract_and_clean_tables(reference))
        pred = parsing.convert_to_halfwidth(parsing.extract_and_clean_tables(prediction))
        metrics["teds_structure"] = parsing.TEDS(structure_only=True).evaluate(
            f"<html><body>{pred}</body></html>", f"<html><body>{gt}</body></html>")
    else:
        metrics["teds_structure"] = 0.
    return metrics


def summarize(records):
    summary = {}
    for group in GROUPS:
        rows = [r for r in records if r["group"] == group]
        if not rows:
            continue
        gt = sum(r["gt_tokens"] for r in rows)
        pred = sum(r["pred_tokens"] for r in rows)
        correct = sum(r["correct_tokens"] for r in rows)
        chars = sum(r["gt_chars"] for r in rows)
        errors = sum(r["edit_errors"] for r in rows)
        summary[group] = {"samples": len(rows), "pipeline_failures": sum(bool(r.get("error")) for r in rows),
                          "model_unavailable_samples": sum("unavailable" in r.get("models", {}).values() for r in rows),
                          "micro_precision": correct / pred if pred else 0.,
                          "micro_recall": correct / gt if gt else 0.,
                          "micro_f1": 2 * correct / (gt + pred) if gt + pred else 0.,
                          "cer": errors / chars if chars else None,
                          "ned_similarity": mean(r["ned_similarity"] for r in rows),
                          "exact_match_rate": mean(r["exact_match"] for r in rows),
                          "seconds_per_image": mean(r["seconds"] for r in rows)}
        if group != GROUPS[0]:
            summary[group].update(teds=mean(r["teds"] for r in rows),
                                  teds_structure=mean(r["teds_structure"] for r in rows),
                                  table_detection_rate=mean(r["table_detected"] for r in rows))
    return summary


def save_report(target, manifest, records, model, complete):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    summary = summarize(records)
    report = {"dataset": manifest["dataset"], "revision": DATA_REVISION, "code_revision": CODE_REVISION,
              "seed": manifest["seed"],
              "expected_samples": len(manifest["samples"]), "completed_samples": len(records),
              "complete": complete, "model": model, "summary": summary, "samples": records}
    write_json(target / "report.json", report)
    workbook = Workbook()
    for sheet, rows in ((workbook.active, [{"group": g, **v} for g, v in summary.items()]),
                        (workbook.create_sheet("逐样本"), records)):
        if sheet == workbook.active:
            sheet.title = "Summary"
        if not rows:
            continue
        columns = list(dict.fromkeys(key for row in rows for key in row))
        sheet.append(columns)
        for row in rows:
            sheet.append([json.dumps(row[key], ensure_ascii=False) if isinstance(row.get(key), dict)
                          else row.get(key) for key in columns])
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        percentage_columns = {"micro_precision", "micro_recall", "micro_f1", "f1", "cer",
                              "ned_similarity", "exact_match_rate", "teds", "teds_structure", "table_detection_rate"}
        for index, name in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(index)].width = max(15, min(42, len(name) + 3))
            if name in percentage_columns:
                for row in range(2, sheet.max_row + 1):
                    sheet.cell(row, index).number_format = "0.00%"
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook.save(target / "report.xlsx")


def compare_benchmark_reports(before, after, target):
    """Compare complete paired runs using identical official sample IDs and labels."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    reports = [json.loads((path / "report.json").read_text(encoding="utf-8")) for path in (before, after)]
    manifests = [json.loads((path / "manifest.json").read_text(encoding="utf-8")) for path in (before, after)]
    original, updated = reports
    if (not all(r["complete"] for r in reports) or original["revision"] != updated["revision"]
            or original["code_revision"] != updated["code_revision"]
            or manifests[0]["samples"] != manifests[1]["samples"]):
        raise ValueError("Comparison requires complete runs with the same official dataset and sample manifest")
    sample_keys = [(s["group"], s["id"]) for s in original["samples"]]
    if sample_keys != [(s["group"], s["id"]) for s in updated["samples"]]:
        raise ValueError("The completed sample order differs between runs")
    common = ("micro_f1", "micro_precision", "micro_recall", "cer", "ned_similarity", "exact_match_rate",
              "teds", "teds_structure", "table_detection_rate", "seconds_per_image", "pipeline_failures")
    summary = []
    for group in original["summary"]:
        old, new = original["summary"][group], updated["summary"][group]
        for metric in common:
            if metric in old and metric in new and old[metric] is not None and new[metric] is not None:
                summary.append({"group": group, "metric": metric, "before": old[metric], "after": new[metric],
                                "change": new[metric] - old[metric]})
    details = []
    for old, new in zip(original["samples"], updated["samples"]):
        for metric in ("f1", "cer", "ned_similarity", "teds", "teds_structure", "seconds"):
            if metric in old and metric in new and old[metric] is not None and new[metric] is not None:
                details.append({"group": old["group"], "id": old["id"], "metric": metric,
                                "before": old[metric], "after": new[metric], "change": new[metric]-old[metric]})
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "comparison.json", {"before": str(before), "after": str(after), "revision": DATA_REVISION,
                                             "summary": summary, "samples": details})
    workbook = Workbook()
    for sheet, title, data in ((workbook.active, "Summary", summary),
                               (workbook.create_sheet(), "Samples", details)):
        sheet.title = title
        fields = list(data[0])
        sheet.append(fields)
        for row in data:
            sheet.append([row[field] for field in fields])
            if row["metric"] not in ("seconds", "seconds_per_image", "pipeline_failures"):
                for column in range(len(fields)-2, len(fields)+1):
                    sheet.cell(sheet.max_row, column).number_format = "0.00%"
        for index, name in enumerate(fields, 1):
            sheet.column_dimensions[get_column_letter(index)].width = max(16, len(name) + 4, 24 if name in ("group", "metric") else 16)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook.save(target / "comparison.xlsx")
    print(f"Comparison: {target / 'comparison.xlsx'}", flush=True)


def run_benchmark(cache, target, manifest, official, resume=False):
    recognition, parsing, distance = load_metrics(official)
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex_cache"))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from direct_recognize import _create_ocr, recognize_image, REC_MODEL

    model = {"primary": REC_MODEL,
             "project_source_sha256": {path.name: sha256(path) for path in sorted(ROOT.glob("*.py"))}}
    records = []
    target.mkdir(parents=True, exist_ok=True)
    if resume and (target / "report.json").is_file():
        previous = json.loads((target / "report.json").read_text(encoding="utf-8"))
        previous_manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        previous_model = previous["model"]
        old_sources = {k: v for k, v in previous_model.get("project_source_sha256", {}).items() if k != Path(__file__).name}
        new_sources = {k: v for k, v in model["project_source_sha256"].items() if k != Path(__file__).name}
        records = previous["samples"]
        if (previous_manifest["samples"] != manifest["samples"] or previous["code_revision"] != CODE_REVISION
                or previous["revision"] != DATA_REVISION
                or previous_model["primary"] != model["primary"] or previous_model.get("secondary") is not None
                or old_sources != new_sources or len(records) > len(manifest["samples"])
                or [r["id"] for r in records] != [s["id"] for s in manifest["samples"][:len(records)]]):
            raise RuntimeError("Cannot resume: the dataset, models or OCR source has changed. Use a new output directory.")
        print(f"Resuming after {len(records)} completed samples", flush=True)
    write_json(target / "manifest.json", manifest)
    if len(records) == len(manifest["samples"]):
        save_report(target, manifest, records, model, True)
        print(f"Report: {target / 'report.xlsx'}", flush=True)
        return
    ocr = _create_ocr()
    for index, sample in enumerate(manifest["samples"][len(records):], len(records) + 1):
        print(f"[{index}/{len(manifest['samples'])}] {sample['group']} {sample['id']}", flush=True)
        folder = target / "samples" / sample["group"] / sample["id"]
        folder.mkdir(parents=True, exist_ok=True)
        image_path = cache / "dataset" / sample["image"]
        answer_path = cache / "dataset" / sample["answer"]
        if sha256(image_path) != sample["image_sha256"] or sha256(answer_path) != sample["answer_sha256"]:
            raise RuntimeError(f"Dataset checksum mismatch: {sample['id']}")
        reference = answer_path.read_text(encoding="utf-8-sig")
        started = time.perf_counter()
        prediction, text_prediction, error = "", "", None
        try:
            rows = recognize_image(image_path, folder, ocr=ocr)
            text_prediction = "\n".join(" ".join(row) for row in rows)
            prediction = (workbook_to_html(folder / "result.xlsx") if sample["task"] == "table"
                          else text_prediction)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
            print(f"Sample failed: {error}", flush=True)
        seconds = time.perf_counter() - started
        (folder / "prediction.txt").write_text(prediction, encoding="utf-8")
        (folder / "prediction_text.txt").write_text(text_prediction, encoding="utf-8")
        (folder / "reference.txt").write_text(reference, encoding="utf-8")
        record = {"id": sample["id"], "group": sample["group"], "text_form": sample["text_form"],
                  "seconds": round(seconds, 3), "error": error, "models": ocr.model_status(),
                  **score_sample(sample, reference, prediction, text_prediction, recognition, parsing, distance)}
        records.append(record)
        write_json(folder / "metrics.json", record)
        save_report(target, manifest, records, model, index == len(manifest["samples"]))
        print(f"F1={record['f1']:.4f} CER={record['cer']} TEDS={record.get('teds')} ({seconds:.1f}s)", flush=True)
    print(f"Report: {target / 'report.xlsx'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="CC-OCR V2 Chinese handwriting and table benchmark")
    parser.add_argument("--per-group", type=int, default=10, help="Samples in each group (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--primary-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run with the same data and OCR sources")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"), help="Compare two complete reports using the same samples")
    args = parser.parse_args()
    if args.per_group < 0:
        parser.error("--per-group must be nonnegative")
    cache = args.cache.resolve()
    if args.compare:
        compare_benchmark_reports(args.compare[0].resolve(), args.compare[1].resolve(),
                                  (args.output or cache / "comparison").resolve())
        return
    official = prepare_official(cache)
    manifest_path = cache / f"selection_n{args.per_group}_seed{args.seed}.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["code_revision"] = CODE_REVISION
        write_json(manifest_path, manifest)
        for sample in manifest["samples"]:
            for kind in ("image", "answer"):
                download(DATA_URL + sample[kind], cache / "dataset" / sample[kind], sample[f"{kind}_sha256"])
    else:
        manifest = select_dataset(cache, official, args.per_group, args.seed)
        write_json(manifest_path, manifest)
    print(f"Selected {len(manifest['samples'])} samples: {manifest_path}", flush=True)
    if args.prepare_only:
        return
    # Accept --primary-only for older scripts. Keep historical reports intact.
    target = (args.output or cache / f"ppv6_n{args.per_group}_seed{args.seed}").resolve()
    run_benchmark(cache, target, manifest, official, resume=args.resume)


if __name__ == "__main__":
    main()
