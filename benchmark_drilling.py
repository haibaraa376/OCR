"""Local drilling-log regression benchmark. All source and label paths are project relative."""
import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import pymupdf
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, range_boundaries

import benchmark_cc_ocr_v2 as cc
from image_io import read_image, write_image
from pdf_input import render_page

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/drilling_eval"
GROUPS = ("手写文档", "拍摄表格", "PDF 表格", "其他文字页")
OFFICIAL = ROOT / "output/cc_ocr_v2/_official"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(version, scope):
    data = read(ROOT / f"drilling_sources_{version}.json")
    require(data["page_index_base"] == 1 and data["schema"] == f"drilling_sources_{version}", "清单版本错误")
    ids, keys, hashes, paths = set(), set(), {}, {}
    selected = []
    for item in data["items"]:
        name, page = item["id"], item["pdf_page"]
        path = (ROOT / item["source"]).resolve()
        require(re.fullmatch(r"[A-Za-z0-9_-]+", name) and name.lower() not in ids, f"重复或非法 ID {name}")
        ids.add(name.lower())
        require(path.is_relative_to(ROOT / "input") and path.is_file(), f"{name} 原件路径错误")
        require((path, page) not in keys and paths.setdefault(path, item["source"]) == item["source"], f"{name} 路径冲突")
        keys.add((path, page))
        valid_page = type(page) is int and page > 0 if path.suffix.lower()==".pdf" else page is None
        require(valid_page, f"{name} 页码错误")
        if path not in hashes:
            hashes[path] = cc.sha256(path)
        require(hashes[path] == item["source_sha256"], f"{name} 原件哈希变化")
        if page:
            with pymupdf.open(path) as pdf:
                require(page <= len(pdf) and not pdf.needs_pass, f"{name} PDF 页码越界或加密")
        if scope == "all" or item["pilot"]:
            selected.append(item)
    require(selected, "清单为空")
    if version == "v1":
        require(len(ids) == 58 and sum(i["pilot"] for i in data["items"]) == 5, "v1 清单数量错误")
        require({i["id"] for i in data["items"] if i["pilot"]} ==
                {"DSC03650","DSC03706","PDF01_p001","PDF01_p002","PDF02_p001"}, "试标范围变化")
    print(f"已校验 {len(hashes)} 份原件，{len(ids)} 个输入，选中 {len(selected)} 个")
    return selected


def image_for(item):
    path = ROOT / item["source"]
    if item["pdf_page"]:
        with pymupdf.open(path) as pdf:
            return render_page(pdf[item["pdf_page"] - 1])
    image = read_image(path)
    require(image is not None and list(image.shape[1::-1]) == item["source_size"], f"{item['id']} 图片尺寸错误")
    return image


def prepare(base, items):
    previews = base / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    snapshot = base / "sources.json"
    previous = {i["id"]: i for i in read(snapshot)["items"]} if snapshot.exists() else {}
    for item in items:
        name = item["id"]
        path = previews / f"{name}.png"
        if name in previous:
            old = previous[name]
            require(all(old[k] == v for k, v in item.items()) and cc.sha256(path) == old["preview_sha256"],
                    f"{name} 来源或预览变化")
            continue
        image = image_for(item)
        write_image(path, image)
        previous[name] = dict(item, preview_sha256=cc.sha256(path), preview_size=list(image.shape[1::-1]),
                              rotation=0, dpi=200 if item["pdf_page"] else None)
    save(snapshot, {"items": list(previous.values())})


def export(specs):
    if not specs:
        return
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
    node = os.environ.get("DRILLING_NODE", str(runtime / "bin/node.exe"))
    builder = OUT / "drilling_workbook.mjs"
    builder.write_bytes((ROOT / builder.name).read_bytes())
    modules = OUT / "node_modules"
    if not modules.exists():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(modules), str(runtime / "node_modules")], check=True)
    job = OUT / "workbooks.json"
    save(job, specs)
    subprocess.run([node, builder, job], check=True)


def grid_spec(name, block):
    width, height = range_boundaries("A1:" + block["shape"])[2:]
    rows = [[None] * width for _ in range(height)]
    for address, value in block["values"].items():
        col, row, _, _ = range_boundaries(address)
        rows[row-1][col-1] = value
    headers = 4 if width in (10,15) else 3 if width in (11,14) else 1
    if width == 2:
        headers = 2
    heights = {i: min(405, 18 * max((s or "").count("\n")+2 for s in row))
               for i, row in enumerate(rows, 1)}
    if width==14:
        heights.update({4:390,5:90,6:90})
    if width==4:
        heights.update({2:390,3:90})
    if height == 36:
        heights.update({1:28, 2:44, 3:36})
    return dict(name=name, rows=rows, widths=block["widths"], merges=block["merges"], grid=headers, heights=heights)


def draft(base, items, scope):
    layouts = read(base / "layout.json") if (base / "layout.json").exists() else {}
    snapshots = {s["id"]: s for s in read(base / "sources.json")["items"]}
    folder = base / "annotations"
    folder.mkdir(exist_ok=True)
    specs, checklist = [], ["# 钻探日志待核验清单", "",
        "所有预填内容均为草稿。逐行对照原图核对文字、空格和合并格。下列位置优先核对。",
        "确实无法辨读时，留空并在疑难与复核登记 unresolved。清单中的格号以当前草稿为准。"]
    for item in items:
        name = item["id"]
        snap = snapshots[name]
        preview = base / "previews" / f"{name}.png"
        require(cc.sha256(preview) == snap["preview_sha256"], f"{name} 预览变化")
        file = folder / f"{name}.xlsx"
        if file.exists():
            print(f"保留 {file}")
        w, h = snap["preview_size"]
        layout = layouts.get(name, [dict(side="S", box=f"0,0,{w},{h}", doc="", tags="", blocks=[None])])
        pages = [["页别","顺序","原图区域 x1,y1,x2,y2","页类型","主组","文档标识","标签","状态","审核人","审核日期","排除原因"]]
        blocks = [["页别","顺序","类型","全文或表格ID","状态","表格范围","原图区域","字段范围"]]
        issues = [["页别","表格ID","格号或文字块","原图位置","核验重点","候选读法","核验结论","审核人","日期"]]
        grids = []
        checklist.extend(["", f"## {name}", "",f"[原图](previews/{name}.png) · [工作簿](annotations/{name}.xlsx)", ""])
        for order, page in enumerate(layout, 1):
            side = page["side"]
            has_table = any(isinstance(b,dict) for b in page["blocks"])
            group = GROUPS[2 if item["pdf_page"] else 1] if has_table else GROUPS[3]
            pages.append([side,str(order),page["box"],"表格" if has_table else "文字",group,page["doc"],
                          page["tags"],"draft",None,None,None])
            number = 0
            for pos, block in enumerate(page["blocks"],1):
                if not isinstance(block, dict):
                    blocks.append([side,str(pos),"文字",block,"draft",None,page["box"],None])
                    address = f"文本块!D{len(blocks)}"
                    note = {
                        "DSC03650": ["核对单位、分院、线路及勘测阶段","核对孔号、孔深、钻机类型和开竣工日期","补录草图中的地名、河流和标注","补录技术人员和机长签名，核对地质人员栏"],
                        "DSC03706": ["补录左页记录人签名","核对右页表号及页码","补录右页班长签名"],
                        "PDF01_p001": ["补录工程名称，核对钻孔号、里程、页码","补录机长和小班记录人签名"],
                        "PDF02_p001": ["核对表外标题及右半幅空白"]
                    }.get(name, ["核对表外文字"])[sum(b[2]=="文字" for b in blocks[1:])-1]
                    issues.append([side,None,address,page["box"],note,None,"待核验",None,None])
                    checklist.append(f"- {address}  {note}")
                    continue
                number += 1
                tab = f"{side}_T{number:02}"
                fields = " ".join(f"{k}={v}" for k,v in block["fields"].items()) or None
                blocks.append([side,str(pos),"表格",tab,"draft","A1:"+block["shape"],block["box"],fields])
                grids.append(grid_spec(tab, block))
                checklist.append(f"- {tab}!A1:{block['shape']}  按原图确认表头、合并和末尾空格")
                for address, note in block["checks"].items():
                    issues.append([side,tab,address,block["box"],note,None,"待核验",None,None])
                    checklist.append(f"- {tab}!{address}  {note}")
        checklist.append(f"- 页面!H2:J{len(pages)}、文本块!E2:E{len(blocks)}  完成逐项核验后填写审核信息并改为 reviewed")
        checklist.append(f"- 疑难与复核!G2:I{len(issues)}  填写 resolved 或 unresolved、审核人和日期。未解决项单列具体格号，原格留空。")
        instructions = [
            ["试标样本",name],["原件",item["source"]],["物理页",str(item["pdf_page"] or "照片")],
            ["预览",f"../previews/{name}.png"],["坐标",f"左上角为原点，单位为像素。原图 {w} × {h}，旋转 0°。"],
            ["第一轮","核对页面、文字块顺序、表格范围和合并。表内文字只录入对应表格。"],
            ["第二轮","逐格核对原文、空白、姓名和数字。保持文本格式、前导零、小数和换行。"],
            ["疑难","补录缺字后在疑难与复核 G 列填 resolved。两轮仍难辨时留空并填 unresolved，单独登记准确格号。填写 H、I 列。"],
            ["审核","核实页面文档标识和分组。页面 H 列与文本块 E 列均改为 reviewed。页面 I、J 列填写审核人和日期 YYYY-MM-DD。"],
            ["补充","字段范围按 字段=格号 或 字段=范围 记录，多个字段用空格分隔。空白页在页面 K 列登记原因。"],
            ["原件校验",item["source_sha256"]],["预览校验",snap["preview_sha256"]]]
        sheets = [dict(name="说明",rows=instructions,widths=[19,85],heights={8:60,9:60,10:55},link=True),
                  dict(name="页面",rows=pages,widths=[10,10,28,14,18,22,30,16,15,20,24],status=f"H2:H{len(pages)}"),
                  dict(name="文本块",rows=blocks,widths=[10,10,12,65,16,18,27,43],status=f"E2:E{len(blocks)}",
                       heights={i:100 for i in range(2,len(blocks)+1)}),
                  *grids,dict(name="疑难与复核",rows=issues,widths=[10,14,21,27,46,22,17,15,20],
                              heights={i:48 for i in range(2,len(issues)+1)})]
        if not file.exists():
            specs.append(dict(file=str(file), sheets=sheets, verify=str(OUT)))
    export(specs)
    (base / f"待核验清单_{scope}.md").write_text("\n".join(checklist),encoding="utf-8")


def serialize(sheet, bounds, reference=False):
    top, left, bottom, right = bounds
    spans, covered, values = {}, set(), {}
    for merge in sheet.merged_cells.ranges:
        if merge.max_row < top or merge.min_row > bottom or merge.max_col < left or merge.min_col > right:
            continue
        require(top <= merge.min_row <= merge.max_row <= bottom and left <= merge.min_col <= merge.max_col <= right,
                f"{sheet.title} 合并越界 {merge}")
        require(not covered.intersection(merge.cells), f"{sheet.title} 合并重叠 {merge}")
        covered.update(merge.cells)
        spans[merge.min_row, merge.min_col] = (merge.size["rows"], merge.size["columns"])
    parts = ["<table><tbody>"]
    for row in range(top, bottom+1):
        parts.append("<tr>")
        for col in range(left, right+1):
            if (row,col) in covered and (row,col) not in spans:
                continue
            rs, cs = spans.get((row,col), (1,1))
            attrs = (f' rowspan="{rs}"' if rs>1 else "") + (f' colspan="{cs}"' if cs>1 else "")
            cell = sheet.cell(row,col)
            value = str(cell.value) if cell.value is not None else ""
            if reference:
                require(value.strip() or not value, f"{sheet.title}!{cell.coordinate} 纯空格")
                require(value not in ("?","？","待核对","待核验","unresolved"), f"{sheet.title}!{cell.coordinate} 占位符")
            key = f"{get_column_letter(col-left+1)}{row-top+1}"
            values[key] = value
            parts.append(f"<td{attrs}>{html.escape(value)}</td>")
        parts.append("</tr>")
    return "".join(parts)+"</tbody></table>", values


def records(sheet):
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if any(row):
            yield row


def box(value, size):
    x,y,r,b = map(int,value.split(","))
    require(0 <= x < r <= size[0] and 0 <= y < b <= size[1], f"区域越界 {value}")
    return [x,y,r,b]


def field_cells(spec, values):
    fields = {}
    for token in (spec or "").split():
        field, ranges = token.split("=")
        for address in ranges.split(","):
            left, top, right, bottom = range_boundaries(address)
            require(1 <= left <= right <= 16384 and 1 <= top <= bottom <= 1048576
                    and (right-left+1)*(bottom-top+1) <= 100000, f"无效字段 {token}")
            for row in range(top,bottom+1):
                for col in range(left,right+1):
                    key = f"{get_column_letter(col)}{row}"
                    if key in values:
                        require(key not in fields, f"字段重复 {key}")
                        fields[key] = field
    return fields


def reviewed_book(path, snap):
    book = load_workbook(path, data_only=False)
    info = book["说明"]
    require([info[f"B{i}"].value for i in (1,2,3,11,12)] ==
            [snap["id"],snap["source"],str(snap["pdf_page"] or "照片"),snap["source_sha256"],snap["preview_sha256"]],
            "工作簿来源不匹配")
    for sheet in book:
        for row in sheet:
            for cell in row:
                require(cell.value is None or (cell.data_type == "s" and isinstance(cell.value,str)),
                        f"{sheet.title}!{cell.coordinate} 仅接受文本")
    pages = {}
    for side, order, area, kind, group, doc, tags, status, reviewer, date, reason in records(book["页面"]):
        require(status=="reviewed" and reviewer and date and doc, f"页面 {side} 待核验或缺少审核记录")
        datetime.strptime(date,"%Y-%m-%d")
        require(side not in pages and int(order)==len(pages)+1 and group in GROUPS, "页别、顺序或分组错误")
        pages[side] = dict(side=side, area=box(area,snap["preview_size"]), kind=kind, group=group,
                           document_id=doc, tags=tags, reviewer=reviewer, date=date, reason=reason, blocks=[], tables=[])
    require(list(pages) in (["S"],["L","R"]), "单页或双页不完整")
    if "L" in pages:
        require(pages["L"]["area"][2]<=pages["R"]["area"][0], "左右页位置重叠")
    require(len({p["document_id"] for p in pages.values()})==1, "同一输入文档标识冲突")
    issues = []
    for side, tab, address, region, note, candidate, result, reviewer, date in records(book["疑难与复核"]):
        require(side in pages and result in ("resolved","unresolved") and reviewer and date and address,
                f"疑难 {address} 待核验")
        datetime.strptime(date,"%Y-%m-%d")
        issues.append(dict(side=side, table=tab, address=address, region=region, note=note,
                           candidate=candidate, result=result, reviewer=reviewer, date=date))
    contents = {}
    known = {"说明","页面","文本块","疑难与复核"}
    for idx, (side,order,kind,value,status,extent,region,spec) in enumerate(records(book["文本块"]),2):
        require(side in pages and status=="reviewed", f"文本块 E{idx} 未审核")
        page = pages[side]
        require(int(order)==len(page["blocks"])+1, f"文本块 {idx} 顺序错误")
        area = box(region,snap["preview_size"])
        x,y,r,b = page["area"]
        require(x<=area[0] and y<=area[1] and area[2]<=r and area[3]<=b, f"文本块 {idx} 超出页面")
        if kind=="文字":
            require(value or page["reason"] or any(i["address"]==f"文本块!D{idx}" and i["result"]=="unresolved" for i in issues),
                    f"文本块 D{idx} 空答案")
            page["blocks"].append(dict(kind=kind, area=area, text=value or "", address=f"文本块!D{idx}"))
            continue
        require(kind=="表格" and value==f"{side}_T{len(page['tables'])+1:02}" and value not in known, f"表格 ID {value} 错误")
        known.add(value)
        left,top,right,bottom = range_boundaries(extent)
        require((left,top)==(1,1) and 1<=right*bottom<=100000, f"{value} 范围错误")
        sheet = book[value]
        require(not any(c.value is not None and (c.row>bottom or c.column>right) for row in sheet for c in row),
                f"{value} 范围外有内容")
        markup, values = serialize(sheet,(1,1,bottom,right),True)
        contents[value+".html"] = markup
        for token in (spec or "").split():
            for address in token.split("=")[1].split(","):
                require(range_boundaries(address)[2]<=right and range_boundaries(address)[3]<=bottom, f"字段越界 {address}")
        page["tables"].append(dict(id=value,area=area,extent=extent,values=values,fields=field_cells(spec,values),
                                   content_valid=True))
        page["blocks"].append(dict(kind=kind,area=area,table=value,text=cc.table_text(markup)))
    require(set(book.sheetnames)==known, "工作表缺失或未登记")
    book.close()
    for issue in issues:
        page = pages[issue["side"]]
        if issue["result"]=="unresolved":
            page["reason"] = "unresolved"
            if issue["table"]:
                table = next(t for t in page["tables"] if t["id"]==issue["table"])
                require(table["values"][issue["address"]]=="", "疑难格须留空")
                table["content_valid"] = False
                table.setdefault("unresolved",[]).append(issue["address"])
            else:
                require(any(b.get("address")==issue["address"] for b in page["blocks"]), "疑难文字块位置错误")
    for side,page in pages.items():
        text = "\n".join(b["text"] for b in page["blocks"])
        require(cc.strict_text(text) or page["reason"], f"{side} 空答案")
        require(page["blocks"] or page["reason"], f"{side} 缺少文本块")
        require(page["reason"] or all(any(t["values"].values()) for t in page["tables"]), f"{side} 空表须登记原因")
        require(bool(page["tables"]) == (page["group"] in GROUPS[1:3]), f"{side} 分组与表格冲突")
        if page["tables"]:
            require(page["group"]==GROUPS[2 if snap["pdf_page"] else 1], "表格来源分组错误")
        contents[side+".txt"] = text
    return dict(pages=list(pages.values()), issues=issues, status="reviewed"),contents


def manifest_path(base, scope):
    return base / ("manifest.json" if scope=="pilot" else "manifest_all.json")


def validate(base, items, scope, freeze=False):
    snaps = {s["id"]:s for s in read(base/"sources.json")["items"]}
    entries, errors = [], []
    for item in items:
        name = item["id"]
        try:
            snap = snaps[name]
            require(all(snap[k]==v for k,v in item.items()) and cc.sha256(base/"previews"/f"{name}.png")==snap["preview_sha256"],
                    "来源或预览变化")
            path = base/"annotations"/f"{name}.xlsx"
            digest = cc.sha256(path)
            review, contents = reviewed_book(path,snap)
            require(digest==cc.sha256(path), "审核时工作簿变化")
            review.update(id=name,version=base.name,workbook_sha256=digest,source_sha256=item["source_sha256"])
            entries.append((snap, review, contents))
        except (ValueError, OSError, KeyError, TypeError, IndexError, StopIteration) as error:
            errors.append(f"{name} {error}")
    require(not errors, "\n".join(errors))
    manifest = dict(version=base.name,scope=scope,split="项目回归集",status="frozen",items=[])
    seen = set()
    documents = {}
    for snap, review, contents in entries:
        name = snap["id"]
        for page in review["pages"]:
            require(documents.setdefault(snap["source"],page["document_id"])==page["document_id"], "同源文档分组冲突")
            key = (page["document_id"],contents[page["side"]+".txt"])
            require(not key[1] or key not in seen or page["reason"], f"{name} 重复页面需登记排除原因")
            seen.add(key)
        contents["review.json"] = json.dumps(review,ensure_ascii=False,indent=2)
        files = {}
        for file, value in contents.items():
            path = base/"labels"/name/file
            if freeze and not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("x", encoding="utf8",newline="") as handle:
                    handle.write(value)
            if path.exists():
                require(path.read_bytes()==value.encode(),f"{name} {file} 标签变化，请另建版本")
                files[path.relative_to(base).as_posix()] = cc.sha256(path)
        manifest["items"].append(dict(snap,status="frozen",review=review,labels=files))
    target = manifest_path(base,scope)
    if target.exists():
        require(read(target)==manifest, "冻结清单不匹配")
    elif freeze:
        save(target,manifest)
    print(f"已核验 {len(entries)} 个输入")
    return manifest


def metrics():
    for filename, digest in cc.OFFICIAL_FILES.items():
        require(cc.sha256(OFFICIAL / filename)==digest, f"评分代码哈希不符 {filename}")
    for dependency in ("apted","nltk","rapidfuzz"):
        require((OFFICIAL/"deps"/dependency).exists(), f"本地依赖缺失 {dependency}")
    return cc.load_metrics(OFFICIAL)


def recognize(item, folder, ocr):
    import direct_recognize as direct
    from docx import Document
    from openpyxl import Workbook
    source = ROOT/item["source"]
    number = item["pdf_page"]
    if not number:
        return direct.recognize_image(source,folder,ocr=ocr)
    book = Workbook()
    book.remove(book.active)
    rows, pages = direct._append_source_page(book,image_for(item),ocr,folder/f"page_{number:03}",number,
                                             page_title=f"第{number}页")
    book.save(folder/"result.xlsx")
    word = Document()
    for row in rows:
        word.add_paragraph("\t".join(row))
    word.save(folder/"result.docx")
    direct._write_direct_data(folder,[rows],pages,ocr)
    return rows


def table_regions(sheet):
    bounds = cc.sheet_table_bounds(sheet)
    if not bounds:
        return []
    # Connected bordered cells and their merged anchors form independent grids.
    cells = {(c.row,c.column) for row in sheet for c in row
             if all(s and s.style for s in (c.border.left,c.border.right,c.border.top,c.border.bottom))}
    for merge in sheet.merged_cells.ranges:
        if (merge.min_row,merge.min_col) in cells:
            cells.update(merge.cells)
    regions = []
    while cells:
        group = {cells.pop()}
        queue = list(group)
        while queue:
            row,col = queue.pop()
            for point in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
                if point in cells:
                    group.add(point)
                    cells.remove(point)
                    queue.append(point)
        rows,cols = zip(*group)
        regions.append((min(rows),min(cols),max(rows),max(cols)))
    return sorted(regions)


def exported_regions(sheet, method):
    regions = table_regions(sheet)
    if method != "column_table" or not regions:
        return regions
    # The column exporter uses a 300-row canvas. Only header cells have
    # four borders. The final horizontal rule terminates the body.
    top, left, _, right = cc.sheet_table_bounds(sheet)
    bottom = max(c.row for row in sheet for c in row
                 if left <= c.column <= right and c.border.bottom and c.border.bottom.style)
    return [(top, left, bottom, right)]


def predictions(folder, number):
    review = read(folder/"ocr_review.json")
    book = load_workbook(folder/"result.xlsx")
    predicted = defaultdict(list)
    seen = set()
    for page in review["pages"]:
        title = page["sheet"]
        require(page["source_page"]==number and title in book.sheetnames and title not in seen, f"工作表映射错误 {title}")
        seen.add(title)
        side = "L" if "左" in title else "R" if "右" in title else "S"
        if len(review["pages"])==2 and side=="S" and title in ("封面","第2页"):
            side = "L" if len(seen)==1 else "R"
        sheet = book[title]
        target = predicted[side]
        for region in exported_regions(sheet,page.get("structure_method")):
            markup, values = serialize(sheet,region)
            file = f"pred_{side}_T{len(target)+1:02}.html"
            (folder/file).write_text(markup,encoding="utf8")
            target.append(dict(sheet=title,origin=list(region[:2]),markup=markup,values=values,
                               flags=page.get("cells",[])+page.get("signature_cells",[])))
    require(seen==set(book.sheetnames), "导出存在未映射工作表")
    book.close()
    return predicted


def field_prediction(table, address, pred):
    """Match a name to the role at the same row when OCR combines role and name."""
    values = pred.get("values", {})
    value = values.get(address, "")
    col, row, _, _ = range_boundaries(address)
    if table["fields"].get(address) == "姓名" and col > 1:
        for start in range(max(1,col-2),col):
            prefix = "".join(table["values"].get(f"{get_column_letter(c)}{row}", "")
                             for c in range(start,col))
            role = cc.strict_text(prefix).rstrip(":")
            key = f"{get_column_letter(start)}{row}"
            combined = cc.strict_text(values.get(key,""))
            if role in ("班长","记录") and combined.startswith(role+":"):
                return key, combined[len(role)+1:]
    return address, value


def score(item, folder, text, predicted, engine, error=None):
    pages = item["review"]["pages"]
    sides = {p["side"] for p in pages}
    groups = {p["group"] for p in pages}
    reference = "\n".join(block["text"] for page in pages for block in page["blocks"])
    excluded = [p["reason"] for p in pages if p["reason"]]
    result = dict(id=item["id"],source=item["source"],pdf_page=item["pdf_page"],pages=len(pages),
                  group=next(iter(groups)) if len(groups)==1 else "混合页",error=error,excluded=excluded,
                  missing_pages=sorted(sides-predicted.keys()),extra_pages=sorted(predicted.keys()-sides),
                  reference=reference,prediction=text,blank_false_positive=bool(not reference.strip() and text.strip()),
                  tables=[],fields=[],extras=[])
    if not excluded and cc.strict_text(reference):
        result.update(cc.text_scores(reference,text,engine[0],engine[2]))
    for page in pages:
        side = page["side"]
        found = predicted.get(side,[])
        for index,table in enumerate(page["tables"]):
            pred = found[index] if index<len(found) else {}
            ref = (folder/(table["id"]+".html")).read_text(encoding="utf8")
            scores = cc.score_sample({"task":"table"},ref,pred.get("markup",""),text,*engine)
            eligible = page["reason"] in (None,"unresolved")
            result["tables"].append(dict(id=item["id"],side=side,table=table["id"],group=page["group"],
                sheet=pred.get("sheet"),detected=bool(pred),teds=scores["teds"] if eligible and table["content_valid"] else None,
                teds_structure=scores["teds_structure"] if eligible else None,reason=page["reason"]))
            for address, truth in table["values"].items():
                predicted_address, value = field_prediction(table,address,pred)
                field = table["fields"].get(address)
                if not field and (truth or not value):
                    continue
                if address in table.get("unresolved",[]):
                    state = "待核对"
                elif not truth:
                    if not value:
                        continue
                    state = "空格误填"
                elif not value:
                    state = "漏读"
                else:
                    state = "正确" if cc.strict_text(truth)==cc.strict_text(value) else "误读"
                origin = pred.get("origin",[1,1])
                col,row,_,_ = range_boundaries(predicted_address)
                excel_cell = f"{get_column_letter(col+origin[1]-1)}{row+origin[0]-1}" if pred else None
                flagged = any(flag.get("excel_cell")==excel_cell and flag.get("needs_review")
                              for flag in pred.get("flags",[]))
                result["fields"].append(dict(id=item["id"],side=side,table=table["id"],address=address,
                        sheet=pred.get("sheet"),excel_cell=excel_cell,flagged=flagged,
                        field=field or "空格",reference=truth,prediction=value,state=state))
        result["extras"].extend(dict(side=side,sheet=extra["sheet"],group=page["group"]) for extra in found[len(page["tables"]):])
    for side in result["extra_pages"]:
        result["extras"].extend(dict(side=side,sheet=p["sheet"],group=result["group"]) for p in predicted[side])
    return result


def summary(records):
    tables = [t for rec in records for t in rec["tables"]]
    groups = ["全部",*GROUPS]
    if any(rec["group"]=="混合页" for rec in records):
        groups.append("混合页")
    rows = []
    for group in groups:
        inputs = [r for r in records if group in ("全部",r["group"])]
        eligible = [r for r in inputs if "f1" in r]
        grids = [t for t in tables if group in ("全部",t["group"])]
        counts = {k:sum(r[k] for r in eligible) for k in ("gt_tokens","pred_tokens","correct_tokens","gt_chars","edit_errors")}
        tokens = counts["gt_tokens"]+counts["pred_tokens"]
        detected = sum(t["detected"] for t in grids)
        extra = sum(group in ("全部",p["group"]) for r in records for p in r["extras"])
        row = dict(group=group,inputs=len(inputs),text_samples=len(eligible),tables=len(grids),
                   status="已评测" if inputs or grids else "无样本",
                   f1=2*counts["correct_tokens"]/tokens if tokens else None,
                   cer=counts["edit_errors"]/counts["gt_chars"] if counts["gt_chars"] else None,
                   recall=detected/len(grids) if grids else None,precision=detected/(detected+extra) if detected+extra else None,
                   missed=len(grids)-detected,extra=extra,**counts)
        for metric in ("teds","teds_structure"):
            values = [t[metric] for t in grids if t[metric] is not None]
            row[metric] = mean(values) if values else None
            row[metric+"_count"] = len(values)
        rows.append(row)
    return rows


def report_files(target, name, data, sections):
    sheets = []
    for title, records in sections.items():
        if not records:
            continue
        keys = list(dict.fromkeys(key for row in records for key in row))
        rows = [keys]
        for record in records:
            values = []
            for key in keys:
                value = record.get(key)
                if value is None:
                    value = "—"
                if isinstance(value,(list,dict)):
                    value = json.dumps(value,ensure_ascii=False)
                if isinstance(value,str):
                    value = value[:32767]
                values.append(value)
            rows.append(values)
        widths = [min(65,max(16,len(k)+4,max(len(str(row[i])) for row in rows)+3)) for i,k in enumerate(keys)]
        sheets.append(dict(name=title,rows=rows,widths=widths,report=True))
    export([dict(file=str(target/f"{name}.xlsx"),sheets=sheets)])
    save(target/f"{name}.json",data)


def versions():
    import importlib.metadata as meta
    modules = [*ROOT.glob("*.py"),ROOT/"drilling_workbook.mjs"]
    weights = (ROOT/"models/paddlex_cache/official_models").rglob("*")
    return dict(code={p.name:cc.sha256(p) for p in modules},models={p.relative_to(ROOT).as_posix():cc.sha256(p)
                for p in weights if p.is_file()},python=sys.version,packages={name:meta.version(name)
                for name in ("paddleocr","paddlepaddle-gpu","openpyxl","pymupdf") if name in {d.name.lower() for d in meta.distributions()}})


def check_resume(target, identity, resume):
    if target.exists():
        require(resume and not (target/"report.json").exists() and read(target/"identity.json")==identity,
                "运行已完成或续跑条件不符")
    else:
        target.mkdir(parents=True)
        save(target/"identity.json",identity)


def run(base,items,args):
    require(args.run_id,"缺少 --run-id")
    require(manifest_path(base,args.scope).exists(),"缺少冻结清单")
    manifest = validate(base,items,args.scope)
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models/paddlex_cache"))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK","True")
    engine = metrics()
    target = OUT/"runs"/args.run_id
    identity = dict(manifest=manifest,revision=cc.CODE_REVISION,official=cc.OFFICIAL_FILES,versions=versions())
    check_resume(target,identity,args.resume)
    from direct_recognize import _create_ocr
    start = time.perf_counter()
    ocr = _create_ocr()
    loading = time.perf_counter()-start
    results = []
    for item in manifest["items"]:
        folder = target/"samples"/item["id"]
        if (folder/"metrics.json").exists():
            results.append(read(folder/"metrics.json"))
            continue
        require(not folder.exists(), f"{folder} 有未完成输出，请使用新运行 ID")
        folder.mkdir(parents=True)
        for filename in item["labels"]:
            if filename.endswith(".html"):
                (folder/Path(filename).name).write_bytes((base/filename).read_bytes())
        start = time.perf_counter()
        error = None
        try:
            rows = recognize(item,folder,ocr)
            text = "\n".join(" ".join(row) for row in rows)
            predicted = predictions(folder,item["pdf_page"] or 1)
        except Exception as exc:
            error = f"{type(exc).__name__} {exc}"
            text, predicted = "",{}
        elapsed = time.perf_counter()-start
        (folder/"prediction.txt").write_text(text,encoding="utf8")
        start = time.perf_counter()
        record = score(item,folder,text,predicted,engine,error)
        record.update(seconds=elapsed,scoring_seconds=time.perf_counter()-start,models=ocr.model_status())
        save(folder/"metrics.json",record)
        results.append(record)
    tables = [t for r in results for t in r["tables"]]
    fields = [f for r in results for f in r["fields"]]
    counts = []
    for field in sorted({f["field"] for f in fields}):
        states = Counter(f["state"] for f in fields if f["field"]==field)
        total = sum(states[k] for k in ("正确","漏读","误读"))
        counts.append(dict(field=field,total=total,accuracy=states["正确"]/total if total else None,
                           flagged=sum(f.get("flagged",False) for f in fields if f["field"]==field),**states))
    report = dict(identity=identity,summary=summary(results),records=results,field_summary=counts,
                  model_seconds=loading,created=datetime.now().isoformat(),logical_pages=sum(r["pages"] for r in results),
                  unreviewed=0,unresolved=sum(i["result"]=="unresolved" for x in manifest["items"] for i in x["review"]["issues"]))
    report_files(target,"report",report,{"分组":report["summary"],"逐输入":[{k:v for k,v in r.items() if k not in ("fields","tables")} for r in results],
                "逐表":tables,"字段统计":counts,"关键字段":fields,
                "失败与排除":[{k:r[k] for k in ("id","error","excluded","missing_pages","extra_pages","extras")} for r in results
                              if any(r[k] for k in ("error","excluded","missing_pages","extra_pages","extras"))],
                "版本与耗时":[dict(key=k,value=v) for k,v in identity.items() if k!="manifest"]+
                [dict(key=k,value=report[k]) for k in ("created","model_seconds","logical_pages","unreviewed","unresolved")]})


def compare(args):
    require(args.before and args.after and args.output,"缺少对比运行 ID")
    before,after = [read(OUT/"runs"/name/"report.json") for name in (args.before,args.after)]
    require(all(before["identity"][k]==after["identity"][k] for k in ("manifest","revision","official"))
            and before["identity"]["versions"]["code"]["benchmark_drilling.py"]==
            after["identity"]["versions"]["code"]["benchmark_drilling.py"], "数据或评分版本不一致")
    changes = []
    for section, key, metrics in (("summary","group",("f1","cer","teds","teds_structure","recall")),
                                  ("records","id",("f1","cer")),("tables","table",("teds","teds_structure"))):
        def rows(report):
            if section=="tables":
                return [dict(t,table=f"{r['id']}_{t['table']}") for r in report["records"] for t in r["tables"]]
            return report[section]
        for a,b in zip(rows(before),rows(after),strict=True):
            require(a[key]==b[key],"对比 ID 不匹配")
            for metric in metrics:
                x,y = a.get(metric),b.get(metric)
                if x is None or y is None:
                    continue
                delta = (y-x)*100
                direction = "持平" if not delta else "提升" if (delta<0)==(metric=="cer") else "下降"
                changes.append(dict(scope=section,id=a[key],metric=metric,before=x,after=y,points=delta,direction=direction))
    target = OUT/"comparisons"/args.output
    target.mkdir(parents=True)
    counts = []
    for metric in ("f1","cer","teds","teds_structure"):
        stats = Counter(c["direction"] for c in changes if c["scope"]!="summary" and c["metric"]==metric)
        counts.append(dict(metric=metric,**{k:stats[k] for k in ("提升","持平","下降")}))
    examples = []
    for name, report in ((args.before,before),(args.after,after)):
        examples.extend(dict(run=name,**f) for record in report["records"] for f in record["fields"]
                        if f["state"] in ("误读","漏读","空格误填"))
    data = dict(before=args.before,after=args.after,changes=changes,counts=counts,errors=examples,
                versions=[r["identity"]["versions"] for r in (before,after)])
    report_files(target,"comparison",data,{"对比":changes,"变化次数":counts,"字段错误":examples,
                 "版本":[dict(run=name,version=v) for name,v in zip((args.before,args.after),data["versions"])]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "draft", "validate", "freeze", "run", "compare"])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--scope", choices=["pilot", "all"], default="pilot")
    for option in ("run-id", "before", "after", "output"):
        parser.add_argument("--" + option)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for value in (args.version, args.run_id, args.before, args.after, args.output):
        require(value is None or re.fullmatch(r"[A-Za-z0-9_-]+", value), "非法目录名")
    if args.action == "compare":
        return compare(args)
    base = OUT / args.version
    items = sources(args.version, args.scope)
    if args.action == "prepare":
        return prepare(base, items)
    if args.action == "draft":
        return draft(base, items, args.scope)
    if args.action == "run":
        return run(base, items, args)
    validate(base, items, args.scope, args.action == "freeze")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(str(error))
