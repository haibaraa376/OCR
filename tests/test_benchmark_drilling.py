import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from openpyxl import Workbook
from openpyxl.styles import Border, Side

import benchmark_drilling as local


class DrillingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = local.metrics()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_text_order_and_empty_prediction(self):
        for prediction, f1, cer in [("甲乙",1,0),("乙甲",1,1),("",0,1)]:
            scores = local.cc.text_scores("甲乙", prediction, self.engine[0], self.engine[2])
            self.assertEqual((scores["f1"],scores["cer"]),(f1,cer))

    def test_html_and_structure(self):
        sheet = Workbook().active
        sheet["A1"] = "01&<\n字"
        sheet.merge_cells("A1:B1")
        markup, values = local.serialize(sheet,(1,1,2,2),True)
        self.assertEqual(values["B2"],"")
        self.assertIn('colspan="2">01&amp;&lt;\n字',markup)
        for changed in (False,True):
            pred = markup.replace("字","错") if changed else markup
            scores = local.cc.score_sample({"task":"table"},markup,pred,"",*self.engine)
            self.assertEqual(scores["teds_structure"],1)
            self.assertEqual(scores["teds"]==1,not changed)
        with self.assertRaises(ValueError):
            local.serialize(sheet,(1,1,2,1),True)

    def test_mapping_multiple_tables_and_missing_right(self):
        book = Workbook()
        book.active.title = "左页"
        border = Border(*[Side(style="thin")]*4)
        for side in (book.active,book.create_sheet("右页")):
            for row in (1,3):
                cell = side.cell(row,1,"甲")
                cell.border = border
        book.save(self.folder/"result.xlsx")
        local.save(self.folder/"ocr_review.json",{"pages":[dict(source_page=2,sheet=s) for s in book.sheetnames]})
        predicted = local.predictions(self.folder,2)
        self.assertEqual([len(predicted[k]) for k in ("L","R")],[2,2])
        pages = []
        for side in ("L","R"):
            table = dict(id=side+"_T01",values={"A1":"甲"},fields={"A1":"姓名"},content_valid=True)
            (self.folder/(table["id"]+".html")).write_text(predicted[side][0]["markup"],encoding="utf8")
            pages.append(dict(side=side,group="PDF 表格",reason=None,blocks=[dict(text="甲")],tables=[table]))
        item = dict(id="fixture",source="test.pdf",pdf_page=2,review=dict(pages=pages))
        result = local.score(item,self.folder,"甲甲",predicted,self.engine)
        self.assertEqual([t["teds"] for t in result["tables"]],[1,1])
        self.assertEqual(len(result["extras"]),2)
        del predicted["R"]
        result = local.score(item,self.folder,"甲",predicted,self.engine)
        self.assertEqual(result["missing_pages"],["R"])
        self.assertEqual(result["tables"][1]["teds"],0)
        totals = local.summary([result])[0]
        self.assertEqual((totals["teds"],totals["teds_structure"],totals["recall"]),(.5,.5,.5))
        self.assertEqual(totals["f1"],2/3)
        self.assertEqual(totals["cer"],.5)

    def test_column_body_and_combined_names(self):
        sheet = Workbook().active
        edge = Side(style="thin")
        sheet["A1"].border = Border(top=edge,bottom=edge,left=edge,right=edge)
        sheet["A2"] = "正文"
        sheet["A3"].border = Border(bottom=edge,left=edge,right=edge)
        sheet["A4"] = "页脚"
        self.assertEqual(local.exported_regions(sheet,"column_table"),[(1,1,3,1)])
        table = dict(fields={"E10":"姓名"},values={"C10":"班","D10":"长：","E10":"甲"})
        pred = dict(values={"C10":"班长：乙","C11":"班长：甲"})
        self.assertEqual(local.field_prediction(table,"E10",pred),("C10","乙"))
        self.assertEqual(local.field_prediction(table,"E10",{}),("E10",""))

    def test_blank_page(self):
        page = dict(side="S",group="其他文字页",reason="空白",blocks=[],tables=[])
        item = dict(id="blank",source="blank",pdf_page=None,review=dict(pages=[page]))
        result = local.score(item,self.folder,"误检",{"S":[]},self.engine)
        self.assertTrue(result["blank_false_positive"])
        totals = local.summary([result])[0]
        self.assertIsNone(totals["cer"])
        self.assertIsNone(totals["teds"])

    def test_sources_page_and_hash(self):
        path = self.folder/"input/test.pdf"
        path.parent.mkdir()
        with pymupdf.open() as document:
            document.new_page()
            document.save(path)
        item = dict(id="p",source="input/test.pdf",pdf_page=1,source_sha256=local.cc.sha256(path),pilot=True)
        manifest = self.folder/"drilling_sources_test.json"
        with patch.object(local,"ROOT",self.folder):
            for page in [1,0,2]:
                item["pdf_page"] = page
                local.save(manifest,dict(schema="drilling_sources_test",page_index_base=1,items=[item]))
                if page==1:
                    self.assertEqual(local.sources("test","pilot"),[item])
                else:
                    self.assertRaises(ValueError,local.sources,"test","pilot")
            item["pdf_page"] = 1
            local.save(manifest,dict(schema="drilling_sources_test",page_index_base=1,items=[item]))
            path.write_bytes(b"changed")
            self.assertRaisesRegex(ValueError,"哈希",local.sources,"test","pilot")

    def test_review_and_freeze(self):
        snap = dict(id="p",source="test",pdf_page=None,source_sha256="hash",preview_size=[100,100])
        preview = self.folder/"previews/p.png"
        preview.parent.mkdir()
        preview.write_bytes(b"data")
        snap["preview_sha256"] = local.cc.sha256(preview)
        local.save(self.folder/"sources.json",dict(items=[snap]))
        book = Workbook()
        book.active.title = "说明"
        for i,value in zip((1,2,3,11,12),("p","test","照片","hash",snap["preview_sha256"])):
            book.active[f"B{i}"] = value
        page = book.create_sheet("页面")
        page.append(["header"]*11)
        page.append(["S","1","0,0,100,100","文字","其他文字页","doc","手写","draft","审核","2026-01-01",None])
        block = book.create_sheet("文本块")
        block.append(["header"]*8)
        block.append(["S","1","文字","文字","reviewed",None,"0,0,100,100",None])
        book.create_sheet("疑难与复核")
        path = self.folder/"annotations/p.xlsx"
        path.parent.mkdir()
        book.save(path)
        self.assertRaisesRegex(ValueError,"待核验",local.validate,self.folder,[snap],"pilot",True)
        page["H2"] = "reviewed"
        block["D2"] = "=1+1"
        book.save(path)
        self.assertRaisesRegex(ValueError,"仅接受文本",local.validate,self.folder,[snap],"pilot",True)
        block["D2"] = "文字"
        book.save(path)
        local.validate(self.folder,[snap],"pilot",True)
        local.validate(self.folder,[snap],"pilot")
        (self.folder/"labels/p/S.txt").write_text("changed",encoding="utf8")
        self.assertRaisesRegex(ValueError,"标签变化",local.validate,self.folder,[snap],"pilot")

    def test_resume(self):
        target = self.folder/"run"
        local.check_resume(target,{"version":1},False)
        local.check_resume(target,{"version":1},True)
        self.assertRaises(ValueError,local.check_resume,target,{"version":2},True)
        local.save(target/"report.json",{})
        self.assertRaises(ValueError,local.check_resume,target,{"version":1},True)
