import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";
import fs from "node:fs/promises";
import path from "node:path";

const specs = JSON.parse(await fs.readFile(process.argv[2], "utf8"));
for (const {file, sheets, verify} of specs) {
  const wb = Workbook.create({defaultFont:"Helvetica Neue"});
  for (const spec of sheets) {
    const sheet = wb.worksheets.add(spec.name);
    const {rows, widths, grid, merges, heights, status, link} = spec;
    const range = sheet.getRangeByIndexes(0,0,rows.length,widths.length);
    range.format.font = {name:"Helvetica Neue", size:10, color:"#19394B"};
    range.format.wrapText = true;
    range.format.verticalAlignment = "center";
    range.format.rowHeight = 32;
    if (!spec.report) range.setNumberFormat("@");
    range.values = rows;
    widths.forEach((width,i)=>sheet.getCell(0,i).format.columnWidth=width);
    for (const [row,height] of Object.entries(heights||{})) {
      sheet.getCell(Number(row)-1,0).format.rowHeight = height;
    }
    if (grid) {
      range.format.borders = {preset:"all",style:"thin",color:"#A7BCC6"};
      range.format.horizontalAlignment = "center";
      for (const address of merges) sheet.mergeCells(address);
    }
    const header = sheet.getRangeByIndexes(0,0,grid||1,widths.length);
    header.format.fill = "#174A60";
    header.format.font = {name:"Helvetica Neue",size:10,color:"#FFFFFF",bold:true};
    header.format.horizontalAlignment = "center";
    if (status) {
      const cells = sheet.getRange(status);
      cells.format.fill = "#FFF2C9";
      cells.dataValidation = {rule:{type:"list",values:["pending","draft","reviewed"]}};
    }
    if (link) {
      sheet.getRange("B4").format.font = {color:"#056B95",underline:"single"};
    }
    if (spec.report) {
      rows[0].forEach((label,i)=>{
        if (["f1","cer","teds","teds_structure","precision","recall","accuracy"].includes(label)) {
          sheet.getRangeByIndexes(1,i,rows.length-1,1).setNumberFormat("0.00%");
        }
      });
    }
    if (rows.length>8) sheet.freezePanes.freezeRows(grid||1);
  }
  wb.recalculate();
  await (await SpreadsheetFile.exportXlsx(wb)).save(file);
  const saved = await SpreadsheetFile.importXlsx(await FileBlob.load(file));
  for (const spec of sheets) {
    const sheet = saved.worksheets.getItem(spec.name);
    const cells = sheet.getRangeByIndexes(0,0,spec.rows.length,spec.widths.length);
    if (!spec.report && JSON.stringify(cells.values)!==JSON.stringify(spec.rows)) {
      throw Error("Readback mismatch "+spec.name);
    }
    if (verify) {
      const preview = await saved.render({sheetName:sheet.name,range:"A1:H8",scale:0.8,format:"png"});
      await fs.writeFile(path.join(verify,path.basename(file)+"-"+sheet.name+".png"),new Uint8Array(await preview.arrayBuffer()));
    }
  }
}
