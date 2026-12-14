# 钻探日志识别

图片默认先校验与 `templates/log/source.pdf` 的匹配情况。左右页均配准成功且表格线重合度均不低于 0.35 时，使用模板字段坐标进行 OCR 和 Excel 导出；未匹配或不存在默认模板时才使用无模板识别。表头为可编辑文字，只有草图、柱状剖面等图形使用截图。PDF 默认使用模板识别，也可通过 `--no-template` 逐页直接识别。

柱状剖面截图还必须在实际扫描页的对应表头中识别到完整的“柱状剖面”。模板字段名、表格线重合度或单独的“柱状”“剖面”均不能触发截图；未确认或表头 OCR 失败时，该列保留可编辑的正文文字。此检查只约束截图，不能证明整页与模板的字段语义匹配；版式不同的 PDF 仍需核对模板适用性。

## 环境

项目使用 `ocr_env` Python 环境和 Paddle GPU。安装依赖：

```powershell
E:\conda_envs\ocr_env\python.exe -m pip install -r requirements.txt
```

已有运行环境只需补装 Excel 依赖：

```powershell
E:\conda_envs\ocr_env\python.exe -m pip install "openpyxl>=3.1,<4"
```

## 使用

手动测试一张图片（先关闭此前打开的结果 Excel）：

```powershell
cd E:\OCR
.\run.bat --image "input\12-LZD-10\DSC03706.JPG"
Start-Process "E:\OCR\output\有模板测试\DSC03706\result.xlsx"
```

`--image` 默认自动匹配模板，控制台会明确显示是否匹配成功，并打印最终结果的绝对路径。模板匹配探测不创建输出文件夹，确定实际模式后才分类保存。若 Excel 文件被占用，程序会在 OCR 前报错，请关闭文件后重新运行。

仅在需要强制跳过模板时指定 `--no-template`：

```powershell
.\run.bat --image "input\12-LZD-10\DSC03706.JPG" --no-template
```

无模板图片的 JSON 按行保存文字，PDF 的 JSON 再按 PDF 页分组。Excel 根据文字框坐标保留相对位置；检测到完整表格时逐列识别。模板模式的 JSON 保留原表字段及内容，`ocr_details.json` 另外保留配准页的 OCR 状态和待核对字段。Excel 复用模板识别结果，`log` 模板按字段坐标排版，其他命名模板按字段导出。复杂版式和手写 OCR 仍需核对。

对于含“钻孔位置草图”等草图标题的图片，无模板模式会根据标题及下方签名栏裁剪原图，将草图嵌入 Excel 封面标题下方，同时保存 `images/sketch_01.png`。该定位适用于标题下方为草图、草图下方为签名栏的布局；其他布局需核对裁剪范围。测试命令：

```powershell
.\run.bat --image "input\12-LZD-04\DSC03650.JPG" --no-template
```

完整日志表格在无模板模式下会根据照片中的表格外框矫正透视、检测列线并逐列识别。Excel 表头由可编辑文字、边框和合并单元格组成，保留竖排标题、分组及单位，不嵌入表头截图；正文文字按原列和纵向位置填入单元格，避免列间串位。只有“柱状剖面”等图形字段裁剪后嵌入原位置，另存 `images/column_section_02.png`。OCR 仍需人工核对。复测命令：

```powershell
.\run.bat --image "input\12-LZD-04\DSC03651.JPG" --no-template
```

可用 `--template log` 或 `--template log1` 指定已配置的模板目录；也支持旧版 PDF 模板文件路径。
命名模板可用 `--rebuild-template` 重新初始化未锁定的配置。PDF 的模板识别使用 `log` 或旧版 PDF 模板路径。

```powershell
.\run.bat --image "input\12-LZD-04\DSC03651.JPG" --template log
```

识别 PDF 的所有页面，空白页或配准失败的页面会记录原因：

```powershell
.\run.bat --pdf "input\测试钻孔日志.pdf"
```

版式与模板不同的 PDF 可以逐页无模板识别。Excel 工作表按原 PDF 页码命名。对于能检测出表格线的扫描页，Excel 使用原页的行列、表头分组和合并区域安放识别文字。JSON 按原页顺序保存每页的文字行：

```powershell
.\run.bat --pdf "input\3DSSZ-5-8钻探日志_20210408203347.pdf" --no-template
```

若将 `.pdf`（含大写 `.PDF`）文件传给 `--image`，程序会自动切换到 PDF 流程，`--no-template` 同样有效。

可使用 `--template` 指定模板 PDF：

```powershell
.\run.bat --pdf "input\测试钻孔日志.pdf" --template log
```

输出固定按模式分类，同一输入重复运行会覆盖同一路径的结果，不追加测试名、版本名或时间后缀：

| 识别方式 | 默认输出目录 |
| --- | --- |
| 图片自动匹配成功，或显式指定 `--template` | `output/有模板测试/<输入文件名（不含扩展名）>/` |
| 图片自动匹配失败、默认模板不存在，或指定 `--no-template` | `output/无模板测试/<输入文件名（不含扩展名）>/` |
| PDF 输入（使用模板） | `output/有模板测试/<输入文件名（不含扩展名）>/` |
| PDF 输入（指定 `--no-template`） | `output/无模板测试/<输入文件名（不含扩展名）>/` |

通常不要传 `--output`，即可使用上述固定分类；保留该参数供显式指定其他输出位置时使用。

## 输出

| 文件 | 内容 |
| --- | --- |
| `alignment.json` | 原有配准结果；PDF 输入包含原 PDF 页码 |
| `result.json` | 模板模式按字段排列，无模板模式按原页文字行排列 |
| `result.docx` | 模板模式保留模板背景与文字框，无模板模式导出可编辑识别文本 |
| `fields.json` | 与 `result.json` 内容相同 |
| `result.xlsx` | 按表格或原页保存可编辑的识别内容 |
| `images/` | 原有配准页、叠加对比图、识别框与填充预览 |

字段内容按原有识别顺序用换行连接。数值类字段也保留 OCR 字符串，避免前导零、编号被自动改写。未识别字段保持空值。JSON 和 Excel 仅输出原表字段及内容，不增加来源、坐标、置信度、状态或说明。配准失败原因仍保存在原有的 `alignment.json` 中。

## 验证

不需要启动 OCR/GPU 的导出测试：

```powershell
E:\conda_envs\ocr_env\python.exe -m unittest discover -s tests -v
```
