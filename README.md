# 钻探日志识别

图片和 PDF 默认使用无模板识别，按原页版式导出可编辑的 Excel 表格。草图和柱状剖面等图形使用原图截图。只有在原页表头识别到完整的“柱状剖面”时才截取对应列。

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

本机日常开发和识别测试在 `E:\OCR` 进行。仅在需要上传代码时使用另建的 Git worktree。

手动测试一张图片（先关闭此前打开的结果 Excel）：

```powershell
cd E:\OCR
.\run.bat --image "input\12-LZD-10\DSC03706.JPG"
Start-Process "E:\OCR\output\无模板测试\DSC03706\result.xlsx"
```

旧命令中的 `--no-template` 仍可使用。若 Excel 文件被占用，程序会在 OCR 前报错，请关闭文件后重新运行。

对于含“钻孔位置草图”等草图标题的图片，无模板模式会根据标题及下方签名栏裁剪原图，将草图嵌入 Excel 封面标题下方，同时保存 `images/sketch_01.png`。该定位适用于标题下方为草图、草图下方为签名栏的布局；其他布局需核对裁剪范围。测试命令：

```powershell
.\run.bat --image "input\12-LZD-04\DSC03650.JPG"
```

双页里一侧是封面、另一侧是残缺表格时，程序分开处理。残缺页根据照片中可见的长直线恢复列和分区，封面根据实际识别到的表单标签区分标签与填写值。单栏正文按段落合并，其他文字页保留相对位置。回退到按文字排版时会用局部增强补查漏读，标题复识与补读值可在 Excel 批注和 `ocr_review.json` 中查看。拍摄时已经裁掉的文字无法还原。

程序分别判断双页各自的表格版式。完整日志表格根据原图外框矫正透视，沿轻微弯曲的表线恢复表头分隔和正文列，再逐列识别。当纸面边框被裁掉一侧，仍有多条表线延伸到照片边缘时，可恢复画面内的列。Excel 表头由可编辑文字、边框和合并单元格组成，保留竖排标题、分组及单位；正文文字按原列和纵向位置填入单元格。原页表头确认的“柱状剖面”裁剪后嵌入原位置，例如右页另存 `images/column_section_02.png`。标贯击数中叠写的笔迹会分行复读，待核对的内容显示黄色单元格和批注。复测命令：

```powershell
.\run.bat --image "input\12-LZD-04\DSC03651.JPG"
```

识别 PDF 的所有页面。

```powershell
.\run.bat --pdf "input\测试钻孔日志.pdf"
```

Excel 工作表按原 PDF 页码命名。对于能检测出表格线的扫描页，Excel 使用原页的行列、表头分组和合并区域安放识别文字。JSON 按原页顺序保存每页的文字行：

```powershell
.\run.bat --pdf "input\3DSSZ-5-8钻探日志_20210408203347.pdf"
```

若将 `.pdf`（含大写 `.PDF`）文件传给 `--image`，程序会自动切换到 PDF 流程，`--no-template` 同样有效。

照片和 PDF 共用识别、Excel 排版和复核逻辑。检测到完整行列时，会根据原表头选择深度、时间等数值列，按格复识低置信、格式异常或疑似漏读的位置；只有列线时按列复识能定位的内容。通用线网检测同时支持无表头、不等高行、少列表格和局部合并，宽幅表格检测通过跨中线的连续表格线避免把单张表格误切为两页。对于有明确表头、长竖线但正文缺少逐行横线的日志，优先使用按列定位手写记录的原有导出流程。Excel 黄格和批注显示需要核对的内容，候选另存 `ocr_review.json`。可疑的有效数值保留初读；漏读或格式不符的数值需要两种高置信读法一致才自动更新。

无模板输入会在分割单双页之前使用 `PP-LCNet_x1_0_doc_ori` 判断整页方向。高置信的旋转结果直接校正，中等置信的横竖旋转需得到实际文字框几何的支持。

当表格线检测或列结构恢复无法可靠识别逻辑表格时，程序使用轻量级 `SLANet_plus` 专用表格结构模型补充预测行列和合并范围，并按单元格位置与 PP-OCRv6 已识别的文字匹配。模型仅恢复到行结构时，利用多行持续出现的文字列间空隙补充列边界。模型在 CPU 上按需加载，首次需要下载权重到项目模型缓存。仅当文字布局、预测结构和文字框定位之间有足够相互支持时采用结果。`ocr_review.json` 的 `structure_method`、`orientation_angle` 记录各页实际使用的结构恢复方式和方向校正。

日志有「工作时间」下的短横线和年月日表头时，年份横跨月、日两列，正文按格复识月和日。能识别出的「班长」「记录」「机长」和「小班记录」与其姓名整段保留；有疑问的姓名在批注和 `ocr_review.json` 的 `signature_cells` 中列出。

「月日及班次时间」窄列会根据原图弯曲的两侧表格线校正裁剪范围，再分开复读斜杠两侧的日期数字、班次和时刻。未确认的部分保留候选和核对标记。

图片和 PDF 共用自适应图像增强、裁片复识、数值栏和签名复核。图像增强根据纸面亮度进行光照校正及局部对比度增强，保留原图坐标。封面等文字定位页还保留单独的局部对比度增强结果，避免光照校正影响浅色笔迹。文字检测和识别分别使用 `PP-OCRv6_medium_det` 和 `PP-OCRv6_medium_rec`。对疑似错误或漏读的文字，用同一个识别模型分别读取原始和增强裁片。两次读数一致且有检测结果支持时，才自动更正低置信度的一般文字。数值、日期和签名另按字段规则复核，有疑问时保留候选和核对标记。

Excel 批注和 `ocr_review.json` 均保留复识信息。裁片候选的 `variant` 区分原图（`original`）和增强图（`contrast`），`confidence` 记录识别置信分数。`models` 记录裁片复识、表格结构和方向校正组件的加载状态。

默认输出到 `output/无模板测试/<输入文件名（不含扩展名）>/`。同名输入会覆盖该目录中的结果文件，可用 `--output` 指定其他目录。

## 输出

| 文件 | 内容 |
| --- | --- |
| `result.json` | 图片按行保存文字，PDF 按页分组保存文字行 |
| `result.docx` | 可编辑的识别文本 |
| `fields.json` | 与 `result.json` 内容相同 |
| `result.xlsx` | 按表格或原页保存可编辑的识别内容 |
| `ocr_review.json` | 识别候选、复核记录及模型使用情况 |
| `images/` | 按需保存识别框预览、草图或柱状剖面，PDF 按页存放 |

## 验证

不需要启动 OCR/GPU 的导出测试：

```powershell
E:\conda_envs\ocr_env\python.exe -m unittest discover -s tests -v
```

## CC-OCR V2 公开数据集评测

评测入口 `benchmark.bat` 使用 [CC-OCR V2 论文](https://arxiv.org/abs/2605.03903)、[官方数据集](https://huggingface.co/datasets/Eioss/CC-OCR-V2)和[官方评分代码](https://github.com/Eioss/CC-OCR-V2)。评测调用项目实际的图像识别和 Excel 导出流程。脚本固定数据版本、官方评分代码版本、抽样种子，并记录图像和答案的校验值。

默认每类选取 10 张图片，共 30 张，包含真实拍摄的中文手写文档、中文拍摄表格和中文扫描表格。拍摄表格优先抽取带手写内容的样本。候选样本依据官方分类标注和汉字参考文本筛选。使用 `--per-group 0` 可评测所有符合条件的样本。首次执行自动下载所选图片、标准答案与评分依赖，保存在 `output/cc_ocr_v2/`。

```powershell
# 小规模验证（每类 1 张）
.\benchmark.bat --per-group 1

# 默认评测（每类 10 张）
.\benchmark.bat

# 仅下载并准备数据
.\benchmark.bat --per-group 10 --prepare-only

# 评测意外中断时，使用相同配置从已记录的样本继续
.\benchmark.bat --per-group 10 --resume
```

改进版评测可指定新的输出目录，保留原有基线并生成同一批样本的逐项对比。

```powershell
.\benchmark.bat --per-group 10 --output output\cc_ocr_v2\ppv6_n10_seed42
.\benchmark.bat --compare output\cc_ocr_v2\baseline_n10_seed42 output\cc_ocr_v2\ppv6_n10_seed42 --output output\cc_ocr_v2\ppv6_comparison_n10_seed42
```

评测结果保存在 `output/cc_ocr_v2/ppv6_n10_seed42/`。`report.xlsx` 和 `report.json` 包含分组统计、逐样本分数、耗时、模型实际使用状态及失败情况。`samples/` 中保留实际识别文件、标准答案和预测文本。每完成一个样本即更新报告。

| 指标 | 说明 |
| --- | --- |
| `micro_f1` | 论文的中文字符多重集合 F1，统计正确字符及其出现次数，忽略文字顺序（越高越好） |
| `cer` | 保留数字及标点、忽略空白并进行 NFKC 规范化后的顺序敏感字符编辑错误率（越低越好，插入过多时可能超过 100%） |
| `ned_similarity` | 归一化编辑相似度（越高越好） |
| `exact_match_rate` | 整张图像文字全部正确的比例 |
| `teds` | 作者的 HTML 表格树编辑相似度，同时评估结构和内容 |
| `teds_structure` | 仅评价表格结构的 TEDS |
| `table_detection_rate` | 成功从实际 Excel 导出识别的逻辑表格的比例 |

表格评分将 Excel 中真实的带边框表格、单元格及合并范围转换为 HTML；未恢复逻辑表格的样本计为 TEDS 0，仍使用项目识别的文本独立计算文字分数。公开评测基准衡量项目在对应公开数据集中的表现，钻探日志自身准确率需要其经核验的参考答案。
