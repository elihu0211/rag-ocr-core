# 辨字

呼叫端查整份 PDF 讀取、整頁辨字、固定版面表單、串流切塊、Office 表格切片與評分。字框換算見 [PDF](pdf.md)，接到 Docling 見 [Docling 外掛](docling-ocr.md)。extra 見 [依賴](packaging.md)。

`OcrEngine.recognize` 吃 BGR 影像，回 `OcrPage`（`texts`、`scores`、`word_results`、`line_boxes` 逐行對齊）。`OcrEngine`、`OcrPage`、`create_ocr_engine` 不載入 `rapidocr`；`RapidOcrEngine.recognize` 才載入模型。整頁偵測預設 `ppocrv6_small`，框的信心門檻 `det_box_thresh` 是 0.3，外擴倍率 `unclip_ratio` 是 1.6。同一列重疊而左右排反的相鄰兩行由 `reading_order` 對調。裁下單格的 `cell_engine` 用 `ppocrv5_mobile`。辨識是 PP-OCRv6 small，推論是 ONNX Runtime。

| 進入點 | 行為 | extra |
|---|---|---|
| `create_ocr_engine` | 建內建的本機引擎，`kind` 只有 `"rapidocr"` | `ocr`（呼叫 `recognize` 時） |
| `RapidOcrConfig.banned_chars` | 限定解碼：呼叫端傳入的禁字在辨識模型的計算圖裡歸零 | `ocr` |
| `keep_line` | 含漢字的行保留；非漢字行要達到信心門檻（預設 0.6） | 無 |
| `align` | 掃描頁對空白表；相符特徵點少於 30 拋 `AlignmentError` | `form` |
| `read_cells` | 一格一格辨；格子置中墊到 736 px | `form` |
| `render_pages` | PDF 逐頁渲染成 BGR 影像，供 `read_cells` | `form` |
| `DocumentReader.read` | 整份 PDF 逐頁回 `PageReading` | `docling`，另裝完整的 `docling` |
| `OnnxDocumentReader.read` | 以純 CPU ONNX 管線逐頁回 `PageReading`（不依賴 Docling／PyTorch） | `layout` |
| `PageLayout` 與其框 | 一頁的閱讀順序、區塊框、表格格子框、辨字結果 | 無 |
| `TableStructure` | 表格結構。預設 `ACCURATE`（TableFormer accurate）；`HIGH` 是只認表的 granite-vision，生成長度沒有上限 | 無 |
| `build_converter` | 一段頁用的 Docling converter：外部外掛、預設 TableFormer accurate、CPU | `docling` |
| `docling_layout.parse_page_range` | 以 Docling 轉第 *first*～*last* 頁，只交框；`ocr_engine` 必填 | `docling`，另裝完整的 `docling` |
| `OnnxLayoutEngine.analyze_image` | 單頁 BGR 影像的純 CPU ONNX 版面偵測與表格結構還原（`pp_doc_layoutv3`＋`slanet_plus`） | `layout` |
| `onnx_layout.parse_page_range` | 以純 CPU ONNX 管線轉第 *first*～*last* 頁，回 `PageLayout`；`ocr_engine` 必填 | `layout` |
| `chunker.StreamingChunker` | 逐頁把版面框與逐字序列切成 `ChunkDraft`，跨頁狀態 `ChunkerCarry` 可序列化 | 無 |
| `chunker.visual_drafts`、`visual_pieces` | 視覺轉寫文字切成不超過上限的片段（或切片） | 無 |
| `chunker.is_empty_table` | 偵測到表格框卻沒有任何格子 | 無 |
| `office_table.grid_rows` | Docling `TableItem`（`.docx`／`.pptx`）→ 逐列儲存格文字；橫向合併留一份，直向合併逐列保留 | 無；轉檔另裝完整的 `docling` |
| `office_table.table_chunks` | 表名、頁碼（沒有分頁給 None）與逐列文字 → 整表切片文字，切法同下方「串流切塊」的表格 | 無 |
| `char_accuracy` | 字元正確率；答案逐行比對，不受讀序影響 | 無 |
| `field_outcome` | 欄位值分成對、會攔下、未攔下 | 無 |

`Cell.name` 的語意與值的清洗在呼叫端。`form` 直接 import `cv2`。

## 一段頁的版面

`layout` 只有框，不依賴推論套件。既有 `docling_layout.parse_page_range` 與純 CPU ONNX 的 `onnx_layout.parse_page_range` 皆回傳相同的 `PageLayout`：文字不取模型文字欄位，呼叫端用逐字序列填內文；表名是例外，取 `caption`。辨字引擎 `ocr_engine` 必填，由呼叫端建：任何符合 `OcrEngine` 的實作，本機的是 `create_ocr_engine()`（不含禁字）。

Docling 管線：

```python
from pathlib import Path

from rag_ocr_core.ingest.docling_layout import build_converter, parse_page_range
from rag_ocr_core.ingest.ocr import create_ocr_engine

converter = build_converter()
ocr_engine = create_ocr_engine()
pages = parse_page_range(converter, Path("scan.pdf"), 1, 8, frozenset({3, 4}), ocr_engine=ocr_engine)
```

只要有一頁沒轉成功就拋 `docling.exceptions.ConversionError`，訊息帶 Docling 回報的錯誤，不回傳缺頁的版面。Docling 的 `raises_on_error=True` 只在每一頁都失敗時拋錯；某個階段（例如辨字引擎的 `recognize`）對部分頁拋錯時，它把同一批的頁從結果拿掉、狀態記成 `partial_success` 照樣回傳，這種情況由 `parse_page_range` 改成拋錯。

純 CPU ONNX 管線（`layout` extra，僅依賴 `onnxruntime`，不引入 PyTorch、PaddlePaddle 或 AGPL 套件／權重）：

```python
from pathlib import Path

from rag_ocr_core.ingest.ocr import create_ocr_engine
from rag_ocr_core.ingest.onnx_layout import OnnxLayoutEngine, parse_page_range

engine = OnnxLayoutEngine()
ocr_engine = create_ocr_engine()
pages = parse_page_range(engine, Path("scan.pdf"), 1, 8, frozenset({3, 4}), ocr_engine=ocr_engine)
```

- 版面預設 `OnnxLayoutModel.PP_DOC_LAYOUTV3`（Apache-2.0，25 類中英文版面與印章標籤、內建閱讀順序）；另有 `PP_DOC_LAYOUTV2` 與輕量 `PP_LAYOUT_CDLA`（由遞迴 XY-cut 補排閱讀順序）。上游 `rapid-layout` 另含的 `doclayout_*` ONNX 權重標示為 AGPL-3.0，故不納入列舉。
- 表格預設 `OnnxTableModel.SLANET_PLUS`（Apache-2.0，支援有線、無線與跨欄表格；`rapid-table` 的 `unitable` 依賴 `torch`，故不納入）。
- `OnnxLayoutConfig.layout_model_path`／`table_model_path` 可指到本地預先下載的 ONNX 檔，供無對外連線的環境使用。

兩條管線的 `parse_page_range` 都會處理內容橫放的辨字頁（`ingest.upright`）：

- 對象：大部分的字由下往上排、頁面要順時針再轉 90 度才正的頁，常見於裝訂成直式冊子的橫式表格。RapidOCR 裁下直行時一律逆時針轉 90 度，這種頁的字因此上下顛倒，認出來是碎片。
- 判斷：直的文字行總長超過橫的，才把單頁副本轉正再讀一次；可讀字量（字數乘信心分數）超過原本的 1.3 倍才採用。其他頁不多花時間，候選頁多一次版面分析與辨字。
- 結果：`PageLayout.content_turn` 是 90，其他頁是 0。頁碼、版面框、表格格子、行框與字框都已換回原頁座標，閱讀順序與表格的列、欄是轉正後的。把頁面影像交給人或視覺模型看時，再順時針轉 `content_turn` 度。
- 不處理：直書，以及字由上往下排的橫放頁。引擎裁下就讀得出來，兩者的行框與辨字結果又分不出差別，所以版面維持原樣。`ingest.document` 的整份讀取也不轉正。

## 串流切塊

`ingest.chunker` 吃一頁的 `PageLayout` 與該頁逐字序列，回這頁切完的 `ChunkDraft`：平切、整表與跨頁表、脈絡標頭、逐行座標。版面框要先換成與字框相同的使用者空間，並填上 `page_box`。

呼叫端提供三個函式：

| 參數 | 型別 | 內容 |
|---|---|---|
| `partition` | `Partition` | 把一頁的字分進各個框，通常是 `pdf.glyphs.partition_glyphs`（`pdf` extra） |
| `heading_of` | `HeadingOf` | `(標籤, 文字, 版面層級)` → `Heading(title, level, numbered)` 或 None |
| `visual_kind_of` | `VisualKindOf` | 視覺轉寫文字 → 種類字串；認不出回空字串 |

```python
from rag_ocr_core.ingest.chunker import ChunkerCarry, Heading, StreamingChunker
from rag_ocr_core.pdf.glyphs import partition_glyphs


def heading_of(label: str, text: str, level: int) -> Heading | None:
    if label not in ("title", "section_header"):
        return None
    return Heading(text.strip(), level, numbered=False)


chunker = StreamingChunker(partition_glyphs, heading_of=heading_of, visual_kind_of=lambda _: "")
drafts = []
for layout, glyphs in pages:
    drafts += chunker.add_page(layout, glyphs)
    state = chunker.carry.to_json()  # 中斷後以 ChunkerCarry.from_json(state) 接續
drafts += chunker.finish()
```

- 單片上限預設 `FLAT_MAX_CHARS`／`TABLE_MAX_CHARS`，建構時可用 `flat_max_chars`／`table_max_chars` 覆寫。
- 表格超過上限時依列分段，每段重複標題與表頭。有一列連同標題、表頭仍放不進一片，這張表就改成：
  - 放不下的列切段，先在格與格之間切，一格自己放不下才在句末、子句或空白處切。
  - 標題加重複的表頭超過上限三分之一時，表頭每格截短，全文只在第一次出現的那一片。
  - 切到不同片的格，`positions` 用該段逐行的字外框，每個字只屬於一片。
- `add_page` 的 `visuals` 是 `layout.items` 索引 → 轉寫文字（或 `(文字, 裁圖雜湊)`），另成切片插在閱讀順序的位置。
- `carry.to_json()` 的鍵名與形狀是持久化格式：解析到一半的文件靠它在換版後接續，改形狀要讓舊狀態仍讀得回來。

## 整份 PDF

```python
from pathlib import Path

from rag_ocr_core.ingest.document import DocumentReader

reader = DocumentReader(min_score=0.8)
for page in reader.read(Path("scan.pdf"), pages=range(1, 4)):
    print(page.markdown)
    print(page.low_confidence, page.unread, page.failure)  # 交人工覆核
```

`DocumentReader` 逐頁用 `page_has_usable_text` 決定要不要辨字，文字層超量的頁先點陣化。載一次模型、讀多份檔，不可並行呼叫。表格與 `build_converter` 相同，預設 `TableStructure.ACCURATE`；要只認表的 granite-vision 就傳 `table=TableStructure.HIGH`。

不依賴 Docling／PyTorch 的純 CPU ONNX 環境可改用 `OnnxDocumentReader`（`layout` extra），介面同為 `.read(source, pages=...) -> Iterator[PageReading]`：

```python
from pathlib import Path

from rag_ocr_core.ingest.document import OnnxDocumentReader

reader = OnnxDocumentReader(min_score=0.8)
for page in reader.read(Path("scan.pdf"), pages=range(1, 4)):
    print(page.markdown)
    print(page.low_confidence, page.unread)  # 交人工覆核
```
