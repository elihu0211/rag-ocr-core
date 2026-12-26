# 架構

呼叫端查套件邊界與 import 方向。進入點分別在 [PDF](pdf.md)、[檢索](rag.md)、[辨字](ingest.md)、[Docling 外掛](docling-ocr.md)、[common](common.md)。執行期套件見 [依賴](packaging.md)。

箭頭是 import 方向。`rag` 與 `pdf` 互不 import，`ingest` 不 import `rag`。

```mermaid
---
config:
  look: neo
  flowchart:
    curve: basis
    nodeSpacing: 28
    rankSpacing: 46
---
flowchart LR
    subgraph Host["呼叫端"]
        direction TB
        App["應用"]
        Adapter["I/O adapter"]
    end

    subgraph Ingest["ingest"]
        direction TB
        Document["document"]
        Layout["layout"]
        DoclingLayout["docling_layout"]
        OnnxLayout["onnx_layout"]
        Upright["upright"]
        DoclingOcr["docling_ocr"]
        Form["form"]
        Chunker["chunker"]
        OfficeTable["office_table"]
        Ocr["ocr"]
        Accuracy["accuracy"]
    end

    subgraph Pdf["pdf"]
        direction TB
        TextLayer["text_layer"]
        PageObjects["page_objects"]
        Glyphs["glyphs"]
        Box["box"]
        GlyphText["glyph_text"]
        Grouping["line_grouping"]
        Runs["line_runs"]
        Raster["rasterize"]
        Furniture["page_furniture"]
    end

    subgraph Rag["rag"]
        direction TB
        Fusion["fusion"]
        Rerank["rerank"]
        Selection["selection"]
        Pipeline["pipeline"]
        Ports["ports"]
        Metrics["metrics"]
        Store["kb_store"]
    end

    subgraph Common["common"]
        direction TB
        TableFmt["table_chunk_format"]
        Markdown["markdown_headings"]
        Boundaries["sentence_boundaries"]
        IndexText["index_text"]
    end

    Host --> Ingest
    Host --> Pdf
    Host --> Rag
    Ingest --> Pdf
    Ingest --> Common
    Pdf --> Common
    Rag --> Common

    style Host fill:transparent,stroke:#D97706,stroke-width:1.5px
    style Ingest fill:transparent,stroke:#7C3AED,stroke-width:1.5px
    style Pdf fill:transparent,stroke:#2563EB,stroke-width:1.5px
    style Rag fill:transparent,stroke:#059669,stroke-width:1.5px
    style Common fill:transparent,stroke:#64748B,stroke-width:1.5px
```

| 套件 | 模組 | 可 import | 執行期依賴 |
|---|---|---|---|
| `rag_ocr_core.common` | `table_chunk_format`、`markdown_headings`、`sentence_boundaries`、`index_text` | 無 | `markdown-it-py`（`markdown_headings`） |
| `rag_ocr_core.rag` | `fusion`、`rerank`、`selection`、`pipeline`、`ports`、`metrics`、`kb_store` | `common` | 無 |
| `rag_ocr_core.pdf` | `box`、`glyph_text`、`line_grouping`、`line_runs`、`text_layer`、`page_objects`、`glyphs`、`rasterize`、`page_furniture` | `common` | `pdf` extra；前四個模組除外 |
| `rag_ocr_core.ingest` | `ocr`、`document`、`layout`、`docling_layout`、`onnx_layout`、`upright`、`form`、`docling_ocr`、`accuracy`、`chunker`、`office_table` | `common`、`pdf` | 見 [依賴](packaging.md) |

## 呼叫端保留

完成態仍留在呼叫端。公開庫不收單一專案的領域知識、地區用字，也不放碰 I/O 的實作。

| 留在呼叫端 | 理由 |
|---|---|
| 地區用字、禁字表 | 綁一個地區的用字政策，不是辨字引擎 |
| 嵌入與精排的 HTTP 客戶端 | `KbChunkEncoderPort` 只是契約；客戶端是 I/O |
| 資料庫、召回 SQL、檢查點、worker 行程 | 綁呼叫端的儲存與部署 |
| 視覺模型轉寫與種類標記、預算、題型過濾、門檻、題庫 | 產品策略與客戶資料。切塊器收呼叫端傳入的 `VisualKindOf` |
| Office 檔的轉檔與切片組裝、問答檔的組裝 | 綁呼叫端的切片型別與流程。整表分段用 `office_table` |
| 逐行座標的持久化 | `rag` 不 import `pdf`；欄位形狀由呼叫端的資料庫決定 |
| 標題層級規則 | 切塊器收呼叫端傳入的 `HeadingOf`。公文編號這類規則不進本套件 |

`DocumentReader` 逐頁讀出，並標出要覆核的低信心行與沒有字的區塊。它不切塊；切塊是 `chunker`。`DocumentReader` 與 `build_converter` 的表格預設是 `TableStructure.ACCURATE`。
