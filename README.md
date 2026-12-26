# rag-ocr-core

檢索融合與收斂、PDF 文字幾何、整頁辨字、串流切塊、Docling OCR 外掛。

## 安裝

```toml
[project]
dependencies = ["rag-ocr-core"]

[tool.uv.sources]
rag-ocr-core = { git = "https://github.com/elihu0211/rag-ocr-core", tag = "vX.Y.Z" }
```

extra、本機 path 與 Python 版本見 [依賴](docs/packaging.md)。

## 架構

箭頭是 import 方向。`rag` 與 `pdf` 互不 import，`ingest` 不 import `rag`。模組表見 [架構規格](docs/architecture.md)。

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

## 規格

| 規格 | 類型 | 範圍 |
|---|---|---|
| [架構](docs/architecture.md) | 參考 | 套件分層與 import 方向 |
| [PDF](docs/pdf.md) | 參考 | 文字層預檢、字框與頁面分流 |
| [檢索](docs/rag.md) | 參考 | 融合、精排、收斂、指標與儲存契約 |
| [辨字](docs/ingest.md) | 參考 | 整份 PDF 讀取、整頁辨字、一段頁的版面框、固定版面表單、串流切塊、Office 表格切片與評分 |
| [Docling 外掛](docs/docling-ocr.md) | 參考 | entry point `rag_ocr` |
| [common](docs/common.md) | 參考 | 表格切塊格式、句界與 Markdown 標題 |
| [依賴](docs/packaging.md) | 參考 | 發行名稱、extra 與 git tag |
