# 依賴

呼叫端查發行名稱、extra 與 git tag 鎖版。各 extra 解鎖的模組見 [架構](architecture.md)、[PDF](pdf.md)、[辨字](ingest.md)、[Docling 外掛](docling-ocr.md)。

| | |
|---|---|
| 發行名稱 | `rag-ocr-core` |
| import | `rag_ocr_core` |
| Python | `>=3.14` |
| 發布 | git tag `vX.Y.Z` |

| extra | 解鎖 | 套件 |
|---|---|---|
| （基底） | `common`、`rag`、`pdf.box`、`pdf.glyph_text`、`pdf.line_grouping`、`pdf.line_runs`、`ingest.ocr`／`ingest.onnx_layout` 的型別與工廠、`ingest.layout`、`ingest.chunker`、`ingest.office_table`、`ingest.accuracy` | `markdown-it-py`（`common.markdown_headings`） |
| `pdf` | 其餘 `pdf` 模組、`ingest.upright` | `pypdfium2`、`pillow` |
| `ocr` | `RapidOcrEngine.recognize` | `rapidocr`、`onnxruntime`、`onnx` |
| `form` | `ingest.form` | `ocr`、`pdf`、`numpy`、`opencv-python-headless` |
| `layout` | `ingest.onnx_layout`、`OnnxDocumentReader`（純 CPU ONNX 版面與表格推論） | `ocr`、`pdf`、`rapid-layout`、`rapid-table`、`numpy`、`opencv-python-headless` |
| `docling` | Docling 外掛類別、`ingest.document`、`ingest.docling_layout` | `ocr`、`pdf`、`docling-slim`（不含 `torch`）、`pydantic` |
| `ingest` | `ocr`、`form`、`layout`、`docling` | 上面四個 extra |

`docling_layout.parse_page_range` 與 `DocumentReader.read` 用的完整 `docling`，以及 `torch` 的 index，由呼叫端宣告。`rapid-layout` 與 `rapid-table` 上游宣告 `opencv-python`；無頭容器或 CI 使用 `uv` 時可依本倉 `[tool.uv]` 的 `override-dependencies` 覆寫為僅裝 `opencv-python-headless`。

```toml
[project]
dependencies = ["rag-ocr-core"]

[tool.uv.sources]
rag-ocr-core = { git = "https://github.com/elihu0211/rag-ocr-core", tag = "vX.Y.Z" }
```

本機改這個套件時，path 指到 checkout（這段不進版控）：

```toml
[tool.uv.sources]
rag-ocr-core = { path = "/path/to/local/checkout", editable = true }
```
