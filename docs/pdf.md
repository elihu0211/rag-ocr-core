# PDF

呼叫端決定一頁抽字或辨字，並取字框。頁碼 1 起算。辨字引擎見 [辨字](ingest.md)，外掛接線見 [Docling 外掛](docling-ocr.md)。套件邊界見 [架構](architecture.md)。

```mermaid
---
config:
  look: neo
  flowchart:
    curve: basis
    nodeSpacing: 28
    rankSpacing: 46
---
flowchart TB
    Page["PdfPage"] --> Usable{"page_has_usable_text"}
    Usable -->|"否"| Raster["rasterize_pages"]
    Usable -->|"是"| Overloaded{"text_layer_overloaded"}
    Overloaded -->|"是"| Raster
    Overloaded -->|"否"| Layer["text_layer_glyphs"]
    Raster --> Engine["OcrEngine.recognize"]
    Engine --> OcrGlyphs["ocr_glyphs"]
    Layer --> Region["partition_glyphs"]
    OcrGlyphs --> Region
    Region --> Runs["line_runs"]
```

| 函式 | 行為 | extra |
|---|---|---|
| `page_has_usable_text` | 該頁文字層可直接取字；沒有字、亂碼、大圖配零星字、向量路徑字、超量文字層都算不可用 | `pdf` |
| `text_layer_overloaded` | 內容流塞了整份文件的文字，看得見的字只占其中一部分 | `pdf` |
| `object_box` | 圖片或路徑畫在頁面上的外框，使用者空間；Form XObject 裡的物件已套上外層的縮放與平移 | `pdf` |
| `rasterize_pages` | 指定頁換成同尺寸灰階 JPEG 點陣頁，其餘頁原樣寫出 | `pdf` |
| `text_layer_glyphs` | pdfium 逐字 unicode 與緊框，使用者空間，不受 crop box 與 `/Rotate` 影響 | `pdf` |
| `ocr_glyphs` | RapidOCR 單字框由像素換回使用者空間 | `pdf` |
| `partition_glyphs` | 把一頁的字分進多個框，每個字至多歸一個 | `pdf` |
| `GlyphText`、`Glyph` | 帶逐字座標的文字（`glyph_text`） | 無 |
| `line_groups`、`separable_glyphs` | 字框併行（`line_grouping`） | 無 |
| `line_runs`、`region_run`、`sentence_rects` | `GlyphText` 到 `LineRun`，再切句子矩形 | 無 |
| `detect_repeated_furniture` | 多頁頁緣帶裡重複的頁首頁尾 | `pdf` |
