# common

呼叫端查寫入端與讀取端共用的格式。表格切塊被 [檢索](rag.md) 的收斂使用，句界被 [串流切塊](ingest.md) 使用。套件邊界見 [架構](architecture.md)。

| 模組 | 進入點 | 行為 |
|---|---|---|
| `table_chunk_format` | `table_chunk_text`、`pack_table_rows`、`is_table_chunk` | `【表格】` 切塊的標題、列與原文對照 |
| `sentence_boundaries` | `sentence_ends`、`clause_ends`、`SENTENCE_END`、`CLAUSE_END`、`TRAILING_CLOSERS` | 全形標點的句界與子句界；切塊切點與呼叫端的引用編句用同一組 |
| `markdown_headings` | `extract_markdown_headings`、`markdown_heading_line_numbers`、`strip_markdown_headings` | CommonMark 認 ATX／setext 標題。抽取文字、取行號，或剝掉整行。解析失敗時抽取回空、剝除原樣回傳 |
