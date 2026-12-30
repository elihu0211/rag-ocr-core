# common

呼叫端查寫入端與讀取端共用的格式。表格切塊被 [檢索](rag.md) 的收斂使用，句界被 [串流切塊](ingest.md) 使用。套件邊界見 [架構](architecture.md)。

| 模組 | 進入點 | 行為 |
|---|---|---|
| `table_chunk_format` | `split_table`、`table_chunk_text`、`is_table_chunk` | `【表格】` 切塊的標題、列與原文對照；`split_table` 把整張表切成不超過上限的切片，並標出每段文字出自哪一格 |
| `sentence_boundaries` | `sentence_ends`、`clause_ends`、`cut_position`、`SENTENCE_END`、`CLAUSE_END`、`TRAILING_CLOSERS` | 全形標點的句界與子句界；切塊切點與呼叫端的引用編句用同一組 |
| `markdown_headings` | `markdown_heading_line_numbers`、`strip_markdown_headings` | CommonMark 認 ATX／setext 標題。取行號，或剝掉整行。解析失敗時行號回空、剝除原樣回傳 |
| `index_text` | `collapse_cjk_spacing`、`compose_context_header`、`embed_input` | 編碼輸入正規化：消去相鄰中文字間空白、前綴檔名主幹、保留標頭與內文之間的換行；不動原文 |
