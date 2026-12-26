# 檢索

呼叫端查融合、精排、收斂、指標與儲存契約。篩選、排序、去重的訊號是分數與字元 n-gram 重疊係數。表格切塊格式見 [common](common.md)。套件邊界見 [架構](architecture.md)。

`RRF_K = 60`。重疊係數是交集大小除以較小集合的大小，n-gram 預設 10。

| 階段 | 進入點 | 行為 |
|---|---|---|
| 融合 | `rrf_scores` | 各通道名次從 1 起，分數 Σ w／(k + rank)；`weights` 省略時每路為 1；回傳依鍵首次出現的順序，未排序 |
| 融合 | `linear_fusion_score`、`blend_scores` | 單筆加權線性融合（`sparse_max <= 0` 時稀疏項記 0）與兩階段分數加權和 |
| 契約 | `EmbeddingPort`、`RerankPort` | 稠密嵌入與 cross-encoder 精排的結構型 `Protocol`（不含資源生命週期） |
| 管線 | `select_evidence`、`score_candidates`、`ScoredCandidates`、`EvidencePolicy`、`PipelineTrace` | 固定順序的檢索後處理：剔目錄 → 截候選池 → fail-open 精排 → `converge`；拆兩步時可用 `.without(...)`／`.merge(...)` |
| 精排 | `filter_by_rerank_score` | `RerankResult.index` 指回輸入位置；分數低於 `tau` 的捨棄；同分用 `tiebreak_key` |
| 精排 | `rerank_fail_open` | `RerankUnavailableError` 或超過 `timeout_s`（必填；另提供常數 `DEFAULT_RERANK_TIMEOUT_S = 20.0`）時回 `None` |
| 收斂 | `converge` | 精排分數排序 → `fold_flattened_tables` → τ → `dedupe_by_text_overlap` → top-k；`ranked` 為 `None` 時改走 hybrid 分數，不去重。候選欄位由 `ChunkAccess` 讀取；選填的 `entry` 回傳候選屬於文件裡哪一條，同文件、條目不同的兩筆去重時不比重疊。`entry` 與 `doc_key` 一樣只限定哪兩筆拿來比，不據此排除任何候選 |
| 目錄 | `is_table_of_contents_chunk` | 同一段內點線頁碼至少 `min_entries`（預設 3）筆 |
| 指標 | `hit_at`、`reciprocal_rank`、`mean_reciprocal_rank`、`ndcg` | 名次或增益序列算成純量 |
| 儲存 | `KbStorePort` | 合成 `KbDatasetStorePort`、`KbDocumentStorePort`、`KbChunkAdminPort`、`KbStatsPort`；另有 `KbSourceStorePort`、`KbChunkEncoderPort` |

`kb_store` 是資料集、文件、切片與原檔的值型別和 `Protocol`。檢索查詢不在這個模組。本套件目前沒有碰 I/O 的實作。

`upsert_document` 把文件與全部切片放在同一個寫入。分段寫入是 `stage_chunks` 再 `publish_staged`：暫存世代 `available` 為 false，發佈前不會被檢索到。
