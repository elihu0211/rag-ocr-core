# rag-ocr-core — agent guidance

規格在 `docs/`，索引是 `README.md`。依賴端以 git tag 鎖版引用。本倉**公開**，不收單一專案的領域知識。

## 依賴方向（沒有工具守門，靠 review）

- `common` 不 import 其他子套件。
- `rag`、`pdf` 可 import `common`；兩者不互相 import，也不 import `ingest`。
- `ingest` 可 import `common`、`pdf`。
- 碰 I/O 的實作（HTTP client、Postgres 字面格式化等）放 `rag/adapters/`（有第一個實作時才建）；`rag/` 其餘模組是純函式與值型別。

## 範圍

- 收 RAG 排序、PDF 文字幾何、整頁辨字會共用的程式；業務詞彙、地區用字與專案專屬資料留在依賴端。完成態的保留清單在 `docs/architecture.md`。
- 測試只用合成測資；綁客戶資料的評測與業務門檻留在依賴端。

## 不變量：篩選只看分數與重疊率

`rag/` 的篩選、排序、去重函式只接受分數與文字重疊率（及其推導值）作訊號。id 白名單或黑名單、同義詞表、LLM 判定結果這類比對身分的排除，是依賴端在呼叫前後做的策略：它綁著特定資料集，放進這裡會隨 tag 傳給所有依賴端。`ChunkAccess` 的 `doc_key` 與 `entry` 不在此列：它們只限定哪兩筆拿來比重疊，不據此排除任何候選。

## 程式慣例

- CI 跑 `ruff check`、`ruff format --check`、`mypy`（strict，只查 `src/`）、`pytest`。
- 私有名稱以底線開頭，不寫 `__all__`。
- 註解寫理由與取值量級，不複述程式。
- clone 後跑一次 `lefthook install`：之後拉取、切分支、建 worktree 都自動 `uv sync`。

## 版本與發布

semver tag（`vX.Y.Z`）；不上 PyPI／GitHub Packages，除非出現需要 `pip install` 的外部消費者。

## 從依賴端搬程式進來

逐檔搬，每支在依賴端跑完整測試才算完成。直接改呼叫端 import，不留轉發殼：facade 會讓依賴端的 import-linter 看不到真實依賴。

搬入前去客戶化，搬完 `grep -rn -i` 掃專案代號、客戶與領域詞：

- 註解只留門檻取值的道理與量級；實測出處（文件名稱與類型、份數、頁數、日期、環境名稱）刪掉。
- 取自真實文件的內文、表格列、案號、地址與亂碼頁，換成同字元類別的合成字串。
