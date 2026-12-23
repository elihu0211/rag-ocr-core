"""RAG 收斂：精排後的候選怎麼合併、過濾、去重、截斷。

篩選只看分數與文字重疊程度。比對身分的排除（黑名單、特定內容類別）是呼叫端的策略，在呼叫前後自己做。

「近乎重複」＝去掉空白後的字元 n-gram 重疊係數（交集／較小集合）達門檻，門檻由呼叫端決定。用兩次：

- 攤平分身：純文字解析會把表格攤平成沒有表頭的正文切塊，入庫時另有一份保留表頭的表格切塊
  （`rag_ocr_core.common.table_chunk_format`）。攤平那份換成表格切塊。
- 罐頭段落：範本化文件的同一段話被多個切塊各自命中、分數幾乎相同，分數門檻濾不掉，只留名次最前那筆。
  例外是逐條列出的規格：同一份文件裡各條的句子幾乎一樣，差別只在條目名稱與數值，丟掉的正是另一條的答案。
  呼叫端給得出條目（`ChunkAccess.entry`）時，同文件、條目不同的兩筆不比重疊。
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from rag_ocr_core.common.table_chunk_format import table_chunk_source_text
from rag_ocr_core.rag.rerank import RerankResult, filter_by_rerank_score

#: 重疊比對的 n-gram 長度。要抓的是長段落級的重複；太短的 n-gram 在中文裡碰撞率高，同主題就被判成重複。
NGRAM_SIZE: Final = 10

# 目錄項目＝點線引導符（4 個以上的點、間隔號或刪節號，點間可夾空白）後接頁碼（`2-13`、`15`、`iii`）。
# 只看版面特徵：正文偶有省略號，但不會後接頁碼、也不會連續多筆。
_TOC_ENTRY = re.compile(r"(?:[.．·…]\s?){4,}\s*(?:[0-9]+(?:[-–－][0-9]+)?|[ivxIVX]+)(?![0-9A-Za-z])")


def is_table_of_contents_chunk(text: str, *, min_entries: int = 3) -> bool:
    """目錄、表目錄、圖目錄片段。它不陳述事實、用詞卻與正文高度重疊，分數常高過內文，不該進精排。

    少於 *min_entries* 筆視為正文偶發的引導符。
    """
    return len(_TOC_ENTRY.findall(text)) >= min_entries


def char_ngrams(text: str, ngram_size: int = NGRAM_SIZE) -> set[str]:
    """去掉空白後的字元 n-gram 集合；比 n 短的非空字串整串當一個。"""
    compact = "".join(text.split())
    if len(compact) < ngram_size:
        return {compact} if compact else set()
    return {compact[i : i + ngram_size] for i in range(len(compact) - ngram_size + 1)}


def overlap_coefficient(a: set[str], b: set[str]) -> float:
    """交集大小／較小集合大小；任一為空回 0。

    不用 Jaccard：較短者幾乎完全被較長者涵蓋就是重複，Jaccard 會被聯集稀釋。
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def dedupe_by_text_overlap[T](
    items: Sequence[T],
    *,
    text_key: Callable[[T], str],
    overlap_threshold: float,
    ngram_size: int = NGRAM_SIZE,
    comparable: Callable[[T, T], bool] | None = None,
) -> list[T]:
    """依序保留候選，丟掉與任一已保留者近乎重複的。*items* 須已依相關性遞減排好。

    *comparable* 限定哪兩筆才比重疊；不給就全部互比。
    """
    kept: list[tuple[T, set[str]]] = []
    for item in items:
        grams = char_ngrams(text_key(item), ngram_size)
        if grams and any(
            overlap_coefficient(grams, other_grams) >= overlap_threshold
            for other, other_grams in kept
            if comparable is None or comparable(item, other)
        ):
            continue
        kept.append((item, grams))
    return [item for item, _ in kept]


def _no_entry(_candidate: object) -> str:
    return ""


@dataclass(frozen=True, slots=True)
class ChunkAccess[T]:
    """從呼叫端的候選型別讀出收斂要用的欄位。"""

    chunk_id: Callable[[T], str]
    doc_key: Callable[[T], str]
    text: Callable[[T], str]
    is_table: Callable[[T], bool]
    entry: Callable[[T], str] = _no_entry
    """候選屬於文件裡的哪一條（逐條列出的規格、款項）；分不出來回空字串，照常互比。"""

    def same_entry(self, a: T, b: T) -> bool:
        """兩筆是否可能在講同一條：不同文件、或任一筆分不出條目，都算可能。"""
        if self.doc_key(a) != self.doc_key(b):
            return True
        entry_a, entry_b = self.entry(a), self.entry(b)
        return not entry_a or not entry_b or entry_a == entry_b


def fold_flattened_tables[T](
    scored: Sequence[tuple[T, float]],
    *,
    access: ChunkAccess[T],
    overlap_threshold: float,
) -> list[tuple[T, float]]:
    """把攤平的表格文字換成同文件的表格切塊，沿用它的名次與分數；同一切塊只出現一次。

    *scored* 須依名次排好。分身取重疊最高的表格切塊（同分取先出現者）；夾著表格以外段落的攤平切塊
    重疊程度不到門檻，原樣保留。
    """
    tables: dict[str, list[tuple[T, set[str]]]] = {}
    for candidate, _ in scored:
        if access.is_table(candidate):
            # 標題與註記不在原檔裡，留著只會壓低重疊程度。
            grams = char_ngrams(table_chunk_source_text(access.text(candidate)))
            tables.setdefault(access.doc_key(candidate), []).append((candidate, grams))
    if not tables:
        return list(scored)

    def table_or_self(candidate: T) -> T:
        same_doc = None if access.is_table(candidate) else tables.get(access.doc_key(candidate))
        if not same_doc:
            return candidate
        grams = char_ngrams(access.text(candidate))
        overlap, table = max(((overlap_coefficient(grams, g), t) for t, g in same_doc), key=lambda pair: pair[0])
        return table if overlap >= overlap_threshold else candidate

    placed: set[str] = set()
    folded: list[tuple[T, float]] = []
    for candidate, score in scored:
        target = table_or_self(candidate)
        if (key := access.chunk_id(target)) not in placed:
            placed.add(key)
            folded.append((target, score))
    return folded


@dataclass(frozen=True, slots=True)
class Convergence[T]:
    """`converge` 的結果。後四個欄位是各步之後的筆數，供日誌用。"""

    kept: list[tuple[T, float]]
    """依名次排列的（候選, 分數），已截 top-k。"""
    reranked: bool
    scored: int
    folded: int
    above_threshold: int
    deduped: int


def converge[T](
    candidates: Sequence[T],
    ranked: Sequence[RerankResult] | None,
    *,
    access: ChunkAccess[T],
    hybrid_score: Callable[[T], float],
    top_k: int,
    hybrid_min_score: float,
    rerank_min_score: float,
    overlap_threshold: float,
) -> Convergence[T]:
    """精排後的收斂：依分數排序 → 攤平切塊換成表格切塊 → 分數門檻 → 去重 → 截 top-k。

    *ranked* 的 index 指向 *candidates*；None＝精排不可用，改用 hybrid 分數與門檻、保持 *candidates* 的順序、不去重。
    換表格在門檻之前做：表格切塊自己的分數可能低於門檻。截斷放最後：hybrid 排在後面、精排認為更相關的
    內容才有機會提上來。同分以 chunk_id 定序，因為精排服務的回傳順序不保證穩定。
    """
    reranked = ranked is not None
    if ranked is None:
        scored = [(c, hybrid_score(c)) for c in candidates]
        min_score = hybrid_min_score
    else:
        scored = filter_by_rerank_score(candidates, ranked, tau=float("-inf"), tiebreak_key=access.chunk_id)
        min_score = rerank_min_score

    folded = fold_flattened_tables(scored, access=access, overlap_threshold=overlap_threshold)
    above = [(c, s) for c, s in folded if s >= min_score]
    deduped = above
    if reranked:
        deduped = dedupe_by_text_overlap(
            above,
            text_key=lambda pair: access.text(pair[0]),
            overlap_threshold=overlap_threshold,
            comparable=lambda a, b: access.same_entry(a[0], b[0]),
        )
    return Convergence(
        kept=deduped[:top_k],
        reranked=reranked,
        scored=len(scored),
        folded=len(folded),
        above_threshold=len(above),
        deduped=len(deduped),
    )
