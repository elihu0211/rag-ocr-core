"""RAG 檢索後證據選取管線：把固定順序的後處理封裝成單一元件。

順序固定，不可由呼叫端重排——先剔目錄、截候選池、精排（服務不可用或逾時就 fail-open 沿用原排序），
再交給 `converge`（攤平表格換成表格切塊 → 分數門檻 τ → 近乎重複去重 → 截 top-k）。

需要領域過濾或合併多批候選的呼叫端可拆成兩步：`score_candidates` → `.without(...)` / `.merge(...)`
→ `.converge(...)`；cross-encoder 對每筆候選獨立打分，先打分再過濾與先過濾再打分的結果相同。
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from rag_ocr_core.rag.ports import RerankPort
from rag_ocr_core.rag.rerank import DEFAULT_RERANK_TIMEOUT_S, RerankResult, rerank_fail_open
from rag_ocr_core.rag.selection import ChunkAccess, Convergence, converge, is_table_of_contents_chunk


def _ignore_unavailable(_exc: BaseException) -> None:
    return None


@dataclass(frozen=True, slots=True)
class EvidencePolicy:
    """一條檢索路徑的候選池大小、門檻與去重參數。

    `hybrid_min_score` 與 `rerank_min_score` 分屬不同尺度，精排不可用時才會退回前者。
    """

    candidate_pool: int
    top_k: int
    hybrid_min_score: float
    rerank_min_score: float
    dedup_overlap: float

    def __post_init__(self) -> None:
        if self.candidate_pool < 1:
            raise ValueError(f"candidate_pool must be >= 1, got {self.candidate_pool}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.candidate_pool < self.top_k:
            raise ValueError(f"candidate_pool ({self.candidate_pool}) must be >= top_k ({self.top_k})")
        if not 0.0 <= self.hybrid_min_score <= 1.0:
            raise ValueError(f"hybrid_min_score must be within [0, 1], got {self.hybrid_min_score}")
        if not 0.0 <= self.rerank_min_score <= 1.0:
            raise ValueError(f"rerank_min_score must be within [0, 1], got {self.rerank_min_score}")
        if not 0.0 < self.dedup_overlap <= 1.0:
            raise ValueError(f"dedup_overlap must be within (0, 1], got {self.dedup_overlap}")


@dataclass(frozen=True, slots=True)
class ScoredCandidates[T]:
    """打過分的候選；`ranked` 為 `None` 代表精排不可用，收斂時改用混合召回分數。"""

    candidates: tuple[T, ...]
    ranked: tuple[RerankResult, ...] | None
    input_count: int | None = None
    after_toc_filter: int | None = None

    def merge(self, other: ScoredCandidates[T]) -> ScoredCandidates[T]:
        """合併同一句問句的兩批候選。任一批沒有精排分數時整批退回混合分數，避免兩種尺度混用。"""
        candidates = (*self.candidates, *other.candidates)
        input_count = (
            self.input_count + other.input_count
            if self.input_count is not None and other.input_count is not None
            else None
        )
        after_toc = (
            self.after_toc_filter + other.after_toc_filter
            if self.after_toc_filter is not None and other.after_toc_filter is not None
            else None
        )
        if self.ranked is None or other.ranked is None:
            return ScoredCandidates(candidates, None, input_count=input_count, after_toc_filter=after_toc)
        offset = len(self.candidates)
        shifted = (RerankResult(index=r.index + offset, score=r.score) for r in other.ranked)
        return ScoredCandidates(
            candidates,
            (*self.ranked, *shifted),
            input_count=input_count,
            after_toc_filter=after_toc,
        )

    def without(self, drop: Callable[[T], bool]) -> ScoredCandidates[T]:
        """移除符合 *drop* 的候選並重排 `RerankResult.index`，保留原有分數。"""
        kept = [i for i, candidate in enumerate(self.candidates) if not drop(candidate)]
        candidates = tuple(self.candidates[i] for i in kept)
        if self.ranked is None:
            return ScoredCandidates(
                candidates,
                None,
                input_count=self.input_count,
                after_toc_filter=self.after_toc_filter,
            )
        position = {old: new for new, old in enumerate(kept)}
        remapped = tuple(
            RerankResult(index=position[r.index], score=r.score) for r in self.ranked if r.index in position
        )
        return ScoredCandidates(
            candidates,
            remapped,
            input_count=self.input_count,
            after_toc_filter=self.after_toc_filter,
        )

    def converge(
        self,
        policy: EvidencePolicy,
        *,
        access: ChunkAccess[T],
        hybrid_score: Callable[[T], float],
    ) -> Convergence[T]:
        """依 *policy* 執行固定順序收斂（換表格 → τ → 去重 → top-k）。"""
        return converge(
            self.candidates,
            self.ranked,
            access=access,
            hybrid_score=hybrid_score,
            top_k=policy.top_k,
            hybrid_min_score=policy.hybrid_min_score,
            rerank_min_score=policy.rerank_min_score,
            overlap_threshold=policy.dedup_overlap,
        )


@dataclass(frozen=True, slots=True)
class PipelineTrace:
    """管線各階段的筆數與降級狀態，供日誌與觀測使用。"""

    input_count: int
    after_toc_filter: int
    pooled: int
    reranked: bool
    scored: int
    folded: int
    above_threshold: int
    deduped: int
    kept: int


@dataclass(frozen=True, slots=True)
class EvidenceResult[T]:
    """`select_evidence` 的完整輸出。"""

    kept: tuple[tuple[T, float], ...]
    reranked: bool
    trace: PipelineTrace


def without_contents_pages[T](
    candidates: Iterable[T],
    *,
    text_key: Callable[[T], str],
    min_toc_entries: int = 3,
) -> list[T]:
    """過濾目錄頁片段：它不陳述事實，用詞卻常與正文高度重疊。"""
    return [c for c in candidates if not is_table_of_contents_chunk(text_key(c), min_entries=min_toc_entries)]


async def score_candidates[T](
    rerank: RerankPort | None,
    query: str,
    candidates: Sequence[T],
    *,
    access: ChunkAccess[T],
    policy: EvidencePolicy,
    timeout_s: float = DEFAULT_RERANK_TIMEOUT_S,
    text_for_rerank: Callable[[T], str] | None = None,
    on_unavailable: Callable[[BaseException], object] | None = None,
    min_toc_entries: int = 3,
) -> ScoredCandidates[T]:
    """剔目錄、截 `candidate_pool`，並對池內候選執行 fail-open 精排。

    *text_for_rerank* 允許呼叫端只改送進精排器的文字（例如補上條目標題），不改寫候選本身。
    """
    input_count = len(candidates)
    filtered = without_contents_pages(candidates, text_key=access.text, min_toc_entries=min_toc_entries)
    after_toc = len(filtered)
    pooled = filtered[: policy.candidate_pool]
    if not pooled:
        return ScoredCandidates((), (), input_count=input_count, after_toc_filter=after_toc)
    if rerank is None:
        return ScoredCandidates(tuple(pooled), None, input_count=input_count, after_toc_filter=after_toc)
    scorer_text = access.text if text_for_rerank is None else text_for_rerank
    ranked = await rerank_fail_open(
        rerank.rerank,
        query,
        [scorer_text(c) for c in pooled],
        timeout_s=timeout_s,
        on_unavailable=_ignore_unavailable if on_unavailable is None else on_unavailable,
    )
    return ScoredCandidates(
        tuple(pooled),
        None if ranked is None else tuple(ranked),
        input_count=input_count,
        after_toc_filter=after_toc,
    )


async def select_evidence[T](
    rerank: RerankPort | None,
    query: str,
    candidates: Sequence[T],
    *,
    access: ChunkAccess[T],
    hybrid_score: Callable[[T], float],
    policy: EvidencePolicy,
    timeout_s: float = DEFAULT_RERANK_TIMEOUT_S,
    text_for_rerank: Callable[[T], str] | None = None,
    on_unavailable: Callable[[BaseException], object] | None = None,
    min_toc_entries: int = 3,
) -> EvidenceResult[T]:
    """一次跑完整條證據選取管線並回傳最終片段與各階段筆數。"""
    scored = await score_candidates(
        rerank,
        query,
        candidates,
        access=access,
        policy=policy,
        timeout_s=timeout_s,
        text_for_rerank=text_for_rerank,
        on_unavailable=on_unavailable,
        min_toc_entries=min_toc_entries,
    )
    convergence = scored.converge(policy, access=access, hybrid_score=hybrid_score)
    trace = PipelineTrace(
        input_count=scored.input_count if scored.input_count is not None else len(candidates),
        after_toc_filter=scored.after_toc_filter if scored.after_toc_filter is not None else len(scored.candidates),
        pooled=len(scored.candidates),
        reranked=convergence.reranked,
        scored=convergence.scored,
        folded=convergence.folded,
        above_threshold=convergence.above_threshold,
        deduped=convergence.deduped,
        kept=len(convergence.kept),
    )
    return EvidenceResult(kept=tuple(convergence.kept), reranked=convergence.reranked, trace=trace)
