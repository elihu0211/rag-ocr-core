from dataclasses import dataclass

import pytest

from rag_ocr_core.common.table_chunk_format import is_table_chunk
from rag_ocr_core.rag.pipeline import (
    EvidencePolicy,
    ScoredCandidates,
    score_candidates,
    select_evidence,
    without_contents_pages,
)
from rag_ocr_core.rag.rerank import RerankResult, RerankUnavailableError
from rag_ocr_core.rag.selection import ChunkAccess


@dataclass(frozen=True)
class _Chunk:
    chunk_id: str
    doc_key: str
    text: str
    score: float
    entry: str = ""


_ACCESS: ChunkAccess[_Chunk] = ChunkAccess(
    chunk_id=lambda c: c.chunk_id,
    doc_key=lambda c: c.doc_key,
    text=lambda c: c.text,
    is_table=lambda c: is_table_chunk(c.text),
    entry=lambda c: c.entry,
)


class _StubRerank:
    def __init__(self, scores: list[float] | None = None, *, raises: BaseException | None = None) -> None:
        self.scores = scores
        self.raises = raises
        self.seen_documents: list[list[str]] = []

    async def rerank(self, query: str, documents: list[str]) -> list[RerankResult]:
        self.seen_documents.append(list(documents))
        if self.raises is not None:
            raise self.raises
        assert self.scores is not None
        return [RerankResult(index=i, score=s) for i, s in enumerate(self.scores)]


def test_evidence_policy_validates_bounds() -> None:
    policy = EvidencePolicy(candidate_pool=10, top_k=5, hybrid_min_score=0.2, rerank_min_score=0.5, dedup_overlap=0.8)
    assert policy.candidate_pool == 10

    with pytest.raises(ValueError, match="candidate_pool"):
        EvidencePolicy(candidate_pool=0, top_k=1, hybrid_min_score=0.2, rerank_min_score=0.5, dedup_overlap=0.8)
    with pytest.raises(ValueError, match="top_k"):
        EvidencePolicy(candidate_pool=5, top_k=0, hybrid_min_score=0.2, rerank_min_score=0.5, dedup_overlap=0.8)
    with pytest.raises(ValueError, match="must be >= top_k"):
        EvidencePolicy(candidate_pool=3, top_k=5, hybrid_min_score=0.2, rerank_min_score=0.5, dedup_overlap=0.8)
    with pytest.raises(ValueError, match="hybrid_min_score"):
        EvidencePolicy(candidate_pool=5, top_k=3, hybrid_min_score=1.5, rerank_min_score=0.5, dedup_overlap=0.8)
    with pytest.raises(ValueError, match="rerank_min_score"):
        EvidencePolicy(candidate_pool=5, top_k=3, hybrid_min_score=0.2, rerank_min_score=-0.1, dedup_overlap=0.8)
    with pytest.raises(ValueError, match="dedup_overlap"):
        EvidencePolicy(candidate_pool=5, top_k=3, hybrid_min_score=0.2, rerank_min_score=0.5, dedup_overlap=0.0)


def test_without_contents_pages_drops_toc_chunks() -> None:
    toc = _Chunk("t", "d1", "第一章........1\n第二章........5\n第三章........12", 0.9)
    body = _Chunk("b", "d1", "本段為一般內文敘述，不包含點線頁碼。", 0.5)
    assert without_contents_pages([toc, body], text_key=lambda c: c.text) == [body]


def test_scored_candidates_merge_shifts_indices_and_degrades_safely() -> None:
    c1 = _Chunk("1", "d1", "alpha", 0.5)
    c2 = _Chunk("2", "d1", "beta", 0.6)
    a = ScoredCandidates((c1,), (RerankResult(0, 0.9),), input_count=1, after_toc_filter=1)
    b = ScoredCandidates((c2,), (RerankResult(0, 0.4),), input_count=2, after_toc_filter=1)
    merged = a.merge(b)
    assert merged.candidates == (c1, c2)
    assert merged.ranked == (RerankResult(0, 0.9), RerankResult(1, 0.4))
    assert merged.input_count == 3
    assert merged.after_toc_filter == 2

    degraded = a.merge(ScoredCandidates((c2,), None))
    assert degraded.ranked is None
    assert degraded.input_count is None
    assert degraded.after_toc_filter is None


def test_scored_candidates_without_remaps_indices() -> None:
    c1 = _Chunk("1", "d1", "alpha", 0.5)
    c2 = _Chunk("2", "d1", "beta", 0.6)
    c3 = _Chunk("3", "d1", "gamma", 0.7)
    scored = ScoredCandidates((c1, c2, c3), (RerankResult(0, 0.2), RerankResult(1, 0.9), RerankResult(2, 0.7)))
    filtered = scored.without(lambda c: c.chunk_id == "2")
    assert filtered.candidates == (c1, c3)
    assert filtered.ranked == (RerankResult(0, 0.2), RerankResult(1, 0.7))

    degraded = ScoredCandidates((c1, c2), None).without(lambda c: c.chunk_id == "1")
    assert degraded.candidates == (c2,)
    assert degraded.ranked is None


async def test_select_evidence_runs_full_pipeline_and_records_trace() -> None:
    toc = _Chunk("toc", "d1", "一........1\n二........2\n三........3", 0.95)
    dup_a = _Chunk("a", "d1", "相同長段落內容用來測試近乎重複過濾邏輯是否正確運作。", 0.6)
    dup_b = _Chunk("b", "d2", "相同長段落內容用來測試近乎重複過濾邏輯是否正確運作。", 0.7)
    low = _Chunk("c", "d3", "分數低於門檻的候選片段內容。", 0.8)
    rerank = _StubRerank(scores=[0.9, 0.8, 0.1])
    policy = EvidencePolicy(candidate_pool=3, top_k=2, hybrid_min_score=0.5, rerank_min_score=0.5, dedup_overlap=0.8)

    result = await select_evidence(
        rerank,
        "查詢",
        [toc, dup_a, dup_b, low],
        access=_ACCESS,
        hybrid_score=lambda c: c.score,
        policy=policy,
        text_for_rerank=lambda c: f"[{c.doc_key}] {c.text}",
    )

    assert rerank.seen_documents == [
        [f"[{dup_a.doc_key}] {dup_a.text}", f"[{dup_b.doc_key}] {dup_b.text}", f"[{low.doc_key}] {low.text}"]
    ]
    assert result.reranked is True
    assert result.kept == ((dup_a, 0.9),)
    assert result.trace.input_count == 4
    assert result.trace.after_toc_filter == 3
    assert result.trace.pooled == 3
    assert result.trace.scored == 3
    assert result.trace.above_threshold == 2
    assert result.trace.deduped == 1
    assert result.trace.kept == 1


async def test_select_evidence_fails_open_when_rerank_unavailable() -> None:
    c1 = _Chunk("1", "d1", "高分保留", 0.8)
    c2 = _Chunk("2", "d1", "低分淘汰", 0.2)
    seen: list[BaseException] = []
    err = RerankUnavailableError("down")
    policy = EvidencePolicy(candidate_pool=5, top_k=2, hybrid_min_score=0.5, rerank_min_score=0.9, dedup_overlap=0.8)

    result = await select_evidence(
        _StubRerank(raises=err),
        "查詢",
        [c1, c2],
        access=_ACCESS,
        hybrid_score=lambda c: c.score,
        policy=policy,
        on_unavailable=seen.append,
    )

    assert seen == [err]
    assert result.reranked is False
    assert result.kept == ((c1, 0.8),)
    assert result.trace.above_threshold == 1


async def test_score_candidates_handles_empty_or_none_rerank() -> None:
    policy = EvidencePolicy(candidate_pool=5, top_k=2, hybrid_min_score=0.5, rerank_min_score=0.5, dedup_overlap=0.8)
    empty = await score_candidates(None, "q", [], access=_ACCESS, policy=policy)
    assert empty.candidates == ()
    assert empty.ranked == ()
    assert empty.input_count == 0

    c1 = _Chunk("1", "d1", "content", 0.6)
    no_rerank = await score_candidates(None, "q", [c1], access=_ACCESS, policy=policy)
    assert no_rerank.candidates == (c1,)
    assert no_rerank.ranked is None
