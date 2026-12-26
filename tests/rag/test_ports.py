from rag_ocr_core.rag.ports import EmbeddingPort, RerankPort
from rag_ocr_core.rag.rerank import RerankResult


class _FakeEmbed:
    async def embed(self, texts: list[str], *, timeout_s: float | None = None) -> list[list[float]]:
        return [[float(len(t))] for t in texts]


class _FakeRerank:
    async def rerank(self, query: str, documents: list[str]) -> list[RerankResult]:
        return [RerankResult(index=i, score=1.0) for i in range(len(documents))]


def test_structural_port_checks() -> None:
    assert isinstance(_FakeEmbed(), EmbeddingPort)
    assert isinstance(_FakeRerank(), RerankPort)
    assert not isinstance(object(), EmbeddingPort)
    assert not isinstance(object(), RerankPort)
