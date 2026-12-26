"""RAG 外部服務契約：稠密嵌入與 cross-encoder 精排的結構型 Protocol。

只有契約，不含 HTTP 客戶端或資源關閉方法（`aclose`）：連線生命週期由呼叫端的組裝層管理，
放進 Protocol 會逼所有測試替身多實作一個消費端從不呼叫的方法。
"""

from typing import Protocol, runtime_checkable

from rag_ocr_core.rag.rerank import RerankResult


@runtime_checkable
class EmbeddingPort(Protocol):
    """稠密向量編碼契約（`texts` → 向量清單）。"""

    async def embed(self, texts: list[str], *, timeout_s: float | None = None) -> list[list[float]]:
        """把 *texts* 編成稠密向量；*timeout_s* 限制整批呼叫總時間（`None` 用實作預設值）。"""
        ...


@runtime_checkable
class RerankPort(Protocol):
    """cross-encoder 精排契約：對每個（問句, 文件）獨立打分。"""

    async def rerank(self, query: str, documents: list[str]) -> list[RerankResult]:
        """回傳各候選的精排分數；呼叫端以 `RerankResult.index` 對回原清單。"""
        ...
