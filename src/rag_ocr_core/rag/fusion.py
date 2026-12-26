"""RAG 融合：Reciprocal Rank Fusion（Cormack et al., 2009）、加權線性融合與兩階段分數混合。

一個系統裡所有融合的地方（含 SQL）共用同一個 `RRF_K`，不同路徑的排序才能互相比較。
"""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from itertools import repeat
from typing import Final

RRF_K: Final = 60


def rrf_scores[K: Hashable](
    rankings: Iterable[Sequence[K]],
    *,
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
    initial: Mapping[K, float] | None = None,
) -> dict[K, float]:
    """融合各通道的名次；回傳的 dict 依鍵首次出現的順序排列，未依分數排序。

    *weights* 與 *rankings* 一一對應，省略時每路為 1。*initial* 是名次以外的加分，先放進去再依通道順序累加
    （浮點加總順序與 SQL 一致）。同一路重複出現的鍵每次都累加。
    """
    scores: dict[K, float] = dict(initial or {})
    channel_weights: Iterable[float] = repeat(1.0) if weights is None else weights
    for ranking, weight in zip(rankings, channel_weights, strict=weights is not None):
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


def linear_fusion_score(
    *,
    dense: float,
    sparse: float,
    sparse_max: float = 0.0,
    dense_weight: float,
    title_coverage: float = 0.0,
    title_weight: float = 0.0,
) -> float:
    """單筆候選的加權線性融合分數：``w·dense + (1 - w)·(sparse / sparse_max) + title_weight·title_coverage``。

    與資料庫端混合召回算式同形；*sparse_max* 非正數時稀疏項記為 0，避免除以零。
    """
    if not 0.0 <= dense_weight <= 1.0:
        raise ValueError(f"dense_weight must be within [0, 1], got {dense_weight}")
    normalized_sparse = sparse / sparse_max if sparse_max > 0.0 else 0.0
    return dense_weight * dense + (1.0 - dense_weight) * normalized_sparse + title_weight * title_coverage


def blend_scores(
    primary: float,
    secondary: float,
    *,
    primary_weight: float = 0.5,
    secondary_weight: float = 0.5,
) -> float:
    """兩階段分數的加權和（例如召回融合分與 cross-encoder 精排分）。"""
    return primary_weight * primary + secondary_weight * secondary
