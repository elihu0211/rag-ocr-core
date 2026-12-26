import pytest

from rag_ocr_core.rag.fusion import RRF_K, blend_scores, linear_fusion_score, rrf_scores


def test_rank_starts_at_one_and_sums_across_channels() -> None:
    scores = rrf_scores([["a", "b"], ["b"]])
    assert scores == {"a": 1 / (RRF_K + 1), "b": 1 / (RRF_K + 2) + 1 / (RRF_K + 1)}


def test_weights_scale_each_channel() -> None:
    scores = rrf_scores([["a"], ["a"]], weights=[2.0, 0.5])
    assert scores["a"] == 2.0 / (RRF_K + 1) + 0.5 / (RRF_K + 1)


def test_initial_scores_are_added_before_ranks() -> None:
    scores = rrf_scores([["b", "a"]], initial={"a": 1.0})
    assert list(scores) == ["a", "b"]
    assert scores["a"] == 1.0 + 1 / (RRF_K + 2)


def test_keys_keep_first_seen_order() -> None:
    assert list(rrf_scores([["c", "a"], ["b", "a"]])) == ["c", "a", "b"]


def test_weights_must_match_channels() -> None:
    with pytest.raises(ValueError, match="zip"):
        rrf_scores([["a"], ["b"]], weights=[1.0])


def test_custom_k() -> None:
    assert rrf_scores([["a"]], k=0) == {"a": 1.0}


def test_linear_fusion_score_normalizes_sparse_and_adds_title() -> None:
    score = linear_fusion_score(
        dense=0.8,
        sparse=3.0,
        sparse_max=6.0,
        dense_weight=0.7,
        title_coverage=0.5,
        title_weight=0.2,
    )
    assert score == pytest.approx(0.7 * 0.8 + 0.3 * 0.5 + 0.2 * 0.5)


def test_linear_fusion_score_treats_non_positive_sparse_max_as_zero() -> None:
    assert linear_fusion_score(dense=0.6, sparse=5.0, sparse_max=0.0, dense_weight=0.75) == pytest.approx(0.45)
    assert linear_fusion_score(dense=0.6, sparse=5.0, sparse_max=-1.0, dense_weight=0.75) == pytest.approx(0.45)


def test_linear_fusion_score_rejects_out_of_range_weight() -> None:
    with pytest.raises(ValueError, match="dense_weight"):
        linear_fusion_score(dense=0.5, sparse=1.0, sparse_max=1.0, dense_weight=1.2)


def test_blend_scores_uses_default_and_custom_weights() -> None:
    assert blend_scores(0.2, 0.8) == pytest.approx(0.5)
    assert blend_scores(0.2, 0.8, primary_weight=0.25, secondary_weight=0.75) == pytest.approx(0.65)
