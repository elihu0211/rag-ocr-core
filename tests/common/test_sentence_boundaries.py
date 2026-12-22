"""全形標點的句界與子句界。"""

import pytest

from rag_ocr_core.common.sentence_boundaries import clause_ends, sentence_ends


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("甲。乙！丙？丁；戊", [2, 4, 6, 8]),
        ("他說「走吧。」然後", [7]),  # 收尾引號仍屬同一句
        ("第一行\n第二行", []),  # 版面換行不是句界
        ("Total 5.0 mg. Done!", []),  # 半形標點不算
    ],
)
def test_sentence_ends_are_after_full_width_punctuation(text: str, expected: list[int]) -> None:
    assert sentence_ends(text) == expected


def test_clause_ends_leave_ascii_commas_alone() -> None:
    assert clause_ends("甲，乙、丙：1,234: 丁") == [2, 4, 6]
