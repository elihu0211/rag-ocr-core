"""Markdown 標題的行號與剝除：標題由 CommonMark 解析器認（ATX、setext），不手寫正則。"""

import pytest

from rag_ocr_core.common.markdown_headings import (
    MD_BLOCK_PARSER,
    markdown_heading_line_numbers,
    strip_markdown_headings,
)


def test_dash_list_is_not_a_heading() -> None:
    text = "- 項目一\n- 項目二"
    assert markdown_heading_line_numbers(text) == frozenset()
    assert strip_markdown_headings(text) == text


@pytest.mark.parametrize("text", ["", "只是一段內文，沒有標題"])
def test_text_without_heading_markers_takes_the_fast_path(text: str) -> None:
    assert markdown_heading_line_numbers(text) == frozenset()
    assert strip_markdown_headings(text) == text


def test_line_numbers_cover_atx_and_the_whole_setext_block() -> None:
    # 0 起算：ATX 標題第 0 行；setext 標題的文字行與底線行（第 3、4 行）都算。
    assert markdown_heading_line_numbers("# 一\n內文\n\n副標\n---\n尾") == frozenset({0, 3, 4})


def test_line_numbers_find_an_equals_underlined_setext_heading() -> None:
    # 只有 `=` 底線、沒有 `#` 與 `-` 的文字不能走快速路徑略過。
    assert markdown_heading_line_numbers("標題\n====\n\n內文") == frozenset({0, 1})


def test_line_numbers_exclude_fenced_code() -> None:
    assert markdown_heading_line_numbers("```\n# 不是標題\n```\n## 真標題") == frozenset({3})


def test_strip_removes_heading_lines_and_collapses_blank_runs() -> None:
    assert strip_markdown_headings("# 標題\n\n\n內文一\n\n\n\n內文二\n") == "內文一\n\n內文二"


def test_strip_keeps_the_text_around_a_heading() -> None:
    assert strip_markdown_headings("內文前\n# 標題\n內文後") == "內文前\n內文後"


def test_strip_of_a_heading_only_text_is_empty() -> None:
    assert strip_markdown_headings("# 只有標題") == ""


def test_strip_without_heading_returns_the_text_untouched() -> None:
    # 沒有標題時原樣回傳，連尾端空白都不動。
    assert strip_markdown_headings("內文\n\n  ") == "內文\n\n  "


def test_parse_failure_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_text: str) -> None:
        raise RuntimeError("parser broke")

    monkeypatch.setattr(MD_BLOCK_PARSER, "parse", boom)
    text = "# 標題\n內文"
    assert markdown_heading_line_numbers(text) == frozenset()
    assert strip_markdown_headings(text) == text
