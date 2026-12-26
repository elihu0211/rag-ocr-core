from rag_ocr_core.common.index_text import collapse_cjk_spacing, compose_context_header, embed_input


def test_collapse_cjk_spacing_removes_gaps_between_ideographs() -> None:
    assert collapse_cjk_spacing("年 度\n報 告") == "年度報告"


def test_collapse_cjk_spacing_preserves_ascii_and_english_spaces() -> None:
    assert collapse_cjk_spacing("第 10 條 API spec v2") == "第 10 條 API spec v2"


def test_compose_context_header_prepends_truncated_stem() -> None:
    long_name = "a" * 40 + ".pdf"
    assert compose_context_header(long_name, "第二節") == f"{'a' * 30}｜第二節"


def test_compose_context_header_without_draft_header() -> None:
    assert compose_context_header("dir/annual-report.pdf") == "annual-report"


def test_compose_context_header_disabled_returns_empty() -> None:
    assert compose_context_header("report.pdf", "第一章", enabled=False) == ""


def test_compose_context_header_custom_separator_and_limit() -> None:
    assert compose_context_header("sample-doc.pdf", "Ch1", max_stem_chars=6, separator=" / ") == "sample / Ch1"


def test_embed_input_keeps_newline_between_header_and_content() -> None:
    assert embed_input("年 度 報 告", "總 計 數 值") == "年度報告\n總計數值"


def test_embed_input_with_empty_header_returns_normalized_content() -> None:
    assert embed_input("", "總 計 數 值") == "總計數值"
