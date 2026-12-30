"""Office 表格切片：標題與表頭的格式、長表依列分段、超長的列與表頭切段、合併儲存格去重。"""

import pytest
from docling_core.types.doc import TableCell, TableData, TableItem

from rag_ocr_core.ingest import office_table as ot
from rag_ocr_core.ingest.chunker import TABLE_MAX_CHARS


def test_table_chunks_title_header_rows_and_page() -> None:
    [text] = ot.table_chunks("範例表", 3, [["項目", "數量"], ["甲", "221"], ["", ""]])
    assert text == "【表格】範例表（第 3 頁）；項目 數量；甲 221；"
    [no_page] = ot.table_chunks("", None, [["甲"], ["乙"]])
    assert no_page == "【表格】；甲；乙；"
    assert ot.table_chunks("x", None, [["", ""]]) == []


def test_first_row_with_text_is_the_header_and_a_header_alone_is_one_chunk() -> None:
    assert ot.table_chunks("範例表", None, [["", ""], ["項目", "數量"]]) == ["【表格】範例表；項目 數量；"]


def test_long_table_is_split_by_rows_and_repeats_the_header() -> None:
    rows = [["表頭", "值"]] + [[f"列{i}", "字" * 100] for i in range(20)]
    parts = ot.table_chunks("長表", None, rows)
    assert len(parts) >= 2
    assert all(p.startswith("【表格】長表；表頭 值；") for p in parts)
    assert all(len(p) <= TABLE_MAX_CHARS for p in parts)
    assert sum(p.count("列") for p in parts) == 20  # 沒有列遺失


def test_max_chars_overrides_the_default_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [["表頭"], ["甲" * 10], ["乙" * 10]]
    assert len(ot.table_chunks("", None, rows)) == 1
    assert len(ot.table_chunks("", None, rows, max_chars=20)) == 2
    monkeypatch.setattr(ot, "TABLE_MAX_CHARS", 20)
    assert len(ot.table_chunks("", None, rows)) == 2


def _paragraph(tag: str, sentences: int) -> str:
    """每句 20 字、句末全形句號的合成段落；句號前的編號讓每一句都不同。"""
    return "".join(f"{tag}{i:02d}" + "字" * (17 - len(tag)) + "。" for i in range(sentences))


def _body(parts: list[str], head: str) -> str:
    """各片去掉標題表頭與列尾分隔後接起來的原文（不含空白）。"""
    return "".join(p.removeprefix(head).replace("；", "") for p in parts).replace(" ", "")


def test_a_row_over_the_limit_is_split_at_sentence_ends_under_the_header() -> None:
    long_cell = _paragraph("甲", 50)
    parts = ot.table_chunks("長列表", 2, [["編號", "說明", "備註"], ["一", long_cell, "尾欄"], ["二", "短", ""]])
    head = "【表格】長列表（第 2 頁）；編號 說明 備註；"
    assert len(parts) == 3
    assert all(p.startswith(head) and len(p) <= TABLE_MAX_CHARS for p in parts)
    assert parts[0].startswith(head + "一 甲00")  # 短的編號格跟著說明走，不自成一片
    assert all(p.endswith("。；") for p in parts[:2])  # 切在句末
    assert parts[2].endswith("。 尾欄；二 短；")  # 剩下的一段與後面的格、後面的列照常併片
    assert _body(parts, head) == f"一{long_cell}尾欄二短"


def test_a_row_over_the_limit_is_split_between_cells_before_splitting_a_cell() -> None:
    cells = [_paragraph(tag, 12) for tag in "甲乙丙"]  # 每格 240 字，單獨一格放得下
    parts = ot.table_chunks("", None, [["一", "二", "三"], cells])
    assert parts == [f"【表格】；一 二 三；{cell}；" for cell in cells]


def test_a_cell_without_punctuation_is_cut_at_a_space_or_at_the_limit() -> None:
    words = " ".join(["字" * 9] * 60)
    parts = ot.table_chunks("", None, [["欄"], [words], ["無" * 700]])
    assert all(len(p) <= TABLE_MAX_CHARS for p in parts)
    rows = [row for p in parts for row in p.removeprefix("【表格】；欄；").rstrip("；").split("；")]
    assert " ".join(r for r in rows if "字" in r) == words  # 切點都在空白，沒有切開任何一段
    assert "".join(r for r in rows if "無" in r) == "無" * 700


def test_a_long_header_is_whole_once_and_shortened_when_repeated() -> None:
    header = ["代碼", "名稱" + "註" * 150, "用途" + "解" * 150]
    rows = [[f"R{i}", _paragraph("乙", 12), "可"] for i in range(3)]
    parts = ot.table_chunks("長表頭", None, [header, *rows])
    assert all(len(p) <= TABLE_MAX_CHARS for p in parts)
    assert parts[0].startswith(f"【表格】長表頭；{' '.join(header)}；")
    repeated = {p.split("；")[1] for p in parts[1:]}
    assert len(repeated) == 1
    assert [name[:2] for name in repeated.pop().split(" ")] == ["代碼", "名稱", "用途"]  # 每欄都留得下欄名
    text = "".join(parts)
    assert all(text.count(" ".join(row)) == 1 for row in rows)  # 表頭截短後，每一列都放得進同一片


def test_a_header_over_the_limit_is_split_like_a_row() -> None:
    header = [_paragraph("表", 40), "數量"]
    parts = ot.table_chunks("", None, [header, ["甲", "221"]])
    assert all(p.startswith("【表格】；") and len(p) <= TABLE_MAX_CHARS for p in parts)
    assert _body(parts[:-1], "【表格】；") == "".join(header)
    assert parts[-2].endswith("。 數量；")
    assert parts[-1].startswith("【表格】；表00")  # 資料列不接在表頭的後半段後面，另起一片帶截短的表頭
    assert parts[-1].endswith("… 數量；甲 221；")


def test_a_long_caption_never_pushes_a_chunk_over_the_limit() -> None:
    parts = ot.table_chunks("名" * 600, 7, [["項目", "數量"], ["甲", "221"]])
    assert parts[0].endswith("（第 7 頁）；項目 數量；甲 221；")
    assert all(len(p) <= TABLE_MAX_CHARS for p in parts)


def test_a_table_whose_rows_all_fit_keeps_the_exact_text() -> None:
    """上限是含標題、表頭與分隔的整片字數：剛好等於上限的列不切，長表頭放得下就整份重複。"""
    title = "【表格】表；"
    header = "欄" * 199
    exact = "滿" * (TABLE_MAX_CHARS - len(title) - 201)
    parts = ot.table_chunks("表", None, [[header], ["甲" * 100, "乙" * 50], ["丙。" * 65], [exact], ["末"]])
    assert parts == [
        f"{title}{header}；{'甲' * 100} {'乙' * 50}；",
        f"{title}{header}；{'丙。' * 65}；",
        f"{title}{header}；{exact}；",
        f"{title}{header}；末；",
    ]
    assert len(parts[2]) == TABLE_MAX_CHARS


def _cell(text: str, row: int, col: int, *, row_span: int = 1, col_span: int = 1) -> TableCell:
    return TableCell(
        text=text,
        row_span=row_span,
        col_span=col_span,
        start_row_offset_idx=row,
        end_row_offset_idx=row + row_span,
        start_col_offset_idx=col,
        end_col_offset_idx=col + col_span,
    )


def test_grid_rows_keeps_one_copy_across_columns_and_repeats_down_rows() -> None:
    cells = [
        _cell("合併\n  標題", 0, 0, col_span=3),
        _cell("甲類", 1, 0, row_span=2),
        _cell("一", 1, 1),
        _cell("1", 1, 2),
        _cell("二", 2, 1),
    ]
    table = TableItem(self_ref="#/tables/0", data=TableData(table_cells=cells, num_rows=3, num_cols=3))
    assert ot.grid_rows(table) == [["合併 標題"], ["甲類", "一", "1"], ["甲類", "二", ""]]
