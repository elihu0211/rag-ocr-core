"""Office 表格切片：標題與表頭的格式、長表依列分段、合併儲存格去重。"""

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
    assert all(len(p) <= TABLE_MAX_CHARS + 1 for p in parts)  # 結尾的「；」不計入分段長度
    assert sum(p.count("列") for p in parts) == 20  # 沒有列遺失


def test_max_chars_overrides_the_default_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [["表頭"], ["甲" * 10], ["乙" * 10]]
    assert len(ot.table_chunks("", None, rows)) == 1
    assert len(ot.table_chunks("", None, rows, max_chars=20)) == 2
    monkeypatch.setattr(ot, "TABLE_MAX_CHARS", 20)
    assert len(ot.table_chunks("", None, rows)) == 2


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
