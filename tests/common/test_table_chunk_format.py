from rag_ocr_core.common.table_chunk_format import CellSlice, split_table, table_chunk_text, table_row_text


def test_row_text_joins_non_empty_cells_and_keeps_separator_out_of_cells() -> None:
    assert table_row_text(["甲", "", "先做；再做"]) == "甲 先做，再做"
    assert table_row_text(["", ""]) == ""


def test_rows_are_packed_under_the_limit() -> None:
    chunks = split_table("", 1, [["欄"], ["a" * 10], ["b" * 10], ["c" * 10]], header_rows=1, max_chars=38)
    assert [c.text for c in chunks] == [
        f"【表格】（第 1 頁）；欄；{'a' * 10}；{'b' * 10}；",
        f"【表格】（第 1 頁）；欄；{'c' * 10}；",
    ]


def test_no_data_rows_gives_one_header_only_chunk_and_an_empty_table_gives_none() -> None:
    assert [c.text for c in split_table("表", None, [["欄"], [""]], header_rows=1, max_chars=30)] == [
        "【表格】表；欄；"
    ]
    assert split_table("表", None, [["", ""]], header_rows=0, max_chars=30) == []


def test_slices_locate_each_cell_in_the_chunk_text_and_leave_out_the_repeated_header() -> None:
    rows = [["項目", "說明"], ["甲", "先做；" * 12], ["", ""], ["乙", "後做"]]
    first, second = split_table("表", None, rows, header_rows=1, max_chars=40)
    assert first.text == f"【表格】表；項目 說明；甲 {'先做，' * 8}；"
    assert second.text == f"【表格】表；項目 說明；{'先做，' * 4}；乙 後做；"
    assert first.slices[:2] == (CellSlice(0, 0, 0, 2, 6), CellSlice(0, 1, 0, 2, 9))  # 表頭只在第一片算原文
    assert [(s.row, s.cell, s.start, s.end) for s in (*first.slices[2:], *second.slices)] == [
        (1, 0, 0, 1),
        (1, 1, 0, 24),
        (1, 1, 24, 36),
        (3, 0, 0, 1),
        (3, 1, 0, 2),
    ]
    for chunk in (first, second):
        for s in chunk.slices:
            cell = rows[s.row][s.cell][s.start : s.end].replace("；", "，")
            assert chunk.text[s.offset : s.offset + s.end - s.start] == cell


def test_chunk_text_ends_with_the_separator() -> None:
    assert (
        table_chunk_text(["【表格】表（第 1 頁）", "項目 數值"], ["甲 1"]) == "【表格】表（第 1 頁）；項目 數值；甲 1；"
    )
