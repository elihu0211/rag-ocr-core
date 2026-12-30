"""Office（Word／PowerPoint）的表格 → 整表切片：讀 Docling 表格物件的格線，超過上限依列分段。

文字直接來自檔案內容，沒有字框與座標；docx 是流動版面，沒有頁碼。切片格式與 PDF 的整表切片
（`ingest.chunker.table_chunks`）相同，見 `common.table_chunk_format`。本模組不 import Docling，只讀呼叫端轉出的物件。
"""

from collections.abc import Sequence
from typing import Any

from rag_ocr_core.common.table_chunk_format import split_table
from rag_ocr_core.ingest.chunker import TABLE_MAX_CHARS


def grid_rows(table: Any) -> list[list[str]]:
    """Docling ``TableItem`` → 逐列的儲存格文字，格內連續空白收成一格。

    Docling 的格線把合併儲存格的內容重複填進它佔的每一格。同一列裡起始欄相同的格只留一份（橫向合併）；直向合併
    逐列保留，長表分段後每一列仍讀得出自己的列標籤。
    """
    rows: list[list[str]] = []
    for row in table.data.grid:
        seen: set[int] = set()
        cells: list[str] = []
        for cell in row:
            if cell.start_col_offset_idx in seen:
                continue
            seen.add(cell.start_col_offset_idx)
            cells.append(" ".join(cell.text.split()))
        rows.append(cells)
    return rows


def table_chunks(
    caption: str,
    page: int | None,
    rows: Sequence[Sequence[str]],
    *,
    max_chars: int | None = None,
) -> list[str]:
    """整表切片，切法見 `common.table_chunk_format.split_table`；上限預設 `chunker.TABLE_MAX_CHARS`。

    第一個有字的列當表頭，全空的列略過，整張表沒有字回空清單。*page* 是 None（來源沒有分頁）時標題句不帶頁碼。
    """
    chunks = split_table(
        caption,
        page,
        [row for row in rows if any(row)],
        header_rows=1,
        max_chars=max_chars if max_chars is not None else TABLE_MAX_CHARS,
    )
    return [chunk.text for chunk in chunks]
