"""表格切塊的文字格式，寫入端（解析切塊）與讀取端（檢索收斂、片段定位）共用。

    【表格】<表名>（第 N 頁）；<表頭列>；<資料列>；…；

句與句以「；」分隔。標題句是系統寫的，其餘每句是原文的一列（儲存格依序以空白相連）；放不進一片的列切成多句。
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from rag_ocr_core.common.sentence_boundaries import clause_ends, cut_position, sentence_ends

#: 表格切塊第一句的開頭。重建時只清帶這個標記的切塊，不動解析產生的其他切塊。
TABLE_CHUNK_MARKER: Final = "【表格】"

#: 消費端切句只在句末標點與「；」斷開，用「；」才能讓一列成為一句。
SENTENCE_SEPARATOR: Final = "；"

#: 有列放不下時，重複的標題加表頭最多佔上限的幾分之一：表頭太長會讓每一片都只剩表頭，內容擠不進來。
_REPEATED_HEAD_SHARE: Final = 3
#: 截短的表頭每格最多留幾個字：欄名在格首，更長的多半是說明。
_REPEATED_HEADER_CELL_MAX_CHARS: Final = 20
#: 一列切段時，一段還不到可用字數的幾分之一（編號、名稱這類短格）就跟著下一格走，不自成一段。
_SHORT_PIECE_SHARE: Final = 4

_PAGE_IN_TITLE = re.compile(r"^" + re.escape(TABLE_CHUNK_MARKER) + r".*（第 (\d+) 頁）")


def table_title(caption: str, page: int | None) -> str:
    """標題句：標記＋表名＋頁碼。沒有表名時只有頁碼；來源沒有分頁（*page* 是 None）時不帶頁碼。"""
    return TABLE_CHUNK_MARKER + caption + (f"（第 {page} 頁）" if page else "")


def is_table_chunk(content: str | None) -> bool:
    return content is not None and content.startswith(TABLE_CHUNK_MARKER)


def table_chunk_page(content: str | None) -> int | None:
    """標題句裡的頁碼；不是表格切塊回 None。"""
    if not content:
        return None
    m = _PAGE_IN_TITLE.match(content.split(SENTENCE_SEPARATOR, 1)[0])
    return int(m.group(1)) if m else None


def table_chunk_source_text(content: str) -> str:
    """表格切塊裡出自原文的部分（逐列一行，不含標題句）；不是表格切塊就原樣回傳。"""
    if not is_table_chunk(content):
        return content
    rows = content.split(SENTENCE_SEPARATOR)[1:]
    return "\n".join(row for row in rows if row)


def table_row_text(cells: Iterable[str]) -> str:
    """一列的文字：非空儲存格依序以空白相連。格內的「；」換成全形逗號，一字換一字，各格的字元位置不變。"""
    return " ".join(c for c in cells if c).replace(SENTENCE_SEPARATOR, "，")


def table_chunk_text(head: Sequence[str], rows: Sequence[str]) -> str:
    """標題、表頭與各列以「；」相連，結尾也帶「；」。"""
    return SENTENCE_SEPARATOR.join([*head, *rows]) + SENTENCE_SEPARATOR


@dataclass(frozen=True, slots=True)
class CellSlice:
    """第 *row* 列第 *cell* 格的 ``[start, end)`` 這一段，落在切片文字的第 *offset* 個字起。"""

    row: int
    cell: int
    start: int
    end: int
    offset: int


@dataclass(frozen=True, slots=True)
class TableChunk:
    text: str
    slices: tuple[CellSlice, ...]
    """切片裡出自儲存格的各段，依文字順序。重複的標題與表頭是合成字，不列。"""


type _Line = list[tuple[int, int, int, int]]
"""切片裡的一句：依序的（列, 格, 起, 迄）。"""


def _line_len(line: _Line) -> int:
    """一句在切片裡佔的字數：各段加上後面的空白或「；」。"""
    return sum(end - start + 1 for _, _, start, end in line)


def _head_len(head: Sequence[str]) -> int:
    return sum(len(text) + 1 for text in head)


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= max(limit, 0) else text[: max(limit - 1, 0)] + "…"


def _repeated_header(rows: Iterable[Sequence[str]], room: int) -> list[str]:
    """截短的表頭：各格留開頭幾個字，依序放到 *room* 字用完為止。"""
    header: list[str] = []
    for row in rows:
        names: list[str] = []
        for cell in filter(None, row):
            name = _shorten(cell, _REPEATED_HEADER_CELL_MAX_CHARS)
            if len(name) + 1 > room:
                return [*header, table_row_text(names)] if names else header
            names.append(name)
            room -= len(name) + 1
        header.append(table_row_text(names))
    return header


def _split_row(row: int, cells: Sequence[str], room: int) -> list[_Line]:
    """一列切成各不超過 *room* 字的幾句，放得下就是一句。先在格與格之間切；一格自己就放不下，或前面只有短格
    （`_SHORT_PIECE_SHARE`），才在格內依 `cut_position` 切。切點處的空白不留在頭尾。"""
    lines: list[_Line] = [[]]
    for at, text in enumerate(cells):
        start = 0
        sentences, clauses = sentence_ends(text), clause_ends(text)
        while start < len(text):
            used = _line_len(lines[-1])
            if used + len(text) - start <= room:
                lines[-1].append((row, at, start, len(text)))
                break
            if used * _SHORT_PIECE_SHARE >= room:
                lines.append([])
                continue
            cut = cut_position(text, sentences, clauses, start, start + room - used, line_break=" ")
            lines[-1].append((row, at, start, cut))
            lines.append([])
            start = cut
            while start < len(text) and text[start].isspace():
                start += 1
    return [line for line in lines if line]


def split_table(
    caption: str, page: int | None, rows: Sequence[Sequence[str]], *, header_rows: int, max_chars: int
) -> list[TableChunk]:
    """整表一片，超過 *max_chars* 字依列分段，每段重複標題與表頭（*rows* 的前 *header_rows* 列，0＝沒有表頭）。
    全空的列略過；整張表沒有字回空清單。

    有任何一列連同標題、表頭放不進一片時，這張表改成：標題與重複的表頭截短到上限的 1/`_REPEATED_HEAD_SHARE`，
    放不下的列切成多句（`_split_row`）。表頭全文只在第一次出現，它自己也放不下就照資料列切段。
    每一片都不超過 *max_chars*，儲存格的每個字只在一片。
    """
    header = [(at, row) for at, row in enumerate(rows[:header_rows]) if any(row)]
    body = [(at, row) for at, row in enumerate(rows) if at >= header_rows and any(row)]
    if not header and not body:
        return []
    title = table_title(caption, page)
    head = [title, *(table_row_text(row) for _, row in header)]
    longest_row = max((len(table_row_text(row)) + 1 for _, row in body), default=0)
    if _head_len(head) + longest_row > max_chars:
        budget = max_chars // _REPEATED_HEAD_SHARE
        title = table_title(_shorten(caption, budget - len(table_title("", page)) - 1), page)
        if _head_len([title, *head[1:]]) > budget:
            head = [title, *_repeated_header((row for _, row in header), budget - len(title) - 1)]

    drafts: list[tuple[Sequence[str], list[_Line]]] = [([title], [])]

    def place(numbered: Iterable[tuple[int, Sequence[str]]], under: Sequence[str]) -> None:
        room = max(max_chars - _head_len(under) - 1, 1)
        for line in (line for at, row in numbered for line in _split_row(at, row, room)):
            opened, lines = drafts[-1]
            if lines and _head_len(opened) + sum(map(_line_len, lines)) + _line_len(line) > max_chars:
                lines = []
                drafts.append((under, lines))
            lines.append(line)

    place(header, [title])
    if len(drafts) > 1 and body:
        drafts.append((head, []))  # 表頭自己就跨片：資料列不接在表頭的後半段後面
    place(body, head)
    return [_render(under, lines, rows) for under, lines in drafts]


def _render(head: Sequence[str], lines: Sequence[_Line], rows: Sequence[Sequence[str]]) -> TableChunk:
    offset = _head_len(head)
    slices: list[CellSlice] = []
    for row, cell, start, end in (piece for line in lines for piece in line):
        slices.append(CellSlice(row, cell, start, end, offset))
        offset += end - start + 1
    texts = [table_row_text(rows[row][cell][start:end] for row, cell, start, end in line) for line in lines]
    return TableChunk(table_chunk_text(head, texts), tuple(slices))
