"""逐頁串流切塊：切片文字來自逐字序列、頁首頁尾不進切片、跨頁表合併、整頁兜底、長區塊逐行 positions、狀態可序列化。

partition 用 `pdf.glyphs.partition_glyphs`（真的，不是假的）：字歸包含其中心的最小區塊，區塊內的換行保留。
標題與視覺種類的判斷是呼叫端的規則，這裡用最小的合成版本。
"""

import dataclasses
import json
import re
from collections.abc import Sequence
from typing import Any

import pytest

from rag_ocr_core.ingest import chunker as ck
from rag_ocr_core.ingest.chunker import ChunkerCarry, Heading, StreamingChunker
from rag_ocr_core.ingest.layout import (
    LayoutRegion,
    LayoutTable,
    LayoutTableCell,
    PageLayout,
)
from rag_ocr_core.pdf.glyph_text import Glyph, GlyphText
from rag_ocr_core.pdf.glyphs import PageFrame, partition_glyphs

FRAME = PageFrame((0.0, 0.0, 600.0, 800.0), 0)


def _page(layout: PageLayout) -> PageLayout:
    """版面框換成使用者空間並填上頁面外框（呼叫端在切塊前做的事）。"""
    items: list[LayoutRegion | LayoutTable] = []
    for item in layout.items:
        if isinstance(item, LayoutTable):
            cells = tuple(
                dataclasses.replace(c, bbox=FRAME.to_user_box(*c.bbox) if c.bbox is not None else None)
                for c in item.cells
            )
            items.append(dataclasses.replace(item, bbox=FRAME.to_user_box(*item.bbox), cells=cells))
        else:
            items.append(dataclasses.replace(item, bbox=FRAME.to_user_box(*item.bbox)))
    return dataclasses.replace(layout, items=tuple(items), page_box=FRAME.box)


_NUMBERED = (
    (1, re.compile(r"^第.章")),
    (2, re.compile(r"^第.節")),
    (3, re.compile(r"^[一二三四五六七八九十]+、")),
)


def _heading_of(label: str, text: str, level: int) -> Heading | None:
    if label not in ("title", "section_header"):
        return None
    title = " ".join(text.strip().split("\n")[0].split())
    for numbered_level, rule in _NUMBERED:
        if rule.search(title):
            return Heading(title, numbered_level, numbered=True)
    return Heading(title, max(level, 3), numbered=False) if title else None


def _visual_kind_of(text: str) -> str:
    marker = text.lstrip()[: text.lstrip().find("】") + 1]
    return {"【流程圖】": "flowchart", "【表格】": "table"}.get(marker, "")


def _chunker(carry: ChunkerCarry | None = None, **options: Any) -> StreamingChunker:
    return StreamingChunker(partition_glyphs, carry, heading_of=_heading_of, visual_kind_of=_visual_kind_of, **options)


def _glyphs(page: int, runs: Sequence[tuple[str, tuple[float, float]]]) -> GlyphText:
    """每段文字從顯示座標 (x, y) 起、每字 10pt 寬排成一行，行尾接沒有字框的換行。"""
    out = GlyphText.plain("")
    for text, (x, y) in runs:
        glyphs = []
        for i, _ch in enumerate(text):
            box = FRAME.to_user_box(x + 10 * i, y, x + 10 * i + 9, y + 9)
            glyphs.append(Glyph(page, box, box))
        out = out + GlyphText(text, tuple(glyphs)) + GlyphText.plain("\n")
    return out


def _region(
    page: int,
    label: str,
    box: tuple[float, float, float, float],
    furniture: bool = False,
    level: int = 1,
    *,
    in_table: bool = False,
) -> LayoutRegion:
    return LayoutRegion(page, label, furniture, box, level=level, in_table=in_table)


def _table(page: int, top: float, rows: int, cols: int, *, caption: str = "", header_rows: int = 1) -> LayoutTable:
    """每格 90×15pt、列距 20pt、欄距 100pt；前 *header_rows* 列的格標成表頭（TableFormer 的 column_header）。"""
    cells = tuple(
        LayoutTableCell(
            r, c, 1, 1, r < header_rows, (100.0 + 100 * c, top + 20 * r, 190.0 + 100 * c, top + 20 * r + 15)
        )
        for r in range(rows)
        for c in range(cols)
    )
    return LayoutTable(page, (100.0, top, 100.0 + 100 * cols, top + 20 * rows), rows, cols, cells, caption)


def _cell_runs(top: float, rows: Sequence[Sequence[str]]) -> list[tuple[str, tuple[float, float]]]:
    """`_table` 各格的字（空字串的格不放字）。"""
    return [
        (text, (102.0 + 100 * c, top + 2 + 20 * r)) for r, row in enumerate(rows) for c, text in enumerate(row) if text
    ]


def _lines(draft: ck.ChunkDraft) -> list[tuple[int, str]]:
    """切片逐行座標各指向切片原文的哪一段。"""
    return [(run.page, draft.content[run.start : run.end]) for run in draft.line_runs]


def test_text_comes_from_glyphs_and_furniture_is_dropped() -> None:
    page = PageLayout(
        1,
        (600.0, 800.0),
        (_region(1, "page_header", (0, 0, 600, 30), furniture=True), _region(1, "text", (0, 100, 600, 130))),
        None,
        None,
    )
    glyphs = _glyphs(1, [("頁首文字", (10, 10)), ("正文第一句。", (10, 110))])
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert [d.content for d in out] == ["正文第一句。"]
    assert out[0].positions == ((1, 0, 670, 600, 700),)
    assert _lines(out[0]) == [(1, "正文第一句。")]  # 區塊頭尾的換行修掉後，座標仍指向同一段原文
    assert c.orphan_glyphs == 0  # 頁首的字歸頁首區塊（丟棄），不是漏框


def test_flat_chunks_split_at_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 8)
    page = PageLayout(
        1,
        (600.0, 800.0),
        (_region(1, "text", (0, 100, 600, 115)), _region(1, "text", (0, 120, 600, 135))),
        None,
        None,
    )
    glyphs = _glyphs(1, [("甲乙丙丁戊", (10, 102)), ("己庚辛壬癸", (10, 122))])
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert [d.content for d in out] == ["甲乙丙丁戊", "己庚辛壬癸"]


def test_table_chunk_uses_docling_caption_and_cell_glyphs() -> None:
    """Docling 把配對好的表名掛成表格的子節點，閱讀順序排在表格之後（雖然印在表格上方）。表名取 Docling 配給這張表的
    caption；表名區塊本身照常以逐字序列進正文。"""
    page = PageLayout(
        1,
        (600.0, 800.0),
        (_table(1, 100, 2, 2, caption="表1 數量"), _region(1, "caption", (0, 50, 600, 65), in_table=True)),
        None,
        None,
    )
    glyphs = _glyphs(
        1, [("表1 數量", (10, 52)), ("項目", (102, 102)), ("數量", (202, 102)), ("甲", (102, 122)), ("221", (202, 122))]
    )
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert [(d.level, d.content) for d in out] == [
        ("table", "【表格】表1 數量（第 1 頁）；項目 數量；甲 221；"),
        ("chunk", "表1 數量"),
    ]
    # positions 逐格、依文字中出現的順序：表頭兩格、資料列兩格（標題與分隔是合成字，沒有框）
    assert out[0].positions == (
        (1, 100, 685, 190, 700),
        (1, 200, 685, 290, 700),
        (1, 100, 665, 190, 680),
        (1, 200, 665, 290, 680),
    )
    # 逐行座標逐格位移到它在切片文字裡的位置；標題與分隔是合成字，不在任何一行
    assert _lines(out[0]) == [(1, "項目"), (1, "數量"), (1, "甲"), (1, "221")]
    assert _lines(out[1]) == [(1, "表1 數量")]


def test_a_caption_is_never_the_title_of_the_next_table() -> None:
    """前一張表的表名、圖說（排在它們的表格／圖之後）不會變成緊接著的下一張表的表名；表名只認 Docling 配給這張表的。"""
    page = PageLayout(
        1,
        (600.0, 800.0),
        (
            _table(1, 100, 2, 2, caption="表1 數量"),
            _region(1, "caption", (0, 80, 600, 95), in_table=True),
            _region(1, "picture", (100, 200, 300, 300)),
            _region(1, "caption", (0, 310, 600, 325)),  # 圖說：圖的子節點，不在表格底下
            _table(1, 400, 2, 2),
        ),
        None,
        None,
    )
    glyphs = _glyphs(
        1,
        [
            ("表1 數量", (10, 82)),
            *_cell_runs(100, [["項目", "數量"], ["甲", "221"]]),
            ("圖1 流程", (10, 312)),
            *_cell_runs(400, [["品名", "單價"], ["乙", "5"]]),
        ],
    )
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    tables = [d.content for d in out if d.level == "table"]
    assert tables == ["【表格】表1 數量（第 1 頁）；項目 數量；甲 221；", "【表格】（第 1 頁）；品名 單價；乙 5；"]
    assert [d.content for d in out if d.level == "chunk"] == ["表1 數量\n圖1 流程"]


def test_multi_row_header_is_repeated_whole_and_column_spans_are_not_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """兩列表頭（左上角縱向合併、右側橫向合併）：表頭兩列都進每一段；跨欄的格文字只出現一次，
    跨列的格逐列補齊（合成字）。"""
    monkeypatch.setattr(ck, "TABLE_MAX_CHARS", 50)
    cells = (
        LayoutTableCell(0, 0, 2, 1, True, (100.0, 100.0, 190.0, 135.0)),  # 「項目」縱跨兩列
        LayoutTableCell(0, 1, 1, 2, True, (200.0, 100.0, 390.0, 115.0)),  # 「產量」橫跨兩欄
        LayoutTableCell(1, 1, 1, 1, True, (200.0, 120.0, 290.0, 135.0)),
        LayoutTableCell(1, 2, 1, 1, True, (300.0, 120.0, 390.0, 135.0)),
        *(
            LayoutTableCell(r, c, 1, 1, False, (100.0 + 100 * c, 100.0 + 20 * r, 190.0 + 100 * c, 115.0 + 20 * r))
            for r in range(2, 6)
            for c in range(3)
        ),
    )
    table = LayoutTable(1, (100.0, 100.0, 400.0, 220.0), 6, 3, cells, "表2 產量")
    glyphs = _glyphs(
        1,
        [
            ("項目", (102, 102)),
            ("產量值", (202, 102)),
            ("AAA", (202, 122)),
            ("BBB", (302, 122)),
            *_cell_runs(100, [[], [], *([f"組{r}", f"{r}1", f"{r}2"] for r in range(2, 6))]),
        ],
    )
    c = _chunker()
    out = c.add_page(_page(PageLayout(1, (600.0, 800.0), (table,), None, None)), glyphs) + c.finish()
    head = "【表格】表2 產量（第 1 頁）；項目 產量值；項目 AAA BBB；"
    assert len(out) >= 2
    assert all(d.content.startswith(head) for d in out)
    assert "".join(d.content.removeprefix(head) for d in out) == "組2 21 22；組3 31 32；組4 41 42；組5 51 52；"
    # 表頭的框只在第一段；縱向補齊的「項目」與後續各段重複的表頭沒有座標
    assert [text for _, text in _lines(out[0])][:4] == ["項目", "產量值", "AAA", "BBB"]
    assert all(not {"項目", "產量值", "AAA", "BBB"} & {text for _, text in _lines(d)} for d in out[1:])
    all_positions = [p for d in out for p in d.positions]
    assert len(set(all_positions)) == len(all_positions)


def test_table_without_header_cells_repeats_only_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    """TableFormer 沒標任何表頭格：沒有表頭，第一列是資料列，長表分段只重複標題。"""
    monkeypatch.setattr(ck, "TABLE_MAX_CHARS", 30)
    rows = [[f"鍵{r}", f"值{r}"] for r in range(4)]
    page = PageLayout(1, (600.0, 800.0), (_table(1, 100, 4, 2, caption="表3", header_rows=0),), None, None)
    c = _chunker()
    out = c.add_page(_page(page), _glyphs(1, _cell_runs(100, rows))) + c.finish()
    assert len(out) >= 2
    assert all(d.content.startswith("【表格】表3（第 1 頁）；鍵") for d in out)
    assert (
        "".join(d.content.removeprefix("【表格】表3（第 1 頁）；") for d in out)
        == "鍵0 值0；鍵1 值1；鍵2 值2；鍵3 值3；"
    )
    assert [text for _, text in _lines(out[0])][:2] == ["鍵0", "值0"]  # 第一列有框：它是資料，不是合成的表頭


def test_cross_page_table_merges_and_drops_repeated_header() -> None:
    p1 = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 50, 600, 65)), _table(1, 700, 2, 2)), None, None)
    p2 = PageLayout(2, (600.0, 800.0), (_table(2, 50, 2, 2), _region(2, "text", (0, 200, 600, 215))), None, None)
    g1 = _glyphs(
        1, [("前文", (10, 52)), ("項目", (102, 702)), ("數量", (202, 702)), ("甲", (102, 722)), ("1", (202, 722))]
    )
    g2 = _glyphs(
        2, [("項目", (102, 52)), ("數量", (202, 52)), ("乙", (102, 72)), ("2", (202, 72)), ("後文", (10, 202))]
    )
    c = _chunker()
    first = c.add_page(_page(p1), g1)
    assert [d.content for d in first] == ["前文"]  # 頁尾的表留待下一頁
    # 檢查點：跨頁狀態可 JSON 序列化後接續
    c = _chunker(ChunkerCarry.from_json(json.loads(json.dumps(c.carry.to_json()))))
    out = c.add_page(_page(p2), g2) + c.finish()
    table = next(d for d in out if d.level == "table")
    assert table.content == "【表格】（第 1 頁）；項目 數量；甲 1；乙 2；"
    assert (table.page_from, table.page_to) == (1, 2)
    # 第 1 頁的格經檢查點帶到下一頁仍有座標；第 2 頁重複的表頭被略過、不留座標
    assert _lines(table) == [(1, "項目"), (1, "數量"), (1, "甲"), (1, "1"), (2, "乙"), (2, "2")]
    assert [d.content for d in out if d.level == "chunk"] == ["後文"]


def test_cross_page_table_continues_past_its_caption_and_drops_every_repeated_header_row() -> None:
    """表名排在表格之後（Docling 的子節點）不結束表格：頁尾的表照樣接到下一頁。下一頁開頭兩列與兩列表頭都相同才略過。"""
    p1 = PageLayout(
        1,
        (600.0, 800.0),
        (
            _region(1, "text", (0, 50, 600, 65)),
            _table(1, 700, 3, 2, caption="表1 數量", header_rows=2),
            _region(1, "caption", (0, 680, 600, 695), in_table=True),
        ),
        None,
        None,
    )
    p2 = PageLayout(
        2,
        (600.0, 800.0),
        (
            _table(2, 50, 3, 2, caption="表1 數量（續）", header_rows=2),
            _region(2, "caption", (0, 30, 600, 45), in_table=True),
            _region(2, "text", (0, 200, 600, 215)),
        ),
        None,
        None,
    )
    header = [["項目", "數量"], ["名稱", "單位"]]
    g1 = _glyphs(1, [("前文", (10, 52)), ("表1 數量", (10, 682)), *_cell_runs(700, [*header, ["甲", "1"]])])
    g2 = _glyphs(2, [("表1 數量（續）", (10, 32)), *_cell_runs(50, [*header, ["乙", "2"]]), ("後文", (10, 202))])
    c = _chunker()
    assert [d.content for d in c.add_page(_page(p1), g1)] == ["前文"]  # 表名之後頁就結束了，表留待下一頁
    c = _chunker(ChunkerCarry.from_json(json.loads(json.dumps(c.carry.to_json()))))
    out = c.add_page(_page(p2), g2) + c.finish()
    [table] = [d for d in out if d.level == "table"]
    assert table.content == "【表格】表1 數量（第 1 頁）；項目 數量；名稱 單位；甲 1；乙 2；"
    assert (table.page_from, table.page_to) == (1, 2)
    assert _lines(table) == [(1, t) for t in ("項目", "數量", "名稱", "單位", "甲", "1")] + [(2, "乙"), (2, "2")]
    assert [d.content for d in out if d.level == "chunk"] == ["表1 數量\n表1 數量（續）\n後文"]


def test_continuation_whose_first_rows_differ_from_the_header_keeps_them() -> None:
    p1 = PageLayout(1, (600.0, 800.0), (_table(1, 700, 3, 2, header_rows=2),), None, None)
    p2 = PageLayout(2, (600.0, 800.0), (_table(2, 50, 2, 2, header_rows=0),), None, None)
    g1 = _glyphs(1, _cell_runs(700, [["項目", "數量"], ["名稱", "單位"], ["甲", "1"]]))
    g2 = _glyphs(2, _cell_runs(50, [["項目", "數量"], ["乙", "2"]]))  # 只有第一列與表頭相同
    c = _chunker()
    out = c.add_page(_page(p1), g1) + c.add_page(_page(p2), g2) + c.finish()
    assert [d.content for d in out] == ["【表格】（第 1 頁）；項目 數量；名稱 單位；甲 1；項目 數量；乙 2；"]


def test_old_checkpoint_without_header_rows_keeps_the_first_row_as_the_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "TABLE_MAX_CHARS", 24)

    def row(*texts: str) -> list[dict[str, object]]:
        return [{"t": t, "p": None, "b": None} for t in texts]

    table = {
        "page_from": 3,
        "page_to": 3,
        "n_cols": 2,
        "caption": "",
        "rows": [row("項目", "數量"), row("甲", "221"), row("乙", "35")],
        "section_path": [],
    }
    out = _chunker(ChunkerCarry(table=table)).finish()
    assert [d.content for d in out] == [
        "【表格】（第 3 頁）；項目 數量；甲 221；",
        "【表格】（第 3 頁）；項目 數量；乙 35；",
    ]


def _cell(row: int, col: int, header: bool, *, rows: int = 1) -> LayoutTableCell:
    return LayoutTableCell(row, col, rows, 1, header, (0.0, 0.0, 1.0, 1.0))


def test_header_row_count_follows_the_column_header_cells() -> None:
    def count(n_rows: int, cells: Sequence[tuple[LayoutTableCell, str]]) -> int:
        table = LayoutTable(1, (0.0, 0.0, 1.0, 1.0), n_rows, 3, tuple(c for c, _ in cells), "")
        return ck.header_row_count(table, [t for _, t in cells])

    data = [(_cell(2, 0, False), "甲"), (_cell(2, 1, False), "1"), (_cell(2, 2, False), "2")]
    # 兩列表頭；第二列首欄的列標籤沒標表頭（TableFormer 常見），仍算表頭列
    stacked = [(_cell(0, c, True), t) for c, t in enumerate(("項目", "上半年", "下半年"))]
    stacked += [(_cell(1, 0, False), "單位"), (_cell(1, 1, True), "噸"), (_cell(1, 2, True), "噸")]
    assert count(3, stacked + data) == 2
    # 跨兩列的表頭格只算它起始的那一列：第二列起始的格是資料
    spanning = [(_cell(0, 0, True, rows=2), "項目"), (_cell(0, 1, True), "數量"), (_cell(0, 2, True), "金額")]
    spanning += [(_cell(1, 1, False), "5"), (_cell(1, 2, False), "6")]
    assert count(3, spanning + data) == 1
    # 首欄每列都標表頭＝一欄列標題，不是表頭；第一列有未標的資料就沒有表頭
    row_titles = [(_cell(r, 0, True), f"列{r}") for r in range(3)]
    row_titles += [(_cell(r, c, False), f"{r}{c}") for r in range(3) for c in (1, 2)]
    assert count(3, row_titles) == 0
    # 沒有任何表頭格
    assert count(3, [(_cell(r, c, False), f"{r}{c}") for r in range(3) for c in range(3)]) == 0


def test_glyphs_missed_by_layout_are_rescued_by_page_region() -> None:
    """版面模型漏框的字（含沒有格子的空表框住的字）不丟，進整頁兜底框；Docling 框到的字不重複。"""
    empty_table = LayoutTable(1, (0.0, 100.0, 600.0, 400.0), 0, 0, (), "")
    page = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 100, 600, 130)), empty_table), None, None)
    glyphs = _glyphs(1, [("有框的字", (10, 110)), ("漏框的字", (10, 500))])
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert [d.content for d in out] == ["有框的字\n漏框的字"]
    assert c.orphan_glyphs == 4


def _plain_lines(*lines: str) -> GlyphText:
    return GlyphText.join("\n", [GlyphText.plain(line) for line in lines])


def test_split_glyph_text_respects_limit_and_loses_no_characters() -> None:
    limit = 250
    for lines in (["a" * 100] * 5, ["b" * 600], ["c" * 100, "d" * 600, "e" * 30, ""], ["f" * 250, "g" * 250], ["h"]):
        text = _plain_lines(*lines)
        pieces = ck.split_glyph_text(text, limit)
        assert all(len(p.text) <= limit for p in pieces), lines
        assert "".join("".join(p.text.split()) for p in pieces) == "".join(text.text.split()), lines


def test_split_glyph_text_keeps_glyph_boxes_aligned_with_characters() -> None:
    text = _glyphs(1, [("甲" * 120, (10, 100)), ("乙" * 120, (10, 130)), ("丙" * 120, (10, 160))])
    pieces = ck.split_glyph_text(text, 250)
    assert len(pieces) == 2
    assert len(pieces[0].text) <= 250
    for piece in pieces:
        assert len(piece.glyphs) == len(piece.text)
        assert all((g is None) == ch.isspace() for g, ch in zip(piece.glyphs, piece.text, strict=True))


_PARAGRAPH = (
    "本節說明合成樣本的整理方式，第一批樣本共有128筆，平均長度為3.21單位，比第二批的3.08單位高出4.2%，"
    "差異主要來自分組方式不同，以及部分欄位在整理時合併計算，其中長度最大者為甲組之9.9單位，最小者為丙組之0.5單位。"
    "第二批樣本的處理步驟與第一批相同，但是增加了一道人工覆核，覆核後剔除重複紀錄7筆，保留比例為93.8%。"
    "比較兩批結果可以看出，整體分布沒有明顯改變，只有尾端的少數項目略微增加。"
    "另外，甲組、乙組、丙組、丁組、戊組、己組及庚組等七個分組，數值較前一輪變動幅度都在5%以內。"
)


def _wrapped(text: str, width: int) -> list[str]:
    """版面自動換行：每 width 字一行，與句子邊界無關。"""
    return [text[i : i + width] for i in range(0, len(text), width)]


def test_oversized_region_is_cut_at_sentence_ends_not_at_wrapped_lines() -> None:
    """PDF 一個區塊超過單片上限時，切點在句末標點：一句話不被拆到兩個切片（反白才會停在完整的一句）。

    版面換行（每 38 字一行）是版面產物、與句界無關；依換行切，切片會停在句子中間，
    下一片從半句開始，引用反白只畫得到被截斷的半句。
    """
    lines = [(line, (10.0, 100.0 + 15 * i)) for i, line in enumerate(_wrapped(_PARAGRAPH, 38))]
    page = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 90, 600, 720)),), None, None)
    c = _chunker(flat_max_chars=240)
    out = c.add_page(_page(page), _glyphs(1, lines)) + c.finish()
    assert len(out) >= 2
    flat = ["".join(d.content.split()) for d in out]
    assert all(chunk.endswith("。") for chunk in flat), flat
    sentences = [s + "。" for s in _PARAGRAPH.split("。") if s]
    for sentence in sentences:
        assert sum(sentence in chunk for chunk in flat) == 1, sentence
    assert "".join(flat) == _PARAGRAPH
    for draft in out:  # 逐行座標仍指向各片自己的原文
        assert "".join(text for _, text in _lines(draft)) == "".join(draft.content.split())


def test_split_glyph_text_cuts_at_the_last_sentence_end_inside_the_window() -> None:
    text = GlyphText.plain("甲" * 40 + "。" + "乙" * 40 + "。" + "丙" * 60)
    pieces = ck.split_glyph_text(text, 100)
    assert [p.text for p in pieces] == ["甲" * 40 + "。" + "乙" * 40 + "。", "丙" * 60]


def test_split_glyph_text_without_sentence_end_falls_back_to_the_last_line_break() -> None:
    """沒有句末標點的區塊（目錄、條列）退回在換行處切，不在行中間硬切。"""
    text = _plain_lines("第一章 總則" + "壹" * 30, "第二章 定義" + "貳" * 30, "第三章 罰則" + "參" * 30)
    pieces = ck.split_glyph_text(text, 100)
    assert [p.text.strip() for p in pieces] == [
        "第一章 總則" + "壹" * 30 + "\n" + "第二章 定義" + "貳" * 30,
        "第三章 罰則" + "參" * 30,
    ]


def test_split_glyph_text_hard_cuts_a_single_unbroken_run() -> None:
    pieces = ck.split_glyph_text(GlyphText.plain("字" * 250), 100)
    assert [len(p.text) for p in pieces] == [100, 100, 50]


def test_split_glyph_text_without_sentence_end_prefers_a_clause_end_over_a_wrapped_line() -> None:
    """超過窗口的長句沒有句界時，切在子句（，、：）之後；換行是版面產物，會把詞切成兩半。"""
    source = "甲" * 50 + "，" + "乙" * 50 + "，" + "丙" * 50
    text = _plain_lines(*[source[i : i + 23] for i in range(0, len(source), 23)])
    pieces = ck.split_glyph_text(text, 120)
    assert "".join("".join(p.text.split()) for p in pieces) == source
    assert "".join(pieces[0].text.split()).endswith("，")
    assert all(len(p.text) <= 120 for p in pieces)


def _two_page_chunks(first: str, second: str, limit: int, *, width: int = 30) -> list[ck.ChunkDraft]:
    """第 1 頁一個區塊 *first*、第 2 頁一個區塊 *second*（各依 *width* 字換行），平切上限 *limit*。"""

    def page(no: int, text: str) -> tuple[PageLayout, GlyphText]:
        lines = [(line, (10.0, 100.0 + 15 * i)) for i, line in enumerate(_wrapped(text, width))]
        layout = PageLayout(no, (600.0, 800.0), (_region(no, "text", (0, 90, 600, 90 + 15 * len(lines))),), None, None)
        return _page(layout), _glyphs(no, lines)

    c = _chunker(flat_max_chars=limit)
    out: list[ck.ChunkDraft] = []
    for no, text in ((1, first), (2, second)):
        layout, glyphs = page(no, text)
        out += c.add_page(layout, glyphs)
    return out + c.finish()


def _flat(draft: ck.ChunkDraft) -> str:
    return "".join(draft.content.split())


def test_unfinished_sentence_is_completed_from_the_next_page_before_the_cut() -> None:
    """上一頁的句子還沒說完、下一頁的區塊又放不進同一片時，先把下一頁開頭補到句末再切：
    句子跨頁交界不會被切成兩個切片。"""
    first = "甲" * 30 + "。" + "乙" * 60  # 結尾沒收句
    second = "丙" * 10 + "。" + "丁" * 50 + "。" + "戊" * 40 + "。"
    out = _two_page_chunks(first, second, 120)
    assert [_flat(d) for d in out] == [first + "丙" * 10 + "。", "丁" * 50 + "。" + "戊" * 40 + "。"]
    assert (out[0].page_from, out[0].page_to) == (1, 2)
    positions = [pos for d in out for pos in d.positions]
    assert len(set(positions)) == len(positions)  # 補進來的頭與剩下的部分沒有重複的框
    for draft in out:
        assert "".join(text for _, text in _lines(draft)) == _flat(draft)


def test_finished_sentence_is_not_extended_from_the_next_page() -> None:
    first = "甲" * 30 + "。" + "乙" * 60 + "。"
    second = "丙" * 10 + "。" + "丁" * 50 + "。" + "戊" * 40 + "。"
    out = _two_page_chunks(first, second, 120)
    assert [_flat(d) for d in out] == [first, second]


def test_dangling_clause_is_completed_even_when_no_sentence_end_fits() -> None:
    """下一頁開頭是「如下：」加一串沒有句末標點的條列時，補到子句界：「合計值」與「如下：」不拆在兩片。"""
    first = "甲" * 30 + "，合計值"
    second = "如下：" + "".join(f"{i}.乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙乙" for i in range(1, 6))
    out = _two_page_chunks(first, second, 100)
    assert _flat(out[0]) == first + "如下："
    assert _flat(out[1]).startswith("1.乙")


def test_unfinished_sentence_stays_cut_when_its_end_does_not_fit() -> None:
    """下一頁的句子補不進剩下的字數就維持原樣切開，不為了補句把切片撐過編碼預算。"""
    first = "甲" * 30 + "。" + "乙" * 60
    second = "丙" * 60 + "。" + "丁" * 40 + "。"
    out = _two_page_chunks(first, second, 120)
    assert [_flat(d) for d in out] == [first, second]
    assert all(len(d.content) <= 120 for d in out)


def test_long_region_is_split_with_per_line_positions() -> None:
    lines = [(f"第{i}行" + "字" * 20, (10.0, 100.0 + 15 * i)) for i in range(40)]  # 約 1000 字
    page = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 90, 600, 720)),), None, None)
    c = _chunker()
    out = c.add_page(_page(page), _glyphs(1, lines)) + c.finish()
    assert len(out) >= 2
    assert all(len(d.content) <= ck.FLAT_MAX_CHARS for d in out)
    all_positions = [pos for d in out for pos in d.positions]
    assert len(set(all_positions)) == len(all_positions)  # 同一個框不重複出現在多片
    assert all(pos[4] - pos[2] < 40 for pos in all_positions)  # 逐行外框（單行高），不是整個大區塊的框
    assert len(all_positions) >= 40  # 每行一個
    # 切成多片後，每片的逐行座標仍指向自己原文裡的那一行
    for draft in out:
        assert [text for _, text in _lines(draft)] == [line for line in draft.content.split("\n") if line]


def test_merged_cell_fill_and_repeated_header_are_synthetic_without_boxes() -> None:
    """合併儲存格逐列補齊的文字、後續分段重複的表頭都是合成字：同一格的框不能出現在兩個位置（逐字配對會互搶字）。"""
    cells = (
        LayoutTableCell(0, 0, 1, 1, True, (100.0, 100.0, 190.0, 115.0)),
        LayoutTableCell(0, 1, 1, 1, True, (200.0, 100.0, 290.0, 115.0)),
        LayoutTableCell(1, 0, 2, 1, False, (100.0, 120.0, 190.0, 155.0)),  # 縱向合併兩列
        LayoutTableCell(1, 1, 1, 1, False, (200.0, 120.0, 290.0, 135.0)),
        LayoutTableCell(2, 1, 1, 1, False, (200.0, 140.0, 290.0, 155.0)),
    )
    table = LayoutTable(1, (100.0, 100.0, 300.0, 160.0), 3, 2, cells, "")
    page = PageLayout(1, (600.0, 800.0), (table,), None, None)
    glyphs = _glyphs(
        1, [("科", (102, 102)), ("數", (202, 102)), ("水", (102, 122)), ("1", (202, 122)), ("2", (202, 142))]
    )
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert [d.content for d in out] == ["【表格】（第 1 頁）；科 數；水 1；水 2；"]  # 第二列的「水」是補齊的合成字
    assert len(out[0].positions) == 5  # 5 個真實的格各一個框；合併格補齊的第 6 份文字沒有框
    assert len(set(out[0].positions)) == len(out[0].positions)
    assert _lines(out[0]) == [(1, "科"), (1, "數"), (1, "水"), (1, "1"), (1, "2")]  # 補齊的「水」沒有座標


def test_long_table_segments_repeat_the_header_without_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "TABLE_MAX_CHARS", 20)
    rows = 6
    page = PageLayout(1, (600.0, 800.0), (_table(1, 100, rows, 2),), None, None)
    glyphs = _glyphs(
        1,
        [
            (f"{'表頭' if r == 0 else '列' + str(r)}{col}", (102 + 100 * col, 102 + 20 * r))
            for r in range(rows)
            for col in range(2)
        ],
    )
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()
    assert len(out) >= 2
    assert all(d.level == "table" for d in out)
    all_positions = [p for d in out for p in d.positions]
    assert len(set(all_positions)) == len(all_positions)  # 表頭格只在第一段有框
    assert len(out[1].positions) < len(out[0].positions) + 2
    assert [text for _, text in _lines(out[0])][:2] == ["表頭0", "表頭1"]
    assert all(not text.startswith("表頭") for _, text in _lines(out[1]))  # 重複的表頭是合成字
    for draft in out:
        assert all(text and text in draft.content for _, text in _lines(draft))


def _wide_table(header: str, note: str) -> tuple[LayoutTable, GlyphText]:
    """兩欄兩列（表頭＋一列）：首欄 40pt、次欄 400pt，次欄的字每 40 字換一行。回傳版面與逐字序列。"""
    height = 12 * max(len(header), len(note)) / 40 + 12
    tops = (20.0, 20.0 + height)
    cells = tuple(
        LayoutTableCell(r, c, 1, 1, r == 0, (left, tops[r], right, tops[r] + height - 4))
        for r in range(2)
        for c, (left, right) in enumerate(((50.0, 90.0), (100.0, 510.0)))
    )
    runs = [("項目", (52.0, tops[0] + 1)), ("甲", (52.0, tops[1] + 1))]
    for top, text in zip(tops, (header, note), strict=True):
        runs += [(text[i : i + 40], (102.0, top + 1 + 12 * (i // 40))) for i in range(0, len(text), 40)]
    return LayoutTable(1, (50.0, 20.0, 510.0, 20.0 + 2 * height), 2, 2, cells, "表9"), _glyphs(1, runs)


def _assert_every_glyph_belongs_to_one_chunk(drafts: Sequence[ck.ChunkDraft], glyphs: GlyphText) -> None:
    """逐行座標：每個字的字框在所有切片裡恰好出現一次，且指向同一個字。positions：把所有切片的框一起交給
    `partition_glyphs`，每片分回的字就是它逐行座標涵蓋的字。"""
    printed = {
        (round(g.box[0], 2), round(g.box[1], 2)): "，" if ch == "；" else ch
        for ch, g in zip(glyphs.text, glyphs.glyphs, strict=True)
        if g is not None
    }
    seen: list[tuple[float, float]] = []
    owned: list[str] = []
    for draft in drafts:
        chars = ""
        for run in draft.line_runs:
            assert run.end - run.start == len(run.edges)
            for ch, edge in zip(draft.content[run.start : run.end], run.edges, strict=True):
                if edge is not None:
                    assert run.rect[0] <= edge[0]
                    assert edge[1] <= run.rect[2]
                    assert printed[(edge[0], run.rect[1])] == ch
                    seen.append((edge[0], run.rect[1]))
                    chars += ch
        owned.append(chars)
    assert sorted(seen) == sorted(printed)

    boxes = [(at, position[1:]) for at, draft in enumerate(drafts) for position in draft.positions]
    parts = partition_glyphs(glyphs, 1, [box for _, box in boxes])
    regained = [""] * len(drafts)
    for (at, _), part in zip(boxes, parts, strict=True):
        regained[at] += "".join(part.text.split()).replace("；", "，")
    assert [sorted(text) for text in regained] == [sorted(text) for text in owned]


def test_an_overlong_row_is_split_and_every_glyph_stays_with_its_own_chunk() -> None:
    sentence = "第{:02d}點應於期限內申報；逾期者依規定辦理，並副知主管機關。"
    note = "".join(sentence.format(i) for i in range(34))
    table, glyphs = _wide_table("說明", note)
    c = _chunker()
    out = c.add_page(_page(PageLayout(1, (600.0, 800.0), (table,), None, None)), glyphs) + c.finish()
    head = "【表格】表9（第 1 頁）；項目 說明；"
    assert len(out) == 3
    assert all(d.level == "table" and d.content.startswith(head) for d in out)
    assert all(len(d.content) <= ck.TABLE_MAX_CHARS for d in out)
    assert all(d.content.endswith(("。；", "，；")) for d in out)  # 切在句末或格內的分號（寫成逗號）之後
    text = "".join(d.content.removeprefix(head).removesuffix("；") for d in out).replace(" ", "")
    assert text == "甲" + note.replace("；", "，")
    _assert_every_glyph_belongs_to_one_chunk(out, glyphs)


def test_an_overlong_header_keeps_its_glyphs_once_and_repeats_without_coordinates() -> None:
    header = "說明" + "一二三四五六七八九，" * 25
    note = "甲乙丙丁戊己庚辛壬癸，" * 26
    table, glyphs = _wide_table(header, note)
    c = _chunker()
    out = c.add_page(_page(PageLayout(1, (600.0, 800.0), (table,), None, None)), glyphs) + c.finish()
    assert len(out) == 2
    assert all(len(d.content) <= ck.TABLE_MAX_CHARS for d in out)
    assert header in out[0].content.replace(" ", "")
    assert out[1].content.startswith("【表格】表9（第 1 頁）；項目 說明")
    assert note in out[1].content.replace(" ", "")
    _assert_every_glyph_belongs_to_one_chunk(out, glyphs)


# ---- 視覺轉寫切片與 context_header ----------------------------------------------------------------------------


def test_visual_chunk_sits_in_reading_order_with_the_picture_box_as_position() -> None:
    page = PageLayout(
        1,
        (600.0, 800.0),
        (
            _region(1, "text", (0, 100, 600, 115)),
            _region(1, "picture", (50, 200, 350, 400)),
            _region(1, "text", (0, 420, 600, 435)),
        ),
        None,
        None,
    )
    glyphs = _glyphs(1, [("圖前文字。", (10, 102)), ("圖後文字。", (10, 422))])
    c = _chunker()
    out = c.add_page(_page(page), glyphs, {1: "【流程圖】申請流程\n甲→乙"}) + c.finish()
    assert [d.content for d in out] == ["圖前文字。", "【流程圖】申請流程\n甲→乙", "圖後文字。"]
    visual = out[1]
    assert (visual.level, visual.page_from, visual.page_to) == ("chunk", 1, 1)
    assert visual.positions == ((1, 50, 400, 350, 600),)  # 圖區使用者空間外框


def test_empty_image_table_becomes_a_visual_chunk_with_the_table_box() -> None:
    empty = LayoutTable(1, (100.0, 300.0, 400.0, 500.0), 2, 2, (), "")
    page = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 100, 600, 115)), empty), None, None)
    glyphs = _glyphs(1, [("前言。", (10, 102))])
    c = _chunker()
    out = c.add_page(_page(page), glyphs, {1: "【表格】項目 數量；甲 221；"}) + c.finish()
    assert [d.content for d in out] == ["前言。", "【表格】項目 數量；甲 221；"]
    assert out[1].positions == ((1, 100, 300, 400, 500),)


def test_page_without_visuals_is_unchanged() -> None:
    page = PageLayout(1, (600.0, 800.0), (_region(1, "picture", (50, 200, 350, 400)),), None, None)
    c = _chunker()
    assert c.add_page(_page(page), _glyphs(1, [])) + c.finish() == []


def test_long_visual_text_is_split_with_the_marker_repeated() -> None:
    lines = [f"節點{i}→節點{i + 1}" for i in range(200)]
    pieces = ck.visual_pieces("【流程圖】大流程\n" + "\n".join(lines), ck.FLAT_MAX_CHARS)
    assert len(pieces) >= 2
    assert all(len(p) <= ck.FLAT_MAX_CHARS for p in pieces)
    assert pieces[0].startswith("【流程圖】大流程")
    assert all(p.startswith("【流程圖】（續）") for p in pieces[1:])
    assert "".join(p.replace("【流程圖】（續）\n", "") for p in pieces).replace("\n", "") != ""
    assert ck.visual_pieces("   ", 10) == []


def _cut_pages(
    monkeypatch: pytest.MonkeyPatch, first_line: str, second_line: str, *, heading: str = "第二章 作業方式"
) -> list:
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 20)
    layouts = [
        PageLayout(
            1,
            (600.0, 800.0),
            (_region(1, "section_header", (0, 50, 600, 65)), _region(1, "text", (0, 100, 600, 115))),
            None,
            None,
        ),
        PageLayout(2, (600.0, 800.0), (_region(2, "text", (0, 100, 600, 115)),), None, None),
    ]
    glyphs = [_glyphs(1, [(heading, (10, 52)), (first_line, (10, 102))]), _glyphs(2, [(second_line, (10, 102))])]
    c = _chunker()
    out = []
    for layout, g in zip(layouts, glyphs, strict=True):
        out += c.add_page(_page(layout), g)
    return out + c.finish()


def test_cross_page_unfinished_sentence_gets_section_title_and_lead_in_context_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _cut_pages(monkeypatch, "甲單位應於每年三月前", "完成登錄作業。")
    text = [d for d in out if "完成登錄" in d.content]
    assert len(text) == 1
    assert text[0].page_from == 2
    assert text[0].context_header == "第二章 作業方式｜承上：甲單位應於每年三月前"
    assert text[0].content == "完成登錄作業。"  # content 原文不動
    assert all(d.context_header == "" for d in out if d is not text[0])


def test_finished_sentence_before_the_cut_needs_no_context_header(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _cut_pages(monkeypatch, "甲單位應於每年三月前登錄。", "下一段從新句子開始。")
    assert [d.context_header for d in out] == ["", "", ""][: len(out)]


def test_context_header_without_a_section_title_is_just_the_lead(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ck._context_header("", "承接的句首") == "承上：承接的句首"  # pyright: ignore[reportPrivateUsage]
    assert ck._context_header("標題", "句首") == "標題｜承上：句首"  # pyright: ignore[reportPrivateUsage]


def test_section_lead_state_survives_the_carry_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 20)
    page1 = PageLayout(
        1,
        (600.0, 800.0),
        (_region(1, "section_header", (0, 50, 600, 65)), _region(1, "text", (0, 100, 600, 115))),
        None,
        None,
    )
    page2 = PageLayout(2, (600.0, 800.0), (_region(2, "text", (0, 100, 600, 115)),), None, None)
    c1 = _chunker()
    c1.add_page(_page(page1), _glyphs(1, [("第二章 作業方式", (10, 52)), ("甲單位應於每年三月前", (10, 102))]))
    resumed = _chunker(ChunkerCarry.from_json(json.loads(json.dumps(c1.carry.to_json()))))
    out = resumed.add_page(_page(page2), _glyphs(2, [("完成登錄作業。", (10, 102))])) + resumed.finish()
    assert [d.context_header for d in out if "完成登錄" in d.content] == ["第二章 作業方式｜承上：甲單位應於每年三月前"]


def test_heading_stack_hierarchy_popping_maintains_section_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 20)
    page = PageLayout(
        1,
        (600.0, 800.0),
        (
            _region(1, "title", (0, 10, 600, 30), level=1),
            _region(1, "text", (0, 40, 600, 60)),
            _region(1, "section_header", (0, 70, 600, 90), level=2),
            _region(1, "text", (0, 100, 600, 120)),
            _region(1, "section_header", (0, 130, 600, 150), level=3),
            _region(1, "text", (0, 160, 600, 180)),
            _region(1, "section_header", (0, 190, 600, 210), level=2),
            _region(1, "text", (0, 220, 600, 240)),
            _region(1, "title", (0, 250, 600, 270), level=1),
            _region(1, "text", (0, 280, 600, 300)),
        ),
        None,
        None,
    )
    glyphs = _glyphs(
        1,
        [
            ("第一章 總則", (10, 12)),
            ("第一章前言說明內文。", (10, 42)),
            ("第一節 目的", (10, 72)),
            ("說明本計畫目的內文。", (10, 102)),
            ("一、 背景說明", (10, 132)),
            ("計畫執行背景內文。", (10, 162)),
            ("第二節 範圍", (10, 192)),
            ("本計畫涵蓋範圍內文。", (10, 222)),
            ("第二章 執行方式", (10, 252)),
            ("各項執行方式說明內文。", (10, 282)),
        ],
    )
    c = _chunker()
    out = c.add_page(_page(page), glyphs) + c.finish()

    # 驗證每個片段的 section_path 正確反映層級彈出
    p1 = next(d for d in out if "第一章前言" in d.content)
    assert p1.section_path == ("第一章 總則",)

    p2 = next(d for d in out if "說明本計畫目的" in d.content)
    assert p2.section_path == ("第一章 總則", "第一節 目的")

    p3 = next(d for d in out if "計畫執行背景" in d.content)
    assert p3.section_path == ("第一章 總則", "第一節 目的", "一、 背景說明")

    # 第二節 (level 2) 彈出 level 3 與前一個 level 2
    p4 = next(d for d in out if "本計畫涵蓋範圍" in d.content)
    assert p4.section_path == ("第一章 總則", "第二節 範圍")

    # 第二章 (level 1) 彈出所有 level >= 1
    p5 = next(d for d in out if "各項執行方式說明" in d.content)
    assert p5.section_path == ("第二章 執行方式",)


def test_cross_page_heading_stack_retention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 20)
    page1 = PageLayout(
        1,
        (600.0, 800.0),
        (_region(1, "title", (0, 10, 600, 30), level=1), _region(1, "text", (0, 40, 600, 60))),
        None,
        None,
    )
    page2 = PageLayout(2, (600.0, 800.0), (_region(2, "text", (0, 40, 600, 60)),), None, None)
    page3 = PageLayout(
        3,
        (600.0, 800.0),
        (_region(3, "title", (0, 10, 600, 30), level=1), _region(3, "text", (0, 40, 600, 60))),
        None,
        None,
    )
    c = _chunker()
    out = c.add_page(_page(page1), _glyphs(1, [("第一章 計畫概述", (10, 12)), ("第一頁內文。", (10, 42))]))
    out += c.add_page(_page(page2), _glyphs(2, [("第二頁跨頁無標題內文。", (10, 42))]))
    out += (
        c.add_page(_page(page3), _glyphs(3, [("第二章 執行成效", (10, 12)), ("第三頁內文。", (10, 42))])) + c.finish()
    )

    d1 = next(d for d in out if "第一頁內文" in d.content)
    assert d1.section_path == ("第一章 計畫概述",)

    # 跨頁第二頁無標題，沿用前頁的 section_path
    d2 = next(d for d in out if "第二頁跨頁" in d.content)
    assert d2.section_path == ("第一章 計畫概述",)

    # 第三頁新章節更新
    d3 = next(d for d in out if "第三頁內文" in d.content)
    assert d3.section_path == ("第二章 執行成效",)


def test_page_without_headings_leaves_section_path_empty() -> None:
    page1 = PageLayout(1, (600.0, 800.0), (_region(1, "text", (0, 40, 600, 60)),), None, None)
    page2 = PageLayout(2, (600.0, 800.0), (_region(2, "text", (0, 40, 600, 60)),), None, None)
    c = _chunker()
    out = c.add_page(_page(page1), _glyphs(1, [("無標題第一頁內文。", (10, 42))]))
    out += c.add_page(_page(page2), _glyphs(2, [("無標題第二頁內文。", (10, 42))]))
    out += c.finish()

    assert len(out) >= 1
    assert all(d.section_path == () for d in out)


# ── 每頁重複的無編號標題＝版面裝飾，不是章節 ───────────────────────────────────────────────────────────


def _pages_with_heading(
    heading: str, on_pages: set[int], total: int, *, label: str = "section_header"
) -> list[ck.ChunkDraft]:
    """第 1 頁先有一個有編號的章標題；`heading` 出現在 `on_pages` 指定的頁；每頁一段內文。"""
    c = _chunker()
    out: list[ck.ChunkDraft] = []
    for n in range(1, total + 1):
        items = []
        runs = []
        y = 10
        if n == 1:
            items.append(_region(n, "title", (0, y, 600, y + 20), level=1))
            runs.append(("第一章 總則", (10, y + 2)))
            y += 30
        if n in on_pages:
            items.append(_region(n, label, (0, y, 600, y + 20), level=1))
            runs.append((heading, (10, y + 2)))
            y += 30
        items.append(_region(n, "text", (0, y, 600, y + 20)))
        runs.append((f"第{n}頁的內文。", (10, y + 2)))
        out += c.add_page(_page(PageLayout(n, (600.0, 800.0), tuple(items), None, None)), _glyphs(n, runs))
    return out + c.finish()


def _path_of(out: list[ck.ChunkDraft], marker: str) -> tuple[str, ...]:
    return next(d for d in out if marker in d.content).section_path


def test_unnumbered_heading_printed_on_most_pages_stops_being_a_section_once_it_is_clearly_page_furniture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 判定為裝飾後不再因它換片，所以用小的字數上限讓每頁各自開片，才看得出「之後開的片」不再帶它
    monkeypatch.setattr(ck, "FLAT_MAX_CHARS", 12)
    out = _pages_with_heading("注意事項摘要", set(range(1, 13)), 12)

    # 還看不出是裝飾的前幾頁照舊收進路徑
    assert _path_of(out, "第2頁的內文") == ("第一章 總則", "注意事項摘要")
    # 第 5 頁起判定為裝飾：從路徑拿掉，之後的切片不再帶它
    assert _path_of(out, "第9頁的內文") == ("第一章 總則",)
    assert _path_of(out, "第12頁的內文") == ("第一章 總則",)


def test_numbered_heading_repeated_on_every_page_is_still_a_section() -> None:
    out = _pages_with_heading("第一節 說明", set(range(1, 13)), 12)
    assert _path_of(out, "第12頁的內文") == ("第一章 總則", "第一節 說明")


def test_unnumbered_heading_that_recurs_only_a_few_times_is_kept() -> None:
    # 「結論」在 12 頁裡只出現 4 頁：次數不到門檻，且占比低
    out = _pages_with_heading("結論", {2, 5, 8, 11}, 12)
    assert _path_of(out, "第11頁的內文") == ("第一章 總則", "結論")


def test_same_heading_twice_on_one_page_counts_as_one_page() -> None:
    carry = ChunkerCarry()
    chunker = _chunker(carry)
    carry.page_sizes = dict.fromkeys(range(1, 13), (600.0, 800.0))
    carry.page_sizes[12] = (600.0, 800.0)
    for _ in range(4):  # 同一頁（第 12 頁）內重複出現
        assert chunker._is_repeated_page_furniture("某標題") is False
    assert carry.heading_pages["某標題"] == [1, 12]


def test_heading_pages_survive_the_checkpoint_round_trip_and_old_checkpoints_still_load() -> None:
    carry = ChunkerCarry(heading_pages={"某標題": [3, 7]})
    restored = ChunkerCarry.from_json(json.loads(json.dumps(carry.to_json())))
    assert restored.heading_pages == {"某標題": [3, 7]}

    old = carry.to_json()
    del old["heading_pages"]  # 本欄位出現之前存下的檢查點
    assert ChunkerCarry.from_json(old).heading_pages == {}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("說明如下。另見附件", ("另見附件", False)),
        ("說明如下。」", ("", False)),
        # 半形句點也算句末：英文段落的句首要是最後一句，不是整節開頭
        ("Total 5 mg/L. Next sentence", ("Next sentence", False)),
        ("Done.", ("", False)),
    ],
)
def test_unfinished_lead_recognises_ascii_sentence_ends(text: str, expected: tuple[str, bool]) -> None:
    assert ck._unfinished_lead(text) == expected


# ---- 呼叫端傳入的判斷 ---------------------------------------------------------------------------------------


def test_heading_of_decides_what_a_heading_is_and_how_deep_it_sits() -> None:
    """層級以呼叫端回傳的為準（不是版面模型給的）；回 None 的區塊不動標題堆疊。"""
    seen: list[tuple[str, str, int]] = []
    levels = {"甲節": 1, "乙節": 2, "丙節": 2}

    def heading_of(label: str, text: str, level: int) -> Heading | None:
        seen.append((label, text, level))
        return Heading(text, levels[text], numbered=True) if text in levels else None

    texts = ["甲節", "乙節", "一般內文。", "丙節"]
    items = tuple(_region(1, "text", (0, 10 + 30 * i, 600, 30 + 30 * i), level=5) for i in range(len(texts)))
    c = StreamingChunker(partition_glyphs, heading_of=heading_of, visual_kind_of=_visual_kind_of)
    c.add_page(
        _page(PageLayout(1, (600.0, 800.0), items, None, None)),
        _glyphs(1, [(t, (10, 12 + 30 * i)) for i, t in enumerate(texts)]),
    )
    assert seen == [("text", t, 5) for t in texts]
    assert c.carry.heading_stack == [["甲節", 1], ["丙節", 2]]


def test_visual_kind_comes_from_the_caller_for_the_whole_text_and_falls_back_to_each_piece() -> None:
    def kind_of(text: str) -> str:
        return "kind-a" if text.startswith("A") else ""

    whole = ck.visual_drafts("A" * 30, page=1, box=(0.0, 0.0, 1.0, 1.0), flat_max_chars=20, visual_kind_of=kind_of)
    assert [d.visual_kind for d in whole] == ["kind-a", "kind-a"]
    later = ck.visual_drafts("前言\nA段落", page=1, box=(0.0, 0.0, 1.0, 1.0), flat_max_chars=4, visual_kind_of=kind_of)
    assert [d.visual_kind for d in later] == ["", "kind-a"]


# ---- 跨版本的狀態相容 ---------------------------------------------------------------------------------------

#: 解析到一半的文件存下的狀態。鍵名、順序與取位都是格式的一部分：換了版本要接得回來。
_SAVED_STATE = (
    '{"text": "表甲註", "text_positions": [[1, 0, 55, 600, 75]], "text_page_from": 1, "text_page_to": 1, '
    '"table": {"page_from": 1, "page_to": 1, "n_cols": 1, "caption": "表甲", "header_rows": 1, '
    '"rows": [[{"t": "項目", "p": 1, "b": [100.0, 95.0, 200.0, 115.0], '
    '"g": [{"p": 1, "s": 0, "e": 2, "r": [102.33, 100.0, 121.85, 109.13], '
    '"x": [[102.33, 111.83], [112.35, 121.85]]}]}]], "section_path": ["第一章 總則"]}, '
    '"section_title": "第一章 總則", "heading_stack": [["第一章 總則", 1]], "heading_pages": {}, '
    '"text_section_path": ["第一章 總則"], "text_header": "", "text_lead": "", "continuation_lead": "", '
    '"text_body_from": 0, "text_runs": [{"p": 1, "s": 0, "e": 3, "r": [10.0, 60.0, 39.53, 69.13], '
    '"x": [[10.0, 19.5], [20.01, 29.51], [30.03, 39.53]]}], "page_sizes": {"1": [600.0, 800.0]}}'
)


def test_saved_state_keeps_its_shape() -> None:
    """座標已是使用者空間、帶小數：狀態裡的逐行座標取到小數第二位。"""

    def line(text: str, x: float, y: float) -> GlyphText:
        boxes = [(x + 10.0137 * i, y, x + 10.0137 * i + 9.5, y + 9.126) for i in range(len(text))]
        return GlyphText(text, tuple(Glyph(1, b, b) for b in boxes)) + GlyphText.plain("\n")

    cell = LayoutTableCell(0, 0, 1, 1, True, (100.0, 95.0, 200.0, 115.0))
    page = PageLayout(
        1,
        (600.0, 800.0),
        (
            LayoutRegion(1, "title", False, (0.0, 755.0, 600.0, 775.0)),
            LayoutRegion(1, "text", False, (0.0, 715.0, 600.0, 735.0)),
            LayoutTable(1, (100.0, 95.0, 200.0, 115.0), 1, 1, (cell,), "表甲"),
            LayoutRegion(1, "caption", False, (0.0, 55.0, 600.0, 75.0), in_table=True),
        ),
        None,
        None,
        page_box=(0.0, 0.0, 600.0, 800.0),
    )
    glyphs = (
        line("第一章 總則", 10.0, 760.0)
        + line("前文一句", 10.0, 720.0)
        + line("項目", 102.333, 100.0)
        + line("表甲註", 10.0, 60.0)
    )
    c = _chunker()
    assert [d.content for d in c.add_page(page, glyphs)] == ["第一章 總則\n前文一句"]
    assert json.dumps(c.carry.to_json(), ensure_ascii=False) == _SAVED_STATE


def test_saved_state_resumes_with_its_line_runs() -> None:
    out = _chunker(ChunkerCarry.from_json(json.loads(_SAVED_STATE))).finish()
    assert [(d.level, d.content) for d in out] == [("table", "【表格】表甲（第 1 頁）；項目；"), ("chunk", "表甲註")]
    assert [_lines(d) for d in out] == [[(1, "項目")], [(1, "表甲註")]]


def test_heading_stack_survives_the_carry_round_trip() -> None:
    carry = ChunkerCarry(heading_stack=[["第一章", 1], ["第二節", 2]])
    restored = ChunkerCarry.from_json(json.loads(json.dumps(carry.to_json())))
    assert restored.heading_stack == [["第一章", 1], ["第二節", 2]]
