"""文字區塊的逐行座標：區塊原文每一行落在頁面上的位置，句子由字元區間取矩形。

座標在組區塊的同一刻、從同一份逐字序列（`glyph_text.GlyphText`）記下：區塊與座標一起建、一起搬、一起丟，
不需要事後對齊或回填。記到「行」與行內每個字的左右邊界，所以座標與切句規則無關，改切句不必重算。

合成字（表格標頭、格與格之間的空白）沒有字框，不在任何一行裡。
座標存進資料庫的形狀由消費端決定（`ingest.chunker` 的跨頁狀態另有自己的形狀）。
本模組是純 Python，不需要任何 extra。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from rag_ocr_core.pdf.box import Box
from rag_ocr_core.pdf.glyph_text import Glyph, GlyphText
from rag_ocr_core.pdf.line_grouping import line_groups, separable_glyphs


@dataclass(frozen=True, slots=True)
class LineRun:
    """區塊原文 ``[start, end)`` 在某一頁的一行。"""

    page: int
    """1 起算。"""
    start: int
    end: int
    """區塊原文的字元位置（Python code point），不含 ``end``。"""
    rect: Box
    """整行矩形。"""
    edges: tuple[tuple[float, float] | None, ...]
    """``start`` 起每個字的（左, 右）邊界，長度＝``end - start``；沒有字框或畫不出的字是 None。"""


type PageView = tuple[float, float]
"""一頁的可見寬高（pt），與 pdf.js ``getViewport({ scale: 1 })`` 相同。"""
type ChunkLines = tuple[str, tuple[LineRun, ...], Mapping[int, PageView]]
"""（區塊原文, 逐行座標, 頁碼 → 頁面寬高）。沒記下頁面尺寸時第三項是空的。"""


def line_runs(text: GlyphText, page_text: GlyphText | None = None) -> tuple[LineRun, ...]:
    """*text* 的逐行座標，位置以 *text* 內的字元位置表示。

    *page_text* 是 *text* 所在頁的完整逐字序列（`glyphs.text_layer_glyphs`／`glyphs.ocr_glyphs`），
    給了才避得開縫裡與邊緣的段外字。
    """
    by_page: dict[int, list[tuple[int, Glyph]]] = {}
    for index, glyph in enumerate(text.glyphs):
        if glyph is not None:
            by_page.setdefault(glyph.page, []).append((index, glyph))

    page_order = {} if page_text is None else {id(g): i for i, g in enumerate(page_text.glyphs) if g is not None}
    runs: list[LineRun] = []
    for page, located in by_page.items():
        drawn, obstacles = separable_glyphs(located, page_text)
        if not drawn:
            continue
        groups = line_groups(
            [glyph for _, glyph in drawn],
            obstacles,
            centers=located[0][1].ocr,
            order=[page_order.get(id(glyph), index) for index, glyph in drawn],
        )
        for members, rect in groups:
            boxes = {drawn[member][0]: drawn[member][1].box for member in members}
            start, end = drawn[members[0]][0], drawn[members[-1]][0] + 1
            edges = tuple((boxes[i][0], boxes[i][2]) if i in boxes else None for i in range(start, end))
            runs.append(LineRun(page, start, end, rect, edges))
    return tuple(runs)


def region_run(page: int, text: str, box: Box) -> LineRun:
    """整段 *text* 對到同一個矩形（圖區）：沒有逐字框，任一句子取出來都是整塊圖。"""
    left, _, right, _ = box
    return LineRun(page, 0, len(text), box, ((left, right),) * len(text))


def shift_runs(runs: Iterable[LineRun], offset: int) -> tuple[LineRun, ...]:
    """位置整體位移 *offset*（這段文字接在區塊原文的第 *offset* 個字之後）。"""
    return tuple(replace(run, start=run.start + offset, end=run.end + offset) for run in runs)


def slice_runs(runs: Iterable[LineRun], start: int, end: int) -> tuple[LineRun, ...]:
    """區塊原文 ``[start, end)`` 這一段的逐行座標，位置改從 *start* 起算；這一段沒有任何字框的行不列。

    只取一行的一部分時，左右邊界取這一段頭尾字的字框，上下沿用整行。
    """
    sliced: list[LineRun] = []
    for run in runs:
        low, high = max(start, run.start), min(end, run.end)
        if low >= high:
            continue
        edges = run.edges[low - run.start : high - run.start]
        drawn = [edge for edge in edges if edge is not None]
        if not drawn:
            continue
        rect = run.rect
        if (low, high) != (run.start, run.end):
            left = max(rect[0], min(edge[0] for edge in drawn))
            right = min(rect[2], max(edge[1] for edge in drawn))
            rect = (left, rect[1], right, rect[3])
        sliced.append(LineRun(run.page, low - start, high - start, rect, edges))
    return tuple(sliced)


def sentence_rects(runs: Sequence[LineRun], start: int, end: int) -> list[tuple[int, tuple[Box, ...]]]:
    """區塊原文 ``[start, end)``（一句）依頁的矩形，頁序同該句出現順序；沒有任何字框時回空清單。"""
    by_page: dict[int, list[Box]] = {}
    for run in slice_runs(runs, start, end):
        by_page.setdefault(run.page, []).append(run.rect)
    return [(page, tuple(rects)) for page, rects in by_page.items()]
