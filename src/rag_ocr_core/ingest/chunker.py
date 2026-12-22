"""逐頁串流切塊：版面（`ingest.layout.PageLayout`）＋該頁逐字序列 → 切片（平切＋整表切片）。

呼叫端提供三件切塊器不知道的事：版面框怎麼分字（`Partition`，通常是 `pdf.glyphs.partition_glyphs`）、
哪個區塊是章節標題（`HeadingOf`）、視覺轉寫文字是哪一種（`VisualKindOf`）。`PageLayout` 的框要先換成與字框
相同的使用者空間，並填上 `page_box`。

- 切片文字一律由逐字序列組成：同一頁所有區塊框與表格格子框一次交給 `partition`，每個字只歸包含其中心的
  最小區塊。合成字（表格標題、格與格之間的分隔）沒有字框。
- 切法：平切（不看章節，到字數上限就切）＋整表切片（`common.table_chunk_format` 的格式，長表依列分段、
  每段重複標題與表頭）；表格不以攤平文字進正文。
- 表名是版面模型配給這張表的 caption（`LayoutTable.caption`）；表頭列數依版面模型標的表頭格
  （`header_row_count`），可以是多列，也可以沒有。
- 跨頁表：上一頁以表格結尾、這一頁以表格開頭、欄數相同 → 同一張表；這一頁開頭幾列與表頭各列都相同
  （重複表頭）就略過。掛在表格底下的表名、註腳（`LayoutRegion.in_table`）排在表格之後，但不算表格之後的
  正文：照常進平切，不結束表格。
- 頁首頁尾（furniture）不進切片。
- 脈絡標頭（`ChunkDraft.context_header`）：追蹤目前小節標題；平切在字數上限處切斷、且前一片結尾還沒收句
  （沒有句末標點）時，下一片的標頭寫「小節標題｜承上：未完句的句首」，讓續片不因失去主詞而在檢索裡掉隊
  （跨頁小節常見）。標頭是給編碼用的另一欄，`content` 原文不動，句子座標不受影響。
- 視覺轉寫（`add_page(visuals=…)`）：呼叫端把圖區／影像型空表格交給視覺模型轉成文字，另成切片。整片文字
  共用圖區這一個框，同時寫進 `positions`。
- 串流：每頁結束時把完成的切片交出去，只保留「還沒滿的平切緩衝」與「可能延續到下一頁的表」（`carry`，
  可序列化），所以記憶體不隨頁數增長，檢查點也只存字串與數字。
- `positions` 存區塊框（形狀 ``(頁, left, bottom, right, top)``，使用者空間 pt、向外取整數），依切片內取字
  順序；同頁閱讀順序用上緣，預覽反白用 `line_runs`。
- 逐行座標（`ChunkDraft.line_runs`，`pdf.line_runs`）在區塊／表格格子進切片的同一刻、從同一份逐字序列記下，
  位置是切片原文的字元位置；引用反白以它取矩形。跨頁的未完成切片把座標放在 `carry` 一起帶到下一頁。
"""

import math
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from rag_ocr_core.common.sentence_boundaries import TRAILING_CLOSERS, clause_ends, sentence_ends
from rag_ocr_core.common.table_chunk_format import (
    pack_table_rows,
    table_chunk_text,
    table_row_text,
    table_title,
)
from rag_ocr_core.ingest.layout import (
    LayoutRegion,
    LayoutTable,
    LayoutTableCell,
    PageLayout,
)
from rag_ocr_core.pdf.box import Box
from rag_ocr_core.pdf.glyph_text import GlyphText
from rag_ocr_core.pdf.line_runs import LineRun, PageView, line_runs, region_run, shift_runs

type Partition = Callable[[GlyphText, int, Sequence[Box]], list[GlyphText]]
"""(該頁逐字序列, 頁碼, 使用者空間框的清單) → 每個框分到的字（同順序）。"""
type Position = tuple[int, int, int, int, int]
type VisualKindOf = Callable[[str], str]
"""視覺轉寫文字 → 種類（呼叫端自訂的字串）；認不出回空字串。"""


@dataclass(frozen=True, slots=True)
class Heading:
    """一個被認定為章節標題的區塊。"""

    title: str
    level: int
    """1 起算；標題堆疊依它彈出。"""
    numbered: bool
    """標題自帶階層編號。沒有編號的標題在多頁重複出現時當版面裝飾丟掉（見 `REPEATED_HEADING_*`）。"""


type HeadingOf = Callable[[str, str, int], Heading | None]
"""（版面標籤, 區塊文字, 版面模型給的層級）→ 章節標題；不是標題回 None。"""

FLAT_MAX_CHARS = 480
"""平切上限。嵌入模型常見的截斷是 512 token，中文約一字一 token；留餘裕給英數與標點。"""
TABLE_MAX_CHARS = FLAT_MAX_CHARS
"""整表切片上限，與平切同一編碼預算。"""
HEADER_TITLE_MAX_CHARS = 40

#: 沒有編號的標題，在同一份文件裡出現在這麼多頁、且占已處理頁數這麼高的比例，就是版面裝飾（每頁都印的信頭、
#: 浮水印式標題、流程圖上的固定標籤），不是章節：第 N 次出現起不再收進標題堆疊，並把堆疊裡已有的同名標題拿掉。
#: 比例門檻是為了放過各章都有的「結論」「目的」這類真的重複、但頻率低的小節名。
REPEATED_HEADING_MIN_PAGES_SEEN = 5
REPEATED_HEADING_MIN_DOCUMENT_PAGES = 8
REPEATED_HEADING_MIN_PAGE_RATIO = 0.25
HEADER_LEAD_MAX_CHARS = 30
"""脈絡標頭裡小節標題與「未完句句首」各取的字數上限：標頭與內文共用嵌入的 token 上限，不能擠掉內文。"""

# 脈絡標頭的「未完句句首」要認半形句末標點，所以不用 `sentence_ends`（只認全形、給切點用）：英文段落沒有全形句界，
# 改用它會讓整節第一句變成之後每一片的句首。
_LEAD_SENTENCE_END = re.compile(r"[。！？；!?;]|\.(?=\s|$)")
_CLOSERS = "".join(TRAILING_CLOSERS) + " \t\n"


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    content: str
    level: Literal["chunk", "table"]
    page_from: int | None
    """沒有分頁的來源是 None。切塊器產生的切片一定有頁碼；呼叫端自己建的可以沒有。"""
    page_to: int | None
    positions: tuple[Position, ...]
    context_header: str = ""
    """跨頁／定長切斷處補的脈絡標頭；空字串＝只嵌內文。"""
    section_path: tuple[str, ...] = ()
    """所屬章節標題路徑（由層級堆疊維持）；空 tuple＝未取到標題。"""
    modality: str = ""
    visual_kind: str = ""
    image_sha: str = ""
    line_runs: tuple[LineRun, ...] = ()
    """切片原文的逐行座標。視覺切片是圖區矩形一整筆；沒有字框的合成切片為空。"""
    page_sizes: dict[int, PageView] = field(default_factory=dict)
    """這片碰到的每一頁的可見寬高（pt）。與逐行座標一起入庫。"""


#: 座標在 carry 裡取到小數第二位（0.01 pt），矩形與原值差不到一個像素。
_PRECISION = 2


def _round(value: float) -> float:
    return round(float(value), _PRECISION)


def _runs_to_state(runs: Iterable[LineRun]) -> list[dict[str, Any]]:
    """逐行座標在 carry 裡的形狀。鍵名與取位是檢查點格式的一部分：改了就接不回解析到一半的文件。"""
    return [
        {
            "p": run.page,
            "s": run.start,
            "e": run.end,
            "r": [_round(v) for v in run.rect],
            "x": [None if edge is None else [_round(edge[0]), _round(edge[1])] for edge in run.edges],
        }
        for run in runs
    ]


def _runs_from_state(data: Iterable[Mapping[str, Any]]) -> tuple[LineRun, ...]:
    return tuple(
        LineRun(
            int(item["p"]),
            int(item["s"]),
            int(item["e"]),
            tuple(float(v) for v in item["r"]),  # type: ignore[arg-type]
            tuple(None if edge is None else (float(edge[0]), float(edge[1])) for edge in item["x"]),
        )
        for item in data
    )


@dataclass
class ChunkerCarry:
    """跨頁的未完成狀態；可 JSON 序列化（檢查點）。"""

    text: str = ""
    text_positions: list[Position] = field(default_factory=list)
    text_page_from: int = 0
    text_page_to: int = 0
    table: dict[str, Any] | None = None
    """還可能延續到下一頁的表：page_from、page_to、n_cols、caption、header_rows、rows（`CellRecord`）、section_path。"""
    section_title: str = ""
    """目前小節標題（最近一個 title／section_header 區塊的文字）；跨頁沿用。"""
    heading_stack: list[list[Any]] = field(default_factory=list)
    """目前標題堆疊：[[標題文字, 層級數字], ...]；跨頁沿用，依層級彈出。"""
    heading_pages: dict[str, list[int]] = field(default_factory=dict)
    """無編號標題（去空白）→ [出現過的頁數, 最近一次出現的頁碼]；判斷是否為每頁重複的版面裝飾。"""
    text_section_path: tuple[str, ...] = ()
    """緩衝裡這片開片時的所屬章節標題路徑。"""
    text_header: str = ""
    """緩衝裡這片的脈絡標頭（開片時決定）。"""
    text_lead: str = ""
    """緩衝裡這片承接的「未完句句首」；整片都沒有句末標點時往下一片傳。"""
    continuation_lead: str = ""
    """上一片在字數上限處切斷、且結尾沒收句：下一片開片時據此寫標頭。空＝下一片不是續片。"""
    text_body_from: int = 0
    """緩衝裡最後一個標題之後的內文從哪個字元開始；標題沒有句末標點，不能當成「未完句」的一部分。"""
    text_runs: list[dict[str, Any]] = field(default_factory=list)
    """緩衝文字的逐行座標（`_runs_to_state` 形狀），位置是在 ``text`` 裡的位置。"""
    page_sizes: dict[int, tuple[float, float]] = field(default_factory=dict)
    """處理過的每一頁的可見寬高。跨頁切片帶上自己碰到的那些頁。"""

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["text_section_path"] = list(self.text_section_path)
        d["page_sizes"] = {str(page): [width, height] for page, (width, height) in self.page_sizes.items()}
        return d

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ChunkerCarry:
        return cls(
            text=data["text"],
            text_positions=[tuple(p) for p in data["text_positions"]],
            text_page_from=data["text_page_from"],
            text_page_to=data["text_page_to"],
            table=data["table"],
            section_title=data["section_title"],
            heading_stack=[[str(h[0]), int(h[1])] for h in data["heading_stack"]],
            heading_pages={str(k): [int(v[0]), int(v[1])] for k, v in data.get("heading_pages", {}).items()},
            text_section_path=tuple(data["text_section_path"]),
            text_header=data["text_header"],
            text_lead=data["text_lead"],
            continuation_lead=data["continuation_lead"],
            text_body_from=data["text_body_from"],
            text_runs=list(data["text_runs"]),
            page_sizes={
                int(page): (float(size[0]), float(size[1])) for page, size in data.get("page_sizes", {}).items()
            },
        )


def _texts(row: Sequence[CellRecord]) -> list[str]:
    return [c["t"] for c in row]


def _is_furniture(item: LayoutRegion | LayoutTable) -> bool:
    return isinstance(item, LayoutRegion) and item.furniture


def _ends_table(item: LayoutRegion | LayoutTable) -> bool:
    """這個 body 項目是不是表格之後的正文（之後的表格就不會是同一張表的續表）。表格的表名、註腳不是。"""
    return not (isinstance(item, LayoutRegion) and item.in_table)


def is_empty_table(item: LayoutRegion | LayoutTable) -> bool:
    """版面模型偵測到表格框、卻沒辨出任何格子（影像頁、圖表）：沒有結構可用，框內的字交給整頁兜底框。"""
    return isinstance(item, LayoutTable) and not any(cell.bbox is not None for cell in item.cells)


def header_row_count(table: LayoutTable, cell_texts: Sequence[str]) -> int:
    """表頭列數（*cell_texts* 與 ``table.cells`` 同序）。判準同 docling-core 匯出 DataFrame／Markdown 時的
    ``TableData._count_column_header_rows``（私有方法，切塊器不依賴 Docling，所以照它的規則寫在這裡）：

    從第一列往下數「有表頭格從這列起始」的列，跨多列的表頭格只算它起始的那一列。第二列起，有非表頭、有字、不在首欄的格
    從這列起始就是資料列（首欄的列標籤在表頭列也常不標）。第一列只要有表頭格就算，除非首欄在更下面的列也有表頭格起始
    （那是一欄列標題，不是疊起來的表頭）。都沒標表頭就是 0：沒有表頭的表，長表分段只重複標題。"""
    if not table.cells:
        return 0
    first_col = min(cell.col for cell in table.cells)
    row_titles = any(cell.column_header and cell.col == first_col and cell.row > 0 for cell in table.cells)
    starting: dict[int, list[tuple[LayoutTableCell, str]]] = {}
    for cell, text in zip(table.cells, cell_texts, strict=True):
        starting.setdefault(cell.row, []).append((cell, text))
    count = 0
    for row in range(table.n_rows):
        here = starting.get(row, [])
        body_text = (row > 0 or row_titles) and any(
            not cell.column_header and text.strip() and cell.col != first_col for cell, text in here
        )
        if body_text or not any(cell.column_header for cell, _ in here):
            break
        count += 1
    return count


def _unfinished_lead(text: str) -> tuple[str, bool]:
    """(結尾未完句的句首, 整段是否完全沒有句末標點)。結尾已收句（句末標點後只剩引號括號）回空字串。"""
    ends = list(_LEAD_SENTENCE_END.finditer(text))
    if ends and not text[ends[-1].end() :].strip(_CLOSERS):
        return "", False
    tail = text[ends[-1].end() :] if ends else text
    return _clean(tail.strip(_CLOSERS))[:HEADER_LEAD_MAX_CHARS], not ends


def _context_header(section_title: str, lead: str) -> str:
    title = section_title[:HEADER_TITLE_MAX_CHARS]
    return f"{title}｜承上：{lead}" if title else f"承上：{lead}"


def visual_drafts(
    text: str,
    *,
    page: int,
    box: Box,
    flat_max_chars: int,
    visual_kind_of: VisualKindOf,
    image_sha: str = "",
    section_path: tuple[str, ...] = (),
    page_size: PageView | None = None,
) -> list[ChunkDraft]:
    """視覺轉寫切片。*box* 是使用者空間的圖區矩形，整片共用這一筆，也寫進 `positions`。"""
    position = _position(page, box)
    kind = visual_kind_of(text)
    return [
        ChunkDraft(
            piece,
            "chunk",
            page,
            page,
            (position,),
            section_path=section_path,
            modality="visual",
            visual_kind=kind or visual_kind_of(piece),
            image_sha=image_sha,
            line_runs=(region_run(page, piece, box),),
            page_sizes={page: page_size} if page_size is not None else {},
        )
        for piece in visual_pieces(text, flat_max_chars)
    ]


def visual_pieces(text: str, limit: int) -> list[str]:
    """視覺轉寫文字依行切成不超過 *limit* 字的片段（嵌入截斷在 512 token）；後續片段以首行的標記（【流程圖】等）
    加「（續）」開頭，單行超長硬切。"""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []
    marker = text[: text.index("】") + 1] if text.startswith("【") and "】" in text[:12] else ""
    head = f"{marker}（續）\n" if marker else ""
    room = limit - len(head)
    lines = [line[i : i + room] for raw in text.split("\n") if (line := raw.strip()) for i in range(0, len(line), room)]
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        if current and size + len(line) + 1 > room:
            pieces.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return [pieces[0], *(f"{head}{piece}" for piece in pieces[1:])]


def _cut_position(source: str, sentences: Sequence[int], clauses: Sequence[int], start: int, window: int) -> int:
    """從 *start* 起、不超過 *window* 的切點：窗口內最靠後的句界；沒有句界退到最靠後的子句界（長句在子句處切，
    詞不會被切開）；再沒有退到最靠後的換行（目錄、條列這類沒有標點的區塊，行是最小的完整單位）；
    連換行都沒有才在窗口邊緣硬切。"""
    for ends in (sentences, clauses):
        index = bisect_right(ends, window) - 1
        if index >= 0 and ends[index] > start:
            return ends[index]
    newline = source.rfind("\n", start + 1, window)
    return newline if newline > start else window


def split_glyph_text(text: GlyphText, limit: int) -> list[GlyphText]:
    """切成不超過 *limit* 字的片段，切在句末標點：PDF 的換行是版面自動換行、會落在句子中間，依換行切會把一句話
    拆到兩個切片，引用反白就只畫得到被截斷的半句（句界見 `common.sentence_boundaries`）。
    窗口內沒有句界才依序退到子句界、換行、硬切。片段保留每個字的字框，切點處的空白不留在片段頭尾。"""
    source = text.text
    sentences = sentence_ends(source)
    clauses = clause_ends(source)
    pieces: list[GlyphText] = []
    start = 0
    while len(source) - start > limit:
        cut = _cut_position(source, sentences, clauses, start, start + limit)
        pieces.append(text.slice(start, cut))
        start = cut
        while start < len(source) and source[start].isspace():
            start += 1
    if start < len(source):
        pieces.append(text.slice(start, len(source)))
    return [p for p in pieces if p.text.strip()]


def _line_extents(text: GlyphText, fallback: Box) -> list[Box]:
    """每一行（以換行分）所有字外框的聯集，使用者空間；沒有任何字框的行略過，整段都沒有字框時回 *fallback*。"""
    extents: list[Box] = []
    cursor = 0
    for line in text.text.split("\n"):
        boxes = [g.box for g in text.glyphs[cursor : cursor + len(line)] if g is not None]
        cursor += len(line) + 1
        if boxes:
            extents.append(
                (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                )
            )
    return extents or [fallback]


def _position(page_no: int, box: Box) -> Position:
    left, bottom, right, top = box
    return (page_no, math.floor(left), math.floor(bottom), math.ceil(right), math.ceil(top))


def _clean(text: str) -> str:
    return " ".join(text.split())


def _clean_glyphs(text: GlyphText) -> GlyphText:
    """`_clean` 的逐字版：連續空白收成一個（沒有字框的）空格，頭尾不留，字框跟著原字走。"""
    return GlyphText.join(" ", (text.slice(m.start(), m.end()) for m in re.finditer(r"\S+", text.text)))


type CellRecord = dict[str, Any]
"""表格的一格：``{"t": 文字, "p": 頁碼或 None, "b": 框或 None, "g": 逐行座標或 None}``。有框＝這份文字出自
該格的逐字序列，``g`` 是它在格內文字裡的逐行座標（`_runs_to_state`）；沒有框＝合成的（合併儲存格逐列補齊的重複文字、
後續分段重複的表頭），沒有座標。"""


def table_chunks(
    caption: str,
    page: int,
    rows: Sequence[Sequence[CellRecord]],
    *,
    header_rows: int,
    max_chars: int | None = None,
) -> list[tuple[str, tuple[Position, ...], tuple[LineRun, ...]]]:
    """整表切片：「【表格】表名（第 N 頁）；表頭各列；逐列」，超過上限依列分段、每段重複標題與表頭。
    *rows* 的前 *header_rows* 列是表頭（0＝沒有表頭，各段只重複標題）。
    回傳 (文字, 該片的 positions, 逐行座標)；positions 依文字中出現順序逐格列出，只含有框的格。
    逐行座標是各格座標依該格在切片文字裡的位置位移而成；合成字（標題、分隔、重複的表頭）沒有座標。"""
    effective_max_chars = max_chars if max_chars is not None else TABLE_MAX_CHARS

    def row_text(row: Sequence[CellRecord]) -> str:
        return table_row_text(c["t"] for c in row)

    def row_positions(row: Sequence[CellRecord]) -> list[Position]:
        return [_position(c["p"], tuple(c["b"])) for c in row if c["t"] and c["b"] is not None]

    def row_runs(row: Sequence[CellRecord], offset: int) -> list[LineRun]:
        runs: list[LineRun] = []
        for cell in (c for c in row if c["t"]):
            if cell.get("g"):
                runs.extend(shift_runs(_runs_from_state(cell["g"]), offset))
            offset += len(cell["t"]) + 1
        return runs

    headers = [row for row in rows[:header_rows] if row_text(row)]
    body = [row for row in rows[header_rows:] if row_text(row)]
    if not headers and not body:
        return []
    head = [table_title(caption, page), *(row_text(row) for row in headers)]
    head_len = sum(len(x) + 1 for x in head)
    chunks: list[tuple[str, tuple[Position, ...], tuple[LineRun, ...]]] = []
    groups = pack_table_rows(body, head_len=head_len, row_len=lambda r: len(row_text(r)), max_chars=effective_max_chars)
    for group in groups:
        # 第一段的表頭有框；之後各段重複的表頭是合成字（同一格的框不能出現在兩片，否則逐字配對互搶）
        positions: list[Position] = []
        runs: list[LineRun] = []
        offset = len(head[0]) + 1
        for row in headers:
            if not chunks:
                positions += row_positions(row)
                runs += row_runs(row, offset)
            offset += len(row_text(row)) + 1
        for row in group:
            positions += row_positions(row)
            runs += row_runs(row, offset)
            offset += len(row_text(row)) + 1
        chunks.append((table_chunk_text(head, [row_text(r) for r in group]), tuple(positions), tuple(runs)))
    return chunks


class StreamingChunker:
    def __init__(
        self,
        partition: Partition,
        carry: ChunkerCarry | None = None,
        *,
        heading_of: HeadingOf,
        visual_kind_of: VisualKindOf,
        flat_max_chars: int | None = None,
        table_max_chars: int | None = None,
        enable_context_header: bool = True,
    ) -> None:
        self._partition = partition
        self._heading_of = heading_of
        self._visual_kind_of = visual_kind_of
        self._carry = carry or ChunkerCarry()
        self._flat_max_chars = flat_max_chars
        self._table_max_chars = table_max_chars
        self._enable_context_header = enable_context_header
        self.orphan_glyphs = 0
        """版面模型沒框到、由整頁兜底框收進來的字數；呼叫端記進日誌（版面模型漏框的程度）。"""

    @property
    def _effective_flat_max_chars(self) -> int:
        return self._flat_max_chars if self._flat_max_chars is not None else FLAT_MAX_CHARS

    @property
    def _effective_table_max_chars(self) -> int:
        return self._table_max_chars if self._table_max_chars is not None else TABLE_MAX_CHARS

    @property
    def carry(self) -> ChunkerCarry:
        return self._carry

    def _current_section_path(self) -> tuple[str, ...]:
        return tuple(str(h[0]) for h in self._carry.heading_stack if h and h[0])

    def _flush_text(self, out: list[ChunkDraft], *, size_cut: bool = False) -> None:
        """送出平切緩衝。*size_cut*＝因字數上限切斷（下一片接得上這一片）：結尾沒收句就記下句首，下一片開片時寫進標頭。
        其他原因（遇到表格、圖區、檔尾）切斷不算續片。"""
        c = self._carry
        lead, whole = _unfinished_lead(c.text[c.text_body_from :])
        if c.text.strip():
            section_path = c.text_section_path or self._current_section_path()
            out.append(
                ChunkDraft(
                    c.text,
                    "chunk",
                    c.text_page_from,
                    c.text_page_to,
                    tuple(c.text_positions),
                    c.text_header if self._enable_context_header else "",
                    section_path,
                    line_runs=_runs_from_state(c.text_runs),
                    page_sizes=self._pages_between(c.text_page_from, c.text_page_to),
                )
            )
        # 整片都沒有句末標點、又是續片：句首要往前追到最初那一句，不能用這片的中段當句首
        c.continuation_lead = (
            (c.text_lead if whole and c.text_lead else lead) if (size_cut and self._enable_context_header) else ""
        )
        c.text, c.text_positions, c.text_header, c.text_lead, c.text_body_from, c.text_section_path = (
            "",
            [],
            "",
            "",
            0,
            (),
        )
        c.text_runs = []

    def _note_section(self, label: str, text: str, level: int = 1) -> bool:
        """遇到標題區塊：更新目前小節標題與標題堆疊，上一片的續接作廢。回傳這個區塊是不是有效標題。"""
        heading = self._heading_of(label, text, level)
        if heading is None:
            return False
        if not heading.numbered and self._is_repeated_page_furniture(heading.title):
            self._forget_heading(heading.title)
            return False
        self._carry.section_title = heading.title
        self._carry.continuation_lead = ""
        stack = self._carry.heading_stack
        while stack and stack[-1][1] >= heading.level:
            stack.pop()
        stack.append([heading.title, heading.level])
        return True

    def _is_repeated_page_furniture(self, title: str) -> bool:
        """無編號標題是不是每頁重複的版面裝飾（見 `REPEATED_HEADING_*`）。同一頁出現多次只算一頁。"""
        c = self._carry
        key = "".join(title.split())
        pages_seen, last_page = c.heading_pages.get(key, [0, 0])
        current_page = max(c.page_sizes, default=0)
        if current_page != last_page:
            pages_seen += 1
            c.heading_pages[key] = [pages_seen, current_page]
        document_pages = len(c.page_sizes)
        return (
            pages_seen >= REPEATED_HEADING_MIN_PAGES_SEEN
            and document_pages >= REPEATED_HEADING_MIN_DOCUMENT_PAGES
            and pages_seen / document_pages >= REPEATED_HEADING_MIN_PAGE_RATIO
        )

    def _forget_heading(self, title: str) -> None:
        """把標題堆疊與目前小節標題裡的同名標題拿掉：判定為裝飾之前的幾次出現不能繼續黏在後面的切片上。"""
        c = self._carry
        key = "".join(title.split())
        c.heading_stack[:] = [h for h in c.heading_stack if "".join(str(h[0]).split()) != key]
        if "".join(c.section_title.split()) == key:
            c.section_title = str(c.heading_stack[-1][0]) if c.heading_stack else ""

    def _flush_table(self, out: list[ChunkDraft]) -> None:
        t = self._carry.table
        if t is None:
            return
        section_path = tuple(t.get("section_path", ())) or self._current_section_path()
        # 舊檢查點沒有 header_rows：當時一律以第一列為表頭
        for text, positions, runs in table_chunks(
            t["caption"],
            t["page_from"],
            t["rows"],
            header_rows=t.get("header_rows", 1),
            max_chars=self._effective_table_max_chars,
        ):
            out.append(
                ChunkDraft(
                    text,
                    "table",
                    t["page_from"],
                    t["page_to"],
                    positions,
                    section_path=section_path,
                    line_runs=runs,
                    page_sizes=self._pages_between(t["page_from"], t["page_to"]),
                )
            )
        self._carry.table = None

    def _add_text(
        self,
        page_no: int,
        region: GlyphText,
        boxes: Sequence[Box],
        out: list[ChunkDraft],
        *,
        page_glyphs: GlyphText,
        new_section: bool = False,
    ) -> None:
        c = self._carry
        lead = len(region.text) - len(region.text.lstrip())
        region = region.slice(lead, len(region.text.rstrip()))
        text = region.text
        if not text:
            return
        flat_limit = self._effective_flat_max_chars
        if c.text and (new_section or len(c.text) + 1 + len(text) > flat_limit):
            self._flush_text(out, size_cut=not new_section)
            if new_section:
                c.continuation_lead = ""  # 新小節從這個標題開片，不是上一片的續片
        if not c.text:
            c.text_page_from = page_no
            c.text_section_path = self._current_section_path()
            if c.continuation_lead and self._enable_context_header:
                c.text_lead = c.continuation_lead
                c.text_header = _context_header(c.section_title, c.text_lead)
                c.continuation_lead = ""
        elif new_section:
            c.text_section_path = self._current_section_path()
        offset = len(c.text) + 1 if c.text else 0
        c.text = f"{c.text}\n{text}" if c.text else text
        c.text_runs.extend(_runs_to_state(shift_runs(line_runs(region, page_glyphs), offset)))
        if new_section:
            c.text_body_from = len(c.text)
        c.text_page_to = page_no
        c.text_positions.extend(_position(page_no, box) for box in boxes)

    def _complete_open_sentence(
        self,
        page_no: int,
        text: GlyphText,
        box: Box,
        out: list[ChunkDraft],
        *,
        page_glyphs: GlyphText,
    ) -> tuple[GlyphText, bool]:
        """緩衝結尾還沒收句、而這個區塊放不進同一片時，先從區塊開頭補到放得下的最後一個句界，再回傳剩下的部分
        （與是否補了）。上一頁或上一個區塊停在句子中間是常態（段落跨頁、跨欄），直接在區塊交界切開，
        引用反白就只畫得到被截斷的半句。補進來的字數受編碼預算限制：句末離開頭太遠、放不下就維持原樣切開，
        不為了補句把切片撐過上限。"""
        c = self._carry
        flat_limit = self._effective_flat_max_chars
        lead = len(text.text) - len(text.text.lstrip())
        text = text.slice(lead, len(text.text.rstrip()))
        if not c.text or not text.text or len(c.text) + 1 + len(text.text) <= flat_limit:
            return text, False
        flat = c.text.rstrip()
        buffered = sentence_ends(flat)
        if buffered and buffered[-1] == len(flat):
            return text, False  # 已收句：在這裡切就是句界
        room = flat_limit - len(c.text) - 1
        head_end = max((end for end in sentence_ends(text.text) if end <= room), default=0)
        if head_end == 0:
            # 放不下整句：至少補完停在半截的子句，不補到下一個子句之外
            buffered_clauses = clause_ends(flat)
            if not buffered_clauses or buffered_clauses[-1] != len(flat):
                head_end = next((end for end in clause_ends(text.text) if end <= room), 0)
        if head_end == 0:
            return text, False
        head = text.slice(0, head_end)
        self._add_text(page_no, head, _line_extents(head, box), out, page_glyphs=page_glyphs)
        rest = head_end
        while rest < len(text.text) and text.text[rest].isspace():
            rest += 1
        return text.slice(rest, len(text.text)), True

    def _add_region(
        self,
        page_no: int,
        text: GlyphText,
        box: Box,
        out: list[ChunkDraft],
        *,
        page_glyphs: GlyphText,
        new_section: bool = False,
    ) -> None:
        """一個區塊的文字進平切緩衝。緩衝停在句子中間時先補到句末（見 `_complete_open_sentence`）；超過單片上限就在
        句末標點處切開（見 `split_glyph_text`）。切開的片段，每片的 positions 是**逐行**的字外框：同一個大框重複出現在
        多片、或片與片的外框互相重疊，都會讓逐字配對互搶字（`partition` 一個字只歸一個區塊），
        逐行外框彼此幾乎不相交。"""
        flat_limit = self._effective_flat_max_chars
        split = False
        if not new_section:
            text, split = self._complete_open_sentence(page_no, text, box, out, page_glyphs=page_glyphs)
        if not split and len(text.text.strip()) <= flat_limit:
            self._add_text(page_no, text, [box], out, page_glyphs=page_glyphs, new_section=new_section)
            return
        for index, piece in enumerate(split_glyph_text(text, flat_limit)):
            self._add_text(
                page_no,
                piece,
                _line_extents(piece, box),
                out,
                page_glyphs=page_glyphs,
                new_section=new_section and index == 0,
            )

    def _emit_visuals(
        self,
        page_no: int,
        visuals: Sequence[tuple[LayoutRegion | LayoutTable, str | tuple[str, str]]],
        out: list[ChunkDraft],
    ) -> None:
        """視覺轉寫切片：前面的表與平切緩衝先送出，讓切片落在閱讀順序的位置。圖區框已是使用者空間。"""
        flat_limit = self._effective_flat_max_chars
        for item, payload in visuals:
            text, image_sha = payload if isinstance(payload, tuple) else (payload, "")
            self._flush_table(out)
            self._flush_text(out)
            out.extend(
                visual_drafts(
                    text,
                    page=page_no,
                    box=item.bbox,
                    flat_max_chars=flat_limit,
                    visual_kind_of=self._visual_kind_of,
                    image_sha=image_sha,
                    section_path=self._current_section_path(),
                    page_size=self._carry.page_sizes.get(page_no),
                )
            )

    def add_page(
        self,
        layout: PageLayout,
        glyphs: GlyphText,
        visuals: Mapping[int, str | tuple[str, str]] | None = None,
    ) -> list[ChunkDraft]:
        """處理一頁，回傳這頁完成的切片（依文件順序）。*visuals*：
        `layout.items` 索引 → 轉寫文字，或 ``(文字, 裁圖 SHA-256)``。
        `layout.size` 是這一頁的可見寬高，跟這頁產生的切片一起留下。"""
        width, height = layout.size
        self._carry.page_sizes[layout.page_no] = (float(width), float(height))
        body = [it for it in layout.items if not _is_furniture(it) and not is_empty_table(it)]
        # 視覺轉寫切片插在閱讀順序的位置：圖區（在 body 內）接在它之後，影像型空表格（不在 body）
        # 接在它前面最後一個 body 項之後。
        visual_at: dict[int, list[tuple[LayoutRegion | LayoutTable, str | tuple[str, str]]]] = {}
        placed = 0
        for layout_index, it in enumerate(layout.items):
            in_body = not _is_furniture(it) and not is_empty_table(it)
            if visuals and layout_index in visuals:
                visual_at.setdefault(placed + (1 if in_body else 0), []).append((it, visuals[layout_index]))
            placed += in_body
        boxes: list[Box] = []
        owners: list[tuple[int, int | None]] = []  # (body 索引, 表格格子索引或 None)；-1＝頁首頁尾，丟棄
        for index, item in enumerate(body):
            if isinstance(item, LayoutTable):
                for at, cell in enumerate(item.cells):
                    if cell.bbox is not None:
                        boxes.append(cell.bbox)
                        owners.append((index, at))
            else:
                boxes.append(item.bbox)
                owners.append((index, None))
        for item in layout.items:
            if _is_furniture(item):
                boxes.append(item.bbox)
                owners.append((-1, None))
        # 整頁兜底框放最後：字只歸包含其中心的最小區塊，所以只有版面模型沒框到的字（漏框、沒有格子的空表、
        # 影像頁上零星的文字層）會落到這裡。不丟：這些字原本在檔案裡，丟掉就是入庫缺內容。
        page_box = layout.page_box
        boxes.append(page_box)
        owners.append((-2, None))
        parts = self._partition(glyphs, layout.page_no, boxes)
        texts: dict[int, GlyphText] = {}
        cell_texts: dict[tuple[int, int], GlyphText] = {}
        orphan = GlyphText.plain("")
        for (index, cell_index), part in zip(owners, parts, strict=True):
            if index == -2:
                orphan = part
            elif index == -1:
                continue
            elif cell_index is None:
                texts[index] = part
            else:
                cell_texts[(index, cell_index)] = _clean_glyphs(part)
        self.orphan_glyphs += sum(1 for g in orphan.glyphs if g is not None)
        out: list[ChunkDraft] = []
        for index, item in enumerate(body):
            self._emit_visuals(layout.page_no, visual_at.get(index, ()), out)
            if isinstance(item, LayoutTable):
                item_texts = [cell_texts.get((index, i), GlyphText.plain("")) for i in range(len(item.cells))]
                rows: list[list[CellRecord]] = [
                    [{"t": "", "p": None, "b": None} for _ in range(item.n_cols)] for _ in range(item.n_rows)
                ]
                for cell, cell_text in zip(item.cells, item_texts, strict=True):
                    if cell.col >= item.n_cols:
                        continue
                    text = cell_text.text
                    # 合併儲存格的文字只放在起始欄，跨多列時逐列補齊，長表分段後每一列仍讀得出自己的列標籤；
                    # 橫向不重複。只有起始那一格帶框（文字出自它），補齊的是合成字。
                    for r in range(cell.row, min(cell.row + max(cell.row_span, 1), item.n_rows)):
                        has_box = r == cell.row and bool(text) and cell.bbox is not None
                        rows[r][cell.col] = {
                            "t": text,
                            "p": layout.page_no if has_box else None,
                            "b": list(cell.bbox) if has_box and cell.bbox is not None else None,
                            "g": _runs_to_state(line_runs(cell_text, glyphs)) if has_box else None,
                        }
                open_table = self._carry.table
                if index == 0 and open_table is not None and open_table["n_cols"] == item.n_cols:
                    head = [_texts(row) for row in open_table["rows"][: open_table.get("header_rows", 1)]]
                    if head and [_texts(row) for row in rows[: len(head)]] == head:
                        rows = rows[len(head) :]  # 跨頁表的重複表頭
                    open_table["rows"].extend(rows)
                    open_table["page_to"] = layout.page_no
                    open_table["caption"] = open_table["caption"] or item.caption
                else:
                    self._flush_table(out)
                    self._flush_text(out)
                    self._carry.table = {
                        "page_from": layout.page_no,
                        "page_to": layout.page_no,
                        "n_cols": item.n_cols,
                        "caption": item.caption,
                        "header_rows": header_row_count(item, [t.text for t in item_texts]),
                        "rows": rows,
                        "section_path": list(self._current_section_path()),
                    }
                continue
            if _ends_table(item):
                self._flush_table(out)  # 表格之後還有正文：這張表不會跨到下一頁
            region = texts.get(index, GlyphText.plain(""))
            new_section = self._note_section(item.label, region.text, level=getattr(item, "level", 1))
            self._add_region(layout.page_no, region, item.bbox, out, page_glyphs=glyphs, new_section=new_section)
        self._emit_visuals(layout.page_no, visual_at.get(len(body), ()), out)
        last = next((it for it in reversed(body) if _ends_table(it)), None)
        if orphan.text.strip():
            self._flush_table(out)
            self._add_region(layout.page_no, orphan, page_box, out, page_glyphs=glyphs)
        elif last is not None and not isinstance(last, LayoutTable):
            self._flush_table(out)
        return out

    def _pages_between(self, start: int, end: int) -> dict[int, PageView]:
        return {page: size for page in range(start, end + 1) if (size := self._carry.page_sizes.get(page)) is not None}

    def finish(self) -> list[ChunkDraft]:
        out: list[ChunkDraft] = []
        self._flush_table(out)
        self._flush_text(out)
        return out
