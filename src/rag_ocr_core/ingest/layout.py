"""版面框。不依賴 Docling，切塊與測試可單獨 import。"""

from dataclasses import dataclass

from rag_ocr_core.ingest.ocr import OcrPage
from rag_ocr_core.pdf.box import Box

type DisplayBox = tuple[float, float, float, float]
"""(left, top, right, bottom)，顯示座標 pt、左上原點。交給 `ingest.chunker` 之前，呼叫端要把框換成使用者空間
``(left, bottom, right, top)``（`pdf.glyphs.PageFrame.to_user_box`）：兩者型別相同，型別檢查擋不住。"""


@dataclass(frozen=True, slots=True)
class LayoutRegion:
    page_no: int
    label: str
    """Docling 的 `DocItemLabel`（text、section_header、list_item、caption、page_header、page_footer、picture…）。"""
    furniture: bool
    """頁首頁尾等版面裝飾（Docling 的 furniture 層）。"""
    bbox: DisplayBox
    level: int = 1
    """標題層級（1 起算，非標題或無層級時為 1）。"""
    in_table: bool = False
    """掛在表格底下的子節點（配對好的表名、註腳）。閱讀順序排在表格之後，但不是表格之後的正文。"""


@dataclass(frozen=True, slots=True)
class LayoutTableCell:
    row: int
    col: int
    row_span: int
    col_span: int
    column_header: bool
    bbox: DisplayBox | None


@dataclass(frozen=True, slots=True)
class LayoutTable:
    page_no: int
    bbox: DisplayBox
    n_rows: int
    n_cols: int
    cells: tuple[LayoutTableCell, ...]
    caption: str
    """表名：Docling 配給這張表的 caption（`TableItem.caption_text`）；沒配到是空字串。"""


@dataclass(frozen=True, slots=True)
class PageLayout:
    page_no: int
    size: tuple[float, float]
    """(寬, 高) pt。呼叫端對齊可見頁之後，這是 pdfium 的可見頁。"""
    items: tuple[LayoutRegion | LayoutTable, ...]
    """閱讀順序。"""
    ocr: OcrPage | None
    ocr_scale: tuple[float, float] | None
    page_box: Box = (0.0, 0.0, 0.0, 0.0)
    """這一頁的使用者空間外框 ``(left, bottom, right, top)``。呼叫端對齊可見頁之後填上；沒填是空框。"""
    content_turn: int = 0
    """內容橫放、已轉正重讀的頁（`ingest.upright`）是 90：頁面順時針再轉 90 度，大部分的字才是正的；其他頁是 0。
    框與字都已換回原頁座標，只有要把頁面影像交給人或視覺模型看的呼叫端需要它。"""
