"""內容橫放的辨字頁：轉正後重讀一次，框與字換回原頁座標。

橫式表格裝訂成直式冊子時，頁面看起來是橫躺的。辨字引擎框得出一條條直的文字行，裁下後一律逆時針轉 90 度再認：

- 字由下往上排（頁面要順時針再轉 90 度才正）：裁下來的字上下顛倒，整頁認成單字碎片。這裡處理的是這一種。
- 字由上往下排，或是直書：裁下來就讀得出來。兩者的行框與辨字結果一樣，分不出頁面該不該轉，所以維持原樣。

RapidOCR 的方向分類只分 0 與 180 度，Docling 沒有整頁的方向偵測，所以由行框的長寬挑出候選，轉過來讀得出更多字才採用。
轉正只改單頁副本的 ``/Rotate``：使用者空間不受 ``/Rotate`` 影響，框經使用者空間就換得回原頁，呼叫端的座標換算不必改。
需要 ``pdf`` extra。
"""

import dataclasses
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from rag_ocr_core.ingest.layout import DisplayBox, LayoutTable, PageLayout
from rag_ocr_core.ingest.ocr import OcrPage

if TYPE_CHECKING:
    from rag_ocr_core.pdf.glyphs import PageFrame

type SinglePageReader = Callable[[Path], PageLayout]
"""讀一份只有一頁的 PDF（那一頁要辨字），回它的版面。"""

#: 行框的長邊不到短邊的這個倍數（單字、短標籤）看不出行向，不列入計算。
_MIN_ASPECT = 1.5
#: 引擎把裁下的直行逆時針轉 90 度，字由下往上排的頁要順時針轉這個角度才正。
_TURN = 90
#: 轉過來的可讀字量要超過原本的這個倍數才採用。正放的頁轉過來讀，字量不會變多（1 倍以下）；
#: 上下顛倒的頁最少差 1.7 倍，差得最少的是整頁數字與英文的表，因為錯認出來的字也多。
_CLEAR_GAIN = 1.3


def lies_sideways(ocr: OcrPage) -> bool:
    """直的文字行總長超過橫的。直書頁也會符合，所以只代表值得轉過來讀一次。"""
    vertical = horizontal = 0.0
    for box in ocr.line_boxes:
        xs, ys = [point[0] for point in box], [point[1] for point in box]
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        if height >= _MIN_ASPECT * width:
            vertical += height
        elif width >= _MIN_ASPECT * height:
            horizontal += width
    return vertical > horizontal


def _legible_chars(layout: PageLayout) -> float:
    """讀得出來的字量：每行字數乘上信心分數。"""
    if layout.ocr is None:
        return 0.0
    return sum(len(text) * score for text, score in zip(layout.ocr.texts, layout.ocr.scores, strict=True))


def read_upright(pdf_path: Path, layout: PageLayout, read: SinglePageReader) -> PageLayout:
    """*layout*（*pdf_path* 的一頁）轉正後讀得出更多字時，回重讀的版面，座標仍是原頁的；否則原樣回傳。

    只有候選頁才多讀一次，其他頁沒有額外成本。
    """
    if layout.ocr is None or not lies_sideways(layout.ocr):
        return layout

    import pypdfium2 as pdfium

    from rag_ocr_core.pdf.glyphs import PageFrame

    with tempfile.TemporaryDirectory(prefix="rag-ocr-upright-") as workspace:
        path = Path(workspace) / "page.pdf"
        source = pdfium.PdfDocument(pdf_path)
        single = pdfium.PdfDocument.new()
        try:
            page = source[layout.page_no - 1]
            original = PageFrame.of(page)
            page.close()
            turned = PageFrame(original.box, (original.rotation + _TURN) % 360)
            single.import_pages(source, [layout.page_no - 1])
            single[0].set_rotation(turned.rotation)
            single.save(path)
        finally:
            single.close()
            source.close()
        upright = read(path)

    if _legible_chars(upright) <= _CLEAR_GAIN * _legible_chars(layout):
        return layout
    return _on_original_page(upright, turned, original, page_no=layout.page_no)


def _on_original_page(layout: PageLayout, turned: PageFrame, original: PageFrame, *, page_no: int) -> PageLayout:
    """轉正頁上的版面換回原頁的頁碼與顯示座標；閱讀順序、表格的列與欄維持轉正後的。"""

    def box(display: DisplayBox) -> DisplayBox:
        return original.to_display_box(turned.to_user_box(*display))

    items = tuple(
        dataclasses.replace(
            item,
            page_no=page_no,
            bbox=box(item.bbox),
            cells=tuple(
                dataclasses.replace(cell, bbox=box(cell.bbox)) if cell.bbox is not None else cell for cell in item.cells
            ),
        )
        if isinstance(item, LayoutTable)
        else dataclasses.replace(item, page_no=page_no, bbox=box(item.bbox))
        for item in layout.items
    )
    ocr, scale = layout.ocr, layout.ocr_scale
    if ocr is not None and scale is not None:
        ocr, scale = _ocr_on_original_page(ocr, scale, turned, original)
    return dataclasses.replace(
        layout, page_no=page_no, size=original.display_size, items=items, ocr=ocr, ocr_scale=scale, content_turn=_TURN
    )


def _ocr_on_original_page(
    ocr: OcrPage, scale: tuple[float, float], turned: PageFrame, original: PageFrame
) -> tuple[OcrPage, tuple[float, float]]:
    """行框與字框換成「原頁以同樣倍率渲染的影像」上的像素。轉了 90 度，寬高與兩軸的倍率對調。"""
    swapped = (scale[1], scale[0])

    def corner(x: float, y: float) -> tuple[float, float]:
        user = turned.to_user(x / scale[0], y / scale[1])
        left, top, _, _ = original.to_display_box((*user, *user))
        return left * swapped[0], top * swapped[1]

    words = tuple(
        tuple((text, score, [list(corner(float(p[0]), float(p[1]))) for p in quad]) for text, score, quad in line)
        for line in ocr.word_results
    )
    lines = tuple(tuple(corner(x, y) for x, y in line) for line in ocr.line_boxes)
    width, height = ocr.image_size
    return dataclasses.replace(ocr, image_size=(height, width), word_results=words, line_boxes=lines), swapped
