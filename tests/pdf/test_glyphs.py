"""PDF 逐字序列：pdfium 文字層、辨字單字框的座標換算、框內取字，以及以 get_text_bounded 驗證逐行座標取出的矩形。"""

import ctypes

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from _pdf_fixtures import lines_pdf

from rag_ocr_core.pdf.box import Box
from rag_ocr_core.pdf.glyph_text import Glyph, GlyphText
from rag_ocr_core.pdf.glyphs import PageFrame, ocr_glyphs, partition_glyphs, text_layer_glyphs

_LINES = [(100, 700, "Hello World"), (100, 670, "Second line")]
_CROP = (50, 100, 550, 760)


def _in_region(text: GlyphText, page_no: int, region: Box) -> GlyphText:
    return partition_glyphs(text, page_no, [region])[0]


def _page(**kwargs: object) -> pdfium.PdfPage:
    return pdfium.PdfDocument(lines_pdf(_LINES, **kwargs))[0]  # type: ignore[arg-type]


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_text_layer_glyphs_are_in_user_space_regardless_of_crop_and_rotation(rotate: int) -> None:
    page = _page(crop_box=_CROP, rotate=rotate)
    glyphs = text_layer_glyphs(page, 1)
    textpage = page.get_textpage()
    first = glyphs.text.index("H")
    assert glyphs.glyphs[first] is not None
    assert glyphs.glyphs[first].box == pytest.approx(textpage.get_charbox(textpage.get_text_range().index("H")))
    # 使用者空間：/Rotate 與 crop box 不改變字框。
    assert glyphs.glyphs[first].box == pytest.approx(text_layer_glyphs(_page(), 1).glyphs[0].box)


def test_text_layer_text_is_the_page_char_sequence_with_unglyphed_whitespace() -> None:
    glyphs = text_layer_glyphs(_page(), 1)
    assert glyphs.text == "Hello World\r\nSecond line"
    assert [glyphs.text[i] for i, g in enumerate(glyphs.glyphs) if g is None] == [" ", "\r", "\n", " "]
    first = glyphs.glyphs[0]
    assert first is not None
    assert first.line_box[3] - first.line_box[1] > first.box[3] - first.box[1]


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_page_frame_matches_pdfium_device_to_page(rotate: int) -> None:
    page = _page(crop_box=_CROP, rotate=rotate)
    frame = PageFrame.of(page)
    width, height = frame.display_size
    assert (width, height) == pytest.approx(page.get_size())
    x, y = ctypes.c_double(), ctypes.c_double()
    for u, v in [(0, 0), (int(width), 0), (0, int(height)), (123, 45), (300, 400)]:
        pdfium_c.FPDF_DeviceToPage(page.raw, 0, 0, int(width), int(height), 0, u, v, x, y)
        assert frame.to_user(u, v) == pytest.approx((x.value, y.value), abs=1.0)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_display_box_is_the_inverse_of_to_user_box(rotate: int) -> None:
    frame = PageFrame((10.0, 20.0, 610.0, 820.0), rotate)
    display = (30.0, 40.0, 130.0, 90.0)
    assert frame.to_display_box(frame.to_user_box(*display)) == pytest.approx(display)


def test_ocr_glyphs_convert_pixels_to_user_space_on_a_rotated_page() -> None:
    page = _page(crop_box=_CROP, rotate=270)
    frame = PageFrame.of(page)
    scale = (2.0, 2.0)
    words = [
        [
            ("甲", 0.99, [[20, 40], [60, 40], [60, 80], [20, 80]]),
            ("乙", 0.98, [[60, 40], [100, 40], [100, 80], [60, 80]]),
        ]
    ]
    glyphs = ocr_glyphs(words, page_no=3, frame=frame, scale=scale)
    assert glyphs.text == "甲乙"
    first = glyphs.glyphs[0]
    assert first is not None
    assert first.page == 3
    assert first.box == pytest.approx(frame.to_user_box(10, 20, 30, 40))
    assert first.line_box == first.box


def test_ocr_glyphs_restore_spaces_from_line_text_and_join_lines() -> None:
    frame = PageFrame((0, 0, 600, 800), 0)
    quad = [[0, 0], [10, 0], [10, 10], [0, 10]]
    words = [[("電", 1.0, quad), ("話", 1.0, quad), ("#", 1.0, quad)], [("函", 1.0, quad)]]
    glyphs = ocr_glyphs(words, page_no=1, frame=frame, scale=(1, 1), line_texts=["電話 #", "函"])
    assert glyphs.text == "電話 #\n函"
    assert glyphs.glyphs[2] is None
    assert glyphs.glyphs[4] is None
    # 整行文字與逐字結果對不上（不只差空白）時不採用。
    assert ocr_glyphs(words, page_no=1, frame=frame, scale=(1, 1), line_texts=["電報 #", "函"]).text == "電話#\n函"


def test_multi_char_ocr_word_shares_its_box() -> None:
    frame = PageFrame((0, 0, 600, 800), 0)
    glyphs = ocr_glyphs([[("AB", 0.9, [[0, 0], [20, 0], [20, 10], [0, 10]])]], page_no=1, frame=frame, scale=(1, 1))
    assert glyphs.glyphs[0] == glyphs.glyphs[1]


def test_partition_keeps_inner_whitespace_only() -> None:
    page = _page()
    glyphs = text_layer_glyphs(page, 1)
    whole = (95, 660, 300, 720)
    assert _in_region(glyphs, 1, whole).text == "Hello World\r\nSecond line"
    # 框外的空白（「Hello」與「World」之間）不混進來；框內的空白保留。
    assert _in_region(glyphs, 1, (150, 695, 300, 720)).text == "World"
    assert _in_region(glyphs, 1, (95, 660, 300, 690)).text == "Second line"
    assert _in_region(glyphs, 2, whole).text == ""


def test_supplementary_plane_char_is_one_glyph_not_two_surrogates() -> None:
    """CJK 擴充 B 區的字（U+20000）：pdfium 可能逐個回傳 UTF-16 代理對，落單的代理寫不進 Postgres。"""
    from _pdf_fixtures import _assemble

    stream = b"BT /F1 12 Tf 20 100 Td <2122> Tj ET"
    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        b"2 beginbfchar <21> <D840DC00> <22> <4E00> endbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    pdf = _assemble(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
        ]
    )
    glyphs = text_layer_glyphs(pdfium.PdfDocument(pdf)[0], 1)
    assert glyphs.text == "\U00020000一"
    assert all(g is not None for g in glyphs.glyphs)
    glyphs.text.encode("utf-8")


def test_partition_gives_each_glyph_to_one_region_the_smallest_containing_it() -> None:
    """Docling 的格子框互相重疊：同一個字不能進兩格，歸給包含它中心的最小那一格。"""
    glyphs = text_layer_glyphs(_page(), 1)
    whole_line = (95, 695, 300, 720)
    world = (150, 695, 300, 720)
    parts = partition_glyphs(glyphs, 1, [whole_line, world, (95, 660, 300, 690)])
    assert [p.text for p in parts] == ["Hello", "World", "Second line"]
    assert sum(len([g for g in p.glyphs if g]) for p in parts) == len([g for g in glyphs.glyphs if g])


def test_partition_keeps_whitespace_only_between_glyphs_of_the_same_region() -> None:
    def glyph(x: float, page: int = 1) -> Glyph:
        return Glyph(page, (x, 0, x + 5, 10), (x, 0, x + 5, 10))

    # 甲 乙｜丙（別頁）丁 戊：區塊之間、跨頁的字兩側，空白都不帶進任何一份。
    boxes = (glyph(0), None, glyph(10), None, glyph(50), None, glyph(20, 2), None, glyph(60))
    text = GlyphText("甲 乙 丙 丁 戊", boxes)
    left, right, empty = partition_glyphs(text, 1, [(0, 0, 40, 10), (45, 0, 80, 10), (100, 0, 120, 10)])
    assert (left.text, right.text, empty.text) == ("甲 乙", "丙戊", "")
