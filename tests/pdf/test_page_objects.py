"""object_box：算出來的外框要和頁面渲染後實際畫出來的位置一致。"""

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from _pdf_fixtures import nested_form_pdf

from rag_ocr_core.pdf.glyphs import PageFrame
from rag_ocr_core.pdf.page_objects import object_box

_IMAGE = b"q 200 0 0 100 20 30 cm /Im1 Do Q"
_SHIFTED = b"1 0 0 1 20 30"
_LAYERS = {
    "on the page": [],
    "one form": [(b"1.5 0 0 1.5 5 6", _SHIFTED)],
    "form in a form": [(b"1.5 0 0 1.5 5 6", _SHIFTED), (b"0.8 0 0 0.9 10 40", b"1.1 0 0 1.2 3 4")],
    "tilted by 30 degrees": [(b"0.866 0.5 -0.5 0.866 200 50", _SHIFTED)],
}


def _drawn_box(page: pdfium.PdfPage) -> tuple[float, ...]:
    """渲染結果裡深色像素的外框，顯示座標（pt）。"""
    scale = 2
    dark = page.render(scale=scale, grayscale=True).to_pil().convert("L").point(lambda value: 255 * (value < 128))
    box = dark.getbbox()
    assert box is not None
    return tuple(edge / scale for edge in box)


def _assert_box_is_where_it_is_drawn(data: bytes, kind: int) -> None:
    page = pdfium.PdfDocument(data)[0]
    (obj,) = page.get_objects(filter=[kind])
    assert PageFrame.of(page).to_display_box(object_box(obj)) == pytest.approx(_drawn_box(page), abs=1)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("layers", _LAYERS.values(), ids=_LAYERS.keys())
def test_image_box_is_where_the_image_is_drawn(layers: list[tuple[bytes, bytes]], rotate: int) -> None:
    data = nested_form_pdf(_IMAGE, layers=layers, crop_box=(10, 20, 590, 790), rotate=rotate)
    _assert_box_is_where_it_is_drawn(data, pdfium_c.FPDF_PAGEOBJ_IMAGE)


def test_image_tilted_back_upright_by_its_form_has_a_tight_box() -> None:
    # 圖片在 Form 裡斜 30 度、Form 再轉回來：從四個角換算才貼合，從外框換算會變大。
    tilted = b"q 0.866 0.5 -0.5 0.866 0 0 cm 200 0 0 100 0 0 cm /Im1 Do Q"
    data = nested_form_pdf(tilted, layers=[(b"0.866 -0.5 0.5 0.866 200 300", b"1 0 0 1 0 0")])
    _assert_box_is_where_it_is_drawn(data, pdfium_c.FPDF_PAGEOBJ_IMAGE)


@pytest.mark.parametrize("name", ["on the page", "one form", "form in a form"])
def test_path_box_is_where_the_path_is_drawn(name: str) -> None:
    data = nested_form_pdf(b"20 30 200 100 re f", layers=_LAYERS[name])
    _assert_box_is_where_it_is_drawn(data, pdfium_c.FPDF_PAGEOBJ_PATH)
