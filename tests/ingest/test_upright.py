"""內容橫放的辨字頁轉正。合成頁配真的辨字模型（隨 wheel 附帶，不需連網）；版面分析是替身。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypdfium2 as pdfium
import pytest

from rag_ocr_core.ingest import docling_layout, onnx_layout
from rag_ocr_core.ingest.layout import LayoutRegion, LayoutTable, LayoutTableCell, PageLayout
from rag_ocr_core.ingest.ocr import OcrEngine, OcrPage, create_ocr_engine
from rag_ocr_core.ingest.upright import lies_sideways, read_upright
from rag_ocr_core.pdf.box import center
from rag_ocr_core.pdf.glyphs import PageFrame, ocr_glyphs, text_layer_glyphs

#: 內容要順時針轉 90 度才正的頁 ``(rotate, text_angle)``：裁下的行上下顛倒，讀不出來。
_UPSIDE_DOWN = [(270, 0), (0, 90), (180, 270)]
#: 內容要逆時針轉 90 度才正的頁：引擎裁下直行時剛好轉正，讀得出來。
_READABLE = [(90, 0), (0, 270), (180, 90)]
_LINES = ("Monthly sampling report", "Station 4417 flow 208", "Reviewed by the office")
_SCALE = 2.0
#: 內容相對於頁面使用者空間的方向 → 文字矩陣的旋轉部分。
_TEXT_MATRIX = {0: b"1 0 0 1", 90: b"0 1 -1 0", 270: b"0 -1 1 0"}


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return create_ocr_engine()


def _pdf(tmp_path: Path, *, rotate: int, text_angle: int) -> Path:
    """兩頁：第 1 頁空白，第 2 頁有三行字。*text_angle* 是字在使用者空間逆時針轉的角度；crop box 起點不在原點。"""
    width, height = (640, 440) if text_angle == 0 else (440, 640)
    ops = b""
    for row, line in enumerate(_LINES):
        along, across = 120, 120 + row * 60
        x, y = {0: (along, height - across), 90: (across, along), 270: (width - across, height - along)}[text_angle]
        ops += b"BT /F1 24 Tf %s %d %d Tm (%s) Tj ET\n" % (_TEXT_MATRIX[text_angle], x, y, line.encode("ascii"))
    box = b"/MediaBox [0 0 %d %d] /CropBox [20 10 %d %d]" % (width, height, width, height)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [6 0 R 3 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R %s /Rotate %d /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        % (box, rotate),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(ops), ops),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path = tmp_path / "scan.pdf"
    path.write_bytes(out)
    return path


def _layout(ocr: OcrPage | None, page_no: int, size: tuple[float, float], scale: tuple[float, float]) -> PageLayout:
    """版面替身：整頁一塊文字，另把第一行當成一格的表格。"""
    if ocr is None:
        return PageLayout(page_no, size, (), None, None)
    items: list[LayoutRegion | LayoutTable] = [LayoutRegion(page_no, "text", False, (0.0, 0.0, *size))]
    if ocr.line_boxes:
        xs, ys = [p[0] / scale[0] for p in ocr.line_boxes[0]], [p[1] / scale[1] for p in ocr.line_boxes[0]]
        first = (min(xs), min(ys), max(xs), max(ys))
        items.append(LayoutTable(page_no, first, 1, 1, (LayoutTableCell(0, 0, 1, 1, True, first),), ""))
    return PageLayout(page_no, size, tuple(items), ocr, scale)


class _OnnxLayout:
    config = SimpleNamespace(render_scale=_SCALE)

    def analyze_image(self, image_bgr: Any, *, page_no: int, page_size: Any, ocr: OcrPage | None, **_: Any) -> Any:
        return _layout(ocr, page_no, page_size, (_SCALE, _SCALE))


def _read_with_onnx(path: Path, ocr_engine: OcrEngine) -> list[PageLayout]:
    engine: Any = _OnnxLayout()
    return onnx_layout.parse_page_range(engine, path, 1, 2, frozenset({2}), ocr_engine=ocr_engine)


def _read_with_docling(path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch) -> list[PageLayout]:
    from docling.datamodel.base_models import ConversionStatus, InputFormat

    options = SimpleNamespace(_job=None)
    sizes: dict[int, tuple[float, float]] = {}

    def convert(source: Path, page_range: tuple[int, int], raises_on_error: bool) -> Any:
        job: Any = options._job
        document = pdfium.PdfDocument(source)
        for page_no in range(page_range[0], page_range[1] + 1):
            page = document[page_no - 1]
            sizes[page_no] = page.get_size()
            if page_no in job.ocr_pages:
                image = page.render(scale=_SCALE).to_numpy().copy()
                job.results[page_no] = (job.engine.recognize(image), (_SCALE, _SCALE))
            page.close()
        document.close()
        return SimpleNamespace(document=None, status=ConversionStatus.SUCCESS, errors=[])

    def page_layouts(_doc: Any, first: int, last: int, results: Any, **_: Any) -> list[PageLayout]:
        blank = (None, (_SCALE, _SCALE))
        return [_layout(results.get(n, blank)[0], n, sizes[n], (_SCALE, _SCALE)) for n in range(first, last + 1)]

    monkeypatch.setattr(docling_layout, "_page_layouts", page_layouts)
    pipeline = SimpleNamespace(pipeline_options=SimpleNamespace(ocr_options=options))
    converter = SimpleNamespace(format_to_options={InputFormat.PDF: pipeline}, convert=convert)
    return docling_layout.parse_page_range(converter, path, 1, 2, frozenset({2}), ocr_engine=ocr_engine)


def _squeezed(text: str) -> str:
    return "".join(text.split())


def _assert_read_in_place(path: Path, layout: PageLayout) -> None:
    """辨出的字是原文，而且每個字與版面框都落在原頁那個字的位置（以文字層的字框為準）。"""
    document = pdfium.PdfDocument(path)
    page = document[1]
    frame, layer = PageFrame.of(page), text_layer_glyphs(page, 2)
    page.close()
    document.close()

    assert layout.page_no == 2
    assert layout.size == frame.display_size
    assert layout.ocr is not None
    assert layout.ocr_scale is not None
    assert [_squeezed(text) for text in layout.ocr.texts] == [_squeezed(line) for line in _LINES]
    width, height = layout.ocr.image_size
    assert (width / _SCALE, height / _SCALE) == pytest.approx(frame.display_size, abs=1)

    # pdfium 依頁面的轉向排文字層的行，順序不一定是畫的順序，所以逐行找
    truth = [layer.slice(layer.text.index(line), layer.text.index(line) + len(line)) for line in _LINES]
    read = ocr_glyphs(layout.ocr.word_results, page_no=2, frame=frame, scale=layout.ocr_scale)
    expected = [glyph.box for line in truth for glyph in line.glyphs if glyph is not None]
    found = [glyph.box for glyph in read.glyphs if glyph is not None]
    assert len(found) == len(expected)
    for got, want in zip(found, expected, strict=True):
        assert center(got) == pytest.approx(center(want), abs=8)

    table = layout.items[1]
    assert isinstance(table, LayoutTable)
    assert table.page_no == 2
    for display in (table.bbox, table.cells[0].bbox):
        assert display is not None
        left, bottom, right, top = frame.to_user_box(*display)
        for glyph in truth[0].glyphs:
            if glyph is not None:
                x, y = center(glyph.box)
                assert left <= x <= right
                assert bottom <= y <= top


@pytest.mark.parametrize(("rotate", "text_angle"), _UPSIDE_DOWN)
def test_sideways_page_is_read_upright_with_boxes_on_the_original_page(
    tmp_path: Path, ocr_engine: OcrEngine, rotate: int, text_angle: int
) -> None:
    path = _pdf(tmp_path, rotate=rotate, text_angle=text_angle)
    layout = _read_with_onnx(path, ocr_engine)[1]
    _assert_read_in_place(path, layout)
    assert layout.content_turn == 90


@pytest.mark.parametrize(("rotate", "text_angle"), _READABLE)
def test_page_the_engine_already_reads_keeps_its_first_reading(
    tmp_path: Path, ocr_engine: OcrEngine, rotate: int, text_angle: int
) -> None:
    """直書與字由上往下排的頁，行框同樣是直的，但引擎裁下就讀得出來；不該當成橫躺的頁去轉。"""
    layout = _read_with_onnx(_pdf(tmp_path, rotate=rotate, text_angle=text_angle), ocr_engine)[1]
    assert layout.ocr is not None
    assert lies_sideways(layout.ocr)
    assert sorted(map(_squeezed, layout.ocr.texts)) == sorted(map(_squeezed, _LINES))
    assert layout.content_turn == 0


def test_docling_range_reads_sideways_page_upright(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _pdf(tmp_path, rotate=0, text_angle=90)
    blank, layout = _read_with_docling(path, ocr_engine, monkeypatch)
    assert (blank.page_no, blank.ocr, blank.content_turn) == (1, None, 0)
    _assert_read_in_place(path, layout)
    assert layout.content_turn == 90


@pytest.mark.parametrize(("rotate", "text_angle"), [(0, 0), (90, 90), (270, 270)])
def test_upright_page_is_left_alone(tmp_path: Path, ocr_engine: OcrEngine, rotate: int, text_angle: int) -> None:
    path = _pdf(tmp_path, rotate=rotate, text_angle=text_angle)
    layout = _read_with_onnx(path, ocr_engine)[1]
    _assert_read_in_place(path, layout)
    assert layout.content_turn == 0


def _box(width: float, height: float) -> tuple[tuple[float, float], ...]:
    return ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height))


def _ocr(*lines: tuple[str, float, tuple[tuple[float, float], ...]]) -> OcrPage:
    texts, scores, boxes = zip(*lines, strict=True)
    return OcrPage((600, 900), texts, scores, ((),) * len(lines), boxes)


def test_lies_sideways_compares_line_length_and_ignores_square_boxes() -> None:
    tall, wide, square = ("tall", 0.9, _box(20, 300)), ("wide", 0.9, _box(200, 20)), ("字", 0.9, _box(20, 25))
    assert lies_sideways(_ocr(tall, wide))
    assert not lies_sideways(_ocr(tall, wide, wide))
    assert not lies_sideways(_ocr(square))


@pytest.mark.parametrize(
    ("first", "again", "turn"),
    [
        (("直書一行", 0.9), ("一三", 0.6), 0),
        (("ZI8 II", 0.7), ("ZI8 III", 0.7), 0),
        (("", 0.0), ("", 0.0), 0),
        (("ZI8 II", 0.7), ("Station 4417", 0.9), 90),
    ],
)
def test_turned_reading_is_kept_only_when_clearly_more_legible(
    tmp_path: Path, first: tuple[str, float], again: tuple[str, float], turn: int
) -> None:
    path = _pdf(tmp_path, rotate=0, text_angle=0)
    layout = PageLayout(2, (620.0, 430.0), (), _ocr((*first, _box(20, 300))), (_SCALE, _SCALE))
    rotations: list[int] = []

    def read(single: Path) -> PageLayout:
        document = pdfium.PdfDocument(single)
        assert len(document) == 1
        rotations.append(document[0].get_rotation())
        document.close()
        return PageLayout(1, (430.0, 620.0), (), _ocr((*again, _box(300, 20))), (_SCALE, _SCALE))

    result = read_upright(path, layout, read)
    assert rotations == [90]
    assert result.content_turn == turn
    assert (result is layout) == (turn == 0)
