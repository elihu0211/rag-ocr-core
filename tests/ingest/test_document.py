"""整份 PDF 逐頁讀取。PDF 是合成的，converter 用替身，不載入模型。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypdfium2 as pdfium
import pytest
from docling.datamodel.base_models import InputFormat

from rag_ocr_core.ingest import document
from rag_ocr_core.ingest.docling_layout import TableStructure
from rag_ocr_core.ingest.docling_ocr import OCR_KIND
from rag_ocr_core.ingest.document import DocumentReader, LowConfidenceLine, OnnxDocumentReader, UnreadRegion
from rag_ocr_core.ingest.layout import LayoutRegion, LayoutTable, LayoutTableCell, PageLayout
from rag_ocr_core.ingest.ocr import OcrPage
from rag_ocr_core.ingest.onnx_layout import OnnxLayoutConfig


def cell(text: str, confidence: float, *, from_ocr: bool = True) -> SimpleNamespace:
    return SimpleNamespace(text=text, confidence=confidence, from_ocr=from_ocr)


def region(label: str, cells: list[Any], *, covered: float = 0.0) -> SimpleNamespace:
    bbox = SimpleNamespace(as_tuple=lambda: (1.0, 2.0, 3.0, 4.0), intersection_over_self=lambda other: covered)
    return SimpleNamespace(label=SimpleNamespace(value=label), cells=cells, bbox=bbox)


class Converter:
    """每次 convert 回同一組格子與區塊，並記下（頁碼, 要辨字的頁）。"""

    def __init__(self, cells: list[Any], regions: list[Any], status: str = "success") -> None:
        self.cells, self.regions, self.status = cells, regions, status
        self.calls: list[tuple[int, frozenset[int] | None]] = []
        self.options = SimpleNamespace(_job=None)
        pipeline = SimpleNamespace(ocr_options=self.options)
        self.format_to_options = {InputFormat.PDF: SimpleNamespace(pipeline_options=pipeline)}

    def convert(self, source: Path, *, page_range: tuple[int, int], raises_on_error: bool) -> SimpleNamespace:
        self.calls.append((page_range[0], self.options._job.ocr_pages))
        page = SimpleNamespace(
            cells=self.cells, predictions=SimpleNamespace(layout=SimpleNamespace(clusters=self.regions))
        )
        return SimpleNamespace(
            pages=[page],
            status=SimpleNamespace(value=self.status),
            document=SimpleNamespace(export_to_markdown=lambda: "# 合成"),
        )


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    """兩頁空白：沒有文字層，都要辨字。"""
    target = tmp_path / "blank.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 200)
    doc.new_page(200, 200)
    doc.save(str(target))
    doc.close()
    return target


def reader_with(monkeypatch: pytest.MonkeyPatch, converter: Converter) -> DocumentReader:
    monkeypatch.setattr(document, "_build_converter", lambda *_args, **_kwargs: converter)
    return DocumentReader(engine=SimpleNamespace(recognize=lambda image: None), min_score=0.8)


def _pipeline(converter: Any) -> Any:
    return converter.format_to_options[InputFormat.PDF].pipeline_options


def test_the_real_converter_holds_the_plugin_options() -> None:
    from docling.datamodel.pipeline_options import GraniteVisionTableStructureOptions, TableFormerMode

    built = document._build_converter()
    assert document._live_ocr_options(built).kind == OCR_KIND
    assert _pipeline(built).table_structure_options.mode is TableFormerMode.ACCURATE
    chosen = _pipeline(document._build_converter(TableStructure.HIGH)).table_structure_options
    assert isinstance(chosen, GraniteVisionTableStructureOptions)


def test_pages_without_a_usable_text_layer_are_recognized(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    converter = Converter([], [])
    usable = iter([False, True])  # 第 1 頁要辨字、第 2 頁用文字層
    monkeypatch.setattr(document, "page_has_usable_text", lambda page: next(usable))

    pages = list(reader_with(monkeypatch, converter).read(pdf))

    assert [(page.number, page.scanned) for page in pages] == [(1, True), (2, False)]
    assert converter.calls == [(1, frozenset({1})), (2, frozenset())]
    assert converter.options._job is None


def test_page_numbers_outside_the_document_are_skipped(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    pages = reader_with(monkeypatch, Converter([], [])).read(pdf, range(2, 9))

    assert [page.number for page in pages] == [2]


def test_review_items_are_low_confidence_lines_and_unread_regions(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    clear, faint, layer = cell("清楚", 0.8), cell("模糊", 0.79), cell("文字層", 0.1, from_ocr=False)
    regions = [
        region("text", [clear, faint]),
        region("section_header", [], covered=1.0),  # 已有字的區塊蓋住，是多框
        region("picture", [], covered=1.0),
    ]
    converter = Converter([clear, faint, layer], regions, status="partial_success")

    (page,) = reader_with(monkeypatch, converter).read(pdf, [1])

    assert page.text == "清楚模糊文字層"
    assert page.markdown == "# 合成"
    assert page.low_confidence == (LowConfidenceLine("模糊", 0.79),)
    assert page.unread == (UnreadRegion("picture", (1.0, 2.0, 3.0, 4.0)),)
    assert page.failure == "partial_success"


def test_overloaded_text_layers_are_rasterized_before_parsing(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    converter = Converter([], [])
    seen: list[Path] = []
    original = converter.convert
    monkeypatch.setattr(
        converter, "convert", lambda source, **kwargs: seen.append(source) or original(source, **kwargs)
    )
    monkeypatch.setattr(document, "text_layer_overloaded", lambda page: True)

    list(reader_with(monkeypatch, converter).read(pdf))

    assert seen[0] != pdf
    assert seen[0].name == pdf.name


def _mixed_pdf(tmp_path: Path) -> Path:
    """第 1 頁含可抽文字（0..200 x 0..200），第 2 頁為空白掃描頁。"""
    import io

    stream = b"BT /F1 14 Tf 20 150 Td (Title Layer) Tj 0 -50 Td (Body Layer) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets: list[int] = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)

    src = pdfium.PdfDocument(io.BytesIO(out))
    dst = pdfium.PdfDocument.new()
    try:
        dst.import_pages(src, pages=[0])
        dst.new_page(200, 200)
        target = tmp_path / "onnx_mixed.pdf"
        dst.save(str(target))
    finally:
        dst.close()
        src.close()
    return target


def test_onnx_reader_routes_scanned_and_text_pages_and_skips_out_of_range(tmp_path: Path) -> None:
    mixed = _mixed_pdf(tmp_path)
    ocr_calls: list[int] = []

    class _FakeOcr:
        def recognize(self, image_bgr: Any) -> OcrPage:
            ocr_calls.append(1)
            return OcrPage(
                (image_bgr.shape[1], image_bgr.shape[0]),
                ("清楚", "模糊"),
                (0.95, 0.65),
                (
                    (
                        ("清", 0.95, ((20, 20), (40, 20), (40, 40), (20, 40))),
                        ("楚", 0.95, ((40, 20), (60, 20), (60, 40), (40, 40))),
                    ),
                    (
                        ("模", 0.65, ((20, 60), (40, 60), (40, 80), (20, 80))),
                        ("糊", 0.65, ((40, 60), (60, 60), (60, 80), (40, 80))),
                    ),
                ),
                (
                    ((20.0, 20.0), (60.0, 20.0), (60.0, 40.0), (20.0, 40.0)),
                    ((20.0, 60.0), (60.0, 60.0), (60.0, 80.0), (20.0, 80.0)),
                ),
            )

    class _FakeLayout:
        config = OnnxLayoutConfig(render_scale=2.0)

        def analyze_image(
            self, image_bgr: Any, *, page_no: int, page_size: tuple[float, float], ocr: OcrPage | None, **_: Any
        ) -> PageLayout:
            if page_no == 1:
                items = (
                    LayoutRegion(1, "title", False, (10.0, 30.0, 180.0, 60.0)),
                    LayoutRegion(1, "text", False, (10.0, 80.0, 180.0, 115.0)),
                )
            else:
                items = (
                    LayoutRegion(2, "text", False, (5.0, 5.0, 40.0, 45.0)),
                    LayoutRegion(2, "text", False, (120.0, 120.0, 160.0, 160.0)),
                )
            return PageLayout(
                page_no=page_no, size=page_size, items=items, ocr=ocr, ocr_scale=(2.0, 2.0) if ocr else None
            )

    reader = OnnxDocumentReader(engine=_FakeOcr(), layout_engine=_FakeLayout(), min_score=0.8)  # type: ignore[arg-type]
    pages = list(reader.read(mixed, range(1, 5)))

    assert [(p.number, p.scanned) for p in pages] == [(1, False), (2, True)]
    assert ocr_calls == [1]
    assert pages[0].low_confidence == ()
    assert "# Title Layer" in pages[0].markdown
    assert "Body Layer" in pages[0].markdown
    assert pages[1].low_confidence == (LowConfidenceLine("模糊", 0.65),)
    assert pages[1].unread == (UnreadRegion("text", (120.0, 120.0, 160.0, 160.0)),)
    assert pages[1].text == "清楚模糊"


def test_onnx_reader_formats_markdown_tables_lists_and_unread_rules(tmp_path: Path) -> None:
    pdf_path = tmp_path / "single.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 200)
    doc.save(str(pdf_path))
    doc.close()

    class _FakeOcr:
        def recognize(self, image_bgr: Any) -> OcrPage:
            return OcrPage(
                (200, 200),
                ("頁首", "主標題", "子標題", "項目一", "表一 摘要", "甲", "乙", "1", "2"),
                (0.95,) * 9,
                (
                    (("頁首", 0.95, ((10, 5), (50, 5), (50, 15), (10, 15))),),
                    (("主標題", 0.95, ((10, 22), (80, 22), (80, 38), (10, 38))),),
                    (("子標題", 0.95, ((10, 42), (80, 42), (80, 58), (10, 58))),),
                    (("項目一", 0.95, ((10, 62), (80, 62), (80, 78), (10, 78))),),
                    (("表一 摘要", 0.95, ((10, 81), (80, 81), (80, 89), (10, 89))),),
                    (("甲", 0.95, ((10, 95), (40, 95), (40, 115), (10, 115))),),
                    (("乙", 0.95, ((60, 95), (90, 95), (90, 115), (60, 115))),),
                    (("1", 0.95, ((10, 125), (40, 125), (40, 145), (10, 145))),),
                    (("2", 0.95, ((60, 125), (90, 125), (90, 145), (60, 145))),),
                ),
                (
                    ((10.0, 5.0), (50.0, 5.0), (50.0, 15.0), (10.0, 15.0)),
                    ((10.0, 22.0), (80.0, 22.0), (80.0, 38.0), (10.0, 38.0)),
                    ((10.0, 42.0), (80.0, 42.0), (80.0, 58.0), (10.0, 58.0)),
                    ((10.0, 62.0), (80.0, 62.0), (80.0, 78.0), (10.0, 78.0)),
                    ((10.0, 81.0), (80.0, 81.0), (80.0, 89.0), (10.0, 89.0)),
                    ((10.0, 95.0), (40.0, 95.0), (40.0, 115.0), (10.0, 115.0)),
                    ((60.0, 95.0), (90.0, 95.0), (90.0, 115.0), (60.0, 115.0)),
                    ((10.0, 125.0), (40.0, 125.0), (40.0, 145.0), (10.0, 145.0)),
                    ((60.0, 125.0), (90.0, 125.0), (90.0, 145.0), (60.0, 145.0)),
                ),
            )

    class _FakeLayout:
        config = OnnxLayoutConfig(render_scale=1.0)

        def analyze_image(
            self, image_bgr: Any, *, page_no: int, page_size: tuple[float, float], ocr: OcrPage | None, **_: Any
        ) -> PageLayout:
            table = LayoutTable(
                page_no=1,
                bbox=(5.0, 90.0, 100.0, 150.0),
                n_rows=2,
                n_cols=2,
                cells=(
                    LayoutTableCell(0, 0, 1, 1, True, (5.0, 90.0, 50.0, 120.0)),
                    LayoutTableCell(0, 1, 1, 1, True, (50.0, 90.0, 100.0, 120.0)),
                    LayoutTableCell(1, 0, 1, 1, False, (5.0, 120.0, 50.0, 150.0)),
                    LayoutTableCell(1, 1, 1, 1, False, (50.0, 120.0, 100.0, 150.0)),
                ),
                caption="表一 摘要",
            )
            items = (
                LayoutRegion(1, "page_header", True, (5.0, 2.0, 80.0, 18.0)),
                LayoutRegion(1, "title", False, (5.0, 20.0, 90.0, 40.0)),
                LayoutRegion(1, "section_header", False, (5.0, 20.0, 90.0, 40.0)),  # 與已有字區塊完全重疊的空框
                LayoutRegion(1, "section_header", False, (5.0, 40.0, 90.0, 60.0)),
                LayoutRegion(1, "list_item", False, (5.0, 60.0, 90.0, 80.0)),
                table,
                LayoutRegion(1, "caption", False, (5.0, 80.0, 90.0, 90.0), in_table=True),
                LayoutRegion(1, "picture", False, (5.0, 20.0, 90.0, 40.0)),  # 即使重疊仍列出 picture
            )
            return PageLayout(1, page_size, items, ocr, (1.0, 1.0))

    (page,) = list(OnnxDocumentReader(engine=_FakeOcr(), layout_engine=_FakeLayout()).read(pdf_path))
    assert page.failure is None
    assert page.unread == (UnreadRegion("picture", (5.0, 20.0, 90.0, 40.0)),)
    assert page.markdown == "\n\n".join(
        [
            "# 主標題",
            "## 子標題",
            "- 項目一",
            "表一 摘要",
            "| 甲 | 乙 |\n| --- | --- |\n| 1 | 2 |",
            "<!-- image -->",
        ]
    )


def test_onnx_reader_falls_back_to_lines_when_layout_empty(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty_layout.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 200)
    doc.save(str(pdf_path))
    doc.close()

    class _FakeOcr:
        def recognize(self, image_bgr: Any) -> OcrPage:
            return OcrPage(
                (200, 200), ("純辨字行",), (0.9,), ((),), (((10.0, 10.0), (80.0, 10.0), (80.0, 30.0), (10.0, 30.0)),)
            )

    class _EmptyLayout:
        config = OnnxLayoutConfig(render_scale=1.0)

        def analyze_image(
            self, image_bgr: Any, *, page_no: int, page_size: tuple[float, float], ocr: OcrPage | None, **_: Any
        ) -> PageLayout:
            return PageLayout(page_no, page_size, (), ocr, (1.0, 1.0))

    (page,) = list(OnnxDocumentReader(engine=_FakeOcr(), layout_engine=_EmptyLayout()).read(pdf_path))
    assert page.markdown == "純辨字行"
    assert page.unread == ()
