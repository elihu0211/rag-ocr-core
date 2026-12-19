"""整份 PDF 逐頁讀出：掃描頁辨字、其餘取文字層，並列出要人工覆核的地方。

Docling 或純 CPU ONNX 管線（`OnnxDocumentReader`）做版面分析與表格結構；不依賴 Docling 的呼叫端可使用
`OnnxDocumentReader`（需要 ``layout`` extra）。兩者皆在第一次建立讀取器或分析時才載入模型。

    reader = OnnxDocumentReader()
    for page in reader.read(Path("scan.pdf")):
        print(page.markdown, page.low_confidence, page.unread)
"""

import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from rag_ocr_core.ingest.docling_layout import TableStructure, table_structure_options
from rag_ocr_core.ingest.docling_ocr import OCR_SCALE, OcrJob, ocr_job, ocr_options
from rag_ocr_core.ingest.layout import DisplayBox, LayoutTable, PageLayout
from rag_ocr_core.ingest.ocr import OcrEngine, RapidOcrConfig, create_ocr_engine
from rag_ocr_core.ingest.onnx_layout import OnnxLayoutEngine
from rag_ocr_core.pdf.glyph_text import GlyphText
from rag_ocr_core.pdf.glyphs import PageFrame, ocr_glyphs, partition_glyphs, text_layer_glyphs
from rag_ocr_core.pdf.rasterize import rasterize_pages
from rag_ocr_core.pdf.text_layer import page_has_usable_text, text_layer_overloaded


@dataclass(frozen=True, slots=True)
class LowConfidenceLine:
    """辨字信心不到門檻的一行。"""

    text: str
    score: float


@dataclass(frozen=True, slots=True)
class UnreadRegion:
    """版面分析框出、卻沒有任何字的區塊。"""

    label: str
    """Docling 的區塊類別，如 ``text``、``table``、``picture``。"""
    box: tuple[float, float, float, float]
    """（左, 上, 右, 下），單位 pt、左上原點。"""


@dataclass(frozen=True, slots=True)
class PageReading:
    """一頁的讀取結果。"""

    number: int
    """1 起算。"""
    scanned: bool
    """True 是這一頁走辨字，False 是直接取文字層。"""
    markdown: str
    lines: tuple[str, ...]
    """頁上每個文字格的字；整頁沒讀到字時是空的。"""
    low_confidence: tuple[LowConfidenceLine, ...]
    unread: tuple[UnreadRegion, ...]
    failure: str | None
    """沒有完整轉完時是 Docling 的狀態值，其餘欄位只有部分內容。"""

    @property
    def text(self) -> str:
        return "".join(self.lines)


def _build_converter(table: TableStructure = TableStructure.ACCURATE) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import LayoutObjectDetectionOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        generate_parsed_pages=True,  # 保留每行的信心分數
        # 沒讀到字的版面區塊要留著，才列得出漏讀
        layout_options=LayoutObjectDetectionOptions(keep_empty_clusters=True),
        # 辨整頁而不是只辨版面框內，框外的行才不會漏
        allow_external_plugins=True,
        ocr_options=ocr_options(),
        do_table_structure=True,
        table_structure_options=table_structure_options(table),
    )
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def _live_ocr_options(converter: Any) -> Any:
    """`ocr_job` 要掛在 converter 實際持有的那份 ``OcrOptions`` 上。"""
    from docling.datamodel.base_models import InputFormat

    return converter.format_to_options[InputFormat.PDF].pipeline_options.ocr_options


def _unread_regions(regions: Sequence[Any]) -> tuple[UnreadRegion, ...]:
    """版面模型偶爾在同一處多框一次，已有字的區塊蓋住過半就不算漏讀；圖片區塊一律列出。"""

    def covered(region: Any) -> bool:
        return any(other.cells and region.bbox.intersection_over_self(other.bbox) > 0.5 for other in regions)

    return tuple(
        UnreadRegion(region.label.value, region.bbox.as_tuple())
        for region in regions
        if not region.cells and (region.label.value == "picture" or not covered(region))
    )


def _page_reading(result: Any, number: int, *, scanned: bool, min_score: float) -> PageReading:
    """把只轉一頁的 Docling ``ConversionResult`` 整理成 `PageReading`。"""
    cells = [cell for page in result.pages for cell in page.cells]
    regions = [r for page in result.pages if page.predictions.layout for r in page.predictions.layout.clusters]
    status = result.status.value
    return PageReading(
        number=number,
        scanned=scanned,
        markdown=result.document.export_to_markdown(),
        lines=tuple(cell.text for cell in cells),
        low_confidence=tuple(
            LowConfidenceLine(cell.text, cell.confidence)
            for cell in cells
            if cell.from_ocr and cell.confidence < min_score
        ),
        unread=_unread_regions(regions),
        failure=None if status == "success" else status,
    )


def _inspect(source: Path, pages: Iterable[int] | None) -> tuple[list[int], frozenset[int], frozenset[int]]:
    """（要讀的頁, 其中要辨字的頁, 其中文字層超量的頁），頁碼 1 起算。"""
    document = pdfium.PdfDocument(source)
    try:
        everything = range(1, len(document) + 1)
        numbers = [n for n in (everything if pages is None else pages) if n in everything]
        scanned, overloaded = set[int](), set[int]()
        for number in numbers:
            page = document[number - 1]
            if text_layer_overloaded(page):
                overloaded.add(number)
                scanned.add(number)
            elif not page_has_usable_text(page):
                scanned.add(number)
            page.close()
    finally:
        document.close()
    return numbers, frozenset(scanned), frozenset(overloaded)


class DocumentReader:
    """載一次模型，讀多份檔。辨字引擎共用推論 session，不可並行呼叫。"""

    def __init__(
        self,
        *,
        engine: OcrEngine | None = None,
        min_score: float = 0.8,
        table: TableStructure = TableStructure.ACCURATE,
    ) -> None:
        """*min_score* 以下的辨字行列入 `PageReading.low_confidence`。

        預設引擎連低分的非漢字行也保留：丟掉就沒有人能覆核它。表格預設 TableFormer accurate。
        """
        self._engine = engine or create_ocr_engine("rapidocr", config=RapidOcrConfig(non_han_min_score=0.0))
        self._min_score = min_score
        self._converter = _build_converter(table)

    def read(self, source: Path, pages: Iterable[int] | None = None) -> Iterator[PageReading]:
        """逐頁讀 *source*，讀完一頁交一頁。*pages* 是 1 起算的頁碼，超出範圍的略過；None 是整份。"""
        numbers, scanned, overloaded = _inspect(source, pages)
        with tempfile.TemporaryDirectory() as workspace:
            if overloaded:  # 版面解析吃不下超量的文字層，先換成點陣頁
                rasterized = Path(workspace) / source.name
                rasterize_pages(source, rasterized, overloaded, scale=OCR_SCALE)
                source = rasterized
            for number in numbers:
                yield self._read_page(source, number, scanned=number in scanned)

    def _read_page(self, source: Path, number: int, *, scanned: bool) -> PageReading:
        job = OcrJob(engine=self._engine, ocr_pages=frozenset({number} if scanned else ()))
        with ocr_job(_live_ocr_options(self._converter), job):
            result = self._converter.convert(source, page_range=(number, number), raises_on_error=False)
        return _page_reading(result, number, scanned=scanned, min_score=self._min_score)


def _intersection_over_self(a: DisplayBox, b: DisplayBox) -> float:
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    if area_a <= 0.0:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return (ix * iy) / area_a


def _render_table_markdown(table: LayoutTable, page_glyphs: GlyphText, frame: PageFrame) -> str:
    if table.n_rows <= 0 or table.n_cols <= 0 or not table.cells:
        return ""
    grid = [[""] * table.n_cols for _ in range(table.n_rows)]
    located_cells = [cell for cell in table.cells if cell.bbox is not None]
    if located_cells:
        user_boxes = [frame.to_user_box(*cell.bbox) for cell in located_cells if cell.bbox is not None]
        parts = partition_glyphs(page_glyphs, table.page_no, user_boxes)
        for cell, part in zip(located_cells, parts, strict=True):
            text = " ".join(part.text.split()).replace("|", "\\|")
            if text and 0 <= cell.row < table.n_rows and 0 <= cell.col < table.n_cols:
                existing = grid[cell.row][cell.col]
                grid[cell.row][cell.col] = f"{existing} {text}" if existing else text

    def _pipe_row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [_pipe_row(grid[0]), _pipe_row(["---"] * table.n_cols), *(_pipe_row(row) for row in grid[1:])]
    return "\n".join(lines)


def _onnx_page_reading(
    layout: PageLayout,
    page_glyphs: GlyphText,
    frame: PageFrame,
    *,
    scanned: bool,
    min_score: float,
) -> PageReading:
    """把純 CPU ONNX 版面與逐字序列整理成 `PageReading`。"""
    lines = (
        layout.ocr.texts
        if layout.ocr is not None
        else tuple(line.strip() for line in page_glyphs.text.splitlines() if line.strip())
    )
    low_confidence = (
        tuple(
            LowConfidenceLine(text, score)
            for text, score in zip(layout.ocr.texts, layout.ocr.scores, strict=True)
            if score < min_score
        )
        if layout.ocr is not None
        else ()
    )

    item_boxes = [frame.to_user_box(*item.bbox) for item in layout.items]
    item_parts = partition_glyphs(page_glyphs, layout.page_no, item_boxes) if item_boxes else []
    classified = [
        (item, "table" if isinstance(item, LayoutTable) else item.label, bool(part.text.strip()), part)
        for item, part in zip(layout.items, item_parts, strict=True)
    ]

    unread = tuple(
        UnreadRegion(label, item.bbox)
        for item, label, has_text, _ in classified
        if not has_text
        and (
            label == "picture"
            or not any(
                other_has and _intersection_over_self(item.bbox, other.bbox) > 0.5
                for other, _, other_has, _ in classified
            )
        )
    )

    blocks: list[str] = []
    for item, _label, _has_text, part in classified:
        if isinstance(item, LayoutTable):
            if item.caption:
                blocks.append(item.caption)
            table_md = _render_table_markdown(item, page_glyphs, frame)
            if table_md:
                blocks.append(table_md)
            elif part.text.strip():
                blocks.append(" ".join(part.text.split()))
            continue
        if item.furniture:
            continue
        if item.in_table and item.label == "caption":
            continue
        body = " ".join(part.text.split())
        if not body:
            if item.label == "picture":
                blocks.append("<!-- image -->")
            continue
        if item.label == "title":
            blocks.append(f"# {body}")
        elif item.label == "section_header":
            blocks.append(f"## {body}")
        elif item.label == "list_item":
            blocks.append(f"- {body}")
        else:
            blocks.append(body)

    markdown = "\n\n".join(blocks) if blocks else "\n\n".join(lines)
    return PageReading(
        number=layout.page_no,
        scanned=scanned,
        markdown=markdown,
        lines=lines,
        low_confidence=low_confidence,
        unread=unread,
        failure=None,
    )


def _constant_text_loader(text: GlyphText) -> Callable[[], GlyphText | None]:
    def _load() -> GlyphText | None:
        return text

    return _load


class OnnxDocumentReader:
    """以純 CPU ONNX 管線逐頁讀出整份 PDF，不依賴 Docling 或 PyTorch；推論 session 不可並行呼叫。"""

    def __init__(
        self,
        *,
        engine: OcrEngine | None = None,
        layout_engine: OnnxLayoutEngine | None = None,
        min_score: float = 0.8,
    ) -> None:
        """*min_score* 以下的辨字行列入 `PageReading.low_confidence`。

        預設辨字引擎保留低分非漢字行，供人工覆核；版面與表格模型於第一次讀取時延遲載入。
        """
        self._engine = engine or create_ocr_engine("rapidocr", config=RapidOcrConfig(non_han_min_score=0.0))
        self._layout_engine = layout_engine or OnnxLayoutEngine()
        self._min_score = min_score

    def read(self, source: Path, pages: Iterable[int] | None = None) -> Iterator[PageReading]:
        """逐頁讀 *source*，讀完一頁交一頁。*pages* 是 1 起算的頁碼，超出範圍的略過；None 是整份。"""
        numbers, scanned, _overloaded = _inspect(source, pages)
        document = pdfium.PdfDocument(source)
        try:
            for number in numbers:
                page = document[number - 1]
                try:
                    frame = PageFrame.of(page)
                    bitmap = page.render(scale=self._layout_engine.config.render_scale)
                    try:
                        image_bgr = bitmap.to_numpy().copy()
                    finally:
                        bitmap.close()

                    is_scanned = number in scanned
                    if is_scanned:
                        ocr_result = self._engine.recognize(image_bgr)
                        page_text: GlyphText | None = None
                        loader: Callable[[], GlyphText | None] | None = None
                    else:
                        ocr_result = None
                        page_text = text_layer_glyphs(page, number)
                        loader = _constant_text_loader(page_text)

                    layout = self._layout_engine.analyze_image(
                        image_bgr,
                        page_no=number,
                        page_size=frame.display_size,
                        ocr=ocr_result,
                        page_box=frame.box,
                        page_text_loader=loader,
                        frame=frame,
                    )
                    if ocr_result is not None:
                        scale = layout.ocr_scale or (
                            image_bgr.shape[1] / frame.display_size[0],
                            image_bgr.shape[0] / frame.display_size[1],
                        )
                        page_glyphs = ocr_glyphs(
                            ocr_result.word_results,
                            page_no=number,
                            frame=frame,
                            scale=scale,
                            line_texts=ocr_result.texts,
                        )
                    else:
                        if page_text is None:
                            raise RuntimeError(f"Page {number} missing extracted text layer")
                        page_glyphs = page_text
                    yield _onnx_page_reading(
                        layout,
                        page_glyphs,
                        frame,
                        scanned=is_scanned,
                        min_score=self._min_score,
                    )
                finally:
                    page.close()
        finally:
            document.close()
