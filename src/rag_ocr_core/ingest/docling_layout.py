"""以 Docling 取一段頁的版面與表格結構（閱讀順序、區塊框、表格格子框），掃描頁同時取回辨字結果。

一次只 convert 一段頁（``page_range``），處理完就丟掉 Docling 文件物件：整份一次轉會讓記憶體隨頁數成長。

版面模型用 Docling 預設，表格預設 `TableStructure.ACCURATE`。文字不取 ``item.text``：呼叫端用逐字序列組內文，這裡只交框
（顯示座標 pt、左上原點）。唯一例外是表名（``caption_text``）：它沒有逐字框，只作為整表的標題句。表名區塊本身仍是一框。

哪些頁辨字由呼叫端決定（``ocr_pages``）。沒傳引擎就用 `create_ocr_engine()`，不含禁字；要排除地區用字由呼叫端傳入引擎。
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

from rag_ocr_core.ingest.docling_ocr import OcrJob, ocr_job, ocr_options
from rag_ocr_core.ingest.layout import DisplayBox, LayoutRegion, LayoutTable, LayoutTableCell, PageLayout
from rag_ocr_core.ingest.ocr import OcrEngine, OcrPage, create_ocr_engine
from rag_ocr_core.ingest.upright import read_upright


def _box(bbox: Any, page_height: float) -> DisplayBox:
    b = bbox.to_top_left_origin(page_height=page_height)
    return (float(b.l), float(b.t), float(b.r), float(b.b))


def _under_table(item: Any, doc: Any, table_type: Any) -> bool:
    """閱讀順序模型把配對好的表名、註腳掛成表格的子節點；`iterate_items` 先序走訪，它們排在表格之後。"""
    parent = item.parent
    while parent is not None:
        node = parent.resolve(doc)
        if isinstance(node, table_type):
            return True
        parent = node.parent
    return False


class TableStructure(StrEnum):
    """表格結構。只作用在版面框出的表，不整頁辨字。"""

    HIGH = "high"
    """granite-vision，輸出 OTSL。Docling 把生成長度設成 tokenizer 的 model_max_length，這個模型該值沒有上限。"""
    ACCURATE = "accurate"
    """TableFormer accurate，並做格子配對。預設用這個。"""


def table_structure_options(structure: TableStructure = TableStructure.ACCURATE) -> Any:
    """Docling 的表格結構選項。預設 TableFormer accurate，不把模型名寫進程式。"""
    from docling.datamodel.pipeline_options import (
        GraniteVisionTableStructureOptions,
        TableFormerMode,
        TableStructureOptions,
    )

    match TableStructure(structure):
        case TableStructure.HIGH:
            return GraniteVisionTableStructureOptions()
        case TableStructure.ACCURATE:
            return TableStructureOptions(mode=TableFormerMode.ACCURATE, do_cell_matching=True)


def build_converter(*, threads: int = 4, table: TableStructure = TableStructure.ACCURATE) -> Any:
    """Docling ``DocumentConverter``。版面與表格模型走 CPU；``threads`` 是該路徑的執行緒數，預設 4。"""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.allow_external_plugins = True  # rag_ocr 由 entry point 註冊，不允許外部外掛就載不到
    options.do_ocr = True
    options.ocr_options = ocr_options()
    options.do_table_structure = True
    options.table_structure_options = table_structure_options(table)
    options.generate_page_images = False
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=threads)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def _page_layouts(
    doc: Any,
    first: int,
    last: int,
    ocr_results: Mapping[int, tuple[OcrPage, tuple[float, float]]],
    *,
    table_type: Any,
    header_type: Any,
    furniture_layer: Any,
    content_layers: set[Any],
) -> list[PageLayout]:
    per_page: dict[int, list[LayoutRegion | LayoutTable]] = {p: [] for p in range(first, last + 1)}
    for item, _depth in doc.iterate_items(included_content_layers=content_layers):
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        page_no = prov[0].page_no
        height = doc.pages[page_no].size.height
        if isinstance(item, table_type):
            cells = tuple(
                LayoutTableCell(
                    row=c.start_row_offset_idx,
                    col=c.start_col_offset_idx,
                    row_span=c.row_span,
                    col_span=c.col_span,
                    column_header=bool(c.column_header),
                    bbox=_box(c.bbox, height) if c.bbox is not None else None,
                )
                for c in item.data.table_cells
            )
            caption = " ".join(item.caption_text(doc).split())
            per_page[page_no].append(
                LayoutTable(page_no, _box(prov[0].bbox, height), item.data.num_rows, item.data.num_cols, cells, caption)
            )
            continue
        in_table = _under_table(item, doc, table_type)
        for p in prov:
            per_page.setdefault(p.page_no, []).append(
                LayoutRegion(
                    page_no=p.page_no,
                    label=item.label.value,
                    furniture=item.content_layer == furniture_layer,
                    bbox=_box(p.bbox, doc.pages[p.page_no].size.height),
                    # SectionHeaderItem.level 才是標題層級；iterate_items 的第二個值是樹深
                    level=max(item.level, 1) if isinstance(item, header_type) else 1,
                    in_table=in_table,
                )
            )
    pages = []
    for page_no in range(first, last + 1):
        size = doc.pages[page_no].size if page_no in doc.pages else None
        ocr = ocr_results.get(page_no)
        pages.append(
            PageLayout(
                page_no=page_no,
                size=(float(size.width), float(size.height)) if size else (0.0, 0.0),
                items=tuple(per_page.get(page_no, ())),
                ocr=ocr[0] if ocr else None,
                ocr_scale=ocr[1] if ocr else None,
            )
        )
    return pages


def _convert(
    converter: Any, pdf_path: Path, first: int, last: int, ocr_pages: frozenset[int], engine: OcrEngine
) -> list[PageLayout]:
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.exceptions import ConversionError
    from docling_core.types.doc.common.content_layer import ContentLayer
    from docling_core.types.doc.items.table.table import TableItem
    from docling_core.types.doc.items.text import SectionHeaderItem

    # 與模型建構時拿到的是同一個 options 物件；掛在上面，OCR 那條執行緒才讀得到。
    ocr_opts = converter.format_to_options[InputFormat.PDF].pipeline_options.ocr_options
    with ocr_job(ocr_opts, OcrJob(ocr_pages=ocr_pages, engine=engine)) as job:
        result = converter.convert(pdf_path, page_range=(first, last), raises_on_error=True)
    if result.status != ConversionStatus.SUCCESS:
        # raises_on_error 只擋每一頁都失敗。某個階段（例如辨字）對一批頁拋錯時，Docling 把同批的頁都記成失敗、
        # 狀態記成 PARTIAL_SUCCESS 照樣回傳：那幾頁沒有版面框（同批不用辨字的頁也一樣），拋錯的頁沒有辨字結果。
        # 同一個例外在同批每頁各記一筆，訊息只留不重複的。
        details = "; ".join(dict.fromkeys(error.error_message for error in result.errors))
        raise ConversionError(
            f"Conversion failed for: {pdf_path} pages {first}-{last} with status: {result.status.value}."
            + (f" Errors: {details}" if details else "")
        )
    return _page_layouts(
        result.document,
        first,
        last,
        job.results,
        table_type=TableItem,
        header_type=SectionHeaderItem,
        furniture_layer=ContentLayer.FURNITURE,
        content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
    )


def parse_page_range(
    converter: Any,
    pdf_path: Path,
    first: int,
    last: int,
    ocr_pages: frozenset[int],
    *,
    ocr_engine: OcrEngine | None = None,
) -> list[PageLayout]:
    """第 *first*～*last* 頁（1 起算、含兩端）的版面。內容橫放的辨字頁轉正後重讀，座標仍是原頁的（`ingest.upright`）。

    只要有一頁沒轉成功就拋 ``docling.exceptions.ConversionError``，訊息帶 Docling 回報的錯誤，不回傳缺頁的結果。
    """
    engine = ocr_engine if ocr_engine is not None else create_ocr_engine()
    wanted = ocr_pages & frozenset(range(first, last + 1))
    return [
        read_upright(pdf_path, layout, lambda path: _convert(converter, path, 1, 1, frozenset({1}), engine)[0])
        for layout in _convert(converter, pdf_path, first, last, wanted, engine)
    ]
