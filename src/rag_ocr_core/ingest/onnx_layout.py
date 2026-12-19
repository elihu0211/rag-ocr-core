"""純 CPU ONNX 版面偵測與表格結構還原（`rapid-layout` ＋ `rapid-table`）。

輸出對齊 `layout` 的資料模型（`PageLayout`、`LayoutRegion`、`LayoutTable`、`LayoutTableCell`、`DisplayBox`），
與 `docling_layout` 並存而不引入 PyTorch、PaddlePaddle 或 AGPL 套件／權重。

- 需要 ``layout`` extra；沒裝推論套件也能 import 本模組與設定型別，第一次分析時才以鎖延遲載入模型。
- 預設版面模型為 `OnnxLayoutModel.PP_DOC_LAYOUTV3`（Apache-2.0，自帶閱讀順序與 25 類中文／英文版面標籤），
  表格結構模型為 `OnnxTableModel.SLANET_PLUS`（Apache-2.0）。
- 哪些頁辨字由呼叫端以 ``ocr_pages`` 指定；沒傳 ``ocr_engine`` 時於需要辨字時才建預設 `create_ocr_engine()`
  （不含禁字）。
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag_ocr_core.ingest.layout import DisplayBox, LayoutRegion, LayoutTable, LayoutTableCell, PageLayout
from rag_ocr_core.ingest.ocr import OcrEngine, OcrPage, create_ocr_engine, onnx_threads
from rag_ocr_core.pdf.box import Box, contains_center
from rag_ocr_core.pdf.glyph_text import GlyphText

if TYPE_CHECKING:
    from rag_ocr_core.pdf.glyphs import PageFrame


class OnnxLayoutModel(StrEnum):
    """Apache-2.0 授權的純 CPU ONNX 版面模型（對應 ``rapid-layout`` 的模型名稱）。"""

    PP_DOC_LAYOUTV3 = "pp_doc_layoutv3"
    """預設：支援中英文與印章、自帶閱讀順序，空白頁不易誤報。"""
    PP_DOC_LAYOUTV2 = "pp_doc_layoutv2"
    """RT-DETR 加指標網路閱讀順序。"""
    PP_LAYOUT_CDLA = "pp_layout_cdla"
    """輕量中文文件版面模型（不含內建閱讀順序，由本模組補排）。"""
    PP_LAYOUT_PUBLAYNET = "pp_layout_publaynet"
    PP_LAYOUT_TABLE = "pp_layout_table"


class OnnxTableModel(StrEnum):
    """Apache-2.0 授權的純 CPU ONNX 表格結構模型（對應 ``rapid-table`` 的模型名稱）。"""

    SLANET_PLUS = "slanet_plus"
    """預設：支援有線與無線跨欄表格。"""
    PPSTRUCTURE_ZH = "ppstructure_zh"
    PPSTRUCTURE_EN = "ppstructure_en"


#: 自帶模型預測閱讀順序的版面模型；其餘模型需由幾何排序補出閱讀順序。
_ORDERED_LAYOUT_MODELS = frozenset({OnnxLayoutModel.PP_DOC_LAYOUTV2, OnnxLayoutModel.PP_DOC_LAYOUTV3})

#: 版面標籤正規化為 Docling `DocItemLabel` 字串與是否屬於 `furniture`（頁首頁尾）。
_LABEL_MAP: dict[str, tuple[str, bool]] = {
    "doc_title": ("title", False),
    "paragraph_title": ("section_header", False),
    "title": ("section_header", False),
    "header": ("page_header", True),
    "header_image": ("page_header", True),
    "footer": ("page_footer", True),
    "footer_image": ("page_footer", True),
    "figure_title": ("caption", False),
    "table_caption": ("caption", False),
    "figure_caption": ("caption", False),
    "caption": ("caption", False),
    "footnote": ("footnote", False),
    "vision_footnote": ("footnote", False),
    "table_footnote": ("footnote", False),
    "image": ("picture", False),
    "figure": ("picture", False),
    "chart": ("picture", False),
    "seal": ("picture", False),
    "display_formula": ("formula", False),
    "inline_formula": ("formula", False),
    "equation": ("formula", False),
    "formula_number": ("formula", False),
    "algorithm": ("code", False),
    "list": ("list_item", False),
    "content": ("document_index", False),
    "reference": ("reference", False),
    "text": ("text", False),
    "abstract": ("text", False),
    "aside_text": ("text", False),
    "vertical_text": ("text", False),
    "reference_content": ("text", False),
    "plain text": ("text", False),
}

#: 可配對給表格的表名標籤；排除 ``figure_caption``，免得圖說誤掛到鄰近表格。
_TABLE_CAPTION_LABELS = frozenset({"table_caption", "figure_title", "caption"})
#: 可配對給表格的圖表註腳標籤；一般頁底 ``footnote`` 不掛入表格。
_TABLE_FOOTNOTE_LABELS = frozenset({"table_footnote", "vision_footnote"})
#: 配對表名時允許的最大垂直間距下限（pt），約三行文字高度。
_CAPTION_MAX_GAP_PT = 36.0
#: 配對表格註腳時允許的最大垂直間距下限（pt），約兩行文字高度。
_FOOTNOTE_MAX_GAP_PT = 24.0


@dataclass(frozen=True, slots=True)
class OnnxLayoutConfig:
    """`OnnxLayoutEngine` 的參數設定。"""

    layout_model: OnnxLayoutModel = OnnxLayoutModel.PP_DOC_LAYOUTV3
    table_model: OnnxTableModel = OnnxTableModel.SLANET_PLUS
    layout_model_path: Path | None = None
    """自訂本地版面 ONNX 檔路徑（離線環境預置權重用）；None 由套件快取或自動下載。"""
    table_model_path: Path | None = None
    """自訂本地表格 ONNX 檔路徑（離線環境預置權重用）；None 由套件快取或自動下載。"""
    conf_thresh: float = 0.4
    iou_thresh: float = 0.5
    threads: int | None = None
    render_scale: float = 3.0
    """PDF 渲染倍率；3.0 等同 216 dpi，與 `docling_ocr.OCR_SCALE` 一致。"""
    table_padding: int = 8
    """裁切表格送入表格結構模型前四周保留的像素邊界，避免緊貼框線被截斷。"""

    def __post_init__(self) -> None:
        OnnxLayoutModel(self.layout_model)
        OnnxTableModel(self.table_model)
        if not 0.0 < self.conf_thresh <= 1.0:
            raise ValueError(f"conf_thresh must be in (0, 1]; got {self.conf_thresh}")
        if not 0.0 < self.iou_thresh <= 1.0:
            raise ValueError(f"iou_thresh must be in (0, 1]; got {self.iou_thresh}")
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"threads must be >= 1; got {self.threads}")
        if self.render_scale <= 0:
            raise ValueError(f"render_scale must be > 0; got {self.render_scale}")
        if self.table_padding < 0:
            raise ValueError(f"table_padding must be >= 0; got {self.table_padding}")


@dataclass(frozen=True, slots=True)
class _Detection:
    raw_label: str
    label: str
    furniture: bool
    bbox: DisplayBox
    pixel_box: tuple[float, float, float, float]


def _normalize_label(raw_label: str, bbox: DisplayBox, page_height: float) -> tuple[str, bool]:
    """把版面模型標籤轉成 Docling `DocItemLabel` 與 `furniture` 旗標。"""
    if raw_label == "number":
        center_y = (bbox[1] + bbox[3]) / 2
        return ("page_header", True) if center_y < page_height / 2 else ("page_footer", True)
    return _LABEL_MAP.get(raw_label, (raw_label, False))


def _xy_cut_order(items: Sequence[tuple[int, DisplayBox]]) -> list[int]:
    """以遞迴 XY-cut 排出不含內建讀序模型的閱讀順序（由上而下、左欄先於右欄）。"""
    if len(items) <= 1:
        return [index for index, _ in items]

    by_y = sorted(items, key=lambda item: (item[1][1], item[1][0]))
    y_bands: list[list[tuple[int, DisplayBox]]] = [[by_y[0]]]
    max_bottom = by_y[0][1][3]
    for item in by_y[1:]:
        if item[1][1] > max_bottom:
            y_bands.append([item])
        else:
            y_bands[-1].append(item)
        max_bottom = max(max_bottom, item[1][3])
    if len(y_bands) > 1:
        return [index for band in y_bands for index in _xy_cut_order(band)]

    by_x = sorted(items, key=lambda item: (item[1][0], item[1][1]))
    x_cols: list[list[tuple[int, DisplayBox]]] = [[by_x[0]]]
    max_right = by_x[0][1][2]
    for item in by_x[1:]:
        if item[1][0] > max_right:
            x_cols.append([item])
        else:
            x_cols[-1].append(item)
        max_right = max(max_right, item[1][2])
    if len(x_cols) > 1:
        return [index for col in x_cols for index in _xy_cut_order(col)]

    return [index for index, _ in sorted(items, key=lambda item: (round(item[1][1], 1), item[1][0]))]


def _table_cell_headers(tags: Sequence[str]) -> list[bool]:
    """依 HTML 結構 tag 順序判定每個儲存格是否位在 ``<thead>`` 內。"""
    in_thead = False
    headers: list[bool] = []
    for tag in tags:
        if tag == "<thead>":
            in_thead = True
        elif tag in ("</thead>", "<tbody>"):
            in_thead = False
        elif tag.startswith("<td"):
            headers.append(in_thead)
    return headers


def _cell_display_box(
    raw_box: Sequence[float],
    crop_origin: tuple[int, int],
    page_px: tuple[int, int],
    scale: tuple[float, float],
) -> DisplayBox | None:
    """將表格裁圖上的 4 點或 8 點儲存格框換算回整頁顯示座標（pt、左上原點）。"""
    if len(raw_box) == 8:
        xs = [float(raw_box[i]) for i in (0, 2, 4, 6)]
        ys = [float(raw_box[i]) for i in (1, 3, 5, 7)]
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    elif len(raw_box) == 4:
        left, top, right, bottom = (float(v) for v in raw_box)
    else:
        return None
    ox, oy = crop_origin
    px_w, px_h = page_px
    x0 = max(0.0, min(float(px_w), left + ox))
    y0 = max(0.0, min(float(px_h), top + oy))
    x1 = max(0.0, min(float(px_w), right + ox))
    y1 = max(0.0, min(float(px_h), bottom + oy))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0 / scale[0], y0 / scale[1], x1 / scale[0], y1 / scale[1])


def _analyze_table(
    table_engine: Any,
    image_bgr: Any,
    pixel_box: tuple[float, float, float, float],
    table_bbox: DisplayBox,
    *,
    page_no: int,
    scale: tuple[float, float],
    padding: int,
) -> LayoutTable:
    """裁出表格影像送入表格結構模型，還原行列跨距與儲存格顯示座標。"""
    img_h, img_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    crop_x0 = max(0, math.floor(pixel_box[0]) - padding)
    crop_y0 = max(0, math.floor(pixel_box[1]) - padding)
    crop_x1 = min(img_w, math.ceil(pixel_box[2]) + padding)
    crop_y1 = min(img_h, math.ceil(pixel_box[3]) + padding)
    if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
        return LayoutTable(page_no, table_bbox, 0, 0, (), "")

    from numpy.exceptions import AxisError

    crop = image_bgr[crop_y0:crop_y1, crop_x0:crop_x1].copy()
    if getattr(crop, "ndim", 3) == 2:
        import numpy as np

        crop = np.repeat(crop[..., None], 3, axis=2)
    try:
        pred_structures, cell_bboxes = table_engine.table_structure([crop])
    except AxisError:
        # rapid-table 3.0.2 在無儲存格預測時對空一維陣列執行 np.all(..., axis=1) 會拋 AxisError
        return LayoutTable(page_no, table_bbox, 0, 0, (), "")

    if not pred_structures:
        return LayoutTable(page_no, table_bbox, 0, 0, (), "")

    tags = pred_structures[0][0]
    logic_points_batch = table_engine.table_matcher.decode_logic_points(pred_structures)
    if len(logic_points_batch) == 0 or len(logic_points_batch[0]) == 0:
        return LayoutTable(page_no, table_bbox, 0, 0, (), "")

    logic_points = logic_points_batch[0]
    raw_boxes = cell_bboxes[0] if len(cell_bboxes) > 0 else ()
    # rapid-table 的 filter_blank_bbox 可能濾掉全零框，使 raw_boxes 少於 logic_points；數量不符時不硬對位以免錯位。
    aligned_boxes = raw_boxes if len(raw_boxes) == len(logic_points) else None
    headers = _table_cell_headers(tags)

    cells: list[LayoutTableCell] = []
    max_row = 0
    max_col = 0
    for idx, point in enumerate(logic_points):
        r_start, r_end, c_start, c_end = (int(v) for v in point)
        row_span = max(1, r_end - r_start + 1)
        col_span = max(1, c_end - c_start + 1)
        max_row = max(max_row, r_start + row_span)
        max_col = max(max_col, c_start + col_span)
        cell_box = (
            _cell_display_box(aligned_boxes[idx], (crop_x0, crop_y0), (img_w, img_h), scale)
            if aligned_boxes is not None
            else None
        )
        cells.append(
            LayoutTableCell(
                row=r_start,
                col=c_start,
                row_span=row_span,
                col_span=col_span,
                column_header=headers[idx] if idx < len(headers) else False,
                bbox=cell_box,
            )
        )
    return LayoutTable(page_no, table_bbox, max_row, max_col, tuple(cells), "")


def _quad_bbox(quad: Sequence[Sequence[float]]) -> Box:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def _ocr_text_in_box(ocr: OcrPage, bbox: DisplayBox, scale: tuple[float, float]) -> str:
    """從整頁 `OcrPage` 抽出中心落在 *bbox* 內的行／字文字。"""
    region_px: Box = (bbox[0] * scale[0], bbox[1] * scale[1], bbox[2] * scale[0], bbox[3] * scale[1])
    chunks: list[str] = []
    for line_text, words, line_box in zip(ocr.texts, ocr.word_results, ocr.line_boxes, strict=True):
        if words:
            matched = [w[0] for w in words if contains_center(region_px, _quad_bbox(w[2]))]
            if not matched:
                continue
            chunks.append(line_text if len(matched) == len(words) else "".join(matched))
        elif line_box and contains_center(region_px, _quad_bbox(line_box)):
            chunks.append(line_text)
    return " ".join(" ".join(chunks).split())


def _extract_caption_text(
    bbox: DisplayBox,
    *,
    page_no: int,
    scale: tuple[float, float],
    ocr: OcrPage | None,
    page_text_loader: Callable[[], GlyphText | None] | None,
    frame: PageFrame | None,
) -> str:
    if ocr is not None:
        return _ocr_text_in_box(ocr, bbox, scale)
    if page_text_loader is not None and frame is not None:
        from rag_ocr_core.pdf.glyphs import partition_glyphs

        page_text = page_text_loader()
        if page_text is not None:
            user_box = frame.to_user_box(*bbox)
            return " ".join(partition_glyphs(page_text, page_no, [user_box])[0].text.split())
    return ""


def _vertical_gap(a: DisplayBox, b: DisplayBox) -> float:
    return max(0.0, max(a[1], b[1]) - min(a[3], b[3]))


def _has_horizontal_overlap(a: DisplayBox, b: DisplayBox) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0])


def _closest_table_index(
    region: _Detection,
    table_indices: Sequence[int],
    picture_indices: Sequence[int],
    detections: Sequence[_Detection],
    *,
    max_gap: float,
    below_only: bool,
) -> int | None:
    """回傳最鄰近且水平重疊的表格在 *detections* 的索引；若有更近的圖區則不配對。"""
    best_idx: int | None = None
    best_gap = max_gap + 1.0
    r_center_y = (region.bbox[1] + region.bbox[3]) / 2
    for t_idx in table_indices:
        t_box = detections[t_idx].bbox
        if not _has_horizontal_overlap(region.bbox, t_box):
            continue
        if below_only and r_center_y < (t_box[1] + t_box[3]) / 2:
            continue
        gap = _vertical_gap(region.bbox, t_box)
        if gap <= max_gap and gap < best_gap:
            best_gap = gap
            best_idx = t_idx

    if best_idx is None:
        return None

    if region.raw_label not in ("table_caption", "table_footnote"):
        for p_idx in picture_indices:
            p_box = detections[p_idx].bbox
            if _has_horizontal_overlap(region.bbox, p_box) and _vertical_gap(region.bbox, p_box) < best_gap:
                return None
    return best_idx


def _assemble_items(
    detections: Sequence[_Detection],
    tables: dict[int, LayoutTable],
    *,
    page_no: int,
    scale: tuple[float, float],
    ocr: OcrPage | None,
    page_text_loader: Callable[[], GlyphText | None] | None,
    frame: PageFrame | None,
) -> tuple[LayoutRegion | LayoutTable, ...]:
    """依閱讀順序組出頁面項目，並把配對給表格的表名與圖表註腳緊接在表格之後。"""
    table_indices = [i for i, d in enumerate(detections) if i in tables]
    picture_indices = [i for i, d in enumerate(detections) if d.label == "picture"]

    attached_captions: dict[int, list[int]] = {i: [] for i in table_indices}
    attached_children: dict[int, list[int]] = {i: [] for i in table_indices}
    consumed: set[int] = set()

    if table_indices:
        for idx, det in enumerate(detections):
            height = det.bbox[3] - det.bbox[1]
            if det.raw_label in _TABLE_CAPTION_LABELS:
                t_idx = _closest_table_index(
                    det,
                    table_indices,
                    picture_indices,
                    detections,
                    max_gap=max(_CAPTION_MAX_GAP_PT, 2.5 * height),
                    below_only=False,
                )
            elif det.raw_label in _TABLE_FOOTNOTE_LABELS:
                t_idx = _closest_table_index(
                    det,
                    table_indices,
                    picture_indices,
                    detections,
                    max_gap=max(_FOOTNOTE_MAX_GAP_PT, 2.0 * height),
                    below_only=True,
                )
            else:
                continue
            if t_idx is not None:
                consumed.add(idx)
                attached_children[t_idx].append(idx)
                if det.raw_label in _TABLE_CAPTION_LABELS:
                    attached_captions[t_idx].append(idx)

    items: list[LayoutRegion | LayoutTable] = []
    for idx, det in enumerate(detections):
        if idx in consumed:
            continue
        if idx in tables:
            table = tables[idx]
            caption_parts = [
                _extract_caption_text(
                    detections[c_idx].bbox,
                    page_no=page_no,
                    scale=scale,
                    ocr=ocr,
                    page_text_loader=page_text_loader,
                    frame=frame,
                )
                for c_idx in attached_captions[idx]
            ]
            caption = " ".join(part for part in caption_parts if part)
            items.append(
                LayoutTable(
                    page_no=table.page_no,
                    bbox=table.bbox,
                    n_rows=table.n_rows,
                    n_cols=table.n_cols,
                    cells=table.cells,
                    caption=caption,
                )
            )
            for child_idx in attached_children[idx]:
                child = detections[child_idx]
                items.append(
                    LayoutRegion(
                        page_no=page_no,
                        label=child.label,
                        furniture=child.furniture,
                        bbox=child.bbox,
                        level=1,
                        in_table=True,
                    )
                )
            continue
        items.append(
            LayoutRegion(
                page_no=page_no,
                label=det.label,
                furniture=det.furniture,
                bbox=det.bbox,
                level=1,
                in_table=False,
            )
        )
    return tuple(items)


class OnnxLayoutEngine:
    """純 CPU ONNX 版面偵測與表格結構還原引擎。模型載入有鎖；推論共用 ONNX session，不可並行呼叫。"""

    def __init__(self, config: OnnxLayoutConfig | None = None) -> None:
        self._config = config or OnnxLayoutConfig()
        self._layout_engine: Any = None
        self._table_engine: Any = None
        self._lock = threading.Lock()

    @property
    def config(self) -> OnnxLayoutConfig:
        return self._config

    def _load(self) -> tuple[Any, Any]:
        with self._lock:
            if self._layout_engine is None or self._table_engine is None:
                from rapid_layout import RapidLayout
                from rapid_layout.utils.typings import EngineType as LayoutEngineType
                from rapid_layout.utils.typings import ModelType as LayoutModelType
                from rapid_layout.utils.typings import RapidLayoutInput
                from rapid_table import RapidTable, RapidTableInput
                from rapid_table.utils.typings import EngineType as TableEngineType
                from rapid_table.utils.typings import ModelType as TableModelType

                cfg = self._config
                cpu_count = os.cpu_count() or 1
                threads = min(cfg.threads or onnx_threads(), cpu_count)
                engine_cfg = {"intra_op_num_threads": threads, "inter_op_num_threads": 1}

                layout_input = RapidLayoutInput(
                    model_type=LayoutModelType(str(cfg.layout_model)),
                    model_dir_or_path=str(cfg.layout_model_path) if cfg.layout_model_path is not None else None,
                    engine_type=LayoutEngineType.ONNXRUNTIME,
                    engine_cfg=engine_cfg,
                    conf_thresh=cfg.conf_thresh,
                    iou_thresh=cfg.iou_thresh,
                )
                table_input = RapidTableInput(
                    model_type=TableModelType(str(cfg.table_model)),
                    model_dir_or_path=str(cfg.table_model_path) if cfg.table_model_path is not None else None,
                    engine_type=TableEngineType.ONNXRUNTIME,
                    engine_cfg=engine_cfg,
                    use_ocr=False,
                )
                self._layout_engine = RapidLayout(layout_input)
                self._table_engine = RapidTable(table_input)
            return self._layout_engine, self._table_engine

    def analyze_image(
        self,
        image_bgr: Any,
        *,
        page_no: int = 1,
        page_size: tuple[float, float] | None = None,
        ocr: OcrPage | None = None,
        page_box: Box = (0.0, 0.0, 0.0, 0.0),
        page_text_loader: Callable[[], GlyphText | None] | None = None,
        frame: PageFrame | None = None,
    ) -> PageLayout:
        """對單頁 BGR 影像執行版面偵測與表格結構還原，回傳 `PageLayout`。"""
        layout_engine, table_engine = self._load()
        img_h, img_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
        size = page_size if page_size is not None else (float(img_w), float(img_h))
        if size[0] <= 0 or size[1] <= 0:
            return PageLayout(
                page_no=page_no,
                size=size,
                items=(),
                ocr=ocr,
                ocr_scale=None,
                page_box=page_box,
            )

        scale = (img_w / size[0], img_h / size[1])
        layout_out = layout_engine(image_bgr)
        raw_boxes = layout_out.boxes if layout_out.boxes is not None else ()
        raw_labels = layout_out.class_names if layout_out.class_names is not None else ()

        detections: list[_Detection] = []
        for box, raw_label in zip(raw_boxes, raw_labels, strict=True):
            px0, py0, px1, py1 = (float(v) for v in box)
            px0 = max(0.0, min(float(img_w), px0))
            py0 = max(0.0, min(float(img_h), py0))
            px1 = max(0.0, min(float(img_w), px1))
            py1 = max(0.0, min(float(img_h), py1))
            if px1 <= px0 or py1 <= py0:
                continue
            bbox: DisplayBox = (px0 / scale[0], py0 / scale[1], px1 / scale[0], py1 / scale[1])
            label, furniture = _normalize_label(str(raw_label), bbox, size[1])
            detections.append(
                _Detection(
                    raw_label=str(raw_label),
                    label=label,
                    furniture=furniture,
                    bbox=bbox,
                    pixel_box=(px0, py0, px1, py1),
                )
            )

        if OnnxLayoutModel(self._config.layout_model) not in _ORDERED_LAYOUT_MODELS and len(detections) > 1:
            order = _xy_cut_order([(i, det.bbox) for i, det in enumerate(detections)])
            detections = [detections[i] for i in order]

        tables: dict[int, LayoutTable] = {}
        for idx, det in enumerate(detections):
            if det.raw_label == "table":
                tables[idx] = _analyze_table(
                    table_engine,
                    image_bgr,
                    det.pixel_box,
                    det.bbox,
                    page_no=page_no,
                    scale=scale,
                    padding=self._config.table_padding,
                )

        items = _assemble_items(
            detections,
            tables,
            page_no=page_no,
            scale=scale,
            ocr=ocr,
            page_text_loader=page_text_loader,
            frame=frame,
        )
        return PageLayout(
            page_no=page_no,
            size=size,
            items=items,
            ocr=ocr,
            ocr_scale=scale if ocr is not None else None,
            page_box=page_box,
        )


def _text_loader(page: Any, page_no: int) -> Callable[[], GlyphText | None]:
    """僅在該頁實際有表格需要配對表名時，才從 pdfium 抽取逐字序列。"""
    from rag_ocr_core.pdf.glyphs import text_layer_glyphs
    from rag_ocr_core.pdf.text_layer import text_layer_overloaded

    cached: list[GlyphText | None] = []

    def _load() -> GlyphText | None:
        if not cached:
            cached.append(None if text_layer_overloaded(page) else text_layer_glyphs(page, page_no))
        return cached[0]

    return _load


def parse_page_range(
    engine: OnnxLayoutEngine,
    pdf_path: Path,
    first: int,
    last: int,
    ocr_pages: frozenset[int],
    *,
    ocr_engine: OcrEngine | None = None,
) -> list[PageLayout]:
    """第 *first*～*last* 頁（1 起算、含兩端）的純 CPU ONNX 版面與表格結構。"""
    import pypdfium2 as pdfium

    from rag_ocr_core.pdf.glyphs import PageFrame

    wanted_ocr = ocr_pages & frozenset(range(first, last + 1))
    active_ocr = ocr_engine if ocr_engine is not None else (create_ocr_engine() if wanted_ocr else None)

    document = pdfium.PdfDocument(pdf_path)
    try:
        total_pages = len(document)
        layouts: list[PageLayout] = []
        for page_no in range(first, last + 1):
            if not 1 <= page_no <= total_pages:
                layouts.append(PageLayout(page_no=page_no, size=(0.0, 0.0), items=(), ocr=None, ocr_scale=None))
                continue
            page = document[page_no - 1]
            try:
                frame = PageFrame.of(page)
                bitmap = page.render(scale=engine.config.render_scale)
                try:
                    image_bgr = bitmap.to_numpy().copy()
                finally:
                    bitmap.close()

                ocr_result: OcrPage | None = None
                page_text_loader: Callable[[], GlyphText | None] | None = None
                if page_no in wanted_ocr:
                    if active_ocr is None:
                        raise RuntimeError(f"Page {page_no} requires OCR engine")
                    ocr_result = active_ocr.recognize(image_bgr)
                else:
                    page_text_loader = _text_loader(page, page_no)

                layouts.append(
                    engine.analyze_image(
                        image_bgr,
                        page_no=page_no,
                        page_size=frame.display_size,
                        ocr=ocr_result,
                        page_box=frame.box,
                        page_text_loader=page_text_loader,
                        frame=frame,
                    )
                )
            finally:
                page.close()
        return layouts
    finally:
        document.close()
