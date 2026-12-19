"""ONNX 版面與表格還原用的純幾何與標籤正規化函式（無推論或 PDF 套件相依）。"""

from collections.abc import Sequence
from dataclasses import dataclass

from rag_ocr_core.ingest.layout import DisplayBox
from rag_ocr_core.pdf.box import Box

#: 版面標籤正規化為 Docling `DocItemLabel` 字串與是否屬於 `furniture`（頁首頁尾）。
LABEL_MAP: dict[str, tuple[str, bool]] = {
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
TABLE_CAPTION_LABELS = frozenset({"table_caption", "figure_title", "caption"})
#: 可配對給表格的圖表註腳標籤；一般頁底 ``footnote`` 不掛入表格。
TABLE_FOOTNOTE_LABELS = frozenset({"table_footnote", "vision_footnote"})
#: 配對表名時允許的最大垂直間距下限（pt），約三行文字高度。
CAPTION_MAX_GAP_PT = 36.0
#: 配對表格註腳時允許的最大垂直間距下限（pt），約兩行文字高度。
FOOTNOTE_MAX_GAP_PT = 24.0


@dataclass(frozen=True, slots=True)
class Detection:
    raw_label: str
    label: str
    furniture: bool
    bbox: DisplayBox
    pixel_box: tuple[float, float, float, float]


def normalize_label(raw_label: str, bbox: DisplayBox, page_height: float) -> tuple[str, bool]:
    """把版面模型標籤轉成 Docling `DocItemLabel` 與 `furniture` 旗標。"""
    if raw_label == "number":
        center_y = (bbox[1] + bbox[3]) / 2
        return ("page_header", True) if center_y < page_height / 2 else ("page_footer", True)
    return LABEL_MAP.get(raw_label, (raw_label, False))


def xy_cut_order(items: Sequence[tuple[int, DisplayBox]]) -> list[int]:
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
        return [index for band in y_bands for index in xy_cut_order(band)]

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
        return [index for col in x_cols for index in xy_cut_order(col)]

    return [index for index, _ in sorted(items, key=lambda item: (round(item[1][1], 1), item[1][0]))]


def table_cell_headers(tags: Sequence[str]) -> list[bool]:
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


def cell_display_box(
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


def quad_bbox(quad: Sequence[Sequence[float]]) -> Box:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def vertical_gap(a: DisplayBox, b: DisplayBox) -> float:
    return max(0.0, max(a[1], b[1]) - min(a[3], b[3]))


def has_horizontal_overlap(a: DisplayBox, b: DisplayBox) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0])


def closest_table_index(
    region: Detection,
    table_indices: Sequence[int],
    picture_indices: Sequence[int],
    detections: Sequence[Detection],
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
        if not has_horizontal_overlap(region.bbox, t_box):
            continue
        if below_only and r_center_y < (t_box[1] + t_box[3]) / 2:
            continue
        gap = vertical_gap(region.bbox, t_box)
        if gap <= max_gap and gap < best_gap:
            best_gap = gap
            best_idx = t_idx

    if best_idx is None:
        return None

    if region.raw_label not in ("table_caption", "table_footnote"):
        for p_idx in picture_indices:
            p_box = detections[p_idx].bbox
            if has_horizontal_overlap(region.bbox, p_box) and vertical_gap(region.bbox, p_box) < best_gap:
                return None
    return best_idx
