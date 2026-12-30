"""Docling 的 OCR 外掛：以本函式庫的辨字引擎取代內建 OCR（官方的 ``docling`` entry point 與 ``BaseOcrModel``）。

用法：``PdfPipelineOptions`` 設 ``allow_external_plugins=True``、``ocr_options=ocr_options()``，轉換時以 `ocr_job`
指定引擎與要辨字的頁（可依 `rag_ocr_core.pdf.text_layer` 判斷）。指定頁整頁送辨字，其他頁的 PDF 文字格原樣保留。
辨字結果一份交給 Docling 當文字格，一份原樣留在 ``OcrJob.results``。

另交一份詞格給表格模型配格子。偵測常把相鄰兩格的字框成一行，整行只能配進一格，格子框跟著撐大到鄰欄，呼叫端
照格子框分字就把兩欄併成一格。詞格在行內的欄距與框線處切開（`_table_words`）。空白的位置取自影像而非逐字框：
CTC 對位把兩字之間的空白分給左右兩字，逐字框看不出欄距。

- ``OcrOptions.mode`` 不能設 ``FULL_PAGE``：該模式下 Docling 整份文件都不取 PDF 文字格（docling#4058），文字層頁
  的內容幾乎全丟。所以用預設值，由本外掛逐頁決定，辨字頁先清掉 PDF 文字格。
- 任務掛在 ``OcrOptions._job``：OCR 模型在另一條執行緒跑，``ContextVar`` 傳不過去。不持有全域引擎。
- 需要 ``docling`` extra；沒裝 Docling 也能 import，外掛類別第一次取用才定義。
"""

import contextlib
import functools
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, NamedTuple

from rag_ocr_core.ingest.ocr import OcrEngine, OcrPage

OCR_SCALE = 3
"""渲染倍率（216 dpi），即 zoom 3。"""
OCR_KIND = "rag_ocr"
_COLUMN_GAP = 0.35
"""欄距下限：行內直向空白寬到行框高的這個倍數才可能是欄距。緊排表格的欄距約 0.4 起；英文詞距與拉開的中文字距
也到得了這個寬度，另看兩側的字（`_is_column_gap`）。"""
_MIN_BLANK = 0.2
"""窄於這個倍數的空白是字內的縫或緊排字距，不理會。"""
_ENUMERATOR = re.compile(r"[(（]?[0-9一二三四五六七八九十]{1,3}[.．、)）]")
"""行首編號（「9.」「一、」「（1）」）。它後面的定位空白不是欄距，切開後編號常落在表格格線外而整個遺失。"""
_RULE_COVER = 0.9
_RULE_MARGIN = 0.25
"""框線判定：行框上下各多看行框高的 `_RULE_MARGIN` 倍，整段直行有墨的比例達 `_RULE_COVER` 才算。只在行框裡通到底的是
字的直筆（十、中、阝）。"""
_BLANK_COVER = 0.02


@dataclass
class OcrJob:
    """一次 convert 的辨字指示與結果。"""

    engine: OcrEngine
    ocr_pages: frozenset[int] | None = None
    """要辨字的頁（1 起算）；None 是每一頁都辨。"""
    results: dict[int, tuple[OcrPage, tuple[float, float]]] = field(default_factory=dict)
    """頁碼 → (辨字結果, 影像每 pt 幾個像素 (x, y))。"""


def _wants_ocr(job: OcrJob, page_no: int) -> bool:
    """*page_no* 是 Docling 的 ``Page.page_no``，1 起算。"""
    return job.ocr_pages is None or page_no in job.ocr_pages


@contextlib.contextmanager
def ocr_job(options: Any, job: OcrJob) -> Iterator[OcrJob]:
    """在這段期間把 *job* 掛到 ``OcrOptions`` 上，不可巢狀。

    *options* 要取 converter 實際持有的那一個：
    ``converter.format_to_options[InputFormat.PDF].pipeline_options.ocr_options``。
    """
    if getattr(options, "_job", None) is not None:
        raise RuntimeError("nested ocr_job")
    options._job = job  # noqa: SLF001
    try:
        yield job
    finally:
        options._job = None  # noqa: SLF001


type _Quad = Sequence[Sequence[float]]


def _text_cells(pieces: Iterable[tuple[str, float, _Quad]], scale: tuple[float, float]) -> list[Any]:
    """（文字, 信心, 影像像素四點框）→ Docling ``TextCell``，座標換成 pt。"""
    from docling_core.types.doc.base import BoundingBox, CoordOrigin
    from docling_core.types.doc.page import BoundingRectangle, TextCell

    cells = []
    for index, (text, score, quad) in enumerate(pieces):
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        box = BoundingBox.from_tuple(
            coord=(min(xs) / scale[0], min(ys) / scale[1], max(xs) / scale[0], max(ys) / scale[1]),
            origin=CoordOrigin.TOPLEFT,
        )
        cells.append(
            TextCell(
                index=index,
                text=text,
                orig=text,
                confidence=score,
                from_ocr=True,
                rect=BoundingRectangle.from_bounding_box(box),
            )
        )
    return cells


class _Blank(NamedTuple):
    """行內的一道直向空白。"""

    at: float
    """中點沿行方向的位置，行長比例。"""
    width: float
    """寬度，行框高的倍數。"""
    ruled: bool


def _blanks(gray: Any, quad: _Quad) -> list[_Blank]:
    """行框 *quad* 內部的直向空白（寬到 `_MIN_BLANK` 或含框線），由左到右。直排與單字的框回空清單。"""
    import numpy

    top_left, top_right, bottom_right, bottom_left = numpy.asarray(quad, dtype=float)
    width = round(float(numpy.linalg.norm(top_right - top_left)))
    height = round(float(numpy.linalg.norm(bottom_left - top_left)))
    if height < 2 or width <= height:
        return []
    # 沿四點框取樣：傾斜的長行取外接矩形會帶進上下列的字，把空白填掉。
    margin = round(_RULE_MARGIN * height)
    u = ((numpy.arange(width) + 0.5) / width)[None, :, None]
    v = ((numpy.arange(-margin, height + margin) + 0.5) / height)[:, None, None]
    points = (1 - v) * (top_left + u * (top_right - top_left)) + v * (bottom_left + u * (bottom_right - bottom_left))
    xs = numpy.clip(points[..., 0].astype(int), 0, gray.shape[1] - 1)
    ys = numpy.clip(points[..., 1].astype(int), 0, gray.shape[0] - 1)
    crop = gray[ys, xs]
    inside = slice(margin, margin + height)
    dark, light = numpy.percentile(crop[inside], (2, 95))
    ink = crop < (dark + light) / 2
    if ink[inside].mean() > 0.5:  # 深底淺字
        ink = ~ink
    rule = ink.mean(axis=0) >= _RULE_COVER
    blank = rule | (ink[inside].mean(axis=0) <= _BLANK_COVER)
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate(([False], blank, [False]))))
    found = (
        _Blank((int(a) + int(b)) / 2 / width, (int(b) - int(a)) / height, bool(rule[a:b].any()))
        for a, b in zip(edges[::2], edges[1::2], strict=True)
        if a > 0 and b < width
    )
    return [gap for gap in found if gap.ruled or gap.width >= _MIN_BLANK]


def _same_cell(left: str, right: str) -> bool:
    """夠寬的空白兩側其實是同一格的排版：英文詞距，或中文拉開字距（「合　計」）。"""
    a, b = left[-1], right[0]
    if a.isascii() and b.isascii():
        return not (a.isdigit() or b.isdigit())
    return not a.isascii() and not b.isascii() and (len(left) == 1 or len(right) == 1)


def _is_column_gap(chars: list[str], between: list[_Blank | None], i: int) -> bool:
    """第 *i* 與 *i*+1 個字之間的空白是不是欄距。"""
    gap = between[i]
    if gap is None:
        return False
    if gap.ruled:
        return True
    if gap.width < _COLUMN_GAP or _ENUMERATOR.fullmatch("".join(chars[: i + 1])):
        return False
    # 兩側各取到下一道寬度相近的空白為止：不到一半寬的是這行平常的字距，不算把字串分開。
    breaks = [j for j, other in enumerate(between) if other and (other.ruled or other.width >= gap.width / 2)]
    start = max((j + 1 for j in breaks if j < i), default=0)
    stop = min((j + 1 for j in breaks if j > i), default=len(chars))
    return not _same_cell("".join(chars[start : i + 1]), "".join(chars[i + 1 : stop]))


def _split(
    words: Sequence[tuple[str, float, Any]], blanks: list[_Blank], quad: _Quad
) -> list[tuple[str, float, float]]:
    """一行的字依欄距分段：（文字, 起, 迄），起迄是沿行方向的行長比例。不必分段回空清單。

    段的範圍取自段內的字框、夾在兩側的切點之間，所以一定蓋住每個字框的中心：呼叫端照中心分字，蓋不到就掉字。
    """
    (x0, y0), (x1, y1) = quad[0], quad[1]
    dx, dy = x1 - x0, y1 - y0
    spans = []  # （字, 左, 右, 中）
    for char, _score, box in words:
        if char.strip():
            at = [((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy) for x, y in box]
            spans.append((char, min(at), max(at), sum(at) / len(at)))

    chars = [span[0] for span in spans]
    between = [  # 相鄰兩字之間最像欄距的那道空白
        max((g for g in blanks if left[3] <= g.at < right[3]), key=lambda g: (g.ruled, g.width), default=None)
        for left, right in pairwise(spans)
    ]
    cuts = [(i, gap.at) for i, gap in enumerate(between) if gap and _is_column_gap(chars, between, i)]
    if not cuts:
        return []
    ends = [0, *(i + 1 for i, _at in cuts), len(spans)]
    bounds = [0.0, *(at for _i, at in cuts), 1.0]
    return [
        (
            "".join(chars[i:j]),
            max(low, min(span[1] for span in spans[i:j])),
            min(high, max(span[2] for span in spans[i:j])),
        )
        for (i, j), (low, high) in zip(pairwise(ends), pairwise(bounds), strict=True)
    ]


def _table_words(result: OcrPage, gray: Any) -> Iterator[tuple[str, float, _Quad]]:
    """表格模型配格子用的詞：一行一詞，行內有欄距或框線的在那裡分開。"""
    for text, score, words, quad in zip(
        result.texts, result.scores, result.word_results, result.line_boxes, strict=True
    ):
        blanks = _blanks(gray, quad) if words else []
        parts = _split(words, blanks, quad) if blanks else []
        if not parts:
            yield text, score, quad
            continue
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
        for part, a, b in parts:
            yield (
                part,
                score,
                (
                    (x0 + a * (x1 - x0), y0 + a * (y1 - y0)),
                    (x0 + b * (x1 - x0), y0 + b * (y1 - y0)),
                    (x3 + b * (x2 - x3), y3 + b * (y2 - y3)),
                    (x3 + a * (x2 - x3), y3 + a * (y2 - y3)),
                ),
            )


def _drop_text_layer(page: Any) -> None:
    """清掉 Docling 取到的 PDF 文字格；辨字頁的文字層不能用。"""
    parsed = page.parsed_page
    if parsed is None:
        return
    parsed.textline_cells = []
    parsed.word_cells = []
    parsed.char_cells = []
    parsed.has_lines = parsed.has_words = parsed.has_chars = False


@functools.cache
def _plugin_classes() -> tuple[type, type]:
    """（OcrOptions 子類別, BaseOcrModel 子類別）。"""
    from typing import ClassVar

    import numpy
    from docling.datamodel.pipeline_options import OcrOptions
    from docling.models.base_ocr_model import BaseOcrModel
    from docling.utils.ocr_language import OcrLanguageSupport
    from docling.utils.profiling import TimeRecorder
    from pydantic import Field, PrivateAttr

    class RagOcrOptions(OcrOptions):
        kind: ClassVar[str] = OCR_KIND
        canonicalize_lang: ClassVar[bool] = False
        lang: list[str] = Field(default_factory=list)
        # mode 保持預設：FULL_PAGE 會讓 Docling 整份文件都不取 PDF 文字格（見模組說明）
        scale: float = OCR_SCALE
        _job: Any = PrivateAttr(default=None)

    class RagOcrModel(BaseOcrModel):
        multiple_languages: ClassVar[bool] = False

        def supported_ocr_languages(self) -> OcrLanguageSupport:
            return OcrLanguageSupport(bcp47=["zh-Hant"], native=[])

        def __call__(self, conv_res: Any, page_batch: Any) -> Any:
            job: OcrJob | None = getattr(self.options, "_job", None)
            for page in page_batch:
                page_no = page.page_no
                backend = page._backend  # noqa: SLF001 - Docling 沒有公開的取頁介面
                if not (self.enabled and job and _wants_ocr(job, page_no) and backend and backend.is_valid()):
                    yield page
                    continue
                with TimeRecorder(conv_res, "ocr"):
                    image = backend.get_page_image(scale=self.options.scale)
                    rgb = numpy.asarray(image.convert("RGB"))
                    result = job.engine.recognize(rgb[:, :, ::-1].copy())
                    size = page.size
                    scale = (
                        (result.image_size[0] / size.width, result.image_size[1] / size.height)
                        if size
                        else (self.options.scale, self.options.scale)
                    )
                    job.results[page_no] = (result, scale)
                    _drop_text_layer(page)
                    lines = zip(result.texts, result.scores, result.line_boxes, strict=True)
                    self.post_process_cells(_text_cells(lines, scale), page, conv_res)
                    # 表格模型有詞格時用詞格取代所在的行格（Docling 的行為）；版面與閱讀順序仍看行格。
                    page.parsed_page.word_cells = _text_cells(_table_words(result, rgb.mean(axis=2)), scale)
                    page.parsed_page.has_words = bool(page.parsed_page.word_cells)
                yield page

        @classmethod
        def get_options_type(cls) -> type[OcrOptions]:
            return RagOcrOptions

    return RagOcrOptions, RagOcrModel


def ocr_options() -> Any:
    """本外掛的 ``OcrOptions`` 實例。"""
    return _plugin_classes()[0]()


def ocr_engines() -> dict[str, list[type]]:
    """``[project.entry-points.docling]`` 的進入點。"""
    return {"ocr_engines": [_plugin_classes()[1]]}
