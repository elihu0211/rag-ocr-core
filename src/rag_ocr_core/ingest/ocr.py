"""整頁辨字：引擎契約、RapidOCR 實作與工廠。

- `OcrEngine`、`OcrPage` 不依賴 ``rapidocr``，消費端與測試不裝推論套件也能注入替身。
- `RapidOcrEngine` 用 ONNX Runtime 跑 PP-OCR 偵測與辨識，第一次辨字才載入模型，載入失敗直接拋錯、不降級。
- 限定解碼（排除特定字）由消費端依語系給字表，本模組不內建任何字表。
"""

import contextlib
import math
import os
import shutil
import tempfile
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, get_args, runtime_checkable

from rag_ocr_core.pdf.glyph_text import OcrWord

type DetModel = Literal["ppocrv5_mobile", "ppocrv6_small"]

# 偵測模型 → rapidocr 的 (OCRVersion, ModelType) 成員名稱。
_DET_MODELS = {"ppocrv5_mobile": ("PPOCRV5", "MOBILE"), "ppocrv6_small": ("PPOCRV6", "SMALL")}
#: 辨識模型的檔名；隨 rapidocr 的 wheel 附帶。
_REC_MODEL = "PP-OCRv6_rec_small.onnx"


@dataclass(frozen=True, slots=True)
class OcrPage:
    """一張影像的辨字結果，四個行級序列逐行對齊；座標是影像像素、左上原點。"""

    image_size: tuple[int, int]
    """(寬, 高) 像素。"""
    texts: tuple[str, ...]
    scores: tuple[float, ...]
    word_results: tuple[tuple[OcrWord, ...], ...]
    line_boxes: tuple[tuple[tuple[float, float], ...], ...]
    """每行的四點框。"""


@runtime_checkable
class OcrEngine(Protocol):
    """輸入 BGR 影像陣列，回傳逐行與逐字的結果。"""

    def recognize(self, image_bgr: Any) -> OcrPage: ...


def load_banned_chars(*paths: Path) -> str:
    """從文字檔讀禁字清單，略過空行與 ``#`` 註解行。"""
    chunks: list[str] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                chunks.append(stripped)
    return "".join(chunks)


def banned_indices(char_to_index: dict[str, int], chars: str) -> list[int]:
    """*chars* 在辨識字表裡的索引（排序）。非空卻一個都不在字表裡時拋錯，通常是字表給錯。"""
    if not chars:
        return []
    indices = sorted({char_to_index[c] for c in chars if c in char_to_index})
    if not indices:
        raise RuntimeError("no banned characters found in the recognition dictionary")
    return indices


def has_han(text: str) -> bool:
    """含 CJK 統一表意文字或相容表意文字。"""
    return any("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff" for ch in text)


def keep_line(text: str, score: float, *, non_han_min_score: float = 0.6) -> bool:
    """這一行要不要留。

    含漢字的行不設門檻，低分但辨對的字才不會被清掉；不含漢字的低分行多半是裝訂線或空白框認出的英數雜訊。
    """
    return bool(text) and (has_han(text) or score >= non_han_min_score)


def onnx_threads() -> int:
    """ONNX Runtime 執行緒數：不超過 cgroup 的 CPU 配額，避免超額排程。"""
    cores = os.cpu_count() or 1
    with contextlib.suppress(OSError, ValueError):
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if quota != "max":
            cores = min(cores, math.ceil(int(quota) / int(period)))
    return max(cores, 1)


def reading_order(boxes: Sequence[Sequence[Sequence[float]]]) -> list[int]:
    """行框的閱讀順序（索引）：只對調相鄰、同一列、水平重疊而左右排反的兩框。

    RapidOCR 依框頂排序，同一列兩框的框頂差得多時左右會反（寬字距標題常見）。不整頁按列重排，那會打散多欄表格。
    """

    def extent(box: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        return min(xs), max(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys)

    order = list(range(len(boxes)))
    for i in range(len(order) - 1):
        left, _, middle, height = extent(boxes[order[i]])
        next_left, next_right, next_middle, next_height = extent(boxes[order[i + 1]])
        if abs(middle - next_middle) <= min(height, next_height) / 2 and next_left < left < next_right:
            order[i], order[i + 1] = order[i + 1], order[i]
    return order


def _write_restricted_model(source: Path, target: Path, banned: str) -> None:
    """把辨識模型 *source* 裡 *banned* 各字的輸出機率歸零，寫成 *target*。

    遮罩做在模型的計算圖裡、不掛在 RapidOCR 的解碼器上：只依賴 ONNX 格式與它公開的 ``Rec.model_path``，
    它改推論或解碼的實作都不受影響。
    """
    import numpy
    import onnx

    model = onnx.load(source)
    characters = next(prop.value for prop in model.metadata_props if prop.key == "character").splitlines()
    # CTC 輸出的類別順序（PaddleOCR 慣例）：blank、模型自帶的字表、空白。
    classes = ["blank", *characters, " "]
    mask = numpy.ones(len(classes), dtype=numpy.float32)
    mask[banned_indices({char: index for index, char in enumerate(classes)}, banned)] = 0.0

    graph = model.graph
    output = graph.output[0].name
    unmasked = f"{output}_unmasked"
    for node in graph.node:
        node.output[:] = [unmasked if name == output else name for name in node.output]
    graph.initializer.append(onnx.numpy_helper.from_array(mask, "charset_mask"))
    graph.node.append(onnx.helper.make_node("Mul", [unmasked, "charset_mask"], [output]))
    onnx.save(model, target)


@dataclass(frozen=True, slots=True)
class RapidOcrConfig:
    """`RapidOcrEngine` 的參數，預設值給整頁辨字。辨識固定用 PP-OCRv6 small。"""

    threads: int | None = None
    banned_chars: str = ""
    """限定解碼要排除的字元集合；空字串表示不限制。"""
    max_side_len: int = 2000
    """影像長邊上限，超過就整張縮小。放寬到整頁不縮小，正確率幾乎不變、反而較慢，所以沿用 RapidOCR 預設。"""
    rec_min_width: int = 320
    rec_batch_num: int = 6
    non_han_min_score: float = 0.6
    use_cls: bool = False
    det_model: DetModel = "ppocrv6_small"
    """整頁用 v6 small 的正確率略高；裁下的單格相反（高信心的錯值較多），見 `form.cell_engine`。"""
    det_box_thresh: float = 0.3
    """偵測框信心門檻。比 RapidOCR 預設的 0.5 低，才框得到孤立的數字與表格佔位符號，雜訊增加很少。"""
    unclip_ratio: float = 1.6
    """偵測框外擴倍率。沿用 RapidOCR 預設；放大才可能框到更小的字，也更容易併進鄰格。"""

    def __post_init__(self) -> None:
        if self.det_model not in _DET_MODELS:
            known = ", ".join(get_args(DetModel.__value__))
            raise ValueError(f"unknown det_model {self.det_model!r}; expected one of: {known}")


class RapidOcrEngine:
    """RapidOCR 整頁辨字。模型載入有鎖；`recognize` 共用 ONNX session，不可並行呼叫。"""

    def __init__(self, config: RapidOcrConfig | None = None) -> None:
        self._config = config or RapidOcrConfig()
        self._engine: Any = None
        self._lock = threading.Lock()

    @property
    def config(self) -> RapidOcrConfig:
        return self._config

    def _load(self) -> Any:
        with self._lock:
            if self._engine is None:
                import rapidocr
                from rapidocr import ModelType, OCRVersion, RapidOCR

                cfg = self._config
                det_version, det_size = _DET_MODELS[cfg.det_model]
                params: dict[str, Any] = {
                    "Det.ocr_version": getattr(OCRVersion, det_version),
                    "Det.model_type": getattr(ModelType, det_size),
                    "Det.box_thresh": cfg.det_box_thresh,
                    "Det.unclip_ratio": cfg.unclip_ratio,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.model_type": ModelType.SMALL,
                    "Global.use_cls": cfg.use_cls,
                    "Global.max_side_len": cfg.max_side_len,
                    "Rec.rec_img_shape": [3, 48, cfg.rec_min_width],
                    "Rec.rec_batch_num": cfg.rec_batch_num,
                    "EngineConfig.onnxruntime.intra_op_num_threads": cfg.threads or onnx_threads(),
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                }
                if cfg.banned_chars:
                    # RapidOCR 到第一次辨字才讀模型，所以副本要留到引擎回收為止。
                    directory = tempfile.mkdtemp(prefix="rag-ocr-")
                    weakref.finalize(self, shutil.rmtree, directory, ignore_errors=True)
                    restricted = Path(directory) / _REC_MODEL
                    bundled = Path(rapidocr.__file__).parent / "models" / _REC_MODEL
                    _write_restricted_model(bundled, restricted, cfg.banned_chars)
                    params["Rec.model_path"] = str(restricted)
                engine = RapidOCR(params=params)
                self._engine = engine
            return self._engine

    def recognize(self, image_bgr: Any) -> OcrPage:
        engine = self._load()
        height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
        out = engine(image_bgr, return_word_box=True, return_single_char_box=True, text_score=0.0)
        texts: list[str] = []
        scores: list[float] = []
        words: list[tuple[OcrWord, ...]] = []
        boxes: list[tuple[tuple[float, float], ...]] = []
        min_score = self._config.non_han_min_score
        for index, text in enumerate(out.txts or ()):
            score = float(out.scores[index])
            if not keep_line(text, score, non_han_min_score=min_score):
                continue
            texts.append(text)
            scores.append(score)
            words.append(tuple((str(w[0]), float(w[1]), w[2]) for w in out.word_results[index]))
            boxes.append(tuple((float(p[0]), float(p[1])) for p in out.boxes[index]))
        order = reading_order(boxes)
        return OcrPage(
            (width, height),
            tuple(texts[i] for i in order),
            tuple(scores[i] for i in order),
            tuple(words[i] for i in order),
            tuple(boxes[i] for i in order),
        )


def create_ocr_engine(kind: str = "rapidocr", **kwargs: Any) -> OcrEngine:
    """建立內建的本機引擎。*kind* 只有 ``rapidocr``，其他名稱拋 ``ValueError``。

    別的實作不經這裡：直接建構，符合 `OcrEngine` 即可。
    """
    if kind.strip().lower() != "rapidocr":
        raise ValueError(f"unknown ocr engine kind {kind!r}; the only built-in kind is 'rapidocr'")
    return RapidOcrEngine(**kwargs)
