"""通用 OCR 契約、行過濾與工廠測試（全合成測資，rapidocr 用替身；跑真模型的在 `test_ocr_model.py`）。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from rag_ocr_core.ingest import ocr
from rag_ocr_core.ingest.ocr import (
    OcrEngine,
    OcrPage,
    RapidOcrConfig,
    RapidOcrEngine,
    banned_indices,
    create_ocr_engine,
    has_han,
    keep_line,
    load_banned_chars,
)


def test_load_banned_chars_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    f1 = tmp_path / "a.txt"
    f1.write_text("# comment\n\n甲乙\n  丙  \n", encoding="utf-8")
    f2 = tmp_path / "b.txt"
    f2.write_text("# another\n丁\n", encoding="utf-8")
    assert load_banned_chars(f1, f2) == "甲乙丙丁"


def test_banned_indices_maps_matching_chars_only() -> None:
    assert banned_indices({"甲": 3, "乙": 4, "丙": 7, "a": 1}, "甲丙戊") == [3, 7]
    assert banned_indices({"a": 1}, "") == []


def test_banned_indices_raises_when_nonempty_chars_match_nothing() -> None:
    with pytest.raises(RuntimeError, match="no banned characters"):
        banned_indices({"a": 1, "b": 2}, "甲乙")


def test_has_han_and_keep_line_filter_low_score_non_han_only() -> None:
    assert has_han("測試")
    assert not has_han("ABC-123")
    assert not keep_line("OMG", 0.55)
    assert keep_line("ISO 14001", 0.95)
    assert keep_line("測試", 0.12)
    assert not keep_line("", 0.99)
    assert keep_line("OMG", 0.55, non_han_min_score=0.5)


def test_create_ocr_engine_returns_rapidocr_by_default() -> None:
    cfg = RapidOcrConfig(threads=2, banned_chars="甲")
    engine = create_ocr_engine(config=cfg)
    assert isinstance(engine, RapidOcrEngine)
    assert isinstance(engine, OcrEngine)
    assert engine.config == cfg


def test_create_ocr_engine_rejects_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown ocr engine kind 'vlm'"):
        create_ocr_engine("vlm")


def test_ocr_module_respects_layer_boundary_and_lazy_import() -> None:
    """ingest.ocr 不得 import rag，且頂層不得 import 任何 extra 才有的套件。"""
    tree = ast.parse(Path(ocr.__file__).read_text(encoding="utf-8"))
    top_imports: list[str] = []
    all_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.append(node.module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            all_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            all_imports.append(node.module)

    assert not any(m.startswith("rag_ocr_core.rag") for m in all_imports)
    assert not any(m.startswith(("rapidocr", "docling", "onnx", "numpy")) for m in top_imports)


class _FakeRapidOcrModule:
    """假的 rapidocr 模組：只記下建構參數，不載入任何推論套件。"""

    class ModelType:
        MOBILE = "mobile"
        SMALL = "small"

    class OCRVersion:
        PPOCRV5 = "v5"
        PPOCRV6 = "v6"

    def __init__(self) -> None:
        self.instances: list[Any] = []
        module = self

        class RapidOCR:
            def __init__(self, params: dict[str, Any]) -> None:
                self.params = params
                module.instances.append(self)

        self.RapidOCR = RapidOCR
        self.__file__ = "/fake/rapidocr/__init__.py"


@pytest.mark.parametrize("banned", ["", "甲"])
def test_rapidocr_settings_go_through_native_params(monkeypatch: pytest.MonkeyPatch, banned: str) -> None:
    """輸入形狀、批次、長邊上限與限定解碼都只走 RapidOCR 公開的 params。"""
    import sys

    fake = _FakeRapidOcrModule()
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    masked: list[tuple[Path, str]] = []
    monkeypatch.setattr(ocr, "_write_restricted_model", lambda source, _target, chars: masked.append((source, chars)))
    engine = RapidOcrEngine(
        RapidOcrConfig(threads=1, banned_chars=banned, max_side_len=3000, rec_min_width=256, rec_batch_num=4)
    )
    engine._load()
    (inner,) = fake.instances
    assert inner.params["Global.max_side_len"] == 3000
    assert inner.params["Rec.rec_img_shape"] == [3, 48, 256]
    assert inner.params["Rec.rec_batch_num"] == 4
    if banned:
        assert masked == [(Path("/fake/rapidocr/models/PP-OCRv6_rec_small.onnx"), banned)]
        assert inner.params["Rec.model_path"].endswith("PP-OCRv6_rec_small.onnx")
    else:
        assert masked == []
        assert "Rec.model_path" not in inner.params


@pytest.mark.parametrize(
    ("det_model", "expected"),
    [(None, ("v6", "small")), ("ppocrv5_mobile", ("v5", "mobile")), ("ppocrv6_small", ("v6", "small"))],
)
def test_det_model_selects_the_detector_only(
    monkeypatch: pytest.MonkeyPatch, det_model: str | None, expected: tuple[str, str]
) -> None:
    import sys

    fake = _FakeRapidOcrModule()
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    config = RapidOcrConfig(threads=1) if det_model is None else RapidOcrConfig(threads=1, det_model=det_model)
    RapidOcrEngine(config)._load()
    (inner,) = fake.instances
    assert (inner.params["Det.ocr_version"], inner.params["Det.model_type"]) == expected
    assert (inner.params["Rec.ocr_version"], inner.params["Rec.model_type"]) == ("v6", "small")


def test_unknown_det_model_is_rejected_before_loading() -> None:
    with pytest.raises(ValueError, match="unknown det_model"):
        RapidOcrConfig(det_model="ppocrv9")


def _line(left: float, top: float, right: float, bottom: float) -> list[list[float]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


class _Image:
    shape = (1000, 1000, 3)


def _recognize(*lines: tuple[str, list[list[float]]]) -> OcrPage:
    """用替身引擎回傳指定順序的行；分數用位置區分，核對各序列有沒有一起換位。"""
    from types import SimpleNamespace

    out = SimpleNamespace(
        txts=[text for text, _ in lines],
        scores=[0.9 + i / 100 for i in range(len(lines))],
        word_results=[((text, 0.9, box),) for text, box in lines],
        boxes=[box for _, box in lines],
    )
    engine = RapidOcrEngine()
    engine._engine = lambda *_args, **_kwargs: out
    return engine.recognize(_Image())


def test_overlapping_boxes_on_one_row_are_read_left_to_right() -> None:
    page = _recognize(("乙", _line(35, 0, 170, 70)), ("甲", _line(20, 22, 52, 60)), ("丙", _line(0, 200, 90, 240)))

    assert page.texts == ("甲", "乙", "丙")
    assert page.scores == (0.91, 0.9, 0.92)
    assert [words[0][0] for words in page.word_results] == ["甲", "乙", "丙"]
    assert [box[0][0] for box in page.line_boxes] == [20, 35, 0]


@pytest.mark.parametrize(
    "second",
    [_line(0, 5, 90, 45), _line(0, 60, 150, 100)],
    ids=["同一列但不重疊", "重疊但在下一列"],
)
def test_other_lines_keep_the_detector_order(second: list[list[float]]) -> None:
    assert _recognize(("先", _line(100, 0, 200, 40)), ("後", second)).texts == ("先", "後")


@pytest.mark.parametrize(
    ("config", "expected"), [(RapidOcrConfig(threads=1), 0.3), (RapidOcrConfig(det_box_thresh=0.5), 0.5)]
)
def test_det_box_thresh_reaches_the_detector(
    monkeypatch: pytest.MonkeyPatch, config: RapidOcrConfig, expected: float
) -> None:
    import sys

    fake = _FakeRapidOcrModule()
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    RapidOcrEngine(config)._load()
    (inner,) = fake.instances
    assert inner.params["Det.box_thresh"] == expected


@pytest.mark.parametrize(
    ("config", "expected"), [(RapidOcrConfig(threads=1), 1.6), (RapidOcrConfig(unclip_ratio=2.0), 2.0)]
)
def test_unclip_ratio_reaches_the_detector(
    monkeypatch: pytest.MonkeyPatch, config: RapidOcrConfig, expected: float
) -> None:
    import sys

    fake = _FakeRapidOcrModule()
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    RapidOcrEngine(config)._load()
    (inner,) = fake.instances
    assert inner.params["Det.unclip_ratio"] == expected
