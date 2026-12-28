"""純 CPU ONNX 版面與表格結構管線測試（全合成測資與替身模型，不連網下載權重）。"""

from __future__ import annotations

import ast
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pytest
from numpy.exceptions import AxisError

from rag_ocr_core.ingest import onnx_layout
from rag_ocr_core.ingest.layout import LayoutRegion, LayoutTable
from rag_ocr_core.ingest.ocr import OcrPage
from rag_ocr_core.ingest.onnx_layout import (
    OnnxLayoutConfig,
    OnnxLayoutEngine,
    OnnxLayoutModel,
    OnnxTableModel,
    _xy_cut_order,
    parse_page_range,
)


def _fake_layout_module(boxes: list[list[float]], class_names: list[str]) -> SimpleNamespace:
    captured: list[Any] = []

    class _ModelType:
        def __init__(self, value: str) -> None:
            self.value = value

    class _EngineType:
        ONNXRUNTIME = "onnxruntime"

    class _RapidLayoutInput:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _RapidLayout:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg
            captured.append(self)

        def __call__(self, image_bgr: Any) -> Any:
            return SimpleNamespace(boxes=boxes, class_names=class_names)

    typings = SimpleNamespace(EngineType=_EngineType, ModelType=_ModelType, RapidLayoutInput=_RapidLayoutInput)
    return SimpleNamespace(RapidLayout=_RapidLayout, utils=SimpleNamespace(typings=typings), _captured=captured)


def _fake_table_module(
    tags: list[str],
    cell_bboxes: np.ndarray,
    logic_points: np.ndarray,
    *,
    raise_axis_error: bool = False,
) -> SimpleNamespace:
    captured: list[Any] = []

    class _ModelType:
        def __init__(self, value: str) -> None:
            self.value = value

    class _EngineType:
        ONNXRUNTIME = "onnxruntime"

    class _RapidTableInput:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _Matcher:
        def decode_logic_points(self, pred_structures: Any) -> list[np.ndarray]:
            return [logic_points]

    class _RapidTable:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg
            self.crops: list[np.ndarray] = []
            self.table_matcher = _Matcher()
            captured.append(self)

        def table_structure(self, imgs: list[np.ndarray]) -> tuple[list[tuple[list[str], float]], list[np.ndarray]]:
            self.crops.extend(imgs)
            if raise_axis_error:
                raise AxisError(1, 1, "empty bbox")
            return [(tags, 0.99)], [cell_bboxes]

    typings = SimpleNamespace(EngineType=_EngineType, ModelType=_ModelType, RapidTableInput=_RapidTableInput)
    return SimpleNamespace(
        RapidTable=_RapidTable,
        RapidTableInput=_RapidTableInput,
        utils=SimpleNamespace(typings=typings),
        _captured=captured,
    )


def _install_fakes(monkeypatch: pytest.MonkeyPatch, layout_mod: SimpleNamespace, table_mod: SimpleNamespace) -> None:
    monkeypatch.setitem(sys.modules, "rapid_layout", layout_mod)
    monkeypatch.setitem(sys.modules, "rapid_layout.utils", layout_mod.utils)
    monkeypatch.setitem(sys.modules, "rapid_layout.utils.typings", layout_mod.utils.typings)
    monkeypatch.setitem(sys.modules, "rapid_table", table_mod)
    monkeypatch.setitem(sys.modules, "rapid_table.utils", table_mod.utils)
    monkeypatch.setitem(sys.modules, "rapid_table.utils.typings", table_mod.utils.typings)


def test_onnx_layout_respects_layer_boundary_and_lazy_import() -> None:
    """ingest.onnx_layout 不得 import rag，且頂層不得載入 extra 才有的推論與 PDF 套件。"""
    tree = ast.parse(Path(onnx_layout.__file__).read_text(encoding="utf-8"))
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
    assert not any(
        m.startswith(("rapid_layout", "rapid_table", "onnx", "numpy", "cv2", "pypdfium2", "docling"))
        for m in top_imports
    )
    assert not any(m.startswith(("rag_ocr_core.pdf.glyphs", "rag_ocr_core.pdf.text_layer")) for m in top_imports)


def test_config_rejects_unsupported_models_and_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="OnnxLayoutModel"):
        OnnxLayoutConfig(layout_model="doclayout_docstructbench")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="OnnxTableModel"):
        OnnxLayoutConfig(table_model="unitable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conf_thresh"):
        OnnxLayoutConfig(conf_thresh=0.0)
    with pytest.raises(ValueError, match="iou_thresh"):
        OnnxLayoutConfig(iou_thresh=1.5)
    with pytest.raises(ValueError, match="threads"):
        OnnxLayoutConfig(threads=0)
    with pytest.raises(ValueError, match="render_scale"):
        OnnxLayoutConfig(render_scale=0.0)
    with pytest.raises(ValueError, match="table_padding"):
        OnnxLayoutConfig(table_padding=-1)


def test_engine_passes_cpu_onnx_options_and_caches_loaded_models(monkeypatch: pytest.MonkeyPatch) -> None:
    layout_mod = _fake_layout_module([], [])
    table_mod = _fake_table_module([], np.zeros((0, 8)), np.zeros((0, 4), dtype=int))
    _install_fakes(monkeypatch, layout_mod, table_mod)

    cfg = OnnxLayoutConfig(
        layout_model=OnnxLayoutModel.PP_DOC_LAYOUTV2,
        table_model=OnnxTableModel.PPSTRUCTURE_ZH,
        layout_model_path=Path("/models/layout.onnx"),
        table_model_path=Path("/models/table.onnx"),
        conf_thresh=0.35,
        iou_thresh=0.45,
        threads=1,
    )
    engine = OnnxLayoutEngine(cfg)
    assert engine.config == cfg

    img = np.full((200, 100, 3), 255, dtype=np.uint8)
    engine.analyze_image(img)
    engine.analyze_image(img)

    assert len(layout_mod._captured) == 1
    assert len(table_mod._captured) == 1
    l_kwargs = layout_mod._captured[0].cfg.kwargs
    t_kwargs = table_mod._captured[0].cfg.kwargs
    assert l_kwargs["model_type"].value == "pp_doc_layoutv2"
    assert l_kwargs["model_dir_or_path"] == "/models/layout.onnx"
    assert l_kwargs["engine_type"] == "onnxruntime"
    assert l_kwargs["engine_cfg"] == {"intra_op_num_threads": 1, "inter_op_num_threads": 1}
    assert (l_kwargs["conf_thresh"], l_kwargs["iou_thresh"]) == (0.35, 0.45)
    assert t_kwargs["model_type"].value == "ppstructure_zh"
    assert t_kwargs["model_dir_or_path"] == "/models/table.onnx"
    assert t_kwargs["use_ocr"] is False
    assert t_kwargs["engine_cfg"] == {"intra_op_num_threads": 1, "inter_op_num_threads": 1}


def test_label_normalization_and_furniture_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    boxes = [
        [20, 10, 80, 20],
        [20, 30, 80, 40],
        [20, 50, 80, 60],
        [20, 70, 80, 80],
        [20, 90, 80, 100],
        [20, 110, 80, 120],
        [20, 130, 80, 140],
        [20, 150, 80, 160],
        [20, 170, 80, 180],
        [20, 380, 80, 396],
    ]
    labels = [
        "number",
        "header_image",
        "doc_title",
        "paragraph_title",
        "seal",
        "display_formula",
        "algorithm",
        "content",
        "custom_tag",
        "number",
    ]
    layout_mod = _fake_layout_module(boxes, labels)
    table_mod = _fake_table_module([], np.zeros((0, 8)), np.zeros((0, 4), dtype=int))
    _install_fakes(monkeypatch, layout_mod, table_mod)

    engine = OnnxLayoutEngine()
    page = engine.analyze_image(np.full((400, 200, 3), 255, dtype=np.uint8), page_size=(100.0, 200.0))

    assert [(r.label, r.furniture) for r in page.items if isinstance(r, LayoutRegion)] == [
        ("page_header", True),
        ("page_header", True),
        ("title", False),
        ("section_header", False),
        ("picture", False),
        ("formula", False),
        ("code", False),
        ("document_index", False),
        ("custom_tag", False),
        ("page_footer", True),
    ]
    assert page.items[0].bbox == (10.0, 5.0, 40.0, 10.0)


def test_xy_cut_sorts_two_column_page_for_unordered_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # 右欄比左欄早出現、頁底比頂欄早出現：CDLA 沒有內建讀序，應排成 頂欄→左欄上→左欄下→右欄→頁尾
    boxes = [
        [20, 360, 180, 390],  # 4: footer
        [110, 120, 190, 220],  # 3: right col（縱向跨越左欄兩塊的間隙）
        [10, 180, 90, 260],  # 2: left col bottom
        [10, 80, 90, 150],  # 1: left col top
        [10, 10, 190, 50],  # 0: banner
    ]
    labels = ["footer", "text", "text", "text", "title"]
    layout_mod = _fake_layout_module(boxes, labels)
    table_mod = _fake_table_module([], np.zeros((0, 8)), np.zeros((0, 4), dtype=int))
    _install_fakes(monkeypatch, layout_mod, table_mod)

    engine = OnnxLayoutEngine(OnnxLayoutConfig(layout_model=OnnxLayoutModel.PP_LAYOUT_CDLA))
    page = engine.analyze_image(np.full((400, 200, 3), 255, dtype=np.uint8), page_size=(200.0, 400.0))

    assert [r.bbox for r in page.items] == [
        (10.0, 10.0, 190.0, 50.0),
        (10.0, 80.0, 90.0, 150.0),
        (10.0, 180.0, 90.0, 260.0),
        (110.0, 120.0, 190.0, 220.0),
        (20.0, 360.0, 180.0, 390.0),
    ]
    assert _xy_cut_order([]) == []


def test_table_structure_decodes_headers_spans_coords_and_captions(monkeypatch: pytest.MonkeyPatch) -> None:
    # 影像 400x400 px，頁面 200x200 pt（scale = 2.0）
    # 表名在表格上方 (40, 20, 200, 40 px) -> (20, 10, 100, 20 pt)
    # 表格在 (40, 50, 240, 170 px) -> (20, 25, 120, 85 pt)
    # 加上 padding=8 px -> 裁切區左上角為 (32, 42 px)
    # 表格註腳在表格下方 (40, 180, 200, 200 px) -> (20, 90, 100, 100 pt)
    # 圖片與其圖說在下方較遠處，不應誤配給表格
    boxes = [
        [40, 20, 200, 40],
        [40, 50, 240, 170],
        [40, 180, 200, 200],
        [40, 260, 240, 340],
        [40, 350, 200, 370],
    ]
    labels = ["figure_title", "table", "vision_footnote", "image", "figure_title"]
    tags = [
        "<html>",
        "<body>",
        "<table>",
        "<thead>",
        "<tr>",
        "<td",
        ' colspan="2"',
        ">",
        "</td>",
        "</tr>",
        "</thead>",
        "<tbody>",
        "<tr>",
        "<td></td>",
        "<td></td>",
        "</tr>",
        "</tbody>",
        "</table>",
        "</body>",
        "</html>",
    ]
    # 裁切區內的 8 點儲存格座標（相對於 crop_origin (32, 42)）
    cell_bboxes = np.array(
        [
            [8.0, 8.0, 208.0, 8.0, 208.0, 68.0, 8.0, 68.0],
            [8.0, 68.0, 108.0, 68.0, 108.0, 128.0, 8.0, 128.0],
            [108.0, 68.0, 208.0, 68.0, 208.0, 128.0, 108.0, 128.0],
        ],
        dtype=np.float32,
    )
    logic_points = np.array([[0, 0, 0, 1], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int32)
    layout_mod = _fake_layout_module(boxes, labels)
    table_mod = _fake_table_module(tags, cell_bboxes, logic_points)
    _install_fakes(monkeypatch, layout_mod, table_mod)

    ocr = OcrPage(
        image_size=(400, 400),
        texts=("表 1", "摘要", "圖 1"),
        scores=(0.9, 0.9, 0.9),
        word_results=(
            (
                ("表", 0.9, ((50, 24), (70, 24), (70, 36), (50, 36))),
                ("1", 0.9, ((90, 24), (110, 24), (110, 36), (90, 36))),
            ),
            (),
            (),
        ),
        line_boxes=(
            ((50, 24), (110, 24), (110, 36), (50, 36)),
            ((120, 24), (180, 24), (180, 36), (120, 36)),
            ((50, 354), (120, 354), (120, 366), (50, 366)),
        ),
    )

    engine = OnnxLayoutEngine(OnnxLayoutConfig(table_padding=8))
    page = engine.analyze_image(
        np.full((400, 400, 3), 255, dtype=np.uint8),
        page_no=2,
        page_size=(200.0, 200.0),
        ocr=ocr,
    )

    assert page.ocr_scale == (2.0, 2.0)
    assert len(table_mod._captured[0].crops) == 1
    assert table_mod._captured[0].crops[0].shape == (136, 216, 3)

    assert len(page.items) == 5
    table = page.items[0]
    assert isinstance(table, LayoutTable)
    assert (table.page_no, table.n_rows, table.n_cols, table.caption) == (2, 2, 2, "表 1 摘要")
    assert table.bbox == (20.0, 25.0, 120.0, 85.0)
    assert [(c.row, c.col, c.row_span, c.col_span, c.column_header, c.bbox) for c in table.cells] == [
        (0, 0, 1, 2, True, (20.0, 25.0, 120.0, 55.0)),
        (1, 0, 1, 1, False, (20.0, 55.0, 70.0, 85.0)),
        (1, 1, 1, 1, False, (70.0, 55.0, 120.0, 85.0)),
    ]

    cap_after = page.items[1]
    fn_after = page.items[2]
    assert isinstance(cap_after, LayoutRegion)
    assert (cap_after.label, cap_after.in_table) == ("caption", True)
    assert isinstance(fn_after, LayoutRegion)
    assert (fn_after.label, fn_after.in_table) == ("footnote", True)

    fig = page.items[3]
    fig_cap = page.items[4]
    assert isinstance(fig, LayoutRegion)
    assert (fig.label, fig.in_table) == ("picture", False)
    assert isinstance(fig_cap, LayoutRegion)
    assert (fig_cap.label, fig_cap.in_table) == ("caption", False)


def test_table_handles_empty_cells_mismatch_and_grayscale(monkeypatch: pytest.MonkeyPatch) -> None:
    layout_mod = _fake_layout_module([[10, 10, 90, 90]], ["table"])
    table_mod = _fake_table_module([], np.zeros((0, 8)), np.zeros((0, 4), dtype=int), raise_axis_error=True)
    _install_fakes(monkeypatch, layout_mod, table_mod)

    engine = OnnxLayoutEngine(OnnxLayoutConfig(table_padding=0))
    gray = np.full((100, 100), 255, dtype=np.uint8)
    page = engine.analyze_image(gray, page_size=(100.0, 100.0))
    assert page.items == (LayoutTable(1, (10.0, 10.0, 90.0, 90.0), 0, 0, (), ""),)

    # 測試 filter_blank_bbox 造成 cell_bboxes 比 logic_points 少時安全退回 bbox=None
    table_mod2 = _fake_table_module(
        ["<tr>", "<td></td>", "<td></td>", "</tr>"],
        np.array([[0.0, 0.0, 40.0, 40.0]], dtype=np.float32),
        np.array([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int32),
    )
    _install_fakes(monkeypatch, layout_mod, table_mod2)
    engine2 = OnnxLayoutEngine(OnnxLayoutConfig(table_padding=0))
    page2 = engine2.analyze_image(np.full((100, 100, 3), 255, dtype=np.uint8), page_size=(100.0, 100.0))
    t2 = page2.items[0]
    assert isinstance(t2, LayoutTable)
    assert [c.bbox for c in t2.cells] == [None, None]

    # 測試 4 點儲存格座標（PP-Structure）與無效框（寬度為 0 退回 None）
    table_mod3 = _fake_table_module(
        ["<tr>", "<td></td>", "<td></td>", "</tr>"],
        np.array([[0.0, 0.0, 40.0, 40.0], [10.0, 10.0, 10.0, 40.0]], dtype=np.float32),
        np.array([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int32),
    )
    _install_fakes(monkeypatch, layout_mod, table_mod3)
    engine3 = OnnxLayoutEngine(OnnxLayoutConfig(table_padding=0))
    page3 = engine3.analyze_image(np.full((100, 100, 3), 255, dtype=np.uint8), page_size=(100.0, 100.0))
    t3 = page3.items[0]
    assert isinstance(t3, LayoutTable)
    assert [c.bbox for c in t3.cells] == [(10.0, 10.0, 50.0, 50.0), None]


def _two_page_pdf(tmp_path: Path) -> Path:
    """第 1 頁含可抽文字（作為表格標題），第 2 頁為空白掃描頁；兩頁皆 200×200 pt。"""
    stream = b"BT /F1 14 Tf 30 165 Td (Table Alpha) Tj ET"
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
        target = tmp_path / "mixed.pdf"
        dst.save(str(target))
    finally:
        dst.close()
        src.close()
    return target


def test_parse_page_range_handles_text_layer_ocr_and_out_of_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf_path = _two_page_pdf(tmp_path)
    # render_scale=2.0 -> 400x400 px；(30, 165) user space -> top ~ 200-175=25 pt -> 50 px
    layout_mod = _fake_layout_module(
        [[40, 30, 280, 90], [40, 100, 360, 280]],
        ["table_caption", "table"],
    )
    table_mod = _fake_table_module(
        ["<tr>", "<td></td>", "</tr>"],
        np.array([[0.0, 0.0, 320.0, 180.0]], dtype=np.float32),
        np.array([[0, 0, 0, 0]], dtype=np.int32),
    )
    _install_fakes(monkeypatch, layout_mod, table_mod)

    ocr_calls: list[tuple[int, int]] = []

    class _FakeOcr:
        def recognize(self, image_bgr: Any) -> OcrPage:
            ocr_calls.append((image_bgr.shape[1], image_bgr.shape[0]))
            return OcrPage(
                (image_bgr.shape[1], image_bgr.shape[0]),
                ("Scanned Caption",),
                (0.95,),
                ((),),
                (((60.0, 40.0), (240.0, 40.0), (240.0, 80.0), (60.0, 80.0)),),
            )

    engine = OnnxLayoutEngine(OnnxLayoutConfig(render_scale=2.0, table_padding=0))
    pages = parse_page_range(engine, pdf_path, 1, 3, frozenset({2, 99}), ocr_engine=_FakeOcr())

    assert [p.page_no for p in pages] == [1, 2, 3]
    assert ocr_calls == [(400, 400)]  # 只對第 2 頁跑 OCR
    assert pages[0].ocr is None
    assert pages[0].ocr_scale is None
    assert pages[0].size == (200.0, 200.0)
    assert pages[0].page_box == (0.0, 0.0, 200.0, 200.0)
    assert isinstance(pages[0].items[0], LayoutTable)
    assert pages[0].items[0].caption == "Table Alpha"
    assert pages[1].ocr is not None
    assert pages[1].ocr_scale == (2.0, 2.0)
    assert isinstance(pages[1].items[0], LayoutTable)
    assert pages[1].items[0].caption == "Scanned Caption"
    assert pages[2].size == (0.0, 0.0)
    assert pages[2].items == ()


def test_parse_page_range_requires_an_ocr_engine() -> None:
    with pytest.raises(TypeError, match="ocr_engine"):
        parse_page_range(OnnxLayoutEngine(), Path("scan.pdf"), 1, 1, frozenset())
