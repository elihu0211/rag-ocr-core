"""Docling OCR 外掛。用真的 Docling 外掛類別，頁面與辨字引擎是替身，不載入模型。"""

import itertools
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import OcrMode
from docling.models.factories import get_ocr_factory
from PIL import Image, ImageDraw

from rag_ocr_core.ingest.docling_ocr import OCR_KIND, OcrJob, _wants_ocr, ocr_job, ocr_options
from rag_ocr_core.ingest.ocr import OcrPage

QUAD = ((30.0, 60.0), (150.0, 60.0), (150.0, 90.0), (30.0, 90.0))


class Engine:
    def __init__(self) -> None:
        self.images: list[Any] = []

    def recognize(self, image_bgr: Any) -> OcrPage:
        self.images.append(image_bgr)
        return OcrPage((image_bgr.shape[1], image_bgr.shape[0]), ("合成",), (0.9,), ((),), (QUAD,))


class Backend:
    """100×200 pt 的紅色頁面。"""

    def get_page_image(self, scale: float) -> Image.Image:
        return Image.new("RGB", (int(100 * scale), int(200 * scale)), (255, 0, 0))

    def is_valid(self) -> bool:
        return True


def fake_page(page_no: int) -> SimpleNamespace:
    parsed = SimpleNamespace(
        textline_cells=["pdf"],
        word_cells=["pdf"],
        char_cells=["pdf"],
        has_lines=True,
        has_words=True,
        has_chars=True,
    )
    size = SimpleNamespace(width=100, height=200)
    return SimpleNamespace(page_no=page_no, _backend=Backend(), size=size, parsed_page=parsed)


def build_model() -> tuple[Any, list[tuple[int, list[Any]]]]:
    """經 Docling 自己的外掛工廠建模型；回傳（模型, 收到的 (頁碼, 辨字格)）。"""
    factory = get_ocr_factory(allow_external_plugins=True)
    model = factory.create_instance(
        options=ocr_options(), enabled=True, artifacts_path=None, accelerator_options=AcceleratorOptions()
    )
    received: list[tuple[int, list[Any]]] = []
    model.post_process_cells = lambda cells, page, conv_res: received.append((page.page_no, cells))
    return model, received


def run(model: Any, pages: list[SimpleNamespace]) -> list[SimpleNamespace]:
    return list(model(SimpleNamespace(timings={}), pages))


def test_docling_finds_the_plugin_through_the_entry_point() -> None:
    assert OCR_KIND in get_ocr_factory(allow_external_plugins=True).registered_kind


def test_options_do_not_use_full_page_mode() -> None:
    assert ocr_options().mode != OcrMode.FULL_PAGE


def test_only_wanted_pages_are_recognized_and_lose_their_pdf_cells() -> None:
    model, received = build_model()
    engine = Engine()
    pages = [fake_page(1), fake_page(2)]

    with ocr_job(model.options, OcrJob(engine=engine, ocr_pages=frozenset({2}))) as job:
        assert run(model, pages) == pages

    assert list(job.results) == [2]
    assert job.results[2][1] == (3.0, 3.0)
    assert (pages[0].parsed_page.textline_cells, pages[0].parsed_page.has_chars) == (["pdf"], True)
    assert (pages[1].parsed_page.textline_cells, pages[1].parsed_page.has_chars) == ([], False)
    assert engine.images[0][0, 0].tolist() == [0, 0, 255]  # 引擎收 BGR
    ((page_no, (cell,)),) = received
    box = cell.rect.to_bounding_box()
    assert (page_no, cell.text, cell.from_ocr) == (2, "合成", True)
    assert (box.l, box.t, box.r, box.b) == pytest.approx((10, 20, 50, 30))


def test_job_without_page_list_recognizes_every_page() -> None:
    model, _ = build_model()

    with ocr_job(model.options, OcrJob(engine=Engine())) as job:
        run(model, [fake_page(1), fake_page(2)])

    assert list(job.results) == [1, 2]


def test_model_on_another_thread_still_sees_the_job() -> None:
    model, _ = build_model()

    with ocr_job(model.options, OcrJob(engine=Engine())) as job:
        thread = threading.Thread(target=run, args=(model, [fake_page(1)]))
        thread.start()
        thread.join()

    assert list(job.results) == [1]


def test_without_a_job_pages_pass_through() -> None:
    model, received = build_model()
    page = fake_page(1)

    assert run(model, [page]) == [page]
    assert (received, page.parsed_page.textline_cells) == ([], ["pdf"])


def test_wanted_pages_are_one_based() -> None:
    job = OcrJob(engine=Engine(), ocr_pages=frozenset({1, 3}))

    assert [_wants_ocr(job, n) for n in (1, 2, 3)] == [True, False, True]


def test_ocr_job_rejects_nesting_and_clears_the_slot() -> None:
    options = ocr_options()
    job = OcrJob(engine=Engine())

    with ocr_job(options, job), pytest.raises(RuntimeError, match="nested ocr_job"), ocr_job(options, job):
        pass
    assert options._job is None


class Drawn:
    """100×200 pt 的頁面；`strokes` 是 216 dpi 像素的空心方框（當字），`rules` 是實心矩形（當框線）。"""

    def __init__(self, strokes: list[tuple[int, int, int, int]], rules: tuple = (), *, inverted: bool = False) -> None:
        self.strokes, self.rules, self.inverted = strokes, rules, inverted

    def get_page_image(self, scale: float) -> Image.Image:
        paper, ink = ("black", "white") if self.inverted else ("white", "black")
        image = Image.new("RGB", (int(100 * scale), int(200 * scale)), paper)
        draw = ImageDraw.Draw(image)
        for x0, y0, x1, y1 in self.strokes:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=ink, width=4)
        for x0, y0, x1, y1 in self.rules:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=ink)
        return image

    def is_valid(self) -> bool:
        return True


class OneLine:
    """回一行辨字結果，逐字框沿行框首尾相接：兩字之間的空白分給左右兩字，同 CTC 對位的框。"""

    def __init__(self, text: str, edges: list[int], quad: tuple) -> None:
        self.text, self.edges, self.quad = text, edges, quad

    def recognize(self, image_bgr: Any) -> OcrPage:
        (x0, y0), (x1, y1), (_, y2), (_, y3) = self.quad
        words = []
        for char, left, right in zip(self.text, self.edges[:-1], self.edges[1:], strict=True):
            a, b = (left - x0) / (x1 - x0), (right - x0) / (x1 - x0)
            box = [
                [left, y0 + a * (y1 - y0)],
                [right, y0 + b * (y1 - y0)],
                [right, y3 + b * (y2 - y3)],
                [left, y3 + a * (y2 - y3)],
            ]
            words.append((char, 0.9, box))
        size = (image_bgr.shape[1], image_bgr.shape[0])
        return OcrPage(size, (self.text,), (0.9,), (tuple(words),), (self.quad,))


LINE = ((32.0, 60.0), (180.0, 60.0), (180.0, 90.0), (32.0, 90.0))
EDGES = [32, 58, 106, 154, 180]
#: 四個字，第二、三個之間空出 48 px（行框高 30）。
APART = [(34, 64, 56, 86), (60, 64, 82, 86), (130, 64, 152, 86), (156, 64, 178, 86)]
#: 四個字，字距都是 4～6 px。
EVEN = [(34, 64, 66, 86), (70, 64, 104, 86), (110, 64, 142, 86), (146, 64, 178, 86)]


def table_words(backend: Drawn, engine: OneLine) -> list[tuple[str, tuple[float, ...]]]:
    """辨字後交給表格模型的詞格：（文字, 影像像素的左、上、右、下）。"""
    model, _ = build_model()
    page = fake_page(1)
    page._backend = backend
    with ocr_job(model.options, OcrJob(engine=engine)):
        run(model, [page])
    assert page.parsed_page.has_words
    boxes = [(c.text, c.rect.to_bounding_box()) for c in page.parsed_page.word_cells]
    return [(text, tuple(round(v * 3) for v in (b.l, b.t, b.r, b.b))) for text, b in boxes]


def split_line(text: str, edges: list[int], strokes: list, rules: tuple = (), *, inverted: bool = False) -> list:
    return table_words(Drawn(strokes, rules, inverted=inverted), OneLine(text, edges, LINE))


@pytest.mark.parametrize("inverted", [False, True])
def test_a_line_across_a_column_gap_becomes_two_table_words(inverted: bool) -> None:
    words = split_line("甲乙丙丁", EDGES, APART, inverted=inverted)

    assert words == [("甲乙", (32, 60, 106, 90)), ("丙丁", (106, 60, 180, 90))]


def test_each_word_box_covers_the_centres_of_its_characters() -> None:
    """呼叫端照字框中心分字到格子。「丙」的字框大半落在空白裡，詞格只貼著墨跡就蓋不到它。"""
    edges = [32, 58, 92, 154, 180]

    (_, left), (_, right) = split_line("甲乙丙丁", edges, APART)

    centres = [(a + b) / 2 for a, b in itertools.pairwise(edges)]
    assert [left[0] <= c <= left[2] for c in centres] == [True, True, False, False]
    assert [right[0] <= c <= right[2] for c in centres] == [False, False, True, True]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1234", ["12", "34"]),
        ("甲乙12", ["甲乙", "12"]),
        ("abcd", ["abcd"]),  # 英文詞距
    ],
)
def test_a_wide_blank_is_read_by_the_characters_beside_it(text: str, expected: list[str]) -> None:
    assert [word for word, _ in split_line(text, EDGES, APART)] == expected


def test_a_two_character_label_spread_across_its_cell_stays_one_word() -> None:
    words = split_line("合計", [32, 106, 180], [APART[0], APART[3]])

    assert words == [("合計", (32, 60, 180, 90))]


def test_letter_spaced_text_stays_one_word() -> None:
    """字距 8、14、8 px（行框高 30）：中間那道寬到像欄距，但兩側各只有一個字。"""
    strokes = [(34, 64, 64, 86), (72, 64, 102, 86), (116, 64, 146, 86), (154, 64, 178, 86)]

    words = split_line("三十一日", [32, 68, 109, 150, 180], strokes)

    assert [word for word, _ in words] == ["三十一日"]


def test_ordinary_spacing_beside_a_column_gap_does_not_make_single_characters() -> None:
    """字距 8 px（行框高 30）、欄距 40 px：欄距兩旁的字不因為有字距就算「只有一個字」。"""
    strokes = [(34, 64, 46, 86), (54, 64, 66, 86), (106, 64, 118, 86), (126, 64, 138, 86)]

    quad = ((32.0, 60.0), (140.0, 60.0), (140.0, 90.0), (32.0, 90.0))

    words = table_words(Drawn(strokes), OneLine("甲乙丙丁", [32, 50, 86, 122, 140], quad))

    assert [word for word, _ in words] == ["甲乙", "丙丁"]


def test_the_blank_after_a_leading_number_is_not_a_column_gap() -> None:
    assert [word for word, _ in split_line("9.甲乙", EDGES, APART)] == ["9.甲乙"]


def test_a_full_height_stroke_of_a_character_is_not_a_ruling_line() -> None:
    """第三個字畫成「十」，直筆上下貫穿整個行框。"""
    words = split_line(
        "甲乙十丁", [32, 68, 107, 144, 180], [EVEN[0], EVEN[1], EVEN[3]], ((110, 74, 142, 76), (125, 60, 127, 90))
    )

    assert [word for word, _ in words] == ["甲乙十丁"]


def test_a_ruling_line_cuts_a_line_whatever_the_characters_are() -> None:
    strokes = [(34, 64, 101, 86), (111, 64, 178, 86)]

    words = split_line("甲乙", [32, 106, 180], strokes, ((105, 50, 107, 100),))

    assert [word for word, _ in words] == ["甲", "乙"]


@pytest.mark.parametrize("inverted", [False, True])
def test_ordinary_spacing_keeps_the_line_as_one_word(inverted: bool) -> None:
    words = split_line("甲乙丙丁", [32, 68, 107, 144, 180], EVEN, inverted=inverted)

    assert words == [("甲乙丙丁", (32, 60, 180, 90))]


def test_a_tilted_line_is_sampled_along_its_own_box() -> None:
    """下一列的字落在傾斜行的外接矩形裡、行框外，不能填掉欄距。"""
    quad = ((32.0, 60.0), (182.0, 90.0), (182.0, 120.0), (32.0, 90.0))
    own = [(34, 66, 56, 84), (60, 72, 82, 90), (130, 86, 152, 104), (156, 91, 178, 109)]
    below = [(84, 104, 128, 122)]

    words = table_words(Drawn(own + below), OneLine("甲乙丙丁", [32, 58, 106, 155, 182], quad))

    assert [text for text, _ in words] == ["甲乙", "丙丁"]
