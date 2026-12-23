"""PDF 文字層預檢：這一頁該直接取文字層，還是改走辨字。

文字層抽字抽不到影像裡的字，任務照樣完成而內容缺漏，所以入庫端與補救工具要用同一個判準
（`page_has_usable_text`）逐頁決定。需要 ``pdf`` extra。
"""

import re
import unicodedata

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from rag_ocr_core.pdf.page_objects import object_box

_CID = re.compile(r"\(cid:\d+")
#: 這一頁的字（去空白後）屬於預期用字的比例低於此值＝亂碼文字層。預期用字＝CJK、ASCII、拉丁與希臘字母、一般標點
#: 與符號。字型 ToUnicode 錯對到緬甸文、泰文等合法 Unicode 時，私用區與未指派字的檢查看不出來。
#: 亂碼頁的比例最高約 0.7，正常頁最低約 0.86（項目符號落在私用區），取兩者之間。
_MIN_CORPUS_SCRIPT_RATIO = 0.8
#: 太短的頁（頁碼、頁首）不做用字比例判斷。
_MIN_SCRIPT_CHARS = 20
_MIN_PUNCT_CHARS = 20
_GARBLED_RATIO = 0.5
_CJK_RATIO = 0.05
_PUNCT_RATIO = 0.4


def _page_text(page: pdfium.PdfPage) -> str:
    text_page = page.get_textpage()
    try:
        return text_page.get_text_bounded() or ""
    finally:
        text_page.close()


def _is_garbled_char(ch: str) -> bool:
    cp = ord(ch)
    if 0xE000 <= cp <= 0xF8FF or 0xF0000 <= cp <= 0xFFFFF or 0x100000 <= cp <= 0x10FFFF:
        return True
    if cp == 0xFFFD or 0x80 <= cp <= 0x9F:
        return True
    return unicodedata.category(ch) == "Cn"


def _is_cjk(cp: int) -> bool:
    return (
        0x2E80 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
        or 0xAC00 <= cp <= 0xD7AF
        or 0x3040 <= cp <= 0x30FF
    )


def _is_corpus_script(cp: int) -> bool:
    return (
        cp < 0x80
        or _is_cjk(cp)
        or 0x2000 <= cp <= 0x2BFF
        or 0xFE30 <= cp <= 0xFE4F
        or 0xFF00 <= cp <= 0xFFEF
        or 0x00A0 <= cp <= 0x024F
        or 0x0370 <= cp <= 0x03FF
        or 0x30000 <= cp <= 0x3FFFF
    )


def _is_ascii_punct(cp: int) -> bool:
    return 0x21 <= cp <= 0x2F or 0x3A <= cp <= 0x40 or 0x5B <= cp <= 0x60 or 0x7B <= cp <= 0x7E


def _text_unusable(text: str) -> bool:
    if _CID.search(text):
        return True
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return False
    if sum(_is_garbled_char(ch) for ch in chars) / len(chars) >= _GARBLED_RATIO:
        return True
    if len(chars) >= _MIN_SCRIPT_CHARS and (
        sum(_is_corpus_script(ord(ch)) for ch in chars) / len(chars) < _MIN_CORPUS_SCRIPT_RATIO
    ):
        return True
    if len(chars) < _MIN_PUNCT_CHARS:
        return False
    cjk = sum(_is_cjk(ord(ch)) for ch in chars)
    punct = sum(_is_ascii_punct(ord(ch)) for ch in chars)
    return cjk / len(chars) < _CJK_RATIO and punct / len(chars) > _PUNCT_RATIO


#: 影像覆蓋整頁的比例達此值、文字層又只有零星字（頁首頁尾、圖說）＝主體在圖裡，改走辨字。
_MIN_IMAGE_COVERAGE = 0.5
#: 影像頁的文字層字數（去空白）上限。只有頁首頁尾與圖說時約百字上下；超過就是以文字為主、圖只是插圖，
#: 辨字反而會丟掉原生字框。
_MAX_IMAGE_PAGE_TEXT_CHARS = 150
#: 影像聯集面積用的格點數（每邊）。
_COVERAGE_GRID = 64


def _image_coverage(page: pdfium.PdfPage) -> float:
    """影像物件（含 Form XObject 內的）聯集占頁面的比例，以 `_COVERAGE_GRID` 格點近似。

    頁面範圍取使用者空間的 ``get_bbox()``，和影像的框同一個座標系；``get_size()`` 是套了 ``/Rotate`` 的尺寸，
    也不帶 crop box 的起點。
    """
    page_left, page_bottom, page_right, page_top = page.get_bbox()
    width, height = page_right - page_left, page_top - page_bottom
    if width <= 0 or height <= 0:
        return 0.0
    n = _COVERAGE_GRID
    covered: set[tuple[int, int]] = set()
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=5):
        left, bottom, right, top = object_box(obj)
        x0, x1 = max(0.0, (left - page_left) / width), min(1.0, (right - page_left) / width)
        y0, y1 = max(0.0, (bottom - page_bottom) / height), min(1.0, (top - page_bottom) / height)
        if x1 <= x0 or y1 <= y0:
            continue
        covered.update(
            (gx, gy)
            for gx in range(int(x0 * n), min(n, int(x1 * n) + 1))
            for gy in range(int(y0 * n), min(n, int(y1 * n) + 1))
        )
    return len(covered) / (n * n)


#: 中文若以向量路徑畫（匯出時字型轉外框），文字層只剩數字與英文。寬高都在此範圍（pt）的路徑視為字形大小，
#: 表格框線（細長）與整頁底色（巨大）不計。
_PATH_GLYPH_MIN_SIZE = 3.0
_PATH_GLYPH_MAX_SIZE = 40.0
#: 字形大小的路徑至少這麼多、且不少於文字層可見字數，才判為看得見的字主要是路徑。
#: 路徑畫字的頁路徑數以百計；一般圖表頁的路徑數少於文字層字數。
_MIN_PATH_GLYPHS = 100
#: 路徑畫中文的頁，文字層幾乎沒有中文；有這麼多中文就是真的文字層，路徑多半是圖表的資料點與標記。
_MAX_CJK_IN_PATH_DRAWN_PAGE = 10


def _path_glyphs_dominate(page: pdfium.PdfPage, visible_chars: int) -> bool:
    """字形大小的向量路徑，數量是否達 `_MIN_PATH_GLYPHS` 且不少於文字層可見字數。數夠了就停，不必掃完整頁。"""
    needed = max(_MIN_PATH_GLYPHS, visible_chars)
    found = 0
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=5):
        left, bottom, right, top = object_box(obj)
        if (
            _PATH_GLYPH_MIN_SIZE <= right - left <= _PATH_GLYPH_MAX_SIZE
            and _PATH_GLYPH_MIN_SIZE <= top - bottom <= _PATH_GLYPH_MAX_SIZE
        ):
            found += 1
            if found >= needed:
                return True
    return False


#: 文字層字元數（含頁外）上限。有的 PDF 每頁內容流都塞了整份文件的文字、靠頁面窗口裁掉，一頁可達十萬字元以上，
#: 版面解析要跑幾分鐘到幾小時而逾時。正常頁不超過兩萬字元，異常檔四萬起跳，取中間。
_MAX_TEXT_LAYER_CHARS = 30_000


def text_layer_overloaded(page: pdfium.PdfPage) -> bool:
    """文字層字元數（含頁外）超過版面解析器吃得下的量；這種頁要先點陣化（`rasterize`）再解析。"""
    text_page = page.get_textpage()
    try:
        return bool(text_page.count_chars() > _MAX_TEXT_LAYER_CHARS)
    finally:
        text_page.close()


def page_has_usable_text(page: pdfium.PdfPage) -> bool:
    """這一頁的文字層可以直接用。

    回 False（要辨字）的情形：沒有字、亂碼、塞了整份文件的文字、大圖配零星文字、中文是向量路徑畫的。
    有可用文字層的頁不能點陣化，所以逐頁決定而不是整份決定。
    """
    if text_layer_overloaded(page):
        return False
    text = _page_text(page)
    if not text.strip() or _text_unusable(text):
        return False
    visible = len("".join(text.split()))
    if visible <= _MAX_IMAGE_PAGE_TEXT_CHARS and _image_coverage(page) >= _MIN_IMAGE_COVERAGE:
        return False
    if sum(_is_cjk(ord(ch)) for ch in text) >= _MAX_CJK_IN_PATH_DRAWN_PAGE:
        return True
    return not _path_glyphs_dominate(page, visible)
