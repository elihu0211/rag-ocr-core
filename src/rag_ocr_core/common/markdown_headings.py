"""Markdown 標題的認定與剝除。標題由 CommonMark 解析器認（ATX、setext），不手寫正則。"""

import logging

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

# commonmark 只要區塊邊界。gfm-like 會把框線與 `|` 解讀成表格。
MD_BLOCK_PARSER = MarkdownIt("commonmark")


def markdown_heading_line_numbers(text: str) -> frozenset[int]:
    """標題（含 setext 底線）的行號，`text.split("\\n")` 的索引，0 起算。解析失敗回空集合。"""
    if not text or ("#" not in text and "-" not in text and "=" not in text):
        return frozenset()
    try:
        tokens = MD_BLOCK_PARSER.parse(text)
    except Exception:  # pragma: no cover - 解析器不該失敗；失敗時不得中斷呼叫端
        logger.warning("markdown heading line numbers failed (%s chars)", len(text))
        return frozenset()
    return frozenset(
        line for token in tokens if token.type == "heading_open" and token.map for line in range(*token.map)
    )


def strip_markdown_headings(text: str) -> str:
    """剝掉標題整行，留下內文。與「只拿掉 `#`、留下標題文字」是兩件事。

    setext 底線含在 `heading_open` 的行範圍。沒有標題時原樣回傳，連尾端空白都不動。
    解析失敗原樣回傳。
    """
    heading_lines = markdown_heading_line_numbers(text)
    if not heading_lines:
        return text
    kept = [line for i, line in enumerate(text.split("\n")) if i not in heading_lines]
    # 整行拿掉後常留下連續空行，收成單一段落間隔。
    out: list[str] = []
    for line in kept:
        if not line.strip() and (not out or not out[-1].strip()):
            continue
        out.append(line)
    return "\n".join(out).strip()
