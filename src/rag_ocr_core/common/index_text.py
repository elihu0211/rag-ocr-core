"""索引輸入文字的通用正規化：消去 PDF 排版造成的中文字間空白、組裝脈絡標頭前綴。

原文（顯示、引用與句子定位用）不經本模組，只有送進嵌入模型與稀疏編碼器的索引輸入會先正規化：
改動原文一個字元，逐字座標與句級反白都會錯位。
"""

import re
from pathlib import Path

# 只消相鄰中文字之間的空白（含換行）；中文與英數之間、英文單字之間的空白保留。
_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def collapse_cjk_spacing(text: str) -> str:
    """消去相鄰中文字之間的排版空白（含換行）；英數與英文詞間空白不動。"""
    return _CJK_GAP.sub("", text)


def compose_context_header(
    doc_name: str,
    draft_header: str = "",
    *,
    max_stem_chars: int = 30,
    separator: str = "｜",
    enabled: bool = True,
) -> str:
    """將檔名主幹前綴進脈絡標頭，讓每一片的索引文字原生帶有文件主題。

    *max_stem_chars* 截斷過長檔名，避免標頭吃掉太多嵌入 token 預算。
    """
    if not enabled:
        return ""
    stem = Path(doc_name).stem.strip()
    if not stem:
        return draft_header
    if max_stem_chars > 0:
        stem = stem[:max_stem_chars]
    return f"{stem}{separator}{draft_header}" if draft_header else stem


def embed_input(context_header: str, content: str) -> str:
    """組裝編碼器輸入（標頭空＝只有內文，否則 ``標頭\\n內文``）。

    標頭與內文各自先消去中文字間空白，避免連接兩者的換行被當成排版空白吃掉。
    """
    normalized_content = collapse_cjk_spacing(content)
    if not context_header:
        return normalized_content
    return f"{collapse_cjk_spacing(context_header)}\n{normalized_content}"
