"""全形標點的句界與子句界。

切塊器在這些位置切開超長區塊。呼叫端編引用句號時用同一組標點，切片邊界與引用句界才會落在同一批位置，
一句話不會被拆到兩個切片。
"""

import re
from typing import Final

SENTENCE_END: Final = re.compile(r"[。！？；]")
"""句末標點。半形標點與換行不算：版面自動換行會落在句子中間。"""
CLAUSE_END: Final = re.compile(r"[，、：]")
"""子句界。半形逗號與冒號不算：千分位（``1,234``）會被切成兩半。"""
TRAILING_CLOSERS: Final = frozenset("」』）)”’\"'")
"""句末標點後面緊跟的收尾引號括號仍屬同一句。"""


def sentence_ends(text: str) -> list[int]:
    """每個句界**之後**的字元位置，升序（句末標點與緊跟的收尾引號括號算在句內；文字沒有以句末標點結束時，
    不含文字結尾）。"""
    ends: list[int] = []
    for match in SENTENCE_END.finditer(text):
        end = match.end()
        while end < len(text) and text[end] in TRAILING_CLOSERS:
            end += 1
        ends.append(end)
    return ends


def clause_ends(text: str) -> list[int]:
    """每個子句界**之後**的字元位置，升序。超過窗口的長句沒有句界可切時退到這裡：子句是比版面換行更完整的單位。"""
    return [match.end() for match in CLAUSE_END.finditer(text)]
