from dataclasses import dataclass, replace

import pytest

from rag_ocr_core.common.table_chunk_format import is_table_chunk, table_title
from rag_ocr_core.rag.rerank import RerankResult
from rag_ocr_core.rag.selection import (
    ChunkAccess,
    converge,
    dedupe_by_text_overlap,
    fold_flattened_tables,
    is_table_of_contents_chunk,
)

# ── dedupe_by_text_overlap ──


def test_empty_items_returns_empty_list():
    assert dedupe_by_text_overlap([], text_key=lambda s: s, overlap_threshold=0.85) == []


def test_no_overlap_keeps_all():
    items = ["甲類設備維護作業程序與週期說明", "乙類倉儲盤點作業規範與紀錄要求"]
    result = dedupe_by_text_overlap(items, text_key=lambda s: s, overlap_threshold=0.85)
    assert result == items


def test_exact_duplicate_keeps_only_first():
    text = "各適用單位應於期限前完成核定，屆期未完成者原核定失其效力"
    items = [text, text]
    result = dedupe_by_text_overlap(items, text_key=lambda s: s, overlap_threshold=0.85)
    assert result == [text]


def test_shared_boilerplate_prefix_with_different_tail_is_deduped():
    """實測情境：範本化文件同一段罐頭提示文字，後面接不同對象的細節（名稱、日期），前段逐字相同、
    後段不同——overlap coefficient 以「較短集合」為分母，不會因為兩段長度不同就被稀釋成看似不夠相似。"""
    boilerplate = "各適用單位應於年度結束前三十日完成作業計畫之核定期限；屆期未完成者，原核定之作業計畫失其效力。"
    item_a = boilerplate + "複核時，承辦單位以核定之作業計畫進行現場比對，對象為範例甲股份有限公司。"
    item_b = boilerplate + "複核時，承辦單位以核定之作業計畫進行現場比對，對象為範例乙有限公司。"
    result = dedupe_by_text_overlap([item_a, item_b], text_key=lambda s: s, overlap_threshold=0.85)
    assert result == [item_a]


def test_similar_topic_but_substantively_different_content_keeps_both():
    """僅同主題（皆提到「作業計畫」「核定」）但具體內容不同，不該被誤判成重複。"""
    item_a = "作業計畫核定後半年內應再次現場查對，確認設備規格及日常運作能力是否相符。"
    item_b = "作業計畫屆期未重新送審者，應書面通知限期辦理，逾期未辦理者移送覆核。"
    result = dedupe_by_text_overlap([item_a, item_b], text_key=lambda s: s, overlap_threshold=0.85)
    assert result == [item_a, item_b]


def test_threshold_boundary_uses_overlap_not_containment():
    """重疊係數只在門檻以上才丟棄；用手算過的精確重疊值驗證邊界行為，而非只靠肉眼
    覺得「看起來像不像」——ngram_size=3，item_a 8 個 3-gram、item_b 8 個 3-gram，
    共同前綴 "abcde" 貢獻 3 個相同 3-gram("abc"/"bcd"/"cde")，其餘因後半段字元不同
    而分岔，重疊係數 = 3/8 = 0.375。注意：若改成「item_b = item_a + 附加內容」這種
    純字首包含關係，被包含的一方所有 n-gram 必然全數出現在較長字串裡，重疊係數恆為
    1.0，不會因為附加內容多寡而下降——這是 overlap coefficient 的定義本身，不是本函式
    的邊角案例，設計新測試前務必牢記這點，避免重蹈本測試最初版本的錯誤假設。"""
    item_a = "abcdefghij"
    item_b = "abcdeXYZWV"
    kept_loose = dedupe_by_text_overlap([item_a, item_b], text_key=lambda s: s, overlap_threshold=0.3, ngram_size=3)
    kept_strict = dedupe_by_text_overlap([item_a, item_b], text_key=lambda s: s, overlap_threshold=0.5, ngram_size=3)
    assert kept_loose == [item_a]
    assert kept_strict == [item_a, item_b]


def test_order_determines_which_duplicate_survives():
    """呼叫端須自行依相關性分數遞減排序——去重只認「先出現的保留」，不比較分數本身。"""
    text = "同一段落被兩個不同切塊各自檢索命中"
    items = [("high", text), ("low", text)]
    result = dedupe_by_text_overlap(items, text_key=lambda pair: pair[1], overlap_threshold=0.85)
    assert result == [("high", text)]


def test_text_shorter_than_ngram_size_handled_without_error():
    items = ["短", "短"]
    result = dedupe_by_text_overlap(items, text_key=lambda s: s, overlap_threshold=0.85, ngram_size=10)
    assert result == ["短"]


def test_empty_text_is_never_deduped_against_anything():
    """空字串（如原文缺失）不該被視為跟任何東西重複，也不該讓後續候選誤判成跟它重複。"""
    result = dedupe_by_text_overlap(["", "有內容的段落"], text_key=lambda s: s, overlap_threshold=0.85)
    assert result == ["", "有內容的段落"]


def test_comparable_limits_which_pairs_are_compared():
    """不可比的兩筆不比重疊；可比的照舊只留前一筆，中間隔著不可比的也一樣。"""
    text = "同一段落被兩個不同切塊各自檢索命中"
    items = [("甲", text), ("乙", text), ("甲", text)]
    result = dedupe_by_text_overlap(
        items, text_key=lambda pair: pair[1], overlap_threshold=0.85, comparable=lambda a, b: a[0] == b[0]
    )
    assert result == [("甲", text), ("乙", text)]


# ── fold_flattened_tables ──

_ROWS = ["項目 數值 單位", "指標甲季度統計量 12.5 公噸", "指標乙季度統計量 3.2 公噸", "指標丙季度統計量 8.9 公噸"]


@dataclass(frozen=True)
class _C:
    cid: str
    doc: str
    text: str
    entry: str = ""


def _table(cid: str, doc: str, rows: list[str] = _ROWS) -> _C:
    return _C(cid, doc, "；".join([table_title("季度指標統計表", 3), *rows]))


_ACCESS = ChunkAccess[_C](
    chunk_id=lambda c: c.cid,
    doc_key=lambda c: c.doc,
    text=lambda c: c.text,
    is_table=lambda c: is_table_chunk(c.text),
)


def _fold(candidates: list[_C], threshold: float = 0.65) -> list[str]:
    scored = [(c, float(len(candidates) - rank)) for rank, c in enumerate(candidates)]
    return [c.cid for c, _ in fold_flattened_tables(scored, access=_ACCESS, overlap_threshold=threshold)]


def test_flattened_text_takes_its_tables_place_and_score():
    table = _table("t", "d1")
    flat = _C("f", "d1", " ".join(_ROWS))
    other = _C("o", "d1", "一般段落")
    scored = [(flat, 0.9), (other, 0.5), (table, 0.1)]
    folded = fold_flattened_tables(scored, access=_ACCESS, overlap_threshold=0.65)
    assert folded == [(table, 0.9), (other, 0.5)]


def test_tables_of_other_documents_are_not_substituted():
    assert _fold([_C("f", "d2", " ".join(_ROWS)), _table("t", "d1")]) == ["f", "t"]


def test_text_with_extra_paragraphs_falls_below_threshold():
    mixed = _C(
        "m", "d1", " ".join(_ROWS[:1]) + "本單位於年度內完成例行設備保養並依規定填報，另檢附相關紀錄檔案備查。" * 3
    )
    assert _fold([mixed, _table("t", "d1")]) == ["m", "t"]


def test_highest_overlap_table_wins_and_ties_keep_first():
    near = _table("near", "d1")
    far = _table("far", "d1", rows=[*_ROWS[:2], "指標丁季度統計量 0.1 奈克"])
    flat = _C("f", "d1", " ".join(_ROWS))
    assert _fold([flat, far, near]) == ["near", "far"]
    assert _fold([flat, _table("a", "d1"), _table("b", "d1")]) == ["a", "b"]


# ── converge ──


def _converge(
    candidates: list[_C], ranked: list[RerankResult] | None, access: ChunkAccess[_C] = _ACCESS, **overrides: float
):
    settings = {"hybrid_min_score": 0.5, "rerank_min_score": 0.5, "overlap_threshold": 0.85, **overrides}
    return converge(candidates, ranked, access=access, hybrid_score=lambda c: 1.0, top_k=2, **settings)


def test_converge_orders_by_rerank_score_then_dedupes_and_truncates():
    a, b, c = _C("a", "d", "甲" * 20), _C("b", "d", "甲" * 20), _C("c", "d", "乙丙丁戊己庚辛壬癸子丑寅")
    low = _C("low", "d", "分數不到門檻")
    ranked = [RerankResult(0, 0.8), RerankResult(1, 0.9), RerankResult(2, 0.7), RerankResult(3, 0.1)]
    result = _converge([a, b, c, low], ranked)
    assert [x.cid for x, _ in result.kept] == ["b", "c"]
    assert (result.reranked, result.scored, result.folded, result.above_threshold, result.deduped) == (
        True,
        4,
        4,
        3,
        2,
    )


def test_converge_without_rerank_keeps_input_order_and_skips_dedupe():
    a, b = _C("a", "d", "甲" * 20), _C("b", "d", "甲" * 20)
    result = _converge([a, b], None)
    assert [x.cid for x, _ in result.kept] == ["a", "b"]
    assert not result.reranked


_ENTRY_ACCESS = replace(_ACCESS, entry=lambda c: c.entry)


def _listed(cid: str, name: str, limit: str, *, doc: str = "d", entry: str = "") -> _C:
    """逐條列出的規格：各條只差條目名稱與數值，其餘逐字相同。"""
    body = "應於每季結束前完成查核並留存紀錄備查，查核頻率、抽樣方式與判定原則依附件一辦理，未達標準者應於三日內補正"
    return _C(cid, doc, f"{name}{body * 2}，上限為 {limit} 單位。", entry)


def _kept_of_listed(a: _C, b: _C, access: ChunkAccess[_C]) -> list[str]:
    return [c.cid for c, _ in _converge([a, b], [RerankResult(0, 0.9), RerankResult(1, 0.8)], access).kept]


def test_converge_keeps_different_entries_of_one_document():
    a = _listed("a", "（十）甲品目", "5", entry="甲品目")
    b = _listed("b", "（十一）乙品目", "20", entry="乙品目")
    assert _kept_of_listed(a, b, _ENTRY_ACCESS) == ["a", "b"]


@pytest.mark.parametrize(
    ("doc_b", "entry_a", "entry_b"),
    [
        pytest.param("d", "甲品目", "甲品目", id="同一條"),
        pytest.param("d", "", "乙品目", id="前一筆分不出條目"),
        pytest.param("d", "甲品目", "", id="後一筆分不出條目"),
        pytest.param("d2", "甲品目", "乙品目", id="不同文件"),
    ],
)
def test_converge_still_dedupes_when_entries_do_not_tell_candidates_apart(doc_b: str, entry_a: str, entry_b: str):
    a = _listed("a", "（十）甲品目", "5", entry=entry_a)
    b = _listed("b", "（十一）乙品目", "20", doc=doc_b, entry=entry_b)
    assert _kept_of_listed(a, b, _ENTRY_ACCESS) == ["a"]


def test_converge_without_entry_accessor_dedupes_as_before():
    a = _listed("a", "（十）甲品目", "5", entry="甲品目")
    b = _listed("b", "（十一）乙品目", "20", entry="乙品目")
    assert _kept_of_listed(a, b, _ACCESS) == ["a"]


# ── is_table_of_contents_chunk ──


def test_table_of_contents_needs_several_dotted_entries():
    assert is_table_of_contents_chunk("第一章 緒論....1\n第二章 方法 . . . . 5\n附錄…………iii")
    assert not is_table_of_contents_chunk("第一章 緒論....1\n內文提到……但沒有頁碼。")


def test_table_of_contents_min_entries_is_overridable():
    two_entries = "第一章 緒論....1\n第二章 方法 . . . . 5"
    assert not is_table_of_contents_chunk(two_entries)
    assert is_table_of_contents_chunk(two_entries, min_entries=2)
