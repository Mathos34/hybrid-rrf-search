"""Unit tests for Reciprocal Rank Fusion."""
import math

from src.rrf import reciprocal_rank_fusion


def test_single_ranker_preserves_order():
    ranking = [(10, 5.0), (20, 4.0), (30, 3.0), (40, 2.0)]
    out = reciprocal_rank_fusion([ranking], k=60, top_k=4)
    assert [doc_id for doc_id, _ in out] == [10, 20, 30, 40]


def test_identical_rankers_double_the_score():
    ranking = [(1, 9.0), (2, 8.0), (3, 7.0)]
    out_one = reciprocal_rank_fusion([ranking], k=60, top_k=3)
    out_two = reciprocal_rank_fusion([ranking, ranking], k=60, top_k=3)
    assert [doc for doc, _ in out_one] == [doc for doc, _ in out_two]
    for (_, s1), (_, s2) in zip(out_one, out_two, strict=True):
        assert math.isclose(s2, 2 * s1, rel_tol=1e-9)


def test_disjoint_rankings_keep_both_top_items_high():
    r1 = [(1, 5.0), (2, 4.0)]
    r2 = [(3, 5.0), (4, 4.0)]
    out = reciprocal_rank_fusion([r1, r2], k=60, top_k=4)
    top2 = {doc for doc, _ in out[:2]}
    assert top2 == {1, 3}


def test_top_k_truncates_output():
    ranking = [(i, float(100 - i)) for i in range(20)]
    out = reciprocal_rank_fusion([ranking], k=60, top_k=5)
    assert len(out) == 5


def test_k_constant_affects_score_but_not_order_for_single_ranker():
    ranking = [(1, 9.0), (2, 8.0), (3, 7.0)]
    out_low = reciprocal_rank_fusion([ranking], k=1, top_k=3)
    out_high = reciprocal_rank_fusion([ranking], k=1000, top_k=3)
    assert [d for d, _ in out_low] == [d for d, _ in out_high]
    assert out_low[0][1] > out_high[0][1]


def test_fusion_promotes_doc_present_in_both():
    r1 = [(10, 9.0), (20, 8.0), (30, 7.0), (40, 6.0)]
    r2 = [(40, 9.0), (10, 8.0), (50, 7.0), (60, 6.0)]
    out = reciprocal_rank_fusion([r1, r2], k=60, top_k=3)
    top_ids = [d for d, _ in out]
    assert 10 in top_ids[:2]
    assert 40 in top_ids[:2]
