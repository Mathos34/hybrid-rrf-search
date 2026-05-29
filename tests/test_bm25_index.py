"""Unit tests for the BM25 tokenizer and the in-memory index."""
from src.bm25_index import BM25Index, tokenize
from src.data import Doc


def test_tokenize_lowercases_and_extracts_alnum_words():
    out = tokenize("Hello, World! 42 things-here.")
    assert out == ["hello", "world", "things-here"]


def test_tokenize_handles_empty_and_punctuation():
    assert tokenize("") == []
    assert tokenize("...,;:!?") == []


def test_tokenize_keeps_intra_word_hyphen_and_underscore():
    assert tokenize("scikit-learn and gpt_4 are tools") == [
        "scikit-learn",
        "and",
        "gpt_4",
        "are",
        "tools",
    ]


def _toy_corpus() -> list[Doc]:
    return [
        Doc(id="a", title="Cats and dogs", abstract="A study of pet behavior."),
        Doc(id="b", title="Transformers in vision", abstract="Self attention for images."),
        Doc(id="c", title="Self-attention basics", abstract="Mechanism for transformers."),
    ]


def test_bm25_returns_at_most_k_results():
    idx = BM25Index(_toy_corpus())
    assert len(idx.search("transformer", k=2)) == 2
    assert len(idx.search("transformer", k=10)) == 3


def test_bm25_prefers_document_with_more_query_term_hits():
    idx = BM25Index(_toy_corpus())
    top = idx.search("transformers attention", k=3)
    top_ids = [i for i, _ in top]
    assert top_ids[0] in (1, 2)


def test_bm25_scores_are_nonincreasing_in_returned_order():
    idx = BM25Index(_toy_corpus())
    top = idx.search("self attention", k=3)
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)
