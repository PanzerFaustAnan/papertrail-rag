"""Checks on the question set. They need no parsed papers, so they run anywhere;
`python -m papertrail.questions` does the full check against the papers."""
from collections import Counter

import pytest

from papertrail import questions as module
from papertrail.corpus import load_manifest
from papertrail.parse import Block, save_blocks
from papertrail.questions import (
    MAX_QUOTE_WORDS,
    SPLITS,
    TYPES,
    Evidence,
    Question,
    check_evidence,
    contains_quote,
    load_questions,
    squeeze,
    word_overlap,
)

questions = load_questions()
answerable = [q for q in questions if q.type != "unanswerable"]


# ---------------------------------------------------------------- the set itself

def test_counts_per_type_and_split():
    assert Counter(q.type for q in questions) == TYPES
    assert Counter(q.split for q in questions) == SPLITS


def test_ids_and_questions_are_unique():
    assert len({q.id for q in questions}) == len(questions)
    assert len({q.question for q in questions}) == len(questions)


def test_answerable_questions_have_an_answer_and_enough_evidence():
    for q in answerable:
        papers = {e.paper_id for e in q.evidence}
        assert q.answer, q.id
        assert len(papers) == (2 if q.type == "cross" else 1), q.id


def test_unanswerable_questions_have_no_answer_and_say_what_is_absent():
    for q in questions:
        if q.type == "unanswerable":
            assert not q.answer and not q.evidence and q.absent_terms, q.id


def test_evidence_points_to_papers_in_the_manifest():
    known = {p.arxiv_id for p in load_manifest()}
    assert {e.paper_id for q in answerable for e in q.evidence} <= known
    assert {q.absent_from for q in questions if q.absent_from} <= known


def test_quotes_are_short():
    # Short quotes fit whole inside one chunk, even where a fixed chunk is cut.
    # Table cells are split by "|", which isn't a word.
    for q in answerable:
        for e in q.evidence:
            for quote in e.quotes:
                assert len(quote.replace("|", " ").split()) <= MAX_QUOTE_WORDS, (q.id, quote)


def test_no_gold_passage_is_shared_between_dev_and_test():
    # Otherwise tuning on dev would quietly tune on test too.
    def quotes(split):
        return {squeeze(quote) for q in questions if q.split == split for e in q.evidence for quote in e.quotes}
    assert quotes("dev") & quotes("test") == set()


def test_questions_do_not_copy_their_passage():
    assert sum(word_overlap(q) for q in answerable) / len(answerable) < 0.25


# ---------------------------------------------------------------- the checking code

def test_squeeze_makes_both_parsers_equal():
    assert squeeze("seg-\nmentation of 1,082 scans") == squeeze("segmentation of 1082 scans")
    assert squeeze("SynthSeg | 0.88") == squeeze("SynthSeg 0.88")
    assert squeeze("aﬃne") == "affine"


def test_contains_quote_accepts_any_of_the_quotes():
    e = Evidence("p", 1, ("trained for 70 epochs", "seventy epochs"))
    assert contains_quote("It was trained for\n70 epochs.", e)
    assert contains_quote("We use seventy epochs.", e)
    assert not contains_quote("It was trained for 7 epochs.", e)


@pytest.mark.parametrize("quote, problems", [("trained for 70 epochs", 0), ("trained for 80 epochs", 2)])
def test_check_evidence_catches_a_wrong_quote(tmp_path, monkeypatch, quote, problems):
    monkeypatch.setattr(module, "PARSED_DIR", tmp_path)
    for parser in ("naive", "layout"):
        save_blocks([Block("p", 3, 0, "paragraph", "", "It was trained for 70 epochs.")], tmp_path / parser / "p.jsonl")
    q = Question("q1", "dev", "text", "How long?", "70 epochs", (Evidence("p", 3, (quote,)),))
    assert len(check_evidence([q])) == problems      # one per parser


def test_load_one_split():
    assert len(load_questions("dev")) == SPLITS["dev"]
