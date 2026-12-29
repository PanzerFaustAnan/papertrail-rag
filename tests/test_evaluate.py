"""Checks on the scoring. Small made-up results, so the right numbers can be worked out by hand."""
import csv
import sys

import numpy as np
import pytest

from papertrail import evaluate
from papertrail.chunk import Chunk
from papertrail.evaluate import (
    bootstrap_difference,
    hit_rate,
    mean_reciprocal_rank,
    question_rank,
    save_ranks,
    tokens_until,
)
from papertrail.questions import Evidence, Question
from papertrail.search import ExactIndex, Hit


def hits(*chunks: tuple[str, str]) -> list[Hit]:
    """Results in this order, from (paper, text) pairs. Every chunk is 100 tokens."""
    return [Hit(i, 1 - i / 100, Chunk(f"{paper}#{i}", paper, paper, "", [1, 1], "text", text, "", 100))
            for i, (paper, text) in enumerate(chunks, start=1)]


def question(*evidence: Evidence, type: str = "text") -> Question:
    return Question("q1", "dev", type, "How long?", "70 epochs", evidence)


SEVENTY = Evidence("A", 1, ("trained for 70 epochs", "seventy epochs"))
EIGHTY = Evidence("B", 1, ("trained for 80 epochs",))


# ---------------------------------------------------------------- one question

def test_rank_is_the_first_chunk_with_any_gold_quote():
    found = hits(("A", "nothing"), ("A", "seventy epochs"), ("A", "trained for 70 epochs"))
    assert question_rank(question(SEVENTY), found) == 2


def test_the_right_words_in_the_wrong_paper_do_not_count():
    assert question_rank(question(SEVENTY), hits(("B", "trained for 70 epochs"))) is None


def test_cross_question_needs_both_papers():
    q = question(SEVENTY, EIGHTY, type="cross")
    first, second = ("A", "trained for 70 epochs"), ("B", "trained for 80 epochs")
    assert question_rank(q, hits(first, ("C", "nothing"), second)) == 3
    assert question_rank(q, hits(first, ("C", "nothing"))) is None


def test_tokens_until():
    found = hits(("A", "x"), ("A", "y"), ("A", "z"))
    assert tokens_until(found, 2) == 200
    assert tokens_until(found, None) == float("inf")


# ---------------------------------------------------------------- all questions

def test_hit_rate_and_mrr():
    ranks = [1, 2, 10, None]
    assert hit_rate(ranks, 1) == 0.25
    assert hit_rate(ranks, 5) == 0.5
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 0.1) / 4)


def test_bootstrap_sees_a_large_change_and_doubts_a_small_one():
    mean, low, high = bootstrap_difference([0] * 25, [1] * 20 + [0] * 5)
    assert mean == pytest.approx(0.8) and low > 0.5
    mean, low, high = bootstrap_difference([0] * 25, [1] + [0] * 24)
    assert mean == pytest.approx(0.04) and low <= 0 <= high


def test_bootstrap_gives_the_same_answer_twice():
    before, after = [0, 1, 0, 1, 0], [1, 1, 0, 0, 1]
    assert bootstrap_difference(before, after) == bootstrap_difference(before, after)


def test_save_ranks_leaves_misses_empty(tmp_path):
    save_ranks(tmp_path / "r.csv", [question(SEVENTY)], {"one": [3], "two": [None]})
    with open(tmp_path / "r.csv", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [{"question_id": "q1", "type": "text", "one": "3", "two": ""}]


# ---------------------------------------------------------------- the whole run

def test_full_run_with_a_perfect_and_a_blind_index(tmp_path, monkeypatch, capsys):
    """Three questions; the "structured" set ranks every answer first, the others never find one."""
    texts = ["trained for 70 epochs", "trained for 80 epochs", "nothing"]
    chunks = [h.chunk for h in hits(("A", texts[0]), ("B", texts[1]), ("C", texts[2]))]
    asked = [question(SEVENTY), question(EIGHTY), question(SEVENTY, EIGHTY, type="cross")]
    towards_answers = np.array([1, 1, 0])

    class FakeEmbedder:
        def question(self, text):
            return towards_answers

    def fake_load(name):
        if name == "layout-structured":
            return ExactIndex(chunks, np.eye(3))
        return ExactIndex(chunks[2:], np.eye(3)[2:])

    monkeypatch.setattr(evaluate, "load_questions", lambda split: asked)
    monkeypatch.setattr(evaluate, "Embedder", FakeEmbedder)
    monkeypatch.setattr(evaluate.ExactIndex, "load", staticmethod(fake_load))
    monkeypatch.setattr(evaluate, "set_path", lambda s: tmp_path)
    monkeypatch.setattr(evaluate, "embeddings_path", lambda s: tmp_path)
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path / "results.csv")
    monkeypatch.setattr(sys, "argv", ["evaluate"])

    assert evaluate.main() == 0
    printed = capsys.readouterr().out
    assert "3 dev questions" in printed and "careful chunking" in printed
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert [r["layout-structured"] for r in rows] == ["1", "2", "2"]
    assert [r["naive-fixed"] for r in rows] == ["", "", ""]
