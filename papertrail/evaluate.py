"""Measure how well search finds the passages that answer the questions.

Each dev question is asked on every chunk set. A chunk is right when it comes
from the right paper and contains a gold quote (questions.py). A question's
rank is the position where everything it needs has been found: a cross-paper
question needs a passage from both papers, so the later one counts.

- hit@k:  share of questions answered within the first k chunks
- MRR:    average of 1/rank (1st = 1, 2nd = 0.5, ..., not found = 0)

Run it:  python -m papertrail.evaluate
         python -m papertrail.evaluate --misses layout-structured
Output:  eval/results/exact-dev.csv, the rank of every question on every set
"""
import argparse
import csv
import sys
import textwrap
from pathlib import Path

import numpy as np

from papertrail.corpus import ROOT, load_manifest
from papertrail.embed import CHUNK_SETS, Embedder, embeddings_path, set_path
from papertrail.questions import TYPES, Question, contains_quote, load_questions
from papertrail.search import ExactIndex, Hit, print_hits

RESULTS = ROOT / "eval" / "results" / "exact-dev.csv"

DEPTH = 50              # how far down the list to look
KS = (1, 5, 20)
TOKEN_BUDGET = 1500     # five full-size chunks
RESAMPLES = 10_000

# Each pair differs in one thing only.
COMPARISONS = {
    "careful parsing": ("naive-fixed", "layout-fixed"),
    "careful chunking": ("layout-fixed", "layout-structured"),
}


# ---------------------------------------------------------------- one question

def question_rank(question: Question, hits: list[Hit]) -> int | None:
    """Where the last needed passage appears, or None if one is missing."""
    ranks = []
    for evidence in question.evidence:
        found = [h.rank for h in hits
                 if h.chunk.paper_id == evidence.paper_id and contains_quote(h.chunk.text, evidence)]
        if not found:
            return None
        ranks.append(min(found))
    return max(ranks)


def tokens_until(hits: list[Hit], rank: int | None) -> float:
    """Tokens in the chunks from the first one down to this rank."""
    return float("inf") if rank is None else sum(h.chunk.tokens for h in hits[:rank])


# ---------------------------------------------------------------- all questions

def hit_rate(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def bootstrap_difference(before: list[float], after: list[float], seed: int = 0) -> tuple[float, float, float]:
    """Mean change per question, and the range that holds 95% of the changes
    seen when the questions are redrawn at random, with repeats, many times.

    Both scores of a question stay together, so an easy question is easy for
    both sides. If the range includes 0, the change could be luck.
    """
    change = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(change), size=(RESAMPLES, len(change)))
    low, high = np.percentile(change[draws].mean(axis=1), [2.5, 97.5])
    return float(change.mean()), float(low), float(high)


# ---------------------------------------------------------------- output

def print_table(questions: list[Question], ranks: dict[str, list], tokens: dict[str, list],
                top5_tokens: dict[str, float]) -> None:
    print(f"\n{'':<18}" + "".join(f"{f'hit@{k}':>8}" for k in KS)
          + f"{'MRR':>8}{f'hit in {TOKEN_BUDGET:,} tokens':>22}{'tokens in top 5':>18}")
    for name, r in ranks.items():
        within = sum(t <= TOKEN_BUDGET for t in tokens[name]) / len(r)
        print(f"{name:<18}" + "".join(f"{hit_rate(r, k):>8.0%}" for k in KS)
              + f"{mean_reciprocal_rank(r):>8.2f}{within:>22.0%}{top5_tokens[name]:>18,.0f}")

    kinds = [t for t in TYPES if any(q.type == t for q in questions)]
    print("\nfound in the top 5, by question type")
    print(f"{'':<18}" + "".join(f"{kind:>10}" for kind in kinds))
    for name, r in ranks.items():
        cells = []
        for kind in kinds:
            of_kind = [rank for q, rank in zip(questions, r) if q.type == kind]
            cells.append(f"{sum(x is not None and x <= 5 for x in of_kind)}/{len(of_kind)}")
        print(f"{name:<18}" + "".join(f"{cell:>10}" for cell in cells))


def print_comparisons(ranks: dict[str, list], tokens: dict[str, list]) -> None:
    print("\nwhat each step adds [95% range]")
    for label, (before, after) in COMPARISONS.items():
        scores = {
            "hit@5": [[float(r is not None and r <= 5) for r in ranks[s]] for s in (before, after)],
            "MRR": [[1 / r if r else 0.0 for r in ranks[s]] for s in (before, after)],
            f"hit in {TOKEN_BUDGET:,} tokens": [[float(t <= TOKEN_BUDGET) for t in tokens[s]] for s in (before, after)],
        }
        print(f"{label}: {before} -> {after}")
        for metric, (old, new) in scores.items():
            mean, low, high = bootstrap_difference(old, new)
            verdict = "could be luck" if low <= 0 <= high else "unlikely to be luck"
            print(f"   {metric:<20} {mean:+.2f} [{low:+.2f}, {high:+.2f}]  {verdict}")


def print_misses(questions: list[Question], hits: list[list[Hit]], ranks: list[int | None]) -> None:
    names = {p.arxiv_id: p.short_name for p in load_manifest()}
    for q, found, rank in zip(questions, hits, ranks):
        if rank is not None and rank <= 5:
            continue
        print(f"\n{'=' * 100}\n{q.id} [{q.type}] {q.question}")
        print(textwrap.fill(f"answer: {q.answer}", 100))
        for e in q.evidence:
            print(f"gold: {names[e.paper_id]}, page {e.page}: \"{e.quotes[0]}\"")
        print(f"rank: {rank or f'not in the first {DEPTH}'}")
        print_hits(found[:5])


def save_ranks(path: Path, questions: list[Question], ranks: dict[str, list]) -> None:
    """One row per question. An empty cell means not found."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["question_id", "type", *ranks])
        for i, q in enumerate(questions):
            writer.writerow([q.id, q.type, *(r[i] for r in ranks.values())])


def main() -> int:
    parser = argparse.ArgumentParser(description="Score search on the dev questions.")
    parser.add_argument("--misses", choices=CHUNK_SETS, metavar="SET",
                        help="show the questions this set does not answer in its top 5, and what it found")
    args = parser.parse_args()

    for path, command in [(set_path(s), "chunk") for s in CHUNK_SETS] + [(embeddings_path(s), "embed") for s in CHUNK_SETS]:
        if not path.exists():
            print(f"{path} is missing. Run: python -m papertrail.{command}")
            return 1

    questions = [q for q in load_questions("dev") if q.evidence]    # unanswerable ones have nothing to find
    embedder = Embedder()
    vectors = [embedder.question(q.question) for q in questions]

    if args.misses:
        index = ExactIndex.load(args.misses)
        hits = [index.search(v, DEPTH) for v in vectors]
        print_misses(questions, hits, [question_rank(q, h) for q, h in zip(questions, hits)])
        return 0

    ranks, tokens, top5_tokens = {}, {}, {}
    for name in CHUNK_SETS:
        index = ExactIndex.load(name)
        hits = [index.search(v, DEPTH) for v in vectors]
        ranks[name] = [question_rank(q, h) for q, h in zip(questions, hits)]
        tokens[name] = [tokens_until(h, r) for h, r in zip(hits, ranks[name])]
        top5_tokens[name] = float(np.mean([sum(x.chunk.tokens for x in h[:5]) for h in hits]))

    print(f"\n{len(questions)} dev questions with an answer in the papers")
    print_table(questions, ranks, tokens, top5_tokens)
    print_comparisons(ranks, tokens)
    save_ranks(RESULTS, questions, ranks)
    print(f"\nSaved to {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
