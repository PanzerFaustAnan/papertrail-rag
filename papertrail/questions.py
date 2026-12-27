"""The question set: 100 questions with known answers, to measure the system.

eval/questions.jsonl holds one question per line, of four types:

- text:         one paper, answered by a sentence in its text
- table:        one paper, answered by a table row or a figure caption
- cross:        compares two papers, so it needs a passage from each
- unanswerable: sounds reasonable, but the papers don't say. The right
                answer is "not found in these papers"

Every answerable question has gold evidence: which paper, which page, and a
short quote that supports the answer. A chunk "has the answer" when it
contains the quote. That lets code score search (commit 6) without anyone
judging results by hand.

Run it:  python -m papertrail.questions          (check everything)
         python -m papertrail.questions --show dev
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from papertrail.chunk import CONFIGS, chunks_path, load_chunks
from papertrail.corpus import ROOT, load_manifest
from papertrail.parse import PARSED_DIR, REFERENCE, load_blocks

QUESTIONS = ROOT / "eval" / "questions.jsonl"

TYPES = {"text": 55, "table": 15, "cross": 15, "unanswerable": 15}
SPLITS = {"dev": 30, "test": 70}
MAX_QUOTE_WORDS = 14


@dataclass(frozen=True)
class Evidence:
    paper_id: str
    page: int                  # page in the PDF, 1-based
    quotes: tuple[str, ...]    # any one of these supports the answer


@dataclass(frozen=True)
class Question:
    id: str
    split: str                 # dev or test
    type: str                  # one of TYPES
    question: str
    answer: str                # "" for unanswerable
    evidence: tuple[Evidence, ...] = ()
    # Unanswerable only: words that would appear if the answer were there,
    # and the paper they must be absent from ("" = all 50 papers).
    absent_from: str = ""
    absent_terms: tuple[str, ...] = field(default=())


def load_questions(split: str | None = None, path: Path = QUESTIONS) -> list[Question]:
    """Read the question set, or only one split of it."""
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["evidence"] = tuple(
                Evidence(e["paper_id"], e["page"], tuple(e["quotes"])) for e in row.get("evidence", [])
            )
            row["absent_terms"] = tuple(row.get("absent_terms", []))
            questions.append(Question(**row))
    return [q for q in questions if split is None or q.split == split]


def squeeze(text: str) -> str:
    """Only the letters and digits, in lowercase.

    The two parsers write the same sentence with different spaces, hyphens,
    line breaks and table separators. Without those, "seg-\\nmentation" and
    "segmentation" are equal, so neither parser is favoured.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if c.isalnum())


def contains_quote(text: str, evidence: Evidence) -> bool:
    """Does this text hold one of the evidence's quotes?"""
    squeezed = squeeze(text)
    return any(squeeze(quote) in squeezed for quote in evidence.quotes)


# ---------------------------------------------------------------- checks

def check_evidence(questions: list[Question]) -> list[str]:
    """Every gold quote must be in the parsed paper, whichever parser read it,
    and on the page I say (the next page is fine if a sentence runs over)."""
    problems = []
    cache = {}
    for q in questions:
        for e in q.evidence:
            for parser in ("naive", "layout"):
                key = (parser, e.paper_id)
                if key not in cache:
                    cache[key] = [b for b in load_blocks(PARSED_DIR / parser / f"{e.paper_id}.jsonl")
                                  if b.kind != REFERENCE]
                page_text = "".join(b.text for b in cache[key] if b.page in (e.page, e.page + 1))
                for quote in e.quotes[:1]:
                    if squeeze(quote) not in squeeze(page_text):
                        problems.append(f"{q.id}: quote not on page {e.page} ({parser}): {quote}")
                whole = squeeze("".join(b.text for b in cache[key]))
                for quote in e.quotes[1:]:
                    if squeeze(quote) not in whole:
                        problems.append(f"{q.id}: alternative quote not found ({parser}): {quote}")
    return problems


def check_absent(questions: list[Question]) -> list[str]:
    """For unanswerable questions, the give-away words must not be there."""
    problems = []
    texts = {}
    for paper in load_manifest():
        blocks = load_blocks(PARSED_DIR / "layout" / f"{paper.arxiv_id}.jsonl")
        texts[paper.arxiv_id] = " ".join(b.text for b in blocks if b.kind != REFERENCE).lower()
    for q in questions:
        if q.type != "unanswerable":
            continue
        papers = [q.absent_from] if q.absent_from else list(texts)
        for term in q.absent_terms:
            found = [p for p in papers if term.lower() in texts[p]]
            if found:
                problems.append(f"{q.id}: '{term}' does appear in {found}")
    return problems


def chunk_coverage(questions: list[Question]) -> dict[str, tuple[int, int]]:
    """For each chunk set: how many gold passages are whole inside at least
    one chunk. A passage that no chunk holds can never be found by search."""
    coverage = {}
    evidence = [e for q in questions for e in q.evidence]
    for parser, strategy in CONFIGS:
        path = chunks_path(parser, strategy)
        if not path.exists():
            continue
        by_paper: dict[str, list[str]] = {}
        for chunk in load_chunks(path):
            by_paper.setdefault(chunk.paper_id, []).append(squeeze(chunk.text))
        held = sum(
            any(squeeze(quote) in text for text in by_paper[e.paper_id] for quote in e.quotes)
            for e in evidence
        )
        coverage[f"{parser}-{strategy}"] = (held, len(evidence))
    return coverage


COMMON = set("a an and are as at be by did do does for from how if in into is it its many much of on or per "
             "than that the their they this to was were what when which who why with".split())


def word_overlap(q: Question) -> float:
    """Share of the question's content words that are also in its gold quotes.
    High overlap would make keyword search look better than it really is."""
    words = {w for w in re.findall(r"[a-z0-9]+", q.question.lower()) if w not in COMMON}
    quoted = set(re.findall(r"[a-z0-9]+", " ".join(e.quotes[0] for e in q.evidence).lower()))
    return len(words & quoted) / len(words)


def show(questions: list[Question]) -> None:
    names = {p.arxiv_id: p.short_name for p in load_manifest()}
    for q in questions:
        print(f"\n{q.id}  [{q.type}]  {q.question}\n   answer: {q.answer or 'not found in these papers'}")
        for e in q.evidence:
            print(f"   {names[e.paper_id]}, page {e.page}: \"{e.quotes[0]}\"")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the question set against the parsed papers.")
    parser.add_argument("--show", choices=[*SPLITS], help="print the questions of one split")
    args = parser.parse_args()
    questions = load_questions()
    if args.show:
        show([q for q in questions if q.split == args.show])
        return 0
    if not (PARSED_DIR / "naive").exists() or not (PARSED_DIR / "layout").exists():
        print("Parsed papers are missing. Run: python -m papertrail.parse")
        return 1

    for split in SPLITS:
        kinds = Counter(q.type for q in questions if q.split == split)
        print(f"{split:<5} {sum(kinds.values()):3} questions  " + "  ".join(f"{t} {kinds[t]}" for t in TYPES))
    papers = {e.paper_id for q in questions for e in q.evidence}
    print(f"papers used as evidence: {len(papers)} of {len(load_manifest())}")
    answerable = [q for q in questions if q.evidence]
    print(f"question words also in the gold quote: {sum(map(word_overlap, answerable)) / len(answerable):.0%} on average")

    problems = check_evidence(questions) + check_absent(questions)
    print(f"\ngold quotes and absent words: {'all OK' if not problems else f'{len(problems)} PROBLEMS'}")
    for problem in problems:
        print("  ", problem)
    for name, (held, total) in chunk_coverage(questions).items():
        print(f"gold passages whole inside one chunk, {name:<18} {held}/{total}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
