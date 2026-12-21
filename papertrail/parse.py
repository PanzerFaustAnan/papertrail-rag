"""Turn each PDF into labelled text blocks in reading order.

A PDF does not store "paragraphs in order". It stores pieces of text, each
with a position on the page. Read naively, a two-column paper comes out with
the columns mixed up, the running header repeated on every page, equations
broken into fragments, and words split by hyphens at line ends.

Two methods, so I can measure the difference later (commit 6):

- naive:  pypdf's page.extract_text(): one block of raw text per page.
- layout: PyMuPDF's layout model (pymupdf4llm) finds the boxes on each page
          and says what each one is (text, section header, caption, formula,
          table, picture, page header...), already in reading order. My code
          then drops what isn't content, cleans the text, turns tables into
          rows, and marks the reference list.

I first wrote my own rules for the layout method (columns by x position,
headings by font size). Equations and text inside figures kept breaking
them, so I switched to the layout model and kept the rules that still help.

Run it:  python -m papertrail.parse            (both methods, all 50 papers)
Output:  data/parsed/<method>/<arxiv_id>.jsonl  one JSON line per block
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf4llm
from pypdf import PdfReader

from papertrail.corpus import PDF_DIR, ROOT, load_manifest

PARSED_DIR = ROOT / "data" / "parsed"

# The labels my blocks can have.
PARAGRAPH = "paragraph"
HEADING = "heading"
CAPTION = "caption"
EQUATION = "equation"
TABLE = "table"
FOOTNOTE = "footnote"
REFERENCE = "reference"

# How the layout model's box classes map to my labels.
# None = not content, drop it.
BOX_KIND = {
    "text": PARAGRAPH,
    "list-item": PARAGRAPH,
    "section-header": HEADING,
    "title": HEADING,
    "caption": CAPTION,
    "formula": EQUATION,
    "table": TABLE,
    "footnote": FOOTNOTE,
    "picture": None,       # an image; any text inside it is figure labels
    "page-header": None,   # running header, e.g. "Billot et al. / Medical Image Analysis"
    "page-footer": None,   # page numbers
}

REFERENCES_HEADING = re.compile(r"^(\d+\.?\s*)?(references|bibliography|literature cited)$", re.IGNORECASE)
ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}v\d+")   # the ID printed sideways in the margin


@dataclass
class Block:
    paper_id: str
    page: int        # 1-based, as shown in a PDF viewer
    order: int       # position in reading order across the whole paper
    kind: str        # one of the labels above
    section: str     # the last heading before this block
    text: str


# ---------------------------------------------------------------- text clean-up

def clean_text(text: str) -> str:
    """Make extracted text plain and searchable."""
    # NFKC turns typographic ligatures into normal letters: "ﬁ" -> "fi".
    text = unicodedata.normalize("NFKC", text)
    # Rejoin words split across lines: "segmen-\ntation" -> "segmentation".
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    # A capital or digit after the line break means a real hyphen: the name
    # "U-\nNet" becomes "U-Net", not "UNet" and not "U- Net".
    text = re.sub(r"(\w)-\n(?=[A-Z0-9])", r"\1-", text)
    # Any other line break inside a block is just the end of a printed line.
    text = text.replace("\n", " ")
    # Justified text leaves runs of spaces; keep one.
    return re.sub(r"\s+", " ", text).strip()


def table_to_text(rows: list[list]) -> str:
    """A table as plain text, one row per line, cells separated by " | ".
    Kept as plain text (not Markdown) so quotes from it can be matched later."""
    lines = []
    for row in rows:
        cells = [clean_text(str(c)) if c is not None else "" for c in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


# ---------------------------------------------------------------- layout method

def join_spans(spans: list[dict]) -> str:
    """Join the pieces of one printed line.

    In justified text, the PDF often stores every word as its own piece with
    no space character between them; the gap is only visual. So I look at
    the positions: a gap wider than 15% of the font size is a space. A
    subscript (the "aff" in φ_aff) sits right against its letter and stays
    attached.
    """
    text, previous_end = "", None
    for span in spans:
        x0, x1 = span["bbox"][0], span["bbox"][2]
        if previous_end is not None and x0 - previous_end > 0.15 * span["size"]:
            text += " "
        text += span["text"]
        previous_end = x1
    return text


def box_text(box: dict) -> str:
    # Lines are joined with a line break; clean_text() turns those into
    # spaces and rejoins hyphenated words.
    lines = [join_spans(line["spans"]) for line in box["textlines"] or []]
    return clean_text("\n".join(lines))


def parse_layout(pdf_path: Path, paper_id: str) -> list[Block]:
    # use_ocr=False: arXiv PDFs already contain real text. OCR (reading text
    # from pixels) would only slow things down and add errors.
    doc = json.loads(pymupdf4llm.to_json(str(pdf_path), use_ocr=False))

    blocks, section, in_references = [], "", False
    for page in doc["pages"]:
        for box in page["boxes"]:
            kind = BOX_KIND.get(box["boxclass"], PARAGRAPH)
            if kind is None:
                continue
            if kind == TABLE and box.get("table"):
                text = table_to_text(box["table"]["extract"])
            else:
                text = box_text(box)
            if not text or ARXIV_STAMP.match(text):
                continue

            if kind == HEADING:
                # The reference list starts at its heading and ends at the
                # next heading (an appendix, or "Author contributions").
                in_references = bool(REFERENCES_HEADING.match(text))
                section = text
            elif in_references:
                kind = REFERENCE

            blocks.append(Block(paper_id, page["page_number"], len(blocks), kind, section, text))
    return blocks


# ---------------------------------------------------------------- naive method

def parse_naive(pdf_path: Path, paper_id: str) -> list[Block]:
    """The simplest possible reading: one block of raw text per page."""
    reader = PdfReader(pdf_path)
    blocks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append(Block(paper_id, page_number, len(blocks), PARAGRAPH, "", text))
    return blocks


METHODS = {"naive": parse_naive, "layout": parse_layout}


# ---------------------------------------------------------------- saving

def save_blocks(blocks: list[Block], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for block in blocks:
            f.write(json.dumps(asdict(block), ensure_ascii=False) + "\n")


def load_blocks(path: Path) -> list[Block]:
    with open(path, encoding="utf-8") as f:
        return [Block(**json.loads(line)) for line in f]


def compare() -> None:
    """Count, over all 50 papers, the problems the naive method leaves in."""
    ligatures = re.compile("[\ufb00-\ufb06]")          # ﬀ ﬁ ﬂ ﬃ ﬄ ...
    split_words = re.compile(r"[a-z]-\n[a-z]")          # "segmen-\ntation"
    totals = Counter()
    kinds = Counter()

    for paper in load_manifest():
        naive = load_blocks(PARSED_DIR / "naive" / f"{paper.arxiv_id}.jsonl")
        layout = load_blocks(PARSED_DIR / "layout" / f"{paper.arxiv_id}.jsonl")

        # A running header: the same first line (numbers ignored) on at least
        # 30% of a paper's pages.
        first_lines = Counter(re.sub(r"\d+", "#", b.text.splitlines()[0].strip().lower()) for b in naive)
        totals["naive pages starting with a running header or page number"] += sum(
            n for line, n in first_lines.items() if n >= max(2, 0.3 * len(naive)) or line == "#"
        )
        for b in naive:
            totals["naive ligature characters"] += len(ligatures.findall(b.text))
            totals["naive words split by a line-end hyphen"] += len(split_words.findall(b.text))
            totals["naive characters"] += len(b.text)
        for b in layout:
            kinds[b.kind] += 1
            totals["layout characters"] += len(b.text)
            totals["layout characters in the reference list"] += len(b.text) if b.kind == REFERENCE else 0

    for name, value in totals.items():
        print(f"{name:<62} {value:>10,}")
    share = totals["layout characters in the reference list"] / totals["layout characters"]
    print(f"{'share of layout text that is the reference list':<62} {share:>10.1%}")
    print("layout blocks by label:", dict(kinds.most_common()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse every downloaded PDF into text blocks.")
    parser.add_argument("--method", choices=[*METHODS, "both"], default="both")
    parser.add_argument("--compare", action="store_true", help="only print naive vs layout counts")
    args = parser.parse_args()
    if args.compare:
        compare()
        return 0
    methods = list(METHODS) if args.method == "both" else [args.method]

    papers = load_manifest()
    missing = [p.arxiv_id for p in papers if not (PDF_DIR / p.filename).exists()]
    if missing:
        print(f"{len(missing)} PDFs are missing. Run: python -m papertrail.corpus")
        return 1

    for method in methods:
        print(f"\n== {method} ==")
        started = time.perf_counter()
        for n, paper in enumerate(papers, start=1):
            target = PARSED_DIR / method / f"{paper.arxiv_id}.jsonl"
            if target.exists():                       # safe to re-run, like the download
                print(f"[{n:2}/{len(papers)}] {paper.short_name:<28} skipped")
                continue
            blocks = METHODS[method](PDF_DIR / paper.filename, paper.arxiv_id)
            save_blocks(blocks, target)
            kinds = Counter(b.kind for b in blocks)
            print(f"[{n:2}/{len(papers)}] {paper.short_name:<28} {len(blocks):4} blocks  "
                  + "  ".join(f"{k} {kinds[k]}" for k in (HEADING, CAPTION, EQUATION, TABLE, REFERENCE)))
        print(f"{method}: {time.perf_counter() - started:.0f} s")
    print(f"\nSaved to {PARSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
