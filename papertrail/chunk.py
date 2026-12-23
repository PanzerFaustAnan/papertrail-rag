"""Cut the parsed papers into chunks: the pieces that search will return.

Search never returns a whole paper. It returns a few chunks, and the LLM
only sees those. So a chunk has to be small enough to be about one thing,
and big enough to make sense on its own.

Chunk sizes are counted in the embedding model's own tokens (commit 5 uses
BAAI/bge-small-en-v1.5). That model reads at most 512 tokens; anything after
that is cut off without a warning. Counting words or characters instead
would let some chunks silently lose their ending.

Two strategies, so commit 6 can measure the difference:

- fixed:      all of a paper's text in one long string, cut every `size`
              tokens, with `overlap` tokens repeated between neighbours.
              Ignores sections, tables and captions.
- structured: follows the paper's structure. A chunk never crosses a
              section heading. Tables, captions and footnotes are chunks of
              their own.
              Paragraphs are packed together up to `size` tokens; a long
              paragraph is split between sentences. Each chunk carries a
              header naming the paper and section, used when embedding.

Three combinations are built (naive text has no sections, so it only gets
the fixed strategy):

    naive  + fixed       the simplest possible pipeline (baseline)
    layout + fixed       careful parsing, simple chunking
    layout + structured  careful parsing, careful chunking

Run it:  python -m papertrail.chunk          (all three)
         python -m papertrail.chunk --stats  (sizes of what was built)
Output:  data/chunks/<parser>-<strategy>.jsonl, one chunk per line
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from papertrail.corpus import ROOT, load_manifest
from papertrail.parse import (
    CAPTION,
    FOOTNOTE,
    HEADING,
    PARSED_DIR,
    REFERENCE,
    TABLE,
    Block,
    load_blocks,
)

CHUNKS_DIR = ROOT / "data" / "chunks"

TOKENIZER_NAME = "BAAI/bge-small-en-v1.5"
MODEL_MAX_TOKENS = 512     # the embedding model reads no more than this

DEFAULT_SIZE = 300         # tokens per chunk, the same for both strategies
DEFAULT_OVERLAP = 50       # tokens repeated between neighbours (fixed only)

CONFIGS = [("naive", "fixed"), ("layout", "fixed"), ("layout", "structured")]

# Where a sentence ends: . ! or ? then a space, then a capital letter or a
# bracket. Not after common abbreviations that end with a full stop.
SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!et al\.)(?<!Fig\.)(?<!Eq\.)(?<!Tab\.)(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)\s+(?=[A-Z(\[])"
)


@dataclass
class Chunk:
    chunk_id: str      # "2107.09559v4#0012": paper and position
    paper_id: str
    paper: str         # short name from the manifest, e.g. "SynthSeg"
    section: str       # heading the chunk sits under ("" for fixed chunks)
    pages: list[int]   # first and last page the chunk comes from
    kind: str          # text, table, caption or footnote
    text: str          # exactly as in the parsed paper; quotes are checked against this
    header: str        # "SynthSeg | 3.1.2. Initial HR synthetic image", or ""
    tokens: int        # length of embed_text() in model tokens, special tokens included

    def embed_text(self) -> str:
        """What the embedding model reads: the header, then the text."""
        return f"{self.header}\n{self.text}" if self.header else self.text


# ---------------------------------------------------------------- tokens

def load_tokenizer():
    """The embedding model's tokenizer, downloaded once from Hugging Face."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(TOKENIZER_NAME)
    # Its saved settings cut every text at 512 tokens. To measure and cut
    # long texts myself, I need the full count.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(tokenizer, text: str) -> int:
    """Tokens the model will read, including its two special tokens."""
    return len(tokenizer.encode(text).ids)


def token_windows(tokenizer, text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Cut text every `size` tokens, stepping back `overlap` tokens each time.

    Returns (start, end) character positions, so every piece is an exact
    slice of the original text, never re-assembled from tokens.
    """
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    if not offsets:
        return []
    step = size - overlap
    windows = []
    for first in range(0, len(offsets), step):
        last = min(first + size, len(offsets)) - 1
        windows.append((offsets[first][0], offsets[last][1]))
        if last == len(offsets) - 1:
            break
    return windows


def split_sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text) if s]


def join_blocks(texts: list[str]) -> str:
    """Join consecutive blocks with a line break. A word split across a page
    or column break ("exper-" | "iment") is joined back into one word."""
    joined = ""
    for text in texts:
        if joined.endswith("-") and text[:1].islower():
            joined = joined[:-1] + text
        else:
            joined = f"{joined}\n{text}" if joined else text
    return joined


# ---------------------------------------------------------------- fixed strategy

def chunk_fixed(blocks: list[Block], paper: str, tokenizer,
                size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Glue the paper's text together and cut it every `size` tokens."""
    content = [b for b in blocks if b.kind not in (HEADING, REFERENCE)]
    if not content:
        return []

    # One long string, remembering where each block (and so each page) starts.
    pieces, spans, position = [], [], 0
    for b in content:
        pieces.append(b.text)
        spans.append((position, position + len(b.text), b.page))
        position += len(b.text) + 2                   # the "\n\n" joining blocks
    full_text = "\n\n".join(pieces)

    # Room for the model's two special tokens.
    windows = token_windows(tokenizer, full_text, size - 2, overlap)
    paper_id = content[0].paper_id
    chunks = []
    for n, (start, end) in enumerate(windows):
        pages = [page for s, e, page in spans if s < end and e > start]
        text = full_text[start:end]
        chunks.append(Chunk(
            chunk_id=f"{paper_id}#{n:04d}", paper_id=paper_id, paper=paper, section="",
            pages=[min(pages), max(pages)], kind="text", text=text, header="",
            tokens=count_tokens(tokenizer, text),
        ))
    return chunks


# ---------------------------------------------------------------- structured strategy

def split_long_text(tokenizer, text: str, header: str, size: int) -> list[str]:
    """Split one block that is too big for a chunk: between sentences where
    possible, between tokens when even one sentence is too long."""
    def fits(t: str) -> bool:
        return count_tokens(tokenizer, f"{header}\n{t}") <= size

    parts, current = [], ""
    for sentence in split_sentences(text):
        candidate = f"{current} {sentence}" if current else sentence
        if fits(candidate):
            current = candidate
            continue
        if current:
            parts.append(current)
        if fits(sentence):
            current = sentence
        else:
            # A "sentence" longer than a chunk: usually a long equation or a
            # run-on list. Fall back to cutting by tokens.
            room = size - count_tokens(tokenizer, header) - 2
            parts += [sentence[s:e] for s, e in token_windows(tokenizer, sentence, room, 0)]
            current = ""
    if current:
        parts.append(current)
    return parts


def split_table(tokenizer, text: str, header: str, size: int) -> list[str]:
    """A big table becomes several chunks of whole rows; each part repeats
    the first row (the column names) so it still makes sense alone."""
    rows = text.split("\n")
    column_names, parts, current = rows[0], [], [rows[0]]
    for row in rows[1:]:
        if count_tokens(tokenizer, header + "\n" + "\n".join(current + [row])) <= size:
            current.append(row)
        else:
            if len(current) > 1:
                parts.append("\n".join(current))
            current = [column_names, row]
    parts.append("\n".join(current))
    # A single row that is still too long is cut like any long text.
    return [p for part in parts for p in (
        [part] if count_tokens(tokenizer, f"{header}\n{part}") <= size
        else split_long_text(tokenizer, part, header, size)
    )]


def without_page_number(text: str) -> str:
    """ "2 A. Myronenko" -> "A. Myronenko". Only a number standing alone at
    the start or end goes; section numbers like "4.1.1." stay, so
    "4.1.1. Results" and "4.2.1. Results" remain different headings."""
    return re.sub(r"^\d+\s+|\s+\d+$", "", text)


def running_headings(blocks: list[Block]) -> set[str]:
    """Headings that come back on 3 or more pages, like "2 A. Myronenko",
    "3 A. Myronenko": a running header the layout model took for a section
    heading."""
    seen = Counter(without_page_number(b.text) for b in blocks if b.kind == HEADING)
    return {text for text, n in seen.items() if n >= 3}


def is_real_heading(text: str, running: set[str] = frozenset()) -> bool:
    """A section heading has at least one word (the layout model now and then
    labels a lone page number such as "6" as a heading) and is not a
    running header."""
    return bool(re.search(r"[A-Za-z]{2,}", text)) and without_page_number(text) not in running


def chunk_structured(blocks: list[Block], paper: str, tokenizer,
                     size: int = DEFAULT_SIZE) -> list[Chunk]:
    """Follow the paper's structure: sections, paragraphs, tables, captions."""
    chunks: list[Chunk] = []
    paper_id = blocks[0].paper_id if blocks else ""

    def header_for(section: str) -> str:
        return f"{paper} | {section}" if section else paper

    def add(text: str, kind: str, section: str, pages: list[int]) -> None:
        chunk = Chunk(
            chunk_id=f"{paper_id}#{len(chunks):04d}", paper_id=paper_id, paper=paper,
            section=section, pages=[min(pages), max(pages)], kind=kind, text=text,
            header=header_for(section), tokens=0,
        )
        chunk.tokens = count_tokens(tokenizer, chunk.embed_text())
        chunks.append(chunk)

    def add_standalone(text: str, kind: str, section: str, page: int) -> None:
        """A table, caption or footnote: a chunk of its own, split if too big."""
        header = header_for(section)
        if count_tokens(tokenizer, f"{header}\n{text}") <= size:
            add(text, kind, section, [page])
            return
        splitter = split_table if kind == "table" else split_long_text
        for part in splitter(tokenizer, text, header, size):
            add(part, kind, section, [page])

    running = running_headings(blocks)
    section = ""                 # the current section, from the last real heading
    pending: list[Block] = []    # paragraphs waiting to be packed into one chunk
    pending_section = ""

    def flush() -> None:
        if not pending:
            return
        header = header_for(pending_section)
        text = join_blocks([b.text for b in pending])
        pages = [b.page for b in pending]
        if count_tokens(tokenizer, f"{header}\n{text}") <= size:
            add(text, "text", pending_section, pages)
        else:
            for part in split_long_text(tokenizer, text, header, size):
                add(part, "text", pending_section, pages)
        pending.clear()

    for b in blocks:
        if b.kind == REFERENCE:
            continue
        if b.kind == HEADING:
            if is_real_heading(b.text, running):
                # A new section: the paragraphs before it are finished.
                # The heading's text lives on in the chunks' header.
                flush()
                section = b.text
            continue
        if b.kind in (TABLE, CAPTION, FOOTNOTE):
            # Figures, tables and footnotes are placed wherever they fit on
            # the page, often in the middle of a paragraph. They become their
            # own chunks WITHOUT ending the paragraph being packed, so the
            # paragraph isn't cut in two around them.
            kind = {TABLE: "table", CAPTION: "caption", FOOTNOTE: "footnote"}[b.kind]
            add_standalone(b.text, kind, section, b.page)
            continue

        # A paragraph or equation: pack it with the ones before it, as long
        # as they share a section and the result still fits.
        if pending and pending_section != section:
            flush()
        header = header_for(section)
        candidate = join_blocks([p.text for p in pending + [b]])
        # A block that doesn't end a sentence continues into the next one
        # (a paragraph running onto the next page or column, or text around
        # an equation). Keep those together; flush() then cuts between
        # sentences instead of in the middle of one.
        continues = bool(pending) and not pending[-1].text.rstrip().endswith((".", "!", "?", ":"))
        if pending and not continues and count_tokens(tokenizer, f"{header}\n{candidate}") > size:
            flush()
        if not pending:
            pending_section = section
        pending.append(b)
    flush()
    return chunks


# ---------------------------------------------------------------- saving

def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def chunks_path(parser: str, strategy: str) -> Path:
    return CHUNKS_DIR / f"{parser}-{strategy}.jsonl"


def build(parser: str, strategy: str, tokenizer, size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for paper in load_manifest():
        blocks = load_blocks(PARSED_DIR / parser / f"{paper.arxiv_id}.jsonl")
        if strategy == "fixed":
            chunks += chunk_fixed(blocks, paper.short_name, tokenizer, size, overlap)
        else:
            chunks += chunk_structured(blocks, paper.short_name, tokenizer, size)
    return chunks


def print_stats() -> None:
    for parser, strategy in CONFIGS:
        path = chunks_path(parser, strategy)
        if not path.exists():
            print(f"{parser}-{strategy}: not built yet")
            continue
        chunks = load_chunks(path)
        sizes = sorted(c.tokens for c in chunks)
        kinds = Counter(c.kind for c in chunks)
        too_long = sum(1 for s in sizes if s > MODEL_MAX_TOKENS)
        tiny = sum(1 for s in sizes if s < 30)
        print(f"\n{parser}-{strategy}: {len(chunks):,} chunks  " + "  ".join(f"{k} {n}" for k, n in kinds.items()))
        print(f"  tokens: median {statistics.median(sizes):.0f}, mean {statistics.mean(sizes):.0f}, "
              f"95th percentile {sizes[int(0.95 * (len(sizes) - 1))]}, max {sizes[-1]}")
        print(f"  over the model's {MODEL_MAX_TOKENS}-token limit: {too_long}   under 30 tokens: {tiny}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cut the parsed papers into chunks.")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="tokens per chunk")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="tokens shared by neighbours (fixed)")
    parser.add_argument("--stats", action="store_true", help="only print sizes of the built chunks")
    args = parser.parse_args()
    if args.stats:
        print_stats()
        return 0
    if args.size > MODEL_MAX_TOKENS:
        print(f"--size must be at most {MODEL_MAX_TOKENS}, the model's limit.")
        return 1

    missing = [p for p in ("naive", "layout") if not (PARSED_DIR / p).exists()]
    if missing:
        print("Parsed papers are missing. Run: python -m papertrail.parse")
        return 1

    try:
        tokenizer = load_tokenizer()
    except Exception as error:      # no internet on the first run, usually
        print(f"Could not load the {TOKENIZER_NAME} tokenizer from Hugging Face: {error}")
        return 1
    for parser_name, strategy in CONFIGS:
        chunks = build(parser_name, strategy, tokenizer, args.size, args.overlap)
        save_chunks(chunks, chunks_path(parser_name, strategy))
        print(f"{parser_name}-{strategy}: {len(chunks):,} chunks")
    print_stats()
    return 0


if __name__ == "__main__":
    sys.exit(main())
