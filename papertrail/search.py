"""Find the chunks closest in meaning to a question.

This is exact search, written by hand: compare the question with every
chunk and keep the best. No vector database yet. It is the yardstick for
Qdrant's faster, approximate search later.

Run it:  python -m papertrail.search "How deep is DeepMedic?"
         python -m papertrail.search            (asks for questions in a loop)
         python -m papertrail.search "..." --set naive-fixed --top 3
"""
import argparse
import sys
import textwrap
from dataclasses import dataclass

import numpy as np

from papertrail.chunk import Chunk, load_chunks
from papertrail.embed import CHUNK_SETS, Embedder, embeddings_path, load_embeddings, set_path

DEFAULT_SET = "layout-structured"
DEFAULT_TOP = 5


@dataclass(frozen=True)
class Hit:
    rank: int       # 1 = best
    score: float    # cosine similarity with the question, at most 1
    chunk: Chunk


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k highest scores, best first. Equal scores keep
    their original order, so the same question always gives the same list."""
    return np.argsort(-scores, kind="stable")[:k]


class ExactIndex:
    """All chunks of one set with their vectors, searched one by one."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def load(cls, chunk_set: str) -> "ExactIndex":
        chunks = load_chunks(set_path(chunk_set))
        return cls(chunks, load_embeddings(embeddings_path(chunk_set), chunks))

    def search(self, question_vector: np.ndarray, k: int = DEFAULT_TOP) -> list[Hit]:
        # One matrix-vector product gives the similarity with every chunk.
        # Dot product = cosine similarity, because all vectors have length 1.
        scores = self.vectors @ question_vector
        return [Hit(rank, float(scores[i]), self.chunks[i]) for rank, i in enumerate(top_k(scores, k), start=1)]


def print_hits(hits: list[Hit]) -> None:
    for hit in hits:
        c = hit.chunk
        first, last = c.pages
        pages = f"page {first}" if first == last else f"pages {first}-{last}"
        section = f" | {c.section}" if c.section else ""
        print(f"\n{hit.rank}. {hit.score:.3f}  {c.paper}, {pages}{section}  [{c.kind}]")
        print(textwrap.indent(textwrap.shorten(c.text, 300, placeholder=" ..."), "   "))


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the papers by meaning.")
    parser.add_argument("question", nargs="?", help="leave out to ask several questions in a row")
    parser.add_argument("--set", choices=CHUNK_SETS, default=DEFAULT_SET, dest="chunk_set")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="how many chunks to show")
    args = parser.parse_args()

    for path, command in ((set_path(args.chunk_set), "chunk"), (embeddings_path(args.chunk_set), "embed")):
        if not path.exists():
            print(f"{path} is missing. Run: python -m papertrail.{command}")
            return 1

    index = ExactIndex.load(args.chunk_set)
    embedder = Embedder()
    if args.question:
        print_hits(index.search(embedder.question(args.question), args.top))
        return 0

    print(f"{len(index.chunks):,} chunks ready. Empty line to stop.")
    while question := input("\nQuestion: ").strip():
        print_hits(index.search(embedder.question(question), args.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
