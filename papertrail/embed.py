"""Turn every chunk into a vector: a list of 384 numbers that captures its meaning.

Two texts about the same thing get vectors that point in nearly the same
direction, even when they share no words. Search (search.py) relies on that.

Run it:  python -m papertrail.embed                          (all three chunk sets)
         python -m papertrail.embed --set layout-structured  (only one)
Output:  data/embeddings/<set>.npz
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from papertrail.chunk import CONFIGS, MODEL_MAX_TOKENS, Chunk, chunks_path, load_chunks
from papertrail.corpus import ROOT

EMBEDDINGS_DIR = ROOT / "data" / "embeddings"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

# The model's authors trained it with this sentence in front of questions
# (never in front of passages), so that short questions match long passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHUNK_SETS = [f"{parser}-{strategy}" for parser, strategy in CONFIGS]


class Embedder:
    """The embedding model, with one method for passages and one for questions."""

    def __init__(self, model_name: str = MODEL_NAME):
        # Imported here because it takes seconds: only pay when a model is needed.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = MODEL_MAX_TOKENS

    @property
    def device(self) -> str:
        return str(self.model.device)

    def passages(self, texts: list[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        """One row per text. Each row has length 1, so a dot product between
        two rows is their cosine similarity."""
        vectors = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=progress
        )
        return np.asarray(vectors, dtype=np.float32)

    def question(self, text: str) -> np.ndarray:
        return self.passages([QUERY_PREFIX + text])[0]


# ---------------------------------------------------------------- saving

def set_path(chunk_set: str) -> Path:
    """The chunk file of a set, e.g. "layout-structured"."""
    parser, strategy = chunk_set.split("-")
    return chunks_path(parser, strategy)


def embeddings_path(chunk_set: str) -> Path:
    return EMBEDDINGS_DIR / f"{chunk_set}.npz"


def fingerprint(chunks: list[Chunk]) -> str:
    """A short code that changes if any chunk's text or order changes."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.chunk_id}\n{chunk.embed_text()}\n".encode())
    return digest.hexdigest()[:16]


def save_embeddings(path: Path, vectors: np.ndarray, chunks: list[Chunk], model_name: str = MODEL_NAME) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, vectors=vectors, fingerprint=fingerprint(chunks), model=model_name)


def load_embeddings(path: Path, chunks: list[Chunk]) -> np.ndarray:
    """Read the vectors, and refuse them if they belong to other chunks.

    Row 7 of the vectors must be chunk 7. If I re-cut the papers and forget
    to embed again, search would quietly return the wrong text.
    """
    with np.load(path) as saved:
        if str(saved["fingerprint"]) != fingerprint(chunks):
            raise ValueError(f"{path.name} was made from different chunks. Run: python -m papertrail.embed")
        return saved["vectors"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed the chunk sets.")
    parser.add_argument("--set", choices=[*CHUNK_SETS, "all"], default="all", dest="chunk_set")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    chunk_sets = CHUNK_SETS if args.chunk_set == "all" else [args.chunk_set]

    missing = [s for s in chunk_sets if not set_path(s).exists()]
    if missing:
        print(f"Chunks are missing ({', '.join(missing)}). Run: python -m papertrail.chunk")
        return 1

    embedder = Embedder()
    print(f"{MODEL_NAME} on {embedder.device}")
    for chunk_set in chunk_sets:
        chunks = load_chunks(set_path(chunk_set))
        started = time.perf_counter()
        vectors = embedder.passages([c.embed_text() for c in chunks], args.batch_size, progress=True)
        seconds = time.perf_counter() - started
        save_embeddings(embeddings_path(chunk_set), vectors, chunks)
        print(f"{chunk_set}: {vectors.shape[0]:,} chunks x {vectors.shape[1]} numbers in {seconds:.0f} s")
    print(f"\nSaved to {EMBEDDINGS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
