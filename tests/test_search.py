"""Checks on embedding and search. A tiny model with random weights, built on
the spot, runs the real sentence-transformers library without a download."""
import numpy as np
import pytest

from papertrail.chunk import Chunk
from papertrail.embed import QUERY_PREFIX, Embedder, load_embeddings, save_embeddings
from papertrail.search import ExactIndex, top_k


def chunk(n, text="some text"):
    return Chunk(f"p#{n:04d}", "p", "Paper", "1 Intro", [1, 1], "text", text, "Paper | 1 Intro", 5)


# ---------------------------------------------------------------- search

def test_top_k_is_best_first_and_ties_keep_their_order():
    assert top_k(np.array([0.1, 0.9, 0.5, 0.9]), 3).tolist() == [1, 3, 2]
    assert top_k(np.array([0.1, 0.2]), 10).tolist() == [1, 0]      # fewer chunks than asked for


def test_search_ranks_by_angle():
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    hits = ExactIndex([chunk(0), chunk(1), chunk(2)], vectors).search(np.array([0, 1], dtype=np.float32), k=2)
    assert [h.chunk.chunk_id for h in hits] == ["p#0001", "p#0002"]
    assert [h.rank for h in hits] == [1, 2]
    assert [h.score for h in hits] == pytest.approx([1.0, 0.8])


def test_index_refuses_a_different_number_of_vectors():
    with pytest.raises(ValueError):
        ExactIndex([chunk(0)], np.zeros((2, 384)))


# ---------------------------------------------------------------- saving

def test_embeddings_survive_save_and_load(tmp_path):
    chunks, vectors = [chunk(0), chunk(1)], np.eye(2, dtype=np.float32)
    save_embeddings(tmp_path / "v.npz", vectors, chunks)
    assert np.array_equal(load_embeddings(tmp_path / "v.npz", chunks), vectors)


def test_embeddings_from_other_chunks_are_refused(tmp_path):
    save_embeddings(tmp_path / "v.npz", np.eye(2, dtype=np.float32), [chunk(0), chunk(1)])
    with pytest.raises(ValueError, match="different chunks"):
        load_embeddings(tmp_path / "v.npz", [chunk(0), chunk(1, "edited text")])


# ---------------------------------------------------------------- the real library, tiny model

@pytest.fixture(scope="module")
def tiny_embedder(tmp_path_factory):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizer

    folder = tmp_path_factory.mktemp("model")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "dice", "loss", "brain", "scan", "how", "deep"]
    (folder / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder / "bert")
    BertModel(BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32)).save_pretrained(folder / "bert")
    transformer = Transformer(str(folder / "bert"))
    SentenceTransformer(modules=[transformer, Pooling(16, pooling_mode="cls")]).save(str(folder / "tiny"))
    return Embedder(str(folder / "tiny"))


def test_vectors_have_length_one_and_one_row_per_text(tiny_embedder):
    vectors = tiny_embedder.passages(["dice loss", "brain scan", "dice loss"])
    assert vectors.shape == (3, 16) and vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1, 1], abs=1e-5)
    assert vectors[0] == pytest.approx(vectors[2], abs=1e-5)       # same text, same vector


def test_question_gets_the_prefix_and_passages_do_not(tiny_embedder):
    asked = tiny_embedder.question("brain scan")
    assert asked == pytest.approx(tiny_embedder.passages([QUERY_PREFIX + "brain scan"])[0], abs=1e-5)
    assert asked != pytest.approx(tiny_embedder.passages(["brain scan"])[0], abs=1e-3)


# ---------------------------------------------------------------- the real model

def test_real_model_puts_the_right_passage_first():
    from huggingface_hub import snapshot_download

    from papertrail.embed import MODEL_NAME
    try:
        snapshot_download(MODEL_NAME, ignore_patterns=["onnx/*", "*.bin"])
    except Exception as error:
        # Only a failed download skips. An error in my own code, below, fails.
        pytest.skip(f"could not download the embedding model: {error}")
    embedder = Embedder()
    passages = ["The network is optimised with a Dice loss.", "The cat slept on the warm windowsill.",
                "Patients were scanned on a 3T MRI machine."]
    index = ExactIndex([chunk(i, p) for i, p in enumerate(passages)], embedder.passages(passages))
    assert index.vectors.shape == (3, 384)
    assert index.search(embedder.question("What objective is the model trained with?"), 1)[0].chunk.text == passages[0]
