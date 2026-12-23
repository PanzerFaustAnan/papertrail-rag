"""Checks on chunking. A small stand-in tokenizer keeps them offline and fast;
one last test uses the real model tokenizer when it can be downloaded."""
import re

import pytest

from papertrail.chunk import (
    MODEL_MAX_TOKENS,
    TOKENIZER_NAME,
    Chunk,
    chunk_fixed,
    chunk_structured,
    count_tokens,
    join_blocks,
    load_chunks,
    load_tokenizer,
    save_chunks,
    split_sentences,
    token_windows,
)
from papertrail.parse import Block


class Encoding:
    def __init__(self, ids, offsets):
        self.ids, self.offsets = ids, offsets


class WordTokenizer:
    """Stand-in for the real tokenizer: every word or punctuation mark is one
    token, plus two special tokens around the text, like the real model."""

    def encode(self, text, add_special_tokens=True):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]
        if add_special_tokens:
            offsets = [(0, 0)] + offsets + [(0, 0)]
        return Encoding(list(range(len(offsets))), offsets)


tok = WordTokenizer()


def block(text, kind="paragraph", section="2 Method", page=1, order=0):
    return Block("1234.5678v1", page, order, kind, section, text)


def words(n, word="word"):
    return " ".join([word] * n) + "."


# ---------------------------------------------------------------- tokens

def test_count_tokens_includes_the_two_special_tokens():
    assert count_tokens(tok, "Dice loss.") == 3 + 2      # "Dice", "loss", "." + 2


def test_token_windows_overlap_and_are_exact_slices():
    text = " ".join(f"w{i}" for i in range(25))
    windows = token_windows(tok, text, size=10, overlap=3)
    pieces = [text[s:e] for s, e in windows]
    assert pieces[0].split()[-3:] == pieces[1].split()[:3]   # 3 shared tokens
    assert pieces[-1].endswith("w24")                         # nothing lost at the end
    assert all(p in text for p in pieces)


def test_split_sentences_ignores_abbreviations():
    text = "As shown by Billot et al. 2023, it works. See Fig. 2 for details. Done."
    assert split_sentences(text) == [
        "As shown by Billot et al. 2023, it works.", "See Fig. 2 for details.", "Done."]


def test_join_blocks_rejoins_a_word_split_across_a_page():
    assert join_blocks(["this exper-", "iment worked."]) == "this experiment worked."
    assert join_blocks(["First paragraph.", "Second one."]) == "First paragraph.\nSecond one."


# ---------------------------------------------------------------- fixed

def test_fixed_skips_headings_and_references_and_respects_size():
    blocks = [block("2 Method", kind="heading"), block(words(500)),
              block("[1] A reference.", kind="reference", page=9)]
    chunks = chunk_fixed(blocks, "Test", tok, size=100, overlap=20)
    assert all(c.tokens <= 100 for c in chunks)
    assert not any("reference" in c.text for c in chunks)
    assert all(c.section == "" and c.header == "" for c in chunks)


def test_fixed_records_the_pages_a_chunk_spans():
    blocks = [block(words(60), page=3), block(words(60), page=4)]
    chunks = chunk_fixed(blocks, "Test", tok, size=100, overlap=0)
    assert chunks[0].pages == [3, 4]


# ---------------------------------------------------------------- structured

def test_structured_never_crosses_a_section():
    blocks = [block("2 Method", kind="heading"), block("Method text."),
              block("3 Results", kind="heading"), block("Results text.")]
    chunks = chunk_structured(blocks, "Test", tok, size=300)
    assert [(c.section, c.text) for c in chunks] == [("2 Method", "Method text."), ("3 Results", "Results text.")]
    assert chunks[0].header == "Test | 2 Method"
    assert chunks[0].embed_text() == "Test | 2 Method\nMethod text."


def test_structured_packs_short_paragraphs_together():
    blocks = [block("2 Method", kind="heading"), block("One."), block("Two."), block("Three.")]
    chunks = chunk_structured(blocks, "Test", tok, size=300)
    assert len(chunks) == 1 and chunks[0].text == "One.\nTwo.\nThree."


def test_structured_splits_a_long_paragraph_between_sentences():
    long_paragraph = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_structured([block("2 Method", kind="heading"), block(long_paragraph)], "Test", tok, size=60)
    assert len(chunks) > 1
    assert all(c.tokens <= 60 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)          # cut after a full stop


def test_caption_in_the_middle_of_a_paragraph_does_not_cut_it():
    blocks = [block("2 Method", kind="heading"), block("the method is exper-"),
              block("Fig. 1. A figure.", kind="caption"), block("iment based.")]
    chunks = chunk_structured(blocks, "Test", tok, size=300)
    assert {(c.kind, c.text) for c in chunks} == {("caption", "Fig. 1. A figure."),
                                                  ("text", "the method is experiment based.")}


def test_big_table_is_split_by_rows_and_repeats_the_column_names():
    table = "Method | Dice\n" + "\n".join(f"Model{i} | 0.{i:02d}" for i in range(40))
    chunks = chunk_structured([block("4 Results", kind="heading"), block(table, kind="table")],
                              "Test", tok, size=60)
    assert len(chunks) > 1
    assert all(c.kind == "table" and c.text.startswith("Method | Dice") for c in chunks)
    assert all(c.tokens <= 60 for c in chunks)


def test_page_numbers_and_running_headers_are_not_sections():
    blocks = [block("2 Method", kind="heading"), block("Text before."),
              block("6", kind="heading"), block("Still the method."),
              *[block(f"{n} A. Author", kind="heading", page=n) for n in (3, 4, 5)],
              block("Even more method.")]
    chunks = chunk_structured(blocks, "Test", tok, size=300)
    assert {c.section for c in chunks} == {"2 Method"}


def test_references_are_left_out():
    blocks = [block("2 Method", kind="heading"), block("Text."),
              block("References", kind="heading"), block("[1] Smith.", kind="reference")]
    assert all("Smith" not in c.text for c in chunk_structured(blocks, "Test", tok, size=300))


def test_chunks_survive_save_and_load(tmp_path):
    chunks = chunk_structured([block("2 Method", kind="heading"), block("Text.")], "Test", tok, size=300)
    save_chunks(chunks, tmp_path / "c.jsonl")
    assert load_chunks(tmp_path / "c.jsonl") == chunks
    assert isinstance(chunks[0], Chunk)


# ---------------------------------------------------------------- the tokenizers library

def test_load_tokenizer_switches_off_truncation_and_padding(monkeypatch):
    """Runs load_tokenizer() against the real tokenizers library, offline: a
    tiny tokenizer, saved with the same 512 limit as the model's, stands in
    for the download. Catches a library version my code doesn't work with."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    tiny = Tokenizer(models.WordPiece({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tiny.pre_tokenizer = pre_tokenizers.Whitespace()
    tiny.enable_truncation(MODEL_MAX_TOKENS)
    tiny.enable_padding(length=MODEL_MAX_TOKENS)

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name):
            return tiny

    monkeypatch.setattr("tokenizers.Tokenizer", FakeTokenizer)
    tokenizer = load_tokenizer()
    assert count_tokens(tokenizer, "word " * 1000) == 1000    # not cut at 512
    assert count_tokens(tokenizer, "word") == 1               # not padded to 512


def test_real_tokenizer_counts_past_512():
    from tokenizers import Tokenizer
    try:
        Tokenizer.from_pretrained(TOKENIZER_NAME)
    except Exception as error:
        # Only a failed download skips. An error in my own code, below, fails.
        pytest.skip(f"could not download the model tokenizer: {error}")
    real = load_tokenizer()
    assert count_tokens(real, "Dice loss.") == 5                   # [CLS] dice loss . [SEP]
    assert count_tokens(real, "word " * 1000) > MODEL_MAX_TOKENS   # not silently cut at 512
