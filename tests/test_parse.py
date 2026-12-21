"""Checks on PDF parsing. They build a tiny PDF on the fly, so no download is needed."""
from pathlib import Path

import pymupdf
import pytest

from papertrail.parse import (
    CAPTION,
    HEADING,
    REFERENCE,
    clean_text,
    join_spans,
    load_blocks,
    parse_layout,
    parse_naive,
    save_blocks,
    table_to_text,
)

LOREM = "word " * 60  # enough text for a column to look like a real paragraph


# ---------------------------------------------------------------- small pieces

def test_clean_text_fixes_ligatures_hyphens_and_spaces():
    assert clean_text("the ﬁrst seg-\nmentation   model") == "the first segmentation model"


def test_clean_text_keeps_hyphen_before_a_capital():
    # "U-\nNet" is the name U-Net, not a word split at the line end.
    assert clean_text("a U-\nNet model") == "a U-Net model"


def span(text, x0, x1, size=10.0):
    return {"text": text, "bbox": [x0, 0, x1, 10], "size": size}


def test_join_spans_adds_a_space_only_at_a_visible_gap():
    words = [span("The", 50, 65), span("generative", 69, 110), span("aff", 110.2, 120, size=7)]
    # 65 -> 69 is a 4-point gap: a space. 110 -> 110.2 is touching: a subscript.
    assert join_spans(words) == "The generativeaff"


def test_table_to_text_one_row_per_line():
    rows = [["Method", "Dice"], ["SynthSeg", "0.88"], [None, ""]]
    assert table_to_text(rows) == "Method | Dice\nSynthSeg | 0.88"


# ---------------------------------------------------------------- a real (tiny) PDF

@pytest.fixture(scope="module")
def two_column_pdf(tmp_path_factory) -> Path:
    """A one-page, two-column paper. The right column is written into the file
    FIRST, the way some PDF tools store pages. A reader that follows the
    file's own order gets the columns the wrong way round."""
    path = tmp_path_factory.mktemp("pdf") / "two_columns.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(pymupdf.Rect(320, 120, 560, 700), "RIGHTSTART " + LOREM + "RIGHTEND", fontsize=10)
    page.insert_textbox(pymupdf.Rect(50, 120, 290, 700), "LEFTSTART " + LOREM + "LEFTEND", fontsize=10)
    page.insert_textbox(pymupdf.Rect(50, 60, 560, 100), "A Test Paper About Columns", fontsize=18)
    doc.save(path)
    return path


def test_naive_follows_the_file_order(two_column_pdf):
    text = parse_naive(two_column_pdf, "test")[0].text
    assert text.index("RIGHTSTART") < text.index("LEFTSTART")      # wrong for a reader


def test_layout_reads_left_column_before_right(two_column_pdf):
    text = " ".join(b.text for b in parse_layout(two_column_pdf, "test"))
    assert text.index("LEFTEND") < text.index("RIGHTSTART")        # right for a reader


def test_blocks_survive_save_and_load(two_column_pdf, tmp_path):
    blocks = parse_layout(two_column_pdf, "test")
    save_blocks(blocks, tmp_path / "test.jsonl")
    assert load_blocks(tmp_path / "test.jsonl") == blocks


def test_labels_are_known_values(two_column_pdf):
    known = {"paragraph", HEADING, CAPTION, "equation", "table", "footnote", REFERENCE}
    assert {b.kind for b in parse_layout(two_column_pdf, "test")} <= known
