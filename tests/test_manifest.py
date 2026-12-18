"""Checks on the manifest. They need no internet, so they run anywhere in a second."""
from pathlib import Path

from papertrail.corpus import ARXIV_ID, GROUPS, LICENSES, Paper, is_valid_pdf, load_manifest

papers = load_manifest()


def test_manifest_has_50_papers():
    assert len(papers) == 50


def test_every_arxiv_id_is_pinned_to_a_version():
    bad = [p.arxiv_id for p in papers if not ARXIV_ID.match(p.arxiv_id)]
    assert bad == []


def test_no_paper_is_listed_twice():
    base_ids = [p.arxiv_id.split("v")[0] for p in papers]
    assert len(base_ids) == len(set(base_ids))
    short_names = [p.short_name for p in papers]
    assert len(short_names) == len(set(short_names))


def test_groups_and_licenses_are_known_values():
    assert {p.group for p in papers} <= GROUPS
    assert {p.license for p in papers} <= LICENSES


def test_years_are_plausible():
    assert all(2015 <= p.year <= 2026 for p in papers)


def test_pdf_url_and_filename():
    paper = Paper("2107.09559v4", "SynthSeg", "brain-mri", 2021, "Billot", "SynthSeg: ...", "arxiv-nonexclusive")
    assert paper.pdf_url == "https://arxiv.org/pdf/2107.09559v4"
    assert paper.filename == "2107.09559v4.pdf"


def test_is_valid_pdf(tmp_path: Path):
    real = tmp_path / "real.pdf"
    real.write_bytes(b"%PDF-1.5 rest of the file")
    error_page = tmp_path / "error.pdf"
    error_page.write_bytes(b"<html>Not found</html>")
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")

    assert is_valid_pdf(real)
    assert not is_valid_pdf(error_page)
    assert not is_valid_pdf(empty)
    assert not is_valid_pdf(tmp_path / "missing.pdf")
