"""The paper collection: read the manifest and download the PDFs.

The manifest (corpus/manifest.csv) is the single list of papers this project
answers questions about. I keep the list in Git, not the PDFs: most arXiv
papers use arXiv's default licence, which lets arXiv share them but not me.
Anyone can rebuild the exact same collection with:

    python -m papertrail.corpus

Every arXiv ID is pinned to a version (e.g. 2107.09559v4). If an author
uploads a new version later, my copy stays the same, so the quotes in my
question set keep matching the text.
"""
import argparse
import csv
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

# papertrail/corpus.py -> parents[1] is the project root.
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "corpus" / "manifest.csv"
PDF_DIR = ROOT / "data" / "pdfs"

# The groups I sorted the papers into. A typo in the manifest fails the tests.
GROUPS = {
    "segmentation",
    "brain-mri",
    "registration",
    "transformers",
    "vision-language",
    "diffusion",
}
LICENSES = {"arxiv-nonexclusive", "cc-by-4.0", "cc-by-nc-nd-4.0"}

# New-style arXiv ID with a version: 4 digits, a dot, 4 or 5 digits, "v" and a number.
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}v\d+$")

# arXiv asks automated tools to wait about 3 seconds between requests and to
# say who they are.
DELAY_SECONDS = 3
HEADERS = {"User-Agent": "papertrail/0.2 (learning project; github.com/PanzerFaustAnan/papertrail-rag)"}


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    short_name: str
    group: str
    year: int
    first_author: str
    title: str
    license: str

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.arxiv_id}"

    @property
    def filename(self) -> str:
        return f"{self.arxiv_id}.pdf"


def load_manifest(path: Path = MANIFEST) -> list[Paper]:
    """Read the manifest into a list of Paper objects."""
    with open(path, newline="", encoding="utf-8") as f:
        return [
            Paper(
                arxiv_id=row["arxiv_id"],
                short_name=row["short_name"],
                group=row["group"],
                year=int(row["year"]),
                first_author=row["first_author"],
                title=row["title"],
                license=row["license"],
            )
            for row in csv.DictReader(f)
        ]


def is_valid_pdf(path: Path) -> bool:
    """A real PDF file starts with the bytes %PDF. An error page doesn't."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"%PDF"


def download(paper: Paper, out_dir: Path, session: requests.Session) -> str:
    """Download one paper. Returns "skipped" if a good copy is already there."""
    target = out_dir / paper.filename
    if is_valid_pdf(target):
        return "skipped"

    response = session.get(paper.pdf_url, headers=HEADERS, timeout=60)
    response.raise_for_status()

    # Write to a temporary name first, then rename. If the download breaks
    # halfway, I never end up with a half-written file that looks finished.
    partial = target.with_suffix(".part")
    partial.write_bytes(response.content)
    if not is_valid_pdf(partial):
        partial.unlink()
        raise ValueError(f"{paper.arxiv_id}: the server did not send a PDF")
    partial.replace(target)
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download every paper in the manifest.")
    parser.add_argument("--out", type=Path, default=PDF_DIR, help="folder for the PDFs")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    papers = load_manifest()
    failed = []

    with requests.Session() as session:
        for n, paper in enumerate(papers, start=1):
            try:
                status = download(paper, args.out, session)
            except (requests.RequestException, ValueError) as error:
                status = f"FAILED ({error})"
                failed.append(paper.arxiv_id)
            print(f"[{n:2}/{len(papers)}] {paper.arxiv_id:<14} {paper.short_name:<28} {status}")
            if status == "downloaded":
                time.sleep(DELAY_SECONDS)

    print(f"\n{len(papers) - len(failed)} of {len(papers)} PDFs are in {args.out}")
    if failed:
        print("Failed:", ", ".join(failed), "- run the command again to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
