# papertrail

Initial plan is to build a system where you can ask a question about medical imaging papers and get an answer where every claim comes with a quote from the paper, checked by code. If no quote backs the answer, it says so instead of guessing.

I'm building it step by step to learn retrieval-augmented generation (RAG) from the ground up: parsing PDFs, chunking, embeddings, vector search with Qdrant, hybrid search, reranking, grounded generation, and measuring all of it on a question set I wrote myself.

**Status:** in progress.

## The papers

`corpus/manifest.csv` lists the 50 papers: segmentation, brain MRI tools, registration, transformers, vision-language models and diffusion models. Each arXiv ID is pinned to a version, so the text never changes under me.

The PDFs are not in this repo (most arXiv papers only allow arXiv to share them). Download them yourself:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m papertrail.corpus     # downloads 50 PDFs into data/pdfs/ (about 3 minutes)
pytest
```

## Reading the PDFs

```bash
python -m papertrail.parse            # both methods, all 50 papers (about 8 minutes)
python -m papertrail.parse --compare  # what the simple method gets wrong
```

Each paper becomes a list of text blocks in reading order, saved to `data/parsed/<method>/<arxiv_id>.jsonl`. Every block has a label: paragraph, heading, caption, equation, table, footnote or reference.

Two methods, so I can measure the difference later:

- **naive**: pypdf's text, one block per page, no clean-up.
- **layout**: PyMuPDF's layout model finds and labels the boxes on each page in reading order. My code then drops page headers, footers and figure contents, restores the spaces between words, rejoins hyphenated words, turns tables into rows, and marks the reference list.

What the simple method leaves in, across all 50 papers: 532 pages starting with a running header or page number, 7,073 words split by a line-end hyphen, 6,726 ligature characters (ﬁ, ﬂ) that break word matching, and the reference lists, which are 19% of all the text.

## Cutting the papers into chunks

```bash
python -m papertrail.chunk          # three chunk sets (about a minute)
python -m papertrail.chunk --stats  # how big the chunks are
```

Search returns chunks, not whole papers. Sizes are counted in the tokens of the embedding model I use next (`BAAI/bge-small-en-v1.5`), which reads at most 512 tokens and silently drops the rest; its tokenizer is downloaded from Hugging Face on the first run.

Two strategies, both aiming at 300 tokens per chunk:

- **fixed**: the paper's text as one long string, cut every 300 tokens with 50 tokens of overlap. Ignores structure.
- **structured**: never crosses a section heading; packs paragraphs up to 300 tokens and splits long ones between sentences; tables (split by rows, keeping the column names), figure captions and footnotes are chunks of their own; each chunk carries a header like `SynthSeg | 3.1.2. Initial HR synthetic image` that is embedded with it. Reference lists are left out.

Three sets are built, saved to `data/chunks/`: `naive-fixed` (the simplest pipeline), `layout-fixed` and `layout-structured`, so I can tell how much careful parsing and careful chunking each add.
