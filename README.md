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
