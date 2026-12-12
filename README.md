# ResearchIQ — Scientific Research Intelligence Platform

> **Learn-by-building AI Engineering project:** Building an end-to-end, evidence-grounded RAG and retrieval platform over scientific papers from first principles—without hiding core mechanics behind black-box frameworks.

---

## Why This Project?

Instead of wiring an LLM API to a vector database with a high-level wrapper, **ResearchIQ** is built phase-by-phase following a 5-step engineering loop:

1. **Understand** — Learn the problem and trade-offs from first principles.
2. **Implement from scratch** — Write core algorithms (BM25, cosine similarity, RRF, Recall@K/MRR/NDCG@K, context packing, citation parsing) in plain Python / NumPy.
3. **Adopt production tools** — Pair custom logic with PyMuPDF, Sentence Transformers, Cross-Encoders, Pydantic, FastAPI, and Streamlit.
4. **Integrate** — Connect modules behind clean `Protocol` interfaces (`Embedder`, `Reranker`, `LLMClient`).
5. **Test & evaluate** — Verify every contract with deterministic offline unit & UI tests (`54 passed` via `pytest` + Streamlit `AppTest`).

---

## Architecture

```text
PDFs (data/raw/papers)
  │
  ▼
[Phase 1] Ingestion CLI (PyMuPDF + NFKC Normalize + Page-Aware Chunker)
  │  ──▶ data/processed/{documents.jsonl, chunks.jsonl, ingestion_report.json}
  ▼
[Phase 1–3] Hybrid Retrieval
  ├── BM25Index (from scratch, Okapi BM25)
  ├── DenseIndex (from scratch cosine similarity + SentenceTransformers)
  └── HybridRetriever (from scratch RRF + CrossEncoder reranker)
  │
  ▼
[Phase 4–5] Grounded RAG & Structured Analysis
  ├── RAGEngine (budgeted context, prompt-injection guard, [Source N] citations, abstention)
  ├── ResearchAnalyzer (Pydantic PaperSummary + multi-paper comparison table)
  └── LLMClient chain: Ollama (local primary) ──▶ Gemini / OpenAI-compatible (fallback)
  │
  ▼
[Phase 7–8] Serving & UI
  ├── FastAPI (GET /health, POST /search, POST /ask)
  └── Streamlit UI (calls FastAPI via HTTP)
```

---

## Build Phases & Engineering Lessons

| Phase | Focus | Implemented Modules | Key Engineering Takeaway |
|---|---|---|---|
| **1. Data & NLP Foundations** | PDF ingestion, normalization, chunking, BM25 | `src/researchiq/ingestion/*`, `src/researchiq/retrieval/bm25.py` | PDFs are presentation formats, not clean text. Content-hashed `document_id` (`sha256`), raw-vs-normalized separation, `needs_ocr`/`partial` status, and page provenance are required before any retrieval. |
| **2. Semantic Search** | Dense embeddings & cosine similarity | `src/researchiq/retrieval/dense.py` | Bi-encoders (`all-MiniLM-L6-v2`) capture semantic similarity across synonyms, but can rank short noisy passages too high without lexical grounding. |
| **3. Advanced Retrieval** | Hybrid Search (RRF) & Reranking | `src/researchiq/retrieval/hybrid.py` | Raw BM25 and cosine scores live on incompatible scales. Rank-based **Reciprocal Rank Fusion** + second-stage **Cross-Encoder** reranking improves precision without losing recall. |
| **4. LLM & RAG** | Grounded prompting & citations | `src/researchiq/rag/engine.py` | Deduplicate chunks, cap context budget, treat `<sources>` as untrusted data, parse `[Source N]` citations back to pages, and **abstain** when evidence is missing. |
| **5. Advanced NLP** | Structured extraction & comparison | `src/researchiq/analysis/extractor.py` | Enforce Pydantic schemas (`PaperSummary`) and explicitly track `missing_fields` instead of letting LLMs hallucinate missing datasets or limitations. |
| **6. Evaluation** | Retrieval metrics & ablation runner | `src/researchiq/evaluation/metrics.py` | Implement `Recall@K`, `MRR`, and `NDCG@K` with per-query breakdowns to catch individual query regressions hidden behind aggregate averages. |
| **7. Production API** | FastAPI + config + multi-provider LLM | `src/researchiq/api/app.py`, `src/researchiq/config.py`, `src/researchiq/llm/*` | Separate configuration (`.env`) from code, size local models via hardware profiling (`scripts/hardware_report.py`), and support local Ollama + cloud fallbacks behind one `LLMClient` protocol. |
| **8. UI & Packaging** | Streamlit frontend, AppTest & Docker | `streamlit_app.py`, `src/researchiq/api_client.py`, `Dockerfile` | Keep Streamlit a thin HTTP client of FastAPI, test UI flows headlessly with `AppTest`, and package with `uv`. |

---

## Quickstart

### 1. Environment Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 2. Configure Environment & Hardware Check

Run the hardware profiler to inspect your CPU, RAM, and GPU/VRAM before picking a local model:

```bash
uv run python scripts/hardware_report.py
```

Copy `.env.example` to `.env` and adjust `OLLAMA_MODEL` (and optional fallback API keys):

```bash
cp .env.example .env
```

If using local [Ollama](https://ollama.com/):

```bash
ollama pull qwen2.5:3b
```

### 3. Ingest Research Papers

Place open-access PDFs in `data/raw/papers/` and run:

```bash
uv run researchiq --input data/raw/papers --output data/processed
```

This generates `documents.jsonl`, `chunks.jsonl`, and `ingestion_report.json` under `data/processed/`.

### 4. Run Backend & Frontend

Terminal 1 — **FastAPI backend**:

```bash
uv run uvicorn researchiq.api.app:app --reload
```

Terminal 2 — **Streamlit UI**:

```bash
uv run streamlit run streamlit_app.py
```

API docs are available at `http://127.0.0.1:8000/docs`.

---

## Running Tests

All unit, API, LLM provider, evaluation, and Streamlit `AppTest` checks run offline with deterministic fakes:

```bash
uv run pytest -v
```

---

## Project Structure

```text
researchiq/
├── .env.example
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── streamlit_app.py
├── scripts/
│   └── hardware_report.py
├── src/
│   └── researchiq/
│       ├── api/app.py              # FastAPI endpoints (/health, /search, /ask)
│       ├── api_client.py           # HTTP client used by Streamlit UI
│       ├── cli.py                  # Ingestion CLI entrypoint
│       ├── config.py               # .env settings loader
│       ├── ingestion/              # PDF parser, normalizer, chunker, pipeline
│       ├── retrieval/              # BM25, Dense, Hybrid (RRF + Cross-Encoder)
│       ├── rag/engine.py           # Context builder, grounded RAG, citations
│       ├── analysis/extractor.py   # Pydantic structured extraction & comparison
│       ├── evaluation/metrics.py   # Recall@K, MRR, NDCG@K, ablation runner
│       └── llm/                    # Ollama, OpenAI-compatible, Gemini, Fallback
└── tests/                          # Pytest + FastAPI TestClient + Streamlit AppTest
```

---

## Data & Security Hygiene

- `.env`, `hardware_report.json`, `data/raw/`, and generated `data/processed/*.jsonl` / `*.npy` artifacts are excluded in `.gitignore` so secrets, machine details, and copyrighted PDFs are never committed.
- Extracted PDF text is wrapped in `<sources>` and treated as untrusted data in RAG prompts.
