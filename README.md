# ResearchIQ — Scientific Research Intelligence Platform

> **Learn-by-building AI Engineering project:** an end-to-end, evidence-grounded RAG, retrieval evaluation, and structured paper-analysis platform built from first principles—without hiding core mechanics behind black-box frameworks.

---

## Why This Project?

Instead of wiring an LLM API to a vector database with a high-level wrapper, **ResearchIQ** is built phase-by-phase following a 5-step engineering loop:

1. **Understand** — Learn the problem and trade-offs from first principles.
2. **Implement from scratch** — Write core algorithms (BM25, cosine similarity, RRF, Recall@K/MRR/NDCG@K, context packing, citation parsing) in plain Python / NumPy.
3. **Adopt production tools** — Pair custom logic with PyMuPDF, Sentence Transformers, Cross-Encoders, Pydantic, FastAPI, and Streamlit.
4. **Integrate** — Connect modules behind clean `Protocol` interfaces (`Embedder`, `Reranker`, `LLMClient`).
5. **Test & evaluate** — Verify every contract with deterministic offline unit/API/UI tests (`126 passed` via `pytest` + Streamlit `AppTest`) and a real labelled retrieval benchmark.

---

## Architecture

```text
PDFs (data/raw/papers)
  │
  ▼
[Phase 1–2] Ingestion CLI (PyMuPDF + NFKC normalize + manifest + page quality)
  ├── token-aware chunking (embedding-model tokenizer; 350 target / 500 max / 50 overlap)
  ├── cross-page provenance (page_start/page_end real), chunker_version invalidation
  └── outputs: data/processed/{documents,chunks}.jsonl, ingestion_report.json, data/manifest.csv
  │
  ▼
[Phase 1] Indexing & Validation
  ├── embeddings.npy + embedding_manifest.json (chunk ids, dataset hash, chunker config)
  └── loader.py fails closed (503 with "Run: uv run researchiq index") on any mismatch
  │
  ▼
[Phase 1–3] Hybrid Retrieval
  ├── BM25Index (from scratch, Okapi BM25)
  ├── DenseIndex (from scratch cosine similarity + SentenceTransformers)
  └── HybridRetriever (from scratch RRF + CrossEncoder reranker + stage timings)
  │
  ▼
[Phase 3–4] Grounded RAG & Structured Analysis
  ├── RAGEngine (token-budgeted context, prompt-injection guard, [Source N] citations,
  │             enriched snippets, abstention thresholds, stage timings)
  ├── ResearchAnalyzer (per-paper subset retriever, 4 field queries, quote verification,
  │                     FieldSource provenance per field/item, multi-paper comparison)
  └── LLMClient chain: Ollama (local primary) ──▶ Gemini / OpenAI-compatible (fallback)
  │
  ▼
[Phase 3–4] Serving & UI
  ├── FastAPI: GET /health, GET /papers, POST /search, POST /ask,
  │            POST /papers/{document_id}/analyze, POST /papers/compare
  │            + X-Request-ID, structured JSON/text logs, 502/503 handling
  └── Streamlit UI (Ask / Search / Analyze workflows; calls FastAPI via HTTP)
  │
  ▼
[Phase 5] Evaluation
  ├── 25 manually labelled English queries across 5 categories
  ├── BM25 vs Dense vs Hybrid vs Hybrid+Reranker benchmark + failure cases
  └── RAG eval (answerable + outside-domain) + abstention calibration script
```

---

## Build Phases & Engineering Lessons

| Phase | Focus | Implemented Modules | Key Engineering Takeaway |
|---|---|---|---|
| **0–1. Data integrity** | Manifest-driven ingestion, embedding manifest, fail-closed loader | `ingestion/{manifest,pipeline}.py`, `retrieval/{embeddings,loader}.py` | PDFs are presentation formats, not clean text. Content-hashed `document_id`, incremental reprocessing, and verified chunk/vector alignment are required before any retrieval. |
| **2. Chunking & page quality** | Token-aware chunking, overlap, cross-page provenance | `ingestion/{tokenizer,chunker,pdf_parser}.py` | Chunk size must be measured with the embedding model's tokenizer. Overlap helps cut-boundary recall but must be measured for duplicate rate. Bump `CHUNKER_VERSION` when chunking changes and re-label evaluation data. |
| **3. Hybrid retrieval & RAG hardening** | RRF, Cross-Encoder, token context budget, citations, abstention | `retrieval/hybrid.py`, `rag/engine.py` | Raw scores live on incompatible scales. Deduplicate chunks, pack context by tokens, skip/truncate over-budget chunks while preserving provenance, and abstain when evidence is insufficient. |
| **4. Structured analysis** | Field-level extraction with verified quotes | `analysis/extractor.py` | Per-paper subset retrieval keeps context focused; verify each quote as a substring of its source chunk and track `missing_fields` instead of hallucinating. |
| **5. Evaluation** | Retrieval & RAG metrics, benchmark reports, calibration | `evaluation/{metrics,benchmark,rag_eval}.py`, `data/evaluation/*` | Implement `Recall@K`, `MRR`, `NDCG@K` with per-category/failure breakdowns. Never generate ground truth from the retriever under test. Calibrate abstention thresholds on data. |
| **6. Production API** | FastAPI, config, logging, request IDs, multi-provider LLM | `api/app.py`, `config.py`, `logging_config.py`, `llm/*` | Separate config from code, fail closed with actionable hints, return 502 on upstream LLM errors, and trace requests with `X-Request-ID` + structured logs. |
| **7. UI & Delivery** | Streamlit frontend, AppTest, Docker Compose, HF cache | `streamlit_app.py`, `api_client.py`, `Dockerfile`, `compose.yaml` | Keep Streamlit a thin HTTP client of FastAPI; test UI flows headlessly; ship `api` + `ui` with shared data and model caches, with Ollama on host by default (optional compose profile). |

---

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 1. Configure Environment & Hardware Check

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

### 2. Ingest & Index Research Papers

Place open-access PDFs in `data/raw/papers/` and run:

```bash
uv run researchiq ingest --index
```

This updates `data/manifest.csv`, regenerates `data/processed/{documents,chunks}.jsonl` and `ingestion_report.json`, and rebuilds `embeddings.npy` + `embedding_manifest.json`.

Re-ingest is incremental: unchanged PDFs are skipped when both content hash and `chunker_version` match. To rebuild only embeddings for existing chunks:

```bash
uv run researchiq index
```

### 3. Evaluate

```bash
# Retrieval benchmark: BM25, Dense, Hybrid, Hybrid + Reranker
uv run researchiq evaluate

# Also run RAG evaluation (needs an LLM provider in .env)
uv run researchiq evaluate --rag

# Inspect top-score separation for abstention calibration
uv run python scripts/calibrate_abstention.py
```

The CLI prints a score table by default. Use `--json` for the raw JSON summary. Reports are written to `reports/` (`retrieval-benchmark.md/.json`, `rag-eval.md/.json`).

### 4. Run Backend & Frontend

Terminal 1 — **FastAPI backend**:

```bash
uv run uvicorn researchiq.api.app:app --reload
```

Terminal 2 — **Streamlit UI**:

```bash
uv run streamlit run streamlit_app.py
```

API docs: `http://127.0.0.1:8000/docs`. UI: `http://127.0.0.1:8501`.

### 5. Docker Compose

Build and run API + UI (data is mounted from `./data`; check `data/processed` is populated first):

```bash
cp .env.example .env
uv run researchiq ingest --index   # on host (or inside container) before starting
docker compose up --build
```

- API: `http://localhost:8000` (healthcheck on `/health`).
- UI: `http://localhost:8501`.
- Ollama on host is used by default via `http://host.docker.internal:11434`.
- To run Ollama inside Compose (optional profile):

```bash
OLLAMA_BASE_URL_DOCKER=http://ollama:11434 docker compose --profile ollama up --build
docker compose exec ollama ollama pull qwen2.5:3b
```

Hugging Face model cache is stored in the `hf_cache` volume to avoid re-downloading models on rebuilds.

---

## API Reference

| Endpoint | Description |
|---|---|
| `GET /health` | Index status, chunk count, RAG availability |
| `GET /papers` | List indexed papers (`document_id`, `source_file`, `title`, `page_count`) |
| `POST /search` | Search (`bm25` / `dense` / `hybrid`, `top_k`) |
| `POST /ask` | Grounded RAG answer with citations + source snippets; 502 on LLM provider error |
| `POST /papers/{document_id}/analyze` | Extract methodology, dataset, key findings, limitations with per-field sources |
| `POST /papers/compare` | Compare 2–5 papers by document IDs with sources per dimension |

Errors: `422` invalid request (e.g. blank question, duplicate paper IDs), `404` unknown document, `503` index/LLM unavailable/degraded, `502` upstream LLM provider error.

---

## Running Tests

All unit, API, LLM provider, evaluation, and Streamlit `AppTest` checks run offline with deterministic fakes:

```bash
uv run pytest -q
```

---

## Project Structure

```text
researchiq/
├── .env.example
├── .dockerignore
├── CHANGELOG.md
├── compose.yaml
├── Dockerfile
├── pyproject.toml
├── uv.lock
├── streamlit_app.py
├── scripts/
│   ├── calibrate_abstention.py
│   ├── hardware_report.py
│   └── push_markdown_to_notion.py
├── data/
│   ├── manifest.csv
│   ├── evaluation/{queries,rag_eval}.jsonl
│   └── processed/ (generated: chunks.jsonl, documents.jsonl, embeddings.npy, manifests)
├── reports/ (generated benchmark reports)
├── src/researchiq/
│   ├── api/app.py              # FastAPI endpoints + request-id/logging middleware
│   ├── api_client.py           # HTTP client used by Streamlit UI
│   ├── cli.py                  # ingest / index / evaluate CLI
│   ├── config.py               # .env settings loader
│   ├── logging_config.py       # request-id ContextVar + text/JSON formatters
│   ├── ingestion/              # PDF parser, normalizer, tokenizer, chunker, manifest, pipeline
│   ├── retrieval/              # BM25, Dense, Hybrid (RRF + Cross-Encoder), embeddings, loader
│   ├── rag/engine.py           # Token-budget context, grounded RAG, citations, abstention
│   ├── analysis/extractor.py   # Field-level structured extraction & comparison with sources
│   ├── evaluation/             # metrics, benchmark, RAG evaluation
│   └── llm/                    # Ollama, OpenAI-compatible, Gemini, Fallback
└── tests/                      # Pytest + FastAPI TestClient + Streamlit AppTest
```

---

## Data & Security Hygiene

- `.env`, `hardware_report.json`, `data/raw/`, and generated `data/processed/*.jsonl` / `*.npy` artifacts are excluded in `.gitignore` so secrets, machine details, and copyrighted PDFs are never committed.
- Extracted PDF text is wrapped in `<sources>` and treated as untrusted data in RAG and analysis prompts.
- API keys are passed via environment variables only; Docker images do not bake in secrets.
