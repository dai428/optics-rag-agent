# Optics Research Literature Agent · Agentic RAG

**English** | [简体中文](README.md)

[![License: MIT](https://img.shields.io/github/license/dai428/optics-rag-agent)](LICENSE)
[![Release](https://img.shields.io/github/v/release/dai428/optics-rag-agent)](https://github.com/dai428/optics-rag-agent/releases)
[![Backend](https://img.shields.io/badge/Backend-LangGraph%20%2B%20FastAPI-009688)](app/rag_graph.py)
[![Frontend](https://img.shields.io/badge/Frontend-React%2018%20%2B%20TypeScript-61DAFB)](frontend/README.md)

An evaluation-driven **Agentic RAG** system built for **optics and Liquid Crystal Variable Retarder (LCVR) polarimetry** research literature. Instead of stopping at naive vector retrieval, every retrieval and orchestration change is backed by ablation measurements and explicit tradeoff notes.

> **Reproducibility notice**: The benchmark metrics below were measured locally against a **private unpublished research corpus** (15 internal research documents excluded from Git for confidentiality). Those numbers are real measurements, **not reproducible verbatim from a fresh clone**. The repository ships a sanitized sample corpus (`data/sample_docs/` + `data/sample_eval_set.json`) so anyone can run the full indexing, retrieval, SSE streaming, and evaluation pipeline end-to-end.

**Author**: Yiquan Dai ([@dai428](https://github.com/dai428)) · Designed, implemented, and evaluated independently  
**Stack**: LangGraph · LangChain · ChromaDB · BGE (`bge-reranker-base`) · FastAPI (SSE) · Vite + React 18 + TypeScript · Docker Compose  
**License**: [MIT](LICENSE)

---

## Screenshots

| Landing Page (Light) | Landing Page (Dark) |
|---|---|
| ![Light Theme](docs/screenshots/01-home-light.png) | ![Dark Theme](docs/screenshots/02-home-dark.png) |

| Live Agentic Execution Trail (SSE Streaming) |
|---|
| ![Execution Trail](docs/screenshots/03-agentic-trail.png) |

*Note: Sidebar session titles and corpus filenames were replaced with generic sample labels prior to capture to protect unpublished local research materials.*

---

## Architecture

### LangGraph Orchestration

```text
                        ┌─ (chitchat) ─────────→ respond → END
__start__ → rewrite ────┼─ (ambiguous query) ──→ clarify → END (asks user to disambiguate)
                        └─ (clear query) ──→ decompose ─┬─→ retrieve_one ─┐
                                                         └─→ retrieve_one ─┴→ respond (reduce) → END
                                        (dynamic parallel branches via LangGraph Send)

Retrieval pipeline:
query → [Vector Top-25 + BM25 Top-25] → RRF Fusion → CrossEncoder Rerank
      → Parent-Chunk Aggregation → Source Prior Weighting → Top-5 Parent Chunks
```

### Six Agentic Capabilities

| Capability | Graph Node | Problem Solved |
|---|---|---|
| **Query Rewriting** | `rewrite` | Resolves multi-turn coreferences ("it", "that result") into standalone queries |
| **Clarification Gate** | `clarify_check` | Asks clarifying questions instead of hallucinating on ambiguous inputs |
| **Query Decomposition** | `decompose` | Splits multi-part comparisons ("compare A and B") into independent sub-queries |
| **Parallel Retrieval** | `Send` + `retrieve_one` | Executes sub-query retrieval branches concurrently, then reduces in `respond` |
| **Rolling Summary** | `_summarize` | Compresses long conversations while preserving numerical values |
| **Tool Budget Cap** | `MAX_TOOL_CALLS` | Hard ceiling preventing unbounded agent retrieval loops |

### Domain-Specific Retrieval Adaptations

- **Markdown Table Flattening (`app/chunker.py`)**: Flattens optical parameter tables both row-wise and column-wise so dense numerical tables survive chunking and stay searchable.
- **Parent-Child Chunking**: Indexes 500-char child chunks for high precision, then retrieves 2000–4000-char parent chunks for complete experimental context.
- **Source Prior Weighting (`app/knowledge_base.py`)**: Applies source weighting (`×1.03` for primary experiment logs/summaries, `×0.97` for narrative paper prose) on reranker scores so primary measurement tables are not buried under narrative text.
- **Full-Stack SSE Streaming (`app/main.py` + `frontend/`)**: Typed SSE events (`stage`, `pending`, `token`, `reset`, `done`, `error`) with per-node token filtering so internal reasoning tokens never leak into the answer bubble.

---

## Evaluation & Ablations

Measured on the author's local 20-question optics evaluation set (`data/eval_set.json`, private corpus). Use `data/sample_docs/` + `data/sample_eval_set.json` to verify the pipeline locally.

### Baseline vs. Full Pipeline

| Metric | Baseline (Vector Only) | Full (Hybrid + Rerank + Prior) | Delta |
|---|---|---|---|
| Recall@1 | 50.0% | **65.0%** | +15.0 pt |
| **Recall@5** | 80.0% | **100.0%** | **+20.0 pt** |
| Recall@10 | 95.0% | **100.0%** | +5.0 pt |
| **MRR@10** | 0.616 | **0.783** | **+27.1%** |
| NDCG@10 | 0.647 | **0.805** | +24.4% |
| Keyword Hit@5 | 85.0% | **95.0%** | +10.0 pt |
| **Missed@5** | 4 | **0** | — |

### Controlled Ablation (`scripts/probe_ablation.py`)

| Stage | Configuration | R@1 | R@5 | MRR@10 |
|---|---|---|---|---|
| 1. Baseline | Dense vector only (`chunk=300`) | 50.0% | 80.0% | 0.616 |
| 2. Hybrid RRF | Dense + BM25 RRF fusion | 50.0% | 85.0% | 0.657 |
| 3. Rerank + Prior (pool=12) | CrossEncoder + source prior, pool=12 | 70.0% | 90.0% | **0.796** |
| 4. Rerank Control (pool=25) | CrossEncoder, pool=25, source prior **OFF** | 70.0% | 90.0% | 0.793 |
| 5. **Rerank + Prior (pool=25) ★** | CrossEncoder, pool=25, prior `×1.03 / ×0.97` | 65.0% | **100.0%** | 0.783 |

### Explicit Mechanism Boundaries & Tradeoffs

- **BM25 RRF truncation boundary (`scripts/probe_bm25_recall.py`)**: With `dense_k = sparse_k = 25` and post-RRF truncation at 25, a sparse-only item's maximum score (`0.4/(60+1) = 0.00656`) falls below a dense-only item's minimum score (`0.6/(60+25) = 0.00706`). Across 20/20 queries, the fused top-25 set equals the dense top-25 set; the hybrid gain comes purely from **RRF re-ordering** overlapping hits. Expanding recall requires passing the union (`≤50`) to the reranker or tuning `sparse_weight` / `K0`.
- **Source-prior tradeoff (`scripts/probe_source_prior.py`)**: Enabling `×1.03 / ×0.97` lifts Recall@5 from 90.0% to **100.0%** (+10.0 pt) and NDCG@10 from 0.802 to 0.805, at the cost of Recall@1 dropping from 70.0% to 65.0% (−5.0 pt) and MRR@10 shifting from 0.793 to 0.783 (−0.010). Because downstream synthesis requires the ground-truth document inside the Top-5 context window, Recall@5 is prioritized. Note that `1.03 / 0.97` is a prior choice tested on/off, not grid-searched.
- **Generation evaluation (RAGAS, 5-question sample, self-judged by DeepSeek-V4-Flash)**: `faithfulness = 0.889`, `answer_relevancy = 0.818` (reference-free metrics; self-judged scores are intended for relative comparison only).

---

## Quick Start (With Built-In Sample Corpus)

### 1. Install Backend Dependencies

```bash
git clone https://github.com/dai428/optics-rag-agent.git
cd optics-rag-agent
python -m venv .venv
# Linux / macOS:
./.venv/bin/python -m pip install -r requirements.txt
# Windows PowerShell:
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your OpenAI-compatible API key (AMD_API_KEY)
```

### 3. Build Sample Vector Index

```bash
cd app
# Linux / macOS:
CORPUS_DIR=../data/sample_docs ../.venv/bin/python -c "import knowledge_base as kb; kb.build_vectorstore(force=True)"
# Windows PowerShell:
$env:CORPUS_DIR='../data/sample_docs'; ../.venv/Scripts/python.exe -c "import knowledge_base as kb; kb.build_vectorstore(force=True)"
```

### 4. Build Frontend & Run Server

```bash
cd ../frontend
npm install
npm run build

cd ../app
../.venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
# Web UI:   http://127.0.0.1:8000
# API Docs: http://127.0.0.1:8000/docs
```

---

## Testing & Code Quality

- **Backend unit & regression tests (86 passed)**:
  ```bash
  pip install pytest pytest-asyncio httpx
  pytest tests -q
  ```
- **Frontend tests, lint & typecheck (44 Vitest + RTL cases, ESLint 10 flat config)**:
  ```bash
  cd frontend
  npm run test
  npm run lint
  npm run build
  ```

---

## Engineering Highlights & Real Bug Fixes

Full debugging notes are documented in [README.md](README.md) (Section 7):

- **Custom RRF retriever (`_RRFRetriever`)** replacing deprecated `EnsembleRetriever`.
- **LangGraph parallel state reducer fixes**: Added dedicated `sum_int`, `last_int`, `or_bool`, and order-independent `merge_abstain_reason` reducers with `None` as the sole reset sentinel to prevent `InvalidUpdateError` and nondeterministic abstention overwrites across concurrent `Send` branches.
- **Streaming abstention preservation**: Fixed SSE update aggregation so a grounded sibling branch cannot overwrite a parallel branch's `abstained=True` flag.
- **Security & concurrency fixes**: Resolved ChromaDB tenant race on initial concurrent requests and SPA fallback path-traversal edge cases.

---

## Maintenance & Contributing

- Release history: [CHANGELOG.md](CHANGELOG.md)
- Contributing & local verification guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)

## License

[MIT](LICENSE)
