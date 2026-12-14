# Changelog

All notable changes to `optics-rag-agent` are documented here.
This project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-14

### Added
- **LangGraph Agentic RAG pipeline (`app/rag_graph.py`)**: query rewriting, clarification check, query decomposition, `Send`-based parallel retrieval, rolling conversation summary, and hard tool-call budget caps.
- **Optics-tailored retrieval (`app/chunker.py`, `app/knowledge_base.py`)**: row/column Markdown table flattening, parent-child hierarchical chunking, dense + BM25 hybrid retrieval with custom RRF fusion, `bge-reranker-base` CrossEncoder reranking, and source-prior weighting.
- **Evaluation & ablation probes (`app/eval_rag.py`, `app/eval_gen.py`, `scripts/probe_*.py`)**: Recall@k / MRR@10 / NDCG@10 / Keyword Hit@5 comparisons, RAGAS generation checks, BM25 RRF truncation probe, and source-prior ablation.
- **Full-stack web app (`app/main.py`, `frontend/`)**: FastAPI SSE streaming endpoint with per-node token filtering, React 18 + TypeScript + Vite UI, citation cards, live execution stage trail, session search/export, and light/dark themes.
- **Test suite & containerization**: 86 backend `pytest` cases, 44 frontend Vitest + React Testing Library cases, ESLint 10 + Prettier setup, `Dockerfile`, `docker-compose.yml`, and sanitized runnable sample corpus (`data/sample_docs/`).
- **Open-source documentation**: bilingual English (`README_EN.md`) and Chinese (`README.md`) docs, contributing guide, security policy, and GitHub issue templates.

### Fixed
- Parallel `Send` state update conflicts and nondeterministic abstention resets (introduced `None` reset sentinel and order-independent reducers).
- ChromaDB first-load tenant race condition and SPA static fallback path-traversal edge case.
- Pure-ASCII `requirements.txt` compatibility for Windows `pip < 25` GBK decoding.
- Honest evaluation scoping: separated private unpublished research corpus from public sanitized sample data.
