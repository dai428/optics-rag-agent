# Contributing to optics-rag-agent

Thank you for your interest in contributing to `optics-rag-agent`.

## Development Setup

1. Install backend and test dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt pytest pytest-asyncio httpx
   ```
2. Install frontend dependencies:
   ```bash
   cd frontend
   npm install
   ```
3. Use the included sanitized sample corpus (`data/sample_docs/` and `data/sample_eval_set.json`) for local development and manual testing.

## Verification Before Opening a PR

Run both backend and frontend checks locally:

```bash
# Backend tests (from repo root)
pytest tests -q

# Frontend checks
cd frontend
npm run lint
npm run test
npm run build
```

## Pull Request Guidelines

- **LangGraph state changes**: any new field written by parallel `Send` branches must define a deterministic reducer and a multi-subquery regression test under `tests/`.
- **Evaluation claims**: never commit unpublished/private research data; report both gains and tradeoffs when modifying retrieval or reranking parameters.
- **Formatting**: keep `requirements.txt` pure ASCII for cross-platform Windows `pip` compatibility.
