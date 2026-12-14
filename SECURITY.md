# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Scope

Key areas of concern for `optics-rag-agent`:
- API key handling (`.env` must never be committed; only `.env.example` belongs in Git).
- Static file / SPA fallback routing in `app/main.py` (path-traversal protection).
- Document ingestion and Markdown rendering sanitization in `frontend/src/markdown.tsx`.

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities in public issues.

Report them via:
1. GitHub Private Vulnerability Reporting on [dai428/optics-rag-agent](https://github.com/dai428/optics-rag-agent/security), or
2. Email the maintainer at `450644094@qq.com` with steps to reproduce.

Initial acknowledgment is provided within 72 hours.
