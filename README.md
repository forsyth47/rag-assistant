# Meridian IT Service Desk — RAG Knowledge Assistant

Answers employee IT questions **only** from the approved knowledge base (10 docs),
with sources, abstention, follow-ups, conflict/freshness handling, and evals.
Stack: LangChain · Chroma (persistent) · sentence-transformers (CPU) · Streamlit ·
optional Groq `openai/gpt-oss-120b` for answer phrasing (offline extractive fallback without a key).

## Quickstart
```bash
uv python pin 3.12
uv sync                          # CPU-only torch pinned via [tool.uv.sources]
cp .env.example .env             # optional: add GROQ_API_KEY
uv run python -m src.ingest      # build data/vectordb (first run downloads MiniLM ~90MB)
uv run pytest                    # functional checks (req 09)
uv run python -m src.evals       # 11-case eval report -> logs/eval_report.json
uv run streamlit run app.py      # chat UI
```

## Requirement map
| Req | Where |
|---|---|
| 01 intake, re-index without duplication | `src/ingest.py` (delete-by-source + content-hash IDs) |
| 02 concise answers | `src/assistant.py` (prompt / extractive fallback) |
| 03 sources + abstention | `assistant.py` (threshold 0.35, Service Desk referral) |
| 04 follow-ups + topic reset | `src/conversation.py`, UI reset button |
| 05 intent + security priority | `classify_intent`, security routing |
| 06 conflict + freshness | `detect_conflicts` (newer `LAST_UPDATED` wins, both titles named) |
| 07 sources-consulted view | Streamlit sidebar (title, section, match score) |
| 08 evals + logs | `src/evals.py`, `logs/queries.jsonl` (secrets scrubbed) |
| 09 automated checks + interface | `tests/`, `app.py` |

## Design decisions
1. Chunk ID = `{filename}::{sha1(content)}` → re-index is a natural upsert.
2. Abstention is a feature: retrieval threshold + prompt forbid invented policy.
3. Intent routing is one function, not a class hierarchy.
4. Conflicts resolved at the retriever layer via metadata, never inside the LLM.

## Notes
- Tests/evals run with `llm=None` (deterministic, no API quota). Only the UI uses Groq.
- Groq free tier: 30 req/min, 8K tokens/min — the UI falls back to extractive mode on errors.
- Tune `SCORE_THRESHOLD` in `assistant.py` if abstention evals ever luv