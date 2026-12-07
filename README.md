# living-corpus-rag

Version-aware RAG system over Pydantic documentation. Answers questions
against three points in the Pydantic v2 history (v2.4.0 / v2.8.2 / v2.13.5),
retrieving only the docs that were valid for the version the user is actually
on — instead of always the newest docs — and measurably changing whether the
generated answer is right. Corpus sourced from sibling worktrees at
`../pyd-v2early`, `../pyd-v2mid`, `../pyd-v2late`.

**Status: complete (Phases 1–3).** See `PROGRESS.md` for the full phase
table and headline numbers, `NOTES.md` for the decision log, and
`eval/reports/phase3/README.md` for the final ablation writeup.

## How it works

1. **Ingestion** (`ingestion/`) — medallion pipeline: bronze (raw docs per
   version) → silver (cleaned, hashed) → gold (chunked + embedded, with
   SCD2-style `valid_from_rank`/`valid_to_rank` validity ranges per chunk).
2. **Retrieval** (`retrieval/`) — hybrid BM25 + dense retrieval over Postgres
   (`pgvector` + ParadeDB's BM25 extension), filtered to chunks valid for the
   target version, with sibling-part expansion to pull in other parts of a
   split section up to a token budget.
3. **Generation** (`graph/`, LangGraph) — `retrieve → expand → generate`
   (shipped config, "B"). An optional "conservative mode" generator prompt
   (stricter, forces a `NOT COVERED:` prefix) is available as a flag, not the
   default — it was found to trade recoveries for new false refusals on
   covered rows; see `NOTES.md`.
4. **Eval** (`eval/`) — golden question set (40 questions × 3 versions = 120
   rows), an LLM judge (5 labels, blind to config/model), and a calibration
   harness scoring the judge against human and second-model grading.

Relevance grading and query-rewrite nodes (`graph/grade.py`,
`graph/rewrite.py`) were built and ablated in Phase 3 but are **not** part of
the shipped pipeline — they didn't raise accuracy over sibling expansion
alone, at ~93% more generation-side tokens (see `eval/reports/phase3/README.md`).

## Layout

- `ingestion/` — bronze (raw) / silver (cleaned) / gold (chunked+embedded) pipeline stages
- `retrieval/` — hybrid BM25 + pgvector retrieval, sibling-part expansion, a manual spot-check CLI (`query_cli.py`)
- `graph/` — LangGraph orchestration (`pipeline.py`, `generate.py`, plus the ablated `grade.py`/`rewrite.py`)
- `api/` — FastAPI service (not yet implemented)
- `eval/` — golden question set, judge, calibration, and the Phase 3 experiment runner; `reports/` and `results/` hold frozen/real run output
- `migrations/` — Postgres schema (plain SQL, applied via `docker-entrypoint-initdb.d`)
- `docker/` — supporting Dockerfiles
- `tests/` — pytest suite
- `NOTES.md` / `PROGRESS.md` / `docs/` — decision log, phase status, and the autonomous-run narrative

## Setup

```bash
cp .env.example .env
docker compose up -d
pip install -e ".[dev]"
pytest
```

```bash
# Manual spot-check against the live DB (no eval harness)
python -m retrieval.query_cli --question "How do I use ConfigDict?" --version v2.8.2

# Reproduce the Phase 3 ablation
python -m eval.phase3_experiment --dry-run      # cost estimate, no API calls
python -m eval.phase3_experiment --config B     # shipped config: generate + judge
```
