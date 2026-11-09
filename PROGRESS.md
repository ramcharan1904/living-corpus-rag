# Progress

## Phases

| phase | description | status |
|---|---|---|
| 1 | Medallion ingestion (Bronze/Silver/Gold), pgvector + BM25/hybrid retrieval, retrieval eval harness | 100% |
| 2 | Answer generation (aware vs baseline) + LLM judge, golden-set fixes, frozen baseline | 100%* |
| 3 | LangGraph loop: sibling-part expansion, relevance grading, query rewrite; A-D ablation | in progress |

\* Phase 2's own numbers (retrieval, generation, judging) are complete and frozen in
`eval/reports/phase2_baseline/`. Human calibration of the LLM judge is still pending -
see that folder's README for the exact status line.

**Overall: ~70%** (2 of 3 phases substantively complete; Phase 3 scope defined and
partially built as of this entry).

## The three headline numbers (frozen baseline, `eval/reports/phase2_baseline/`)

| metric | value |
|---|---|
| Retrieval recall, version-aware (hybrid_bm25, version-correct) | 88/94 (93.6%) |
| Answer accuracy, version-aware | 67.5% (81/120 correct) |
| Answer accuracy, baseline (always latest docs) | 50.0% (60/120 correct) |

The gap between the second and third numbers is the entire point of this project:
retrieving from the version the user is actually on, instead of always the newest
docs, measurably changes whether the generated answer is right.

## Log

- **2026-11-09**: Autonomous run (branch `auto/phase2-close-phase3`) closed out
  Phase 2 (golden-set fixes, frozen baseline report, generic calibration scorer)
  and began Phase 3 (LangGraph loop). See `docs/AUTONOMOUS_LOG.md` for the
  step-by-step record and `docs/AUTONOMOUS_SUMMARY.md` for the end-of-run report.
