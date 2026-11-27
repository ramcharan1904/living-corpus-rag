# Progress

## Phases

| phase | description | status |
|---|---|---|
| 1 | Medallion ingestion (Bronze/Silver/Gold), pgvector + BM25/hybrid retrieval, retrieval eval harness | 100% |
| 2 | Answer generation (aware vs baseline) + LLM judge, golden-set fixes, frozen baseline, calibrated | 100% |
| 3 | LangGraph loop: sibling-part expansion, relevance grading, query rewrite; A-D ablation | 100% |

Phase 2's own numbers (retrieval, generation, judging) are complete and frozen in
`eval/reports/phase2_baseline/`. Both calibration ratings are now in: human (Ram)
vs judge 76.7% exact / 100% merged, model agreement (judge vs Claude) 83.3% exact
/ 100% merged - see that folder's README for the full breakdown and every
disagreement.

**Overall: 100%** (Phases 1-3 complete, judge calibrated against both a human
and a second model).

## The headline numbers

| metric | value |
|---|---|
| Retrieval recall, version-aware (hybrid_bm25, version-correct) | 88/94 (93.6%) |
| Answer accuracy, version-aware (Phase 2, frozen) | 67.5% (81/120 correct) |
| Answer accuracy, baseline (always latest docs) | 50.0% (60/120 correct) |
| Answer accuracy, Phase 3 full loop (config D: siblings + grade + rewrite) | 65.0% (78/120 correct), 90.8% merged - not distinguishably better than the frozen baseline above, at ~93% more generation-side tokens than siblings-only (config B); see `eval/reports/phase3/README.md` |

The gap between the second and third numbers is the entire point of this project:
retrieving from the version the user is actually on, instead of always the newest
docs, measurably changes whether the generated answer is right. The fourth number
is Phase 3's honest result: the loop fixed one concrete, verified failure mode
(split-section retrieval) but not the other targeted one (context that is
topically relevant but version-wrong), and cost materially more tokens to do it.

## Log

- **2026-11-09**: Autonomous run (branch `auto/phase2-close-phase3`) closed out
  Phase 2 (golden-set fixes, frozen baseline report, generic calibration scorer)
  and began Phase 3 (LangGraph loop). See `docs/AUTONOMOUS_LOG.md` for the
  step-by-step record and `docs/AUTONOMOUS_SUMMARY.md` for the end-of-run report.
- **2026-11-11**: Same run, resumed after a harness-level interruption. Closed
  Step E (model-agreement calibration scored, both calibration CSVs committed)
  and finished Phase 3 (configs C and D generated/judged for real; full A-D
  ablation written up in `eval/reports/phase3/README.md`). Total real API
  spend this session: $1.0050 of the $10 budget.
- **2026-11-26**: Ram graded the 30-row calibration sample by hand. Human vs
  judge: 76.7% exact, 100% merged, 7 disagreements (6 judge-stricter, 1 where
  the human caught a documented caveat the judge missed). This was the one
  item left open from the autonomous run - the project is now complete.
