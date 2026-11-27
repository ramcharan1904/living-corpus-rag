# Autonomous run summary: close Phase 2, build and measure Phase 3

Branch `auto/phase2-close-phase3`, 13 commits, never touched `main`. Started
2026-11-09, finished 2026-11-11 after one pause for a harness-level
interruption and a resume instruction. Step-by-step detail is in
`docs/AUTONOMOUS_LOG.md`; this is the end-of-run report the original task
asked for - what was done, the numbers, every judgment call and why,
suspected golden-set issues, what still needs human review, and total spend.
**This run stops here. Phase 4 was not started, per the task's own
instruction.**

> **Update, 2026-11-26**: the one item this report listed as needing human
> review - Ram's hand-grading of the 30-row calibration sample - is now
> done. Human vs judge: 76.7% exact, 100% merged, 7 disagreements (6
> judge-stricter on `partial`, 1 where Ram caught a documented caveat the
> judge missed). See `docs/AUTONOMOUS_LOG.md`'s closing `[E]` entry and
> `eval/reports/phase2_baseline/README.md`'s Calibration section for the
> full breakdown. Nothing else in this report has changed.

## What was done

**Part 1 - close Phase 2:**
- Carried over the Phase 2 work that had already been reviewed and approved
  interactively, but never committed (`[prep]`).
- Wrote a rater-agnostic calibration scorer, `eval/calibration/score.py`
  (`[E]`), then - once Ram placed `calibration_sample_with_claude_labels.csv`
  and a mid-run correction to a CSV that had been accidentally overwritten -
  verified that CSV byte-for-byte against the raw judged file before trusting
  it, committed both calibration CSVs, and scored Claude's labels against the
  judge's: **83.3% exact, 100% merged** (`[E]`, both halves).
- Froze `eval/reports/phase2_baseline/` (`[F]`) and wrote up `PROGRESS.md`/
  `NOTES.md` for Phase 2 (`[G]`).

**Part 2 - build and measure Phase 3 (the LangGraph loop):**
- `retrieval/sibling_expansion.py` (`[P3-1]`), `graph/grade.py` +
  `graph/rewrite.py` + `graph/generate.py` (`[P3-2]`/`[P3-3]`), one
  configurable `graph/pipeline.py` (`[P3-4]`), and `eval/phase3_experiment.py`
  to run and judge the A-D ablation with a real budget tracker (`[P3-5]`).
- Ran configs B, C, D for real (120 rows each, generated and judged); config
  A is Phase 2's own frozen numbers, never rerun. One run (config C's
  judging) was interrupted mid-way by the harness's own memory-pressure
  protection - not resumed until explicitly told to, then finished watched by
  a Monitor rather than left running unobserved. Config D exceeded the tool's
  10-minute foreground limit and was moved to a background shell by the
  harness itself; same watched-rather-than-abandoned handling.
- Wrote `eval/reports/phase3/README.md` (`[P3-6]`) with every number
  recomputed from the raw result files, and updated `PROGRESS.md`/`NOTES.md`.
- Backfilled narrative log entries for `[F]`, `[G]`, `[P3-1]` through
  `[P3-4]`, which had detailed commit messages but no plain-language section
  in the running log - a gap against this run's own logging rule.

## Key numbers

| metric | value |
|---|---|
| Retrieval recall, version-aware (hybrid_bm25) | 88/94 (93.6%) |
| Answer accuracy, version-aware (Phase 2, frozen) | 67.5% (81/120) |
| Answer accuracy, baseline (always latest docs) | 50.0% (60/120) |
| Answer accuracy, Phase 3 full loop (config D) | 65.0% (78/120), 90.8% merged |
| Calibration: judge vs Claude (model agreement) | 83.3% exact, 100% merged |
| Calibration: judge vs Ram (human) | **not yet available** - still blank |
| Total real API spend, this session's tracked work | **$1.0050** of the $10 budget |

Phase 3's honest result: **not a net win on raw accuracy.** One of its two
targeted failure modes is concretely fixed (the split-section case,
`q001`/v2.4.0, verified fixed in every sibling-expansion config); the other
(the 3 named "Not covered" fabrications) is not, and the reason is specific
and diagnosable, not a tuning gap - see below. The rewrite node recovered
**0 of 24** insufficient-graded rows in this run; config C and D's refused-row
sets are byte-identical, and the apparent small differences elsewhere between
C and D were checked directly (answer-text diff) and traced to OpenAI
generation-level non-determinism at temperature 0, not the rewrite mechanism.
Full discussion in `eval/reports/phase3/README.md`.

## Every judgment call, and why

1. **Bundled already-reviewed Phase 2 work into one `[prep]` commit** instead
   of reconstructing synthetic step-by-step history - Ram had already seen it
   diff-by-diff in conversation; splitting it further would be cosmetic.
2. **Treated "no `sources` entry" and "reference says Not covered" as two
   independent facts**, never inferring one from the other - this was an
   identified, named analysis mistake from before this run, now enforced in
   code (`check_sources.py`).
3. **Fixed the SQL `LIKE` underscore-wildcard bug** (`_` matches any
   character, over-matching almost every Pydantic identifier) via escaped
   `LIKE ... ESCAPE '\\'` in `retrieval/sibling_expansion.py`, rather than
   leaving it only fixed in one-off analysis scripts.
4. **Did not restart config C's judging or start config D** when the harness
   killed the background shell running it, per that notification's explicit
   instruction - reported the exact partial state instead, and waited for
   Ram's own "continue" before resuming.
5. **Ran the resumed paid steps watched, not fire-and-forget**: config D's
   run exceeded the tool's foreground timeout and the harness itself moved
   it to background (not a choice made here), but it was actively monitored
   via the `Monitor` tool rather than left to run unobserved the way the
   earlier, killed run had been.
6. **Verified the rebuilt calibration CSV against the raw judged file
   byte-for-byte** before committing or scoring it, rather than trusting
   "it looks the same" - found the only difference was CRLF vs LF inside
   multi-line cells (a Windows-tool artifact), not lost content.
7. **Force-added two gitignored files** (`/eval/calibration/sample_*` is
   normally a generated-artifact ignore rule) because Ram explicitly asked
   for them committed now that one carries Claude's calibration labels -
   not a general bypass of the ignore rule.
8. **Described the Claude-vs-judge number everywhere as "model agreement,"
   never "human calibration,"** per the explicit instruction, and made no
   changes based on the 5 disagreements found - they're recorded for Ram's
   review, not auto-resolved, per Step E's own rule.
9. **Built one configurable LangGraph** (`graph/pipeline.py`, three boolean
   flags) instead of four hand-built graphs for configs B/C/D (and the
   implicit baseline shape) - one artifact to test instead of four,
   validated by 7 mocked tests covering every routing branch.
10. **Used worst-case call-count assumptions for the dry-run cost estimate**,
    since the true call count depends on grading outcomes decided at run
    time - a bound, not a prediction, stated as such in the script's own
    docstring and in the dry-run output.
11. **Diagnosed the C-vs-D label movement by direct evidence, not
    assumption**: checked that the refused-row sets were identical before
    concluding the rewrite node had zero effect, and diffed the actual
    generated answer text for the rows that did change label before
    attributing the cause to generation noise rather than the feature under
    test.
12. **Reported Phase 3's result as flat/mixed, not framed as a success** -
    the raw numbers don't support a win, and the earlier project history
    (the q011 correction) already established that this project's standard
    is to report what the data shows, not what the narrative would prefer.
13. **Recomputed every summary number from the current result files** at
    each stage rather than carrying forward numbers stated earlier in this
    log or in conversation - caught, for example, that the `aware`-
    `incorrect` breakdown changed from 8 to 7 records after Steps A/B/D's
    fixes, and that config D's merged accuracy (90.8%) differs slightly
    from B/C's (90.0%) only because of the generation-noise effect in
    point 11, not a real additional gain.

## Suspected golden-set issues

None left open. The two known issues from before this run (reference
answers that meant "not covered" without saying so literally; 7 missing
`sources` entries) were fixed in Steps A and B and are enforced against in
code going forward (`check_sources.py`'s `check_missing_sources`). No new
golden-set issues were found during Phase 3 - the grading-node gap below is
a *design* gap in `graph/grade.py`, not a defect in `questions.yaml`.

## What needs human review

1. **Ram's own hand-grading of `eval/calibration/sample_20261108T211136Z.csv`.**
   `human_label` is still blank for all 30 rows - this is the one genuinely
   incomplete item from the original task list, and it can't be filled in by
   this run without fabricating a human's judgment.
2. **The 5 judge-vs-Claude disagreements** (`score.py`'s output, all
   `correct` (Claude) vs `partial` (judge) on an answer that's right but
   missing one documented detail) - worth a look to decide whether the
   judge's `partial` bar is calibrated the way Ram wants, independent of
   whether Claude or the judge is "more right."
3. **The `gpt-5.4` pricing placeholder** in `eval/phase3_experiment.py` -
   assumed comparable to a frontier-tier model since this project has no
   published rate for it; the $1.0050 spend figure is only as accurate as
   that assumption. Worth checking against the actual OpenAI billing
   dashboard if the real number matters beyond staying under this run's $10
   cap.
4. **The grading-node design gap** found in Phase 3: `graph/grade.py` checks
   "is there enough context to answer," which cannot catch "the context is
   topically relevant but doesn't cover *this version*." Fixing this
   generally (not by hand-tuning to the 3 known fabrication cases, which the
   no-per-question-hacks rule rules out) is a real open design question for
   whoever picks up Phase 4 or a Phase 3 revision.
5. **Whether the rewrite node is worth keeping at all** - it added real
   token cost (24 extra grade calls + 24 rewrite calls) for zero measured
   recoveries in this experiment. That could be this test set's specific
   questions rather than a general property of the approach; it would take
   a different/larger sample to tell, which is a scope and budget decision
   for Ram, not something to decide unilaterally here.

## Total API spend

**$1.0050** of the $10 budget, tracked for real by
`eval/cache/phase3/spend_tracker.json` across every call this script made
in this session (config B/C/D generation, rewrite, and grading calls, plus
an estimate for each real judge call - `judge_answers.py` doesn't return
token usage, so judging spend is tracked by the same placeholder-size
estimate used in the dry run, not exact token counts). This does **not**
include whatever was spent on the interactive Phase 2 work before this
autonomous run started (the original `generate_answers.py`/`judge_answers.py`
runs that produced `eval/reports/phase2_baseline/`'s frozen files) - that
work predates `phase3_experiment.py`'s spend tracker and was never
instrumented, so no comparable number exists for it.

## Stopping here

Per the task's own final instruction: this run stops at this summary. Phase
4 was not started, and no further API calls or commits are planned beyond
this report.
