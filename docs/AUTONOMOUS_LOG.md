# Autonomous run log

Branch: `auto/phase2-close-phase3`. Started 2026-11-09. Plain-language log of
what was done, why, and the numbers behind each step - written for Ram to
read after the fact, not during.

---

## [prep] Baseline commit

Before starting the new steps below, this run committed everything that had
already been reviewed and approved interactively in conversation but never
committed: `generate_answers.py`'s `--model`/`--temperature` flags, Step A's
3 golden-set reference rewrites (making "Not covered" literal), Step B's
`check_sources.py` enforcement and the 7 missing `sources` entries it found,
and the YAML-trailing-newline fix in `judge_answers.py`'s `expand_answers`.

Real example: `q001`'s `v2.8.2` reference ("Set `ConfigDict(populate_by_name=True)`.")
had no `sources` entry before Step B, so `retrieval_eval.py` silently skipped
scoring it instead of counting it as a miss. Step B added
`sources: v2.8.2: "Fields > Field aliases"`, and the Step C rerun (already
done in conversation) showed it's a genuine retrieval miss - hybrid_bm25
doesn't surface that section for this query at rank 2.

All 31 tests passed before this commit. Judgment call: bundled as one commit
rather than reconstructing synthetic step-by-step history for work Ram had
already seen diff-by-diff in conversation - splitting it further would be
cosmetic, not informative.

---

## [E] Judge calibration - code written, run blocked on missing input

Wrote `eval/calibration/score.py` per the modified Step E spec: the rating
column is a CLI argument (`--rater human_label` or `--rater claude_label`,
etc.) instead of hardcoded, so the same script scores either Ram's grading
or a second model's. Reports exact agreement, agreement with
correct+partial merged, a confusion matrix (rows = rater, columns = judge),
and every disagreement - twice: once over all graded rows, once excluding
any row whose note contains "unblinded" (a row the grader saw commentary on
before grading - S01 from the earlier conversation, where I described the
likely label out loud before Ram could grade it blind).

Added `tests/test_calibration_score.py` (7 tests, synthetic CSV/key
fixtures, no real sample needed): rejects a partially-graded CSV, rejects an
out-of-vocabulary label, rejects an unknown sample_id, confirms exact vs
merged agreement counts, confirms the confusion matrix, confirms the
"unblinded" exclusion, confirms a differently-named rating column
(`claude_label`) works. All pass; full suite is 38/38.

---

## [P3-5] Real runs: B done, C generation done, C judging + D interrupted

Dry-run estimate (logged before any real call): grand total $1.62 against
the $10 budget - see the P3-5 commit message for the per-config breakdown.
Ran for real:

- **Config B**: 120/120 rows generated and judged. Spend after: $0.42.
- **Config C**: 120/120 rows generated (`eval/results/phase3_C_answers.json`
  written). Judging was in progress when the background shell running it
  was killed by the harness's own memory-pressure protection - **not a bug
  in this project's code, not a budget stop, not a crash**. Spend at that
  point: $0.74.
- **Config D**: not started.

Per the harness's explicit instruction in that kill notification - "Do not
start it again on your own... start it again only when asked" - this run
stops here rather than resuming config C's judging or starting config D on
its own initiative. `phase3_C_judged.json`, the B-vs-C-vs-D comparison, the
P3-6 report, and the PROGRESS.md/NOTES.md Phase 3 updates are all **not yet
done** and need an explicit go-ahead to continue. Everything generated so
far is cached (`eval/cache/phase3/`, gitignored) and the per-row results
files exist, so resuming costs nothing already paid for - re-running
`python -m eval.phase3_experiment --judge --config C` picks up exactly
where it left off.

---

## [E - revisited] Still blocked on missing input

**Blocked:** the task's step 1 says "Copy `calibration_sample_with_claude_labels.csv`
(Ram will place it in `eval/calibration/`)" - this file does not exist yet
in `eval/calibration/` as of this run. I cannot run `score.py --rater
claude_label` without it, and I am not fabricating Claude's labels myself.
The code is written and tested; the actual scoring run (step 3 of Step E)
is deferred. Rechecking for the file before Step F below, and again at the
end of the run.

Also unresolved for the same reason: the original (human) calibration in
`sample_20261108T211136Z.csv` is still unfilled (Ram has not graded it
either) - so neither rater's actual agreement number exists yet. Step F's
baseline freeze below will say so explicitly in its README, per the modified
instructions ("Provisional: human calibration pending. Model-agreement
check: X%" - X is also pending until the Claude CSV arrives).
