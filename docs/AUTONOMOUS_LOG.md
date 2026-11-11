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

---

## [E] Resumed: CSV repair verified, model-agreement scored

Ram reported that `sample_20261108T211136Z.csv` had been accidentally
overwritten while rebuilding `calibration_sample_with_claude_labels.csv`
(stripping the `claude_label`/`claude_note` columns back out to get the
blind sheet). Before trusting either file, read-only verification: rebuilt
what every cell *should* contain straight from the raw judged file
(`judged_gpt-4o-mini_by_gpt-5.4_20261108T210219Z.json`) plus
`questions.yaml`'s reference lookup, and diffed that against both CSVs on
`sample_id`/`question`/`asked_version`/`ref_v2_4_0`/`ref_v2_8_2`/
`ref_v2_13_5`/`answer` for all 30 samples. The only difference found was
CRLF vs LF line endings inside a handful of multi-line `question`/`answer`
cells (S03, S04, S06, S07, S08, S10, S12-S30's answer field, S08/S22's
question field) - a Windows-tool artifact from the rebuild, not lost or
altered content. Both CSVs also matched each other exactly on every shared
column, including `human_label`/`human_note` (both blank in both, as
expected - Ram's own grading is still pending). Committed both CSVs
(commit `a27c5e8`, tag `[E]`), force-added since
`/eval/calibration/sample_*` is normally gitignored.

Ran `python -m eval.calibration.score --csv
eval/calibration/calibration_sample_with_claude_labels.csv --key
eval/calibration/sample_20261108T211136Z_key.json --rater claude_label`
(read-only, no API calls):

- Exact agreement: **25/30 (83.3%)**, just under the 85% informal target.
- Agreement with `correct`/`partial` merged: **30/30 (100%)**.
- All 5 disagreements (S06, S13, S15, S27, S29) are the same pattern: Claude
  marked an answer `correct` where the judge marked it `partial` because it
  omitted one documented detail from the reference (e.g. not mentioning
  `@abc.abstractmethod` on an otherwise-right "subclass BaseModel and
  abc.ABC" answer). None crossed a correctness boundary - no case where one
  rater said the answer was *right* and the other said it was *wrong*.

This is **model agreement (gpt-5.4 judge vs Claude), not human calibration**
- `sample_20261108T211136Z.csv`'s `human_label` column is still blank, so
Ram's own agreement number doesn't exist yet. Updated
`eval/reports/phase2_baseline/README.md`'s status line and Calibration
section with these numbers, worded that way. Per Step E's rule, made no
changes based on the 5 disagreements - they're recorded for Ram's review,
not auto-resolved. 57/57 tests still pass (no code changed in this step).

---

## [P3-5] Resumed: config C judging finished, config D kicked off

Dry run before resuming (read-only, no cost): confirmed config B and C's
generation are both still fully cached (120/120 each, $0 to regenerate),
config D has 0/120 cached, and the grand-total estimate for everything
remaining (config D generation + rewrite/grade + judging all three
configs) is **$1.4312**, against a running spend of $0.7389 and the $10
budget - well within budget.

Ran `python -m eval.phase3_experiment --judge --config C` in the
foreground: finished immediately, since judging was already most of the
way done before the interruption - only $0.0252 of new spend (most judge
prompts were already in `judge_answers.py`'s own disk cache from before
the harness killed the earlier background shell). Running spend: $0.7641.
`phase3_C_judged.json` now exists.

Ran `python -m eval.phase3_experiment --config D` (generation + judging,
120 rows). This exceeded the tool's 10-minute foreground limit and the
harness itself moved it to a background shell - not something done on this
run's own initiative, and unlike the earlier interruption this one is
being actively watched (a Monitor is tailing its output for completion or
error signatures) rather than left to run unobserved. Result recorded in
the next log entry once it finishes.

Config D finished cleanly (exit 0): 120 rows generated and judged. Final
running spend this session: **$1.0050** of the $10 budget. All of B, C, D
are now fully generated and judged; config A is Phase 2's frozen numbers,
untouched.

---

## [P3-6] Ablation report, written from the raw result files

Recomputed every number in this section directly from
`eval/results/phase3_{B,C,D}_{answers,judged}.json` and
`eval/reports/phase2_baseline/judged.json` (config A) - not from the
dry-run estimate or anything stated earlier in this log. Full table and
discussion in `eval/reports/phase3/README.md`; the key findings, in order
of how much they can be trusted:

1. **Verified real fix**: `q001`/v2.4.0 (NOTES.md's motivating example for
   sibling-part expansion) goes `incorrect` -> `correct` in B, C, and D.
2. **Verified real non-fix**: the grade node never flags any of the 3 named
   "Not covered" fabrications (`q002`/v2.4.0, `q002`/v2.8.2, `q007`/v2.4.0)
   as insufficient context - it judges "is there enough context to answer"
   and these rows retrieve topically-relevant content that just doesn't
   contain this version's answer, a different question from "does this
   version cover this." All 3 are still `incorrect` in every config.
3. **Verified null result**: config C and D's pipeline-refused row sets are
   byte-identical (24/24 rows) - the rewrite node fired on every
   insufficient case in D and recovered 0 of them to sufficient.
4. **Checked, not assumed**: the 6 label changes between C and D all fall
   on rows *outside* that 24-row refused set (the 96 rows both configs sent
   straight to `generate`), and directly comparing the generated answer
   text for those rows shows it differs between the two runs despite an
   identical prompt, model, and temperature=0 - OpenAI-side generation
   non-determinism, the same class of effect as the q011 case in Phase 2,
   confirmed here by text diff rather than inferred.
5. Headline: full-loop (D) accuracy 65.0%/120 (90.8% merged) vs Phase 2's
   frozen 67.5%/120 (90.0% merged) - not a measurable improvement on this
   test set, at ~93% more generation-side token cost than siblings-only
   (config B: $0.0485 -> config D: $0.0934, real tokens from `llm_calls`).

Updated `PROGRESS.md` (Phase 3 -> 100%, overall ~95%, added the full-loop
number as a 4th headline metric, worded as a null/mixed result, not a win)
and `NOTES.md` (filled in the "LangGraph loop (Phase 3)" section the Phase
2 section forward-referenced, and the "Calibration result" placeholder with
Step E's actual numbers). 57/57 tests pass (no code changed - this step was
report-writing from already-generated, already-committed-to-cache data).
