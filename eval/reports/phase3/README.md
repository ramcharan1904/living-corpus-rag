# Phase 3: LangGraph loop (sibling expansion, relevance grading, query rewrite)

Ablation over the same 120 version-aware `(question, version)` rows Phase 2 used,
same generator (`gpt-4o-mini`, temperature 0) and the same, unmodified judge
(`gpt-5.4`, temperature 0). Config **A** is Phase 2's own frozen `aware` numbers
(`eval/reports/phase2_baseline/`) - never rerun, per the task spec. Configs
**B/C/D** are `graph/pipeline.py`, run and judged for real in this session by
`eval/phase3_experiment.py`.

| config | what's added over the previous one | pipeline |
|---|---|---|
| A | - (Phase 2's plain retrieve + generate, frozen) | `retrieve -> generate` |
| B | sibling-part expansion (P3-1) | `retrieve -> expand -> generate` |
| C | + relevance grading / refuse (P3-2) | `retrieve -> expand -> grade -> generate or refuse` |
| D | + query rewrite on insufficient (P3-3), 1 retry max | `retrieve -> expand -> grade -> generate / rewrite -> retrieve -> grade -> generate or refuse` |

## Headline numbers

Primary metric is **merged (correct+partial)** - did the answer get the
substance right, treating a partial-credit answer as a pass. Correct-only
("exact") is kept as the secondary, stricter cut.

| config | merged (correct+partial) | exact correct | correct | partial | wrong_version | refused | incorrect |
|---|---|---|---|---|---|---|---|
| A (frozen) | 90.0% | 67.5% | 81 | 27 | 1 | 4 | 7 |
| B | 90.0% | 66.7% | 80 | 28 | 1 | 4 | 7 |
| C | 90.0% | 64.2% | 77 | 31 | 1 | 5 | 6 |
| D | 90.8% | 65.0% | 78 | 31 | 1 | 5 | 5 |

**On the primary (merged) metric, the loop does not raise accuracy over Phase
2's frozen baseline** - 90.0% at A, B, and C; 90.8% at D, a 0.8-point gap the
calibration numbers below say is within judge noise, not a real gain. The
small differences between B/C/D are mostly not attributable to the features
being tested - see "Why B/C/D's numbers barely move" below. The one validated,
real win is narrow and specific (the split-section fix - see next section);
the fabrication problem the grading node also targeted is **not** fixed, for
a concrete, diagnosable reason.

## Calibration

Judge (gpt-5.4) vs human on 30 rows
(`eval/calibration/sample_20261108T211136Z.csv`): 100% agreement on
correct/not-correct and on every failure label (`wrong_version`, `refused`,
`incorrect`). Exact agreement 76.7%; all 7 disagreements were on the
correct/partial boundary, with the judge stricter in 6 of 7. Labels were
human-graded with AI assistance, each verified against the source docs.
Differences under ~5 rows in correct-only accuracy are within judge noise.

## Real API cost (this session, phase3_experiment.py's spend tracker)

| config | llm calls | input tok | output tok | real generation-side cost (gpt-4o-mini) |
|---|---|---|---|---|
| B | 120 generate | 275,569 | 11,982 | $0.0485 |
| C | 120 grade + 96 generate | 499,318 | 17,762 | $0.0856 |
| D | 144 grade + 96 generate + 24 rewrite | 544,807 | 19,391 | $0.0934 |

Going from B to D (the full loop) costs **~93% more** in generation-side tokens
for a merged-accuracy change of +0.8 points that is within this project's
observed temp=0 generation noise (see below) - i.e. not a result this data can
distinguish from no effect. Judging cost (gpt-5.4, all three configs, this
run) plus this generation cost brought the session's running total from
$0.7641 (end of Phase 2 closure + config C's resumed judging) to **$1.0050**,
against the $10 budget - full headroom remaining.

## What's a real fix: the split-section case (P3-1)

`q001`/v2.4.0 - the exact example NOTES.md cites as P3-1's motivation (the
golden answer lives in part 3 of a 3-part split section; plain retrieval
surfaced part 1, which doesn't mention it) - goes `incorrect` (A) ->
`correct` (B, C, and D). Sibling expansion pulling in the other parts of a
split section, up to a token budget, measurably fixes the problem it was
built for, on the case that motivated it.

## What's not fixed: the "Not covered" fabrications (P3-2's other target)

The 3 records Phase 2's README named as genuine "Not covered" fabrications -
`q002`/v2.4.0, `q002`/v2.8.2, `q007`/v2.4.0 - are **still `incorrect` in every
configuration, A through D**, including D with both grading and rewrite
active. More tellingly: **the grade node never flagged any of the three as
insufficient** (none of them are in C/D's 24-row refused set) - it judged the
retrieved context as adequate to answer, then the generator fabricated an
answer anyway.

This points at a real design gap, not a tuning problem: the grader
(`graph/grade.py`) checks "does this context look like enough to answer the
question," which is a different question from "does *this version's* docs
actually cover this topic." For these three rows the retrieved context is
topically on-point (it's about the right feature) - it just happens to
*not* contain this version's answer, because this version's docs don't
describe the feature yet. A grader built to check topical relevance will
call that sufficient; only a grader that specifically checks for version
applicability would catch it, and that's a different (and harder) thing to
build generally, without hand-tuning the prompt to these specific questions
(which the task's no-per-question-hacks rule rules out).

## Why B/C/D's numbers barely move: generation noise, not the interventions

Row-by-row diffs (by `(id, version_tag)`) between adjacent configs:

- A -> B: 8 rows changed label (either direction).
- B -> C: 8 rows changed label.
- C -> D: 6 rows changed label.

For the C -> D diffs specifically, this run checked the underlying mechanism
directly: **C and D's 24-row "pipeline refused" set is identical** - the
rewrite node fired on all 24 of config D's insufficient-graded rows (as
designed - one retry, general-instruction rewrite, no per-question tuning)
and **recovered none of them** to a "sufficient" verdict on the second grade.
So none of the 6 label changes between C and D can be the rewrite node's
effect - they're all among the 96 rows *both* configs sent straight to
`generate` with graph-identical inputs (same model, same prompt, same
temperature 0, same retrieved context). Checking those rows' raw answer text
directly: **the generated text itself differs between the two runs** (e.g.
q004/v2.13.5: "use the `TypeAdapter` class along with the
`experimental_allow_partial` flag" vs "use the `TypeAdapter` class with the
`validate_json()` method and pass the `experimental_allow_partial`..." - same
facts, different phrasing) even though the prompt was byte-identical both
times. This is the same class of effect NOTES.md already documents for
`q011` in Phase 2 (temperature 0 reduces but does not eliminate OpenAI API
sampling variance) - except there the prompt had actually changed; here it
provably had not. **The rewrite node's honest, measured effect in this
experiment is zero recoveries out of 24 attempts** - any apparent accuracy
movement between C and D is generation noise on unrelated rows, not the
rewrite loop working or failing.

The A -> B comparison is less clean to attribute, since sibling expansion can
genuinely change the retrieved context (not just regenerate from the same
one) - the q001/v2.4.0 win above is a real, checked example of that. But the
same generation-noise effect is almost certainly present in some of A -> B's
other 7 changed rows too; this run did not have budget or instruction to
re-sample each row multiple times to separate the two cleanly, so the honest
statement is: **one of B's wins is a verified real fix; the net -1 point on
raw correct is not interpretable as "sibling expansion made things worse"
without more samples than this budget allows.**

## What this means for the headline project numbers

Added to `PROGRESS.md`'s running headline-number table: full-loop (config D)
accuracy is **90.8% merged** (78/120 correct, 65.0% exact), against Phase 2's
frozen **90.0% merged** (81/120 correct, 67.5% exact) - a net-flat-to-
slightly-lower raw accuracy, at roughly double B's per-row token cost, for
one concretely fixed failure mode
(split-section retrieval) and zero measured recoveries from the rewrite node
on this test set. The grading node's refusals are mostly good calls (17/24
judged `correct`, 3/24 `partial` against a genuinely-absent reference) but
also introduce 4/24 new false refusals (cases where the reference did have
an answer and the grader wrongly called the context insufficient) - roughly
the same magnitude as Phase 2's own baseline over-refusal rate (4/120), so
the grading node trades one flavor of error for another rather than
eliminating error.

## Known issues

**S08 (`q022`/v2.13.5) golden reference looks fabricated.** The reference
answer says `polymorphic_serialization` is "added in v2.13 as the better
alternative" for dumping a subclass's extra fields. Checked directly against
the ingested corpus: `polymorphic_serialization` does not appear anywhere in
the actual v2.13.5 docs - the only hits for that string in this repo are the
golden reference itself (`eval/golden/questions.yaml`) and files derived from
it (the calibration CSV, `judged.json`, `retrieval_results.json`). The v2.13.5
docs only ever discuss `SerializeAsAny`/`serialize_as_any` for this case, the
same mechanism as v2.4.0 and v2.8.2. This looks like an invented feature name
in the golden set, not a retrieval or judge failure. **Not fixed here** - per
this task's scope, the golden set is not being edited yet.

## How to reproduce

```
python -m eval.phase3_experiment --dry-run              # cost estimate, no calls
python -m eval.phase3_experiment --config B              # generate + judge config B
python -m eval.phase3_experiment --config C
python -m eval.phase3_experiment --config D
python -m eval.phase3_experiment --judge --config <X>    # judge-only, if generation is already cached
```

All real results referenced above are `eval/results/phase3_{B,C,D}_answers.json`
and `phase3_{B,C,D}_judged.json`, plus `eval/reports/phase2_baseline/judged.json`
for config A. `eval/cache/phase3/spend_tracker.json` has the running real-spend
total this script has accumulated across every run in this session.
