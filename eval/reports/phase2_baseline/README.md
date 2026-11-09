# Phase 2 baseline (frozen)

**Status: Provisional. Human calibration pending. Model-agreement check: pending** -
neither Ram's hand-grading nor a second model's labels have been produced yet for
the 30-row calibration sample (see `docs/AUTONOMOUS_LOG.md`, Step E). The numbers
below are the retrieval and judge results themselves, which don't depend on
calibration - only the "is the judge trustworthy" question is open.

## Headline

Version-aware retrieval answers correctly **67.5%** of the time (81/120); a
baseline that always retrieves from the newest docs, regardless of which
version the user asked about, answers correctly **50.0%** of the time (60/120).
The gap is concentrated in `wrong_version` (baseline: 24/120, aware: 1/120) -
baseline confidently gives the current behavior when asked about an old
version, exactly the failure mode version-awareness targets.

## Retrieval: Pass 2 (version-correct hits), hybrid_bm25 and dense

| category | dense_aware | dense_base | hybrid_bm25_aware | hybrid_bm25_base |
|---|---|---|---|---|
| version_sensitive | 21/27 | 8/27 | 23/27 | 10/27 |
| new_feature | 13/13 | 10/13 | 13/13 | 10/13 |
| removed | 6/6 | 0/6 | 4/6 | 0/6 |
| version_stable | 40/48 | 19/48 | 48/48 | 23/48 |
| **TOTAL** | **80/94** | **37/94** | **88/94** | **43/94** |

94 rows (was 87 before Step B added 7 missing `sources` entries - see the
baseline commit in this log). `hybrid_bm25` is the mode used for answer
generation and judging below.

## Judge: 5-label table (gpt-5.4, unchanged prompt)

**aware - correct rate 67.5%**

| category | correct | partial | wrong_version | refused | incorrect | total |
|---|---|---|---|---|---|---|
| new_feature | 21 | 5 | 1 | 0 | 0 | 27 |
| removed | 10 | 0 | 0 | 2 | 0 | 12 |
| version_sensitive | 17 | 7 | 0 | 2 | 7 | 33 |
| version_stable | 33 | 15 | 0 | 0 | 0 | 48 |
| **TOTAL** | **81** | **27** | **1** | **4** | **7** | 120 |

**baseline - correct rate 50.0%**

| category | correct | partial | wrong_version | refused | incorrect | total |
|---|---|---|---|---|---|---|
| new_feature | 13 | 4 | 10 | 0 | 0 | 27 |
| removed | 6 | 0 | 0 | 6 | 0 | 12 |
| version_sensitive | 10 | 3 | 14 | 6 | 0 | 33 |
| version_stable | 31 | 15 | 0 | 2 | 0 | 48 |
| **TOTAL** | **60** | **22** | **24** | **14** | **0** | 120 |

## Calibration

**Pending.** `eval/calibration/sample_20261108T211136Z.csv` (the blind
30-row sample) is ungraded. `calibration_sample_with_claude_labels.csv`
has not been placed in `eval/calibration/`. `eval/calibration/score.py`
is written and tested (see Step E in the log) but has not been run against
real data. Re-run it once either grading exists:

```
python -m eval.calibration.score --csv eval/calibration/<file>.csv \
    --key eval/calibration/sample_20261108T211136Z_key.json \
    --rater human_label   # or claude_label
```

## Breakdown of aware's `incorrect` answers (version_sensitive, 7 of 33)

Recomputed directly from `judged.json` and `retrieval_results.json` in this
folder, not from an earlier conversation's numbers (two of the original 8
flagged records moved out of this bucket after Steps A/B fixed the golden
set's wording and missing sources - see the log).

| cause | count | examples |
|---|---|---|
| Fabricated an answer where the reference is genuinely "Not covered" | 3 | q002/v2.4.0, q002/v2.8.2, q007/v2.4.0 |
| Split section, wrong part retrieved | 2 | q001/v2.4.0 (3 parts, only part 1 retrieved - `populate_by_name` is in part 3), q007/v2.8.2 (6 parts, partial) |
| Clean retrieval miss (golden section not retrieved at all) | 2 | q001/v2.8.2, q022/v2.4.0 |

None of the 7 are "section retrieved whole, answer still wrong" - every
`aware` miss in this category traces to either a genuine docs gap the model
should have refused on, or an incomplete retrieval, not a misread of
complete, correct context.

## Known limitations

- **`is_hit` over-credits split sections.** The matching rule counts a hit
  if *any* part of a multi-part section is retrieved, so Pass 1/Pass 2 "hit"
  rates don't distinguish "retrieved the one part that answers the
  question" from "retrieved an unrelated part of the same section." Of 81
  version-correct `hybrid_bm25`/aware hits (on the pre-Step-B retrieval
  file), 14 were on split sections and 10 of those retrieved fewer than all
  parts - q001/v2.4.0 above is the sharpest example, where the retrieved
  part is specifically the one that does *not* contain the answer.
- **Cosmetic text changes between versions can make a "version_stable"
  question's baseline retrieval miss in Pass 2**, even though the golden
  *answer* is unchanged. Real example: q010's source heading
  `Models > Dynamic model creation` is split across the SCD2 history into a
  chunk valid only at rank 1 and a separate chunk valid only at rank 2 - by
  rank 3 the section has grown enough to be split into `(part N)` chunks
  entirely. Baseline always retrieves at rank 3, so for q010 at v2.4.0/v2.8.2
  it necessarily retrieves content that is *structurally* invalid at the
  asked rank, regardless of how good the retrieval itself is - this is true
  for any `version_stable` question whose underlying text was edited (even
  trivially) between versions. 25 of `version_stable`'s 48 rows miss
  baseline's Pass 2 for exactly this reason, not because the concept
  actually changed.

## How to reproduce

```
python -m eval.retrieval_eval                 # retrieval_results.json
python -m eval.generate_answers                # answers.json (needs ANSWER_MODEL)
python -m eval.judge_answers --answers <file>  # judged.json (needs JUDGE_MODEL)
python -m eval.calibration.make_sample         # calibration sample
python -m eval.calibration.score --csv ... --key ...  # once graded
```

All of the above use `config.py`'s settings (`.env`) and the cached
embeddings/answers/judgments under `eval/cache/` - a rerun with an unchanged
prompt makes 0 further API calls. See `config_snapshot.json` in this folder
for the exact models, temperatures, retrieval parameters, and the git commit
and `questions.yaml` hash this baseline was frozen from.
