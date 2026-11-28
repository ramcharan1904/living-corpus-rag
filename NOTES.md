# Notes

## Answer generation and judge (Phase 2)

### Model choices and pinned versions, and why small generator / strong judge

Generator: `gpt-4o-mini` (pinned `gpt-4o-mini-2024-07-18` per the Phase 3 task
spec), temperature 0. Judge: `gpt-5.4` (pinned `gpt-5.4-2026-03-05`),
temperature 0. Deliberately asymmetric: a weak/cheap generator is the
realistic deployment case (most RAG products don't run their largest model
for every answer), while a strong judge is only run 192 times per sample
(after dedup) rather than per-user-request, so its extra cost is affordable
and its extra reasoning capacity matters more for the harder job - telling
`wrong_version` apart from `incorrect` requires holding three reference
answers in mind simultaneously, not just checking one.

Caveat: neither `generate_answers.py` nor `judge_answers.py` persists the
dated snapshot the API actually resolved an alias to (no `response.model`
capture) - the pinned strings above are as specified in the task, not
independently verified from a response field. See
`eval/reports/phase2_baseline/config_snapshot.json`.

### The 5 labels, and why `refused` was added

`correct`, `partial`, `wrong_version`, `incorrect` cover "does the answer
match," but a system can also fail by being *too* cautious - admitting it
doesn't know when the docs actually do cover the question. Without a
distinct `refused` label, that failure would have to be lumped into
`incorrect` (technically true - it doesn't match the reference - but it
hides a different, arguably less bad, failure mode from the count). Keeping
it separate makes `removed`'s numbers legible: aware's `removed` column is
10 correct / 2 refused / 0 incorrect - it never fabricates, it sometimes
over-refuses, and baseline is the mirror image (6 correct / 6 refused),
exactly tracking which "removed" questions still work by coincidence versus
which trigger the newest docs' absence.

### Dedup findings (240 / 200 / 192)

Every question gets 2 versions' worth of overlap built in: aware and
baseline at rank 3 (the newest version) retrieve identically and declare
the same user version, so their prompts are byte-identical by construction
- not a bug to work around, a property to exploit. On an empty answer
cache, 240 raw (question, version, variant) units collapsed to 200 unique
generation prompts; after the golden-set text rewrites in Step A touched a
handful of reference answers (which appear in *every* judge prompt for that
question, not just the asked version's), the judge's 240 units collapsed to
192 unique prompts, and a dry run after Step A correctly reported only 10
calls needed (not all 192) - the rewrites didn't touch most questions, so
most cache entries survived.

### A relabel that looked like non-determinism but wasn't

After Step A's rewrites, rerunning the judge changed exactly 2 labels out
of 240. One of them, `q011`/v2.8.2/aware (`incorrect` -> `partial`), was
initially (wrongly) reported as same-prompt non-determinism - the asked
version (v2.8.2), its own reference text, and the generated answer were all
unchanged between runs, so it looked like the same prompt produced a
different label. It wasn't: `build_judge_messages` puts *all three*
versions' references in every prompt, and Step A rewrote q011's v2.4.0
reference (`"Not documented. ..."` -> `"Not covered. ..."`). That one line,
elsewhere in the same prompt, was the only thing that changed - a real case
of prompt sensitivity on a borderline answer (one point covered, one
missed), not the judge disagreeing with itself on identical input. Worth
remembering generally: because the judge prompt shows all three references,
editing *any* version's reference can move the judge's label for every
*other* asked-version of that same question, not just the one edited.

### The q001 split-section case

`q001`/v2.4.0 asks how to accept field names as well as aliases. The golden
answer (`ConfigDict(populate_by_name=True)`) lives in `Fields > Field
aliases`, which chunking split into 3 parts - and `populate_by_name` is
only in part 3. Retrieval surfaced part 1, which doesn't mention it; the
model then answered confidently with `Field(alias=...)` instead, which the
judge correctly labeled `incorrect`. This is the concrete case behind
Phase 3's sibling-part-expansion fix (P3-1): the *section* was found, but
the chunk boundary happened to fall across the part that actually answers
the question.

### The corrected breakdown of aware's `incorrect` answers

An earlier analysis pass claimed most of aware's `version_sensitive`
`incorrect` records were cases where the reference is "Not covered." That
was wrong - it came from checking whether `retrieval_eval`'s `sources` dict
had an entry for that version, which is a different, independent fact from
whether the *reference text* says "Not covered" (see the next section). The
corrected breakdown, recomputed after Steps A and B fixed the golden set, is
in `eval/reports/phase2_baseline/README.md`: of 7 `incorrect` rows, 3 are
genuine "Not covered" fabrications, 2 are the split-section problem above,
and 2 are clean retrieval misses - none are "retrieved the whole right
section and still got it wrong."

### The golden-set fixes (Steps A and B)

**Step A**: 3 reference answers meant "the docs are silent" without saying
so literally (`"No dedicated guidance; ..."`, `"Not documented. ..."`) -
rewritten to start with the literal text `Not covered.`, since the judge
prompt's refusal rule keys off that exact phrase. **Step B**:
`check_sources.py` now *enforces* that every reference not starting with
`Not covered` has a `sources` entry, instead of just checking the
entries that already exist - this caught 7 missing entries
(`q001`/v2.8.2, `q020`/v2.4.0+v2.8.2, `q022`/v2.8.2, `q024`/v2.4.0+v2.8.2,
`q028`/v2.8.2), each resolved by searching `raw_text` (literal substring,
not SQL `LIKE`'s wildcarded underscore - see below) for the reference's key
identifier and verifying the resulting heading against the real docs.

### The analysis mistake: "no sources entry" != "Not covered"

These are independent facts about a `(question, version)` pair, and
conflating them produced two distinct wrong conclusions over the course of
this project: (1) a retrieval-analysis script treated a missing `sources`
entry as proof the reference was "Not covered," wrongly labeling q001/v2.8.2
and both q002 rows; (2) separately, several ad hoc identifier-leakage
searches used SQL `LIKE '%identifier%'`, where `_` is a wildcard matching
*any* character, not a literal underscore - since almost every interesting
Pydantic identifier contains one (`populate_by_name`, `__pydantic_config__`),
this made every such search looser than intended. It only ever over-matches
(a strict superset of the literal search), so a "confirmed absent" result
survives the bug, but a specific heading proposal built from it does not -
caught when `__pydantic_config__` "matched" a chunk that, read directly,
didn't contain the string at all. Fixed by using Postgres `position(needle
in haystack) > 0` wherever this project does a literal substring search
over `raw_text`.

The rule now enforced in code (`check_sources.py`), not just documentation:
a reference answer's "Not covered" status is decided *only* by whether its
own text starts with that literal string - never inferred from whether a
`sources` entry happens to exist.

### Calibration result

Both ratings of the same blind 30-row sample are in. **Human (Ram) vs
judge: 23/30 exact (76.7%), 30/30 merged (100%).** **Model agreement (gpt-5.4
judge vs Claude): 25/30 exact (83.3%), 30/30 merged (100%).** In both cases,
nearly every exact disagreement is the same shape - the judge applying
`partial` more strictly than the other rater for an answer that's
substantively right but missing one documented detail - and no disagreement
in either comparison crossed a correctness boundary. One disagreement ran
the other way and is worth keeping in mind: on `q004`/v2.13.5, Ram's human
grading caught a real documented caveat (plain `BaseModel` doesn't support
partial validation per the docs' own Limitations section) that the judge's
`correct` label missed. Conclusion: **the judge is trustworthy on
correctness; its `partial` bar runs stricter than a human's or a second
model's.** Full breakdown and every disagreement:
`eval/reports/phase2_baseline/README.md`'s Calibration section.

### Phase 3 targets

1. **Relevance grading** - a cheap model call that checks whether retrieved
   context actually answers the question before generation runs, so the
   system can refuse or retry instead of generating from insufficient
   context (targets the "Not covered" fabrication failures above).
2. **Sibling-part retrieval** - when a retrieved chunk is part of a split
   section, pull in its siblings up to a token budget (targets the q001
   split-section failure above).
3. **Query rewrite** - if the grade says the context is insufficient,
   rewrite the question into documentation-style vocabulary and retry once
   (targets vocabulary mismatches like "turn off" vs "Disabling").

## LangGraph loop (Phase 3)

Full ablation, numbers, and the real API cost in
`eval/reports/phase3/README.md`. Summary: of the three targets above, only
**sibling-part retrieval** has a verified, concrete win - `q001`/v2.4.0 (the
motivating example) goes `incorrect` -> `correct` in every configuration
that includes it (B, C, D). **Relevance grading** does not fix the "Not
covered" fabrication cases it also targeted: for all 3 named fabrications
(`q002`/v2.4.0, `q002`/v2.8.2, `q007`/v2.4.0), the grader judged the
retrieved context *sufficient* (none entered the refused set), because those
rows retrieve topically-relevant content that simply doesn't contain this
version's answer - "is there enough context to answer" and "does this
version's docs cover this" are different questions, and a general-purpose
(non-per-question-tuned) sufficiency grader only answers the first one.
**Query rewrite** recovered **0 of 24** insufficient-graded rows to
sufficient on its one retry, in this run - config C and D's refused-row set
is byte-identical, so the small label movements observed between them trace
to generation-level non-determinism on unrelated, already-sufficient rows
(same root cause as the q011 case above - OpenAI temp=0 is not perfectly
reproducible - except here the prompt provably did not change at all, only
the sampled output did).

Net effect: full-loop accuracy (config D, 65.0%/90.8% merged) is not
distinguishably better than Phase 2's frozen baseline (67.5%/90.0%) on this
test set, at roughly double B's per-row token cost. The grading node is a
real but imperfect trade: 20/24 of its refusals are good or close calls
against the reference, but 4/24 are new false refusals, about the same
magnitude as Phase 2's own baseline over-refusal rate.

### 2026-11-28: Parent-section expansion (F1/F2): tried and reverted

Motivated by `eval/reports/rerank_ceiling/`: several retrieval misses had a
top-5 chunk sharing the gold chunk's immediate parent heading, suggesting a
"pull in sibling subsections" expansion (distinct from `sibling_expansion.py`'s
same-section split-part pulling) might recover them. Built as
`retrieval/parent_expansion.py` plus two `graph/pipeline.py` configs on top of
B: **F1** (expand on every query) and **F2** (generate first with a
structured `covered` self-report; only expand and regenerate once if
`covered=False`). Ran both for real over all 120 version-aware rows,
unchanged judge.

**Results vs B** (120 rows each): B is 66.7% correct-only / 90.0% merged.
F1 is 65.8% / 88.3%. F2 is 61.7% / 88.3%. Both configs land *below* B on
every accuracy metric, at ~40% more tokens/query (B: 2,396; F1: 3,421; F2:
3,353) for a combined generation+judging cost of $0.34 (F1) and $0.40 (F2).
Not a win on any axis.

**The one real recovery**: `q022`/v2.13.5 (`refused` -> `partial` in both
F1 and F2) - parent expansion correctly pulled in chunk 738
(`polymorphic_serialization`) and the generator used it.

**A retrieval fix that didn't become a generation fix**: `q022`/v2.4.0 was
expected to recover too (same parent-sharing pattern), but didn't. Traced it
directly - the correct gold chunk (111, "Serializing with duck-typing") WAS
successfully pulled into context by parent expansion, confirmed by
re-running retrieve -> expand -> expand_parents for this exact row. The
generator still answered wrong (`extra='allow'`, a real but version-wrong
feature) despite having the right material available. Having the answer in
context isn't sufficient if the model doesn't use it - a different failure
mode than "retrieval never found it."

**Dangerous regressions**: `q021`/v2.8.2 and `q028`/v2.4.0 both have a
reference starting "Not covered" - B correctly refused/admitted it on both.
After parent expansion, F1 *and* F2 both fabricated a plausible-sounding,
version-wrong answer from the newly-added adjacent material (judged
`wrong_version` on both). This is exactly the failure mode flagged before
building this: widening the context pool gives the generator more to seize
on, not just more chance of containing the right answer.

**F2's mechanism, traced directly**: for both regressions, F2's first
`generate_coverage` call correctly self-reported `covered=False` - matching
B's correct refusal, so the coverage check itself worked. The failure
happened on the retry: parent expansion added more context, and the second
`generate` call (plain, not structured) used it to fabricate instead of
refusing again. The self-coverage check is never re-applied after the
retry, so nothing catches a fabrication introduced by the fix itself.

**Decision: reverted.** `retrieval/parent_expansion.py` deleted;
`enable_parent_expansion`/`enable_coverage_retry` and their graph wiring
removed from `graph/pipeline.py`; `generate_answer_with_coverage` removed
from `graph/generate.py`; F1/F2 removed from `eval/phase3_experiment.py`'s
CONFIGS. Not building further on parent expansion - the dangerous-regression
rate (2/120, both configs, same root cause) isn't worth the one real
recovery at this token cost, and fixing it properly would mean re-grading
after every expansion, which starts to look like a more expensive version of
config C/D's grade/rewrite loop rather than a cheaper alternative to it.

**Kept** (apply to every config, not specific to F1/F2): per-row latency
timing in `eval/phase3_experiment.py`'s `run_config` (`time.perf_counter()`
around `graph.invoke`, `latency_s` in the cached record), and the
`WORST_CASE_CALLS`-driven generic `per_row_cost` sum in `dry_run_report`
(replacing three hardcoded node-name lines). `eval/results/phase3_F{1,2}_*.json`
and `eval/cache/phase3/F1/`, `F2/` are kept on disk (gitignored) as the record
of this experiment.
