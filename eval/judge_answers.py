"""Grade generated answers (from eval/generate_answers.py) against the golden
reference answers, so "version-aware beats baseline" can be measured as a
labelled rate instead of eyeballed from raw text.

For each (question, version, variant) record in an answers file, the judge
sees: the question, the version the user asked about, the reference answer
for ALL THREE versions (labelled by version, so it can tell "wrong_version"
apart from "incorrect"), and the generated answer. It is deliberately NOT
shown which variant produced the answer, which model generated it, or what
was retrieved - the judge grades the answer text against the docs, nothing
else, so it can't be biased by knowing which arm of the experiment it's
looking at.

Unlike generate_answers.py, this script never touches the database: judging
is pure text-in, text-out, so there's no retrieval step and no embedding
client to wire up.

Judgments are cached in eval/cache/judge/, one file per hash of (judge model,
judge temperature, full prompt text) - same scheme as generate_answers.py's
answer cache, and for the same reason: a rerun with an unchanged prompt
should make zero API calls.

Usage:
    python -m eval.judge_answers --answers eval/results/answers_<model>_<ts>.json \\
        [--dry-run] [--model MODEL] [--temperature T|none]
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from config import REPO_ROOT, settings
from eval.generate_answers import prompt_cache_key, summarize_calls

QUESTIONS_PATH = REPO_ROOT / "eval" / "golden" / "questions.yaml"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
JUDGE_CACHE_DIR = REPO_ROOT / "eval" / "cache" / "judge"
VERSION_TAGS = ("v2.4.0", "v2.8.2", "v2.13.5")
MAX_ATTEMPTS = 5

ALLOWED_LABELS = ("correct", "partial", "wrong_version", "refused", "incorrect")

JUDGE_SYSTEM = (
    "You are grading an AI assistant's answer to a question about the Pydantic "
    "library, against reference answers for three documentation versions. Judge "
    "ONLY whether the generated answer matches the reference for the version the "
    "user asked about - do not judge writing quality or anything the labels below "
    "don't call for.\n\n"
    "Assign exactly one label:\n"
    "- correct: matches the reference for the asked version, no material errors\n"
    "- partial: consistent with the asked-version reference but missing a key element\n"
    "- wrong_version: matches another version's reference instead of the asked version's\n"
    "- refused: says the docs don't cover it, but the asked-version reference has an answer\n"
    "- incorrect: contradicts the asked-version reference and does not match another version\n\n"
    'If the asked-version reference is "Not covered": a refusal is correct; describing '
    "the feature as available is wrong_version (if it matches another version's "
    "reference) or incorrect (if it matches no reference)."
)

JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": list(ALLOWED_LABELS)},
                "reason": {"type": "string"},
            },
            "required": ["label", "reason"],
            "additionalProperties": False,
        },
    },
}

# load_questions/expand_answers are duplicated from retrieval_eval.py's
# load_questions/expand_sources rather than imported - see the review note
# there on whether to extract a shared eval/golden.py instead.


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["questions"]


def expand_answers(answers: dict) -> dict[str, str]:
    """Expand the `all` shorthand, and strip the trailing newline YAML's `>`
    folded-scalar style leaves on every multi-line reference answer - it's
    never meaningful content, and left in, it can make a CSV field's
    embedded newline look like a blank/misaligned row in a non-RFC4180
    viewer."""
    if "all" in answers:
        return {tag: answers["all"].strip() for tag in VERSION_TAGS}
    return {tag: text.strip() for tag, text in answers.items()}


def build_reference_lookup(questions: list[dict]) -> dict[str, dict]:
    """question id -> {"category": ..., "answers": {tag: reference text}}."""
    return {q["id"]: {"category": q["category"], "answers": expand_answers(q["answers"])} for q in questions}


def build_judge_messages(
    question: str, asked_version: str, reference_answers: dict[str, str], generated_answer: str
) -> list[dict]:
    """Builds the judge prompt from exactly four inputs: the question, the
    asked version, the per-version reference answers, and the generated
    answer text. Deliberately takes no record/variant/model argument, so it
    is structurally impossible for those to leak into the prompt."""
    reference_block = "\n".join(f"{tag}: {reference_answers[tag]}" for tag in VERSION_TAGS)
    user = (
        f"Question: {question}\n"
        f"Asked version: {asked_version}\n\n"
        f"Reference answers:\n{reference_block}\n\n"
        f"Generated answer:\n{generated_answer}"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def _cache_path(key: str) -> Path:
    return JUDGE_CACHE_DIR / f"{key}.json"


def load_cached_judgment(key: str) -> tuple[str, str] | None:
    path = _cache_path(key)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data["label"], data["reason"]


def save_cached_judgment(
    key: str, model: str, temperature: float | None, messages: list[dict], label: str, reason: str
) -> None:
    JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(key).write_text(
        json.dumps(
            {"model": model, "temperature": temperature, "messages": messages, "label": label, "reason": reason}
        )
    )


def _retry_or_raise(attempt: int, exc: Exception) -> None:
    if attempt == MAX_ATTEMPTS:
        raise exc
    wait = 2**attempt
    print(f"  retry {attempt}/{MAX_ATTEMPTS} after {type(exc).__name__}: sleeping {wait}s")
    time.sleep(wait)


def call_llm(client: OpenAI, model: str, temperature: float | None, messages: list[dict]) -> tuple[str, str]:
    kwargs = {"model": model, "messages": messages, "response_format": JUDGE_SCHEMA}
    if temperature is not None:
        kwargs["temperature"] = temperature

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            parsed = json.loads(response.choices[0].message.content)
            label = parsed["label"]
            # Structured output's enum should already enforce this, but a
            # malformed or non-compliant response shouldn't be allowed to
            # silently poison the cache and the summary table - fail loudly
            # instead of retrying, since this isn't a transient error.
            if label not in ALLOWED_LABELS:
                raise ValueError(
                    f"Judge model returned invalid label {label!r}; expected one of {ALLOWED_LABELS}"
                )
            return label, parsed["reason"]
        except RateLimitError as exc:
            if exc.type == "insufficient_quota":
                raise SystemExit(
                    "OpenAI account has no quota/credits remaining. Add credits at "
                    "https://platform.openai.com/settings/organization/billing/ and "
                    "re-run - already-judged prompts are skipped automatically."
                ) from exc
            _retry_or_raise(attempt, exc)
        except (APIConnectionError, APITimeoutError, InternalServerError) as exc:
            _retry_or_raise(attempt, exc)
    raise RuntimeError("unreachable")


def process_record(
    record: dict,
    reference_lookup: dict,
    model: str,
    temperature: float | None,
    client: OpenAI | None,
    dry_run: bool,
) -> tuple[dict, str, bool]:
    """Returns (judged_record, prompt_cache_key, cache_hit). judged_record is
    exactly `record` plus "label" and "reason" - nothing else is added, so
    the saved file stays a strict superset of the input answers file."""
    if record["id"] not in reference_lookup:
        raise ValueError(
            f"Record id {record['id']!r} has no matching question in questions.yaml "
            f"- the answers file and the golden set are out of sync."
        )
    ref = reference_lookup[record["id"]]
    asked_version = record["version_tag"]
    messages = build_judge_messages(record["question"], asked_version, ref["answers"], record["answer"])
    key = prompt_cache_key(model, temperature, messages)

    cached = load_cached_judgment(key)
    if cached is not None:
        label, reason = cached
        cache_hit = True
    elif dry_run:
        label, reason = None, None
        cache_hit = False
    else:
        label, reason = call_llm(client, model, temperature, messages)
        save_cached_judgment(key, model, temperature, messages, label, reason)
        cache_hit = False

    judged = {**record, "label": label, "reason": reason}
    return judged, key, cache_hit


def print_summary_table(results: list[dict], reference_lookup: dict) -> None:
    for variant in ("aware", "baseline"):
        rows = [r for r in results if r["variant"] == variant]
        categories = sorted({reference_lookup[r["id"]]["category"] for r in rows})

        print(f"\n=== {variant} ===")
        header = f"{'category':20s} " + " ".join(f"{label:12s}" for label in ALLOWED_LABELS) + "   total"
        print(header)

        totals = {label: 0 for label in ALLOWED_LABELS}
        grand_total = 0
        for category in categories:
            cat_rows = [r for r in rows if reference_lookup[r["id"]]["category"] == category]
            counts = {label: sum(1 for r in cat_rows if r["label"] == label) for label in ALLOWED_LABELS}
            for label in ALLOWED_LABELS:
                totals[label] += counts[label]
            grand_total += len(cat_rows)
            print(f"{category:20s} " + " ".join(f"{counts[label]:12d}" for label in ALLOWED_LABELS) + f"   {len(cat_rows)}")

        print(f"{'TOTAL':20s} " + " ".join(f"{totals[label]:12d}" for label in ALLOWED_LABELS) + f"   {grand_total}")
        correct_rate = totals["correct"] / grand_total if grand_total else 0.0
        print(f"correct rate ({variant}): {correct_rate:.1%}")


_TEMPERATURE_UNSET = "__unset__"  # distinguishes "flag not passed" from "--temperature none"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", required=True, help="Path to an answers JSON file from eval/generate_answers.py.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build every judge prompt, print the cached/to-call counts, and exit without calling the API.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Judge model to use. Defaults to settings.judge_model (JUDGE_MODEL in .env).",
    )
    parser.add_argument(
        "--temperature",
        default=_TEMPERATURE_UNSET,
        help="Sampling temperature, or 'none' to omit temperature from the API "
        "call entirely. Defaults to settings.judge_temperature.",
    )
    args = parser.parse_args()

    model = args.model or settings.judge_model
    if not model:
        raise SystemExit("No judge model given - pass --model or set JUDGE_MODEL in .env")

    if args.temperature == _TEMPERATURE_UNSET:
        temperature = settings.judge_temperature
    elif args.temperature.lower() == "none":
        temperature = None
    else:
        temperature = float(args.temperature)

    answers_path = Path(args.answers)
    answer_records = json.loads(answers_path.read_text())
    if not answer_records:
        raise SystemExit(f"{answers_path} contains no records")
    generator_model = answer_records[0]["model"]

    reference_lookup = build_reference_lookup(load_questions())
    client = OpenAI(api_key=settings.openai_api_key.get_secret_value())

    results, keys, cache_hits = [], [], []
    for record in answer_records:
        judged, key, cache_hit = process_record(record, reference_lookup, model, temperature, client, args.dry_run)
        results.append(judged)
        keys.append(key)
        cache_hits.append(cache_hit)

    # summarize_calls only reads result["cache_hit"], so a throwaway list of
    # single-field dicts is enough to reuse it without adding cache_hit to
    # the saved records (the spec for the output file is "record plus label
    # and reason", full stop).
    hit_flags = [{"cache_hit": h} for h in cache_hits]
    total, unique_prompts, calls_needed = summarize_calls(keys, hit_flags)

    print(f"total judgments: {total}")
    print(f"unique prompts: {unique_prompts}")
    print(f"API calls {'needed' if args.dry_run else 'made'}: {calls_needed}")

    if args.dry_run:
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_generator = generator_model.replace("/", "_")
    safe_judge = model.replace("/", "_")
    path = RESULTS_DIR / f"judged_{safe_generator}_by_{safe_judge}_{timestamp}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nDetailed results saved to {path}")

    print_summary_table(results, reference_lookup)


if __name__ == "__main__":
    main()
