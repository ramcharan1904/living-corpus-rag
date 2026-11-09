"""Draw a random sample of judged records for Ram to grade by hand, to check
whether the LLM judge (eval/judge_answers.py) agrees with a human.

Dedupes by judge prompt cache key FIRST (identical prompts - most notably
aware/baseline both landing on rank 3 for the same question - must count
once, not twice; otherwise the sample could silently double-weight whatever
happens to be over-represented at rank 3). Then draws 30 records, stratified
by category (roughly proportional, floor of 3 per category) and, within
each category, by variant (roughly proportional).

Writes two files with no code changes elsewhere:
  - eval/calibration/sample_<timestamp>.csv: the blind grading sheet. No
    judge label, no variant, no generator model, no record id - Ram grades
    from the question/references/answer alone, the same inputs the judge
    model sees.
  - eval/calibration/sample_<timestamp>_key.json: sample_id -> the full
    record (including the judge's own label/reason), for eval/calibration/
    score.py to compare against once Ram's human_label column is filled in.

Usage:
    python -m eval.calibration.make_sample [--judged PATH] [--model MODEL] [--temperature T|none]
"""

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from config import REPO_ROOT, settings
from eval import judge_answers
from eval.judge_answers import JUDGE_SYSTEM, build_judge_messages, prompt_cache_key

CALIBRATION_DIR = REPO_ROOT / "eval" / "calibration"
RESULTS_DIR = REPO_ROOT / "eval" / "results"

SEED = 20261109  # fixed - recorded here and echoed into the key file, so the draw is reproducible
SAMPLE_SIZE = 30
MIN_PER_CATEGORY = 3

_TEMPERATURE_UNSET = "__unset__"


def _latest_judged_file() -> Path:
    candidates = sorted(RESULTS_DIR.glob("judged_*.json"))
    if not candidates:
        raise SystemExit("No judged_*.json files found in eval/results/")
    return candidates[-1]


def dedup_by_judge_key(
    records: list[dict], reference_lookup: dict, model: str, temperature: float | None
) -> list[tuple[str, dict]]:
    """One (key, record) pair per unique judge prompt - first occurrence
    wins; which one doesn't matter, since an identical prompt produced an
    identical label/reason within this judged run by construction."""
    seen: dict[str, dict] = {}
    for r in records:
        ref = reference_lookup[r["id"]]
        messages = build_judge_messages(r["question"], r["version_tag"], ref["answers"], r["answer"])
        key = prompt_cache_key(model, temperature, messages)
        seen.setdefault(key, r)
    return list(seen.items())


def _allocate(total: int, weights: dict, floor: int, caps: dict) -> dict:
    """Largest-remainder allocation of `total` items across `weights`'
    keys, proportional to weight, each key floored at `floor` and capped at
    caps[key] (its actual pool size - can't sample more than exists)."""
    keys = list(weights)
    grand = sum(weights.values())
    raw = {k: total * weights[k] / grand for k in keys}
    counts = {k: min(caps[k], max(floor, int(raw[k]))) for k in keys}

    remainder_order = sorted(keys, key=lambda k: raw[k] - int(raw[k]), reverse=True)
    diff = total - sum(counts.values())
    guard = 0
    while diff != 0 and guard < 1000:
        for k in remainder_order:
            if diff == 0:
                break
            if diff > 0 and counts[k] < caps[k]:
                counts[k] += 1
                diff -= 1
            elif diff < 0 and counts[k] > floor:
                counts[k] -= 1
                diff += 1
        guard += 1
    if diff != 0:
        raise RuntimeError(f"Could not allocate {total} across {weights} with floor={floor}, caps={caps}")
    return counts


def stratified_sample(
    pool: list[tuple[str, dict]], reference_lookup: dict, sample_size: int, min_per_category: int, seed: int
) -> list[tuple[str, dict]]:
    rng = random.Random(seed)

    by_category: dict[str, list] = {}
    for key, r in pool:
        cat = reference_lookup[r["id"]]["category"]
        by_category.setdefault(cat, []).append((key, r))

    categories = sorted(by_category)
    cat_weights = {c: len(by_category[c]) for c in categories}
    cat_caps = {c: len(by_category[c]) for c in categories}
    cat_counts = _allocate(sample_size, cat_weights, min_per_category, cat_caps)

    selected: list[tuple[str, dict]] = []
    for c in categories:
        by_variant: dict[str, list] = {}
        for key, r in by_category[c]:
            by_variant.setdefault(r["variant"], []).append((key, r))
        variants = sorted(by_variant)
        var_weights = {v: len(by_variant[v]) for v in variants}
        var_caps = {v: len(by_variant[v]) for v in variants}
        var_counts = _allocate(cat_counts[c], var_weights, 0, var_caps)
        for v in variants:
            selected.extend(rng.sample(by_variant[v], var_counts[v]))

    rng.shuffle(selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judged", default=None, help="Path to a judged_*.json file. Defaults to the latest in eval/results/.")
    parser.add_argument("--model", default=None, help="Judge model used to rebuild prompts for deduping. Defaults to settings.judge_model.")
    parser.add_argument("--temperature", default=_TEMPERATURE_UNSET, help="Judge temperature used for deduping, or 'none'. Defaults to settings.judge_temperature.")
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

    judged_path = Path(args.judged) if args.judged else _latest_judged_file()
    records = json.loads(judged_path.read_text())
    reference_lookup = judge_answers.build_reference_lookup(judge_answers.load_questions())

    pool = dedup_by_judge_key(records, reference_lookup, model, temperature)
    sample = stratified_sample(pool, reference_lookup, SAMPLE_SIZE, MIN_PER_CATEGORY, SEED)

    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = CALIBRATION_DIR / f"sample_{timestamp}.csv"
    key_path = CALIBRATION_DIR / f"sample_{timestamp}_key.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_id", "question", "asked_version", "ref_v2_4_0", "ref_v2_8_2", "ref_v2_13_5", "answer", "human_label", "human_note"]
        )
        key_data = {
            "seed": SEED,
            "judged_file": str(judged_path),
            "judge_model": model,
            "judge_temperature": temperature,
            "samples": {},
        }
        for i, (judge_key, r) in enumerate(sample, start=1):
            sample_id = f"S{i:02d}"
            ref = reference_lookup[r["id"]]["answers"]
            writer.writerow(
                [
                    sample_id,
                    r["question"],
                    r["version_tag"],
                    ref["v2.4.0"],
                    ref["v2.8.2"],
                    ref["v2.13.5"],
                    r["answer"],
                    "",
                    "",
                ]
            )
            key_data["samples"][sample_id] = {
                "id": r["id"],
                "category": reference_lookup[r["id"]]["category"],
                "version_tag": r["version_tag"],
                "variant": r["variant"],
                "judge_label": r["label"],
                "judge_reason": r["reason"],
                "judge_prompt_key": judge_key,
            }

    key_path.write_text(json.dumps(key_data, indent=2))

    print(f"Judged file: {judged_path}")
    print(f"Pool after dedup by judge prompt key: {len(pool)} unique prompts (from {len(records)} records)")
    print(f"Sample size: {len(sample)} (seed={SEED})")
    print()
    print("Category breakdown:")
    cat_counts: dict[str, int] = {}
    var_counts: dict[str, int] = {}
    for _, r in sample:
        cat = reference_lookup[r["id"]]["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        var_counts[r["variant"]] = var_counts.get(r["variant"], 0) + 1
    for cat in sorted(cat_counts):
        print(f"  {cat}: {cat_counts[cat]}")
    print("Variant breakdown:")
    for v in sorted(var_counts):
        print(f"  {v}: {var_counts[v]}")
    print()
    print(f"Grading sheet: {csv_path}")
    print(f"Key file: {key_path}")
    print()
    print("=" * 70)
    print("Label definitions (grade using these exact rules):")
    print("=" * 70)
    print(JUDGE_SYSTEM)


if __name__ == "__main__":
    main()
