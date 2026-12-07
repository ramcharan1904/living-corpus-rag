"""Score a graded calibration sample against the LLM judge's own labels.

Takes a graded CSV (the columns make_sample.py wrote, with a rating column
filled in) and the matching *_key.json (sample_id -> the original record,
including the judge's label/reason) from eval/calibration/make_sample.py.
The rating column is a CLI argument, not hardcoded as "human_label" - this
sample may be graded by Ram, by a second model, or both, and the two need
to be scored the same way without duplicating this file.

Reports, twice - once over every graded row, once excluding any row whose
note contains "unblinded" (seen commentary on its content before grading,
so no longer a blind read):
  - exact agreement (x / n and %)
  - agreement with "correct" and "partial" merged into one bucket
  - a confusion matrix (rows = rater, columns = judge)
  - every disagreement: sample_id, question id, version, rater label,
    judge label, judge reason, rater note

Refuses to score a CSV that isn't fully graded (any blank rating) or that
has a rating outside the 5 allowed labels - a percentage computed on a
partial or corrupted file isn't comparable to the 85% agreement target.

Usage:
    python -m eval.calibration.score --csv eval/calibration/sample_<ts>.csv \\
        --key eval/calibration/sample_<ts>_key.json [--rater human_label]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("correct", "partial", "wrong_version", "refused", "incorrect")
AGREEMENT_TARGET = 0.85


def note_column_for(rater_col: str) -> str:
    if rater_col.endswith("_label"):
        return rater_col[: -len("_label")] + "_note"
    return f"{rater_col}_note"


def load_graded(csv_path: Path, rater_col: str) -> list[dict]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{csv_path} has no rows")
    if rater_col not in rows[0]:
        raise SystemExit(f"{csv_path} has no column {rater_col!r}. Columns present: {list(rows[0])}")

    blank = [r["sample_id"] for r in rows if not r.get(rater_col, "").strip()]
    if blank:
        raise SystemExit(f"{csv_path} is not fully graded - {rater_col!r} is blank for: {blank}")

    bad = {r["sample_id"]: r[rater_col] for r in rows if r[rater_col].strip() not in LABELS}
    if bad:
        raise SystemExit(f"{csv_path} has {rater_col!r} values outside {LABELS}: {bad}")

    return rows


def build_records(rows: list[dict], key_data: dict, rater_col: str, note_col: str) -> list[dict]:
    samples = key_data["samples"]
    records = []
    for row in rows:
        sid = row["sample_id"]
        if sid not in samples:
            raise SystemExit(f"sample_id {sid!r} is in the graded CSV but not in the key file")
        meta = samples[sid]
        records.append(
            {
                "sample_id": sid,
                "id": meta["id"],
                "category": meta["category"],
                "version_tag": meta["version_tag"],
                "rater_label": row[rater_col].strip(),
                "judge_label": meta["judge_label"],
                "judge_reason": meta["judge_reason"],
                "note": row.get(note_col, "").strip(),
            }
        )
    return records


def merged(label: str) -> str:
    return "correct_or_partial" if label in ("correct", "partial") else label


def confusion_matrix(records: list[dict]) -> dict[str, Counter]:
    matrix = {rl: Counter() for rl in LABELS}
    for r in records:
        matrix[r["rater_label"]][r["judge_label"]] += 1
    return matrix


def render_report(records: list[dict], title: str) -> str:
    lines = [f"=== {title} (n={len(records)}) ==="]
    if not records:
        lines.append("(no rows)")
        return "\n".join(lines) + "\n"

    n = len(records)
    exact = sum(1 for r in records if r["rater_label"] == r["judge_label"])
    merged_agree = sum(1 for r in records if merged(r["rater_label"]) == merged(r["judge_label"]))

    lines.append(f"exact agreement: {exact}/{n} ({exact / n:.1%})")
    lines.append(f"agreement with partial+correct merged: {merged_agree}/{n} ({merged_agree / n:.1%})")
    lines.append("")

    lines.append("confusion matrix (rows = rater, columns = judge):")
    lines.append("              " + " ".join(f"{l:>14s}" for l in LABELS))
    matrix = confusion_matrix(records)
    for rl in LABELS:
        lines.append(f"{rl:14s}" + " ".join(f"{matrix[rl].get(jl, 0):>14d}" for jl in LABELS))
    lines.append("")

    disagreements = [r for r in records if r["rater_label"] != r["judge_label"]]
    lines.append(f"disagreements: {len(disagreements)}")
    for r in disagreements:
        lines.append(f"  {r['sample_id']}  {r['id']}  {r['version_tag']}  rater={r['rater_label']}  judge={r['judge_label']}")
        lines.append(f"      judge reason: {r['judge_reason']}")
        if r["note"]:
            lines.append(f"      rater note: {r['note']}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to the graded calibration CSV.")
    parser.add_argument("--key", required=True, help="Path to the matching *_key.json from make_sample.py.")
    parser.add_argument("--rater", default="human_label", help="Column name holding the rating (default: human_label).")
    args = parser.parse_args()

    rater_col = args.rater
    note_col = note_column_for(rater_col)

    key_data = json.loads(Path(args.key).read_text())
    rows = load_graded(Path(args.csv), rater_col)
    records = build_records(rows, key_data, rater_col, note_col)

    print(render_report(records, f"All graded rows (rater={rater_col})"))

    blind = [r for r in records if "unblinded" not in r["note"].lower()]
    print(render_report(blind, f"Excluding rows noted 'unblinded' (rater={rater_col})"))

    exact = sum(1 for r in records if r["rater_label"] == r["judge_label"])
    rate = exact / len(records) if records else 0.0
    if rate < AGREEMENT_TARGET:
        print(f"Exact agreement {rate:.1%} is below the {AGREEMENT_TARGET:.0%} target.")
        print("Per Step E: do NOT change anything. Disagreements above are for discussion, not auto-resolution.")


if __name__ == "__main__":
    main()
