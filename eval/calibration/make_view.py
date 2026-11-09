"""Render a calibration sample CSV as a markdown file for easier reading
while grading - one section per sample_id, each field on its own line.

Excludes human_label/human_note (those stay CSV-only, filled in by hand)
and everything the CSV itself already excludes (variant, generator model,
record id) - this is a pure reformatting of the same blind columns, never
a second source of truth.

Usage:
    python -m eval.calibration.make_view --csv eval/calibration/sample_<timestamp>.csv
"""

import argparse
import csv
from pathlib import Path

FIELDS = ("question", "asked_version", "ref_v2_4_0", "ref_v2_8_2", "ref_v2_13_5", "answer")
FIELD_LABELS = {
    "question": "Question",
    "asked_version": "Asked version",
    "ref_v2_4_0": "Reference (v2.4.0)",
    "ref_v2_8_2": "Reference (v2.8.2)",
    "ref_v2_13_5": "Reference (v2.13.5)",
    "answer": "Answer",
}


def render(rows: list[dict]) -> str:
    sections = []
    for row in rows:
        lines = [f"## {row['sample_id']}", ""]
        for field in FIELDS:
            lines.append(f"**{FIELD_LABELS[field]}:** {row[field]}")
            lines.append("")
        sections.append("\n".join(lines))
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to a sample_<timestamp>.csv from make_sample.py.")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out_path = csv_path.with_name(csv_path.stem + "_view.md")
    out_path.write_text(render(rows), encoding="utf-8")
    print(f"Wrote {out_path} ({len(rows)} sections)")


if __name__ == "__main__":
    main()
