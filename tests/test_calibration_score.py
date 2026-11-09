"""Tests for eval/calibration/score.py, using small synthetic CSV/key
fixtures - no real sample draw or judged file needed."""

import csv
import json

import pytest

from eval.calibration import score


def _key_data() -> dict:
    return {
        "seed": 1,
        "samples": {
            "S01": {"id": "q001", "category": "version_sensitive", "version_tag": "v2.4.0", "judge_label": "correct", "judge_reason": "matches"},
            "S02": {"id": "q002", "category": "version_sensitive", "version_tag": "v2.8.2", "judge_label": "incorrect", "judge_reason": "contradicts"},
            "S03": {"id": "q003", "category": "version_stable", "version_tag": "v2.13.5", "judge_label": "partial", "judge_reason": "missing a detail"},
        },
    }


def _write_csv(path, rows: list[dict]) -> None:
    fieldnames = ["sample_id", "human_label", "human_note"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_graded_rejects_blank_rating(tmp_path):
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [{"sample_id": "S01", "human_label": "correct", "human_note": ""}, {"sample_id": "S02", "human_label": "", "human_note": ""}])
    with pytest.raises(SystemExit, match="not fully graded"):
        score.load_graded(csv_path, "human_label")


def test_load_graded_rejects_unknown_label(tmp_path):
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [{"sample_id": "S01", "human_label": "sort_of_correct", "human_note": ""}])
    with pytest.raises(SystemExit, match="outside"):
        score.load_graded(csv_path, "human_label")


def test_build_records_rejects_unknown_sample_id(tmp_path):
    rows = [{"sample_id": "S99", "human_label": "correct", "human_note": ""}]
    with pytest.raises(SystemExit, match="S99"):
        score.build_records(rows, _key_data(), "human_label", "human_note")


def test_exact_and_merged_agreement():
    rows = [
        {"sample_id": "S01", "human_label": "correct", "human_note": ""},  # agrees exactly
        {"sample_id": "S02", "human_label": "incorrect", "human_note": ""},  # agrees exactly
        {"sample_id": "S03", "human_label": "correct", "human_note": ""},  # disagrees exactly, but merges with judge's "partial"
    ]
    records = score.build_records(rows, _key_data(), "human_label", "human_note")

    exact = sum(1 for r in records if r["rater_label"] == r["judge_label"])
    merged_agree = sum(1 for r in records if score.merged(r["rater_label"]) == score.merged(r["judge_label"]))

    assert exact == 2
    assert merged_agree == 3


def test_confusion_matrix_counts():
    rows = [
        {"sample_id": "S01", "human_label": "correct", "human_note": ""},
        {"sample_id": "S02", "human_label": "incorrect", "human_note": ""},
        {"sample_id": "S03", "human_label": "correct", "human_note": ""},
    ]
    records = score.build_records(rows, _key_data(), "human_label", "human_note")
    matrix = score.confusion_matrix(records)

    assert matrix["correct"]["correct"] == 1
    assert matrix["correct"]["partial"] == 1
    assert matrix["incorrect"]["incorrect"] == 1


def test_unblinded_note_excludes_row_from_second_report():
    rows = [
        {"sample_id": "S01", "human_label": "correct", "human_note": ""},
        {"sample_id": "S02", "human_label": "correct", "human_note": "unblinded during review"},  # disagrees AND unblinded
        {"sample_id": "S03", "human_label": "partial", "human_note": ""},
    ]
    records = score.build_records(rows, _key_data(), "human_label", "human_note")

    blind = [r for r in records if "unblinded" not in r["note"].lower()]

    assert len(records) == 3
    assert len(blind) == 2
    assert all(r["sample_id"] != "S02" for r in blind)


def test_rater_arg_reads_a_differently_named_column():
    key_data = _key_data()
    rows = [{"sample_id": "S01", "claude_label": "correct", "claude_note": ""}]
    note_col = score.note_column_for("claude_label")
    assert note_col == "claude_note"
    records = score.build_records(rows, key_data, "claude_label", note_col)
    assert records[0]["rater_label"] == "correct"
