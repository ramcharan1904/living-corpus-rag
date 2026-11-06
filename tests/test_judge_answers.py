"""Tests for eval/judge_answers.py.

No database fixtures are needed here - judging has no retrieval step, so
these tests exercise process_record() directly against a hand-built
reference_lookup, with the chat client mocked (MagicMock) and the judge
cache redirected to a pytest tmp_path, so they never touch the network or
the real eval/cache/judge/.
"""

import json

from unittest.mock import MagicMock

import pytest

from eval import judge_answers

QUESTION_ID = "qZZ"
NOT_COVERED_VERSION = "v2.4.0"


def _reference_lookup(category: str = "version_stable") -> dict:
    return {
        QUESTION_ID: {
            "category": category,
            "answers": {
                "v2.4.0": "Not covered. This feature isn't documented at this version.",
                "v2.8.2": "Call model.frobnicate() to frobnicate the model.",
                "v2.13.5": "Call model.frobnicate(strict=True) to frobnicate the model.",
            },
        }
    }


def _record(**overrides) -> dict:
    record = {
        "id": QUESTION_ID,
        "question": "How do I frobnicate a model?",
        "version_tag": "v2.8.2",
        "variant": "aware",
        "retrieved": ["Some > Heading > Path"],
        "answer": "Call model.frobnicate() to frobnicate the model.",
        "model": "generator-model",
        "temperature": 0.0,
        "cache_hit": False,
    }
    record.update(overrides)
    return record


def _fake_judge_client(label: str, reason: str = "matches") -> MagicMock:
    client = MagicMock()
    content = json.dumps({"label": label, "reason": reason})
    client.chat.completions.create.side_effect = lambda **kwargs: MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def _fake_judge_client_raw_content(content: str) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **kwargs: MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def test_variant_model_and_retrieved_never_appear_in_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(judge_answers, "JUDGE_CACHE_DIR", tmp_path / "judge")

    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        content = json.dumps({"label": "correct", "reason": "matches"})
        return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create

    record = _record(
        variant="aware_SECRET_VARIANT",
        model="generator-model-SECRET",
        retrieved=["Some > Heading > SECRET_PATH"],
    )

    judge_answers.process_record(record, _reference_lookup(), "judge-model", 0.0, client, dry_run=False)

    prompt_text = json.dumps(captured["messages"])
    assert "SECRET" not in prompt_text


def test_rerun_reuses_cache_and_makes_no_further_calls(monkeypatch, tmp_path):
    monkeypatch.setattr(judge_answers, "JUDGE_CACHE_DIR", tmp_path / "judge")

    client = _fake_judge_client("partial", "missing a detail")
    record = _record()
    reference_lookup = _reference_lookup()

    judged1, key1, hit1 = judge_answers.process_record(record, reference_lookup, "judge-model", 0.0, client, False)
    assert hit1 is False
    assert judged1["label"] == "partial"
    assert judged1["reason"] == "missing a detail"
    # judged_record is the original record plus exactly label and reason.
    assert judged1 == {**record, "label": "partial", "reason": "missing a detail"}

    judged2, key2, hit2 = judge_answers.process_record(record, reference_lookup, "judge-model", 0.0, client, False)
    assert hit2 is True
    assert judged2["label"] == "partial"
    assert key1 == key2
    assert client.chat.completions.create.call_count == 1


def test_invalid_label_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(judge_answers, "JUDGE_CACHE_DIR", tmp_path / "judge")

    client = _fake_judge_client_raw_content(json.dumps({"label": "sort_of_correct", "reason": "x"}))
    record = _record()

    with pytest.raises(ValueError, match="invalid label"):
        judge_answers.process_record(record, _reference_lookup(), "judge-model", 0.0, client, False)


def test_unknown_record_id_raises_clear_error(monkeypatch, tmp_path):
    """A record whose id isn't in questions.yaml must fail loudly - silently
    falling back to some "unknown" category would hide an answers/golden-set
    mismatch inside the summary table instead of surfacing it."""
    monkeypatch.setattr(judge_answers, "JUDGE_CACHE_DIR", tmp_path / "judge")

    client = _fake_judge_client("correct")
    record = _record(id="q_does_not_exist")

    with pytest.raises(ValueError, match="q_does_not_exist"):
        judge_answers.process_record(record, _reference_lookup(), "judge-model", 0.0, client, False)


def test_not_covered_reference_appears_literally_in_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(judge_answers, "JUDGE_CACHE_DIR", tmp_path / "judge")

    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        content = json.dumps({"label": "refused", "reason": "docs silent, model admitted it"})
        return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create

    # Ask about the version whose reference literally is "Not covered. ...".
    record = _record(version_tag=NOT_COVERED_VERSION, answer="The docs don't cover this.")

    judge_answers.process_record(record, _reference_lookup(), "judge-model", 0.0, client, False)

    user_content = captured["messages"][1]["content"]
    assert f"{NOT_COVERED_VERSION}: Not covered." in user_content
    assert f"Asked version: {NOT_COVERED_VERSION}" in user_content
