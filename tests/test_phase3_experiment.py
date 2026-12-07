"""Tests for the pure-logic parts of eval/phase3_experiment.py - cost
estimation, the spend tracker, fingerprinting, and row construction. No
API calls, no DB needed (build_rows only needs a plain rank dict)."""

from eval import phase3_experiment as p3


def test_estimate_cost_usd_zero_for_no_calls():
    assert p3.estimate_cost_usd("gpt-4o-mini", {}) == 0.0


def test_estimate_cost_usd_scales_with_call_count():
    one = p3.estimate_cost_usd("gpt-4o-mini", {"generate": 1})
    two = p3.estimate_cost_usd("gpt-4o-mini", {"generate": 2})
    assert two == one * 2
    assert one > 0


def test_actual_cost_usd_matches_pricing_table():
    price = p3.PRICING_PER_MILLION_TOKENS["gpt-4o-mini"]
    cost = p3.actual_cost_usd("gpt-4o-mini", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == price["input"] + price["output"]


def test_actual_cost_usd_falls_back_for_unknown_model():
    # grade/rewrite calls record whatever model string was configured;
    # an unrecognized one shouldn't crash the spend tracker.
    cost = p3.actual_cost_usd("some-future-model", input_tokens=1_000_000, output_tokens=0)
    assert cost == p3.PRICING_PER_MILLION_TOKENS["gpt-4o-mini"]["input"]


def test_spend_tracker_round_trips_and_accumulates(tmp_path, monkeypatch):
    monkeypatch.setattr(p3, "SPEND_TRACKER_PATH", tmp_path / "spend.json")
    assert p3.load_spend() == 0.0

    total1 = p3.add_spend(1.5)
    assert total1 == 1.5
    assert p3.load_spend() == 1.5

    total2 = p3.add_spend(0.25)
    assert total2 == 1.75
    assert p3.load_spend() == 1.75


def test_fingerprint_is_deterministic_and_config_sensitive():
    fp1 = p3._fingerprint("B", "gpt-4o-mini", 0.0)
    fp2 = p3._fingerprint("B", "gpt-4o-mini", 0.0)
    fp3 = p3._fingerprint("C", "gpt-4o-mini", 0.0)
    fp4 = p3._fingerprint("B", "gpt-4o-mini", 0.5)

    assert fp1 == fp2
    assert fp1 != fp3
    assert fp1 != fp4


def test_build_rows_covers_every_question_at_every_version():
    rank_map = {"v2.4.0": 1, "v2.8.2": 2, "v2.13.5": 3}
    rows = p3.build_rows(rank_map)

    questions = p3.load_questions()
    assert len(rows) == len(questions) * 3

    ids_and_versions = {(r["id"], r["version_tag"]) for r in rows}
    for q in questions:
        for tag in rank_map:
            assert (q["id"], tag) in ids_and_versions


def test_cache_path_is_fingerprint_sensitive(tmp_path, monkeypatch):
    monkeypatch.setattr(p3, "CACHE_DIR", tmp_path)
    path_a = p3._cache_path("B", "q001", "v2.4.0", "fp1")
    path_b = p3._cache_path("B", "q001", "v2.4.0", "fp2")
    assert path_a != path_b
    assert path_a.parent == tmp_path / "B"
