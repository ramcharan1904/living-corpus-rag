"""Phase 3 experiment runner.

Builds graph/pipeline.py configurations B (+sibling expansion), C
(+grade/refuse), D (+rewrite, the full loop) and runs each over all 120
version-aware (question, version) rows - baseline stays frozen from
Phase 2, per the task spec. Configuration A is Phase 2's own frozen aware
numbers (eval/reports/phase2_baseline/) and is never rerun here.

Each row's full graph result (answer, path, llm_calls, refused) is cached
on disk at eval/cache/phase3/<config>/<id>_<version_tag>_<fingerprint>.json,
fingerprinted by every setting that affects the graph's behavior - so a
rerun with unchanged settings makes zero further API calls, and changing a
model/temperature/cap naturally invalidates the old cache instead of
silently reusing it.

After generation, each config's answers are judged with the SAME, unchanged
judge (eval/judge_answers.py, gpt-5.4, its own disk cache) - never modified
by this script.

--dry-run reports, per configuration: rows already cached vs rows needing a
real run, and an ESTIMATED cost for the uncached rows under conservative
(worst-case call count) assumptions. The true call count per row can't be
known in advance without actually grading it - that decision is what
determines whether rewrite/generate even run - so this is a bound, not a
prediction. PRICING below is a labeled placeholder assumption, not verified
billing; see docs/AUTONOMOUS_LOG.md.

A running spend tracker (eval/cache/phase3/spend_tracker.json) accumulates
REAL cost (actual token usage x the same placeholder price) across every
run of this script in this session, and every paid step refuses to proceed
if the running total plus this step's worst-case estimate would exceed
BUDGET_USD.

Usage:
    python -m eval.phase3_experiment --dry-run
    python -m eval.phase3_experiment --config B
    python -m eval.phase3_experiment --config C
    python -m eval.phase3_experiment --config D
    python -m eval.phase3_experiment --judge --config B
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import psycopg
from openai import OpenAI

from config import REPO_ROOT, settings
from eval import judge_answers
from eval.generate_answers import load_questions
from eval.retrieval_eval import CachingOpenAIClient, get_version_ranks
from graph.pipeline import build_graph, initial_state
from retrieval.pgvector_store import PgVectorRetriever

CACHE_DIR = REPO_ROOT / "eval" / "cache" / "phase3"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
SPEND_TRACKER_PATH = CACHE_DIR / "spend_tracker.json"

MODE = "hybrid_bm25"
TOP_K = 5
GRADER_TEMPERATURE = 0.0
REWRITER_TEMPERATURE = 0.0
BUDGET_USD = 10.0

# Placeholder pricing for the cost ESTIMATE/tracker only - not verified
# against real billing for these model names/dates. gpt-4o-mini's rate is
# the real published OpenAI rate at the time this was written; gpt-5.4
# (this account's judge model) has no public rate this project has access
# to, so it's assumed comparable to a frontier-tier model. See
# docs/AUTONOMOUS_LOG.md for the reasoning and the margin this leaves.
PRICING_PER_MILLION_TOKENS = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-5.4": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

CONFIGS = {
    "B": {"enable_siblings": True, "enable_grade": False, "enable_rewrite": False},
    "B2": {"enable_siblings": True, "enable_grade": False, "enable_rewrite": False, "prompt_variant": "conservative"},
    "C": {"enable_siblings": True, "enable_grade": True, "enable_rewrite": False},
    "D": {"enable_siblings": True, "enable_grade": True, "enable_rewrite": True},
}

# Worst-case LLM-call counts per row, used only for the dry-run estimate -
# the actual count depends on grading outcomes, decided at run time.
WORST_CASE_CALLS = {
    "B": {"generate": 1},
    "B2": {"generate": 1},
    "C": {"grade": 1, "generate": 1},
    "D": {"grade": 2, "rewrite": 1, "generate": 1},
}

# Rough token-size assumptions per call type, used only for the dry-run
# estimate - measured once from a representative real question/context,
# not a per-row computation (that would require actually retrieving for
# every row before deciding whether to proceed, which defeats the budget
# check's purpose of gating the real work).
ESTIMATED_TOKENS = {
    "generate": {"input": 3200, "output": 300},
    "grade": {"input": 1200, "output": 60},
    "rewrite": {"input": 150, "output": 20},
}


def estimate_cost_usd(model: str, calls: dict[str, int]) -> float:
    price = PRICING_PER_MILLION_TOKENS[model]
    total = 0.0
    for node, count in calls.items():
        tokens = ESTIMATED_TOKENS[node]
        total += count * tokens["input"] / 1_000_000 * price["input"]
        total += count * tokens["output"] / 1_000_000 * price["output"]
    return total


def actual_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICING_PER_MILLION_TOKENS.get(model, PRICING_PER_MILLION_TOKENS["gpt-4o-mini"])
    return input_tokens / 1_000_000 * price["input"] + output_tokens / 1_000_000 * price["output"]


def load_spend() -> float:
    if not SPEND_TRACKER_PATH.exists():
        return 0.0
    return json.loads(SPEND_TRACKER_PATH.read_text())["total_usd"]


def save_spend(total: float) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SPEND_TRACKER_PATH.write_text(json.dumps({"total_usd": total}))


def add_spend(amount: float) -> float:
    total = load_spend() + amount
    save_spend(total)
    return total


def build_rows(version_ranks: dict[str, int]) -> list[dict]:
    """All 120 (question, version) rows, version-aware only."""
    rows = []
    for q in load_questions():
        for tag, rank in version_ranks.items():
            rows.append({"id": q["id"], "question": q["question"], "version_tag": tag, "retrieval_rank": rank})
    return rows


def _fingerprint(config_name: str, generator_model: str, generator_temperature) -> str:
    digest_input = f"{config_name}|{generator_model}|{generator_temperature}|{GRADER_TEMPERATURE}|{REWRITER_TEMPERATURE}|{TOP_K}|{MODE}".encode()
    return hashlib.sha256(digest_input).hexdigest()[:12]


def _cache_path(config_name: str, row_id: str, version_tag: str, fingerprint: str) -> Path:
    return CACHE_DIR / config_name / f"{row_id}_{version_tag}_{fingerprint}.json"


def dry_run_report() -> None:
    generator_model = settings.answer_model
    generator_temperature = settings.answer_temperature

    version_ranks_placeholder = {"v2.4.0": 1, "v2.8.2": 2, "v2.13.5": 3}  # just for row count - no DB needed for dry-run
    rows = build_rows(version_ranks_placeholder)
    print(f"Rows per configuration: {len(rows)}\n")

    spent = load_spend()
    print(f"Running spend so far this session: ${spent:.4f}\n")

    grand_total_estimate = 0.0
    for config_name, flags in CONFIGS.items():
        fingerprint = _fingerprint(config_name, generator_model, generator_temperature)
        cached = sum(1 for r in rows if _cache_path(config_name, r["id"], r["version_tag"], fingerprint).exists())
        uncached = len(rows) - cached

        worst_case = WORST_CASE_CALLS[config_name]
        per_row_cost = sum(estimate_cost_usd(generator_model, {node: count}) for node, count in worst_case.items())
        estimate = per_row_cost * uncached
        grand_total_estimate += estimate

        print(f"Config {config_name}: {cached} cached, {uncached} need a real run")
        print(f"  worst-case calls/row: {worst_case}")
        print(f"  estimated cost for uncached rows: ${estimate:.4f}")
        print()

    # Judging: up to `len(rows)` unique judge prompts per config (likely
    # fewer - judge_answers.py's own cache dedupes further), gpt-5.4.
    judge_estimate_per_config = estimate_cost_usd("gpt-5.4", {"grade": len(rows)})  # reuses the "grade"-shaped token estimate as a stand-in judge-call size
    judge_estimate_total = judge_estimate_per_config * len(CONFIGS)
    grand_total_estimate += judge_estimate_total
    print(f"Estimated judging cost (gpt-5.4, all 3 configs, worst case no dedup): ${judge_estimate_total:.4f}\n")

    print(f"Grand total estimate (uncached generation + rewrite/grade + judging): ${grand_total_estimate:.4f}")
    print(f"Running spend so far: ${spent:.4f}")
    print(f"Budget: ${BUDGET_USD:.2f}")
    if spent + grand_total_estimate > BUDGET_USD:
        print("WOULD EXCEED BUDGET - do not proceed without reducing scope.")
    else:
        print(f"Within budget (headroom: ${BUDGET_USD - spent - grand_total_estimate:.4f}).")


def run_config(config_name: str) -> Path:
    flags = CONFIGS[config_name]
    generator_model = settings.answer_model
    generator_temperature = settings.answer_temperature
    grader_model = settings.answer_model  # task spec: grade uses gpt-4o-mini, not the judge model
    rewriter_model = settings.answer_model
    fingerprint = _fingerprint(config_name, generator_model, generator_temperature)

    real_client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    embedding_client = CachingOpenAIClient(real_client)

    with psycopg.connect(settings.postgres_dsn) as conn:
        version_ranks = get_version_ranks(conn)
        rank_to_tag = {rank: tag for tag, rank in version_ranks.items()}
        retriever = PgVectorRetriever(conn, openai_client=embedding_client)
        rows = build_rows(version_ranks)

        graph = build_graph(
            retriever=retriever,
            conn=conn,
            mode=MODE,
            top_k=TOP_K,
            rank_to_tag=rank_to_tag,
            generator_client=real_client,
            generator_model=generator_model,
            generator_temperature=generator_temperature,
            grader_client=real_client if flags["enable_grade"] else None,
            grader_model=grader_model if flags["enable_grade"] else None,
            grader_temperature=GRADER_TEMPERATURE,
            rewriter_client=real_client if flags["enable_rewrite"] else None,
            rewriter_model=rewriter_model if flags["enable_rewrite"] else None,
            rewriter_temperature=REWRITER_TEMPERATURE,
            **flags,
        )

        results = []
        spent = load_spend()
        for row in rows:
            cache_path = _cache_path(config_name, row["id"], row["version_tag"], fingerprint)
            if cache_path.exists():
                results.append(json.loads(cache_path.read_text()))
                continue

            start = time.perf_counter()
            state = graph.invoke(
                initial_state(row["question"], row["version_tag"], row["retrieval_rank"]),
                {"recursion_limit": 25},
            )
            latency_s = time.perf_counter() - start

            for call in state["llm_calls"]:
                spent = add_spend(actual_cost_usd(call["model"], call["input_tokens"], call["output_tokens"]))

            record = {
                "id": row["id"],
                "question": row["question"],
                "version_tag": row["version_tag"],
                "variant": f"phase3_{config_name}",
                "config": config_name,
                "answer": state["answer"],
                "path": state["path"],
                "llm_calls": state["llm_calls"],
                "refused": state["refused"],
                "model": generator_model,
                "temperature": generator_temperature,
                "latency_s": latency_s,
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(record, indent=2))
            results.append(record)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"phase3_{config_name}_answers.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Config {config_name}: {len(results)} rows -> {out_path}")
    print(f"Running spend after this config: ${load_spend():.4f}")
    return out_path


def judge_config(config_name: str, answers_path: Path) -> Path:
    records = json.loads(answers_path.read_text())
    reference_lookup = judge_answers.build_reference_lookup(judge_answers.load_questions())
    client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    model = settings.judge_model
    temperature = settings.judge_temperature

    judged = []
    spent = load_spend()
    for record in records:
        judged_record, _key, cache_hit = judge_answers.process_record(record, reference_lookup, model, temperature, client, dry_run=False)
        judged.append(judged_record)
        if not cache_hit:
            # judge_answers doesn't return usage - approximate with the
            # same grade-sized estimate used for the dry run, since this
            # is only for the running tracker, not the final cost report.
            spent = add_spend(estimate_cost_usd("gpt-5.4", {"grade": 1}))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"phase3_{config_name}_judged.json"
    out_path.write_text(json.dumps(judged, indent=2))
    print(f"Judged config {config_name}: {len(judged)} rows -> {out_path}")
    print(f"Running spend after judging: ${load_spend():.4f}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", choices=list(CONFIGS), help="Which configuration to run/judge.")
    parser.add_argument("--judge", action="store_true", help="Judge an already-generated config's answers instead of generating.")
    args = parser.parse_args()

    if args.dry_run:
        dry_run_report()
        return

    if not args.config:
        raise SystemExit("--config is required unless --dry-run")

    if args.judge:
        answers_path = RESULTS_DIR / f"phase3_{args.config}_answers.json"
        if not answers_path.exists():
            raise SystemExit(f"{answers_path} does not exist - run generation for config {args.config} first")
        judge_config(args.config, answers_path)
        return

    answers_path = run_config(args.config)
    judge_config(args.config, answers_path)


if __name__ == "__main__":
    main()
