"""Rerank ceiling: for every golden (question, version) row that has a gold
chunk (the same rows retrieval_eval.py scores recall@5 against), run the
current hybrid retrieval (hybrid_bm25) at top_k=20 and record where the gold
chunk actually lands in that ranked list - 1-20, or "missing" if it never
appears in the top 20 at all.

This answers a narrower question than recall@5: not "did we hit," but "how
far off were the misses." A miss at rank 6-10 is a ranking problem a
reranker could plausibly fix - the chunk was retrieved, just not ranked high
enough. A miss past rank 20 ("missing") is a retrieval-pool problem no
reranker can fix, because the chunk was never in the candidate set to begin
with.

No LLM calls, no generation, no pipeline or golden-set changes. Query
embeddings reuse retrieval_eval.py's on-disk cache
(eval/cache/embeddings.json) via the same CachingOpenAIClient, so any row
already embedded by a prior recall run costs zero additional API calls here.

Usage:
    python -m eval.rerank_ceiling
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from openai import OpenAI

from config import REPO_ROOT, settings
from eval.matching import is_hit
from eval.retrieval_eval import CachingOpenAIClient, build_eval_rows, get_version_ranks, load_questions
from retrieval.base import RetrievedChunk
from retrieval.pgvector_store import PgVectorRetriever

TOP_K = 20
MODE = "hybrid_bm25"
REPORT_DIR = REPO_ROOT / "eval" / "reports" / "rerank_ceiling"

# The chunk this script was specifically asked to track (S08/q022/v2.13.5 -
# see eval/reports/phase3/README.md's Calibration section).
TRACKED_QUESTION_ID = "q022"
TRACKED_VERSION_TAG = "v2.13.5"
TRACKED_CHUNK_ID = 738


def gold_rank(chunks: list[RetrievedChunk], source: str) -> int | None:
    """1-indexed rank of the first (best-ranked) chunk matching `source`
    under the project's shared is_hit rule, or None if no chunk in `chunks`
    matches."""
    for i, c in enumerate(chunks, start=1):
        if is_hit([c.heading_path], source):
            return i
    return None


def bucket(rank: int | None) -> str:
    if rank is None:
        return "missing"
    if rank <= 5:
        return "1-5"
    if rank <= 10:
        return "6-10"
    return "11-20"


def run(retriever: PgVectorRetriever, rows: list[dict]) -> list[dict]:
    results = []
    for row in rows:
        chunks = retriever.retrieve(row["question"], target_version_rank=row["rank"], top_k=TOP_K, mode=MODE)
        rank = gold_rank(chunks, row["source"])
        above = chunks[: rank - 1] if rank is not None else chunks
        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "version_tag": row["version_tag"],
                "source": row["source"],
                "rank": rank,
                "bucket": bucket(rank),
                "headings_above": [c.heading_path for c in above],
                "top20_chunk_ids": [c.chunk_id for c in chunks],
            }
        )
    return results


def print_distribution(results: list[dict]) -> None:
    buckets = ("1-5", "6-10", "11-20", "missing")
    counts = {b: sum(1 for r in results if r["bucket"] == b) for b in buckets}
    total = len(results)
    print(f"Rank distribution over {total} golden (question, version) rows ({MODE}, top_k={TOP_K}):\n")
    for b in buckets:
        n = counts[b]
        print(f"  {b:>8}: {n:3d}  ({100 * n / total:.1f}%)")


def print_below_top5(results: list[dict]) -> None:
    misses = [r for r in results if r["rank"] is None or r["rank"] > 5]
    print(f"\nRows where gold is NOT in the top 5 ({len(misses)}):\n")
    for r in misses:
        rank_str = "missing" if r["rank"] is None else str(r["rank"])
        print(f"  {r['id']} / {r['version_tag']}  gold_rank={rank_str}  source={r['source']!r}")
        label = "ranked above it" if r["rank"] is not None else "top 20 (gold never appears)"
        print(f"    headings {label}:")
        for h in r["headings_above"]:
            print(f"      - {h}")
        print()


def print_tracked_chunk(results: list[dict]) -> None:
    result = next((r for r in results if r["id"] == TRACKED_QUESTION_ID and r["version_tag"] == TRACKED_VERSION_TAG), None)
    print(f"\n{TRACKED_QUESTION_ID} / {TRACKED_VERSION_TAG}, chunk_id={TRACKED_CHUNK_ID}:")
    if result is None:
        print(f"  Not found among the {len(results)} golden rows with a gold chunk.")
        return
    chunk_rank = None
    for i, cid in enumerate(result["top20_chunk_ids"], start=1):
        if cid == TRACKED_CHUNK_ID:
            chunk_rank = i
            break
    print(f"  gold_rank (by heading match, source={result['source']!r}): {result['bucket']} (rank {result['rank']})")
    print(f"  chunk_id={TRACKED_CHUNK_ID} rank by exact chunk_id in the same top-{TOP_K}: "
          f"{chunk_rank if chunk_rank is not None else 'missing'}")


def save_results(results: list[dict]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = REPORT_DIR / f"rerank_ceiling_{timestamp}.json"
    path.write_text(json.dumps(results, indent=2))
    return path


def main() -> None:
    with psycopg.connect(settings.postgres_dsn) as conn:
        version_ranks = get_version_ranks(conn)
        real_client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        caching_client = CachingOpenAIClient(real_client)
        rows = build_eval_rows(load_questions(), version_ranks)
        retriever = PgVectorRetriever(conn, openai_client=caching_client)

        results = run(retriever, rows)

        print_distribution(results)
        print_below_top5(results)
        print_tracked_chunk(results)

    path = save_results(results)
    print(f"\n{caching_client.embeddings.call_count} embedding API call(s) made this run.")
    print(f"Detailed results saved to {path}")


if __name__ == "__main__":
    main()
