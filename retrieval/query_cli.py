"""Manual spot-check: run one retrieval query (and, with --generate, the
full generate step too) against the live DB, without going through the
full 94/120-row eval harness.

Usage:
    python -m retrieval.query_cli --question "How do I use ConfigDict?" --version v2.8.2
    python -m retrieval.query_cli --question "..." --version v2.4.0 --mode dense --top-k 3
    python -m retrieval.query_cli --question "..." --version v2.4.0 --mode dense --top-k 3 --generate
"""

import argparse
import time

import psycopg
from openai import OpenAI

from config import settings
from eval.retrieval_eval import get_version_ranks
from graph.generate import generate_answer
from retrieval.pgvector_store import PgVectorRetriever

MODES = ("dense", "keyword", "hybrid", "bm25", "hybrid_bm25")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--version", required=True, help="Version tag, e.g. v2.4.0 (baseline check: pass v2.13.5).")
    parser.add_argument("--mode", default="hybrid_bm25", choices=MODES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generate", action="store_true", help="Also run the generator (costs one real API call) and print its answer.")
    args = parser.parse_args()

    with psycopg.connect(settings.postgres_dsn) as conn:
        version_ranks = get_version_ranks(conn)
        if args.version not in version_ranks:
            raise SystemExit(f"Unknown version {args.version!r}. Known: {sorted(version_ranks)}")
        target_rank = version_ranks[args.version]
        rank_to_tag = {rank: tag for tag, rank in version_ranks.items()}

        client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        retriever = PgVectorRetriever(conn, openai_client=client)
        pipeline_start = time.perf_counter()
        chunks = retriever.retrieve(args.question, target_version_rank=target_rank, top_k=args.top_k, mode=args.mode)
        retrieve_seconds = time.perf_counter() - pipeline_start

        print(f"Question: {args.question}")
        print(f"Version: {args.version} (rank {target_rank})  Mode: {args.mode}  Top-k: {args.top_k}")
        print(f"Retrieved {len(chunks)} chunk(s) in {retrieve_seconds:.3f}s:\n")
        for i, c in enumerate(chunks, start=1):
            validity = f"rank {c.valid_from_rank}-{c.valid_to_rank if c.valid_to_rank is not None else 'latest'}"
            print(f"[{i}] score={c.score:.4f}  {c.heading_path}  ({validity})")
            print(f"    {c.rel_path}  chunk_id={c.chunk_id}")
            snippet = c.raw_text.strip().replace("\n", " ")
            print(f"    {snippet[:200]}{'...' if len(snippet) > 200 else ''}\n")

        if args.generate:
            if not settings.answer_model:
                raise SystemExit("--generate needs ANSWER_MODEL set in .env")
            generate_start = time.perf_counter()
            answer, usage = generate_answer(
                client, settings.answer_model, settings.answer_temperature, args.version, args.question, chunks, rank_to_tag
            )
            generate_seconds = time.perf_counter() - generate_start
            pipeline_seconds = time.perf_counter() - pipeline_start
            print("=" * 70)
            print(
                f"Generated answer ({settings.answer_model}, {usage['input_tokens']}+{usage['output_tokens']} tokens, "
                f"{generate_seconds:.3f}s):\n"
            )
            print(answer)
            print(f"\nTotal time: {pipeline_seconds:.3f}s "
                  f"(retrieve {retrieve_seconds:.3f}s + generate {generate_seconds:.3f}s)")
        else:
            print(f"Total time: {retrieve_seconds:.3f}s (retrieve only)")


if __name__ == "__main__":
    main()
