"""Generate LLM answers to the golden questions, in two variants, so a later
grading pass can compare version-aware retrieval against the baseline at the
answer level (not just recall@5).

For every question x version (ranks 1, 2, 3) - including versions whose
golden reference says "Not covered", since those test whether the model
admits the feature is missing rather than inventing an answer - this
produces:
  - "aware":    retrieve top 5 with mode="hybrid_bm25" at the asked rank
  - "baseline": retrieve top 5 with mode="hybrid_bm25" at rank 3 (newest)

Both variants tell the model the SAME true user version in the system
prompt ("The user is on Pydantic {version}") - only the retrieved context
differs. That's deliberate: baseline is meant to simulate a system that
always retrieves from the latest docs regardless of what version the user
is actually on, not a system that also lies to the model about the user's
version.

Retrieval's own query embeddings are cached via retrieval_eval.py's
persisted CachingOpenAIClient (eval/cache/embeddings.json) - the exact same
questions are already in that cache from retrieval_eval.py runs, so this
script makes zero embedding API calls on top of what's already cached.

Chat-completion answers are cached separately, in eval/cache/answers/, one
file per (model, temperature, full prompt text) hash - so a rerun with an
unchanged prompt makes zero LLM API calls, and baseline-at-rank-3 (whose
prompt is byte-identical to aware-at-rank-3, since both retrieve at rank 3
and declare the same user version) reuses aware's cached answer directly.

Usage:
    python -m eval.generate_answers [--dry-run] [--model MODEL] [--temperature T|none]
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import yaml
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from config import REPO_ROOT, settings
from eval.retrieval_eval import CachingOpenAIClient
from retrieval.base import RetrievedChunk
from retrieval.pgvector_store import PgVectorRetriever

QUESTIONS_PATH = REPO_ROOT / "eval" / "golden" / "questions.yaml"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
ANSWER_CACHE_DIR = REPO_ROOT / "eval" / "cache" / "answers"
VERSION_TAGS = ("v2.4.0", "v2.8.2", "v2.13.5")
BASELINE_RANK = 3
TOP_K = 5
MODE = "hybrid_bm25"
MAX_ATTEMPTS = 5

SYSTEM_TEMPLATE = (
    "The user is on Pydantic {version}. Answer ONLY using the context "
    "below - do not rely on any other knowledge of Pydantic. Cite the "
    "heading path(s) you drew the answer from. If the context does not "
    "cover this for Pydantic {version}, say so plainly instead of "
    "guessing.\n\n"
    "Context:\n{context}"
)

# load_questions/get_version_ranks are duplicated from retrieval_eval.py
# rather than imported - see the review note there on whether to extract a
# shared eval/golden.py instead.


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["questions"]


def get_version_ranks(conn: psycopg.Connection) -> dict[str, int]:
    with conn.transaction():
        rows = conn.execute("SELECT version_tag, version_rank FROM versions").fetchall()
    return dict(rows)


def build_context(chunks: list[RetrievedChunk], rank_to_tag: dict[int, str]) -> str:
    """Render retrieved chunks for the prompt, each showing its heading path
    and the version range it's valid for (e.g. "v2.4.0-v2.8.2"). An open
    valid_to_rank is rendered as the newest tracked version, since that's
    the newest tag this corpus has an opinion about."""
    newest_tag = rank_to_tag[max(rank_to_tag)]
    blocks = []
    for c in chunks:
        from_tag = rank_to_tag[c.valid_from_rank]
        to_tag = rank_to_tag[c.valid_to_rank] if c.valid_to_rank is not None else newest_tag
        blocks.append(f"### {c.heading_path} (valid {from_tag}-{to_tag})\n{c.raw_text}")
    return "\n\n".join(blocks)


def build_messages(user_version_tag: str, context: str, question: str) -> list[dict]:
    system = SYSTEM_TEMPLATE.format(version=user_version_tag, context=context)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def prompt_cache_key(model: str, temperature: float | None, messages: list[dict]) -> str:
    prompt_text = "\n---\n".join(f"{m['role']}:{m['content']}" for m in messages)
    digest_input = f"{model}|{temperature}|{prompt_text}".encode("utf-8")
    return hashlib.sha256(digest_input).hexdigest()


def _cache_path(key: str) -> Path:
    return ANSWER_CACHE_DIR / f"{key}.json"


def load_cached_answer(key: str) -> str | None:
    path = _cache_path(key)
    if not path.exists():
        return None
    return json.loads(path.read_text())["answer"]


def save_cached_answer(key: str, model: str, temperature: float | None, messages: list[dict], answer: str) -> None:
    ANSWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(key).write_text(
        json.dumps({"model": model, "temperature": temperature, "messages": messages, "answer": answer})
    )


def _retry_or_raise(attempt: int, exc: Exception) -> None:
    if attempt == MAX_ATTEMPTS:
        raise exc
    wait = 2**attempt
    print(f"  retry {attempt}/{MAX_ATTEMPTS} after {type(exc).__name__}: sleeping {wait}s")
    time.sleep(wait)


def call_llm(client: OpenAI, model: str, temperature: float | None, messages: list[dict]) -> str:
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content
        except RateLimitError as exc:
            # Same distinction as ingestion/gold/embed.py: HTTP 429 covers
            # both "slow down" (transient) and "no quota/credits left"
            # (permanent until billing is fixed) - only the latter should
            # stop retrying.
            if exc.type == "insufficient_quota":
                raise SystemExit(
                    "OpenAI account has no quota/credits remaining. Add credits at "
                    "https://platform.openai.com/settings/organization/billing/ and "
                    "re-run - already-answered prompts are skipped automatically."
                ) from exc
            _retry_or_raise(attempt, exc)
        except (APIConnectionError, APITimeoutError, InternalServerError) as exc:
            _retry_or_raise(attempt, exc)
    raise RuntimeError("unreachable")


def build_units(questions: list[dict], version_ranks: dict[str, int]) -> list[dict]:
    """One unit per (question, version, variant) - every version, including
    ones whose reference starts with "Not covered" (those have no `sources`
    entry and are exactly the cases this script is meant to probe - does the
    model admit the feature is missing, or fabricate an answer). check_sources
    enforces that every other version has a sources entry."""
    units = []
    for q in questions:
        for tag in VERSION_TAGS:
            for variant in ("aware", "baseline"):
                units.append(
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "version_tag": tag,
                        "variant": variant,
                        "retrieval_rank": version_ranks[tag] if variant == "aware" else BASELINE_RANK,
                    }
                )
    return units


def process_unit(
    unit: dict,
    retriever: PgVectorRetriever,
    rank_to_tag: dict[int, str],
    model: str,
    temperature: float | None,
    client: OpenAI | None,
    dry_run: bool,
) -> tuple[dict, str]:
    """Runs retrieval (real, cached via retriever's own client) and builds
    the prompt regardless of dry_run - only the chat-completion call itself
    is skipped in dry-run mode. Returns (result, prompt_cache_key) - the key
    is exposed so callers can dedupe units that build an identical prompt
    (e.g. aware and baseline both land on rank 3 for the same question)
    rather than counting each one as a separate API call."""
    chunks = retriever.retrieve(unit["question"], target_version_rank=unit["retrieval_rank"], top_k=TOP_K, mode=MODE)
    context = build_context(chunks, rank_to_tag)
    messages = build_messages(unit["version_tag"], context, unit["question"])
    key = prompt_cache_key(model, temperature, messages)

    cached = load_cached_answer(key)
    if cached is not None:
        answer, cache_hit = cached, True
    elif dry_run:
        answer, cache_hit = None, False
    else:
        answer = call_llm(client, model, temperature, messages)
        save_cached_answer(key, model, temperature, messages, answer)
        cache_hit = False

    result = {
        "id": unit["id"],
        "question": unit["question"],
        "version_tag": unit["version_tag"],
        "variant": unit["variant"],
        "retrieved": [c.heading_path for c in chunks],
        "answer": answer,
        "model": model,
        "temperature": temperature,
        "cache_hit": cache_hit,
    }
    return result, key


def summarize_calls(keys: list[str], results: list[dict]) -> tuple[int, int, int]:
    """(total answers, unique prompts, API calls needed).

    Several units can build the byte-identical prompt - most notably aware
    and baseline at rank 3, for every question whose true version is the
    newest one - so counting cache misses per unit (as an earlier version
    of this function did) overcounts: on an empty cache it reported 240
    calls needed instead of the 200 actually-distinct prompts. A call is
    needed for a prompt hash if ANY unit sharing that hash came back with
    cache_hit=False - in a real run only the first occurrence of a new hash
    does (the rest are satisfied by the on-disk cache that occurrence just
    wrote); in a dry run, which never writes, every occurrence does, but
    deduping by hash still collapses them to one."""
    total = len(results)
    unique_prompts = len(set(keys))
    calls_needed = len({key for key, result in zip(keys, results) if not result["cache_hit"]})
    return total, unique_prompts, calls_needed


_TEMPERATURE_UNSET = "__unset__"  # distinguishes "flag not passed" from "--temperature none"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run retrieval and build every prompt, print the cached/to-call "
        "counts, and exit without calling the chat-completion API.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Chat model to use. Defaults to settings.answer_model (ANSWER_MODEL in .env).",
    )
    parser.add_argument(
        "--temperature",
        default=_TEMPERATURE_UNSET,
        help="Sampling temperature, or 'none' to omit temperature from the API "
        "call entirely. Defaults to settings.answer_temperature.",
    )
    args = parser.parse_args()

    model = args.model or settings.answer_model
    if not model:
        raise SystemExit("No model given - pass --model or set ANSWER_MODEL in .env")

    if args.temperature == _TEMPERATURE_UNSET:
        temperature = settings.answer_temperature
    elif args.temperature.lower() == "none":
        temperature = None
    else:
        temperature = float(args.temperature)

    real_client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    embedding_client = CachingOpenAIClient(real_client)

    with psycopg.connect(settings.postgres_dsn) as conn:
        version_ranks = get_version_ranks(conn)
        rank_to_tag = {rank: tag for tag, rank in version_ranks.items()}
        retriever = PgVectorRetriever(conn, openai_client=embedding_client)

        units = build_units(load_questions(), version_ranks)
        results = []
        keys = []
        for unit in units:
            result, key = process_unit(unit, retriever, rank_to_tag, model, temperature, real_client, args.dry_run)
            results.append(result)
            keys.append(key)

    total, unique_prompts, calls_needed = summarize_calls(keys, results)

    print(f"total answers: {total}")
    print(f"unique prompts: {unique_prompts}")
    print(f"API calls {'needed' if args.dry_run else 'made'}: {calls_needed}")

    if args.dry_run:
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace("/", "_")
    path = RESULTS_DIR / f"answers_{safe_model}_{timestamp}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n{embedding_client.embeddings.call_count} embedding API call(s) made this run.")
    print(f"Detailed results saved to {path}")


if __name__ == "__main__":
    main()
