"""Tests for eval/generate_answers.py's prompt-caching behavior: re-running
with an unchanged prompt makes no further LLM calls, and baseline-at-rank-3
reuses aware-at-rank-3's cached answer - their prompts are byte-identical,
since both retrieve at rank 3 and declare the same true user version.

Mocks both the embedding client (never touches the network) and the chat
client (MagicMock), and redirects the answer cache to a pytest tmp_path, so
this test never reads or writes the real eval/cache/answers/.
"""

from unittest.mock import MagicMock

import pytest

from pgvector.psycopg import register_vector

from eval import generate_answers
from retrieval.pgvector_store import PgVectorRetriever
from tests.conftest import FIXTURE_MARKER

FIXTURE_WORD = "zzqanswerfixtureword"


def _one_hot(dim: int = 1536) -> list[float]:
    vec = [0.0] * dim
    vec[0] = 1.0
    return vec


ONE_HOT = _one_hot()


def _fake_embedding_client(vector: list[float]) -> MagicMock:
    client = MagicMock()

    def fake_create(model, input, dimensions):
        return MagicMock(data=[MagicMock(embedding=list(vector)) for _ in input])

    client.embeddings.create.side_effect = fake_create
    return client


def _fake_llm_client(answer: str = "mock answer") -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **kwargs: MagicMock(
        choices=[MagicMock(message=MagicMock(content=answer))]
    )
    return client


@pytest.fixture
def answer_fixture_chunk(pg_conn, version_filter_doc):
    """One chunk valid from rank 3 onward - a candidate under both
    aware-at-rank-3 and baseline-at-rank-3 retrieval - with a one-hot
    embedding and FIXTURE_WORD in its text for bm25 to match on."""
    register_vector(pg_conn)
    doc_id = version_filter_doc
    text = f"Chunk contains {FIXTURE_WORD} for testing."
    with pg_conn.transaction():
        row = pg_conn.execute(
            """
            INSERT INTO chunks
                (doc_id, heading_path, chunk_index, raw_text, embed_text,
                 content_hash, valid_from_rank, valid_to_rank, embedding, embedded_at)
            VALUES (%s, %s, 0, %s, %s, %s, 3, NULL, %s, now())
            RETURNING chunk_id
            """,
            (doc_id, f"{FIXTURE_MARKER}answerChunk", text, text, f"hash-{FIXTURE_WORD}", ONE_HOT),
        ).fetchone()
    return row[0]


def test_generate_answers_caches_and_reuses_baseline_at_rank3(pg_conn, answer_fixture_chunk, monkeypatch, tmp_path):
    monkeypatch.setattr(generate_answers, "ANSWER_CACHE_DIR", tmp_path / "answers")

    embed_client = _fake_embedding_client(ONE_HOT)
    retriever = PgVectorRetriever(pg_conn, openai_client=embed_client)
    llm_client = _fake_llm_client()

    version_ranks = generate_answers.get_version_ranks(pg_conn)
    rank_to_tag = {rank: tag for tag, rank in version_ranks.items()}
    newest_tag = rank_to_tag[max(rank_to_tag)]

    # Simulates the case where a question's true version IS the newest one:
    # aware and baseline both retrieve at rank 3 and declare the same user
    # version, so their prompts - and therefore their cache keys - must match.
    aware_rank3 = {
        "id": "qZZ",
        "question": FIXTURE_WORD,
        "version_tag": newest_tag,
        "variant": "aware",
        "retrieval_rank": 3,
    }
    baseline_rank3 = {**aware_rank3, "variant": "baseline"}

    r1, key1 = generate_answers.process_unit(
        aware_rank3, retriever, rank_to_tag, "test-model", 0.0, llm_client, dry_run=False
    )
    r2, key2 = generate_answers.process_unit(
        baseline_rank3, retriever, rank_to_tag, "test-model", 0.0, llm_client, dry_run=False
    )

    assert r1["cache_hit"] is False
    assert r2["cache_hit"] is True
    assert r2["answer"] == r1["answer"]
    assert llm_client.chat.completions.create.call_count == 1

    # On an empty cache, aware and baseline at rank 3 build one identical
    # prompt, so the reported API-call count must equal the unique-prompt
    # count (1), not the unit count (2) - this is the dedup summarize_calls
    # exists for.
    total, unique_prompts, calls_needed = generate_answers.summarize_calls([key1, key2], [r1, r2])
    assert total == 2
    assert unique_prompts == 1
    assert calls_needed == unique_prompts == 1

    # A third call with the same unit as r1 (simulating a rerun) must also
    # hit the cache - 0 further LLM calls.
    r3, _ = generate_answers.process_unit(
        aware_rank3, retriever, rank_to_tag, "test-model", 0.0, llm_client, dry_run=False
    )
    assert r3["cache_hit"] is True
    assert llm_client.chat.completions.create.call_count == 1
