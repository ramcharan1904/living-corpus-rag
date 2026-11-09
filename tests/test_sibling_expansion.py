"""Tests for retrieval/sibling_expansion.py - inserts a split section's
parts directly (no retriever call, no embedding needed) at the real,
permanently-seeded version ranks, since expand_siblings queries by rank
through version_filter_sql() same as the retriever does."""

import pytest

from retrieval.base import RetrievedChunk
from retrieval.sibling_expansion import DEFAULT_TOKEN_CAP, expand_siblings
from tests.conftest import FIXTURE_MARKER

SECTION = f"{FIXTURE_MARKER}Fixture Section"


def _insert_part(conn, doc_id, part: int, text: str, valid_from: int, valid_to: int | None):
    with conn.transaction():
        row = conn.execute(
            """
            INSERT INTO chunks
                (doc_id, heading_path, chunk_index, raw_text, embed_text,
                 content_hash, valid_from_rank, valid_to_rank)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING chunk_id
            """,
            (doc_id, f"{SECTION} (part {part})", part, text, text, f"hash-{part}-{valid_from}", valid_from, valid_to),
        ).fetchone()
    return row[0]


def _as_retrieved(conn, chunk_id, doc_id, rel_path, heading_path, text, valid_from, valid_to) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, doc_id=doc_id, rel_path=rel_path, heading_path=heading_path,
        raw_text=text, valid_from_rank=valid_from, valid_to_rank=valid_to, score=1.0,
    )


@pytest.fixture
def three_part_section(pg_conn, version_filter_doc):
    """3 parts of one section, all valid only at rank 1 - the q001-style
    case: a section split into parts, all introduced together."""
    doc_id = version_filter_doc
    ids = [
        _insert_part(pg_conn, doc_id, 1, "part one text " * 5, 1, 1),
        _insert_part(pg_conn, doc_id, 2, "part two text " * 5, 1, 1),
        _insert_part(pg_conn, doc_id, 3, "part three text, the actual answer", 1, 1),
    ]
    return doc_id, ids


def test_expand_returns_all_parts_when_only_one_retrieved(pg_conn, three_part_section):
    doc_id, (id1, id2, id3) = three_part_section
    retrieved = [_as_retrieved(pg_conn, id1, doc_id, "docs/f.md", f"{SECTION} (part 1)", "part one text " * 5, 1, 1)]

    result = expand_siblings(pg_conn, retrieved, target_version_rank=1)

    assert [c.chunk_id for c in result] == [id1, id2, id3]
    # Original retrieved chunk stays first; siblings follow in heading order.
    assert result[0].score == 1.0


def test_expand_is_a_noop_for_an_unsplit_chunk(pg_conn, version_filter_doc):
    doc_id = version_filter_doc
    with pg_conn.transaction():
        row = pg_conn.execute(
            """
            INSERT INTO chunks (doc_id, heading_path, chunk_index, raw_text, embed_text,
                                 content_hash, valid_from_rank, valid_to_rank)
            VALUES (%s, %s, 0, %s, %s, %s, 1, 1) RETURNING chunk_id
            """,
            (doc_id, f"{FIXTURE_MARKER}Unsplit Section", "whole section text", "whole section text", "hash-unsplit"),
        ).fetchone()
    chunk_id = row[0]
    retrieved = [_as_retrieved(pg_conn, chunk_id, doc_id, "docs/f.md", f"{FIXTURE_MARKER}Unsplit Section", "whole section text", 1, 1)]

    result = expand_siblings(pg_conn, retrieved, target_version_rank=1)

    assert [c.chunk_id for c in result] == [chunk_id]


def test_token_cap_stops_adding_siblings(pg_conn, three_part_section):
    doc_id, (id1, id2, id3) = three_part_section
    retrieved = [_as_retrieved(pg_conn, id1, doc_id, "docs/f.md", f"{SECTION} (part 1)", "part one text " * 5, 1, 1)]

    # Cap equal to the already-retrieved chunk's own token count - no room
    # for any sibling at all.
    result = expand_siblings(pg_conn, retrieved, target_version_rank=1, token_cap=1)
    assert [c.chunk_id for c in result] == [id1]

    # A generous cap fits everything (used elsewhere as the real default).
    result_full = expand_siblings(pg_conn, retrieved, target_version_rank=1, token_cap=DEFAULT_TOKEN_CAP)
    assert {c.chunk_id for c in result_full} == {id1, id2, id3}


def test_version_filter_excludes_a_sibling_not_valid_at_the_target_rank(pg_conn, version_filter_doc):
    doc_id = version_filter_doc
    id1 = _insert_part(pg_conn, doc_id, 1, "rank1 and rank2 text", 1, 2)
    id2 = _insert_part(pg_conn, doc_id, 2, "rank2 only text", 2, 2)

    retrieved = [_as_retrieved(pg_conn, id1, doc_id, "docs/f.md", f"{SECTION} (part 1)", "rank1 and rank2 text", 1, 2)]

    result_rank1 = expand_siblings(pg_conn, retrieved, target_version_rank=1)
    assert [c.chunk_id for c in result_rank1] == [id1]  # part 2 not valid at rank 1, excluded

    result_rank2 = expand_siblings(pg_conn, retrieved, target_version_rank=2)
    assert {c.chunk_id for c in result_rank2} == {id1, id2}  # both valid at rank 2
