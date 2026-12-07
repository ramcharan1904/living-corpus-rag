"""Sibling-part expansion: when a retrieved chunk is part N of a section
chunking.py split into multiple parts, pull in the section's other parts
(valid at the same rank) so generation sees the whole section, not just
whichever part the retriever happened to rank highest.

Motivating case (see NOTES.md, "The q001 split-section case"): q001/v2.4.0's
answer lives in `Fields > Field aliases`, split into 3 parts; the key
identifier is only in part 3, but retrieval surfaced part 1. No amount of
better ranking fixes that by itself - the fix is to not need the ranker to
pick the exact right part, by handing the whole section to the generator
instead of just the top-ranked fragment of it.

No LLM call - this is pure retrieval/DB work, run between retrieve() and
the grading/generation step in the Phase 3 graph.
"""

import re

import psycopg
import tiktoken

from retrieval.base import RetrievedChunk
from retrieval.pgvector_store import version_filter_sql

PART_RE = re.compile(r"^(.*) \(part \d+\)$")
DEFAULT_TOKEN_CAP = 3000

_ENC = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_base(heading_path: str) -> str | None:
    """The section name without its `(part N)` suffix, or None if this
    heading isn't part of a split section at all."""
    m = PART_RE.match(heading_path)
    return m.group(1) if m else None


def _fetch_siblings(conn: psycopg.Connection, base: str, target_version_rank: int) -> list[RetrievedChunk]:
    """All chunks of `base`'s split section valid at the given rank, in
    part order. Escapes `_`/`%` in `base` before building the LIKE pattern -
    SQL LIKE treats `_` as "match any one character", and almost every
    Pydantic heading-adjacent identifier contains one; an unescaped pattern
    would silently match far more than the literal section name (see
    NOTES.md, "The analysis mistake")."""
    escaped = base.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%")
    prefix = f"{escaped} (part %"
    version_sql = version_filter_sql()

    with conn.transaction():
        rows = conn.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, d.rel_path, c.heading_path, c.raw_text,
                   c.valid_from_rank, c.valid_to_rank
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.heading_path LIKE %(prefix)s ESCAPE '\\'
              AND ({version_sql})
            ORDER BY c.heading_path
            """,
            {"prefix": prefix, "target_rank": target_version_rank},
        ).fetchall()

    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            rel_path=rel_path,
            heading_path=heading_path,
            raw_text=raw_text,
            valid_from_rank=valid_from_rank,
            valid_to_rank=valid_to_rank,
            score=0.0,  # not retriever-ranked - it was pulled in as a sibling, not scored
        )
        for chunk_id, doc_id, rel_path, heading_path, raw_text, valid_from_rank, valid_to_rank in rows
    ]


def expand_siblings(
    conn: psycopg.Connection,
    chunks: list[RetrievedChunk],
    target_version_rank: int,
    token_cap: int = DEFAULT_TOKEN_CAP,
) -> list[RetrievedChunk]:
    """Returns `chunks` with each split-section chunk's missing siblings
    inserted right after it, in heading order, deduplicated, and capped so
    the total token count across the returned list never exceeds
    `token_cap` (chunks already in `chunks` count toward the cap but are
    never dropped to make room - only candidate siblings are skipped once
    the cap is hit)."""
    seen_ids = {c.chunk_id for c in chunks}
    total_tokens = sum(_count_tokens(c.raw_text) for c in chunks)

    result: list[RetrievedChunk] = []
    for chunk in chunks:
        result.append(chunk)
        base = _split_base(chunk.heading_path)
        if base is None:
            continue
        for sibling in _fetch_siblings(conn, base, target_version_rank):
            if sibling.chunk_id in seen_ids:
                continue
            sibling_tokens = _count_tokens(sibling.raw_text)
            if total_tokens + sibling_tokens > token_cap:
                continue
            result.append(sibling)
            seen_ids.add(sibling.chunk_id)
            total_tokens += sibling_tokens

    return result
