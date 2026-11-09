"""Tests for graph/pipeline.py's routing logic, with everything mocked
(retriever, grader/rewriter/generator LLM clients) - no real API calls, no
DB needed. expand_siblings only touches the database for a chunk whose
heading_path ends "(part N)" (see retrieval/sibling_expansion.py), so these
fixtures use plain, unsplit headings and pass a MagicMock in place of a
real connection - it's never actually called.
"""

from unittest.mock import MagicMock

from graph.pipeline import REFUSAL_TEMPLATE, build_graph, initial_state
from retrieval.base import RetrievedChunk

RANK_TO_TAG = {1: "v2.4.0", 2: "v2.8.2", 3: "v2.13.5"}


def _chunk(chunk_id=1, heading="Some > Heading", text="some chunk text") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id=1, rel_path="docs/f.md", heading_path=heading, raw_text=text, valid_from_rank=1, valid_to_rank=None, score=1.0)


def _mock_retriever(chunks: list[RetrievedChunk]) -> MagicMock:
    retriever = MagicMock()
    retriever.retrieve.return_value = chunks
    return retriever


def _mock_chat_client(contents: list[str]) -> MagicMock:
    """A client whose chat.completions.create returns `contents` in order,
    one per call, each wrapped with a fixed token-usage stub."""
    client = MagicMock()
    responses = [
        MagicMock(choices=[MagicMock(message=MagicMock(content=c))], usage=MagicMock(prompt_tokens=10, completion_tokens=5))
        for c in contents
    ]
    client.chat.completions.create.side_effect = responses
    return client


def test_config_B_siblings_only_generates_without_grading():
    retriever = _mock_retriever([_chunk()])
    generator = _mock_chat_client(["the generated answer"])

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        enable_siblings=True, enable_grade=False, enable_rewrite=False,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["path"] == ["retrieve", "expand", "generate"]
    assert result["answer"] == "the generated answer"
    assert result["refused"] is False
    assert [c["node"] for c in result["llm_calls"]] == ["generate"]


def test_config_C_insufficient_refuses_without_generating():
    retriever = _mock_retriever([_chunk()])
    grader = _mock_chat_client(['{"sufficient": false, "reason": "off topic"}'])
    generator = _mock_chat_client([])  # must never be called

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        grader_client=grader, grader_model="gpt-4o-mini", grader_temperature=0.0,
        enable_siblings=False, enable_grade=True, enable_rewrite=False,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["path"] == ["retrieve", "grade", "refuse"]
    assert result["refused"] is True
    assert result["answer"] == REFUSAL_TEMPLATE.format(version="v2.4.0")
    assert generator.chat.completions.create.call_count == 0
    assert [c["node"] for c in result["llm_calls"]] == ["grade"]


def test_config_C_sufficient_generates():
    retriever = _mock_retriever([_chunk()])
    grader = _mock_chat_client(['{"sufficient": true, "reason": "on topic"}'])
    generator = _mock_chat_client(["the answer"])

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        grader_client=grader, grader_model="gpt-4o-mini", grader_temperature=0.0,
        enable_siblings=False, enable_grade=True, enable_rewrite=False,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["path"] == ["retrieve", "grade", "generate"]
    assert result["answer"] == "the answer"
    assert result["refused"] is False


def test_config_D_rewrites_once_then_refuses_if_still_insufficient():
    retriever = _mock_retriever([_chunk()])
    grader = _mock_chat_client(
        ['{"sufficient": false, "reason": "no"}', '{"sufficient": false, "reason": "still no"}']
    )
    rewriter = _mock_chat_client(["rewritten search query"])
    generator = _mock_chat_client([])  # must never be called

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        grader_client=grader, grader_model="gpt-4o-mini", grader_temperature=0.0,
        rewriter_client=rewriter, rewriter_model="gpt-4o-mini", rewriter_temperature=0.0,
        enable_siblings=False, enable_grade=True, enable_rewrite=True, max_rewrites=1,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["path"] == ["retrieve", "grade", "rewrite", "retrieve", "grade", "refuse"]
    assert result["rewrite_count"] == 1
    assert result["refused"] is True
    assert retriever.retrieve.call_count == 2
    # The second retrieve call used the rewritten query, not the original question.
    second_call_query = retriever.retrieve.call_args_list[1].args[0]
    assert second_call_query == "rewritten search query"
    assert [c["node"] for c in result["llm_calls"]] == ["grade", "rewrite", "grade"]


def test_config_D_rewrite_then_sufficient_generates():
    retriever = _mock_retriever([_chunk()])
    grader = _mock_chat_client(
        ['{"sufficient": false, "reason": "no"}', '{"sufficient": true, "reason": "better now"}']
    )
    rewriter = _mock_chat_client(["rewritten search query"])
    generator = _mock_chat_client(["final answer"])

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        grader_client=grader, grader_model="gpt-4o-mini", grader_temperature=0.0,
        rewriter_client=rewriter, rewriter_model="gpt-4o-mini", rewriter_temperature=0.0,
        enable_siblings=False, enable_grade=True, enable_rewrite=True, max_rewrites=1,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["path"] == ["retrieve", "grade", "rewrite", "retrieve", "grade", "generate"]
    assert result["answer"] == "final answer"
    assert result["refused"] is False


def test_llm_calls_record_model_and_token_usage():
    retriever = _mock_retriever([_chunk()])
    generator = _mock_chat_client(["answer"])

    graph = build_graph(
        retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
        generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
        enable_siblings=False, enable_grade=False, enable_rewrite=False,
    )
    result = graph.invoke(initial_state("q?", "v2.4.0", 1))

    assert result["llm_calls"] == [{"node": "generate", "model": "gpt-4o-mini", "input_tokens": 10, "output_tokens": 5}]


def test_invalid_config_rejected_before_any_call():
    retriever = _mock_retriever([_chunk()])
    generator = _mock_chat_client([])
    try:
        build_graph(
            retriever=retriever, conn=MagicMock(), mode="hybrid_bm25", top_k=5, rank_to_tag=RANK_TO_TAG,
            generator_client=generator, generator_model="gpt-4o-mini", generator_temperature=0.0,
            enable_siblings=False, enable_grade=False, enable_rewrite=True,
        )
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "enable_grade" in str(exc)
