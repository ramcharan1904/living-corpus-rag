"""The Phase 3 loop, as a LangGraph state machine:

    retrieve -> [expand siblings] -> [grade] -> sufficient: generate
                                               -> insufficient, retries left: rewrite -> retrieve (again)
                                               -> insufficient, no retries left: refuse

Each of the three bracketed stages can be switched off independently
(`enable_siblings`, `enable_grade`, `enable_rewrite`), so the same graph
builds every configuration P3-5's ablation needs:
  - siblings off, grade off            -> plain aware retrieval + generate (~ Phase 2's aware arm)
  - siblings on,  grade off            -> config B (+ sibling expansion)
  - siblings on,  grade on, rewrite off -> config C (+ grade/refuse, no rewrite)
  - siblings on,  grade on, rewrite on  -> config D (full loop)

`refuse` never calls an LLM - a fixed template, since the point of grading
is to replace a guess with an honest "I don't know" the generator doesn't
always produce on its own (see NOTES.md's breakdown of aware's "Not
covered" fabrications).

State is a TypedDict; each node returns only the keys it changes, which
LangGraph merges into the running state (plain overwrite - this graph
never needs a key two nodes write to in the same step, so no reducer
annotations are needed).
"""

from typing import TypedDict

from langgraph.graph import END, StateGraph
from openai import OpenAI
from psycopg import Connection

from graph.generate import generate_answer
from graph.grade import grade_sufficiency
from graph.rewrite import rewrite_query
from retrieval.base import RetrievedChunk
from retrieval.sibling_expansion import DEFAULT_TOKEN_CAP, expand_siblings

REFUSAL_TEMPLATE = "The {version} docs don't cover this."


class GraphState(TypedDict):
    question: str
    search_query: str
    version_tag: str
    target_version_rank: int
    chunks: list[RetrievedChunk]
    sufficient: bool | None
    grade_reason: str | None
    rewrite_count: int
    answer: str | None
    refused: bool
    path: list[str]
    llm_calls: list[dict]


def initial_state(question: str, version_tag: str, target_version_rank: int) -> GraphState:
    return GraphState(
        question=question,
        search_query=question,
        version_tag=version_tag,
        target_version_rank=target_version_rank,
        chunks=[],
        sufficient=None,
        grade_reason=None,
        rewrite_count=0,
        answer=None,
        refused=False,
        path=[],
        llm_calls=[],
    )


def build_graph(
    *,
    retriever,
    conn: Connection,
    mode: str,
    top_k: int,
    rank_to_tag: dict[int, str],
    generator_client: OpenAI,
    generator_model: str,
    generator_temperature: float | None,
    grader_client: OpenAI | None = None,
    grader_model: str | None = None,
    grader_temperature: float | None = 0.0,
    rewriter_client: OpenAI | None = None,
    rewriter_model: str | None = None,
    rewriter_temperature: float | None = 0.0,
    enable_siblings: bool = True,
    enable_grade: bool = False,
    enable_rewrite: bool = False,
    token_cap: int = DEFAULT_TOKEN_CAP,
    max_rewrites: int = 1,
    prompt_variant: str = "default",
):
    """Returns a compiled graph. Call .invoke(initial_state(...), {"recursion_limit": 25})."""
    if enable_grade and (grader_client is None or grader_model is None):
        raise ValueError("enable_grade=True requires grader_client and grader_model")
    if enable_rewrite and not enable_grade:
        raise ValueError("enable_rewrite=True requires enable_grade=True (nothing routes to rewrite otherwise)")
    if enable_rewrite and (rewriter_client is None or rewriter_model is None):
        raise ValueError("enable_rewrite=True requires rewriter_client and rewriter_model")

    def node_retrieve(state: GraphState) -> dict:
        chunks = retriever.retrieve(state["search_query"], target_version_rank=state["target_version_rank"], top_k=top_k, mode=mode)
        return {"chunks": chunks, "path": state["path"] + ["retrieve"]}

    def node_expand(state: GraphState) -> dict:
        expanded = expand_siblings(conn, state["chunks"], state["target_version_rank"], token_cap=token_cap)
        return {"chunks": expanded, "path": state["path"] + ["expand"]}

    def node_grade(state: GraphState) -> dict:
        result, usage = grade_sufficiency(
            grader_client, grader_model, grader_temperature, state["question"], state["version_tag"], state["chunks"]
        )
        call_record = {"node": "grade", "model": grader_model, **usage}
        return {
            "sufficient": result["sufficient"],
            "grade_reason": result["reason"],
            "path": state["path"] + ["grade"],
            "llm_calls": state["llm_calls"] + [call_record],
        }

    def node_rewrite(state: GraphState) -> dict:
        new_query, usage = rewrite_query(rewriter_client, rewriter_model, rewriter_temperature, state["question"])
        call_record = {"node": "rewrite", "model": rewriter_model, **usage}
        return {
            "search_query": new_query,
            "rewrite_count": state["rewrite_count"] + 1,
            "path": state["path"] + ["rewrite"],
            "llm_calls": state["llm_calls"] + [call_record],
        }

    def node_generate(state: GraphState) -> dict:
        answer, usage = generate_answer(
            generator_client, generator_model, generator_temperature, state["version_tag"], state["question"], state["chunks"], rank_to_tag,
            prompt_variant=prompt_variant,
        )
        call_record = {"node": "generate", "model": generator_model, **usage}
        return {
            "answer": answer,
            "path": state["path"] + ["generate"],
            "llm_calls": state["llm_calls"] + [call_record],
        }

    def node_refuse(state: GraphState) -> dict:
        return {
            "answer": REFUSAL_TEMPLATE.format(version=state["version_tag"]),
            "refused": True,
            "path": state["path"] + ["refuse"],
        }

    def route_after_grade(state: GraphState) -> str:
        if state["sufficient"]:
            return "generate"
        if enable_rewrite and state["rewrite_count"] < max_rewrites:
            return "rewrite"
        return "refuse"

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("generate", node_generate)
    graph.add_node("refuse", node_refuse)
    graph.set_entry_point("retrieve")

    post_retrieve = "retrieve"
    if enable_siblings:
        graph.add_node("expand", node_expand)
        graph.add_edge("retrieve", "expand")
        post_retrieve = "expand"

    if enable_grade:
        graph.add_node("grade", node_grade)
        graph.add_edge(post_retrieve, "grade")
        path_map = {"generate": "generate", "refuse": "refuse"}
        if enable_rewrite:
            graph.add_node("rewrite", node_rewrite)
            graph.add_edge("rewrite", "retrieve")
            path_map["rewrite"] = "rewrite"
        graph.add_conditional_edges("grade", route_after_grade, path_map)
    else:
        graph.add_edge(post_retrieve, "generate")

    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    return graph.compile()
