"""Final-answer generation for the Phase 3 graph.

Reuses eval/generate_answers.py's prompt-building (build_context,
build_messages) unchanged - that logic doesn't care whether its chunks
came from plain retrieval or sibling expansion, so there's nothing
Phase-3-specific to write there. Unlike generate_answers.call_llm, this
also returns token usage - the graph needs per-call input/output tokens
for the A-D cost comparison in P3-5.
"""

from openai import OpenAI

from eval.generate_answers import build_context, build_messages
from retrieval.base import RetrievedChunk


def generate_answer(
    client: OpenAI,
    model: str,
    temperature: float | None,
    version_tag: str,
    question: str,
    chunks: list[RetrievedChunk],
    rank_to_tag: dict[int, str],
) -> tuple[str, dict]:
    """Returns (answer_text, {"input_tokens": int, "output_tokens": int})."""
    context = build_context(chunks, rank_to_tag)
    messages = build_messages(version_tag, context, question)
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    usage = {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens}
    return response.choices[0].message.content, usage
