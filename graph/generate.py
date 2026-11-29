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

# "conservative" mode (see NOTES.md, the B2 ablation): a stricter system
# prompt that spells out version-silence as a possible outcome, asks for a
# fixed "NOT COVERED:" prefix when it applies, and tells the model
# explicitly not to use its own knowledge of other Pydantic versions.
# Selected via generate_answer's prompt_variant="conservative" - "default"
# (eval.generate_answers.build_messages, unchanged) stays the default so
# config B keeps reproducing byte-identical prompts. Kept as an optional
# mode, not promoted to default: it trades 3 recoveries for 5 new false
# refusals on covered rows (net merged-accuracy loss) - see NOTES.md for
# when that tradeoff is worth taking anyway.
SYSTEM_TEMPLATE_CONSERVATIVE = (
    "You answer questions about Pydantic {version} using ONLY the documentation "
    "excerpts below. These excerpts come from the Pydantic {version} docs.\n\n"
    "Rules:\n"
    "1. Treat the excerpts as the complete truth for {version}. If a feature or "
    "behavior is not described in them, assume it does not exist in {version}, "
    "even if you know it exists in other Pydantic versions. Your own knowledge of "
    "Pydantic may describe newer or older versions, so do not use it.\n"
    "2. Answer the specific question asked. If the excerpts discuss the general "
    "topic but do not state the specific behavior or option asked about, the "
    "question is NOT covered.\n"
    "3. If only part of the question is covered, answer that part and state which "
    "part is not covered. Do not claim something is impossible unless the excerpts "
    "say so.\n"
    "4. Only show code that appears in the excerpts, or a minimal adaptation of it. "
    "Do not invent APIs, parameters, or example behavior.\n"
    "5. Cite the heading path for each claim.\n"
    "6. If the question is not covered, reply exactly: "
    "\"NOT COVERED: The Pydantic {version} docs do not cover this.\" "
    "and add one sentence naming the closest related topic the excerpts do cover, if any.\n\n"
    "Excerpts:\n{context}"
)


def build_messages_conservative(version_tag: str, context: str, question: str) -> list[dict]:
    system = SYSTEM_TEMPLATE_CONSERVATIVE.format(version=version_tag, context=context)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def generate_answer(
    client: OpenAI,
    model: str,
    temperature: float | None,
    version_tag: str,
    question: str,
    chunks: list[RetrievedChunk],
    rank_to_tag: dict[int, str],
    prompt_variant: str = "default",
) -> tuple[str, dict]:
    """Returns (answer_text, {"input_tokens": int, "output_tokens": int}).

    prompt_variant selects the system prompt template: "default" (unchanged
    eval.generate_answers.build_messages) or "conservative"
    (SYSTEM_TEMPLATE_CONSERVATIVE above).
    """
    context = build_context(chunks, rank_to_tag)
    if prompt_variant == "default":
        messages = build_messages(version_tag, context, question)
    elif prompt_variant == "conservative":
        messages = build_messages_conservative(version_tag, context, question)
    else:
        raise ValueError(f"unknown prompt_variant: {prompt_variant!r}")
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    usage = {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens}
    return response.choices[0].message.content, usage
