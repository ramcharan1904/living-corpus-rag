"""Relevance grading: one cheap LLM call that checks whether retrieved
context actually answers the question for the version the user is on,
before generation runs on it.

Targets the "Not covered" fabrication failures in NOTES.md's breakdown of
aware's incorrect answers (3 of 7): the generator had no way to tell
"the docs are silent" apart from "I should guess anyway" except being told
to, in the system prompt, which gpt-4o-mini sometimes ignores. A dedicated
grading step makes that check structural instead of hoping the generator's
instruction-following holds.

Structured output (JSON schema, strict) same pattern as eval/judge_answers.py:
{"sufficient": bool, "reason": str}.
"""

import json

from openai import OpenAI

from retrieval.base import RetrievedChunk

GRADE_SYSTEM = (
    "You check whether retrieved documentation excerpts are sufficient to "
    "answer a question about the Pydantic library, for the specific "
    "version the user is on. Judge ONLY whether the excerpts contain "
    "enough information to answer - do not answer the question yourself, "
    "and do not use any outside knowledge of Pydantic.\n\n"
    "Return sufficient=true only if the excerpts directly address the "
    "question for this version. Return sufficient=false if the excerpts "
    "are about a different topic, are too incomplete to answer "
    "confidently, or don't mention this version's behavior at all."
)

GRADE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "sufficiency_grade",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sufficient": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["sufficient", "reason"],
            "additionalProperties": False,
        },
    },
}


def build_grade_messages(question: str, version_tag: str, chunks: list[RetrievedChunk]) -> list[dict]:
    context = "\n\n".join(f"### {c.heading_path}\n{c.raw_text}" for c in chunks)
    user = f"User's Pydantic version: {version_tag}\nQuestion: {question}\n\nRetrieved excerpts:\n{context}"
    return [
        {"role": "system", "content": GRADE_SYSTEM},
        {"role": "user", "content": user},
    ]


def grade_sufficiency(
    client: OpenAI, model: str, temperature: float | None, question: str, version_tag: str, chunks: list[RetrievedChunk]
) -> tuple[dict, dict]:
    """Returns ({"sufficient": bool, "reason": str}, {"input_tokens": int,
    "output_tokens": int}). Raises ValueError if the model returns
    something outside that shape - structured output with strict=True
    should prevent this, but the contract is enforced here too rather than
    trusted blindly (same defensive pattern as judge_answers.py)."""
    messages = build_grade_messages(question, version_tag, chunks)
    kwargs = {"model": model, "messages": messages, "response_format": GRADE_SCHEMA}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    parsed = json.loads(response.choices[0].message.content)
    if not isinstance(parsed.get("sufficient"), bool) or not isinstance(parsed.get("reason"), str):
        raise ValueError(f"Grade response missing/wrong-typed fields: {parsed!r}")
    usage = {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens}
    return parsed, usage
