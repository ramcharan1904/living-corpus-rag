"""Query rewrite: one LLM call that turns a plain-English question into
documentation-style search vocabulary, run only when the grade node says
retrieval was insufficient.

Targets vocabulary mismatches generally (e.g. "turn off" vs "Disabling") -
the instruction below is deliberately general, with no per-question
examples or synonym lists pulled from the golden set itself (ground rule:
no per-question hacks - tuning search terms to this 40-question set would
be overfitting a test set that's supposed to measure the real behavior).
"""

from openai import OpenAI

REWRITE_SYSTEM = (
    "Rewrite the user's question into a short search query optimized for "
    "finding it in software documentation. Prefer the vocabulary technical "
    "documentation actually uses (e.g. feature names, API identifiers, "
    "nouns describing the capability) over the conversational phrasing of "
    "the original question. Keep it to a single query, no explanation, no "
    "quotation marks."
)


def rewrite_query(client: OpenAI, model: str, temperature: float | None, question: str) -> tuple[str, dict]:
    """Returns (rewritten_query, {"input_tokens": int, "output_tokens": int})."""
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": question},
    ]
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    usage = {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens}
    return response.choices[0].message.content.strip(), usage
