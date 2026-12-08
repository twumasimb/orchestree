"""Text of a non-streaming LiteLLM chat completion."""

from typing import cast


def completion_text(response: object) -> str:
    """Return the assistant message, or "" when the model sent none.

    ``litellm.completion`` is typed as a model response, a stream, or a
    coroutine. These calls do not stream. A test may pass a stand-in with
    the same ``choices`` attribute. Some providers return the message as a
    list of parts instead of one string.
    """
    from litellm.types.utils import ModelResponse

    if not isinstance(response, ModelResponse):
        response = cast(ModelResponse, response)
    # The stub says str | None. Some providers send a list of parts.
    content: object = response.choices[0].message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text", "")
                parts.append(text if isinstance(text, str) else str(text))
            else:
                parts.append(str(part))
        return " ".join(parts).strip()
    return ""
