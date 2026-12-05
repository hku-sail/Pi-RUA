"""Domain-neutral expired-prefix summary writer."""

from __future__ import annotations

from ..contracts import AuxiliaryPromptTemplates

PROMPT = AuxiliaryPromptTemplates().summary_prompt


def summarize(prefix, *, generate, prompt: str | None = None, **kwargs):
    parts = []
    for entry in prefix:
        visible = getattr(entry, "visible_parts", None)
        if visible is None:
            visible = getattr(entry, "visible", ())
        parts.extend(visible)
    return generate(role="summary", prompt=prompt or PROMPT, parts=parts, **kwargs)
