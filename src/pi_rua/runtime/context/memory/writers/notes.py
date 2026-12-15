"""Domain-neutral incremental notes writer."""

from __future__ import annotations

from ..contracts import AuxiliaryPromptTemplates
from ..evidence import compact, text_part

PROMPT = AuxiliaryPromptTemplates().notes_prompt


def update(previous, delta, *, prior_facts, generate, prompt: str | None = None, **kwargs):
    parts = [text_part("Previous notes: " + compact(previous))]
    parts.append(text_part("Previously cited measurements: " + compact(prior_facts)))
    for entry in delta:
        visible = getattr(entry, "visible_parts", None)
        if visible is None:
            visible = getattr(entry, "visible", ())
        parts.extend(visible)
    return generate(role="note", prompt=prompt or PROMPT, parts=parts, **kwargs)
