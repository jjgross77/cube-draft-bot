"""Read an Arena deck-builder screenshot into a deck list with Claude vision.

Needs ``pip install anthropic`` and an API key (``ANTHROPIC_API_KEY``). Model and effort can be set
with ``REVIEW_VISION_MODEL`` / ``REVIEW_VISION_EFFORT``. The cube's card list goes in the prompt as a
spelling hint (cached between calls); names are matched to known cards afterwards anyway.
"""

from __future__ import annotations

import base64
import json
import os

MODEL = os.environ.get("REVIEW_VISION_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("REVIEW_VISION_EFFORT", "medium")

SYSTEM = """You read screenshots of the Magic: The Gathering Arena deck builder after a draft and list every card.

The Arena limited deck builder usually shows:
- the DECK: cards in columns grouped by mana value (stacked cards, only each card's title bar visible except the
  last one), or a list view with one row per card name and a count. A badge like "x2" or a number on a stack means
  copies. Basic lands appear as one stack or row with a count.
- the SIDEBOARD / card pool: the drafted cards not in the deck, usually a grid of full cards or a separate list.
Sometimes one screenshot shows only the deck or only the sideboard; return what is visible.

Rules:
- Use exact card names. If a name is partly hidden, use the closest name from the reference list when it clearly fits.
- Count copies carefully: in a stacked column count the title bars.
- Include basic lands with their counts. Do not invent cards you cannot see.
- If you are unsure about a card, still list it and add it to "uncertain".
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "deck": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "count": {"type": "integer"}}, "required": ["name", "count"],
            "additionalProperties": False}},
        "sideboard": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "count": {"type": "integer"}}, "required": ["name", "count"],
            "additionalProperties": False}},
        "uncertain": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
    "required": ["deck", "sideboard", "uncertain", "notes"],
    "additionalProperties": False,
}


def available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def read_screenshots(images: list[tuple[str, bytes]], card_names: list[str] | None = None) -> dict:
    """``images``: (media type, bytes) pairs -> {"main": {name: n}, "side": {...}, "uncertain", "notes", "usage"}."""
    import anthropic

    client = anthropic.Anthropic()
    system = [{"type": "text", "text": SYSTEM}]
    if card_names:
        system.append({"type": "text", "text": "Reference list of cards in this cube (spelling hint, not exhaustive):\n"
                       + "\n".join(sorted(card_names)), "cache_control": {"type": "ephemeral"}})
    content = []
    for i, (media, data) in enumerate(images):
        if len(images) > 1:
            content.append({"type": "text", "text": f"Screenshot {i + 1}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": media,
                                                    "data": base64.standard_b64encode(data).decode()}})
    content.append({"type": "text", "text": "List the deck and sideboard cards in these screenshots."})
    kwargs = dict(model=MODEL, max_tokens=16000, system=system, messages=[{"role": "user", "content": content}],
                  output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}})
    try:  # server-side fallback if the model declines; plain request where the beta isn't available
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    except anthropic.BadRequestError:
        resp = client.messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        raise RuntimeError("the model declined to read this image")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    data = json.loads(text)

    def to_dict(rows):
        out: dict[str, int] = {}
        for r in rows:
            name = r["name"].strip()
            if name:
                out[name] = out.get(name, 0) + max(1, int(r["count"]))
        return out

    u = resp.usage
    return {"main": to_dict(data["deck"]), "side": to_dict(data["sideboard"]), "uncertain": data["uncertain"],
            "notes": data["notes"], "model": resp.model,
            "usage": {"input": u.input_tokens, "output": u.output_tokens,
                      "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}}
