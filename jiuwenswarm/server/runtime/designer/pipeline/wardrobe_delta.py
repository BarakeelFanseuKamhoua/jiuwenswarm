# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Per-shot wardrobe changes, taken from the storyboard the Director already writes.

A character sheet is one look, but the story can dress someone differently in a
later setting. The Director states that per shot in ``cast_states[id].wardrobe``
("change clothing only when this shot's story changes them"). Comparing that
clause with the character sheet's own wardrobe yields the shot's real delta —
and, because the comparison is against the sheet, a shot that merely repeats the
sheet produces no delta and the plate stays the authority.

Nothing here re-derives wardrobe from prose: the Director supplies the clause,
this module only decides whether it differs from the plate and trims it.
"""

from __future__ import annotations

from typing import Any

MAX_LOOKS_PER_SHOT = 12
MAX_LOOK_CHARS = 240


def _norm(text: str) -> str:
    return " ".join(str(text or "").casefold().split())


def _sheet_wardrobe(character: dict[str, Any]) -> str:
    """The wardrobe the character's identity plate is drawn from."""
    attrs = character.get("identity_attrs") if isinstance(character.get("identity_attrs"), dict) else {}
    for key in ("wardrobe", "outfit", "dress_color"):
        value = " ".join(str(attrs.get(key) or "").split())
        if value:
            return value
    for key in ("costume_clause", "costume_lock", "description"):
        value = " ".join(str(character.get(key) or "").split())
        if value:
            return value
    return ""


def _same_look(shot_clause: str, sheet_clause: str) -> bool:
    left = _norm(shot_clause)
    right = _norm(sheet_clause)
    if not left or not right:
        return False
    return left in right or right in left


def wardrobe_delta_from_shot(
    shot: dict[str, Any] | None,
    characters: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """character id -> garment clause for the people dressed differently here.

    An empty mapping means "the character sheets are correct for this shot",
    which keeps the plate authoritative.
    """
    if not isinstance(shot, dict):
        return {}
    states = shot.get("cast_states") if isinstance(shot.get("cast_states"), dict) else {}
    if not states:
        return {}
    by_id = {
        str(ch.get("id")): ch
        for ch in (characters or [])
        if isinstance(ch, dict) and str(ch.get("id") or "").strip()
    }
    looks: dict[str, str] = {}
    for cid, state in states.items():
        key = str(cid or "").strip()
        if not key or not isinstance(state, dict):
            continue
        clause = " ".join(str(state.get("wardrobe") or "").split())
        if not clause:
            continue
        sheet = _sheet_wardrobe(by_id.get(key) or {})
        if sheet and _same_look(clause, sheet):
            continue
        looks[key] = clause[:MAX_LOOK_CHARS]
        if len(looks) >= MAX_LOOKS_PER_SHOT:
            break
    return looks
