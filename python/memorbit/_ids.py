"""Saves the same thing once, however often a framework hands it over."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from ._core import Memory

_IDS = uuid.UUID("0b7a3b0e-52a5-4f0e-8a55-0f6f0d8a4c11")  # Never change: saved ids depend on it.


def id_for(*parts: str | None) -> str:
    """Return the id that always belongs to these parts, which must name the user."""
    return uuid.uuid5(_IDS, json.dumps(parts)).hex


def add_once(
    memory: Memory,
    text: str,
    *,
    key: Sequence[str | None],
    user_id: str,
    agent_id: str | None,
    metadata: Mapping[str, Any] | None = None,
) -> bool:
    """Add a memory unless one with this key exists. Return whether it was added."""
    id = id_for(user_id, agent_id, *key)
    if memory.get(id, user_id=user_id, agent_id=agent_id):
        return False
    try:
        memory.add(text, id=id, user_id=user_id, agent_id=agent_id, metadata=metadata)
    except Exception:  # Which error depends on the store.
        # Someone else may have added it since the check.
        if not memory.get(id, user_id=user_id, agent_id=agent_id):
            raise
        return False
    return True
