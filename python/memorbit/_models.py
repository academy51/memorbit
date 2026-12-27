from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Record:
    """One version of a memory. agent_id is None when all the user's agents share it.

    The id stays the same when the text changes, and version goes up by one.
    valid_from and valid_to say when this text was current. valid_to is None for
    the current version.

    This is a copy: changing its metadata does not change what is stored.
    """

    id: str
    text: str
    user_id: str
    agent_id: str | None
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any]
    embedding: list[float] | None = field(repr=False)
    version: int
    valid_from: datetime
    valid_to: datetime | None


@dataclass(frozen=True)
class SearchResult:
    record: Record
    score: float
