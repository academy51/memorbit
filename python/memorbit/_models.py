from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._core import Changes


@dataclass(frozen=True)
class Record:
    """One version of a memory. agent_id is None when all the user's agents share it.

    The id stays the same when the text changes, and version goes up by one.
    valid_from and valid_to say when this text was current. valid_to is None for
    the current version. source is the original message, if it was kept.

    This is a copy: changing its metadata does not change what is stored.
    """

    id: str
    text: str
    source: str | None = field(repr=False)
    user_id: str
    agent_id: str | None
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any]
    embedding: list[float] | None = field(repr=False)
    version: int
    valid_from: datetime
    valid_to: datetime | None

    def revise(self, changes: Changes) -> Revision:
        """Work out what an update should store. For use in a CustomStore."""
        from ._core import revise

        return revise(self, changes)


@dataclass(frozen=True)
class SearchResult:
    record: Record
    score: float


@dataclass(frozen=True)
class Scope:
    """Whose memories an operation may touch.

    With an agent_id, that is the agent's own memories and the user's shared
    ones. Without it, only the shared ones.
    """

    user_id: str
    agent_id: str | None


@dataclass(frozen=True)
class Revision:
    """The new current record, and the version to keep if the text changed."""

    current: Record
    replaced: Record | None


@dataclass(frozen=True)
class EmbeddingModel:
    """What made the embeddings in a store."""

    name: str | None
    dimensions: int
