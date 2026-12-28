"""Storage for CrewAI's memory. Needs `pip install memorbit[crewai]`."""

from __future__ import annotations

import asyncio
import math
import sys
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any

from crewai.memory.types import MemoryRecord, ScopeInfo

from ._core import Memory, Store
from ._custom import CustomStore
from ._ids import id_for, owner
from ._models import Access, Record

__all__ = ["MemorbitStorage"]

_KEY = "crewai"


class MemorbitStorage:
    """Lets CrewAI's memory keep its records in a memorbit store.

        storage = MemorbitStorage(SQLiteStore("memory.db"), user_id="sam")
        crew = Crew(..., memory=crewai.Memory(storage=storage, embedder=...))

    CrewAI decides what to remember and makes the embeddings. It has no notion of
    a user, so each MemorbitStorage belongs to one: make one for each user. For a
    crew that serves nobody in particular, use a name of your own, such as the
    crew's. CrewAI's scopes, such as /research/prices, work within that.

    A store holds the embeddings of one model, so do not share it with a Memory
    that uses another. Close the store yourself when you are done.

    access is asked before every call, as in memorbit.Memory. A Memory that you made with
    a check doesn't count here, because this one gets the store. With access you can also
    pass space, to use the memories of a team instead of the user's own. CrewAI saves on
    its own there, so everyone who may read the space sees what it picks out.
    """

    def __init__(
        self,
        store: Store | CustomStore,
        *,
        user_id: str,
        agent_id: str | None = None,
        embedding_model: str | None = None,
        access: Callable[[Access], bool] | None = None,
        space: str | None = None,
    ) -> None:
        # CrewAI passes finished embeddings, while Memory asks a function for them.
        # So the function returns the one that _with_embedding has set aside.
        self._current = threading.local()
        self._embedded = Memory(
            store,
            embedder=lambda _: self._current.embedding,
            embedding_model=embedding_model,
            access=access,
        )
        self._plain = Memory(store, access=access)
        self._scope: dict[str, Any] = {"user_id": user_id, "agent_id": agent_id, "space": space}
        self._owner = owner(user_id, space)

    def __deepcopy__(self, memo: dict[int, Any]) -> MemorbitStorage:
        return self  # CrewAI copies crews, and the copies share the database.

    def save(self, records: list[MemoryRecord]) -> None:
        for record in records:
            self._with_embedding(record.embedding).add(
                record.content, id=self._id(record.id), metadata=_metadata(record), **self._scope
            )

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        # The dash has no words in it, so only the embedding counts. The filters
        # apply afterwards, so ask for every match.
        found = self._with_embedding(query_embedding).search("-", limit=sys.maxsize, **self._scope)
        matches: list[tuple[MemoryRecord, float]] = []
        for result in found:
            if len(matches) >= limit:
                break
            if _KEY not in result.record.metadata:
                continue
            record = _to_crewai(result.record)
            if _fits(record, scope_prefix, categories, metadata_filter):
                score = _cosine(query_embedding, record.embedding or [])
                if score < min_score:
                    break
                matches.append((record, score))
        return matches

    def delete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        """Delete the records that meet every condition given."""
        if record_ids is None:
            records = list(self._records(scope_prefix))
        else:
            records = [r for id in record_ids if (r := self.get_record(id))]
        doomed = [
            record.id
            for record in records
            if _fits(record, scope_prefix, categories, metadata_filter)
            and (older_than is None or record.created_at < older_than)
        ]
        return sum(self._plain.forget(self._id(id), **self._scope) for id in doomed)

    def update(self, record: MemoryRecord) -> None:
        # memorbit keeps the old text as history if the text changed.
        updated = self._with_embedding(record.embedding).update(
            self._id(record.id), text=record.content, metadata=_metadata(record), **self._scope
        )
        if not updated:
            self.save([record])

    def get_record(self, record_id: str) -> MemoryRecord | None:
        record = self._plain.get(self._id(record_id), **self._scope)
        return _to_crewai(record) if record and _KEY in record.metadata else None

    def list_records(
        self, scope_prefix: str | None = None, limit: int = 200, offset: int = 0
    ) -> list[MemoryRecord]:
        records = sorted(self._records(scope_prefix), key=lambda r: r.created_at, reverse=True)
        return records[offset : offset + limit]

    def get_scope_info(self, scope: str) -> ScopeInfo:
        records = list(self._records(scope))
        times = [record.created_at for record in records]
        return ScopeInfo(
            path=_path(scope) or "/",
            record_count=len(records),
            categories=sorted({c for record in records for c in record.categories}),
            oldest_record=min(times, default=None),
            newest_record=max(times, default=None),
            child_scopes=_children(records, scope),
        )

    def list_scopes(self, parent: str = "/") -> list[str]:
        return _children(self._records(parent), parent)

    def list_categories(self, scope_prefix: str | None = None) -> dict[str, int]:
        return dict(Counter(c for r in self._records(scope_prefix) for c in r.categories))

    def count(self, scope_prefix: str | None = None) -> int:
        return sum(1 for _ in self._records(scope_prefix))

    def reset(self, scope_prefix: str | None = None) -> None:
        self.delete(scope_prefix)

    async def asave(self, records: list[MemoryRecord]) -> None:
        await asyncio.to_thread(self.save, records)

    async def asearch(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        return await asyncio.to_thread(
            self.search,
            query_embedding,
            scope_prefix,
            categories,
            metadata_filter,
            limit,
            min_score,
        )

    async def adelete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self.delete, scope_prefix, categories, record_ids, older_than, metadata_filter
        )

    def _with_embedding(self, embedding: Sequence[float] | None) -> Memory:
        """Return a Memory that uses this embedding for the next call on this thread."""
        if not embedding:
            return self._plain
        self._current.embedding = embedding
        return self._embedded

    def _records(self, scope_prefix: str | None) -> Iterator[MemoryRecord]:
        for record in self._plain.recent(**self._scope):
            if _KEY in record.metadata:
                converted = _to_crewai(record)
                if _fits(converted, scope_prefix):
                    yield converted

    def _id(self, id: str) -> str:
        try:
            return uuid.UUID(id).hex
        except ValueError:
            return id_for(self._owner, self._scope["agent_id"], _KEY, id)


def _metadata(record: MemoryRecord) -> dict[str, Any]:
    # The content and the embedding have places of their own in memorbit.
    return {_KEY: record.model_dump(mode="json", exclude={"content", "embedding"})}


def _to_crewai(record: Record) -> MemoryRecord:
    return MemoryRecord(**record.metadata[_KEY], content=record.text, embedding=record.embedding)


def _path(scope: str | None) -> str:
    """Write a scope as /a/b, and the root as an empty text."""
    scope = (scope or "").strip("/")
    return f"/{scope}" if scope else ""


def _fits(
    record: MemoryRecord,
    scope_prefix: str | None = None,
    categories: Sequence[str] | None = None,
    metadata_filter: Mapping[str, Any] | None = None,
) -> bool:
    prefix, scope = _path(scope_prefix), _path(record.scope)
    return (
        (scope == prefix or scope.startswith(f"{prefix}/") or not prefix)
        and (not categories or any(c in record.categories for c in categories))
        and all(record.metadata.get(k) == v for k, v in (metadata_filter or {}).items())
    )


def _children(records: Iterator[MemoryRecord] | list[MemoryRecord], parent: str) -> list[str]:
    start = f"{_path(parent)}/"
    paths = (_path(record.scope) for record in records)
    return sorted({start + p[len(start) :].split("/")[0] for p in paths if p.startswith(start)})


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    size = math.hypot(*a) * math.hypot(*b)
    return max(0.0, sum(map(float.__mul__, map(float, a), map(float, b))) / size) if size else 0.0
