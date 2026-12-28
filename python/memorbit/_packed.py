"""Search for databases that can't rank by themselves and bill for every read."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from ._core import (
    WORD_RULES,
    pack_entry,
    rank_shortlist,
    shortlist,
    shortlist_size,
)
from ._models import Scope, SearchResult
from ._versioned import (
    Current,
    VersionedStore,
    from_micros,
    is_expired,
    read_replaced,
    read_version,
    to_micros,
    utc_now,
)


class PackedSearchStore(VersionedStore):
    """Searches small entries, and reads only the memories that they point to.

    A subclass saves the entry of each memory, made by pack_entry, in one step with
    the memory. It has to change whenever the text, the embedding or the end does.
    """

    @abstractmethod
    def _entries(self, scope: Scope) -> list[tuple[str, bytes]]:
        """Read the id and entry of every memory in scope that has not expired."""

    @abstractmethod
    def _read_many(self, ids: list[str], scope: Scope) -> list[Current]:
        """Read those of the records that are still in scope, in any order."""

    @abstractmethod
    def _replaced_at(self, user_id: str, micros: int) -> Iterable[tuple[str, dict[str, Any]]]:
        """Read the id and fields of the versions that were current at a past time and
        have been replaced since, for all of the user's agents."""

    @abstractmethod
    def _save_entry(self, current: Current) -> None:
        """Save the entry of a record, unless the record has changed."""

    def search(
        self, scope: Scope, query: str, embedding: list[float] | None, limit: int
    ) -> list[SearchResult]:
        size = shortlist_size(limit, embedding)
        if size is None:
            return super().search(scope, query, embedding, limit)
        entries = self._entries_by_id(scope)
        best = _best(entries, scope, query, embedding, size)
        now = utc_now()
        found = [one.record for one in self._read_many(list(best), scope)]
        return rank_shortlist(
            [(record, best[record.id]) for record in found if not is_expired(record, now)],
            embedding,
            limit,
        )

    def search_as_of(
        self,
        scope: Scope,
        query: str,
        embedding: list[float] | None,
        limit: int,
        as_of: datetime,
    ) -> list[SearchResult]:
        size = shortlist_size(limit, embedding)
        if size is None:
            return super().search_as_of(scope, query, embedding, limit, as_of)
        time = to_micros(as_of)
        entries = self._entries_by_id(scope)
        entries = {id: entry for id, entry in entries.items() if _entry_time(entry) <= time}
        # Where the text has changed since, the one from then takes its place. Reading
        # these after the entries keeps a memory that changes in between.
        replaced = {id: old for id, old in self._replaced_at(scope.user_id, time) if id in entries}
        for id, old in replaced.items():
            created_at = from_micros(_entry_time(entries[id]))
            record = read_version(
                old, id=id, user_id=scope.user_id, agent_id=None, created_at=created_at
            )
            entries[id] = pack_entry(record)
        best = _best(entries, scope, query, embedding, size)
        now = utc_now()
        found = []
        for record in (one.record for one in self._read_many(list(best), scope)):
            if is_expired(record, now):
                continue
            versions = [record]
            if record.id in replaced:
                versions = [read_replaced(replaced[record.id], record)]
            elif record.valid_from > as_of:  # It has changed just now.
                versions = self.history(record.id, scope)
            then = [version for version in versions if version.valid_from <= as_of]
            found += [(version, best[version.id]) for version in then[:1]]
        return rank_shortlist(found, embedding, limit)

    def _entries_by_id(self, scope: Scope) -> dict[str, bytes]:
        entries = dict(self._entries(scope))
        old = [id for id, entry in entries.items() if entry[0] != WORD_RULES]
        if old:
            found = self._read_many(old, scope)
            self._index(found)
            # Anything missing from what was read is gone by now.
            entries = {id: entry for id, entry in entries.items() if entry[0] == WORD_RULES}
            entries.update((one.record.id, pack_entry(one.record)) for one in found)
        return entries

    def _index(self, records: Iterable[Current]) -> None:
        with ThreadPoolExecutor(8) as pool:
            for _ in pool.map(self._save_entry, records):
                pass  # Raises what went wrong, if anything did.


def _best(
    entries: dict[str, bytes], scope: Scope, query: str, embedding: list[float] | None, size: int
) -> dict[str, float]:
    """Pick the memories to read. Return how well the words of each match, by id."""
    ids = list(entries)
    best = shortlist(list(entries.values()), scope.user_id, query, embedding, size)
    return {ids[place]: score for place, score in best}


def _entry_time(entry: bytes) -> int:
    """When the memory of an entry was created, as pack_entry has written it."""
    return int.from_bytes(entry[1:9], "little", signed=True)
