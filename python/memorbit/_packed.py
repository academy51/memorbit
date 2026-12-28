"""Search for databases that can't rank by themselves and bill for every read."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from ._core import (
    WORD_RULES,
    pack_entry,
    rank_shortlist,
    shortlist,
    shortlist_size,
)
from ._models import Scope, SearchResult
from ._versioned import Current, VersionedStore, is_expired, utc_now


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
    def _save_entry(self, current: Current) -> None:
        """Save the entry of a record, unless the record has changed."""

    def search(
        self, scope: Scope, query: str, embedding: list[float] | None, limit: int
    ) -> list[SearchResult]:
        size = shortlist_size(limit, embedding)
        if size is None:
            return super().search(scope, query, embedding, limit)
        entries = dict(self._entries(scope))
        old = [id for id, entry in entries.items() if entry[0] != WORD_RULES]
        if old:
            found = self._read_many(old, scope)
            self._index(found)
            # Anything missing from what was read is gone by now.
            entries = {id: entry for id, entry in entries.items() if entry[0] == WORD_RULES}
            entries.update((one.record.id, pack_entry(one.record)) for one in found)
        ids = list(entries)
        best = shortlist(list(entries.values()), scope.user_id, query, embedding, size)
        keyword = {ids[place]: score for place, score in best}
        now = utc_now()
        records = [one.record for one in self._read_many(list(keyword), scope)]
        return rank_shortlist(
            [(record, keyword[record.id]) for record in records if not is_expired(record, now)],
            embedding,
            limit,
        )

    def _index(self, records: Iterable[Current]) -> None:
        with ThreadPoolExecutor(8) as pool:
            for _ in pool.map(self._save_entry, records):
                pass  # Raises what went wrong, if anything did.
