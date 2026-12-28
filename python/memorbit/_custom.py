from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import datetime

from ._core import Changes, rank_records
from ._models import EmbeddingModel, Record, Scope, SearchResult


class CustomStore(ABC):
    """Subclass this to keep memories in a database that memorbit does not support.

    Every method that takes a scope must enforce it inside the database query:
    the user_id must match, and the agent_id must be null or match. A record
    outside the scope is treated like one that does not exist. Only history and
    search_as_of return replaced versions; everything else sees current ones.

    A record whose expires_at has passed is also treated like one that does not
    exist, except by history and the methods that delete.

    Memory may call these methods from any thread.
    """

    @abstractmethod
    def insert(self, record: Record) -> None:
        """Save a new record. Raise an error if the id is taken, whoever owns it."""

    @abstractmethod
    def get(self, id: str, scope: Scope) -> Record | None: ...

    @abstractmethod
    def recent(self, scope: Scope, limit: int | None) -> list[Record]:
        """Return the records in scope, newest created_at first."""

    @abstractmethod
    def history(self, id: str, scope: Scope) -> list[Record]:
        """Return every version of one record, newest first, or an empty list."""

    @abstractmethod
    def update(self, id: str, scope: Scope, changes: Changes) -> Record | None:
        """Change one record and return it, or None if it is not in scope.

        In one transaction: read and lock the current record, call
        record.revise(changes), save revision.current in its place, and add
        revision.replaced to the history if it is not None.
        """

    @abstractmethod
    def delete(self, id: str, scope: Scope) -> bool:
        """Delete a record with all its versions. Return whether it was in scope."""

    @abstractmethod
    def delete_all(self, user_id: str, agent_id: str | None) -> int:
        """Delete all of a user's records, or only those owned by one agent.

        Delete their versions too. Return the number of records, not versions.
        """

    @abstractmethod
    def delete_expired(self, now: datetime) -> int:
        """Delete every record, of any user, whose expires_at is now or earlier.

        Delete their versions too. Return the number of records, not versions.
        """

    def unembedded(self) -> Iterable[Record]:
        """Return the records of all users that have no embedding and have not expired.

        Only Memory.embed_missing needs this, so you can leave it out.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unembedded method")

    @abstractmethod
    def register_embedding(self, model: EmbeddingModel) -> EmbeddingModel:
        """Save the embedding model if there is none yet, and return the saved one."""

    def search(
        self, scope: Scope, query: str, embedding: list[float] | None, limit: int
    ) -> list[SearchResult]:
        """Return the best matches, highest score first.

        This default reads the whole scope and ranks it as the built-in stores
        do. Override it to use an index in your database.
        """
        return rank_records(self.recent(scope, None), query, embedding, limit)

    def search_as_of(
        self,
        scope: Scope,
        query: str,
        embedding: list[float] | None,
        limit: int,
        as_of: datetime,
    ) -> list[SearchResult]:
        """Like search, but among the versions that were current at a time in the past.

        A record that was added later is not found. Neither is one that has been
        deleted or has expired since.

        This default reads the whole scope, and the history of each record that has
        changed since.
        """
        found = []
        for record in self.recent(scope, None):
            if record.valid_from <= as_of:
                found.append(record)
            elif record.created_at <= as_of:
                versions = self.history(record.id, scope)
                found += [old for old in versions if old.valid_from <= as_of][:1]
        return rank_records(found, query, embedding, limit)

    def close(self) -> None:
        """Release connections. Memory.close() calls this once."""
