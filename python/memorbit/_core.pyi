from collections.abc import Callable, Iterable, Mapping
from os import PathLike
from typing import Any

from typing_extensions import Self

from ._custom import CustomStore
from ._models import Record, Revision, SearchResult

class Changes:
    """What an update changes. Pass it to Record.revise."""

def rank_records(
    records: Iterable[Record], query: str, embedding: list[float] | None, limit: int
) -> list[SearchResult]: ...
def revise(record: Record, changes: Changes) -> Revision: ...

class StorageError(Exception):
    """The database failed."""

class Store:
    """A built-in storage backend. To write your own, subclass CustomStore."""

    def close(self) -> None: ...

class InMemoryStore(Store):
    """Keeps memories in a map. They are gone when the process ends."""

    def __new__(cls) -> Self: ...

class SQLiteStore(Store):
    """Keeps memories in one SQLite file. Safe to share between threads.

    Creates the tables, or upgrades them if they are from an older version.
    """

    def __new__(cls, path: str | PathLike[str]) -> Self: ...

class PostgresStore(Store):
    """Keeps memories in Postgres, including hosted Postgres such as Supabase.

    Creates the tables, or upgrades them if they are from an older version. Pass
    create_table=False if the role may not do that; tables that need an upgrade
    are then an error. Pass ssl_root_cert, a PEM file, to check the server's
    certificate.
    """

    def __new__(
        cls,
        url: str,
        *,
        max_connections: int = 10,
        create_table: bool = True,
        ssl_root_cert: str | PathLike[str] | None = None,
    ) -> Self: ...

class MySQLStore(Store):
    """Keeps memories in MySQL 8.0.17 or newer, or in MariaDB.

    The url looks like mysql://user:password@host:3306/database. Ids can have up
    to 255 characters. Creates the tables, or upgrades them if they are from an
    older version. Pass create_table=False if the user may not do that; tables
    that need an upgrade are then an error. Pass ssl_root_cert, a PEM file, to
    check the server's certificate.
    """

    def __new__(
        cls,
        url: str,
        *,
        max_connections: int = 10,
        create_table: bool = True,
        ssl_root_cert: str | PathLike[str] | None = None,
    ) -> Self: ...

class RedisStore(Store):
    """Keeps memories in Redis or Valkey.

    The url looks like redis://:password@host:6379/0, or rediss:// to encrypt the
    connection and check the server. Pass ssl_root_cert, a PEM file, to trust
    your own certificate authority. Give each store on one server its own
    key_prefix.

    Redis works in memory. Whether memories survive a restart depends on the
    server's persistence settings.
    """

    def __new__(
        cls,
        url: str,
        *,
        max_connections: int = 10,
        key_prefix: str = "memorbit",
        ssl_root_cert: str | PathLike[str] | None = None,
    ) -> Self: ...

class MongoDBStore(Store):
    """Keeps memories in MongoDB, including MongoDB Atlas.

    The url looks like mongodb://user:password@host:27017/database, or
    mongodb+srv:// for Atlas. It must name the database. One memory with all its
    old versions can take up to 16 MB. Pass create_index=False if the index
    exists and the user may not create one.
    """

    def __new__(
        cls, url: str, *, max_connections: int = 10, create_index: bool = True
    ) -> Self: ...

class Memory:
    """Long-term memory for agents, scoped by user and, optionally, by agent.

    With no store, memories stay in this process. Pass an embedder, any
    function from text to a vector, to search by meaning as well as by keyword.
    Name its model with embedding_model, so that the store refuses another one.

    keep_sources keeps the original messages passed as source. It is off by
    default, because messages can hold more personal data than facts do.
    """

    def __new__(
        cls,
        store: Store | CustomStore | None = None,
        *,
        embedder: Callable[[str], Iterable[float]] | None = None,
        embedding_model: str | None = None,
        keep_sources: bool = False,
    ) -> Self: ...
    def add(
        self,
        text: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source: str | None = None,
        id: str | None = None,
    ) -> Record:
        """Store a memory. Without agent_id, all of the user's agents share it.

        source is the original message. It is dropped unless keep_sources is on.

        Leave out id to get a random one. Your own id must be a UUID that is new to
        the whole store, not only to this user, or this raises an error. The record
        holds it without hyphens.
        """

    def search(
        self, query: str, *, user_id: str, agent_id: str | None = None, limit: int = 5
    ) -> list[SearchResult]:
        """Return the memories that best match the query, highest score first."""

    def get(self, id: str, *, user_id: str, agent_id: str | None = None) -> Record | None: ...
    def recent(
        self, *, user_id: str, agent_id: str | None = None, limit: int | None = None
    ) -> list[Record]:
        """Return memories newest first."""

    def history(self, id: str, *, user_id: str, agent_id: str | None = None) -> list[Record]:
        """Return every version of a memory, newest first. The first is the current one."""

    def update(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        text: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source: str | None = None,
    ) -> Record | None:
        """Replace the text, the metadata, or both. Return None if not in scope.

        The id stays the same. New text keeps the old version in the history;
        replaced metadata is not kept.
        """

    def forget(self, id: str, *, user_id: str, agent_id: str | None = None) -> bool:
        """Permanently delete one memory and its history. Return whether it existed in scope."""

    def forget_agent(self, *, user_id: str, agent_id: str) -> int:
        """Permanently delete one agent's own memories of a user, keeping shared ones."""

    def forget_user(self, *, user_id: str) -> int:
        """Permanently delete everything about a user, across all agents."""

    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...
