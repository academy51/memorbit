from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from os import PathLike
from pathlib import Path
from types import EllipsisType
from typing import Any, Literal

from typing_extensions import Self

from ._custom import CustomStore
from ._models import Access, Learned, Merged, Record, Revision, SearchResult

class Changes:
    """What an update changes. Pass it to Record.revise."""

def rank_records(
    records: Iterable[Record], query: str, embedding: list[float] | None, limit: int
) -> list[SearchResult]: ...
def count_words(text: str) -> tuple[dict[str, int], int]:
    """The words that a search finds a text by, how often each occurs, and the total."""

def query_words(query: str) -> list[str]:
    """The words of a query to look for among those of count_words."""

WORD_RULES: int
"""Rises when count_words changes, so that a store knows which words are outdated."""

def revise(record: Record, changes: Changes) -> Revision: ...
def download_model() -> Path:
    """Download the local embedding model, 57 MB, unless it is already there.

    Returns its folder. Memory(embedder="local") does this when it first needs the
    model. Call it yourself to do that ahead of time, for example while building a
    container image.

    The folder is in the user's cache folder. To choose another, set the environment
    variable MEMORBIT_MODELS. A copy of the folder works on any computer.
    """

# The search index of _packed.py. core/src/stores/packed.rs explains it.
def pack_entry(record: Record) -> bytes: ...
def shortlist_size(limit: int, embedding: list[float] | None) -> int | None: ...
def shortlist(
    entries: list[bytes], user_id: str, query: str, embedding: list[float] | None, size: int
) -> list[tuple[int, float]]: ...
def rank_shortlist(
    found: list[tuple[Record, float]], embedding: list[float] | None, limit: int
) -> list[SearchResult]: ...

class AccessDenied(Exception):
    """The access check said no, or it failed. Then __cause__ is what it raised.

    Nothing was read or changed.
    """

class ModelError(Exception):
    """The language model's answer cannot be used, or the local embedding model cannot
    be downloaded. Nothing was saved."""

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
    old versions can take up to 16 MB. Pass create_index=False if the
    indexes exist and the user may not create them.
    """

    def __new__(cls, url: str, *, max_connections: int = 10, create_index: bool = True) -> Self: ...

class Memory:
    """Long-term memory for agents, scoped by user and, optionally, by agent.

    With no store, memories stay in this process.

    Pass embedder="local" to search by meaning as well as by keyword. It uses a small
    model that runs in this process and knows 40 languages. It is downloaded when it is
    first needed, once per computer (57 MB), and your texts stay on this computer.
    To use another model, pass any function from text to a vector instead, and name
    the model with embedding_model, so that the store refuses another one. If the
    store already holds memories, call embed_missing once.

    model is any function that sends a prompt to a language model and returns its
    answer as text. Only learn uses it, and merge_duplicates if you ask it to.

    keep_sources keeps the original messages passed as source. It is off by
    default, because messages can hold more personal data than facts do.

    keep_expired is how long expired memories stay in the database, hidden. The
    first call and then one call an hour also delete, for every user, what expired
    longer ago than that. If that fails, the call itself still succeeds. None keeps
    them until you call forget_expired.

    access is asked before every call for a user, also about their own memories. It is
    a function that gets an Access and returns True to allow it. memorbit.access has
    ready-made ones for OpenFGA, Cerbos, Casbin and Open Policy Agent. If it returns
    False or raises, the call raises AccessDenied. forget_expired and embed_missing are
    for no one user, so they don't ask.

    With access, users can share memories: pass space, such as the name of a team, to
    use that space's memories instead of the user's own. user_id is then who asks.
    """

    def __new__(
        cls,
        store: Store | CustomStore | None = None,
        *,
        embedder: Callable[[str], Iterable[float]] | Literal["local"] | None = None,
        embedding_model: str | None = None,
        model: Callable[[str], str] | None = None,
        keep_sources: bool = False,
        keep_expired: timedelta | None = ...,
        access: Callable[[Access], bool] | None = None,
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
        expires_at: datetime | None = None,
        space: str | None = None,
    ) -> Record:
        """Store a memory. Without agent_id, all of the user's agents share it.

        source is the original message. It is dropped unless keep_sources is on.

        Leave out id to get a random one. Your own id must be a UUID that is new to
        the whole store, not only to this user, or this raises an error. The record
        holds it without hyphens.

        From expires_at on, the memory is no longer found, and it is deleted soon
        after, as keep_expired says. Give a time with a time zone.
        """

    def learn(
        self,
        messages: str | Iterable[Mapping[str, Any]],
        *,
        user_id: str,
        agent_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        instructions: str | None = None,
        space: str | None = None,
    ) -> Learned:
        """Pick out what the user said about themselves and save what is new.

        messages is a string from the user, or messages with a role and content, as
        chat APIs have them. Only those with the role "user" count as said by the
        user. The others help the model understand them.

        The model is asked for facts, a second time if it finds none, and then to
        compare them with what is saved. A fact is saved only if the user's own words back it. One that is
        known is skipped. One that makes a memory out of date updates that memory,
        and the old text stays in its history. Nothing is deleted.

        With an agent_id, new facts belong to that agent, and memories shared by all
        the user's agents are read but not changed. metadata is for new memories.
        A fact that is only true for a time, such as a trip, gets an expires_at.
        instructions are added to the prompt, such as "Only save food preferences".

        If this raises before storage is reached, nothing was saved. It is safe to
        call it again, because facts that were saved are then known.
        """

    def merge_duplicates(
        self,
        *,
        user_id: str,
        agent_id: str | None = None,
        use_model: bool = False,
        space: str | None = None,
    ) -> list[Merged]:
        """Turn memories that say the same thing into one, and return what was done.

        It compares texts, ignoring case, spacing and a final full stop. With
        use_model it also asks the model which memories mean the same in other
        words. Their texts stay in the history of the memory that is kept.

        A memory stays if it has a history of its own, or metadata that the kept one
        lacks, or if it would last longer. With an agent_id, only that agent's own
        memories are merged.
        """

    def search(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        limit: int = 5,
        as_of: datetime | None = None,
        space: str | None = None,
    ) -> list[SearchResult]:
        """Return the memories that best match the query, highest score first.

        With as_of, a time in the past with a time zone, this searches what was known
        then: each memory with the text it had, and none that was added later. A text
        that has been replaced since comes with its valid_to. Memories that were
        forgotten or have expired since are not found.
        """

    def get(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> Record | None: ...
    def recent(
        self,
        *,
        user_id: str,
        agent_id: str | None = None,
        limit: int | None = None,
        space: str | None = None,
    ) -> list[Record]:
        """Return memories newest first."""

    def history(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> list[Record]:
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
        expires_at: datetime | EllipsisType | None = ...,
        space: str | None = None,
    ) -> Record | None:
        """Change what you pass and keep the rest. Return None if not in scope.

        The id stays the same. New text keeps the old version in the history;
        replaced metadata is not kept. Pass expires_at=None to make a memory last.
        """

    def forget(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> bool:
        """Permanently delete one memory and its history. Return whether it existed in scope."""

    def forget_agent(
        self,
        *,
        user_id: str,
        agent_id: str,
        space: str | None = None,
    ) -> int:
        """Permanently delete one agent's own memories of a user, keeping shared ones."""

    def forget_user(self, *, user_id: str) -> int:
        """Permanently delete all of a user's own memories, across all agents.

        What they added to spaces stays.
        """

    def forget_space(self, *, space: str, user_id: str) -> int:
        """Permanently delete everything in a space, across all agents.

        user_id is who asks for it.
        """

    def forget_expired(self) -> int:
        """Permanently delete all memories that have expired, of every user, now.

        Other calls do this too, once an hour, unless keep_expired says otherwise.
        Until then history, forget and forget_user still reach them.
        """

    def embed_missing(self) -> int:
        """Embed the memories of all users that were saved without an embedder.

        Returns how many there were. Call it once after you add an embedder to a store
        that is already in use, so that searches find those memories by meaning too.
        Other calls can go on meanwhile. If it stops halfway, call it again: it goes on
        with what is left. Old versions in the history stay as they are.
        """

    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...
