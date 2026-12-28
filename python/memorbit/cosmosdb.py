"""Keep memories in Azure Cosmos DB. Needs `pip install "memorbit[cosmosdb]"`."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Iterator
from datetime import datetime
from hashlib import sha256
from typing import Any

from azure.cosmos import CosmosClient, PartitionKey
from azure.cosmos.exceptions import (
    CosmosBatchOperationError,
    CosmosHttpResponseError,
    CosmosResourceExistsError,
    CosmosResourceNotFoundError,
)

from ._core import pack_entry
from ._models import EmbeddingModel, Record, Revision, Scope
from ._packed import PackedSearchStore
from ._versioned import (
    Current,
    from_micros,
    newest_first,
    read_replaced,
    read_version,
    to_micros,
    utc_now,
    version_fields,
)

__all__ = ["CosmosDBStore"]

# Each user is one partition, because a batch, which is all or nothing, can't
# reach across partitions. Items by partition and id:
#   user:<user_id>  <id>            a current memory
#   user:<user_id>  <id>.<version>  one of its replaced versions
#   user:<user_id>  <id>.entry      what a search needs to know about a memory
#   id:<id>         id              stops a second user taking the id
#   embedding       embedding       the embedding model
#   index           index           every memory in the container has an entry
#
# _packed.py explains the entries.

_EMBEDDING = "embedding"
_INDEX = "index"
_BATCH = 100
_TAKEN = 409
_GONE_OR_CHANGED = {404, 409, 412}
_Step = tuple[str, tuple[Any, ...]]
_REFUSED = {400, 413}  # Certainly not saved, for example because it is too big.
# Index only what the queries use. Indexing long texts would cost extra.
_INDEXING = {
    "indexingMode": "consistent",
    "includedPaths": [
        {"path": f"/{name}/?"} for name in ("kind", "agent_id", "created_at", "expires_at", "of")
    ],
    "excludedPaths": [{"path": "/*"}],
}


class CosmosDBStore(PackedSearchStore):
    """Keeps memories in one Azure Cosmos DB container, with the NoSQL API.

    Pass a client that you have set up with your address and sign-in. Closing it
    is up to you.

    The database and container are created if needed, with the account's default
    throughput. Pass create_container=False if they exist and the identity may
    not create them.
    """

    def __init__(
        self,
        client: CosmosClient,
        *,
        database: str = "memorbit",
        container: str = "memorbit",
        create_container: bool = True,
    ) -> None:
        # "If not exists" still fails when another process creates it just then.
        if create_container:
            try:
                client.create_database_if_not_exists(database)
            except CosmosResourceExistsError:
                pass
        place = client.get_database_client(database)
        if create_container:
            try:
                place.create_container_if_not_exists(
                    container, PartitionKey("/partition"), indexing_policy=_INDEXING
                )
            except CosmosResourceExistsError:
                pass
        self._container = place.get_container_client(container)
        if self._get(_INDEX, _INDEX) is None:
            self._index_everything()

    def _index_everything(self) -> None:
        """Add the entries that a memorbit from before there were any has not saved."""
        found = self._container.query_items(
            "SELECT * FROM c WHERE c.kind = 'memory'", enable_cross_partition_query=True
        )
        for page in found.by_page():
            self._index(_to_current(item) for item in list(page))
        self._container.upsert_item({"partition": _INDEX, "id": _INDEX})

    def insert(self, record: Record) -> None:
        # The claim can't be saved in one step with the memory. If only the claim
        # was saved, the same user can try again.
        owner = sha256(record.user_id.encode()).hexdigest()
        claim = {"partition": f"id:{record.id}", "id": "id", "owner": owner}
        try:
            self._container.create_item(claim)
        except CosmosResourceExistsError:
            taken = self._get("id", claim["partition"])
            if taken is None or taken["owner"] != owner:
                raise ValueError("a memory with this id already exists") from None
        try:
            self._container.execute_item_batch(
                [("create", (_to_item(record),)), ("upsert", (_to_entry(record),))],
                _partition(record.user_id),
            )
        except (CosmosHttpResponseError, CosmosBatchOperationError) as error:
            if error.status_code == _TAKEN:
                raise ValueError("a memory with this id already exists") from None
            if error.status_code in _REFUSED:
                self._delete("id", claim["partition"])
            raise

    def recent(self, scope: Scope, limit: int | None) -> list[Record]:
        items = self._query(
            scope.user_id,
            "SELECT * FROM c WHERE c.kind = 'memory'"
            " AND (IS_NULL(c.agent_id) OR c.agent_id = @agent)"
            " AND (IS_NULL(c.expires_at) OR c.expires_at > @now)"
            " ORDER BY c.created_at DESC" + (" OFFSET 0 LIMIT @limit" if limit else ""),
            agent=scope.agent_id,
            now=to_micros(utc_now()),
            limit=min(limit or 0, 2**31 - 1),
        )
        return newest_first([_to_record(item) for item in items])

    def delete_all(self, user_id: str, agent_id: str | None) -> int:
        items = self._query(
            user_id,
            "SELECT c.id, c.agent_id FROM c WHERE c.kind = 'memory'"
            + ("" if agent_id is None else " AND c.agent_id = @agent"),
            agent=agent_id,
        )
        return sum(self.delete(item["id"], Scope(user_id, item["agent_id"])) for item in items)

    def delete_expired(self, now: datetime) -> int:
        items = self._container.query_items(
            "SELECT c.id, c.user_id, c.agent_id FROM c"
            " WHERE c.kind = 'memory' AND c.expires_at <= @now",
            parameters=[{"name": "@now", "value": to_micros(now)}],
            enable_cross_partition_query=True,
        )
        return sum(
            self._delete_if_expired(item["id"], Scope(item["user_id"], item["agent_id"]), now)
            for item in list(items)
        )

    def unembedded(self) -> Iterator[Record]:
        items = self._container.query_items(
            "SELECT * FROM c WHERE c.kind = 'memory' AND IS_NULL(c.embedding)"
            " AND (IS_NULL(c.expires_at) OR c.expires_at > @now)",
            parameters=[{"name": "@now", "value": to_micros(utc_now())}],
            enable_cross_partition_query=True,
        )
        return map(_to_record, items)

    def register_embedding(self, model: EmbeddingModel) -> EmbeddingModel:
        ours = {"partition": _EMBEDDING, "id": _EMBEDDING, "name": model.name}
        try:
            self._container.create_item({**ours, "dimensions": model.dimensions})
        except CosmosResourceExistsError:
            pass
        saved = self._container.read_item(_EMBEDDING, _EMBEDDING)
        return EmbeddingModel(saved["name"], saved["dimensions"])

    def _read(self, id: str, scope: Scope) -> Current | None:
        item = self._get(id, _partition(scope.user_id))
        if item is None or item["agent_id"] not in (None, scope.agent_id):
            return None
        return _to_current(item)

    def _entries(self, scope: Scope) -> list[tuple[str, bytes]]:
        items = self._query(
            scope.user_id,
            "SELECT c.id, c.entry FROM c WHERE c.kind = 'entry'"
            " AND (IS_NULL(c.agent_id) OR c.agent_id = @agent)"
            " AND (IS_NULL(c.expires_at) OR c.expires_at > @now)",
            agent=scope.agent_id,
            now=to_micros(utc_now()),
        )
        return [(item["id"][:32], b64decode(item["entry"])) for item in items]

    def _read_many(self, ids: list[str], scope: Scope) -> list[Current]:
        found = []
        for start in range(0, len(ids), _BATCH):
            values = {f"id{i}": id for i, id in enumerate(ids[start : start + _BATCH])}
            names = ", ".join(f"@{name}" for name in values)
            found += self._query(
                scope.user_id,
                f"SELECT * FROM c WHERE c.id IN ({names})"
                " AND (IS_NULL(c.agent_id) OR c.agent_id = @agent)",
                agent=scope.agent_id,
                **values,
            )
        return [_to_current(item) for item in found]

    def _replaced_at(self, user_id: str, micros: int) -> list[tuple[str, dict[str, Any]]]:
        items = self._query(
            user_id,
            "SELECT * FROM c WHERE c.kind = 'history'"
            " AND c.valid_from <= @time AND c.valid_to > @time",
            time=micros,
        )
        return [(item["of"], item) for item in items]

    def _save_entry(self, current: Current) -> None:
        # A batch can't only check a memory, so it saves the same one again.
        record = current.record
        self._change(current, ("replace", (record.id, _to_item(record))), _put_entry(record))

    def _replaced(self, current: Current) -> list[Record]:
        record = current.record
        items = self._query(record.user_id, "SELECT * FROM c WHERE c.of = @id", id=record.id)
        versions = [read_replaced(item, record) for item in items]
        # Leave out what an update has added since the current version was read.
        versions = [old for old in versions if old.version < record.version]
        return sorted(versions, key=lambda old: old.version, reverse=True)

    def _save(self, old: Current, revision: Revision) -> bool:
        id = old.record.id
        more = []
        if _to_entry(revision.current) != _to_entry(old.record):
            more.append(_put_entry(revision.current))
        if revision.replaced:
            more.append(("create", (_to_history(revision.replaced),)))
        return self._change(old, ("replace", (id, _to_item(revision.current))), *more)

    def _remove(self, old: Current) -> bool:
        # The history goes first. If this stops halfway, the memory is still
        # there to be deleted again, and no old text is left without an owner.
        id, user = old.record.id, old.record.user_id
        if old.record.version > 1:
            for item in self._query(user, "SELECT c.id FROM c WHERE c.of = @id", id=id):
                self._delete(item["id"], _partition(user))
        # Deleting an entry that isn't there would stop the batch, so save one first.
        entry = {"partition": _partition(user), "id": _entry_id(id)}
        if not self._change(
            old, ("delete", (id,)), ("upsert", (entry,)), ("delete", (_entry_id(id),))
        ):
            return False
        self._delete("id", f"id:{id}")
        return True

    def _change(self, old: Current, first: _Step, *more: _Step) -> bool:
        """Do all of the steps, or none and return False if the memory has changed."""
        kind, values = first
        batch: list[Any] = [(kind, values, {"if_match_etag": old.tag}), *more]
        try:
            self._container.execute_item_batch(batch, _partition(old.record.user_id))
        except CosmosBatchOperationError as error:
            if error.status_code in _GONE_OR_CHANGED:
                return False
            raise
        return True

    def _get(self, id: str, partition: str) -> dict[str, Any] | None:
        try:
            return dict(self._container.read_item(id, partition))
        except CosmosResourceNotFoundError:
            return None

    def _delete(self, id: str, partition: str) -> None:
        try:
            self._container.delete_item(id, partition)
        except CosmosResourceNotFoundError:
            pass

    def _query(self, user_id: str, query: str, **values: Any) -> list[dict[str, Any]]:
        parameters = [{"name": f"@{name}", "value": value} for name, value in values.items()]
        return list(
            self._container.query_items(
                query=query,
                parameters=parameters,
                partition_key=_partition(user_id),
                max_item_count=-1,  # As many at once as fit, instead of 100.
            )
        )


def _partition(user_id: str) -> str:
    return f"user:{user_id}"


def _entry_id(id: str) -> str:
    return f"{id}.entry"


def _to_entry(record: Record) -> dict[str, Any]:
    return {
        "partition": _partition(record.user_id),
        "kind": "entry",
        "id": _entry_id(record.id),
        "agent_id": record.agent_id,
        "expires_at": record.expires_at and to_micros(record.expires_at),
        "entry": b64encode(pack_entry(record)).decode(),
    }


def _put_entry(record: Record) -> _Step:
    return "upsert", (_to_entry(record),)


def _to_current(item: dict[str, Any]) -> Current:
    return Current(_to_record(item), item["_etag"])


def _to_item(record: Record) -> dict[str, Any]:
    return {
        "partition": _partition(record.user_id),
        "kind": "memory",
        "id": record.id,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "created_at": to_micros(record.created_at),
        "expires_at": record.expires_at and to_micros(record.expires_at),
        **version_fields(record),
    }


def _to_history(record: Record) -> dict[str, Any]:
    return {
        "partition": _partition(record.user_id),
        "kind": "history",
        "id": f"{record.id}.{record.version}",
        "of": record.id,
        **version_fields(record),
    }


def _to_record(item: dict[str, Any]) -> Record:
    return read_version(
        item,
        id=item["id"],
        user_id=item["user_id"],
        agent_id=item["agent_id"],
        created_at=from_micros(item["created_at"]),
        expires_at=item["expires_at"],
    )
