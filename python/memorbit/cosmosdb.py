"""Keep memories in Azure Cosmos DB. Needs `pip install "memorbit[cosmosdb]"`."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from typing import Any

from azure.core import MatchConditions
from azure.cosmos import CosmosClient, PartitionKey
from azure.cosmos.exceptions import (
    CosmosBatchOperationError,
    CosmosHttpResponseError,
    CosmosResourceExistsError,
    CosmosResourceNotFoundError,
)

from ._models import EmbeddingModel, Record, Revision, Scope
from ._versioned import (
    Current,
    VersionedStore,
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
#   id:<id>         id              stops a second user taking the id
#   embedding       embedding       the embedding model

_EMBEDDING = "embedding"
_GONE_OR_CHANGED = {404, 409, 412}
_REFUSED = {400, 413}  # Certainly not saved, for example because it is too big.
# Index only what the queries use. Indexing long texts would cost extra.
_INDEXING = {
    "indexingMode": "consistent",
    "includedPaths": [
        {"path": f"/{name}/?"} for name in ("kind", "agent_id", "created_at", "expires_at", "of")
    ],
    "excludedPaths": [{"path": "/*"}],
}


class CosmosDBStore(VersionedStore):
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
            self._container.create_item(_to_item(record))
        except CosmosResourceExistsError:
            raise ValueError("a memory with this id already exists") from None
        except CosmosHttpResponseError as error:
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
            "SELECT c.id, c.user_id, c.agent_id FROM c WHERE c.expires_at <= @now",
            parameters=[{"name": "@now", "value": to_micros(now)}],
            enable_cross_partition_query=True,
        )
        return sum(
            self._delete_if_expired(item["id"], Scope(item["user_id"], item["agent_id"]), now)
            for item in list(items)
        )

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
        return Current(_to_record(item), item["_etag"])

    def _replaced(self, current: Current) -> list[Record]:
        record = current.record
        items = self._query(record.user_id, "SELECT * FROM c WHERE c.of = @id", id=record.id)
        versions = [read_replaced(item, record) for item in items]
        # Leave out what an update has added since the current version was read.
        versions = [old for old in versions if old.version < record.version]
        return sorted(versions, key=lambda old: old.version, reverse=True)

    def _save(self, old: Current, revision: Revision) -> bool:
        id = old.record.id
        batch: list[Any] = [
            ("replace", (id, _to_item(revision.current)), {"if_match_etag": old.tag})
        ]
        if revision.replaced:
            batch.append(("create", (_to_history(revision.replaced),)))
        try:
            self._container.execute_item_batch(batch, _partition(old.record.user_id))
        except CosmosBatchOperationError as error:
            return _changed(error)
        return True

    def _remove(self, old: Current) -> bool:
        # The history goes first. If this stops halfway, the memory is still
        # there to be deleted again, and no old text is left without an owner.
        id, user = old.record.id, old.record.user_id
        if old.record.version > 1:
            for item in self._query(user, "SELECT c.id FROM c WHERE c.of = @id", id=id):
                self._delete(item["id"], _partition(user))
        try:
            self._container.delete_item(
                id,
                _partition(user),
                etag=old.tag,
                match_condition=MatchConditions.IfNotModified,
            )
        except CosmosHttpResponseError as error:
            return _changed(error)
        self._delete("id", f"id:{id}")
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
                query=query, parameters=parameters, partition_key=_partition(user_id)
            )
        )


def _partition(user_id: str) -> str:
    return f"user:{user_id}"


def _changed(error: CosmosHttpResponseError | CosmosBatchOperationError) -> bool:
    """Return False if the item was not the one expected. Raise anything else."""
    if error.status_code in _GONE_OR_CHANGED:
        return False
    raise error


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
