"""Keep memories in Amazon DynamoDB. Needs `pip install "memorbit[dynamodb]"`."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from typing import Any

import boto3
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
from botocore.exceptions import ClientError

from ._models import EmbeddingModel, Record, Revision, Scope
from ._versioned import (
    Current,
    VersionedStore,
    from_micros,
    newest_first,
    read_replaced,
    read_version,
    to_micros,
    version_fields,
)

__all__ = ["DynamoDBStore"]

# Each user is one partition, so that every read of a user's memories can be a
# strongly consistent one. Items by partition key and sort key:
#   user#<user_id>  memory#<id>             a current memory
#   user#<user_id>  history#<id>#<version>  one of its replaced versions
#   id#<id>         id                      stops a second user taking the id
#   embedding       embedding               the embedding model
# Only current memories have created_at, so only they are in the index by time.
#
# "revision" goes up with every change, so that an update can tell whether the
# item is still the one it was worked out from.

_BY_TIME = "by_created_at"
_EMBEDDING = {"pk": "embedding", "sk": "embedding"}
_NEW = {"ConditionExpression": "attribute_not_exists(pk)"}
_BUSY = {"ConditionalCheckFailed", "TransactionConflict"}

_serializer = TypeSerializer()
_deserializer = TypeDeserializer()


class DynamoDBStore(VersionedStore):
    """Keeps memories in one Amazon DynamoDB table.

    Without a client, boto3 finds your region and credentials as usual. Pass
    boto3.client("dynamodb", ...) to set them yourself.

    The table is created if needed, with on-demand billing. Pass
    create_table=False if it exists and the role may not create it.
    """

    def __init__(
        self, table: str = "memorbit", *, client: Any = None, create_table: bool = True
    ) -> None:
        self._client = client or boto3.client("dynamodb")
        self._table = table
        if create_table:
            self._create_table()

    def _create_table(self) -> None:
        try:
            self._client.describe_table(TableName=self._table)
        except self._client.exceptions.ResourceNotFoundException:
            try:
                self._client.create_table(
                    TableName=self._table,
                    BillingMode="PAY_PER_REQUEST",
                    AttributeDefinitions=[
                        {"AttributeName": "pk", "AttributeType": "S"},
                        {"AttributeName": "sk", "AttributeType": "S"},
                        {"AttributeName": "created_at", "AttributeType": "N"},
                    ],
                    KeySchema=_keys("sk"),
                    LocalSecondaryIndexes=[
                        {
                            "IndexName": _BY_TIME,
                            "KeySchema": _keys("created_at"),
                            "Projection": {
                                "ProjectionType": "INCLUDE",
                                "NonKeyAttributes": ["agent_id"],
                            },
                        }
                    ],
                )
            except self._client.exceptions.ResourceInUseException:
                pass  # Another process is creating it.
        self._client.get_waiter("table_exists").wait(
            TableName=self._table, WaiterConfig={"Delay": 1, "MaxAttempts": 120}
        )

    def insert(self, record: Record) -> None:
        saved = self._write(
            {"Put": {"Item": _dump(_to_item(record, 1)), **_NEW}},
            {"Put": {"Item": _dump(_claim(record)), **_NEW}},
        )
        if not saved:
            raise ValueError("a memory with this id already exists")

    def recent(self, scope: Scope, limit: int | None) -> list[Record]:
        # Reading through the index costs more for each memory, so use it only
        # to stop early.
        found = self._memories(
            scope.user_id,
            "attribute_not_exists(agent_id) OR agent_id = :agent",
            scope.agent_id or "",  # No agent has an empty name.
            limit,
        )
        return newest_first([_to_record(item) for item in islice(found, limit)])

    def delete_all(self, user_id: str, agent_id: str | None) -> int:
        filter = None if agent_id is None else "agent_id = :agent"
        return sum(
            self.delete(item["id"], Scope(user_id, item.get("agent_id")))
            for item in self._memories(user_id, filter, agent_id)
        )

    def _memories(
        self, user_id: str, filter: str | None, agent_id: str | None, limit: int | None = None
    ) -> Iterator[dict[str, Any]]:
        options: dict[str, Any] = {}
        if filter is not None:
            options = {"FilterExpression": filter}
        if limit is not None:
            options.update(IndexName=_BY_TIME, Select="ALL_ATTRIBUTES", Limit=min(limit, 1000))
        prefix = "memory#" if limit is None else None
        return self._query(_user_key(user_id), prefix, options, {":agent": agent_id})

    def register_embedding(self, model: EmbeddingModel) -> EmbeddingModel:
        ours = {**_EMBEDDING, "name": model.name, "dimensions": model.dimensions}
        try:
            self._client.put_item(TableName=self._table, Item=_dump(ours), **_NEW)
        except self._client.exceptions.ConditionalCheckFailedException:
            pass
        saved = self._get(_EMBEDDING)
        if saved is None:
            raise RuntimeError("the embedding model was not saved")
        return EmbeddingModel(saved.get("name"), int(saved["dimensions"]))

    def _read(self, id: str, scope: Scope) -> Current | None:
        item = self._get({"pk": _user_key(scope.user_id), "sk": f"memory#{id}"})
        if item is None or item.get("agent_id") not in (None, scope.agent_id):
            return None
        return Current(_to_record(item), int(item["revision"]))

    def _replaced(self, current: Current) -> list[Record]:
        record = current.record
        items = self._query(_user_key(record.user_id), f"history#{record.id}#")
        versions = [read_replaced(item, record) for item in items]
        # Leave out what an update has added since the current version was read.
        return [old for old in versions if old.version < record.version]

    def _save(self, old: Current, revision: Revision) -> bool:
        put = {"Item": _dump(_to_item(revision.current, old.tag + 1)), **_unchanged(old)}
        writes = [{"Put": put}]
        if revision.replaced:
            writes.append({"Put": {"Item": _dump(_to_history(revision.replaced))}})
        return self._write(*writes)

    def _remove(self, old: Current) -> bool:
        # The history goes first. If this stops halfway, the memory is still
        # there to be deleted again, and no old text is left without an owner.
        user = _user_key(old.record.user_id)
        if old.record.version > 1:
            for item in self._query(user, f"history#{old.record.id}#"):
                self._client.delete_item(
                    TableName=self._table, Key=_dump({"pk": user, "sk": item["sk"]})
                )
        key = _dump({"pk": user, "sk": f"memory#{old.record.id}"})
        return self._write(
            {"Delete": {"Key": key, **_unchanged(old)}},
            {"Delete": {"Key": _dump(_claim(old.record))}},
        )

    def _write(self, *writes: dict[str, Any]) -> bool:
        """Do all of the writes, or none and return False if a condition fails."""
        items = [
            {kind: {"TableName": self._table, **write} for kind, write in one.items()}
            for one in writes
        ]
        try:
            self._client.transact_write_items(TransactItems=items)
        except self._client.exceptions.TransactionCanceledException as error:
            if _reasons(error) <= _BUSY:
                return False
            raise
        return True

    def _get(self, key: dict[str, str]) -> dict[str, Any] | None:
        answer = self._client.get_item(TableName=self._table, Key=_dump(key), ConsistentRead=True)
        return _load(answer["Item"]) if "Item" in answer else None

    def _query(
        self,
        partition: str,
        prefix: str | None,
        options: dict[str, Any] | None = None,
        values: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Read one partition, highest sort key first, page by page."""
        condition = "pk = :pk" if prefix is None else "pk = :pk AND begins_with(sk, :prefix)"
        request = {
            "TableName": self._table,
            "KeyConditionExpression": condition,
            "ExpressionAttributeValues": _dump(
                {":pk": partition, ":prefix": prefix, **(values or {})}
            ),
            "ConsistentRead": True,
            "ScanIndexForward": False,
            **(options or {}),
        }
        while True:
            answer = self._client.query(**request)
            yield from map(_load, answer["Items"])
            if "LastEvaluatedKey" not in answer:
                return
            request["ExclusiveStartKey"] = answer["LastEvaluatedKey"]


def _keys(sort: str) -> list[dict[str, str]]:
    return [
        {"AttributeName": "pk", "KeyType": "HASH"},
        {"AttributeName": sort, "KeyType": "RANGE"},
    ]


def _user_key(user_id: str) -> str:
    return f"user#{user_id}"


def _claim(record: Record) -> dict[str, str]:
    return {"pk": f"id#{record.id}", "sk": "id"}


def _unchanged(old: Current) -> dict[str, Any]:
    return {
        "ConditionExpression": "revision = :revision",
        "ExpressionAttributeValues": _dump({":revision": old.tag}),
    }


def _reasons(error: ClientError) -> set[str]:
    reasons: list[dict[str, str]] = error.response.get("CancellationReasons", [])
    return {reason["Code"] for reason in reasons} - {"None"}


def _to_item(record: Record, revision: int) -> dict[str, Any]:
    return {
        "pk": _user_key(record.user_id),
        "sk": f"memory#{record.id}",
        "id": record.id,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "created_at": to_micros(record.created_at),
        "revision": revision,
        **version_fields(record),
    }


def _to_history(record: Record) -> dict[str, Any]:
    # Zeros in front, so that the keys sort by number.
    key = f"history#{record.id}#{record.version:010}"
    return {"pk": _user_key(record.user_id), "sk": key, **version_fields(record)}


def _to_record(item: dict[str, Any]) -> Record:
    return read_version(
        item,
        id=item["id"],
        user_id=item["user_id"],
        agent_id=item.get("agent_id"),
        created_at=from_micros(item["created_at"]),
    )


def _dump(item: dict[str, Any]) -> dict[str, Any]:
    return {name: _serializer.serialize(v) for name, v in item.items() if v is not None}


def _load(item: dict[str, Any]) -> dict[str, Any]:
    return {name: _deserializer.deserialize(value) for name, value in item.items()}
