"""A LangGraph store on top of memorbit. Needs `pip install memorbit[langgraph]`."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
    get_text_at_path,
)

from ._core import Memory
from ._models import Record

__all__ = ["MemorbitStore"]

Namespace = tuple[str, ...]

_KEY = "langgraph"  # Where an item's namespace, key and value are in the metadata.
_IDS = uuid.UUID("6f0c0f5e-3f0b-4a53-9d0c-5b1c5f0f7a55")  # Never change: item ids depend on it.


class MemorbitStore(BaseStore):
    """Keeps LangGraph's long-term memory in memorbit.

    memorbit keeps users apart, so it has to know whose memory each item is.
    user_at is the position of the user id in your namespaces: 0 for
    (user_id, "memories"), 1 for ("memories", user_id). Every call must name the
    user there, and raises ValueError otherwise, so one call never reads the
    memories of several users.

    An item with one text field, such as {"text": "Likes tea"}, is saved as that
    text, so Memory.search and other agents of the user can use it too. Anything
    else is saved as JSON.

    Searching with a query returns only matching items. It searches by meaning if
    the Memory has an embedder. Items do not expire.

    Items can also belong to a team or project. space is a function from a namespace to
    the name of the space it is in, or None if it is a user's own. Such a namespace names
    no user, so user_id is a function that returns who is asking, from the run:

        MemorbitStore(
            memory,
            user_at=1,  # ("users", "sam") and ("teams", "payments")
            space=lambda namespace: namespace[1] if namespace[0] == "teams" else None,
            user_id=lambda: get_config()["configurable"]["user_id"],
        )

    The Memory's access check decides what that user may do there.
    """

    def __init__(
        self,
        memory: Memory,
        *,
        user_at: int = 0,
        agent_id: str | None = None,
        space: Callable[[Namespace], str | None] | None = None,
        user_id: Callable[[], str] | None = None,
    ) -> None:
        if (space is None) != (user_id is None):
            raise ValueError("space and user_id go together")
        if user_at < 0:
            raise ValueError("user_at must not be negative")
        self._memory = memory
        self._user_at = user_at
        self._agent_id = agent_id
        self._space = space
        self._asker = user_id

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Run several operations. Reads do not see the writes of the same batch."""
        ops = list(ops)
        results: list[Result] = [None] * len(ops)
        writes: dict[tuple[Namespace, str], PutOp] = {}
        for index, op in enumerate(ops):
            if isinstance(op, GetOp):
                results[index] = self._get(op)
            elif isinstance(op, SearchOp):
                results[index] = self._search(op)
            elif isinstance(op, ListNamespacesOp):
                results[index] = self._list_namespaces(op)
            elif isinstance(op, PutOp):
                writes[(op.namespace, op.key)] = op
            else:
                raise TypeError(f"unknown operation: {op!r}")
        for write in writes.values():
            self._put(write)
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.to_thread(self.batch, ops)

    def _get(self, op: GetOp) -> Item | None:
        scope = self._scope(op.namespace)
        record = self._memory.get(self._id(op.namespace, op.key), **scope)
        return Item(**_fields(record)) if record and _KEY in record.metadata else None

    def _put(self, op: PutOp) -> None:
        scope = self._scope(op.namespace)
        id = self._id(op.namespace, op.key)
        if op.value is None:
            self._memory.forget(id, **scope)
            return
        text, saved = _to_memory(op.value, op.index)
        metadata = {_KEY: {"namespace": list(op.namespace), "key": op.key, **saved}}
        if self._memory.update(id, text=text, metadata=metadata, **scope):
            return
        try:
            self._memory.add(text, id=id, metadata=metadata, **scope)
        except Exception:  # Which error depends on the store.
            # Someone else may have added the same key since the update.
            if not self._memory.update(id, text=text, metadata=metadata, **scope):
                raise

    def _search(self, op: SearchOp) -> list[SearchItem]:
        scope = self._scope(op.namespace_prefix)
        found: list[tuple[Record, float | None]]
        if op.query and op.query.strip():
            # The prefix and the filter apply afterwards, so ask for every match.
            matches = self._memory.search(op.query, limit=sys.maxsize, **scope)
            found = [
                (match.record, match.score)
                for match in matches
                if match.record.metadata.get(_KEY, {}).get("searchable", True)
            ]
        else:
            records = self._memory.recent(**scope)
            records.sort(key=lambda record: record.updated_at, reverse=True)
            found = [(record, None) for record in records]

        items = [
            SearchItem(**_fields(record), score=score)
            for record, score in found
            if _KEY in record.metadata
        ]
        prefix = op.namespace_prefix
        items = [
            item
            for item in items
            if item.namespace[: len(prefix)] == prefix
            and all(_matches(item.value.get(k), v) for k, v in (op.filter or {}).items())
        ]
        return items[op.offset : op.offset + op.limit]

    def _list_namespaces(self, op: ListNamespacesOp) -> list[Namespace]:
        conditions = op.match_conditions or ()
        scope = self._scope(
            next((tuple(c.path) for c in conditions if c.match_type == "prefix"), ())
        )
        records = self._memory.recent(**scope)
        found = {
            tuple(record.metadata[_KEY]["namespace"])
            for record in records
            if _KEY in record.metadata
        }
        kept = {n[: op.max_depth] for n in found if all(_in_path(n, c) for c in conditions)}
        return sorted(kept)[op.offset : op.offset + op.limit]

    def _scope(self, namespace: Namespace) -> dict[str, Any]:
        space = self._space_of(namespace)
        user_id = self._asker() if space is not None and self._asker else self._user(namespace)
        return {"user_id": user_id, "agent_id": self._agent_id, "space": space}

    def _space_of(self, namespace: Namespace) -> str | None:
        space = self._space(namespace) if self._space and namespace else None
        if space == "*":
            raise ValueError(f"the namespace {namespace!r} does not say which space this is")
        return space

    def _user(self, namespace: Namespace) -> str:
        user_id = namespace[self._user_at] if len(namespace) > self._user_at else "*"
        if user_id == "*":
            raise ValueError(
                f"the namespace {namespace!r} does not say whose memory this is: "
                f"MemorbitStore expects the user id at position {self._user_at} (see user_at)"
            )
        return user_id

    def _id(self, namespace: Namespace, key: str) -> str:
        # Fixed by the key, so an item is found without a search and two writers
        # of one key cannot create two items.
        parts: list[Any] = [self._agent_id, self._user_at, list(namespace), key]
        if (space := self._space_of(namespace)) is not None:
            parts.append({"space": space})  # Never the id of an item that a user has.
        return uuid.uuid5(_IDS, json.dumps(parts)).hex


def _to_memory(
    value: Mapping[str, Any], index: bool | list[str] | None
) -> tuple[str, dict[str, Any]]:
    """Return the text to remember, and what is needed to get the value back."""
    if index:
        paths = index if isinstance(index, list) else ["$"]
        text = "\n".join(t for path in paths for t in get_text_at_path(value, path))
        if text.strip() and "\0" not in text:
            return text, {"value": dict(value)}
        index = False
    if len(value) == 1 and index is None:
        [(field, text)] = value.items()
        if isinstance(text, str) and text.strip() and "\0" not in text:
            return text, {"field": field}
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text, {"value": dict(value), **({"searchable": False} if index is False else {})}


def _fields(record: Record) -> dict[str, Any]:
    saved = record.metadata[_KEY]
    return {
        "namespace": tuple(saved["namespace"]),
        "key": saved["key"],
        "value": {saved["field"]: record.text} if "field" in saved else saved["value"],
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _in_path(namespace: Namespace, condition: MatchCondition) -> bool:
    path = condition.path
    if len(namespace) < len(path):
        return False
    part = namespace[: len(path)]
    if condition.match_type == "suffix":
        part = namespace[len(namespace) - len(path) :]
    return all(expected in ("*", actual) for expected, actual in zip(path, part, strict=True))


def _matches(actual: Any, expected: Any) -> bool:
    """Compare as LangGraph's own stores do: plain values, or operators like $gt."""
    if isinstance(expected, dict):
        if any(key.startswith("$") for key in expected):
            return all(_compare(actual, operator, v) for operator, v in expected.items())
        return isinstance(actual, dict) and all(
            _matches(actual.get(key), value) for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(map(_matches, actual, expected))
        )
    return bool(actual == expected)


def _compare(actual: Any, operator: str, expected: Any) -> bool:
    if operator == "$eq":
        return bool(actual == expected)
    if operator == "$ne":
        return bool(actual != expected)
    if operator not in ("$gt", "$gte", "$lt", "$lte"):
        raise ValueError(f"unknown filter operator: {operator}")
    if actual is None:
        return False
    a, b = float(actual), float(expected)
    return {"$gt": a > b, "$gte": a >= b, "$lt": a < b, "$lte": a <= b}[operator]
