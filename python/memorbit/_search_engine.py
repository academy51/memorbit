"""What Elasticsearch and OpenSearch share, which is most of their REST API."""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from ._core import WORD_RULES, count_words, query_words, rank_records
from ._models import EmbeddingModel, Record, Revision, Scope, SearchResult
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

# One document holds a memory with its replaced versions, in "history", because
# these databases change only one document as a single step.
#
# "words" is the text as memorbit splits it, so that the index picks what the ranking
# then finds. "word_rules" is the version of the way it was split. The next search of a
# user brings the words of their memories up to date.
#
# "embedding" is the exact vector. "vector" is a copy for the index, which may
# round it. It is mapped once the number of dimensions is known.

_KEYWORD = {"type": "keyword"}
_LONG = {"type": "long"}
_STORED = {"type": "keyword", "index": False, "doc_values": False}
_PROPERTIES = {
    "id": _KEYWORD,
    "user_id": _KEYWORD,
    "agent_id": _KEYWORD,
    "created_at": _LONG,
    "text": {"type": "text"},
    "words": {"type": "text", "analyzer": "whitespace"},
    "word_rules": _LONG,
    "source": _STORED,
    "metadata": _STORED,
    "embedding": _STORED,
    "updated_at": _LONG,
    "version": _LONG,
    "valid_from": _LONG,
    "valid_to": _LONG,
    "expires_at": _LONG,
    "history": {"type": "object", "enabled": False},
}
_PAGE = 1000
_MOST_RESULTS = 10_000  # The servers' own limit for one search.
_MOST_WORDS = 1000  # The servers may refuse a query with more than 1,024.
_CANDIDATES = 200
_CONFLICT = 409


class SearchEngineStore(VersionedStore):
    _settings: dict[str, Any] = {}

    def __init__(self, index: str, create_index: bool) -> None:
        self._index = index
        self._embedding_index = f"{index}_embedding"
        for name, properties in (
            (self._index, _PROPERTIES),
            (self._embedding_index, {"name": _STORED, "dimensions": _LONG}),
        ):
            if self._call("HEAD", f"/{name}", accept=(404,))[0] != 404:
                self._add_fields(name, properties, create_index)
                continue
            if not create_index:
                raise ValueError(f"the index {name} does not exist")
            body = {
                "settings": self._settings if name == index else {},
                "mappings": {"dynamic": False, "properties": properties},
            }
            status, answer = self._call("PUT", f"/{name}", body=body, accept=(400,))
            # Another process may have created it in the meantime.
            if status == 400 and "resource_already_exists" not in str(answer):
                raise RuntimeError(f"could not create the index {name}: {answer}")

    def _add_fields(self, name: str, properties: dict[str, Any], allowed: bool) -> None:
        """Add the fields that an index from an older memorbit doesn't have."""
        _, answer = self._call("GET", f"/{name}/_mapping")
        # An alias answers with the name of the index behind it.
        known = [index["mappings"].get("properties", {}) for index in answer.values()]
        missing = {
            field: mapping
            for field, mapping in properties.items()
            if any(field not in fields for fields in known)
        }
        if not missing:
            return
        if not allowed:
            raise ValueError(
                f"the index {name} lacks the fields {', '.join(missing)}. Connect once with "
                "create_index turned on, as a user who may change the index"
            )
        self._call("PUT", f"/{name}/_mapping", body={"properties": missing})

    @abstractmethod
    def _call(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: Any = None,
        accept: tuple[int, ...] = (),
    ) -> tuple[int, Any]:
        """Send a request. Return the status and the answer.

        An error status raises the client's own error, unless it is in accept.
        """

    @abstractmethod
    def _vector_mapping(self, dimensions: int) -> dict[str, Any]: ...

    @abstractmethod
    def _vector_search(
        self, vector: list[float], count: int, filter: dict[str, Any]
    ) -> dict[str, Any]: ...

    def insert(self, record: Record) -> None:
        body = {
            **self._fields(record),
            "id": record.id,
            "user_id": record.user_id,
            "agent_id": record.agent_id,
            "created_at": to_micros(record.created_at),
            "history": [],
        }
        # Searches see a change only after a refresh.
        path = f"/{self._index}/_create/{record.id}"
        status, _ = self._call(
            "PUT", path, params={"refresh": "true"}, body=body, accept=(_CONFLICT,)
        )
        if status == _CONFLICT:
            raise ValueError("a memory with this id already exists")

    def recent(self, scope: Scope, limit: int | None) -> list[Record]:
        return [_to_record(source) for source in self._sources({"query": _visible(scope)}, limit)]

    def _sources(self, body: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
        """Read any number of documents, newest first."""
        found: list[dict[str, Any]] = []
        body = {**body, "sort": [{"created_at": "desc"}, {"id": "desc"}]}
        while limit is None or len(found) < limit:
            body["size"] = _PAGE if limit is None else min(_PAGE, limit - len(found))
            hits = self._hits(body)
            found += [hit["_source"] for hit in hits]
            if len(hits) < body["size"]:
                break
            body["search_after"] = hits[-1]["sort"]
        return found

    def delete_all(self, user_id: str, agent_id: str | None) -> int:
        filters = [{"term": {"user_id": user_id}}]
        if agent_id is not None:
            filters.append({"term": {"agent_id": agent_id}})
        return self._delete_where({"bool": {"filter": filters}})

    def delete_expired(self, now: datetime) -> int:
        return self._delete_where(_expired_by(now))

    def _delete_where(self, query: dict[str, Any]) -> int:
        deleted = 0
        while True:
            # Deleting starts with a search, so show it every change first.
            self._call("POST", f"/{self._index}/_refresh")
            _, answer = self._call(
                "POST",
                f"/{self._index}/_delete_by_query",
                params={"conflicts": "proceed", "refresh": "true"},
                body={"query": query},
            )
            deleted += answer["deleted"]
            if answer["failures"] or answer["timed_out"]:
                raise RuntimeError(f"not everything was deleted: {answer}")
            # Memories that were being changed at the same moment are left over.
            if not answer["version_conflicts"]:
                return int(deleted)

    def unembedded(self) -> Iterator[Record]:
        body: dict[str, Any] = {
            "query": {"bool": {"must_not": _expired_by(utc_now())}},
            "sort": [{"id": "asc"}],
            "size": _PAGE,
        }
        while hits := self._hits(body):
            # The index doesn't know which ones have an embedding.
            records = [_to_record(hit["_source"]) for hit in hits]
            yield from (record for record in records if record.embedding is None)
            body["search_after"] = hits[-1]["sort"]

    def register_embedding(self, model: EmbeddingModel) -> EmbeddingModel:
        path = f"/{self._embedding_index}"
        self._call(
            "PUT",
            f"{path}/_create/1",
            body={"name": model.name, "dimensions": model.dimensions},
            accept=(_CONFLICT,),
        )
        saved = self._call("GET", f"{path}/_doc/1")[1]["_source"]
        mapping = {"properties": {"vector": self._vector_mapping(saved["dimensions"])}}
        _, answer = self._call("GET", f"/{self._index}/_mapping")
        # An alias answers with the name of the index behind it.
        if any("vector" not in index["mappings"]["properties"] for index in answer.values()):
            self._call("PUT", f"/{self._index}/_mapping", body=mapping)
        return EmbeddingModel(saved["name"], saved["dimensions"])

    def search(
        self, scope: Scope, query: str, embedding: list[float] | None, limit: int
    ) -> list[SearchResult]:
        """Let the index pick candidates, then rank those as the other stores do."""
        found = self._candidates(scope, query, embedding, limit, _visible(scope))
        return rank_records(newest_first(found), query, embedding, limit)

    def search_as_of(
        self,
        scope: Scope,
        query: str,
        embedding: list[float] | None,
        limit: int,
        as_of: datetime,
    ) -> list[SearchResult]:
        time = to_micros(as_of)
        same = _visible(scope, {"range": {"valid_from": {"lte": time}}})
        found = self._candidates(scope, query, embedding, limit, same)
        # The index has only current texts, so all that have replaced another since are
        # read with their history. This comes second, so that a memory which changes in
        # between is found twice, and not lost.
        then = {"range": {"created_at": {"lte": time}}}
        changed = {
            "query": _visible(scope, then, {"range": {"valid_from": {"gt": time}}}),
            "_source": {"excludes": ["embedding", "vector", "words"]},
        }
        found += [
            read_version(
                version,
                id=source["id"],
                user_id=source["user_id"],
                agent_id=source["agent_id"],
                created_at=from_micros(source["created_at"]),
            )
            for source in self._sources(changed)
            for version in source["history"]
            if version["valid_from"] <= time < version["valid_to"]
        ]
        found = list({record.id: record for record in found}.values())
        return rank_records(newest_first(found), query, embedding, limit)

    def _candidates(
        self,
        scope: Scope,
        query: str,
        embedding: list[float] | None,
        limit: int,
        visible: dict[str, Any],
    ) -> list[Record]:
        self._catch_up(scope.user_id)
        count = min(max(limit, _CANDIDATES), _MOST_RESULTS)
        match = {"match": {"words": " ".join(query_words(query)[:_MOST_WORDS])}}
        words = {"bool": {"must": match, "filter": visible}}
        hits = self._hits({"query": words, "size": count})
        if embedding and any(embedding):
            hits += self._hits(
                {**self._vector_search(embedding, count, visible), "size": count}
            )
        found = {hit["_id"]: _to_record(hit["_source"]) for hit in hits}
        return list(found.values())

    def _catch_up(self, user_id: str) -> None:
        """Split the texts again that an older memorbit has split, or never did."""
        outdated = {
            "bool": {
                "filter": {"term": {"user_id": user_id}},
                "must_not": {"term": {"word_rules": WORD_RULES}},
            }
        }
        body = {"query": outdated, "size": _PAGE, "_source": ["text"], "seq_no_primary_term": True}
        while hits := self._hits(body):
            lines: list[dict[str, Any]] = []
            for hit in hits:
                # If the memory has changed since, the next round looks at it again.
                unchanged = {"if_seq_no": hit["_seq_no"], "if_primary_term": hit["_primary_term"]}
                lines.append({"update": {"_id": hit["_id"], **unchanged}})
                lines.append({"doc": _word_fields(hit["_source"]["text"])})
            text = "".join(json.dumps(line) + "\n" for line in lines)
            path = f"/{self._index}/_bulk"
            _, answer = self._call("POST", path, params={"refresh": "true"}, body=text)
            for item in answer["items"]:
                if item["update"]["status"] not in (200, 404, _CONFLICT):
                    raise RuntimeError(f"could not index the memories: {item}")

    def _hits(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        _, answer = self._call(
            "POST",
            f"/{self._index}/_search",
            # An error is better than memories that are missing without a word.
            params={"allow_partial_search_results": "false"},
            body={"_source": {"excludes": ["history", "vector"]}, **body},
        )
        hits: list[dict[str, Any]] = answer["hits"]["hits"]
        return hits

    def _document(self, id: str) -> dict[str, Any] | None:
        # Unlike a search, this always sees the latest change.
        path = f"/{self._index}/_doc/{id}"
        status, answer = self._call("GET", path, accept=(404,))
        return answer if status != 404 else None

    def _read(self, id: str, scope: Scope) -> Current | None:
        document = self._document(id)
        if document is None:
            return None
        record = _to_record(document["_source"])
        if record.user_id != scope.user_id or record.agent_id not in (None, scope.agent_id):
            return None
        return Current(record, document)

    def _replaced(self, current: Current) -> list[Record]:
        return [
            read_replaced(old, current.record) for old in reversed(current.tag["_source"]["history"])
        ]

    def _save(self, old: Current, revision: Revision) -> bool:
        body = {**old.tag["_source"], **self._fields(revision.current)}
        if revision.replaced:
            body["history"] = [*body["history"], version_fields(revision.replaced)]
        return self._change("PUT", old, body)

    def _remove(self, old: Current) -> bool:
        return self._change("DELETE", old)

    def _change(self, method: str, old: Current, body: dict[str, Any] | None = None) -> bool:
        params = {
            "if_seq_no": old.tag["_seq_no"],
            "if_primary_term": old.tag["_primary_term"],
            "refresh": "true",
        }
        path = f"/{self._index}/_doc/{old.record.id}"
        status, _ = self._call(method, path, params=params, body=body, accept=(404, _CONFLICT))
        return status not in (404, _CONFLICT)

    def _fields(self, record: Record) -> dict[str, Any]:
        # A vector of zeros has no direction, and the index refuses it.
        vector = record.embedding if record.embedding and any(record.embedding) else None
        expires_at = record.expires_at and to_micros(record.expires_at)
        return {
            **version_fields(record),
            **_word_fields(record.text),
            "expires_at": expires_at,
            "vector": vector,
        }


def _word_fields(text: str) -> dict[str, Any]:
    counts, _ = count_words(text)
    words = " ".join(word for word, count in counts.items() for _ in range(count))
    return {"words": words, "word_rules": WORD_RULES}


def _visible(scope: Scope, *more: dict[str, Any]) -> dict[str, Any]:
    agents: list[dict[str, Any]] = [{"bool": {"must_not": {"exists": {"field": "agent_id"}}}}]
    if scope.agent_id is not None:
        agents.append({"term": {"agent_id": scope.agent_id}})
    return {
        "bool": {
            "filter": [{"term": {"user_id": scope.user_id}}, {"bool": {"should": agents}}, *more],
            "must_not": _expired_by(utc_now()),
        }
    }


def _expired_by(now: datetime) -> dict[str, Any]:
    return {"range": {"expires_at": {"lte": to_micros(now)}}}


def _to_record(source: dict[str, Any]) -> Record:
    return read_version(
        source,
        id=source["id"],
        user_id=source["user_id"],
        agent_id=source["agent_id"],
        created_at=from_micros(source["created_at"]),
        expires_at=source.get("expires_at"),
    )
