"""Keep memories in Elasticsearch. Needs `pip install "memorbit[elasticsearch]"`."""

from __future__ import annotations

from typing import Any

from elasticsearch import ApiError, Elasticsearch

from ._search_engine import SearchEngineStore

__all__ = ["ElasticsearchStore"]

_JSON = {"accept": "application/json", "content-type": "application/json"}


class ElasticsearchStore(SearchEngineStore):
    """Keeps memories in Elasticsearch 8.12 or newer, including Elastic Cloud.

    Pass a client that you have set up with your address and sign-in, with the
    same major version as the server. Closing it is up to you.

    The store uses two indexes, named index and index + "_embedding". Pass
    create_index=False if they exist and the user may not create them.
    """

    def __init__(
        self, client: Elasticsearch, *, index: str = "memorbit", create_index: bool = True
    ) -> None:
        self._client = client
        super().__init__(index, create_index)

    def _call(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: Any = None,
        accept: tuple[int, ...] = (),
    ) -> tuple[int, Any]:
        try:
            answer = self._client.perform_request(
                method, path, params=params, headers=_JSON, body=body
            )
        except ApiError as error:
            if error.status_code in accept:
                return error.status_code, error.body
            raise
        return answer.meta.status, answer.body

    def _vector_mapping(self, dimensions: int) -> dict[str, Any]:
        return {"type": "dense_vector", "dims": dimensions, "similarity": "cosine"}

    def _vector_search(
        self, vector: list[float], count: int, filter: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "knn": {
                "field": "vector",
                "query_vector": vector,
                "k": count,
                "num_candidates": min(2 * count, 10_000),
                "filter": filter,
            }
        }
