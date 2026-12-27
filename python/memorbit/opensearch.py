"""Keep memories in OpenSearch. Needs `pip install "memorbit[opensearch]"`."""

from __future__ import annotations

from typing import Any

from opensearchpy import OpenSearch, TransportError

from ._search_engine import SearchEngineStore

__all__ = ["OpenSearchStore"]


class OpenSearchStore(SearchEngineStore):
    """Keeps memories in OpenSearch 2.9 or newer, including Amazon OpenSearch Service.

    Pass a client that you have set up with your address and sign-in. Closing it
    is up to you. The server needs the k-NN plugin, which is part of the normal
    download.

    The store uses two indexes, named index and index + "_embedding". Pass
    create_index=False if they exist and the user may not create them.
    """

    _settings = {"index": {"knn": True}}

    def __init__(
        self, client: OpenSearch, *, index: str = "memorbit", create_index: bool = True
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
            answer = self._client.transport.perform_request(method, path, params=params, body=body)
        except TransportError as error:
            if error.status_code in accept:
                return int(error.status_code), error.info
            raise
        # For HEAD the client turns a missing index into False, not an error.
        return (404 if answer is False else 200), answer

    def _vector_mapping(self, dimensions: int) -> dict[str, Any]:
        method = {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"}
        return {"type": "knn_vector", "dimension": dimensions, "method": method}

    def _vector_search(
        self, vector: list[float], count: int, filter: dict[str, Any]
    ) -> dict[str, Any]:
        return {"query": {"knn": {"vector": {"vector": vector, "k": count, "filter": filter}}}}
