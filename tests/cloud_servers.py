"""Test servers for the stores that need a client library of their own.

Each one opens stores on a server named by an environment variable. A place is
an index, a table or a database with a throwaway name.
"""

import os
import uuid
from base64 import b64decode, b64encode
from contextlib import contextmanager

import pytest


class Server:
    variable = ""
    too_big = None  # The length of a text that is over the limit for one memory.

    def __init__(self):
        self.url = os.environ.get(self.variable)
        if not self.url:
            pytest.skip(f"set {self.variable} to the address of a test server to run this")

    @contextmanager
    def place(self):
        place = f"memorbit_test_{uuid.uuid4().hex}"
        try:
            yield place
        finally:
            self.drop(place)


class ElasticsearchServer(Server):
    variable = "MEMORBIT_TEST_ELASTICSEARCH"

    def __init__(self):
        super().__init__()
        from elasticsearch import Elasticsearch

        self.client = Elasticsearch(self.url, request_timeout=60)

    def open(self, place, create=True):
        from memorbit.elasticsearch import ElasticsearchStore

        return ElasticsearchStore(self.client, index=place, create_index=create)

    def everything(self, place):
        """Every item in the place, read without the store's own code."""
        found = self.client.search(index=place, query={"match_all": {}})
        return [hit["_source"] for hit in found["hits"]["hits"]]

    def drop(self, place):
        self.client.indices.delete(index=[place, f"{place}_embedding"], ignore_unavailable=True)


class OpenSearchServer(Server):
    variable = "MEMORBIT_TEST_OPENSEARCH"

    def __init__(self):
        super().__init__()
        from opensearchpy import OpenSearch

        self.client = OpenSearch(self.url, timeout=60)

    def open(self, place, create=True):
        from memorbit.opensearch import OpenSearchStore

        return OpenSearchStore(self.client, index=place, create_index=create)

    def everything(self, place):
        found = self.client.search(index=place, body={"query": {"match_all": {}}})
        return [hit["_source"] for hit in found["hits"]["hits"]]

    def drop(self, place):
        self.client.indices.delete(index=f"{place},{place}_embedding", ignore_unavailable=True)


class DynamoDBServer(Server):
    variable = "MEMORBIT_TEST_DYNAMODB"
    too_big = 500_000

    def __init__(self):
        super().__init__()
        import boto3

        # Amazon's local version takes any region and credentials.
        self.client = boto3.client(
            "dynamodb",
            endpoint_url=self.url,
            region_name="us-east-1",
            aws_access_key_id="test",
            aws_secret_access_key="test",
        )

    def open(self, place, create=True):
        from memorbit.dynamodb import DynamoDBStore

        return DynamoDBStore(place, client=self.client, create_table=create)

    def everything(self, place):
        items = self.client.scan(TableName=place, ConsistentRead=True)["Items"]
        return [item for item in items if item["pk"]["S"] != "index"]

    def forget_index(self, place):
        """Leave the table as a memorbit from before there was an index would."""
        for item in self.client.scan(TableName=place, ConsistentRead=True)["Items"]:
            if item["sk"]["S"].startswith(("index", "entry#")):
                key = {name: item[name] for name in ("pk", "sk")}
                self.client.delete_item(TableName=place, Key=key)

    def age_index(self, place):
        """Make every entry look like one made by older rules for words."""
        for item in self.everything(place):
            if "entry" in item:
                item["entry"]["B"] = b"\0" + item["entry"]["B"][1:14] + b"\0" * 5
                self.client.put_item(TableName=place, Item=item)

    def drop(self, place):
        try:
            self.client.delete_table(TableName=place)
        except self.client.exceptions.ResourceNotFoundException:
            pass


class CosmosDBServer(Server):
    variable = "MEMORBIT_TEST_COSMOSDB"
    too_big = 3_000_000

    def __init__(self):
        super().__init__()
        from azure.cosmos import CosmosClient

        # Microsoft's emulator does not check the key.
        key = os.environ.get("MEMORBIT_TEST_COSMOSDB_KEY", "dGVzdA==")
        self.client = CosmosClient(self.url, key)

    def open(self, place, create=True):
        from memorbit.cosmosdb import CosmosDBStore

        return CosmosDBStore(self.client, database=place, create_container=create)

    def everything(self, place):
        items = self.container(place).query_items(
            "SELECT * FROM c", enable_cross_partition_query=True
        )
        return [item for item in items if item["id"] != "index"]

    def container(self, place):
        return self.client.get_database_client(place).get_container_client("memorbit")

    def forget_index(self, place):
        self.container(place).delete_item("index", "index")
        for item in self.everything(place):
            if item.get("kind") == "entry":
                self.container(place).delete_item(item["id"], item["partition"])

    def age_index(self, place):
        for item in self.everything(place):
            if item.get("kind") == "entry":
                entry = b64decode(item["entry"])
                item["entry"] = b64encode(b"\0" + entry[1:14] + b"\0" * 5).decode()
                self.container(place).upsert_item(item)

    def drop(self, place):
        from azure.cosmos.exceptions import CosmosResourceNotFoundError

        try:
            self.client.delete_database(place)
        except CosmosResourceNotFoundError:
            pass


CLOUD_SERVERS = {
    "elasticsearch": ElasticsearchServer,
    "opensearch": OpenSearchServer,
    "dynamodb": DynamoDBServer,
    "cosmosdb": CosmosDBServer,
}
