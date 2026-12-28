import os
import runpy
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from cloud_servers import CLOUD_SERVERS

from memorbit import InMemoryStore, MongoDBStore, MySQLStore, PostgresStore, RedisStore, SQLiteStore

POSTGRES_URL = os.environ.get("MEMORBIT_TEST_POSTGRES")
needs_model = pytest.mark.skipif(
    not os.environ.get("MEMORBIT_TEST_LOCAL_MODEL"),
    reason="set MEMORBIT_TEST_LOCAL_MODEL=1 to download the local model, 57 MB, and run this",
)


@pytest.fixture
def postgres_url():
    """A connection string bound to a throwaway schema, so real tables stay untouched."""
    if not POSTGRES_URL:
        pytest.skip("set MEMORBIT_TEST_POSTGRES to a connection string to run this")
    import psycopg
    from psycopg.conninfo import make_conninfo

    schema = f"memorbit_test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        yield make_conninfo(POSTGRES_URL, options=f"-c search_path={schema}")
        admin.execute(f"DROP SCHEMA {schema} CASCADE")


def mysql_connect(url):
    import pymysql

    parts = urlsplit(url)
    return pymysql.connect(
        host=parts.hostname,
        port=parts.port or 3306,
        user=unquote(parts.username or ""),
        password=unquote(parts.password or ""),
        database=parts.path.lstrip("/"),
        autocommit=True,
    )


@contextmanager
def mysql_database(server):
    """The URL of a throwaway database on the "mysql" or "mariadb" test server."""
    variable = f"MEMORBIT_TEST_{server.upper()}"
    url = os.environ.get(variable)
    if not url:
        pytest.skip(f"set {variable} to a connection URL to run this")
    database = f"memorbit_test_{uuid.uuid4().hex}"
    with mysql_connect(url) as admin:
        admin.cursor().execute(f"CREATE DATABASE {database}")
        yield urlsplit(url)._replace(path=f"/{database}").geturl()
        admin.cursor().execute(f"DROP DATABASE {database}")


@pytest.fixture(params=["mysql", "mariadb"])
def mysql_url(request):
    with mysql_database(request.param) as url:
        yield url


@pytest.fixture
def redis_keys():
    """A server's URL, a client, and a key prefix that is cleaned up afterwards."""
    url = os.environ.get("MEMORBIT_TEST_REDIS")
    if not url:
        pytest.skip("set MEMORBIT_TEST_REDIS to a connection URL to run this")
    import redis

    prefix = f"memorbit_test_{uuid.uuid4().hex}"
    with redis.Redis.from_url(url) as client:
        yield url, client, prefix
        for key in client.scan_iter(f"{{{prefix}}}:*"):
            client.delete(key)


@pytest.fixture
def mongodb_url():
    url = os.environ.get("MEMORBIT_TEST_MONGODB")
    if not url:
        pytest.skip("set MEMORBIT_TEST_MONGODB to a connection URL to run this")
    import pymongo

    database = f"memorbit_test_{uuid.uuid4().hex}"
    with pymongo.MongoClient(url) as client:
        yield urlsplit(url)._replace(path=f"/{database}").geturl()
        client.drop_database(database)


@pytest.fixture(params=["in_memory", "sqlite", "postgres", "mysql", "mariadb", "redis", "mongodb", "python", *CLOUD_SERVERS])
def store(request, tmp_path):
    """Every test that uses this runs once per backend. Add new backends here."""
    if request.param in CLOUD_SERVERS:
        server = CLOUD_SERVERS[request.param]()
        with server.place() as place:
            yield server.open(place)
        return
    if request.param == "in_memory":
        store = InMemoryStore()
    elif request.param == "sqlite":
        store = SQLiteStore(tmp_path / "memory.db")
    elif request.param == "python":
        example = Path(__file__).parent.parent / "examples" / "custom_store.py"
        store = runpy.run_path(str(example))["DictStore"]()
    elif request.param == "postgres":
        store = PostgresStore(request.getfixturevalue("postgres_url"))
    elif request.param == "redis":
        url, _, prefix = request.getfixturevalue("redis_keys")
        store = RedisStore(url, key_prefix=prefix)
    elif request.param == "mongodb":
        store = MongoDBStore(request.getfixturevalue("mongodb_url"))
    else:
        with mysql_database(request.param) as url:
            store = MySQLStore(url)
            yield store
            store.close()
        return
    yield store
    store.close()


def first_key(user_id, agent_id):
    """What the first memorbit with an index saved for each memory in Redis and MongoDB."""
    key = 0xCBF29CE484222325
    for part in (user_id, agent_id, ""):
        if part is not None:
            for byte in part.encode() + b"\0":
                key = (key ^ byte) * 0x100000001B3 % 2**64
    return key - 2**64 if key >= 2**63 else key
