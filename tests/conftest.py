import os
import runpy
import uuid
from pathlib import Path

import pytest

from memorbit import InMemoryStore, PostgresStore, SQLiteStore

POSTGRES_URL = os.environ.get("MEMORBIT_TEST_POSTGRES")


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


@pytest.fixture(params=["in_memory", "sqlite", "postgres", "python"])
def store(request, tmp_path):
    """Every test that uses this runs once per backend. Add new backends here."""
    if request.param == "in_memory":
        store = InMemoryStore()
    elif request.param == "sqlite":
        store = SQLiteStore(tmp_path / "memory.db")
    elif request.param == "python":
        example = Path(__file__).parent.parent / "examples" / "custom_store.py"
        store = runpy.run_path(str(example))["DictStore"]()
    else:
        store = PostgresStore(request.getfixturevalue("postgres_url"))
    yield store
    store.close()
