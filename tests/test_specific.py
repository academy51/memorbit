"""Behaviour that belongs to one backend, or to no backend."""

import runpy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from memorbit import Memory, PostgresStore, SearchResult, SQLiteStore, StorageError

ROOT = Path(__file__).parent.parent


def test_sqlite_survives_reopening(tmp_path):
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path)) as memory:
        memory.add("persisted", user_id="u1")
    with Memory(SQLiteStore(path)) as memory:
        assert [r.text for r in memory.recent(user_id="u1")] == ["persisted"]


def test_postgres_survives_reopening(postgres_url):
    with Memory(PostgresStore(postgres_url)) as memory:
        memory.add("persisted", user_id="u1")
    with Memory(PostgresStore(postgres_url, create_table=False)) as memory:
        assert [r.text for r in memory.recent(user_id="u1")] == ["persisted"]


def test_supabase_public_role_cannot_read_memories(postgres_url):
    """Needs a role called anon, as on Supabase: CREATE ROLE anon NOLOGIN."""
    import psycopg

    with psycopg.connect(postgres_url, autocommit=True) as db:
        if not db.execute("SELECT FROM pg_roles WHERE rolname = 'anon'").fetchall():
            pytest.skip("this server has no anon role")
        with Memory(PostgresStore(postgres_url)) as memory:
            added = memory.add("old secret", user_id="u1")
            memory.update(added.id, user_id="u1", text="secret")
            schema = db.execute("SELECT current_schema()").fetchone()[0]
            db.execute(f"GRANT USAGE ON SCHEMA {schema} TO anon")
            for table in ("memorbit_records", "memorbit_history"):
                db.execute(f"GRANT ALL ON {table} TO anon")
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)
                db.execute("SET ROLE anon")
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
                db.execute("RESET ROLE")


def test_chat_example_remembers_across_sessions(tmp_path):
    example = runpy.run_path(str(ROOT / "examples" / "chat_agent.py"))
    seen = []

    def llm(messages):
        seen.append(messages)
        return "ok"

    for message in ["My dog is called Rex", "What is my dog called?"]:
        with Memory(SQLiteStore(tmp_path / "chat.db")) as memory:
            example["ChatAgent"](memory, llm, user_id="sam").reply(message)
    assert "Rex" not in seen[0][0]["content"]
    assert "My dog is called Rex" in seen[1][0]["content"]


def test_closed_store_reports_an_error(tmp_path):
    memory = Memory(SQLiteStore(tmp_path / "memory.db"))
    memory.close()
    memory.close()
    with pytest.raises(StorageError, match="closed"):
        memory.add("x", user_id="u1")


def test_storage_failures_say_why(tmp_path):
    with pytest.raises(StorageError, match="unable to open"):
        SQLiteStore(tmp_path / "missing" / "memory.db")


def test_embedder_exceptions_reach_the_caller():
    def broken(text):
        raise KeyError("no api key")

    with pytest.raises(KeyError, match="no api key"):
        Memory(embedder=broken).add("x", user_id="u1")
    with pytest.raises(ValueError, match="non-finite"):
        Memory(embedder=lambda text: [float("nan")]).add("x", user_id="u1")


def forget_everything(memory):
    """Forget in each possible way, after giving each memory a history."""
    kept = memory.add("old", user_id="u2")
    memory.update(kept.id, user_id="u2", text="new")
    for agent_id in (None, "a1", "a2"):
        added = memory.add("old", user_id="u1", agent_id=agent_id)
        memory.update(added.id, user_id="u1", agent_id=agent_id, text="new")
    assert memory.forget(added.id, user_id="u1", agent_id="a2")
    assert memory.forget_agent(user_id="u1", agent_id="a1") == 1
    assert memory.forget_user(user_id="u1") == 1
    assert len(memory.history(kept.id, user_id="u2")) == 2


COUNT_ROWS = "SELECT (SELECT count(*) FROM memorbit_records), (SELECT count(*) FROM memorbit_history)"


def test_sqlite_forgetting_leaves_no_old_versions_behind(tmp_path):
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path)) as memory:
        forget_everything(memory)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(COUNT_ROWS).fetchone() == (1, 1)


def test_postgres_forgetting_leaves_no_old_versions_behind(postgres_url):
    import psycopg

    with Memory(PostgresStore(postgres_url)) as memory:
        forget_everything(memory)
        # Also when updates and a forget run at the same time.
        for _ in range(20):
            added = memory.add("start", user_id="u1")
            with ThreadPoolExecutor(8) as pool:
                for i in range(12):
                    pool.submit(memory.update, added.id, user_id="u1", text=f"t{i}")
                pool.submit(memory.forget_user, user_id="u1")
            memory.forget_user(user_id="u1")
    with psycopg.connect(postgres_url) as db:
        assert db.execute(COUNT_ROWS).fetchone() == (1, 1)


def test_errors_from_a_python_store_reach_the_caller():
    class Broken(example_store()):
        def insert(self, record):
            raise ConnectionError("database is down")

        def recent(self, scope, limit):
            return ["not a record"]

    memory = Memory(Broken())
    with pytest.raises(ConnectionError, match="database is down"):
        memory.add("x", user_id="u1")
    with pytest.raises(AttributeError):
        memory.recent(user_id="u1")


def test_a_python_store_can_search_with_its_own_index_and_is_closed_once():
    class Own(example_store()):
        closed = 0

        def search(self, scope, query, embedding, limit):
            assert (query, embedding, limit) == ("anything", None, 3)
            return [SearchResult(self.recent(scope, 1)[0], 0.5)]

        def close(self):
            self.closed += 1

    store = Own()
    with Memory(store) as memory:
        memory.add("only", user_id="u1")
        (found,) = memory.search("anything", user_id="u1", limit=3)
        assert (found.record.text, found.score) == ("only", 0.5)
        memory.close()
    assert store.closed == 1


def test_other_objects_are_not_stores():
    with pytest.raises(TypeError, match="not dict"):
        Memory({})


def example_store():
    return runpy.run_path(str(ROOT / "examples" / "custom_store.py"))["DictStore"]
