"""Behaviour that belongs to one backend, or to no backend."""

import runpy
import sqlite3
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from conftest import first_key, mysql_connect

from memorbit import (
    Memory,
    MongoDBStore,
    MySQLStore,
    PostgresStore,
    RedisStore,
    SearchResult,
    SQLiteStore,
    StorageError,
)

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


def test_mysql_survives_reopening(mysql_url):
    with Memory(MySQLStore(mysql_url)) as memory:
        memory.add("persisted", user_id="u1")
    with Memory(MySQLStore(mysql_url, create_table=False)) as memory:
        assert [r.text for r in memory.recent(user_id="u1")] == ["persisted"]


def test_mysql_stores_can_start_together(mysql_url):
    with ThreadPoolExecutor(8) as pool:
        for store in pool.map(lambda _: MySQLStore(mysql_url), range(8)):
            store.close()


def test_mysql_refuses_ids_it_would_have_to_cut(mysql_url):
    longest = "é" * 255
    with Memory(MySQLStore(mysql_url)) as memory:
        memory.add("fits", user_id=longest, agent_id=longest)
        assert len(memory.recent(user_id=longest, agent_id=longest)) == 1
        with pytest.raises(ValueError, match="user_id must not be longer than 255"):
            memory.add("x", user_id=longest + "x")
        with pytest.raises(ValueError, match="agent_id must not be longer than 255"):
            memory.add("x", user_id="u1", agent_id=longest + "x")
        assert memory.recent(user_id=longest + "x") == []


def test_mysql_keeps_text_longer_than_a_text_column(mysql_url):
    text = "long " * 50_000
    with Memory(MySQLStore(mysql_url)) as memory:
        added = memory.add(text, user_id="u1", metadata={"copy": text})
        assert memory.get(added.id, user_id="u1") == added


def test_mysql_tries_again_after_a_deadlock(mysql_url):
    with (
        ThreadPoolExecutor(1) as pool,
        Memory(MySQLStore(mysql_url)) as memory,
        mysql_connect(mysql_url) as db,
        db.cursor() as other,
    ):
        # In this order by time and by id, so the server deletes the first one first
        # whichever index it uses.
        first = memory.add("first", user_id="u1")
        second = memory.add("second", user_id="u1")
        while second.id < first.id:
            memory.forget(second.id, user_id="u1")
            second = memory.add("second", user_id="u1")

        lock = "UPDATE memorbit_records SET version = version + 1 WHERE id = %s"
        other.execute("CREATE TABLE filler (id INTEGER) ENGINE = InnoDB")
        db.begin()
        # The server undoes the smaller transaction, so make this the larger one.
        other.executemany("INSERT INTO filler VALUES (%s)", [(i,) for i in range(100)])
        other.execute(lock, (second.id,))
        forgotten = pool.submit(memory.forget_user, user_id="u1")
        time.sleep(0.5)  # It has deleted the first memory and waits for the second.
        other.execute(lock, (first.id,))
        db.commit()
        assert forgotten.result() == 2


def test_mysql_connection_failures_say_why(mysql_url):
    parts = urlsplit(mysql_url)
    wrong = parts._replace(netloc=f"{parts.username}:wrong@{parts.hostname}:{parts.port or 3306}")
    with pytest.raises(StorageError, match="Access denied"):
        MySQLStore(wrong.geturl())
    with pytest.raises(ValueError, match="max_connections"):
        MySQLStore(mysql_url, max_connections=0)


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
            for table in ("memorbit_records", "memorbit_history", "memorbit_upgrades"):
                db.execute(f"GRANT ALL ON {table} TO anon")
                assert db.execute(f"SELECT count(*) > 0 FROM {table}").fetchone() == (True,)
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
COUNT_INDEX = "SELECT (SELECT count(*) FROM memorbit_words), (SELECT count(*) FROM memorbit_sketches)"


def test_sqlite_forgetting_leaves_no_old_versions_behind(tmp_path):
    path = tmp_path / "memory.db"
    with Memory(SQLiteStore(path)) as memory:
        forget_everything(memory)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(COUNT_ROWS).fetchone() == (1, 1)
        assert db.execute(COUNT_INDEX).fetchone() == (1, 1)


def forget_during_updates(memory):
    """Leaves nothing behind for u1, even when updates and a forget overlap."""
    for _ in range(20):
        added = memory.add("start", user_id="u1")
        with ThreadPoolExecutor(8) as pool:
            work = [
                pool.submit(memory.update, added.id, user_id="u1", text=f"t{i}") for i in range(12)
            ]
            work.append(pool.submit(memory.forget_user, user_id="u1"))
        for done in work:
            done.result()
        memory.forget_user(user_id="u1")


def test_postgres_forgetting_leaves_no_old_versions_behind(postgres_url):
    import psycopg

    with Memory(PostgresStore(postgres_url)) as memory:
        forget_everything(memory)
        forget_during_updates(memory)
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


def test_mysql_forgetting_leaves_no_old_versions_behind(mysql_url):
    with Memory(MySQLStore(mysql_url)) as memory:
        forget_everything(memory)
        forget_during_updates(memory)
    with mysql_connect(mysql_url) as db, db.cursor() as cursor:
        cursor.execute(COUNT_ROWS)
        assert cursor.fetchone() == (1, 1)
        cursor.execute(COUNT_INDEX)
        assert cursor.fetchone() == (1, 1)


def test_redis_forgetting_leaves_no_keys_behind(redis_keys):
    url, client, prefix = redis_keys
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        forget_everything(memory)
        forget_during_updates(memory)
    store = f"{{{prefix}}}:"
    kept = store + "user:u2:"
    assert set(client.scan_iter(f"{store}*")) == {
        key.encode()
        for key in (
            kept + "records",
            kept + "index",
            kept + "history",
            kept + "words",
            kept + "members",
            kept + "indexed",
            store + "ids",
        )
    }
    assert client.hlen(kept + "records") == client.hlen(kept + "history") == 1
    assert client.hlen(kept + "indexed") == client.hlen(kept + "members") == 1
    # One for each word of the current text, one for the memory itself, and the
    # number for the next memory.
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        (record,) = memory.recent(user_id="u2")
    assert client.hlen(kept + "words") == len(set(record.text.split())) + 2
    assert client.scard(store + "ids") == 1


@pytest.mark.parametrize("size", [0, 300])
def test_redis_indexes_memories_from_before_the_index(redis_keys, size):
    url, client, prefix = redis_keys
    embedder = (lambda text: [float(len(text) + i) for i in range(size)]) if size else None
    with Memory(RedisStore(url, key_prefix=prefix), embedder=embedder) as memory:
        for i in range(250):
            memory.add(f"dog {i}", user_id="u1", agent_id="a1" if i % 2 else None)
        gone = memory.add("dog gone", user_id="u1")
        soon = datetime.now(timezone.utc) + timedelta(seconds=2)
        brief = memory.add("dog brief", user_id="u1", expires_at=soon)
        expected = memory.search("dog 7", user_id="u1", agent_id="a1", limit=300)
        user = f"{{{prefix}}}:user:u1:"
        index = [user + key for key in ("words", "members", "sketches", "indexed", "ends")]
        client.delete(*index)
        assert memory.search("dog 7", user_id="u1", agent_id="a1", limit=300) == expected
        assert client.hlen(user + "members") == 252
        # An older memorbit does not know that it has to remove this too.
        client.hdel(user + "records", gone.id)
        found = memory.search("gone", user_id="u1", limit=300)
        assert gone.id not in [result.record.id for result in found]
        assert client.hlen(user + "members") == client.hlen(user + "indexed") == 251
        time.sleep(max(0, (soon - datetime.now(timezone.utc)).total_seconds()))
        found = memory.search("dog brief", user_id="u1", limit=300)
        assert brief.id not in [result.record.id for result in found]
        assert len(found) == 125


def test_redis_splits_words_again_that_an_older_memorbit_has_split(redis_keys):
    url, client, prefix = redis_keys
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        added = [
            memory.add(f"dogs {i}", user_id="u1", agent_id="a1" if i % 2 else None).id
            for i in range(10)
        ]
        expected = memory.search("dog 7", user_id="u1", agent_id="a1")
        user = f"{{{prefix}}}:user:u1:"
        # Give each memory the entry that the older one made, with no words in it.
        client.delete(user + "words")
        for number, id in enumerate(added):
            key = struct.pack(">q", first_key("u1", "a1" if number % 2 else None))
            packed = struct.pack(">I", number)
            client.hset(user + "indexed", id, packed + key)
            postings = client.hget(user + "words", key + bytes(4)) or b""
            client.hset(user + "words", key + bytes(4), postings + packed + struct.pack(">I", 2))
        client.hset(user + "words", "next", len(added))
        assert memory.search("dog 7", user_id="u1", agent_id="a1") == expected
        for id in added:
            assert client.hstrlen(user + "indexed", id) == 4 + 3 * 8


def test_redis_index_stays_right_over_many_changes(redis_keys):
    url, client, prefix = redis_keys
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        # More than one block of 1,024 memories.
        ids = [memory.add(f"dog {i} dog", user_id="u1").id for i in range(1100)]
        for i in range(0, 1100, 3):
            memory.update(ids[i], user_id="u1", text=f"cat {i}")
        for i in range(1, 1100, 3):
            assert memory.forget(ids[i], user_id="u1")

        def found(query):
            return {r.record.text for r in memory.search(query, user_id="u1", limit=2000)}

        assert found("dog") == {f"dog {i} dog" for i in range(2, 1100, 3)}
        assert found("cat") == {f"cat {i}" for i in range(0, 1100, 3)}
        assert found("1090") == set()
        assert found("1091") == {"dog 1091 dog"}
        for i in (i for i in range(1100) if i % 3 != 1):
            assert memory.forget(ids[i], user_id="u1")
    assert list(client.scan_iter(f"{{{prefix}}}:*")) == []


def test_redis_user_ids_cannot_reach_other_keys(redis_keys):
    url, _, prefix = redis_keys
    users = ["a", "a}", "{a}", "a:records", "a}:records", "a:user:a", "*"]
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        for user in users:
            memory.add(user, user_id=user)
        for user in users:
            assert [r.text for r in memory.recent(user_id=user)] == [user]
            assert memory.forget_user(user_id=user) == 1


def test_redis_prefixes_keep_stores_apart(redis_keys):
    url, _, prefix = redis_keys
    one = Memory(RedisStore(url, key_prefix=f"{prefix}:1"), embedder=lambda text: [1.0])
    two = Memory(RedisStore(url, key_prefix=f"{prefix}:2"), embedder=lambda text: [1.0, 2.0])
    with one, two:
        one.add("x", user_id="u1")
        two.add("y", user_id="u1")
        assert [r.text for r in one.recent(user_id="u1")] == ["x"]


def test_redis_returns_more_records_than_one_batch(redis_keys):
    url, _, prefix = redis_keys
    with Memory(RedisStore(url, key_prefix=prefix)) as memory:
        for i in range(450):
            memory.add(f"m{i}", user_id="u1", agent_id="a1" if i % 2 else None)
        assert [r.text for r in memory.recent(user_id="u1", agent_id="a1")] == [
            f"m{i}" for i in reversed(range(450))
        ]
        assert [r.text for r in memory.recent(user_id="u1", limit=2)] == ["m448", "m446"]


def test_redis_connection_failures_say_why(redis_keys, tmp_path):
    url, _, _ = redis_keys
    with pytest.raises(ValueError, match="max_connections"):
        RedisStore(url, max_connections=0)
    with pytest.raises(ValueError, match="rediss://"):
        RedisStore("redis://localhost", ssl_root_cert=tmp_path / "ca.pem")
    with pytest.raises(StorageError, match="refused"):
        RedisStore("redis://127.0.0.1:1")


def test_mongodb_survives_reopening(mongodb_url):
    with Memory(MongoDBStore(mongodb_url)) as memory:
        memory.add("persisted", user_id="u1")
    with Memory(MongoDBStore(mongodb_url, create_index=False)) as memory:
        assert [r.text for r in memory.recent(user_id="u1")] == ["persisted"]


def test_mongodb_forgetting_leaves_no_old_versions_behind(mongodb_url):
    import pymongo

    with Memory(MongoDBStore(mongodb_url)) as memory:
        forget_everything(memory)
        forget_during_updates(memory)
    with pymongo.MongoClient(mongodb_url) as client:
        (kept,) = client.get_default_database().memorbit_records.find()
        assert (kept["user_id"], len(kept["history"])) == ("u2", 1)


def test_mongodb_indexes_memories_from_before_the_index(mongodb_url):
    import pymongo

    def embedder(text):
        return [float(len(text) + i) for i in range(300)]

    with (
        Memory(MongoDBStore(mongodb_url), embedder=embedder) as memory,
        pymongo.MongoClient(mongodb_url) as client,
    ):
        for i in range(20):
            memory.add(f"dog {i}", user_id="u1", agent_id="a1" if i % 2 else None)
        soon = datetime.now(timezone.utc) + timedelta(seconds=2)
        memory.add("dog brief", user_id="u1", expires_at=soon)
        expected = memory.search("dog 7", user_id="u1", agent_id="a1", limit=30)
        records = client.get_default_database().memorbit_records
        fields = ("scope", "words", "word_count", "sketch", "found_until")
        saved = list(records.find())
        records.update_many({}, {"$unset": dict.fromkeys(fields, "")})
        assert memory.search("dog 7", user_id="u1", agent_id="a1", limit=30) == expected
        by_id = {doc["_id"]: doc for doc in records.find()}
        for doc in saved:
            assert doc["scope"] == by_id[doc["_id"]]["scope"]
            assert doc["sketch"] == by_id[doc["_id"]]["sketch"]
            assert sorted(w["key"] for w in doc["words"]) == sorted(
                w["key"] for w in by_id[doc["_id"]]["words"]
            )
        time.sleep(max(0, (soon - datetime.now(timezone.utc)).total_seconds()))
        assert len(memory.search("dog brief", user_id="u1", agent_id="a1", limit=30)) == 20


def test_mongodb_splits_words_again_that_an_older_memorbit_has_split(mongodb_url):
    import pymongo

    with (
        Memory(MongoDBStore(mongodb_url)) as memory,
        pymongo.MongoClient(mongodb_url) as client,
    ):
        for i in range(10):
            memory.add(f"dogs {i}", user_id="u1", agent_id="a1" if i % 2 else None)
        expected = memory.search("dog 7", user_id="u1", agent_id="a1")
        records = client.get_default_database().memorbit_records
        for agent_id in (None, "a1"):
            old = {"scope": first_key("u1", agent_id), "words": [], "word_count": 9}
            records.update_many({"agent_id": agent_id}, {"$set": old})
        assert memory.search("dog 7", user_id="u1", agent_id="a1") == expected


def test_mongodb_searches_do_not_read_every_memory(mongodb_url):
    import pymongo

    with (
        Memory(MongoDBStore(mongodb_url)) as memory,
        pymongo.MongoClient(mongodb_url) as client,
    ):
        for i in range(50):
            memory.add(f"dog {i}", user_id="u1")
        database = client.get_default_database()
        database.command("profile", 2)
        assert len(memory.search("dog 7", user_id="u1", limit=3)) == 3
        database.command("profile", 0)
        read = [
            entry["docsExamined"]
            for entry in database["system.profile"].find({"ns": f"{database.name}.memorbit_records"})
        ]
        assert sum(read) == 3


def test_mongodb_without_the_index_says_so(mongodb_url):
    with pytest.raises(StorageError, match="create_index"):
        MongoDBStore(mongodb_url, create_index=False)


def test_mongodb_keeps_metadata_changed_during_a_text_update(mongodb_url):
    with Memory(MongoDBStore(mongodb_url)) as memory, ThreadPoolExecutor(8) as pool:
        for _ in range(10):
            added = memory.add("start", user_id="u1")
            work = [
                pool.submit(memory.update, added.id, user_id="u1", text=f"t{i}") for i in range(8)
            ]
            work.append(pool.submit(memory.update, added.id, user_id="u1", metadata={"k": "v"}))
            for done in work:
                done.result()
            assert memory.get(added.id, user_id="u1").metadata == {"k": "v"}


def test_mongodb_reports_a_history_that_no_longer_fits(mongodb_url):
    with Memory(MongoDBStore(mongodb_url)) as memory:
        added = memory.add("a" * 7_000_000, user_id="u1")
        memory.update(added.id, user_id="u1", text="b" * 7_000_000)
        with pytest.raises(StorageError):
            memory.update(added.id, user_id="u1", text="c" * 7_000_000)
        assert memory.get(added.id, user_id="u1").text == "b" * 7_000_000
        assert len(memory.history(added.id, user_id="u1")) == 2


def test_mongodb_connection_failures_say_why(mongodb_url):
    with pytest.raises(ValueError, match="must name a database"):
        MongoDBStore("mongodb://localhost")
    with pytest.raises(ValueError, match="max_connections"):
        MongoDBStore(mongodb_url, max_connections=0)
    with pytest.raises(StorageError, match="refused"):
        MongoDBStore("mongodb://127.0.0.1:1/x?serverSelectionTimeoutMS=200")


def test_a_call_succeeds_even_if_expired_memories_cannot_be_deleted():
    class ReadOnly(example_store()):
        def delete_expired(self, now):
            raise PermissionError("read only")

    memory = Memory(ReadOnly())
    added = memory.add("Likes tea", user_id="u1")
    assert memory.recent(user_id="u1") == [added]
    with pytest.raises(PermissionError, match="read only"):
        memory.forget_expired()


def test_keep_expired_must_not_be_negative():
    with pytest.raises(ValueError, match="keep_expired"):
        Memory(keep_expired=timedelta(days=-1))
