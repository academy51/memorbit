"""Databases made by an older memorbit are upgraded when they are opened."""

import ast
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from conftest import mysql_connect, mysql_database

from memorbit import Memory, MySQLStore, PostgresStore, SQLiteStore, StorageError

ROOT = Path(__file__).parent.parent
VERSION = 4
OLD_ROWS = """
INSERT INTO memorbit_records
    (id, user_id, agent_id, text, metadata, created_at, updated_at, version, valid_from)
VALUES
    ('m1', 'sam', NULL, 'Allergic to all nuts', '{"b": 1, "a": 2}', TIME1, TIME2, 2, TIME2),
    ('m2', 'Sam', 'support', 'Prefers short answers', '{}', TIME1, TIME1, 1, TIME1);
INSERT INTO memorbit_history
    (id, version, text, metadata, updated_at, valid_from, valid_to)
VALUES ('m1', 1, 'Allergic to peanuts', '{}', TIME1, TIME1, TIME2);
"""


class Database:
    def __init__(self, name, connect, open_store, old_tables, times):
        self.name, self.connect, self.open_store = name, connect, open_store
        self.old_tables, self.times = old_tables, times

    def run(self, sql):
        if self.name == "sqlite":
            # In a process of its own: Python's SQLite and memorbit's don't see each
            # other's locks within one.
            code = "import sqlite3, sys; db = sqlite3.connect(sys.argv[1]);"
            code += "print(db.execute(sys.argv[2]).fetchall()); db.commit()"
            command = [sys.executable, "-c", code, self.path, sql]
            done = subprocess.run(command, check=True, capture_output=True, text=True)
            return ast.literal_eval(done.stdout)
        with closing(self.connect()) as db:
            cursor = db.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall() if cursor.description else []
            db.commit()
            return [tuple(row) for row in rows]

    def make_old(self):
        rows = OLD_ROWS
        for name, time in self.times.items():
            rows = rows.replace(name, f"'{time}'")
        with closing(self.connect()) as db:
            if self.name == "sqlite":
                db.executescript(self.old_tables + rows)
            elif self.name == "postgres":
                db.execute(self.old_tables + rows)
            else:
                for statement in (self.old_tables + rows).split(";\n")[:-1]:
                    db.cursor().execute(statement)
            db.commit()


@pytest.fixture(params=["sqlite", "postgres", "mysql", "mariadb"])
def database(request, tmp_path):
    iso = {"TIME1": "2026-12-27T10:00:00.000001Z", "TIME2": "2026-12-27T11:00:00.000000Z"}
    if request.param == "sqlite":
        path = tmp_path / "memory.db"
        old = (ROOT / "tests" / "old_tables" / "sqlite.sql").read_text()
        database = Database(
            "sqlite", lambda: sqlite3.connect(path), lambda: SQLiteStore(path), old, iso
        )
        database.path = path
        yield database
    elif request.param == "postgres":
        url = request.getfixturevalue("postgres_url")
        import psycopg

        old = (ROOT / "core" / "src" / "stores" / "postgres.sql").read_text()
        yield Database(
            "postgres",
            lambda: psycopg.connect(url),
            lambda **options: PostgresStore(url, **options),
            old,
            iso,
        )
    else:
        old = (ROOT / "tests" / "old_tables" / "mysql.sql").read_text()
        times = {name: time.replace("T", " ").rstrip("Z") for name, time in iso.items()}
        with mysql_database(request.param) as url:
            yield Database(
                "mysql",
                lambda: mysql_connect(url),
                lambda **options: MySQLStore(url, **options),
                old,
                times,
            )


def test_old_memories_survive_an_upgrade(database):
    database.make_old()
    with Memory(database.open_store(), keep_sources=True) as memory:
        (sams,) = memory.recent(user_id="sam")
        assert (sams.id, sams.version, list(sams.metadata)) == ("m1", 2, ["b", "a"])
        history = memory.history("m1", user_id="sam")
        assert [r.text for r in history] == ["Allergic to all nuts", "Allergic to peanuts"]
        found = memory.search("which nuts?", user_id="sam")
        assert [r.record.id for r in found] == ["m1"]
        assert memory.search("short answers", user_id="Sam") == []
        (found,) = memory.search("short answers", user_id="Sam", agent_id="support")
        assert found.record.id == "m2"

        added = memory.add("Has a dog", user_id="sam", source="My dog is ill")
        assert memory.get(added.id, user_id="sam").source == "My dog is ill"
        memory.update("m1", user_id="sam", text="Allergic to cashews")
        assert len(memory.history("m1", user_id="sam")) == 3
        assert memory.forget_user(user_id="sam") == 2
        assert memory.forget_user(user_id="Sam") == 1


def test_each_upgrade_runs_once(database):
    versions = "SELECT version, upgraded_at FROM memorbit_upgrades ORDER BY version"
    database.make_old()
    database.open_store().close()
    first = database.run(versions)
    assert [version for version, _ in first] == list(range(1, VERSION + 1))
    database.open_store().close()
    assert database.run(versions) == first


def test_a_database_from_a_newer_memorbit_is_refused(database):
    database.open_store().close()
    database.run("UPDATE memorbit_upgrades SET version = 999 WHERE version = 1")
    with pytest.raises(StorageError, match="newer memorbit"):
        database.open_store()


def test_nothing_changes_without_permission(database):
    if database.name == "sqlite":
        pytest.skip("SQLite has no such option")
    database.make_old()
    with pytest.raises(StorageError, match="create_table"):
        database.open_store(create_table=False)
    with pytest.raises(Exception, match="memorbit_upgrades"):
        database.run("SELECT version FROM memorbit_upgrades")
    database.open_store().close()
    database.open_store(create_table=False).close()


def test_search_sees_what_an_older_memorbit_still_writes(database):
    """Its processes may keep running for a while after the upgrade."""
    with Memory(database.open_store()) as memory:
        added = memory.add("Has a dog", user_id="sam")
        assert memory.search("dog", user_id="sam")
        time = database.times["TIME1"]
        database.run(
            f"""INSERT INTO memorbit_records (id, user_id, agent_id, text, metadata, created_at,
                                              updated_at, version, valid_from)
                VALUES ('m3', 'sam', NULL, 'Likes tea', '{{}}', '{time}', '{time}', 1, '{time}')"""
        )
        database.run(
            f"UPDATE memorbit_records SET text = 'Has a cat', version = 2 WHERE id = '{added.id}'"
        )
        for query, texts in {"tea": ["Likes tea"], "cat": ["Has a cat"], "dog": []}.items():
            found = memory.search(query, user_id="sam")
            assert [result.record.text for result in found] == texts
        database.run("DELETE FROM memorbit_records WHERE id = 'm3'")
        assert memory.search("tea", user_id="sam") == []


def test_words_split_by_an_older_memorbit_are_split_again(database):
    """Older ones save the record's version alone in "indexed", and other words."""
    with Memory(database.open_store()) as memory:
        for i in range(3):
            memory.add(f"Has {i} dogs", user_id="sam", agent_id="a" if i else None)
        expected = memory.search("dog", user_id="sam", agent_id="a")
        assert len(expected) == 3
        database.run("UPDATE memorbit_records SET indexed = version")
        if database.name == "postgres":
            database.run("UPDATE memorbit_records SET words = '{1,2,3}', word_count = 9")
        else:
            database.run("UPDATE memorbit_words SET word = word + 1")
            database.run("UPDATE memorbit_sketches SET words = 9")
        assert memory.search("dog", user_id="sam", agent_id="a") == expected


def test_an_upgrade_that_was_cut_short_runs_again(database):
    """MySQL cannot undo changes to tables. The others never get into this state."""
    if database.name != "mysql":
        pytest.skip("only for MySQL and MariaDB")
    database.make_old()
    database.open_store().close()
    database.run(f"DELETE FROM memorbit_upgrades WHERE version = {VERSION}")
    with Memory(database.open_store()) as memory:
        assert len(memory.search("nuts", user_id="sam")) == 1


def test_processes_that_start_together_upgrade_once(database):
    database.make_old()
    with ThreadPoolExecutor(8) as pool:
        for store in pool.map(lambda _: database.open_store(), range(8)):
            store.close()
    assert database.run("SELECT count(*) FROM memorbit_upgrades") == [(VERSION,)]
