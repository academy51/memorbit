"""Databases made by an older memorbit are upgraded when they are opened."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from conftest import mysql_connect, mysql_database

from memorbit import Memory, MySQLStore, PostgresStore, SQLiteStore, StorageError

ROOT = Path(__file__).parent.parent
VERSION = 1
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
        yield Database(
            "sqlite", lambda: sqlite3.connect(path), lambda: SQLiteStore(path), old, iso
        )
    elif request.param == "postgres":
        import psycopg

        url = request.getfixturevalue("postgres_url")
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


def test_processes_that_start_together_upgrade_once(database):
    database.make_old()
    with ThreadPoolExecutor(8) as pool:
        for store in pool.map(lambda _: database.open_store(), range(8)):
            store.close()
    assert database.run("SELECT count(*) FROM memorbit_upgrades") == [(VERSION,)]
