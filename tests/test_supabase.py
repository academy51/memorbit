"""The Supabase migrations, on a Postgres server made to look like Supabase.

Needs pgvector, the right to create databases, and Supabase's roles:
CREATE ROLE anon NOLOGIN; CREATE ROLE authenticated NOLOGIN;
"""

import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import POSTGRES_URL

from memorbit import InMemoryStore, Memory, PostgresStore

ROOT = Path(__file__).parent.parent
MIGRATIONS = sorted((ROOT / "supabase" / "migrations").glob("*.sql"))
SIZE = 8

# What a Supabase project has before memorbit is added.
SUPABASE = """
CREATE SCHEMA extensions;
CREATE SCHEMA auth;
CREATE TABLE auth.users (id UUID PRIMARY KEY);
CREATE FUNCTION auth.uid() RETURNS UUID LANGUAGE sql STABLE AS $$
    SELECT (nullif(current_setting('request.jwt.claims', true), '')::json ->> 'sub')::uuid
$$;
GRANT USAGE ON SCHEMA public, extensions, auth TO anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON FUNCTIONS TO anon, authenticated;
"""


def test_migrations_make_the_same_tables_as_memorbit():
    """Each SQL file that PostgresStore runs is also a migration, in the same order."""
    ours = [
        (ROOT / "core" / "src" / "stores" / name).read_text()
        for name in (
            "postgres.sql",
            "postgres_upgrades.sql",
            "postgres_search_index.sql",
            "postgres_expiry.sql",
            "postgres_word_rules_2.sql",
        )
    ]
    assert [text for text in map(Path.read_text, MIGRATIONS) if text in ours] == ours


@pytest.fixture(scope="module")
def url():
    if not POSTGRES_URL:
        pytest.skip("set MEMORBIT_TEST_POSTGRES to a connection string to run this")
    import psycopg
    from psycopg.conninfo import make_conninfo

    with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
        roles = "SELECT count(*) FROM pg_roles WHERE rolname IN ('anon', 'authenticated')"
        if admin.execute(roles).fetchone() != (2,):
            pytest.skip("this server has no anon and authenticated roles")
        vector = "SELECT FROM pg_available_extensions WHERE name = 'vector'"
        if not admin.execute(vector).fetchall():
            pytest.skip("this server has no pgvector")
        name = f"memorbit_test_{uuid.uuid4().hex}"
        admin.execute(f"CREATE DATABASE {name}")
        try:
            url = make_conninfo(POSTGRES_URL, dbname=name)
            with psycopg.connect(url, autocommit=True) as db:
                db.execute(SUPABASE)
                for migration in MIGRATIONS:
                    db.execute(migration.read_text())
            yield url
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


class Project:
    """A server that uses memorbit, and apps that sign in as a user."""

    def __init__(self, url, db):
        self.db = db
        self.memory = Memory(PostgresStore(url, create_table=False), embedder=embed)

    def new_user(self):
        id = str(uuid.uuid4())
        self.db.execute("INSERT INTO auth.users VALUES (%s)", (id,))
        return id

    def run_as(self, user, sql, *params, role="authenticated"):
        with self.db.transaction():
            self.db.execute(f"SET LOCAL ROLE {role}")
            claims = json.dumps({"sub": user} if user else {})
            self.db.execute("SELECT set_config('request.jwt.claims', %s, true)", (claims,))
            cursor = self.db.execute(sql, params)
            return cursor.fetchall() if cursor.description else cursor.rowcount

    def search(self, user, query, embedding=None, agent=None, limit=5):
        sql = "SELECT text FROM memorbit_search(%s, %s::real[], %s, %s)"
        return [text for (text,) in self.run_as(user, sql, query, embedding, agent, limit)]


@pytest.fixture
def project(url):
    import psycopg

    with psycopg.connect(url, autocommit=True) as db:
        project = Project(url, db)
        yield project
        project.memory.close()


def in_an_hour():
    return datetime.now(timezone.utc) + timedelta(hours=1)


def embed(text):
    """A toy embedder where food and travel point in different directions."""
    vector = [0.001] * SIZE
    vector[0 if any(w in text for w in ("sushi", "dinner", "pizza")) else 1] = 1.0
    return vector


def test_users_reach_only_their_own_memories(project):
    ann, ben = project.new_user(), project.new_user()
    mine = project.memory.add("pizza", user_id=ann)
    project.memory.update(mine.id, user_id=ann, text="pizza with olives")
    theirs = project.memory.add("pizza secret", user_id=ben)
    project.memory.update(theirs.id, user_id=ben, text="pizza secret two")

    for table, texts in {
        "memorbit_records": [("pizza with olives",)],
        "memorbit_history": [("pizza",)],
    }.items():
        assert project.run_as(ann, f"SELECT text FROM {table}") == texts
    assert project.search(ann, "pizza", embed("pizza")) == ["pizza with olives"]

    assert project.run_as(ann, "DELETE FROM memorbit_records WHERE id = %s", theirs.id) == 0
    assert project.run_as(ann, "DELETE FROM memorbit_records WHERE id = %s", mine.id) == 1
    assert project.memory.history(mine.id, user_id=ann) == []
    assert len(project.memory.history(theirs.id, user_id=ben)) == 2


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO memorbit_records SELECT * FROM memorbit_records",
        "UPDATE memorbit_records SET text = 'x'",
        "DELETE FROM memorbit_history",
        "SELECT * FROM memorbit_embedding",
    ],
)
def test_users_cannot_write_around_memorbit(project, sql):
    from psycopg.errors import InsufficientPrivilege

    with pytest.raises(InsufficientPrivilege):
        project.run_as(project.new_user(), sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM memorbit_records",
        "SELECT * FROM memorbit_history",
        "SELECT * FROM memorbit_search('x')",
    ],
)
def test_visitors_who_are_not_signed_in_get_nothing(project, sql):
    from psycopg.errors import InsufficientPrivilege

    with pytest.raises(InsufficientPrivilege):
        project.run_as(None, sql, role="anon")


def test_expired_memories_are_hidden(project):
    user = project.new_user()
    kept = project.memory.add("pizza", user_id=user, expires_at=in_an_hour())
    expired = project.memory.add("pizza today", user_id=user)
    project.memory.update(expired.id, user_id=user, text="pizza tonight")
    project.db.execute(
        "UPDATE memorbit_records SET expires_at = now() WHERE id = %s", (expired.id,)
    )
    assert project.run_as(user, "SELECT id FROM memorbit_records") == [(kept.id,)]
    assert project.run_as(user, "SELECT text FROM memorbit_history") == []
    assert project.search(user, "pizza", embed("pizza")) == ["pizza"]
    assert project.search(user, "pizza", limit=1) == ["pizza"]
    assert project.memory.forget_expired() == 1


def test_a_token_without_a_user_finds_nothing(project):
    project.memory.add("pizza", user_id=project.new_user())
    assert project.search(None, "pizza", embed("pizza")) == []


def test_search_uses_words_and_meaning(project):
    user = project.new_user()
    for text in ("loves sushi", "flight to Paris", "My dogs are called Rex and Max"):
        project.memory.add(text, user_id=user)
    assert project.search(user, "What is my dog called?") == ["My dogs are called Rex and Max"]
    assert project.search(user, "dinner") == []
    assert project.search(user, "dinner", embed("dinner"))[0] == "loves sushi"
    assert len(project.search(user, "dinner", embed("dinner"), limit=2)) == 2
    assert project.search(user, "' | !) what is the", None) == []


def test_search_keeps_agents_apart(project):
    user = project.new_user()
    for text, agent in {"pizza shared": None, "pizza one": "a1", "pizza two": "a2"}.items():
        project.memory.add(text, user_id=user, agent_id=agent)
    assert project.search(user, "pizza") == ["pizza shared"]
    found = project.search(user, "pizza", embed("pizza"), agent="a1")
    assert set(found) == {"pizza shared", "pizza one"}


def test_search_finds_a_small_user_among_many_closer_memories(project):
    """An index over all users would stop before it reached this one."""
    crowd, user = project.new_user(), project.new_user()
    project.db.execute(
        """INSERT INTO memorbit_records
               (id, user_id, text, metadata, embedding, created_at, updated_at, version, valid_from)
           SELECT gen_random_uuid()::text, %s, 'x', '{}', %s::real[] || (random() / 100)::real,
                  now(), now(), 1, now()
           FROM generate_series(1, 1500)""",
        (crowd, embed("dinner")[:-1]),
    )
    for i in range(5):
        project.memory.add(f"flight {i}", user_id=user)
    assert len(project.search(user, "dinner", embed("dinner"))) == 5


@pytest.mark.parametrize("size", [SIZE, 300])
def test_the_server_finds_the_same_with_pgvector(url, size):
    """PostgresStore compares embeddings in the database when it has pgvector, as
    here. The databases of the other tests don't."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    def embed_length(text):
        return [0.0 if text == "zero" else math.sin(len(text) * i + 1) for i in range(size)]

    schema = f"pgvector_{size}"
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {schema}")
    results = []
    postgres = PostgresStore(make_conninfo(url, options=f"-c search_path={schema}"))
    for store in (postgres, InMemoryStore()):
        Memory(store).add("a red cup without embedding", user_id="u1")
        with Memory(store, embedder=embed_length) as memory:
            for i in range(30):
                text = ["zero", "tea", "red tea", "a red dog", "blue", "nothing alike"][i % 6]
                memory.add(text, user_id="u1", metadata={"i": i})
            for query in ("red dog", "red", "zero", "xyz"):
                for limit in (3, 100):
                    for found in memory.search(query, user_id="u1", limit=limit):
                        key = (query, limit, found.record.text, found.record.metadata.get("i"))
                        results.append((store, key, found.score))
    ours = [(key, pytest.approx(score, abs=1e-5)) for store, key, score in results if store is postgres]
    assert ours == [(key, score) for store, key, score in results if store is not postgres]
    assert len(ours) > 80


def test_deleting_a_user_deletes_their_memories(project):
    user = project.new_user()
    added = project.memory.add("old", user_id=user, agent_id="a1")
    project.memory.update(added.id, user_id=user, agent_id="a1", text="new")
    project.db.execute("DELETE FROM auth.users WHERE id = %s", (user,))
    assert project.memory.history(added.id, user_id=user, agent_id="a1") == []
