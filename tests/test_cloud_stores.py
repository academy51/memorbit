"""What the shared tests don't cover for the search engines and cloud databases."""

import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from cloud_servers import CLOUD_SERVERS, ElasticsearchServer, OpenSearchServer

from memorbit import CustomStore, InMemoryStore, Memory, Scope, _search_engine
from memorbit._core import rank_records
from memorbit._versioned import utc_now


@pytest.fixture(params=CLOUD_SERVERS)
def server(request):
    return CLOUD_SERVERS[request.param]()


@pytest.fixture
def place(server):
    with server.place() as place:
        yield place


@pytest.fixture
def store(server, place):
    return server.open(place)


@pytest.fixture
def memory(store):
    return Memory(store)


def test_the_clients_are_optional():
    code = (
        "import sys, memorbit;"
        "assert not {'elasticsearch', 'opensearchpy', 'boto3', 'azure'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_taken_id_is_refused_for_everyone(store, memory):
    added = memory.add("Likes tea", user_id="u1")
    for user_id in ("u1", "u2"):
        with pytest.raises(ValueError, match="already exists"):
            store.insert(replace(added, user_id=user_id, text="Likes coffee"))
    assert memory.recent(user_id="u1") == [added]
    assert memory.recent(user_id="u2") == []


def test_only_one_of_many_inserts_gets_an_id(store):
    record = Memory(InMemoryStore()).add("x", user_id="u")

    def insert(i):
        try:
            store.insert(replace(record, user_id=f"u{i}"))
            return 1
        except ValueError:
            return 0

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(insert, range(16))) == 1
    assert sum(len(store.recent(Scope(f"u{i}", None), None)) for i in range(16)) == 1


def test_forgetting_leaves_nothing_behind(server, place, memory):
    for _ in range(2):
        added = memory.add("first secret", user_id="u1", agent_id="a1")
        for text in ("second secret", "third secret"):
            memory.update(added.id, user_id="u1", agent_id="a1", text=text)
    assert server.everything(place)
    assert memory.forget(added.id, user_id="u1", agent_id="a1")
    assert memory.forget_user(user_id="u1") == 1
    assert server.everything(place) == []


def test_search_engines_split_the_texts_of_an_older_memorbit(server, place):
    if not isinstance(server, (ElasticsearchServer, OpenSearchServer)):
        pytest.skip("only for Elasticsearch and OpenSearch")
    with pytest.MonkeyPatch.context() as patch:
        # An older memorbit knew nothing of these fields.
        old = {k: v for k, v in _search_engine._PROPERTIES.items() if not k.startswith("word")}
        patch.setattr(_search_engine, "_PROPERTIES", old)
        patch.setattr(_search_engine, "_word_fields", lambda text: {})
        patch.setattr(_search_engine, "_PAGE", 2)
        memory = Memory(server.open(place))
        for i in range(5):
            memory.add(f"dogs {i}", user_id="u1", agent_id="a1" if i % 2 else None)
    with pytest.raises(ValueError, match="create_index"):
        server.open(place, create=False)
    memory = Memory(server.open(place))
    assert len(memory.search("dog", user_id="u1", agent_id="a1")) == 5
    assert all("dog" in item["words"].split() for item in server.everything(place))
    assert len(Memory(server.open(place, create=False)).search("dog", user_id="u1")) == 3


def test_expired_memories_are_hidden_and_then_deleted(server, place, store, memory):
    def add(text, end, **scope):
        """A memory with one old version, saved with an end that may have passed."""
        added = memory.add("tea, at first", **scope)
        memory.update(added.id, text=text, **scope)
        record = replace(memory.get(added.id, **scope), id=uuid4().hex, expires_at=end)
        memory.forget(added.id, **scope)
        store.insert(record)
        return record

    now = datetime.now(timezone.utc)
    mine = {"user_id": "u1", "agent_id": "a1"}
    kept = add("tea for good", None, **mine)
    later = add("tea this year", now + timedelta(days=30), **mine)
    over = [add("tea tea", now - timedelta(seconds=i), user_id="u1", agent_id="a1") for i in range(20)]
    over += [add("tea", now - timedelta(days=1), user_id=f"other{i}") for i in range(20)]

    assert memory.get(over[0].id, **mine) is None
    assert memory.update(over[0].id, text="x", **mine) is None
    assert memory.history(over[0].id, **mine)[0] == over[0]
    assert memory.recent(**mine) == memory.recent(limit=5, **mine) == [later, kept]
    assert memory.recent(limit=1, **mine) == [later]
    assert {r.record.id for r in memory.search("tea", limit=2, **mine)} == {kept.id, later.id}

    # Forgetting still reaches them, and an extended one is not expired.
    assert memory.forget(over[0].id, **mine)
    memory.update(later.id, expires_at=now + timedelta(days=60), **mine)
    assert memory.forget_expired() == 39
    assert memory.forget_expired() == 0
    assert len(memory.recent(**mine)) == 2
    assert memory.update(later.id, expires_at=None, **mine).expires_at is None
    assert store.delete_expired(now + timedelta(days=90)) == 0
    assert memory.forget_user(user_id="u1") == 2
    assert server.everything(place) == []


def test_ids_are_compared_exactly(memory):
    names = ["sam", "Sam", "sam ", " sam", "sám", "sa\u0301m", "sam#x", "sam/x", "*", "日本", "a" * 500]
    for user_id in names:
        memory.add(user_id, user_id=user_id)
        memory.add(user_id, user_id="agents", agent_id=user_id)
    for user_id in names:
        assert [r.text for r in memory.recent(user_id=user_id)] == [user_id]
        assert [r.text for r in memory.recent(user_id="agents", agent_id=user_id)] == [user_id]
        assert [r.text for r in memory.recent(user_id=user_id, limit=5)] == [user_id]


@pytest.mark.parametrize("id", ["..", "a/b", "_search", "x?y=1", "a#b", "*", "x" * 3000])
def test_an_impossible_id_is_not_found(memory, id):
    assert memory.get(id, user_id="u1") is None
    assert memory.history(id, user_id="u1") == []
    assert memory.update(id, user_id="u1", text="x") is None
    assert memory.forget(id, user_id="u1") is False


def test_recent_reads_past_other_agents_and_pages(memory):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: memory.add("mine", user_id="u1", agent_id="a1"), range(3)))
        # About 2.5 MB. DynamoDB answers with at most 1 MB at a time.
        big = "word " * 5000
        list(pool.map(lambda i: memory.add(big, user_id="u1", agent_id="a2"), range(100)))
    mine = memory.recent(user_id="u1", agent_id="a1", limit=2)
    assert mine == memory.recent(user_id="u1", agent_id="a1")[:2]
    assert len(mine) == 2
    everything = memory.recent(user_id="u1", agent_id="a2")
    assert len(everything) == 100
    assert everything == sorted(everything, key=lambda r: r.created_at, reverse=True)


def test_search_finds_the_right_one_among_many(store):
    def embed(text):
        return [1.0, 0.0, 0.1] if "sushi" in text or "dinner" in text else [0.1, 1.0, 0.0]

    memory = Memory(store, embedder=embed)
    memory.add("loves sushi", user_id="u1")
    memory.add("the locker code is 4417", user_id="u1")
    with ThreadPoolExecutor(8) as pool:
        # Another user's better matches must not push this user's out.
        list(pool.map(lambda i: memory.add("dinner sushi", user_id="u2"), range(250)))
        list(pool.map(lambda i: memory.add(f"note {i} on code", user_id="u1"), range(250)))
    assert memory.search("dinner", user_id="u1", limit=1)[0].record.text == "loves sushi"
    found = memory.search("locker code", user_id="u1", limit=1)
    assert found[0].record.text == "the locker code is 4417"
    assert len(memory.search("dinner", user_id="u2", limit=240)) == 240
    assert memory.forget_user(user_id="u2") == 250


def test_a_vector_of_zeros_is_kept(store):
    memory = Memory(store, embedder=lambda text: [0.0, 0.0])
    added = memory.add("blank", user_id="u1")
    assert memory.get(added.id, user_id="u1").embedding == [0.0, 0.0]
    assert [r.record.id for r in memory.search("blank", user_id="u1")] == [added.id]


def test_updates_and_a_delete_at_the_same_time(server, place, memory):
    added = memory.add("start", user_id="u1")

    def change(i):
        if i == 10:
            return memory.forget(added.id, user_id="u1")
        return memory.update(added.id, user_id="u1", text=f"t{i}")

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(change, range(30)))[10] is True
    assert server.everything(place) == []


def test_a_memory_that_is_too_big_changes_nothing(server, place, memory):
    if server.too_big is None:
        pytest.skip("the limit is far larger")
    added = memory.add("small", user_id="u1")
    with pytest.raises(Exception, match="(?i)too ?large|maximum allowed size"):
        memory.update(added.id, user_id="u1", text="x" * server.too_big)
    with pytest.raises(Exception, match="(?i)too ?large|maximum allowed size"):
        memory.add("x" * server.too_big, user_id="u1")
    assert memory.recent(user_id="u1") == [added]
    # The memory, its claim on the id and, if the store makes one, its index entry.
    assert len(server.everything(place)) == (3 if hasattr(server, "age_index") else 2)


def test_stores_can_start_at_the_same_time_and_share(server, place):
    with ThreadPoolExecutor(4) as pool:
        stores = list(pool.map(lambda _: server.open(place), range(4)))
    added = Memory(stores[0]).add("x", user_id="u1")
    for other in (stores[3], server.open(place, create=False)):
        assert Memory(other).get(added.id, user_id="u1") == added


def test_a_missing_place_is_an_error_if_it_may_not_be_created(server, place):
    # Without a check, a search engine would make an index with the wrong types.
    with pytest.raises(Exception, match="(?i)not exist|not found|notfound"):
        Memory(server.open(place, create=False)).add("x", user_id="u1")


@pytest.fixture
def indexed(server):
    if not hasattr(server, "age_index"):
        pytest.skip("this database has an index of its own")


def embed(text):
    """300 numbers that depend on the words, so that alike texts are alike."""
    sums = [0.0] * 300
    for word in text.lower().split():
        numbers = random.Random(word)
        sums = [total + numbers.gauss(0, 1) for total in sums]
    return sums


def random_text(numbers):
    words = "tea green coffee dog sea likes hates the number seven eight nine".split()
    return " ".join(numbers.choices(words, k=numbers.randint(1, 9)))


def assert_same_as_reading_everything(store, embedder=None, as_of=None):
    scope = Scope("u1", "a1")
    for query in ("green tea", "the dog", "likes nine", "the", "nothing"):
        vector = embedder and embedder(query)
        if as_of:
            found = store.search_as_of(scope, query, vector, 5, as_of)
            assert found == CustomStore.search_as_of(store, scope, query, vector, 5, as_of)
        else:
            found = store.search(scope, query, vector, 5)
            assert found == rank_records(store.recent(scope, None), query, vector, 5)
        assert found or (query == "nothing" and not embedder)


@pytest.mark.parametrize("embedder", [None, embed])
def test_the_index_follows_every_change(indexed, store, embedder):
    memory = Memory(store, embedder=embedder)
    numbers = random.Random(1)

    def add(text):
        agent_id = numbers.choice([None, "a1", "a1#", "a2"])
        return memory.add(text, user_id="u1", agent_id=agent_id)

    added = [add(random_text(numbers)) for _ in range(60)]
    now = datetime.now(timezone.utc)
    for one in added[:40]:
        scope = {"user_id": "u1", "agent_id": one.agent_id}
        match numbers.randrange(5):
            case 0:
                memory.update(one.id, text=random_text(numbers), **scope)
            case 1:
                memory.update(one.id, metadata={"seen": True}, **scope)
            case 2:
                memory.forget(one.id, **scope)
            case 3:
                memory.update(one.id, expires_at=now + timedelta(days=1), **scope)
                memory.update(one.id, text=random_text(numbers), expires_at=None, **scope)
            case 4:
                store.insert(replace(one, id=uuid4().hex, expires_at=now))
    memory.add("green tea the dog likes nine", user_id="u2", agent_id="a1")
    assert_same_as_reading_everything(store, embedder)
    halfway = max(record.valid_from for record in store.recent(Scope("u1", "a1"), 60))
    for time in (added[30].created_at, added[-1].created_at, halfway - timedelta(microseconds=1)):
        assert_same_as_reading_everything(store, embedder, as_of=time)


def test_a_search_reads_few_memories(indexed, store, monkeypatch):
    memory = Memory(store, embedder=embed)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: memory.add(f"note {i}", user_id="u1"), range(400)))
    read = []
    read_many = store._read_many
    monkeypatch.setattr(store, "_read_many", lambda *a: read.append(read_many(*a)) or read[-1])
    monkeypatch.setattr(store, "recent", None)
    assert memory.search("note 123", user_id="u1", limit=1)[0].record.text == "note 123"
    assert store.search(Scope("u1", None), "123", None, 5)[0].record.text == "note 123"
    assert store.search_as_of(Scope("u1", None), "123", None, 5, utc_now())[0].score == 1
    assert [len(records) for records in read] == [204, 1, 1]


@pytest.mark.parametrize("change", ["forget_index", "age_index"])
def test_memories_without_a_current_entry_get_one(indexed, server, place, store, change):
    memory = Memory(store)
    for i in range(30):
        memory.add(f"green tea {i}", user_id="u1", agent_id="a1")
    before = store.search(Scope("u1", "a1"), "green 7", None, 5)
    saved = sorted(map(str, map(entry_of, server.everything(place))))
    getattr(server, change)(place)
    again = server.open(place)
    assert again.search(Scope("u1", "a1"), "green 7", None, 5) == before
    assert sorted(map(str, map(entry_of, server.everything(place)))) == saved


def entry_of(item):
    return item.get("entry")
