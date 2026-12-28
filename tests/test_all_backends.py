"""The shared contract. Every test here runs against every backend."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from time import sleep
from uuid import uuid4

import pytest

from memorbit import Memory


@pytest.fixture
def memory(store):
    return Memory(store)


def embed(text):
    """A toy embedder with two meanings: food and travel."""
    words = text.lower().split()
    food = sum(w in {"pizza", "eat", "dinner", "sushi"} for w in words)
    travel = sum(w in {"flight", "paris", "trip"} for w in words)
    return [food + 0.1, travel + 0.1]


def texts(results):
    return [r.record.text for r in results]


def test_add_then_get_returns_an_equal_record(memory):
    added = memory.add(
        "Likes తెలుగు పాటలు 🎵",
        user_id="u1",
        agent_id="a1",
        metadata={"tags": ["music"], "n": 1.5, "nested": {"ok": None}},
    )
    got = memory.get(added.id, user_id="u1", agent_id="a1")
    assert got == added
    assert got.created_at.utcoffset() == timedelta(0)


def test_embedding_round_trips(store):
    memory = Memory(store, embedder=lambda text: [0.1, -2.5, 3e-8])
    added = memory.add("x", user_id="u1")
    assert list(memory.get(added.id, user_id="u1").embedding) == list(added.embedding)


def test_changing_a_returned_record_does_not_change_the_store(memory):
    added = memory.add("x", user_id="u1", metadata={"k": "v"})
    added.metadata["k"] = "changed"
    memory.get(added.id, user_id="u1").metadata["k"] = "changed"
    assert memory.get(added.id, user_id="u1").metadata == {"k": "v"}


def test_recent_is_newest_first_and_limited(memory):
    for i in range(3):
        memory.add(f"m{i}", user_id="u1")
    assert [r.text for r in memory.recent(user_id="u1")] == ["m2", "m1", "m0"]
    assert [r.text for r in memory.recent(user_id="u1", limit=2)] == ["m2", "m1"]


def test_users_never_see_or_change_each_other(memory):
    secret = memory.add("pizza secret", user_id="u1")
    assert memory.get(secret.id, user_id="u2") is None
    assert memory.recent(user_id="u2") == []
    assert memory.search("pizza", user_id="u2") == []
    assert memory.update(secret.id, user_id="u2", text="hacked") is None
    assert memory.forget(secret.id, user_id="u2") is False
    assert memory.forget_user(user_id="u2") == 0
    assert memory.get(secret.id, user_id="u1").text == "pizza secret"


def test_agent_sees_its_own_and_shared_memories_only(memory):
    memory.add("pizza shared", user_id="u1")
    memory.add("pizza own", user_id="u1", agent_id="a1")
    other = memory.add("pizza other", user_id="u1", agent_id="a2")

    found = memory.search("pizza", user_id="u1", agent_id="a1")
    assert set(texts(found)) == {"pizza shared", "pizza own"}
    assert memory.update(other.id, user_id="u1", agent_id="a1", text="x") is None
    assert memory.forget(other.id, user_id="u1", agent_id="a1") is False


def test_without_an_agent_only_shared_memories_are_visible(memory):
    memory.add("shared", user_id="u1")
    memory.add("private", user_id="u1", agent_id="a1")
    assert [r.text for r in memory.recent(user_id="u1")] == ["shared"]


def test_a_space_is_kept_apart_from_users_and_other_spaces(store):
    memory = Memory(store, access=lambda access: True)
    ours = memory.add("pizza ours", user_id="u1", space="s1", metadata={"k": 1})
    bots = memory.add("pizza bots", user_id="u1", agent_id="a1", space="s1")
    memory.add("pizza theirs", user_id="u1", space="s2")
    memory.add("pizza mine", user_id="u1")
    memory.add("pizza name", user_id="s1")

    assert ours.space == "s1"
    assert memory.recent(user_id="u2", space="s1") == [ours]
    assert texts(memory.search("pizza", user_id="u2", space="s1")) == ["pizza ours"]
    assert memory.recent(user_id="u2", agent_id="a1", space="s1") == [bots, ours]
    assert [r.text for r in memory.recent(user_id="u1")] == ["pizza mine"]
    assert memory.get(ours.id, user_id="u1") is None

    changed = memory.update(ours.id, user_id="u2", space="s1", text="sushi")
    assert changed.space == "s1" and changed.version == 2
    assert len(memory.history(ours.id, user_id="u1", space="s1")) == 2
    assert memory.forget_agent(user_id="u1", agent_id="a1", space="s1") == 1
    assert memory.forget_user(user_id="u1") == 1
    assert memory.forget_space(user_id="u1", space="s1") == 1
    assert [r.text for r in memory.recent(user_id="u1", space="s2")] == ["pizza theirs"]
    assert [r.text for r in memory.recent(user_id="s1")] == ["pizza name"]


def test_scope_values_are_data_not_sql(memory):
    evil = "u1' OR '1'='1"
    memory.add("mine", user_id="u1")
    memory.add("theirs", user_id=evil)
    assert [r.text for r in memory.recent(user_id=evil)] == ["theirs"]


def test_keyword_search_ranks_and_limits(memory):
    memory.add("The dog is called Rex", user_id="u1")
    memory.add("Allergic to peanuts", user_id="u1")
    memory.add("Rex the dog is allergic to chicken", user_id="u1")
    found = memory.search("Is the dog allergic?", user_id="u1")
    assert texts(found)[0] == "Rex the dog is allergic to chicken"
    assert len(found) == 3
    assert [r.score for r in found] == sorted((r.score for r in found), reverse=True)
    assert len(memory.search("dog allergic", user_id="u1", limit=1)) == 1


@pytest.mark.parametrize(
    ("text", "queries"),
    [
        ("Has two dogs", ["dog", "a dog's bed", "DOGS"]),
        ("Bought a house for the children", ["buying houses", "child"]),
        ("Живёт с двумя кошками", ["кошка"]),
        ("我养了一只猫", ["猫", "养猫", "我的猫叫什么名字？"]),
        ("東京に住んでいて、ネコが好き", ["東京", "ねこかネコか", "どこに住んでいますか"]),
        ("ผมเลี้ยงหมาสองตัวและชอบดื่มชา", ["หมา", "ชา", "เลี้ยงสัตว์อะไร"]),
        ("저는 개를 키워요", ["개", "키우는 개"]),
    ],
)
def test_search_finds_forms_of_a_word_and_text_without_spaces(memory, text, queries):
    expected = memory.add(text, user_id="u1")
    memory.add("Plays chess", user_id="u1")
    for query in queries:
        assert texts(memory.search(query, user_id="u1")) == [expected.text], query
    assert memory.search("cat 犬 แมว", user_id="u1") == []


def test_search_without_a_match_returns_nothing(memory):
    memory.add("The dog is called Rex", user_id="u1")
    assert memory.search("what is the weather", user_id="u1") == []
    assert memory.search("   ", user_id="u1") == []


def test_embedder_finds_meaning_without_shared_words(store):
    memory = Memory(store, embedder=embed)
    memory.add("flight to Paris", user_id="u1")
    memory.add("loves sushi", user_id="u1")
    assert texts(memory.search("dinner", user_id="u1", limit=1)) == ["loves sushi"]


def test_a_different_embedding_model_is_refused(store):
    Memory(store).add("added without a model", user_id="u1")
    first = Memory(store, embedder=embed, embedding_model="small")
    first.add("loves sushi", user_id="u1")

    other_size = Memory(store, embedder=lambda text: [1.0, 0.0, 0.0])
    other_name = Memory(store, embedder=embed, embedding_model="large")
    for other in (other_size, other_name):
        with pytest.raises(ValueError, match="small with 2 dimensions"):
            other.add("lost?", user_id="u1")
        with pytest.raises(ValueError, match="small with 2 dimensions"):
            other.search("sushi", user_id="u1")
    assert len(first.recent(user_id="u1")) == 2

    # The same model, named or not, and no model at all keep working.
    for options in ({"embedder": embed, "embedding_model": "small"}, {"embedder": embed}, {}):
        same = Memory(store, **options)
        assert "loves sushi" in texts(same.search("sushi", user_id="u1"))


def test_sources_are_dropped_unless_kept(memory):
    added = memory.add("Likes tea", user_id="u1", source="I like tea, my number is 555")
    assert added.source is None
    assert memory.get(added.id, user_id="u1").source is None
    updated = memory.update(added.id, user_id="u1", text="Likes coffee", source="now coffee")
    assert updated.source is None


def test_kept_sources_follow_their_text(store):
    memory = Memory(store, keep_sources=True)
    added = memory.add("Likes tea", user_id="u1", source="I like tea!")
    assert memory.get(added.id, user_id="u1").source == "I like tea!"

    # The metadata says nothing about the message. New text comes from a new one.
    assert memory.update(added.id, user_id="u1", metadata={"k": 1}).source == "I like tea!"
    memory.update(added.id, user_id="u1", text="Likes coffee", source="Coffee now")
    memory.update(added.id, user_id="u1", text="Likes water")
    history = memory.history(added.id, user_id="u1")
    assert [r.source for r in history] == [None, "Coffee now", "I like tea!"]

    with pytest.raises(ValueError):
        memory.update(added.id, user_id="u1", metadata={}, source="without text")


def test_update_replaces_only_what_is_given(memory):
    added = memory.add("Lives in Pune", user_id="u1", metadata={"source": "chat"})
    updated = memory.update(added.id, user_id="u1", text="Lives in Delhi")
    assert updated.metadata == {"source": "chat"}
    assert updated.created_at == added.created_at
    assert updated.updated_at >= added.updated_at
    assert memory.get(added.id, user_id="u1") == updated
    assert memory.search("Pune", user_id="u1") == []
    assert texts(memory.search("Delhi", user_id="u1")) == ["Lives in Delhi"]

    updated = memory.update(added.id, user_id="u1", metadata={})
    assert (updated.text, updated.metadata) == ("Lives in Delhi", {})


def test_older_memories_can_be_embedded_later(store):
    old = Memory(store)
    shared = old.add("Loves sushi", user_id="u1", metadata={"a": 1})
    own = old.add("Books a flight", user_id="u1", agent_id="a*[1]")
    other = old.add("Likes noodles", user_id="u2")
    changed = old.update(other.id, user_id="u2", text="Loves sushi")
    soon = datetime.now(timezone.utc) + timedelta(seconds=1)
    old.add("Loves sushi today", user_id="u2", expires_at=soon)
    with pytest.raises(ValueError, match="needs an embedder"):
        old.embed_missing()
    sleep(1.1)

    memory = Memory(store, embedder=embed)
    assert memory.search("dinner", user_id="u1") == []
    done = memory.add("Eats dinner early", user_id="u2")
    assert memory.embed_missing() == 3
    assert memory.embed_missing() == 0

    [found] = memory.search("dinner", user_id="u1")
    assert found.record == replace(shared, embedding=found.record.embedding)
    assert list(found.record.embedding) == pytest.approx(embed("Loves sushi"))
    assert memory.get(own.id, user_id="u1", agent_id="a*[1]").embedding
    # Nothing else has changed, and the history is still there.
    new, replaced = memory.history(other.id, user_id="u2")
    assert new == replace(changed, embedding=new.embedding) and new.embedding
    assert replaced.text == "Likes noodles" and replaced.embedding is None
    assert memory.get(done.id, user_id="u2") == done


def test_an_embedding_never_goes_to_newer_text(store):
    old = Memory(store)
    record = old.add("Loves sushi", user_id="u1")

    def slow_embed(text):
        # Someone changes the memory while the model is working.
        old.update(record.id, user_id="u1", text="Books a flight")
        return embed(text)

    assert Memory(store, embedder=slow_embed).embed_missing() == 0
    [current, _] = old.history(record.id, user_id="u1")
    assert current.text == "Books a flight" and current.embedding is None


def test_update_refreshes_the_embedding(store):
    memory = Memory(store, embedder=embed)
    added = memory.add("pizza", user_id="u1")
    memory.add("eat", user_id="u1")
    updated = memory.update(added.id, user_id="u1", text="trip")
    assert list(updated.embedding) != list(added.embedding)
    # Without an embedder, the old vector would describe the wrong text.
    assert Memory(store).update(added.id, user_id="u1", text="sushi").embedding is None


def test_update_keeps_the_old_text_as_history(memory):
    added = memory.add("works at Acme", user_id="u1", metadata={"v": 1})
    updated = memory.update(added.id, user_id="u1", text="works at Globex", metadata={"v": 2})
    assert (updated.id, updated.version, updated.valid_to) == (added.id, 2, None)

    current, old = memory.history(added.id, user_id="u1")
    assert current == updated == memory.get(added.id, user_id="u1")
    assert (old.text, old.version, old.metadata) == ("works at Acme", 1, {"v": 1})
    assert old.valid_from == added.valid_from == added.created_at
    assert old.valid_to == current.valid_from

    # Only history shows what is no longer true.
    assert memory.search("Acme", user_id="u1") == []
    assert [r.text for r in memory.recent(user_id="u1")] == ["works at Globex"]


def test_history_grows_only_when_the_text_changes(memory):
    added = memory.add("one", user_id="u1")
    memory.update(added.id, user_id="u1", metadata={"k": "v"})
    memory.update(added.id, user_id="u1", text="one")
    assert [r.version for r in memory.history(added.id, user_id="u1")] == [1]
    memory.update(added.id, user_id="u1", text="two")
    memory.update(added.id, user_id="u1", text="three")
    history = memory.history(added.id, user_id="u1")
    assert [(r.version, r.text) for r in history] == [(3, "three"), (2, "two"), (1, "one")]


def test_history_is_scoped(memory):
    added = memory.add("one", user_id="u1", agent_id="a1")
    memory.update(added.id, user_id="u1", agent_id="a1", text="two")
    assert len(memory.history(added.id, user_id="u1", agent_id="a1")) == 2
    assert memory.history(added.id, user_id="u1", agent_id="a2") == []
    assert memory.history(added.id, user_id="u1") == []
    assert memory.history(added.id, user_id="u2", agent_id="a1") == []


def test_search_as_of_finds_what_was_known_then(memory):
    job = memory.add("works at Acme", user_id="u1", metadata={"v": 1})
    tea = memory.add("drinks tea at work", user_id="u1")
    moved = memory.update(job.id, user_id="u1", text="works at Globex", metadata={"v": 2})
    late = memory.add("works from home", user_id="u1")
    old = memory.history(job.id, user_id="u1")[1]

    def then(query, time, **options):
        return [r.record for r in memory.search(query, user_id="u1", as_of=time, **options)]

    assert then("work", job.created_at - timedelta(microseconds=1)) == []
    assert then("work", job.created_at) == [old]
    assert sorted(texts_of(then("work", tea.created_at))) == ["drinks tea at work", "works at Acme"]
    assert len(then("work", tea.created_at, limit=1)) == 1
    # The new text counts from the moment that it replaced the old one.
    assert then("Acme", moved.valid_from - timedelta(microseconds=1)) == [old]
    assert then("Acme", moved.valid_from) == []
    assert then("Globex", moved.valid_from) == [moved]
    assert (old.valid_to, old.metadata) == (moved.valid_from, {"v": 1})
    assert late not in then("work", moved.valid_from)

    zone = timezone(timedelta(hours=-8))
    assert then("work", late.created_at) == then("work", late.created_at.astimezone(zone))
    assert [r.record for r in memory.search("work", user_id="u1")] == then("work", late.created_at)


def texts_of(records):
    return [r.text for r in records]


def test_search_as_of_finds_the_right_one_of_many_versions(memory):
    added = memory.add("mood 0", user_id="u1")
    versions = [added] + [memory.update(added.id, user_id="u1", text=f"mood {i}") for i in (1, 2, 3)]
    # Changing the metadata, or saving the same text, doesn't make a version.
    memory.update(added.id, user_id="u1", metadata={"k": "v"})
    for version in versions:
        [found] = memory.search("mood", user_id="u1", as_of=version.valid_from)
        assert (found.record.text, found.record.version) == (version.text, version.version)


def test_search_as_of_by_meaning_compares_the_old_text(store):
    memory = Memory(store, embedder=embed)
    trip = memory.add("flight to Paris", user_id="u1")
    food = memory.add("loves sushi", user_id="u1")
    memory.update(food.id, user_id="u1", text="another trip")
    [best, _] = memory.search("dinner", user_id="u1", as_of=food.created_at)
    assert best.record.text == "loves sushi"
    assert list(best.record.embedding) == list(food.embedding)
    assert [r.record for r in memory.search("dinner", user_id="u1", as_of=trip.created_at)] == [trip]


def test_search_as_of_is_scoped(memory):
    shared = memory.add("pizza shared", user_id="u1")
    own = memory.add("pizza own", user_id="u1", agent_id="a1")
    other = memory.add("pizza other", user_id="u1", agent_id="a2")
    stranger = memory.add("pizza stranger", user_id="u2")
    for record in (shared, own, other, stranger):
        memory.update(record.id, user_id=record.user_id, agent_id=record.agent_id, text="gone")

    def then(**scope):
        return set(texts(memory.search("pizza", as_of=stranger.created_at, **scope)))

    assert then(user_id="u1") == {"pizza shared"}
    assert then(user_id="u1", agent_id="a1") == {"pizza shared", "pizza own"}
    assert then(user_id="u2", agent_id="a1") == {"pizza stranger"}
    assert then(user_id="u3") == set()


def test_what_was_forgotten_is_gone_from_the_past_too(memory):
    def add_and_change(text, **options):
        added = memory.add(text, user_id="u1", **options)
        return memory.update(added.id, user_id="u1", agent_id=added.agent_id, text=f"{text} now")

    doomed = add_and_change("pizza secret")
    add_and_change("pizza of a1", agent_id="a1")
    trip = add_and_change("pizza in Naples", expires_at=soon(seconds=1.5))
    kept = add_and_change("pizza on Fridays")

    def then():
        past = kept.valid_from - timedelta(microseconds=1)
        return texts(memory.search("pizza", user_id="u1", agent_id="a1", as_of=past))

    assert len(then()) == 4
    memory.forget(doomed.id, user_id="u1")
    assert sorted(then()) == ["pizza in Naples now", "pizza of a1 now", "pizza on Fridays"]
    memory.forget_agent(user_id="u1", agent_id="a1")
    sleep(max(0, (trip.expires_at - soon()).total_seconds()) + 0.1)
    assert then() == ["pizza on Fridays"]
    memory.forget_user(user_id="u1")
    assert then() == []


def test_a_change_during_a_search_as_of_loses_nothing(memory):
    added = memory.add("mood 0", user_id="u1")
    moods = ("calm", "tired", "happy")
    with ThreadPoolExecutor(1) as pool:
        for mood in moods * 4:
            time = memory.get(added.id, user_id="u1").valid_from
            [now] = memory.search("mood", user_id="u1", as_of=time)
            changing = pool.submit(memory.update, added.id, user_id="u1", text=f"mood {mood}")
            while not changing.done():
                assert memory.search("mood", user_id="u1", as_of=time)[0].record.text == now.record.text
            changing.result()


def test_as_of_must_be_a_past_time_with_a_time_zone(memory):
    memory.add("pizza", user_id="u1")
    with pytest.raises(ValueError, match="future"):
        memory.search("pizza", user_id="u1", as_of=soon(days=1))
    with pytest.raises((TypeError, ValueError), match="tz"):
        memory.search("pizza", user_id="u1", as_of=datetime(2020, 1, 1))
    with pytest.raises(ValueError, match="limit"):
        memory.search("pizza", user_id="u1", limit=0, as_of=soon(days=-1))
    assert memory.search(" ", user_id="u1", as_of=soon(days=-1)) == []


def test_concurrent_updates_lose_no_version(memory):
    added = memory.add("start", user_id="u1")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: memory.update(added.id, user_id="u1", text=f"t{i}"), range(40)))
    history = memory.history(added.id, user_id="u1")
    assert [r.version for r in history] == list(range(41, 0, -1))
    assert {r.text for r in history} == {"start", *(f"t{i}" for i in range(40))}
    assert all(new.valid_from == old.valid_to for new, old in zip(history, history[1:]))


def test_forget(memory):
    added = memory.add("x", user_id="u1")
    assert memory.forget(added.id, user_id="u1") is True
    assert memory.get(added.id, user_id="u1") is None
    assert memory.forget(added.id, user_id="u1") is False
    assert memory.update(added.id, user_id="u1", text="back") is None


def test_forget_agent_keeps_everything_else(memory):
    memory.add("shared", user_id="u1")
    memory.add("a1", user_id="u1", agent_id="a1")
    memory.add("a2", user_id="u1", agent_id="a2")
    assert memory.forget_agent(user_id="u1", agent_id="a1") == 1
    assert {r.text for r in memory.recent(user_id="u1", agent_id="a2")} == {"shared", "a2"}
    # A missing agent must not turn into "every agent".
    with pytest.raises(TypeError):
        memory.forget_agent(user_id="u1", agent_id=None)
    assert len(memory.recent(user_id="u1", agent_id="a2")) == 2


def test_forget_user_covers_every_agent(memory):
    memory.add("shared", user_id="u1")
    memory.add("a1", user_id="u1", agent_id="a1")
    memory.add("other user", user_id="u2")
    assert memory.forget_user(user_id="u1") == 2
    assert memory.recent(user_id="u1", agent_id="a1") == []
    assert len(memory.recent(user_id="u2")) == 1


@pytest.mark.parametrize("bad", ["", "  ", "a\0b", "\ud800"])
def test_bad_strings_are_rejected(memory, bad):
    with pytest.raises(ValueError):
        memory.add(bad, user_id="u1")
    with pytest.raises(ValueError):
        memory.add("x", user_id=bad)
    with pytest.raises(ValueError):
        memory.add("x", user_id="u1", agent_id=bad)


def test_unusual_metadata_behaves_the_same_everywhere(memory):
    added = memory.add("x", user_id="u1", metadata={"nul": "a\0b", "pair": (1, 2), "big": 2**70})
    assert memory.get(added.id, user_id="u1").metadata == {"nul": "a\0b", "pair": [1, 2], "big": 2**70}
    with pytest.raises(ValueError):
        memory.add("x", user_id="u1", metadata={"n": float("nan")})
    with pytest.raises(TypeError):
        memory.add("x", user_id="u1", metadata={"o": object()})


def test_threads_can_share_one_memory(memory):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: memory.add(f"m{i}", user_id=f"u{i % 4}"), range(80)))
    assert [len(memory.recent(user_id=f"u{i}")) for i in range(4)] == [20] * 4


def test_your_own_id_is_used_and_never_overwrites(memory):
    id = uuid4()
    added = memory.add("Likes tea", user_id="u1", id=str(id))
    assert added.id == id.hex
    for user_id in ("u1", "u2"):
        with pytest.raises(Exception, match="(?i)exists|unique|duplicate") as error:
            memory.add("Likes coffee", user_id=user_id, id=str(id))
        assert "tea" not in str(error.value)
    assert memory.get(id.hex, user_id="u1") == added
    assert memory.recent(user_id="u2") == []
    with pytest.raises(ValueError, match="UUID"):
        memory.add("Likes coffee", user_id="u1", id="42")


def soon(**time):
    return datetime.now(timezone.utc) + timedelta(**time)


def test_an_expired_memory_is_hidden_until_it_is_deleted(memory):
    kept = memory.add("pizza on Fridays", user_id="u1", expires_at=soon(days=1))
    # Long enough for the slowest database to save it.
    trip = memory.add("pizza in Naples", user_id="u1", expires_at=soon(seconds=1))
    assert memory.get(trip.id, user_id="u1") == trip
    assert len(memory.search("pizza", user_id="u1")) == 2
    sleep(1.1)
    assert memory.get(trip.id, user_id="u1") is None
    assert memory.recent(user_id="u1") == [kept]
    assert [r.record for r in memory.search("pizza Naples", user_id="u1", limit=1)] == [kept]
    assert memory.update(trip.id, user_id="u1", expires_at=None) is None
    assert memory.history(trip.id, user_id="u1") == [trip]
    assert memory.forget_expired() == 1
    assert memory.history(trip.id, user_id="u1") == []
    assert memory.recent(user_id="u1") == [kept]


def test_expired_memories_are_deleted_without_asking(store):
    first = Memory(store)
    kept = first.add("pizza on Fridays", user_id="u1", expires_at=soon(days=1))
    trip = first.add("pizza in Naples", user_id="u1", expires_at=soon(seconds=1))
    sleep(1.1)
    for keep in (None, timedelta(days=1)):
        assert Memory(store, keep_expired=keep).recent(user_id="u1") == [kept]
        assert first.history(trip.id, user_id="u1") == [trip]
    # Any user's call does it, but one memory does it only once an hour.
    second = Memory(store)
    assert second.search("pizza", user_id="u2") == []
    assert first.history(trip.id, user_id="u1") == []
    late = first.add("pizza in Rome", user_id="u1", expires_at=soon(seconds=1))
    sleep(1.1)
    assert second.recent(user_id="u1") == [kept]
    assert second.history(late.id, user_id="u1") == [late]
    assert second.forget_expired() == 1


def test_an_expiry_can_be_moved_and_cleared(memory):
    end = soon(days=1).astimezone(timezone(timedelta(hours=5, minutes=30)))
    added = memory.add("on holiday", user_id="u1", expires_at=end)
    assert added.expires_at == end
    kept = memory.update(added.id, user_id="u1", text="in Goa")
    assert (kept.expires_at, kept.version) == (end, 2)
    later = memory.update(added.id, user_id="u1", expires_at=end + timedelta(days=1))
    assert (later.expires_at, later.version) == (end + timedelta(days=1), 2)
    assert memory.update(added.id, user_id="u1", expires_at=None).expires_at is None
    assert memory.get(added.id, user_id="u1").expires_at is None


def test_an_expiry_must_be_in_the_future_and_have_a_time_zone(memory):
    added = memory.add("x", user_id="u1")
    for change in (
        lambda end: memory.add("y", user_id="u1", expires_at=end),
        lambda end: memory.update(added.id, user_id="u1", expires_at=end),
    ):
        with pytest.raises(ValueError, match="future"):
            change(soon(seconds=-1))
        with pytest.raises((TypeError, ValueError), match="tz"):
            change(datetime(2100, 1, 1))
    assert memory.recent(user_id="u1") == [added]
