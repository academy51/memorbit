import copy
import os
from datetime import datetime, timedelta

import pytest

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
pytest.importorskip("crewai")

from crewai import Memory as CrewMemory
from crewai.memory.storage.backend import StorageBackend
from crewai.memory.types import MemoryRecord

from memorbit import InMemoryStore, Memory
from memorbit.crewai import MemorbitStorage

TEA, CHESS = [1.0, 0.0], [0.0, 1.0]


@pytest.fixture
def storage(store):
    return MemorbitStorage(store, user_id="sam")


def record(content, scope="/", embedding=TEA, **fields):
    return MemoryRecord(content=content, scope=scope, embedding=embedding, **fields)


def contents(matches):
    return [match[0].content for match in matches]


def test_it_has_every_method_that_crewai_asks_for(storage):
    assert isinstance(storage, StorageBackend)


def test_a_record_comes_back_unchanged(storage):
    saved = record("Likes tea", "/food", categories=["drink"], metadata={"n": 1}, importance=0.9)
    storage.save([saved])
    assert storage.get_record(saved.id) == saved
    assert storage.get_record("missing") is None


def test_search_ranks_by_embedding_and_filters(storage):
    storage.save(
        [
            record("Likes tea", "/food/drinks", categories=["a"], metadata={"n": 1}),
            record("Plays chess", "/games", CHESS),
            record("Likes both", "/foodie", [1.0, 1.0], categories=["b"]),
        ]
    )
    [(first, score), (second, lower)] = storage.search(TEA)
    assert (first.content, second.content) == ("Likes tea", "Likes both")
    assert score == pytest.approx(1.0) and lower == pytest.approx(0.7071, abs=1e-3)
    assert contents(storage.search(TEA, scope_prefix="/food")) == ["Likes tea"]
    assert contents(storage.search(TEA, categories=["b", "c"])) == ["Likes both"]
    assert contents(storage.search(TEA, metadata_filter={"n": 1})) == ["Likes tea"]
    assert contents(storage.search(TEA, min_score=0.9)) == ["Likes tea"]
    assert len(storage.search(TEA, limit=1)) == 1


def test_scopes_and_categories_can_be_listed(storage):
    old = datetime(2026, 1, 1)
    storage.save(
        [
            record("a", "/x/one", categories=["c", "d"], created_at=old),
            record("b", "/x/two/deep", categories=["c"]),
            record("c", "/"),
        ]
    )
    assert storage.list_scopes() == ["/x"]
    assert storage.list_scopes("/x") == ["/x/one", "/x/two"]
    assert storage.list_categories("/x") == {"c": 2, "d": 1}
    assert (storage.count(), storage.count("/x")) == (3, 2)
    info = storage.get_scope_info("/x")
    assert (info.record_count, info.child_scopes) == (2, ["/x/one", "/x/two"])
    assert info.oldest_record == old
    assert [r.content for r in storage.list_records("/x")] == ["b", "a"]
    assert [r.content for r in storage.list_records(limit=1, offset=2)] == ["a"]


def test_delete_needs_every_condition_to_hold(storage):
    now = datetime(2026, 6, 1)
    old = record("old", "/x", created_at=now - timedelta(days=9), categories=["c"])
    new = record("new", "/x", created_at=now, categories=["c"])
    storage.save([old, new, record("other", "/y")])
    assert storage.delete("/y", record_ids=[new.id]) == 0
    assert storage.delete("/x", categories=["c"], older_than=now) == 1
    assert {r.content for r in storage.list_records()} == {"new", "other"}
    storage.reset("/x")
    assert [r.content for r in storage.list_records()] == ["other"]


def test_an_update_keeps_the_old_text_as_history(store, storage):
    saved = record("Works at Acme")
    storage.save([saved])
    storage.update(saved.model_copy(update={"content": "Works at Globex", "embedding": CHESS}))
    assert contents(storage.search(CHESS)) == ["Works at Globex"]
    [current] = Memory(store).recent(user_id="sam")
    assert len(Memory(store).history(current.id, user_id="sam")) == 2


def test_two_users_do_not_share_records(store, storage):
    saved = record("Likes tea")
    storage.save([saved])
    other = MemorbitStorage(store, user_id="ann")
    assert other.search(TEA) == [] and other.get_record(saved.id) is None
    other.reset()
    assert storage.count() == 1


def test_a_copied_crew_keeps_using_the_same_store(storage):
    assert copy.deepcopy({"storage": storage})["storage"] is storage


def test_crewais_own_memory_works_on_it():
    def embed(texts):
        return [TEA if "tea" in text else CHESS for text in texts]

    storage = MemorbitStorage(InMemoryStore(), user_id="sam")
    crew = CrewMemory(storage=storage, embedder=embed)
    saved = crew.remember("Likes tea", scope="/food", categories=["drink"], importance=0.5)
    crew.remember("Plays chess", scope="/games", categories=["hobby"], importance=0.5)
    assert crew.recall("tea?", depth="shallow")[0].record.content == "Likes tea"
    crew.update(saved.id, content="Likes green tea")
    assert crew.recall("tea?", scope="/food", depth="shallow")[0].record.content == "Likes green tea"
    assert crew.forget(scope="/food") == 1
    assert [r.content for r in crew.list_records()] == ["Plays chess"]
    crew.close()
