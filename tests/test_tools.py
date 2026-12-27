import pytest

from memorbit import Memory
from memorbit.tools import MemoryTools


@pytest.fixture
def memory():
    return Memory(keep_sources=True)


def test_a_fact_can_be_saved_recalled_corrected_and_forgotten(memory):
    tools = MemoryTools(memory, user_id="sam")
    tools.save_memory("Works at Acme")
    [record] = memory.recent(user_id="sam")
    assert f"[{record.id}] Works at Acme" in tools.recall("Where do I work? Acme?")
    assert record.id in tools.search_memory("acme")

    assert tools.save_memory("Works at Globex", replaces=record.id).startswith("Updated")
    assert [r.text for r in memory.history(record.id, user_id="sam")] == [
        "Works at Globex",
        "Works at Acme",
    ]
    assert tools.forget_memory(record.id) == "Deleted."
    assert tools.recall("Globex") == ""
    assert tools.search_memory("Globex") == "Nothing found."


def test_mistakes_by_the_model_are_answers_and_change_nothing(memory):
    tools = MemoryTools(memory, user_id="sam")
    for answer in (
        tools.save_memory(" "),
        tools.save_memory("x", replaces="made-up"),
        tools.forget_memory("made-up"),
        tools.forget_memory(""),
    ):
        assert answer.startswith("Nothing")
    assert memory.recent(user_id="sam") == []
    assert tools.save_memory("Likes tea", replaces="").startswith("Saved")


def test_one_user_cannot_reach_another(memory):
    record = memory.add("Secret plan", user_id="ann")
    tools = MemoryTools(memory, user_id="sam")
    assert tools.recall("secret plan") == ""
    assert tools.search_memory("secret plan") == "Nothing found."
    assert tools.save_memory("changed", replaces=record.id).startswith("Nothing")
    assert tools.forget_memory(record.id).startswith("Nothing")
    assert memory.get(record.id, user_id="ann") == record


def test_the_newest_memories_can_be_listed(memory):
    tools = MemoryTools(memory, user_id="sam")
    assert tools.list_memories() == "Nothing found."
    memory.add("Secret plan", user_id="ann")
    for number in range(51):
        tools.save_memory(f"Fact {number}")
    lines = tools.list_memories().splitlines()
    assert len(lines) == 50
    assert lines[0].endswith("] Fact 50") and lines[-1].endswith("] Fact 1")


def test_the_original_message_is_passed_on(memory):
    MemoryTools(memory, user_id="sam").save("Allergic to nuts", source="Nuts nearly killed me")
    assert memory.recent(user_id="sam")[0].source == "Nuts nearly killed me"
