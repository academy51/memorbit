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


def test_a_made_up_id_shows_the_real_ones():
    memory = Memory()
    record = memory.add("User is vegetarian", user_id="sam")
    memory.add("Is vegetarian too", user_id="kim")
    tools = MemoryTools(memory, user_id="sam")
    shown = f"- [{record.id}] User is vegetarian"
    answer = tools.forget_memory("vegetarian")
    assert answer.startswith("Nothing changed") and answer.endswith(f"\n{shown}")
    answer = tools.save_memory("Is no longer vegetarian", replaces="diet")
    assert answer.startswith("Nothing changed") and answer.endswith(f"\n{shown}")
    assert "search_memory" in tools.forget_memory("0b1c")
    assert memory.recent(user_id="sam") == [record]


def test_an_id_may_come_with_its_brackets():
    memory = Memory()
    record = memory.add("Has a dog called Biscuit", user_id="sam")
    tools = MemoryTools(memory, user_id="sam")
    assert tools.save_memory("Has a dog called Waffle", replaces=f"[{record.id}]") == (
        f"Updated [{record.id}]."
    )
    assert tools.forget_memory(f"'[{record.id}]' ") == "Deleted."
    assert memory.recent(user_id="sam") == []


def test_saving_shows_what_may_be_out_of_date():
    memory = Memory()
    memory.add("Dog of Kim", user_id="kim")
    tools = MemoryTools(memory, user_id="sam")
    assert "\n" not in tools.save_memory("Has a dog called Biscuit")
    [old] = memory.recent(user_id="sam")
    answer = tools.save_memory("The dog is called Waffle now")
    assert answer.endswith(f"\n- [{old.id}] Has a dog called Biscuit")
    assert len(memory.recent(user_id="sam")) == 2
