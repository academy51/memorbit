import asyncio

import pytest

pytest.importorskip("strands")

from strands import Agent
from strands.memory import MemoryManager
from strands.models import Model
from teams import TEAM, broken, shared, team_memory

from memorbit import Memory
from memorbit.strands import MemorbitMemoryStore


class ScriptedModel(Model):
    """Gives prepared answers, each a text or a (tool, arguments) pair, and records its input."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []
        self.offered = []

    def update_config(self, **config): ...

    def get_config(self):
        return {}

    def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.seen.append(str(messages) + str(system_prompt))
        self.offered = [spec["name"] for spec in tool_specs or []]
        answer = self.answers.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(answer, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": answer}}}
        else:
            name, arguments = answer
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": "1"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": arguments}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn" if isinstance(answer, str) else "tool_use"}}


def agent(model, memory, user_id="sam", **options):
    manager = MemoryManager(stores=[MemorbitMemoryStore(memory, user_id=user_id, **options)])
    return Agent(model=model, memory_manager=manager, callback_handler=None)


def test_a_saved_fact_reaches_a_later_conversation():
    memory = Memory()
    model = ScriptedModel(("save_memory", '{"text": "Has a dog called Rex"}'), "Noted.")
    agent(model, memory)("My dog is called Rex")
    assert [r.text for r in memory.recent(user_id="sam")] == ["Has a dog called Rex"]

    later = ScriptedModel("Rex!")
    agent(later, memory)("What is my dog called?")
    assert "Has a dog called Rex" in later.seen[0]

    other = ScriptedModel("No idea.")
    agent(other, memory, user_id="ann")("What is my dog called?")
    assert "Rex" not in other.seen[0]


def test_the_agent_can_forget_what_it_found():
    memory = Memory()
    id = memory.add("Has a dog", user_id="sam").id
    model = ScriptedModel(
        ("search_memory", '{"query": "dog"}'), ("forget_memory", f'{{"memory_id": "{id}"}}'), "Done."
    )
    agent(model, memory)("Forget my dog")
    # Before the first answer too, so that it need not search again.
    assert id in model.seen[0] and id in model.seen[1]
    assert memory.recent(user_id="sam") == []


def test_a_read_only_store_offers_no_way_to_write():
    model = ScriptedModel("Hi.")
    agent(model, Memory(), writable=False)("Hello")
    assert model.offered == ["search_memory"]


def test_a_repeated_write_is_saved_once():
    memory = Memory()
    store = MemorbitMemoryStore(memory, user_id="sam")

    async def main():
        await store.add("Likes tea", {"from": "test"})
        await store.add("Likes tea")

    asyncio.run(main())
    [record] = memory.recent(user_id="sam")
    assert record.metadata == {"from": "test"}


def test_an_agent_can_have_a_teams_memories_next_to_the_users_own(caplog):
    memory = team_memory()

    def ask(user_id, *answers):
        model = ScriptedModel(*answers)
        stores = [
            MemorbitMemoryStore(memory, user_id=user_id),
            MemorbitMemoryStore(memory, user_id=user_id, **TEAM),
        ]
        manager = MemoryManager(stores=stores)
        Agent(model=model, memory_manager=manager, callback_handler=None)("When are deploys?")
        return model

    save = ("save_shared_memory", '{"text": "Deploys need two reviews"}')
    sam = ask("sam", save, "Sorry.")
    assert {"save_memory", "forget_memory", "save_shared_memory"} <= set(sam.offered)
    assert "Deploys are on Tuesdays" in sam.seen[0]
    assert "not allowed" in sam.seen[1] and len(shared(memory)) == 1
    ask("ann", save, "Saved.")
    assert shared(memory)[0] == "Deploys need two reviews"
    assert memory.recent(user_id="ann") == []
    assert "Tuesdays" not in ask("eve", "Hello.").seen[0]

    store = MemorbitMemoryStore(memory, user_id="ann", **TEAM)
    for _ in range(2):
        asyncio.run(store.add("Found by itself"))
    assert shared(memory).count("Found by itself") == 1

    assert not caplog.records
    unsure = MemorbitMemoryStore(Memory(access=broken), user_id="sam")
    assert asyncio.run(unsure.search("deploys")) == []
    assert "no answer" in caplog.text
