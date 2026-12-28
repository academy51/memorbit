import asyncio

import pytest

pytest.importorskip("google.adk")

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import preload_memory
from google.genai import types
from teams import shared, team_memory

from memorbit import AccessDenied, Memory
from memorbit.google_adk import MemorbitMemoryService

SAM = {"app_name": "app", "user_id": "sam"}


class ScriptedModel(BaseLlm):
    model: str = "scripted"
    answers: list = []
    seen: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.append(str(llm_request.contents))
        yield LlmResponse(content=content(self.answers.pop(0), "model"))


def content(text, role="user"):
    return types.Content(role=role, parts=[types.Part(text=text)])


def said(id, text, author="user"):
    return Event(id=id, author=author, content=content(text))


def found(service, query, **scope):
    result = asyncio.run(service.search_memory(**{**SAM, **scope}, query=query))
    return [entry.content.parts[0].text for entry in result.memories]


def test_an_agent_recalls_an_earlier_session():
    memory = Memory()
    model = ScriptedModel(answers=["Noted.", "Rex!"])
    sessions = InMemorySessionService()
    service = MemorbitMemoryService(memory)
    runner = Runner(
        app_name="app",
        agent=LlmAgent(name="bot", model=model, tools=[preload_memory]),
        session_service=sessions,
        memory_service=service,
    )

    async def say(text, session_id):
        await sessions.create_session(**SAM, session_id=session_id)
        async for _ in runner.run_async(
            user_id="sam", session_id=session_id, new_message=content(text)
        ):
            pass
        session = await sessions.get_session(**SAM, session_id=session_id)
        await service.add_session_to_memory(session)

    async def main():
        await say("My dog is called Rex", "1")
        await say("What is my dog called?", "2")

    asyncio.run(main())
    assert "Rex" not in model.seen[0].replace("My dog is called Rex", "", 1)
    assert "PAST_CONVERSATIONS" in model.seen[1] and "My dog is called Rex" in model.seen[1]


def test_adding_events_again_saves_only_new_ones():
    memory = Memory()
    service = MemorbitMemoryService(memory)
    first, second = said("1", "Likes tea"), said("2", "Noted", author="bot")
    for events in ([first], [first, second], [said("3", "  ")]):
        asyncio.run(service.add_events_to_memory(**SAM, events=events, session_id="s"))
    assert sorted(r.text for r in memory.recent(user_id="sam", agent_id="app")) == [
        "Likes tea",
        "Noted",
    ]


def test_a_deleted_message_does_not_come_back():
    memory = Memory()
    service = MemorbitMemoryService(memory, max_search_results=1)
    events = [said("1", "My secret is tea"), said("2", "I like tea and cake")]
    add = lambda: asyncio.run(service.add_events_to_memory(**SAM, events=events, session_id="s"))
    add()
    [entry] = asyncio.run(service.search_memory(**SAM, query="secret")).memories
    asyncio.run(service.delete_memory(**SAM, memory_id=entry.id))
    add()
    assert found(service, "secret") == []
    assert found(service, "tea") == ["I like tea and cake"]
    assert "secret" not in str(memory.recent(user_id="sam", agent_id="app"))
    assert "secret" not in str(memory.history(entry.id, user_id="sam", agent_id="app"))


def test_facts_can_be_added_directly_and_deleted():
    memory = Memory()
    service = MemorbitMemoryService(memory)
    fact = MemoryEntry(content=content("Likes tea"), author="user", custom_metadata={"n": 1})
    asyncio.run(service.add_memory(**SAM, memories=[fact]))
    [entry] = asyncio.run(service.search_memory(**SAM, query="tea")).memories
    assert (entry.author, entry.custom_metadata) == ("user", {"n": 1})
    asyncio.run(service.delete_memory(**SAM, memory_id=entry.id))
    assert memory.recent(user_id="sam", agent_id="app") == []


def test_users_and_apps_are_kept_apart_but_shared_memories_are_found():
    memory = Memory()
    service = MemorbitMemoryService(memory)
    asyncio.run(service.add_events_to_memory(**SAM, events=[said("1", "Likes tea")]))
    memory.add("Drinks tea at five", user_id="sam")
    assert len(found(service, "tea")) == 2
    assert found(service, "tea", user_id="ann") == []
    assert found(service, "tea", app_name="other") == ["Drinks tea at five"]


def test_a_service_can_keep_a_teams_memories():
    memory = team_memory()
    service = MemorbitMemoryService(memory, space=lambda user_id: "payments")
    ann = {"app_name": "app", "user_id": "ann"}

    async def main():
        events = [said("1", "Deploys need two reviews")]
        for _ in range(2):
            await service.add_events_to_memory(**ann, events=events, session_id="s")
        await service.add_memory(**ann, memories=[MemoryEntry(content=content("Deploys are fun"))])
        found = (await service.search_memory(**SAM, query="deploys")).memories
        assert len(found) == 3
        with pytest.raises(AccessDenied):
            await service.add_events_to_memory(**SAM, events=events, session_id="s2")
        with pytest.raises(AccessDenied):
            await service.search_memory(app_name="app", user_id="eve", query="deploys")
        with pytest.raises(AccessDenied):
            await service.delete_memory(**SAM, memory_id=found[0].id)
        await service.delete_memory(**ann, memory_id=found[0].id)
        assert len((await service.search_memory(**SAM, query="deploys")).memories) == 2

    asyncio.run(main())
    assert memory.recent(user_id="ann", agent_id="app") == []
    assert shared(memory) == ["Deploys are on Tuesdays"]  # The rest is the app's own.
