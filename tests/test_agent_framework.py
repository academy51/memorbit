import asyncio

import pytest

pytest.importorskip("agent_framework")

from agent_framework import (
    Agent,
    BaseChatClient,
    ChatResponse,
    Content,
    FunctionInvocationLayer,
    Message,
)
from teams import TEAM, broken, shared, team_memory

from memorbit import Memory
from memorbit.agent_framework import MemorbitContextProvider


class ScriptedClient(FunctionInvocationLayer, BaseChatClient):
    """Gives prepared answers and records what it was sent."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)
        self.seen = []

    async def _inner_get_response(self, *, messages, stream, options, **kwargs):
        self.seen.append(f"{options.get('instructions')} {[m.text for m in messages]}")
        answer = self.answers.pop(0)
        if not isinstance(answer, str):
            name, arguments = answer
            answer = Content.from_function_call(call_id="1", name=name, arguments=arguments)
        return ChatResponse(messages=[Message(role="assistant", contents=[answer])])


def say(client, memory, text, user="sam"):
    provider = MemorbitContextProvider(memory, user_id=lambda session: session.state["user"])
    agent = Agent(client, "Be brief.", context_providers=[provider])

    async def main():
        session = agent.create_session()
        session.state["user"] = user
        return await agent.run(text, session=session)

    return asyncio.run(main()).text


def test_a_saved_fact_reaches_a_later_conversation():
    memory = Memory(keep_sources=True)
    client = ScriptedClient(("save_memory", {"text": "Has a dog called Rex"}), "Noted.")
    assert say(client, memory, "My dog is called Rex") == "Noted."
    [record] = memory.recent(user_id="sam")
    assert (record.text, record.source) == ("Has a dog called Rex", "My dog is called Rex")

    client = ScriptedClient("Rex!", "No idea.")
    say(client, memory, "What is my dog called?")
    assert "Be brief." in client.seen[0] and "Has a dog called Rex" in client.seen[0]
    say(client, memory, "What is my dog called?", user="ann")
    assert "Rex" not in client.seen[1]


def test_a_session_without_a_user_is_refused():
    provider = MemorbitContextProvider(Memory(), user_id=lambda session: session.state["user"])
    agent = Agent(ScriptedClient("Hi."), context_providers=[provider])
    with pytest.raises(KeyError):
        asyncio.run(agent.run("Hello"))


def test_an_agent_can_have_a_teams_memories_next_to_the_users_own():
    memory = team_memory(keep_sources=True)

    def ask(user, *answers):
        client = ScriptedClient(*answers)
        providers = [
            MemorbitContextProvider(memory, user_id=user),
            MemorbitContextProvider(memory, user_id=user, space=lambda session: "payments"),
        ]
        asyncio.run(Agent(client, context_providers=providers).run("When are deploys?"))
        return client.seen

    save = ("save_shared_memory", {"text": "Deploys need two reviews"})
    assert "Deploys are on Tuesdays" in ask("sam", save, "Sorry.")[0]
    assert len(shared(memory)) == 1
    ask("ann", save, "Saved.")
    assert shared(memory)[0] == "Deploys need two reviews"
    assert memory.recent(user_id="ann", **TEAM)[0].source is None
    ask("ann", ("save_memory", {"text": "Likes tea"}), "Saved.")
    assert memory.recent(user_id="ann")[0].source == "When are deploys?"
    assert "Tuesdays" not in ask("eve", "Hello.")[0]


def test_the_agent_still_answers_if_the_check_fails(caplog):
    say(ScriptedClient("Hello."), Memory(access=broken), "Hi")
    assert "no answer" in caplog.text
