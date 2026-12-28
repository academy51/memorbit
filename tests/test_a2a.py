"""Talks to the example agent through a real A2A client, without a network."""

import asyncio
import runpy
from pathlib import Path

import pytest

pytest.importorskip("a2a")
pytest.importorskip("starlette")

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_message_text, new_text_message
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import Role, SendMessageRequest
from teams import TEAM, team_memory

from memorbit import AccessDenied, Memory
from memorbit.a2a import memory_for

EXAMPLE = runpy.run_path(str(Path(__file__).parent.parent / "examples" / "a2a_agent.py"))


def send(memory, token, text):
    async def main():
        transport = httpx.ASGITransport(EXAMPLE["make_app"](memory))
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(transport=transport, headers=headers) as http:
            client = await create_client(
                EXAMPLE["URL"], ClientConfig(httpx_client=http, streaming=False)
            )
            request = SendMessageRequest(message=new_text_message(text, role=Role.ROLE_USER))
            return [get_message_text(r.message) async for r in client.send_message(request)]

    return asyncio.run(main())


def test_each_caller_has_their_own_memory():
    memory = Memory()
    send(memory, "token-of-sam", "My dog is called Rex")
    assert "Rex" in send(memory, "token-of-sam", "Is my dog hungry?")[0]
    assert send(memory, "token-of-ann", "Is my dog hungry?") == ["I remember nothing about that."]
    [record] = [r for r in memory.recent(user_id="sam", agent_id="a2a-example") if "Rex" in r.text]
    assert record.agent_id == "a2a-example"


def test_a_caller_without_authentication_gets_nothing():
    memory = Memory()
    with pytest.raises(Exception):
        send(memory, "wrong", "My dog is called Rex")
    with pytest.raises(PermissionError, match="no authenticated caller"):
        memory_for(RequestContext(ServerCallContext()), memory)


def test_the_user_can_come_from_elsewhere():
    memory = Memory()
    memory.add("Likes tea", user_id="sam")
    context = RequestContext(ServerCallContext(state={"person": "sam"}))
    tools = memory_for(context, memory, user_id=lambda c: c.call_context.state["person"])
    assert "Likes tea" in tools.recall("tea?")


def test_a_caller_can_reach_a_teams_memories_if_the_check_allows():
    memory = team_memory()
    context = RequestContext(ServerCallContext())
    sams, eves = (
        memory_for(context, memory, user_id=lambda _: name, **TEAM) for name in ("sam", "eve")
    )
    assert "Tuesdays" in sams.recall("deploys")
    assert "not allowed" in sams.save_shared_memory("x")
    with pytest.raises(AccessDenied):
        eves.recall("deploys")
