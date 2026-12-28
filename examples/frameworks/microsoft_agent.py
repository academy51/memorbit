"""A Microsoft Agent Framework agent that remembers each user.

    pip install "memorbit[agent-framework]" agent-framework-openai
    python examples/frameworks/microsoft_agent.py gpt-6-luna

The context provider recalls memories before each answer, and gives the agent tools to
save, search and forget them.
"""

import asyncio
import sys
from typing import Any

from agent_framework import Agent

from memorbit import Memory, SQLiteStore
from memorbit.agent_framework import MemorbitContextProvider


async def ask(memory: Memory, client: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    provider = MemorbitContextProvider(memory, user_id=lambda session: session.state["user"])
    agent = Agent(client, "You are a helpful assistant.", context_providers=[provider])
    session = agent.create_session()
    session.state["user"] = user_id  # Take it from your login.
    return (await agent.run(text, session=session)).text


async def main() -> None:
    from agent_framework.openai import OpenAIChatClient

    client = OpenAIChatClient(model=sys.argv[1])
    with Memory(SQLiteStore("memories.db")) as memory:
        print(await ask(memory, client, "sam", "Please remember that my dog is called Rex."))
        print(await ask(memory, client, "sam", "What is my dog called?"))


if __name__ == "__main__":
    asyncio.run(main())
