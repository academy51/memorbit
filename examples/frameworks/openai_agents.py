"""An agent in the OpenAI Agents SDK that remembers each user.

    pip install memorbit openai-agents
    python examples/frameworks/openai_agents.py gpt-6-luna

memorbit needs no adapter here. MemoryTools has plain methods, which the SDK turns into
tools, and recall() writes a paragraph for the instructions.
"""

import sys
from typing import Any

from agents import Agent, Runner, function_tool

from memorbit import Memory, SQLiteStore
from memorbit.tools import MemoryTools


def ask(memory: Memory, model: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    mine = MemoryTools(memory, user_id=user_id)
    agent = Agent(
        name="Assistant",
        instructions=f"You are a helpful assistant.\n\n{mine.recall(text)}",
        model=model,
        tools=[
            function_tool(t) for t in (mine.save_memory, mine.search_memory, mine.forget_memory)
        ],
    )
    return str(Runner.run_sync(agent, text).final_output)


if __name__ == "__main__":
    with Memory(SQLiteStore("memories.db")) as memory:
        print(ask(memory, sys.argv[1], "sam", "Please remember that my dog is called Rex."))
        print(ask(memory, sys.argv[1], "sam", "What is my dog called?"))
