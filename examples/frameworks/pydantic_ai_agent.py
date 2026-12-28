"""A Pydantic AI agent that remembers each user.

    pip install memorbit pydantic-ai
    python examples/frameworks/pydantic_ai_agent.py openai:gpt-6-luna

memorbit needs no adapter here. MemoryTools has plain methods, which Pydantic AI turns
into tools, and recall() writes a paragraph for the instructions.
"""

import sys
from typing import Any

from pydantic_ai import Agent

from memorbit import Memory, SQLiteStore
from memorbit.tools import MemoryTools


def ask(memory: Memory, model: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    mine = MemoryTools(memory, user_id=user_id)
    agent = Agent(
        model,
        instructions=f"You are a helpful assistant.\n\n{mine.recall(text)}",
        tools=[mine.save_memory, mine.search_memory, mine.forget_memory],
    )
    return str(agent.run_sync(text).output)


if __name__ == "__main__":
    with Memory(SQLiteStore("memories.db")) as memory:
        print(ask(memory, sys.argv[1], "sam", "Please remember that my dog is called Rex."))
        print(ask(memory, sys.argv[1], "sam", "What is my dog called?"))
