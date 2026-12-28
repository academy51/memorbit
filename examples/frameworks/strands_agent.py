"""A Strands agent that remembers each user.

    pip install "memorbit[strands]"
    python examples/frameworks/strands_agent.py <a model id on Amazon Bedrock>

Strands' memory manager adds matching memories to each model call. The agent also gets
tools to search, save, correct and forget them.
"""

import sys
from typing import Any

from strands import Agent
from strands.memory import MemoryManager

from memorbit import Memory, SQLiteStore
from memorbit.strands import MemorbitMemoryStore


def ask(memory: Memory, model: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    store = MemorbitMemoryStore(memory, user_id=user_id)
    agent = Agent(model=model, memory_manager=MemoryManager(stores=[store]), callback_handler=None)
    return str(agent(text)).strip()


if __name__ == "__main__":
    with Memory(SQLiteStore("memories.db")) as memory:
        print(ask(memory, sys.argv[1], "sam", "Please remember that my dog is called Rex."))
        print(ask(memory, sys.argv[1], "sam", "What is my dog called?"))
