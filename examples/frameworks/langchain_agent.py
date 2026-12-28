"""A LangChain agent that remembers each user.

    pip install "memorbit[langchain]" langchain-openai
    python examples/frameworks/langchain_agent.py openai:gpt-6-luna

The middleware adds matching memories to the prompt, and gives the agent tools to
save, search and forget them. Any model that LangChain knows will do.
"""

import sys
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent

from memorbit import Memory, SQLiteStore
from memorbit.langchain import MemorbitMiddleware


@dataclass
class Context:
    user_id: str


def ask(memory: Memory, model: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    agent = create_agent(model, middleware=[MemorbitMiddleware(memory)], context_schema=Context)
    # Take user_id from your login. The model never sees or picks it.
    result = agent.invoke({"messages": [("user", text)]}, context=Context(user_id))
    return result["messages"][-1].text


if __name__ == "__main__":
    with Memory(SQLiteStore("memories.db")) as memory:
        print(ask(memory, sys.argv[1], "sam", "Please remember that my dog is called Rex."))
        print(ask(memory, sys.argv[1], "sam", "What is my dog called?"))
