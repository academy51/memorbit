"""A LlamaIndex agent that remembers each user.

    pip install "memorbit[llama-index]" llama-index-llms-openai
    python examples/frameworks/llama_index_agent.py gpt-6-luna

The memory block puts matching memories in the prompt. Its tools let the agent save,
search and forget them.
"""

import asyncio
import sys
from typing import Any

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.memory import Memory as ChatMemory

from memorbit import Memory, SQLiteStore
from memorbit.llama_index import MemorbitMemoryBlock


async def ask(memory: Memory, llm: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    block = MemorbitMemoryBlock(memory, user_id=user_id)
    agent = FunctionAgent(llm=llm, tools=block.tools(), streaming=False)
    return str(await agent.run(text, memory=ChatMemory.from_defaults(memory_blocks=[block])))


async def main() -> None:
    from llama_index.llms.openai import OpenAI

    llm = OpenAI(model=sys.argv[1])
    with Memory(SQLiteStore("memories.db")) as memory:
        print(await ask(memory, llm, "sam", "Please remember that my dog is called Rex."))
        print(await ask(memory, llm, "sam", "What is my dog called?"))


if __name__ == "__main__":
    asyncio.run(main())
