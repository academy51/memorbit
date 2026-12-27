"""Memory for LlamaIndex agents. Needs `pip install memorbit[llama-index]`."""

from __future__ import annotations

import asyncio
from typing import Any

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.memory import BaseMemoryBlock
from llama_index.core.tools import FunctionTool
from pydantic import Field, PrivateAttr

from ._core import Memory
from ._ids import add_once
from .tools import MemoryTools

__all__ = ["MemorbitMemoryBlock"]


class MemorbitMemoryBlock(BaseMemoryBlock[str]):
    """Adds what memorbit knows about a user to a LlamaIndex Memory.

        block = MemorbitMemoryBlock(memory, user_id="sam")
        agent = FunctionAgent(llm=llm, tools=block.tools())
        await agent.run("...", memory=llama_index.core.memory.Memory.from_defaults(memory_blocks=[block]))

    It looks up memories that match the user's last message. The tools let the
    agent save, search and forget them.

    LlamaIndex can also hand over old messages when a conversation gets too long.
    With accept_short_term_memory=True the user's messages among them are saved.
    It is off by default, because most messages are not worth remembering.
    """

    name: str = "memorbit"
    accept_short_term_memory: bool = False
    limit: int = Field(default=5, description="How many memories to add at most.")

    _memory: Memory = PrivateAttr()
    _user_id: str = PrivateAttr()
    _agent_id: str | None = PrivateAttr()

    def __init__(
        self, memory: Memory, *, user_id: str, agent_id: str | None = None, **options: Any
    ) -> None:
        super().__init__(**options)
        self._memory = memory
        self._user_id = user_id
        self._agent_id = agent_id

    def tools(self) -> list[FunctionTool]:
        mine = self._tools()
        return [
            FunctionTool.from_defaults(function)
            for function in (mine.save_memory, mine.search_memory, mine.forget_memory)
        ]

    async def _aget(self, messages: list[ChatMessage] | None = None, **block_kwargs: Any) -> str:
        said = [text for m in messages or [] if (text := _user_text(m))]
        if not said:
            return ""
        return await asyncio.to_thread(self._tools().recall, said[-1], limit=self.limit)

    async def _aput(self, messages: list[ChatMessage]) -> None:
        for text in filter(None, map(_user_text, messages)):
            await asyncio.to_thread(
                add_once,
                self._memory,
                text,
                key=("llama_index", text),
                user_id=self._user_id,
                agent_id=self._agent_id,
            )

    def _tools(self) -> MemoryTools:
        return MemoryTools(self._memory, user_id=self._user_id, agent_id=self._agent_id)


def _user_text(message: ChatMessage) -> str:
    return (message.content or "").strip() if message.role == MessageRole.USER else ""
