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
from .tools import MemoryTools, tools_for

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

    With space, this block uses the memories of a team or project instead, and the
    Memory's access check decides what the user may do. Its tools have names of their own,
    so an agent can have both kinds of block.
    """

    name: str = "memorbit"
    accept_short_term_memory: bool = False
    limit: int = Field(default=5, description="How many memories to add at most.")

    _memory: Memory = PrivateAttr()
    _user_id: str = PrivateAttr()
    _agent_id: str | None = PrivateAttr()
    _space: str | None = PrivateAttr()

    def __init__(
        self,
        memory: Memory,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
        **options: Any,
    ) -> None:
        if space is not None:  # The names of blocks must differ.
            options = {"name": "memorbit_shared", **options}
        super().__init__(**options)
        self._memory = memory
        self._user_id = user_id
        self._agent_id = agent_id
        self._space = space

    def tools(self) -> list[FunctionTool]:
        return [FunctionTool.from_defaults(function) for function in self._tools()._for_agent()]

    async def _aget(self, messages: list[ChatMessage] | None = None, **block_kwargs: Any) -> str:
        said = [text for m in messages or [] if (text := _user_text(m))]
        if not said:
            return ""
        return await asyncio.to_thread(self._tools()._recall_if_allowed, said[-1], limit=self.limit)

    async def _aput(self, messages: list[ChatMessage]) -> None:
        for text in filter(None, map(_user_text, messages)):
            await asyncio.to_thread(
                add_once,
                self._memory,
                text,
                key=("llama_index", text),
                user_id=self._user_id,
                agent_id=self._agent_id,
                space=self._space,
            )

    def _tools(self) -> MemoryTools:
        return tools_for(
            self._memory, user_id=self._user_id, agent_id=self._agent_id, space=self._space
        )


def _user_text(message: ChatMessage) -> str:
    return (message.content or "").strip() if message.role == MessageRole.USER else ""
