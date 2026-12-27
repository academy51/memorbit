"""Memory for Microsoft Agent Framework. Needs `pip install memorbit[agent-framework]`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from agent_framework import (
    AgentSession,
    ContextProvider,
    SessionContext,
    SupportsAgentRun,
    tool,
)

from ._core import Memory
from .tools import MemoryTools

__all__ = ["MemorbitContextProvider"]


class MemorbitContextProvider(ContextProvider):
    """Lets an agent remember its users. Pass it in the agent's context_providers.

    Before each run it adds memories that match the user's message to the
    instructions, and gives the agent tools to save, search and forget memories.

    user_id says whose memories to use. If one agent serves several users, pass a
    function that takes the session, such as lambda session: session.state["user"].
    The model cannot choose it.
    """

    def __init__(
        self,
        memory: Memory,
        *,
        user_id: str | Callable[[AgentSession], str],
        agent_id: str | None = None,
        limit: int = 5,
        source_id: str = "memorbit",
    ) -> None:
        super().__init__(source_id)
        self._memory = memory
        self._user_id = user_id
        self._agent_id = agent_id
        self._limit = limit

    async def before_run(
        self,
        *,
        agent: SupportsAgentRun,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        user_id = self._user_id if isinstance(self._user_id, str) else self._user_id(session)
        mine = MemoryTools(self._memory, user_id=user_id, agent_id=self._agent_id)
        said = [m.text for m in context.input_messages if m.role == "user" and m.text]
        message = said[-1] if said else ""

        def save_memory(text: str, replaces: str | None = None) -> str:
            return mine.save(text, replaces=replaces, source=message)

        save_memory.__doc__ = MemoryTools.save_memory.__doc__
        context.extend_tools(
            self.source_id, [tool(f) for f in (save_memory, mine.search_memory, mine.forget_memory)]
        )
        if recalled := await asyncio.to_thread(mine.recall, message, limit=self._limit):
            context.extend_instructions(self.source_id, recalled)
