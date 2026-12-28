"""Memory for Strands agents. Needs `pip install memorbit[strands]`."""

from __future__ import annotations

import asyncio
from typing import Any

from strands import tool
from strands.memory import ExtractionConfig, MemoryEntry
from strands.memory.types import SearchOptions
from strands.types.tools import AgentTool

from ._core import Memory
from ._ids import add_once
from .tools import MemoryTools

__all__ = ["MemorbitMemoryStore"]


class MemorbitMemoryStore:
    """One user's memories as a store for the Strands MemoryManager.

        Agent(memory_manager=MemoryManager(stores=[MemorbitMemoryStore(memory, user_id="sam")]))

    The manager adds matching memories to each model call and gives the agent a
    search_memory tool. This store adds save_memory, which can also correct a
    memory, and forget_memory. You do not need the manager's own add_memory tool.

    With writable=False the agent can only search. extraction is Strands' setting
    for saving facts automatically, and needs an extractor.
    """

    def __init__(
        self,
        memory: Memory,
        *,
        user_id: str,
        agent_id: str | None = None,
        name: str = "memorbit",
        description: str | None = None,
        max_search_results: int | None = None,
        writable: bool = True,
        extraction: ExtractionConfig | bool | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.max_search_results = max_search_results
        self.writable = writable
        self.extraction = extraction
        self._memory = memory
        self._user_id = user_id
        self._agent_id = agent_id

    async def search(self, query: str, options: SearchOptions | None = None) -> list[MemoryEntry]:
        limit = (options or {}).get("max_search_results") or self.max_search_results or 5
        found = await asyncio.to_thread(
            self._memory.search,
            query,
            user_id=self._user_id,
            agent_id=self._agent_id,
            limit=limit,
        )
        # Strands shows the model only the content, and correcting a memory takes its id.
        return [
            MemoryEntry(
                content=f"[{r.record.id}] {r.record.text}",
                metadata={"id": r.record.id, "score": r.score},
            )
            for r in found
        ]

    async def add(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        # Strands may repeat a write, so the same text is saved once.
        await asyncio.to_thread(
            add_once,
            self._memory,
            content,
            key=("strands", content),
            user_id=self._user_id,
            agent_id=self._agent_id,
            metadata=metadata,
        )

    def get_tools(self) -> list[AgentTool]:
        if not self.writable:
            return []
        tools = MemoryTools(self._memory, user_id=self._user_id, agent_id=self._agent_id)
        return [tool(tools.save_memory), tool(tools.forget_memory)]
