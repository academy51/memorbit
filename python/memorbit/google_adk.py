"""Memory for Google ADK agents. Needs `pip install memorbit[google-adk]`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

from ._core import Memory
from ._ids import add_once
from ._models import Record

__all__ = ["MemorbitMemoryService"]

_KEY = "google_adk"


class MemorbitMemoryService(BaseMemoryService):
    """Keeps ADK's long-term memory in memorbit.

    Pass it to a Runner as memory_service, and give the agent ADK's own
    preload_memory or load_memory tool. ADK's user_id is memorbit's user_id, and
    its app_name becomes the agent_id, so apps keep their memories apart. A search
    also finds the memories that all of the user's agents share.

    As in ADK's other services, adding a session saves what was said in it, one
    memory for each message with text. Adding it again saves only what is new, and
    does not bring back messages that were deleted with delete_memory. To save
    chosen facts instead, call add_memory.

    With space, everything goes to the memories of a team or project instead, also the
    sessions you add, so the whole team can find what was said in them. It is a name, or a
    function that takes the user_id. The Memory's access check decides what the user may
    do. To give an agent a team's memories next to the user's own, keep this service for
    the user and add the tools of memorbit.tools.SharedMemoryTools to the agent.
    """

    def __init__(
        self,
        memory: Memory,
        *,
        space: str | Callable[[str], str] | None = None,
        max_search_results: int = 10,
    ) -> None:
        self._memory = memory
        self._space = space
        self._limit = max_search_results

    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        scope = self._scope(app_name, user_id)

        def save() -> None:
            for event in events:
                text = "" if event.partial else _text(event.content)
                if not text:
                    continue
                said_at = datetime.fromtimestamp(event.timestamp, timezone.utc).isoformat()
                saved = {"author": event.author, "timestamp": said_at}
                add_once(
                    self._memory,
                    text,
                    key=(_KEY, session_id, event.id),
                    **scope,
                    metadata={**(custom_metadata or {}), _KEY: {**saved, "session_id": session_id}},
                )

        await asyncio.to_thread(save)

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        scope = self._scope(app_name, user_id)

        def save() -> None:
            for entry in memories:
                if text := _text(entry.content):
                    self._memory.add(
                        text,
                        **scope,
                        metadata={
                            **(custom_metadata or {}),
                            **entry.custom_metadata,
                            _KEY: {"author": entry.author, "timestamp": entry.timestamp},
                        },
                    )

        await asyncio.to_thread(save)

    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        scope = self._scope(app_name, user_id)

        def search() -> list[Record]:
            limit = self._limit
            while True:
                found = self._memory.search(query, limit=limit, **scope)
                records = [r.record for r in found if not _is_deleted(r.record)]
                if len(records) >= self._limit or len(found) < limit:
                    return records[: self._limit]
                limit *= 2

        records = await asyncio.to_thread(search)
        return SearchMemoryResponse(memories=[_to_entry(record) for record in records])

    async def delete_memory(
        self, *, app_name: str, user_id: str, memory_id: str | None = None
    ) -> None:
        if not memory_id:
            return

        def delete() -> None:
            scope = self._scope(app_name, user_id)
            record = self._memory.get(memory_id, **scope)
            if not record or _is_deleted(record):
                return
            self._memory.forget(memory_id, **scope)
            if "session_id" in record.metadata.get(_KEY, {}):
                # A mark without the words, so that adding the session again
                # does not bring the message back.
                self._memory.add("-", id=memory_id, metadata={_KEY: {"deleted": True}}, **scope)

        await asyncio.to_thread(delete)

    def _scope(self, app_name: str, user_id: str) -> dict[str, Any]:
        space = self._space(user_id) if callable(self._space) else self._space
        return {"user_id": user_id, "agent_id": app_name, "space": space}


def _text(content: types.Content | None) -> str:
    parts = (content.parts if content else None) or []
    return "\n".join(part.text for part in parts if part.text and not part.thought).strip()


def _is_deleted(record: Record) -> bool:
    return bool(record.metadata.get(_KEY, {}).get("deleted"))


def _to_entry(record: Record) -> MemoryEntry:
    saved = record.metadata.get(_KEY, {})
    author = saved.get("author")
    return MemoryEntry(
        id=record.id,
        content=types.Content(
            role="user" if author in (None, "user") else "model",
            parts=[types.Part(text=record.text)],
        ),
        author=author,
        timestamp=saved.get("timestamp") or record.valid_from.isoformat(),
        custom_metadata={k: v for k, v in record.metadata.items() if k != _KEY},
    )
