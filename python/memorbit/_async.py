from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from datetime import datetime, timedelta
from inspect import isawaitable
from types import EllipsisType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar, cast

from ._core import Memory, Store
from ._custom import CustomStore
from ._models import Access, Learned, Merged, Record, SearchResult

if TYPE_CHECKING:  # Not a dependency, and typing has no Self before Python 3.11.
    from typing_extensions import Self

P = ParamSpec("P")
A = TypeVar("A")
T = TypeVar("T")

_loop: ContextVar[asyncio.AbstractEventLoop] = ContextVar("memorbit_loop")


class AsyncMemory:
    """Memory for async code. It has the same methods, and each one is awaited.

    The work runs on threads of its own, so the event loop stays free. The
    embedder, the model and the access check may be normal or async functions. Async
    ones run on the caller's event loop, so they can share an HTTP client with the rest of the app.

    Cancelling a call stops the wait, but a change that has started may still be
    saved. At most max_threads calls run at once, and the others wait their turn.
    """

    def __init__(
        self,
        store: Store | CustomStore | None = None,
        *,
        embedder: Callable[[str], Iterable[float] | Awaitable[Iterable[float]]]
        | Literal["local"]
        | None = None,
        embedding_model: str | None = None,
        model: Callable[[str], str | Awaitable[str]] | None = None,
        keep_sources: bool = False,
        keep_expired: timedelta | None = timedelta(0),
        access: Callable[[Access], bool | Awaitable[bool]] | None = None,
        max_threads: int = 16,
    ) -> None:
        self._memory = Memory(
            store,
            embedder=_blocking(embedder) if callable(embedder) else embedder,
            embedding_model=embedding_model,
            model=_blocking(model) if model else None,
            keep_sources=keep_sources,
            keep_expired=keep_expired,
            access=_blocking(access) if access else None,
        )
        # Not asyncio's shared threads: an async embedder may need one of those,
        # for example to look up a host name, while every one waits for it.
        self._threads = ThreadPoolExecutor(max_threads, thread_name_prefix="memorbit")

    async def _run(self, method: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        loop = asyncio.get_running_loop()
        context = copy_context()
        context.run(_loop.set, loop)
        call = functools.partial(method, *args, **kwargs)
        return await loop.run_in_executor(self._threads, lambda: context.run(call))

    async def add(
        self,
        text: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source: str | None = None,
        id: str | None = None,
        expires_at: datetime | None = None,
        space: str | None = None,
    ) -> Record:
        """See Memory.add."""
        return await self._run(
            self._memory.add,
            text,
            user_id=user_id,
            agent_id=agent_id,
            metadata=metadata,
            source=source,
            id=id,
            expires_at=expires_at,
            space=space,
        )

    async def learn(
        self,
        messages: str | Iterable[Mapping[str, Any]],
        *,
        user_id: str,
        agent_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        instructions: str | None = None,
        space: str | None = None,
    ) -> Learned:
        """See Memory.learn."""
        return await self._run(
            self._memory.learn,
            messages,
            user_id=user_id,
            agent_id=agent_id,
            metadata=metadata,
            instructions=instructions,
            space=space,
        )

    async def merge_duplicates(
        self,
        *,
        user_id: str,
        agent_id: str | None = None,
        use_model: bool = False,
        space: str | None = None,
    ) -> list[Merged]:
        """See Memory.merge_duplicates."""
        return await self._run(
            self._memory.merge_duplicates,
            user_id=user_id,
            agent_id=agent_id,
            use_model=use_model,
            space=space,
        )

    async def search(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        limit: int = 5,
        as_of: datetime | None = None,
        space: str | None = None,
    ) -> list[SearchResult]:
        """See Memory.search."""
        return await self._run(
            self._memory.search,
            query,
            user_id=user_id,
            agent_id=agent_id,
            limit=limit,
            as_of=as_of,
            space=space,
        )

    async def get(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> Record | None:
        """See Memory.get."""
        return await self._run(
            self._memory.get, id, user_id=user_id, agent_id=agent_id, space=space
        )

    async def recent(
        self,
        *,
        user_id: str,
        agent_id: str | None = None,
        limit: int | None = None,
        space: str | None = None,
    ) -> list[Record]:
        """See Memory.recent."""
        return await self._run(
            self._memory.recent,
            user_id=user_id,
            agent_id=agent_id,
            limit=limit,
            space=space,
        )

    async def history(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> list[Record]:
        """See Memory.history."""
        return await self._run(
            self._memory.history, id, user_id=user_id, agent_id=agent_id, space=space
        )

    async def update(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        text: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source: str | None = None,
        expires_at: datetime | EllipsisType | None = ...,
        space: str | None = None,
    ) -> Record | None:
        """See Memory.update."""
        return await self._run(
            self._memory.update,
            id,
            user_id=user_id,
            agent_id=agent_id,
            text=text,
            metadata=metadata,
            source=source,
            expires_at=expires_at,
            space=space,
        )

    async def forget(
        self,
        id: str,
        *,
        user_id: str,
        agent_id: str | None = None,
        space: str | None = None,
    ) -> bool:
        """See Memory.forget."""
        return await self._run(
            self._memory.forget, id, user_id=user_id, agent_id=agent_id, space=space
        )

    async def forget_agent(
        self,
        *,
        user_id: str,
        agent_id: str,
        space: str | None = None,
    ) -> int:
        """See Memory.forget_agent."""
        return await self._run(
            self._memory.forget_agent, user_id=user_id, agent_id=agent_id, space=space
        )

    async def forget_user(self, *, user_id: str) -> int:
        """See Memory.forget_user."""
        return await self._run(self._memory.forget_user, user_id=user_id)

    async def forget_space(self, *, space: str, user_id: str) -> int:
        """See Memory.forget_space."""
        return await self._run(self._memory.forget_space, space=space, user_id=user_id)

    async def forget_expired(self) -> int:
        """See Memory.forget_expired."""
        return await self._run(self._memory.forget_expired)

    async def embed_missing(self) -> int:
        """See Memory.embed_missing."""
        return await self._run(self._memory.embed_missing)

    async def close(self) -> None:
        """See Memory.close."""
        await self._run(self._memory.close)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


def _blocking(function: Callable[[A], T | Awaitable[T]]) -> Callable[[A], T]:
    """Let a worker thread call a function that may be async, and wait for it."""

    def call(argument: A) -> T:
        result = function(argument)
        if not isawaitable(result):
            return result
        loop = _loop.get()
        future = asyncio.run_coroutine_threadsafe(_finish(cast(Awaitable[T], result)), loop)
        # A loop that has closed never finishes it, and the thread would hang.
        while not wait([future], timeout=1).done:
            if loop.is_closed():
                raise RuntimeError("the event loop closed before the call finished")
        return future.result()

    return call


async def _finish(result: Awaitable[T]) -> T:
    return await result
