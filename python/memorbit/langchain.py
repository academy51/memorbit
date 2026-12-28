"""Memory for LangChain agents. Needs `pip install memorbit[langchain]`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Annotated, Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.tools import ToolRuntime
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langgraph.channels import UntrackedValue
from langgraph.runtime import Runtime
from typing_extensions import NotRequired

from ._core import Memory
from .tools import MemoryTools, SharedMemoryTools, tools_for

__all__ = ["MemorbitMiddleware"]


class _State(AgentState[Any]):
    # Untracked, so that a checkpoint never holds a copy of someone's memories.
    memorbit_recalled: NotRequired[Annotated[str, UntrackedValue, PrivateStateAttr]]


class _SharedState(AgentState[Any]):
    memorbit_shared_recalled: NotRequired[Annotated[str, UntrackedValue, PrivateStateAttr]]


class MemorbitMiddleware(AgentMiddleware[Any, Any, Any]):
    """Lets an agent made with create_agent remember its users.

    Before each run it looks up memories that match the user's message and adds
    them to the system prompt. It also gives the agent tools to save, search and
    forget memories.

    user_id says whose memories to use. Pass a function that takes the run's
    context. By default it is the context's user_id. The model cannot choose it.

    With space, a function from the context to the name of a team or project, the
    middleware uses the memories of that space instead. The Memory's access check decides
    what the user may do. The tools then have names of their own, so an agent can have one
    middleware for the user's memories and one for the team's.
    """

    state_schema: type[AgentState[Any]] = _State

    def __init__(
        self,
        memory: Memory,
        *,
        user_id: Callable[[Any], str] | None = None,
        agent_id: str | None = None,
        space: Callable[[Any], str] | None = None,
        limit: int = 5,
    ) -> None:
        super().__init__()
        self._memory = memory
        self._user_id = user_id or _user_in_context
        self._agent_id = agent_id
        self._limit = limit
        self._space = space
        self._recalled = "memorbit_recalled"
        if space:
            self.state_schema = _SharedState
            self._recalled = "memorbit_shared_recalled"
        self.tools: Sequence[BaseTool] = self._make_shared_tools() if space else self._make_tools()

    @property
    def name(self) -> str:
        # LangChain refuses two middlewares with the same name.
        return "MemorbitSharedMiddleware" if self._space else "MemorbitMiddleware"

    def before_agent(self, state: Any, runtime: Runtime[Any]) -> dict[str, Any]:
        return {self._recalled: self._recall(state["messages"], runtime.context)}

    async def abefore_agent(self, state: Any, runtime: Runtime[Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self.before_agent, state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._with_memories(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(await asyncio.to_thread(self._with_memories, request))

    def _with_memories(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        recalled = request.state.get(self._recalled)
        if recalled is None:  # The run continues from a checkpoint, which has no copy.
            recalled = self._recall(request.state["messages"], request.runtime.context)
        if not recalled:
            return request
        before = request.system_message.content_blocks if request.system_message else []
        blocks: list[Any] = [*before, {"type": "text", "text": recalled}]
        return request.override(system_message=SystemMessage(content=blocks))

    def _recall(self, messages: Sequence[AnyMessage], context: Any) -> str:
        return self._for(context)._recall_if_allowed(_last_user_text(messages), limit=self._limit)

    def _for(self, context: Any) -> MemoryTools:
        return tools_for(
            self._memory,
            user_id=self._user_id(context),
            agent_id=self._agent_id,
            space=self._space(context) if self._space else None,
        )

    def _make_shared_tools(self) -> list[BaseTool]:
        @tool(description=_description(SharedMemoryTools.save_shared_memory))
        def save_shared_memory(
            text: str, runtime: ToolRuntime[Any, Any], replaces: str | None = None
        ) -> str:
            # Without the message that it came from, which the team should not get.
            return self._for(runtime.context).save(text, replaces=replaces)

        @tool(description=_description(SharedMemoryTools.search_shared_memory))
        def search_shared_memory(query: str, runtime: ToolRuntime[Any, Any]) -> str:
            return self._for(runtime.context).search_memory(query)

        @tool(description=_description(SharedMemoryTools.forget_shared_memory))
        def forget_shared_memory(memory_id: str, runtime: ToolRuntime[Any, Any]) -> str:
            return self._for(runtime.context).forget_memory(memory_id)

        return [save_shared_memory, search_shared_memory, forget_shared_memory]

    def _make_tools(self) -> list[BaseTool]:
        @tool(description=_description(MemoryTools.save_memory))
        def save_memory(
            text: str, runtime: ToolRuntime[Any, Any], replaces: str | None = None
        ) -> str:
            source = _last_user_text(runtime.state["messages"])
            return self._for(runtime.context).save(text, replaces=replaces, source=source)

        @tool(description=_description(MemoryTools.search_memory))
        def search_memory(query: str, runtime: ToolRuntime[Any, Any]) -> str:
            return self._for(runtime.context).search_memory(query)

        @tool(description=_description(MemoryTools.forget_memory))
        def forget_memory(memory_id: str, runtime: ToolRuntime[Any, Any]) -> str:
            return self._for(runtime.context).forget_memory(memory_id)

        return [save_memory, search_memory, forget_memory]


def _description(method: Callable[..., str]) -> str:
    lines = (method.__doc__ or "").splitlines()
    return "\n".join(line.strip() for line in lines).strip()


def _last_user_text(messages: Sequence[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""


def _user_in_context(context: Any) -> str:
    if isinstance(context, Mapping):
        user_id = context.get("user_id")
    else:
        user_id = getattr(context, "user_id", None)
    if not isinstance(user_id, str) or not user_id:
        raise ValueError(
            "MemorbitMiddleware does not know whose memory to use: pass context with a "
            "user_id when you run the agent, or pass user_id=<function> to the middleware"
        )
    return user_id
