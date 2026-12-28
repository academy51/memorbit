"""Memory for agents that are called over A2A. Needs `pip install memorbit[a2a]`.

A2A connects agents and has no place to plug in a memory. Its agents keep their
memory to themselves, so what an A2A agent needs is to know whose memory a request
is about. That is what this module works out.
"""

from __future__ import annotations

from collections.abc import Callable

from a2a.server.agent_execution import RequestContext

from ._core import Memory
from .tools import MemoryTools, tools_for

__all__ = ["memory_for"]


def memory_for(
    context: RequestContext,
    memory: Memory,
    *,
    user_id: Callable[[RequestContext], str] | None = None,
    agent_id: str | None = None,
    space: str | None = None,
) -> MemoryTools:
    """Return the memory of whoever sent an A2A request. Call it in your AgentExecutor.

    By default that is the caller your server authenticated, and it raises
    PermissionError if there is none. If the caller is another agent that acts for
    many people, they would all share one memory. Then pass user_id, a function
    that gets the person from something you trust, such as a verified token.

    A2A's context_id names a conversation, not a person, and the sender chooses it
    and the request's metadata. Do not use either as the user id.

    With space, these are the SharedMemoryTools for the memories of a team or project, and
    the Memory's access check decides what the caller may do.
    """
    who = (user_id or _authenticated_caller)(context)
    return tools_for(memory, user_id=who, agent_id=agent_id, space=space)


def _authenticated_caller(context: RequestContext) -> str:
    user = context.call_context.user
    if not user.is_authenticated or not user.user_name:
        raise PermissionError(
            "this A2A request has no authenticated caller, so there is no telling whose "
            "memory to use: add authentication to the server, or pass user_id=<function>"
        )
    return user.user_name
