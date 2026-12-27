"""An A2A agent that remembers each caller.

    pip install "memorbit[a2a]" "a2a-sdk[http-server]" uvicorn
    python examples/a2a_agent.py

It needs no API key: it answers with what it remembers, where a real agent would
give that to its model. Callers send "Authorization: Bearer <token>".
"""

import asyncio

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette
from starlette.authentication import AuthCredentials, AuthenticationBackend, SimpleUser
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware

from memorbit import Memory, SQLiteStore
from memorbit.a2a import memory_for

URL = "http://localhost:8000/"
CALLERS = {"token-of-sam": "sam", "token-of-ann": "ann"}  # Use real authentication instead.


class RememberingExecutor(AgentExecutor):
    def __init__(self, memory: Memory) -> None:
        self.memory = memory

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        text = context.get_user_input()
        memory = memory_for(context, self.memory, agent_id="a2a-example")
        remembered = await asyncio.to_thread(memory.recall, text)
        # Simplest policy: remember every message. A real agent would pick out facts,
        # or give memory.save_memory to its model as a tool.
        await asyncio.to_thread(memory.save_memory, text)
        await event_queue.enqueue_event(
            new_text_message(
                remembered or "I remember nothing about that.", context_id=context.context_id
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("this agent answers at once, so there is nothing to cancel")


class Tokens(AuthenticationBackend):
    async def authenticate(self, conn):
        user = CALLERS.get(conn.headers.get("authorization", "").removeprefix("Bearer "))
        return (AuthCredentials(["authenticated"]), SimpleUser(user)) if user else None


def make_app(memory: Memory) -> Starlette:
    card = AgentCard(
        name="Remembering agent",
        description="Remembers what each caller told it.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(url=URL, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id="chat", name="Chat", description="Tell it things.", tags=["chat"])],
    )
    handler = DefaultRequestHandlerV2(RememberingExecutor(memory), InMemoryTaskStore(), card)
    return Starlette(
        routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")],
        middleware=[Middleware(AuthenticationMiddleware, backend=Tokens())],
    )


if __name__ == "__main__":
    import uvicorn

    with Memory(SQLiteStore("a2a_memory.db")) as memory:
        uvicorn.run(make_app(memory), port=8000)
