"""A Google ADK agent that remembers each user.

    pip install "memorbit[google-adk]"
    python examples/frameworks/google_adk_agent.py <a Gemini model>

ADK's own preload_memory tool puts matching memories in the prompt. After a
conversation, add_session_to_memory saves what was said.
"""

import asyncio
import sys
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import preload_memory
from google.genai import types

from memorbit import Memory, SQLiteStore
from memorbit.google_adk import MemorbitMemoryService

APP = "example"


async def ask(memory: Memory, model: Any, user_id: str, text: str) -> str:
    """Hold a new conversation, with nothing carried over but the memories."""
    sessions = InMemorySessionService()
    service = MemorbitMemoryService(memory)
    runner = Runner(
        app_name=APP,
        agent=LlmAgent(name="assistant", model=model, tools=[preload_memory]),
        session_service=sessions,
        memory_service=service,
    )
    session = await sessions.create_session(app_name=APP, user_id=user_id)
    message = types.Content(role="user", parts=[types.Part(text=text)])
    answer = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=message
    ):
        if event.is_final_response() and event.content:
            answer = "".join(part.text or "" for part in event.content.parts or [])
    finished = await sessions.get_session(app_name=APP, user_id=user_id, session_id=session.id)
    await service.add_session_to_memory(finished)
    return answer


async def main() -> None:
    with Memory(SQLiteStore("memories.db")) as memory:
        print(await ask(memory, sys.argv[1], "sam", "My dog is called Rex."))
        print(await ask(memory, sys.argv[1], "sam", "What is my dog called?"))


if __name__ == "__main__":
    asyncio.run(main())
