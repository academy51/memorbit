"""Try each agent framework in short conversations with a live model.

    python tests/live_agents.py --url http://localhost:8080/v1 --model NAME langchain strands

pytest does not run this, because it needs a model that can call tools, behind an
OpenAI-style API. Put its key in OPENAI_API_KEY, if it needs one. Each message starts a
new conversation, so the agent only knows what memorbit remembers.
"""

import argparse
import asyncio
import functools
import os
import time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from memorbit import InMemoryStore, Memory
from memorbit.tools import MemoryTools

Chat = Callable[[str], Awaitable[str]]
USER = "sam"
PROMPT = "You are a helpful assistant with a long-term memory. Answer in one or two sentences."


@dataclass
class Model:
    name: str
    url: str
    key: str


def langchain(memory: Memory, model: Model) -> Chat:
    from langchain.agents import create_agent
    from langchain_openai import ChatOpenAI

    from memorbit.langchain import MemorbitMiddleware

    agent = create_agent(
        ChatOpenAI(model=model.name, base_url=model.url, api_key=model.key),
        system_prompt=PROMPT,
        middleware=[MemorbitMiddleware(memory)],
        context_schema=dict,
    )

    async def chat(text: str) -> str:
        result = await agent.ainvoke({"messages": [("user", text)]}, context={"user_id": USER})
        return result["messages"][-1].text

    return chat


def langgraph(memory: Memory, model: Model) -> Chat:
    """A graph with its own tools on the store, which is how LangGraph apps use one."""
    from langchain.agents import create_agent
    from langchain.tools import ToolRuntime, tool
    from langchain_openai import ChatOpenAI

    from memorbit.langgraph import MemorbitStore

    space = (USER, "memories")

    @tool
    def remember(topic: str, fact: str, runtime: ToolRuntime) -> str:
        """Save a lasting fact about the user, such as topic "job" and fact "works at Acme".

        A fact with the same topic is replaced.
        """
        runtime.store.put(space, topic, {"text": f"{topic}: {fact}"})
        return "Saved."

    @tool
    def look_up(query: str, runtime: ToolRuntime) -> str:
        """Search what is remembered about the user. Shows topics with their facts."""
        found = runtime.store.search(space, query=query)
        return "\n".join(item.value["text"] for item in found) or "Nothing found."

    @tool
    def forget(topic: str, runtime: ToolRuntime) -> str:
        """Delete the fact with this topic, when the user asks for that."""
        runtime.store.delete(space, topic)
        return "Deleted."

    agent = create_agent(
        ChatOpenAI(model=model.name, base_url=model.url, api_key=model.key),
        tools=[remember, look_up, forget],
        system_prompt=PROMPT + " Look things up in it before you answer or change anything.",
        store=MemorbitStore(memory),
    )

    async def chat(text: str) -> str:
        return (await agent.ainvoke({"messages": [("user", text)]}))["messages"][-1].text

    return chat


def strands(memory: Memory, model: Model) -> Chat:
    from strands import Agent
    from strands.memory import MemoryManager
    from strands.models.openai import OpenAIModel

    from memorbit.strands import MemorbitMemoryStore

    async def chat(text: str) -> str:
        agent = Agent(
            model=OpenAIModel(
                client_args={"base_url": model.url, "api_key": model.key}, model_id=model.name
            ),
            system_prompt=PROMPT,
            memory_manager=MemoryManager(stores=[MemorbitMemoryStore(memory, user_id=USER)]),
            callback_handler=None,
        )
        return str(await agent.invoke_async(text))

    return chat


def google_adk(memory: Memory, model: Model) -> Chat:
    from google.adk.agents import LlmAgent
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools import preload_memory
    from google.genai import types

    from memorbit.google_adk import MemorbitMemoryService

    mine = MemoryTools(memory, user_id=USER, agent_id="app")
    sessions = InMemorySessionService()
    runner = Runner(
        agent=LlmAgent(
            name="helper",
            model=LiteLlm(f"openai/{model.name}", api_base=model.url, api_key=model.key),
            instruction=PROMPT,
            tools=[preload_memory, mine.save_memory, mine.search_memory, mine.forget_memory],
        ),
        app_name="app",
        session_service=sessions,
        memory_service=MemorbitMemoryService(memory),
    )

    async def chat(text: str) -> str:
        session = await sessions.create_session(app_name="app", user_id=USER)
        message = types.Content(role="user", parts=[types.Part(text=text)])
        answer = ""
        async for event in runner.run_async(
            user_id=USER, session_id=session.id, new_message=message
        ):
            if event.is_final_response() and event.content:
                answer = "".join(part.text or "" for part in event.content.parts or [])
        return answer

    return chat


def llama_index(memory: Memory, model: Model) -> Chat:
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.memory import Memory as ChatMemory
    from llama_index.llms.openai_like import OpenAILike

    from memorbit.llama_index import MemorbitMemoryBlock

    llm = OpenAILike(
        model=model.name,
        api_base=model.url,
        api_key=model.key,
        is_chat_model=True,
        is_function_calling_model=True,
        timeout=900,
    )

    async def chat(text: str) -> str:
        block = MemorbitMemoryBlock(memory, user_id=USER)
        agent = FunctionAgent(llm=llm, tools=block.tools(), system_prompt=PROMPT)
        # Some models ignore a second system message, which is where they would go.
        history = ChatMemory.from_defaults(memory_blocks=[block], insert_method="user")
        return str(await agent.run(text, memory=history))

    return chat


def agent_framework(memory: Memory, model: Model) -> Chat:
    from agent_framework import Agent
    from agent_framework.openai import OpenAIChatCompletionClient

    from memorbit.agent_framework import MemorbitContextProvider

    agent = Agent(
        OpenAIChatCompletionClient(model=model.name, base_url=model.url, api_key=model.key),
        PROMPT,
        context_providers=[MemorbitContextProvider(memory, user_id=USER)],
    )

    async def chat(text: str) -> str:
        return (await agent.run(text)).text

    return chat


def mcp(memory: Memory, model: Model) -> Chat:
    """What a coding agent does with memorbit-mcp, over the real protocol."""
    import json

    from mcp import Client
    from openai import AsyncOpenAI

    from memorbit.mcp import INSTRUCTIONS, create_server

    llm = AsyncOpenAI(base_url=model.url, api_key=model.key, timeout=900)

    async def chat(text: str) -> str:
        async with Client(create_server(memory, user_id=USER)) as client:
            tools: Any = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in (await client.list_tools()).tools
            ]
            messages: Any = [
                {"role": "system", "content": f"{PROMPT}\n\n{INSTRUCTIONS}"},
                {"role": "user", "content": text},
            ]
            for _ in range(8):
                answer = await llm.chat.completions.create(
                    model=model.name, messages=messages, tools=tools
                )
                message = answer.choices[0].message
                messages.append(message.model_dump(exclude_none=True))
                if not message.tool_calls:
                    return message.content or ""
                for call in message.tool_calls:
                    arguments = json.loads(call.function.arguments)
                    result = await client.call_tool(call.function.name, arguments)
                    content = "\n".join(getattr(part, "text", "") for part in result.content)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            return "(gave up after 8 rounds)"

    return chat


FRAMEWORKS = [langchain, langgraph, strands, google_adk, llama_index, agent_framework, mcp]


def show_calls() -> None:
    """Print each use of the memory tools, to see what the model tried."""
    for name in ("recall", "save", "search_memory", "list_memories", "forget_memory"):

        def printing(method: Callable[..., str]) -> Callable[..., str]:
            @functools.wraps(method)
            def call(self: MemoryTools, *args: Any, **kwargs: Any) -> str:
                result = method(self, *args, **kwargs)
                print(f"    {method.__name__} {args} {kwargs} -> {result!r}")
                return result

            return call

        setattr(MemoryTools, name, printing(getattr(MemoryTools, name)))


async def converse(chat: Chat, memory: Memory) -> list[str]:
    """Save, recall, correct and forget. Returns what went wrong."""

    def known() -> str:
        # ADK keeps memories for each app, and the others for the user.
        records = memory.recent(user_id=USER, agent_id="app")
        return " | ".join(record.text for record in records).lower()

    async def say(text: str) -> str:
        start = time.monotonic()
        answer = await chat(text)
        print(f"  > {text}\n  < {answer.strip()}\n    [{known()}] {time.monotonic() - start:.0f} s")
        return answer.lower()

    wrong = []
    await say("Please remember that my dog is called Biscuit and that I'm vegetarian.")
    if not ("biscuit" in known() and "vegetarian" in known()):
        wrong.append("did not save")
    if "biscuit" not in await say("What is my dog called?"):
        wrong.append("did not recall")
    await say("We renamed my dog, he is called Waffle now. Please update your memory.")
    if "waffle" not in known():
        wrong.append("did not correct")
    if "waffle" not in await say("What's the name of my dog?"):
        wrong.append("did not recall the correction")
    await say("Please forget that I'm vegetarian. Delete it from your memory.")
    if "vegetarian" in known():
        wrong.append("did not forget")
    if "waffle" not in known():
        wrong.append("forgot too much")
    return wrong


async def main() -> None:
    names = [framework.__name__ for framework in FRAMEWORKS]
    parser = argparse.ArgumentParser(description="Try agent frameworks with a live model.")
    parser.add_argument("frameworks", nargs="*", help=f"some of {', '.join(names)}; default: all")
    parser.add_argument("--url", default="https://api.openai.com/v1")
    parser.add_argument("--model", required=True)
    options = parser.parse_args()
    if unknown := set(options.frameworks) - set(names):
        parser.error(f"unknown: {', '.join(unknown)}")
    model = Model(options.model, options.url, os.environ.get("OPENAI_API_KEY", "none"))
    show_calls()
    results = {}
    for framework in FRAMEWORKS:
        name = framework.__name__
        if options.frameworks and name not in options.frameworks:
            continue
        print(name, flush=True)
        try:
            memory = Memory(InMemoryStore())
            results[name] = await converse(framework(memory, model), memory)
        except Exception:
            traceback.print_exc()
            results[name] = ["failed"]
    for name, wrong in results.items():
        print(f"{name}: {', '.join(wrong) or 'ok'}")


if __name__ == "__main__":
    asyncio.run(main())
