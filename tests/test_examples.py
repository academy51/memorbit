"""Run every example, with scripted stand-ins where it needs a model."""

import asyncio
import runpy
from pathlib import Path

import pytest

from memorbit import InMemoryStore, Memory

EXAMPLES = Path(__file__).parent.parent / "examples"
TOLD = "Please remember that my dog is called Rex."
ASKED = "What is my dog called?"


def load(name):
    return runpy.run_path(str(EXAMPLES / name))


def test_facts_that_change(capsys):
    load("facts_that_change.py")["main"]()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Now: Works at Globex as a designer"
    assert "Works at Globex" in lines[1] and "Works at Acme" in lines[2]
    assert lines[3:] == [
        "Trips: ['Is in Paris']",
        "Later: []",
        "Ann sees: None",
        "Ann deletes: False",
        "Forgotten: 2",
        "Left: []",
    ]


def test_two_agents(capsys):
    load("two_agents.py")["main"]()
    assert capsys.readouterr().out.splitlines() == [
        "billing: ['Asked for a refund, short on money', 'Prefers short answers']",
        "coach: ['Is training for a short triathlon', 'Prefers short answers']",
        "billing now: ['Prefers short answers']",
    ]


def test_shared_memory(capsys):
    load("shared_memory.py")["main"]()
    assert capsys.readouterr().out.splitlines() == [
        "Sam finds: The payments team deploys on Tuesdays",
        "Sam's own: ['Prefers short answers']",
        'Refused: "sam" may not write memories in the space "payments"',
        'Refused: "eve" may not read memories in the space "payments"',
    ]


def test_search_by_meaning(capsys):
    def embed(text):
        return [
            float(any(w in text for w in words)) for words in (("sushi", "dinner"), ("9", "night"))
        ]

    load("search_by_meaning.py")["main"](embed)
    out = capsys.readouterr().out
    assert "by words: nothing\n  by meaning: Loves sushi and ramen" in out
    assert "by meaning: Works night shifts at a hospital" in out


def test_learn_from_chat(capsys):
    from test_learning import ScriptedModel, decide, facts

    model = ScriptedModel(
        facts(
            ("Works at Globex", "joined Globex"),
            ("Password is hunter2-Xy9!", "My password is hunter2-Xy9!"),
            ("Loves coffee", "love their coffee"),
        ),
        lambda prompt: {"decisions": [decide(prompt, 1, "replaces", "Works at Acme")]},
    )
    load("learn_from_chat.py")["main"](model)
    out = capsys.readouterr().out
    assert "Updated: ['Works at Globex']" in out and "Added: []" in out
    assert "'secret'" in out and "'not_said_by_user'" in out


def test_web_api(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    example = load("web_api.py")
    sam, ann = ({"Authorization": f"Bearer token-of-{name}"} for name in ("sam", "ann"))
    with TestClient(example["app"]) as client:
        id = client.post("/memories", params={"text": "Likes tea"}, headers=sam).json()["id"]
        assert client.get("/memories", params={"query": "tea"}).status_code == 401
        assert client.get("/memories", params={"query": "tea"}, headers=ann).json() == []
        found = client.get("/memories", params={"query": "tea"}, headers=sam).json()
        assert found == [{"id": id, "text": "Likes tea"}]
        assert client.delete(f"/memories/{id}", headers=ann).status_code == 404
        assert client.delete(f"/memories/{id}", headers=sam).status_code == 200
    asyncio.run(example["memory"].close())


def check(ask, saved):
    """Tell the example something as Sam, then ask as Sam and as Ann."""
    memory = Memory()
    ask(memory, "sam", TOLD)
    assert [r.text for r in memory.recent(user_id="sam")][-1:] == [saved]
    assert "Rex" in ask(memory, "sam", ASKED)
    assert "Rex" not in ask(memory, "ann", ASKED)


def test_langchain():
    pytest.importorskip("langchain")
    from test_langchain import ScriptedModel, call

    example = load("frameworks/langchain_agent.py")

    def ask(memory, user, text):
        save = text == TOLD
        model = ScriptedModel(
            answers=[call("save_memory", text="Dog: Rex"), "OK"] if save else ["OK"]
        )
        model.seen = []
        assert example["ask"](memory, model, user, text) == "OK"
        return str(model.seen[0])

    check(ask, "Dog: Rex")


def test_langgraph():
    pytest.importorskip("langchain")
    from test_langchain import ScriptedModel

    example = load("frameworks/langgraph_agent.py")

    def ask(memory, user, text):
        model = ScriptedModel(answers=["OK"])
        model.seen = []
        assert example["ask"](memory, model, user, text) == "OK"
        return str(model.seen[0])

    check(ask, TOLD)


def test_strands():
    pytest.importorskip("strands")
    from test_strands import ScriptedModel

    example = load("frameworks/strands_agent.py")

    def ask(memory, user, text):
        save = [("save_memory", '{"text": "Dog: Rex"}')] if text == TOLD else []
        model = ScriptedModel(*save, "OK")
        assert example["ask"](memory, model, user, text) == "OK"
        return model.seen[0]

    check(ask, "Dog: Rex")


def test_google_adk():
    pytest.importorskip("google.adk")
    from test_google_adk import ScriptedModel

    example = load("frameworks/google_adk_agent.py")

    def ask(memory, user, text):
        model = ScriptedModel(answers=["OK"], seen=[])
        assert asyncio.run(example["ask"](memory, model, user, text)) == "OK"
        return model.seen[0]

    memory = Memory()
    ask(memory, "sam", TOLD)
    assert "Rex" in ask(memory, "sam", ASKED)
    assert "Rex" not in ask(memory, "ann", ASKED)


def test_llama_index():
    pytest.importorskip("llama_index.core")
    from test_llama_index import scripted

    example = load("frameworks/llama_index_agent.py")

    def ask(memory, user, text):
        save = [("save_memory", {"text": "Dog: Rex"})] if text == TOLD else []
        model, seen = scripted(*save, "OK")
        assert asyncio.run(example["ask"](memory, model, user, text)) == "OK"
        return seen[0]

    check(ask, "Dog: Rex")


def test_microsoft_agent_framework():
    pytest.importorskip("agent_framework")
    from test_agent_framework import ScriptedClient

    example = load("frameworks/microsoft_agent.py")

    def ask(memory, user, text):
        save = [("save_memory", {"text": "Dog: Rex"})] if text == TOLD else []
        client = ScriptedClient(*save, "OK")
        assert asyncio.run(example["ask"](memory, client, user, text)) == "OK"
        return client.seen[0]

    check(ask, "Dog: Rex")


def test_openai_agents():
    pytest.importorskip("agents")
    from agents import Model, ModelResponse, Usage, set_tracing_disabled
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    set_tracing_disabled(True)

    class ScriptedModel(Model):
        def __init__(self, save):
            self.save = save
            self.seen = []

        async def get_response(self, system_instructions, input, *args, **kwargs):
            self.seen.append(str(system_instructions))
            if self.save and len(self.seen) == 1:
                item = ResponseFunctionToolCall(
                    type="function_call",
                    call_id="1",
                    name="save_memory",
                    arguments='{"text": "Dog: Rex", "replaces": null}',
                )
            else:
                text = ResponseOutputText(type="output_text", text="OK", annotations=[])
                item = ResponseOutputMessage(
                    id="1", type="message", role="assistant", status="completed", content=[text]
                )
            return ModelResponse(output=[item], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    example = load("frameworks/openai_agents.py")

    def ask(memory, user, text):
        model = ScriptedModel(text == TOLD)
        assert example["ask"](memory, model, user, text) == "OK"
        return model.seen[0]

    check(ask, "Dog: Rex")


def test_pydantic_ai():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    example = load("frameworks/pydantic_ai_agent.py")

    def ask(memory, user, text):
        seen = []

        def reply(messages, info):
            seen.append(str(info.instructions))
            if text == TOLD and len(seen) == 1:
                return ModelResponse([ToolCallPart("save_memory", {"text": "Dog: Rex"})])
            return ModelResponse([TextPart("OK")])

        assert example["ask"](memory, FunctionModel(reply), user, text) == "OK"
        return seen[0]

    check(ask, "Dog: Rex")


def test_crewai():
    pytest.importorskip("crewai")
    from crewai import BaseLLM

    class ScriptedModel(BaseLLM):
        def call(self, messages, *args, **kwargs):
            seen.append(str(messages))
            return "Thought: I know.\nFinal Answer: OK"

    seen = []
    example = load("frameworks/crewai_crew.py")
    model = ScriptedModel(model="scripted")
    store = InMemoryStore()

    def ask(user):
        memory = example["make_memory"](
            store, model, user, embedder=lambda texts: [[1.0, 0.5]] * len(texts)
        )
        if user == "sam":
            memory.remember(
                "The dog is called Rex.", scope="/", categories=["pets"], importance=0.5
            )
        seen.clear()
        assert example["ask"](memory, model, "What is the dog called?") == "OK"
        return seen[0]

    assert "Rex" in ask("sam")
    assert "Rex" not in ask("ann")
