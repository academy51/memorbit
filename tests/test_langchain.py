import asyncio
from dataclasses import dataclass

import pytest

pytest.importorskip("langchain")

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from teams import TEAM, broken, shared, team_memory

from memorbit import Memory
from memorbit.langchain import MemorbitMiddleware


@dataclass
class Context:
    user_id: str


class ScriptedModel(BaseChatModel):
    """Gives prepared answers and records what it was sent."""

    answers: list
    seen: list = []
    offered: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.offered[:] = tools
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        answer = self.answers.pop(0)
        message = answer if isinstance(answer, AIMessage) else AIMessage(answer)
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def agent(model, memory, **options):
    return create_agent(
        model,
        system_prompt="Be brief.",
        middleware=[MemorbitMiddleware(memory, **options)],
        context_schema=Context,
        checkpointer=InMemorySaver(),
    )


def say(agent, text, user="sam", thread="1"):
    return agent.invoke(
        {"messages": [("user", text)]},
        {"configurable": {"thread_id": thread}},
        context=Context(user),
    )


def test_a_saved_fact_reaches_the_prompt_of_a_later_conversation():
    memory = Memory(keep_sources=True)
    model = ScriptedModel(
        answers=[call("save_memory", text="Has a dog called Rex"), "Noted.", "Rex!", "No idea."]
    )
    bot = agent(model, memory)
    say(bot, "My dog is called Rex", thread="1")
    [record] = memory.recent(user_id="sam")
    assert (record.text, record.source) == ("Has a dog called Rex", "My dog is called Rex")

    say(bot, "What is my dog called?", thread="2")
    prompt = model.seen[-1][0].text
    assert prompt.startswith("Be brief.") and "Has a dog called Rex" in prompt

    say(bot, "What is my dog called?", user="ann", thread="3")
    assert model.seen[-1][0].text == "Be brief."


def test_async_runs_do_the_same():
    memory = Memory()
    memory.add("Has a dog called Rex", user_id="sam")
    model = ScriptedModel(answers=[call("search_memory", query="dog"), "Rex!"])
    run = agent(model, memory).ainvoke(
        {"messages": [("user", "Which dog?")]},
        {"configurable": {"thread_id": "1"}},
        context=Context("sam"),
    )
    messages = asyncio.run(run)["messages"]
    assert "Rex" in model.seen[0][0].text
    assert "Rex" in next(m.text for m in messages if isinstance(m, ToolMessage))


def test_memories_are_looked_up_once_per_run():
    lookups = []

    def embed(text):
        lookups.append(text)
        return [1.0]

    memory = Memory(embedder=embed)
    memory.add("Has a dog", user_id="sam")
    lookups.clear()
    model = ScriptedModel(answers=[call("forget_memory", memory_id="made-up"), "Done."])
    say(agent(model, memory), "Hello dog")
    assert lookups.count("Hello dog") == 1


def test_checkpoints_and_results_hold_no_memories():
    memory = Memory()
    memory.add("Has a dog called Rex", user_id="sam")
    bot = agent(ScriptedModel(answers=["Yes."]), memory)
    result = say(bot, "Do I have a dog?")
    saved = list(bot.checkpointer.list({"configurable": {"thread_id": "1"}}))
    assert saved and "Rex" not in str(saved) + str(result)


def test_the_model_is_not_offered_a_user_id():
    model = ScriptedModel(answers=["Hi."])
    say(agent(model, Memory()), "Hello")
    schemas = {t.name: t.tool_call_schema.model_json_schema() for t in model.offered}
    arguments = {name: set(schema["properties"]) for name, schema in schemas.items()}
    assert arguments == {
        "save_memory": {"text", "replaces"},
        "search_memory": {"query"},
        "forget_memory": {"memory_id"},
    }


def test_a_run_without_a_user_is_refused():
    bot = agent(ScriptedModel(answers=["Hi."]), Memory())
    with pytest.raises(ValueError, match="whose memory"):
        bot.invoke({"messages": [("user", "Hi")]}, {"configurable": {"thread_id": "1"}})


def test_the_user_can_come_from_elsewhere():
    memory = Memory()
    memory.add("Has a dog called Rex", user_id="team-sam")
    model = ScriptedModel(answers=["Rex."])
    say(agent(model, memory, user_id=lambda context: f"team-{context.user_id}"), "My dog?")
    assert "Rex" in model.seen[0][0].text


def team_agent(model, memory):
    both = [
        MemorbitMiddleware(memory),
        MemorbitMiddleware(memory, space=lambda context: "payments"),
    ]
    return create_agent(model, middleware=both, context_schema=Context, checkpointer=InMemorySaver())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_an_agent_can_have_a_teams_memories_next_to_the_users_own(asynchronous):
    memory = team_memory(keep_sources=True)
    memory.add("Deploys make Sam nervous", user_id="sam")
    fact = {"text": "Deploys need two reviews"}
    model = ScriptedModel(
        answers=[
            call("save_shared_memory", **fact), "Sorry.",
            call("save_shared_memory", **fact), "Saved.",
        ]
    )  # fmt: skip
    bot = team_agent(model, memory)

    def ask(user):
        messages = {"messages": [("user", "Deploys? My boss is a pain")]}
        config = {"configurable": {"thread_id": user}}
        if asynchronous:
            return asyncio.run(bot.ainvoke(messages, config, context=Context(user)))
        return bot.invoke(messages, config, context=Context(user))

    result = ask("sam")
    prompt = str(model.seen[0][0].content)
    assert "Deploys are on Tuesdays" in prompt and "Deploys make Sam nervous" in prompt
    assert {t.name for t in model.offered} == {
        f"{verb}_{kind}memory" for verb in ("save", "search", "forget") for kind in ("", "shared_")
    }
    [answer] = [m.text for m in result["messages"] if isinstance(m, ToolMessage)]
    assert answer == "Not done: this user is not allowed to do that."
    assert shared(memory) == ["Deploys are on Tuesdays"]

    ask("ann")
    assert "nervous" not in str(model.seen[2][0].content)
    [newest, _] = memory.recent(user_id="ann", **TEAM)
    assert newest.text == fact["text"]
    assert newest.source is None  # The rest of the message was not for the team.


def test_the_agent_still_answers_someone_who_may_not_read(caplog):
    model = ScriptedModel(answers=["Hello.", "Hello."])
    say(agent(model, team_memory(), space=lambda context: "payments"), "Deploys?", user="eve")
    assert "Tuesdays" not in str(model.seen[0]) and not caplog.records
    say(agent(model, Memory(access=broken)), "Deploys?")
    assert "no answer" in caplog.text
