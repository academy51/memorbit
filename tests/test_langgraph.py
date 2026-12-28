import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

import pytest

pytest.importorskip("langgraph")

from langgraph.store.base import BaseStore, GetOp, PutOp
from langgraph.store.memory import InMemoryStore as LangGraphInMemoryStore
from teams import TEAM, may, shared, team_memory

from memorbit import AccessDenied, Memory
from memorbit.langgraph import MemorbitStore

SAM = ("sam", "memories")


@pytest.fixture
def memory(store):
    return Memory(store)


@pytest.fixture
def items(memory):
    return MemorbitStore(memory)


def test_it_answers_like_langgraphs_own_store(items):
    """The same calls on both stores must give the same namespaces, keys and values."""

    def answers(store):
        store.put(SAM, "a", {"text": "Likes tea"})
        store.put(SAM, "b", {"text": "Plays chess", "level": 3, "tags": ["game", "indoor"]})
        store.put(SAM, "c", {"level": 7, "who": {"name": "Ann", "age": 5}})
        store.put(("sam", "work", "notes"), "a", {"text": "Works at Acme"})
        store.put(SAM, "gone", {"text": "temporary"})
        store.delete(SAM, "gone")
        store.delete(SAM, "never there")
        store.put(("ann", "memories"), "a", {"text": "Likes coffee"})
        store.put(SAM, "a", {"text": "Likes green tea"})

        def found(*prefix, **options):
            return {(i.namespace, i.key, repr(i.value)) for i in store.search(prefix, **options)}

        yield store.get(SAM, "a").value
        yield store.get(SAM, "missing")
        yield found("sam")
        yield found("sam", "work")
        yield found("sam", "wor")
        yield found("ann")
        for filter in (
            {"text": "Plays chess"},
            {"level": {"$gt": 3}},
            {"level": {"$gte": 3, "$lt": 7}},
            {"level": {"$lte": 3}} | {"text": {"$ne": "x"}},
            {"level": {"$eq": 7}},
            {"who": {"name": "Ann"}},
            {"who": {"name": "Bob"}},
            {"tags": ["game", "indoor"]},
            {"tags": ["game"]},
        ):
            if "$gt" in str(filter) or "$lte" in str(filter):  # Theirs fails on a missing field.
                store.delete(SAM, "a")
                store.delete(("sam", "work", "notes"), "a")
            yield found(*SAM, filter=filter)
        store.put(("sam", "work", "notes"), "a", {"text": "Works at Acme"})
        yield len(store.search(("sam",), limit=2))
        yield len(store.search(("sam",), limit=2, offset=2))
        yield store.list_namespaces(prefix=("sam",))
        yield store.list_namespaces(prefix=("sam",), max_depth=2)
        yield store.list_namespaces(prefix=("sam", "*", "notes"))
        yield store.list_namespaces(prefix=("sam",), suffix=("notes",))
        yield store.list_namespaces(prefix=("sam",), limit=1, offset=1)

    for ours, theirs in zip(answers(items), answers(LangGraphInMemoryStore()), strict=True):
        assert ours == theirs


def test_reads_in_a_batch_do_not_see_its_writes(items):
    ops = [PutOp(SAM, "a", {"n": 1}), GetOp(SAM, "a"), PutOp(SAM, "a", {"n": 2})]
    assert items.batch(ops) == LangGraphInMemoryStore().batch(ops) == [None, None, None]
    assert items.get(SAM, "a").value == {"n": 2}


def test_search_with_a_query_returns_scored_matches(items):
    items.put(SAM, "a", {"text": "Likes sushi"})
    items.put(SAM, "b", {"text": "Plays chess"})
    items.put(("sam", "other"), "c", {"text": "Sushi place in town"})
    items.put(("ann", "memories"), "a", {"text": "Hates sushi"})
    [found] = items.search(SAM, query="sushi")
    assert found.key == "a" and found.score > 0
    assert {i.key for i in items.search(("sam",), query="sushi")} == {"a", "c"}
    assert len(items.search(("sam",), query="sushi", limit=1)) == 1


def test_index_chooses_what_a_query_can_find(items):
    items.put(SAM, "a", {"title": "Tea", "body": "chess"}, index=["title"])
    items.put(SAM, "b", {"text": "chess"}, index=False)
    assert items.search(SAM, query="chess") == []
    assert [i.key for i in items.search(SAM, query="tea")] == ["a"]
    assert items.get(SAM, "a").value == {"title": "Tea", "body": "chess"}
    assert items.get(SAM, "b").value == {"text": "chess"}


@pytest.mark.parametrize("value", [{}, {"text": ""}, {"text": "a\0b"}, {"n": None}, {"text": 5}])
def test_unusual_values_come_back_unchanged(items, value):
    items.put(SAM, "a", value)
    assert items.get(SAM, "a").value == value


def test_items_and_other_memories_share_one_memory(memory, items):
    memory.add("Has a dog", user_id="sam")
    items.put(SAM, "job", {"text": "Works at Acme"})
    items.put(SAM, "job", {"text": "Works at Globex"})
    assert [i.key for i in items.search(SAM)] == ["job"]
    [found] = memory.search("globex", user_id="sam")
    assert found.record.text == "Works at Globex"
    assert len(memory.history(found.record.id, user_id="sam")) == 2
    memory.update(found.record.id, user_id="sam", text="Works at Initech")
    assert items.get(SAM, "job").value == {"text": "Works at Initech"}
    memory.forget_user(user_id="sam")
    assert items.get(SAM, "job") is None


def test_the_user_can_be_elsewhere_in_the_namespace(memory):
    items = MemorbitStore(memory, user_at=1)
    items.put(("memories", "sam"), "a", {"text": "Likes tea"})
    assert memory.recent(user_id="sam")[0].text == "Likes tea"
    assert items.list_namespaces(prefix=("*", "sam")) == [("memories", "sam")]


def test_agents_keep_their_own_items(memory):
    ours, theirs = (MemorbitStore(memory, agent_id=a) for a in ("a1", "a2"))
    ours.put(SAM, "a", {"text": "Likes tea"})
    assert theirs.get(SAM, "a") is None
    theirs.put(SAM, "a", {"text": "Likes coffee"})
    assert ours.get(SAM, "a").value == {"text": "Likes tea"}


def test_calls_that_do_not_name_a_user_are_refused(items):
    calls = [
        lambda: items.search(()),
        lambda: items.search(("*",)),
        lambda: items.list_namespaces(),
        lambda: items.list_namespaces(suffix=("sam",)),
        lambda: items.list_namespaces(prefix=("*", "memories")),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="whose memory"):
            call()


def test_two_writers_of_one_key_make_one_item(memory, items):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: items.put(SAM, "a", {"n": n}), range(40)))
    assert len(memory.recent(user_id="sam")) == 1


def test_async_calls_work(items):
    async def main():
        await items.aput(SAM, "a", {"text": "Likes tea"})
        [found] = await items.asearch(SAM, query="tea")
        return found.value

    assert asyncio.run(main()) == {"text": "Likes tea"}


def test_a_graph_remembers_across_threads(items):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.runtime import Runtime

    def reply(state: MessagesState, runtime: Runtime[dict]):
        namespace = (runtime.context["user_id"], "memories")
        text = state["messages"][-1].text
        found = [i.value["text"] for i in runtime.store.search(namespace, query=text)]
        runtime.store.put(namespace, text, {"text": text})
        return {"messages": [("assistant", str(found))]}

    builder = StateGraph(MessagesState, context_schema=dict)
    builder.add_node(reply)
    builder.add_edge(START, "reply")
    graph = builder.compile(checkpointer=InMemorySaver(), store=items)

    def say(text, thread, user):
        config = {"configurable": {"thread_id": thread}}
        messages = {"messages": [("user", text)]}
        return graph.invoke(messages, config, context={"user_id": user})["messages"][-1].text

    say("My dog is called Rex", "1", "sam")
    assert "Rex" in say("Is my dog hungry?", "2", "sam")
    assert say("Is my dog hungry?", "3", "ann") == "[]"


def test_items_can_belong_to_a_team():
    memory = Memory(access=may)
    asking = ["ann"]
    store = MemorbitStore(
        memory,
        user_at=1,
        space=lambda namespace: namespace[1] if namespace[0] == "teams" else None,
        user_id=lambda: asking[0],
    )
    team, own = ("teams", "payments"), ("users", "ann")
    store.put(team, "deploys", {"text": "On Tuesdays"})
    store.put(own, "deploys", {"text": "Make me nervous"})
    assert shared(memory) == ["On Tuesdays"]

    asking[0] = "sam"
    assert store.get(team, "deploys").value == {"text": "On Tuesdays"}
    assert [item.key for item in store.search(team, query="tuesdays")] == ["deploys"]
    assert [item.namespace for item in store.search(team)] == [team]
    assert store.list_namespaces(prefix=team) == [team]
    for change in [
        lambda: store.put(team, "deploys", {"text": "Daily"}),
        lambda: store.put(team, "new", {"text": "x"}),
        lambda: store.delete(team, "deploys"),
        lambda: store.search(("teams", "sales")),
    ]:
        with pytest.raises(AccessDenied):
            change()
    with pytest.raises(ValueError, match="which space"):
        store.search(("teams", "*"))
    with pytest.raises(ValueError):
        store.search(())
    with pytest.raises(ValueError, match="go together"):
        MemorbitStore(memory, space=lambda namespace: "payments")


def test_a_user_cannot_take_the_id_of_a_teams_item():
    memory = team_memory()
    theirs = MemorbitStore(memory, space=lambda namespace: namespace[0], user_id=lambda: "ann")
    # The namespace of a user who is called like the team.
    MemorbitStore(memory).put(("payments", "notes"), "a", {"text": "mine"})
    theirs.put(("payments", "notes"), "a", {"text": "ours"})
    assert theirs.get(("payments", "notes"), "a").value == {"text": "ours"}
    assert len(memory.recent(user_id="ann", **TEAM)) == 2


def test_who_asks_can_come_from_the_run():
    from typing import TypedDict

    from langgraph.config import get_config, get_store
    from langgraph.graph import START, StateGraph

    class State(TypedDict):
        found: str

    def look(state):
        return {"found": get_store().get(("payments",), "deploys").value["text"]}

    async def alook(state, *, store: BaseStore):
        item = await store.aget(("payments",), "deploys")
        return {"found": item.value["text"]}

    asking = ContextVar("asking")
    memory = Memory(access=may)
    store, own = (
        MemorbitStore(memory, space=lambda namespace: namespace[0], user_id=user_id)
        for user_id in (lambda: get_config()["configurable"]["user_id"], asking.get)
    )

    def put(state):
        get_store().put(("payments",), "deploys", {"text": "On Tuesdays"})

    def graph(node, store=store):
        return StateGraph(State).add_node("node", node).add_edge(START, "node").compile(store=store)

    def as_user(user_id):
        return {"configurable": {"user_id": user_id}}

    graph(put).invoke({"found": ""}, as_user("ann"))
    assert graph(look).invoke({"found": ""}, as_user("sam"))["found"] == "On Tuesdays"
    with pytest.raises(AccessDenied):
        graph(look).invoke({"found": ""}, as_user("eve"))

    def from_async_node():
        return asyncio.run(graph(alook).ainvoke({"found": ""}, as_user("sam")))

    if sys.version_info >= (3, 11):
        assert from_async_node()["found"] == "On Tuesdays"
    else:  # LangGraph can't tell an async node there which run it is in.
        with pytest.raises(RuntimeError, match="outside of a runnable context"):
            from_async_node()

    async def handle_request(user_id):
        asking.set(user_id)
        return await graph(alook, own).ainvoke({"found": ""})

    assert asyncio.run(handle_request("sam"))["found"] == "On Tuesdays"
    with pytest.raises(AccessDenied):
        asyncio.run(handle_request("eve"))
