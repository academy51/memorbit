"""The access check, shared spaces, and the ready-made checks."""

import asyncio
import json
import logging
import os
import threading
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from test_learning import ScriptedModel, decide, facts

from memorbit import Access, AccessDenied, AsyncMemory, InMemoryStore, Memory
from memorbit.access import Casbin, Cerbos, OpenFGA, OpenPolicyAgent
from memorbit.tools import MemoryTools, SharedMemoryTools

POLICIES = Path(__file__).parent.parent / "examples" / "access"
TEAM = {"space": "payments"}


def team(access):
    """Ann may do everything in the payments space, and Sam may read there."""
    if access.space is None:
        return True
    actions = {"ann": ("read", "write", "delete"), "sam": ("read",)}.get(access.user_id, ())
    return access.space == "payments" and access.action in actions


def test_a_space_is_shared_by_those_whom_the_check_allows():
    memory = Memory(access=team)
    record = memory.add("Deploys are on Tuesdays", user_id="ann", **TEAM)
    own = memory.add("Likes tea", user_id="sam")
    assert record.space == "payments" and own.space is None
    [found] = memory.search("deploys", user_id="sam", **TEAM)
    assert found.record == record
    assert memory.recent(user_id="sam", **TEAM) == [record]
    assert memory.recent(user_id="sam") == [own]
    assert memory.get(own.id, user_id="ann", **TEAM) is None
    assert memory.get(record.id, user_id="ann") is None


def test_every_call_for_a_user_asks_before_it_does_anything():
    store = InMemoryStore()
    record = Memory(store).add("secret", user_id="sam")
    asked = []

    def nobody(access):
        asked.append(access)
        return False

    def fail(text):
        raise AssertionError("called before the check")

    memory = Memory(store, access=nobody, embedder=fail, model=fail)
    sam = {"user_id": "sam", "agent_id": "a"}
    calls = {
        "add": (["x"], sam, "write"),
        "learn": (["I like tea"], sam, "read"),
        "merge_duplicates": ([], sam, "read"),
        "search": (["secret"], sam, "read"),
        "get": ([record.id], sam, "read"),
        "recent": ([], sam, "read"),
        "history": ([record.id], sam, "read"),
        "update": ([record.id], {**sam, "text": "x"}, "read"),
        "forget": ([record.id], sam, "delete"),
        "forget_agent": ([], sam, "delete"),
        "forget_user": ([], {"user_id": "sam"}, "delete"),
        "forget_space": ([], {"user_id": "sam", **TEAM}, "delete"),
    }
    for_nobody = {"forget_expired", "embed_missing", "close"}
    methods = {name for name in dir(Memory) if not name.startswith("_")}
    assert methods == calls.keys() | for_nobody
    for name, (args, kwargs, action) in calls.items():
        spaces = [kwargs] if name in ("forget_user", "forget_space") else [kwargs, kwargs | TEAM]
        for options in spaces:
            asked.clear()
            with pytest.raises(AccessDenied) as error:
                getattr(memory, name)(*args, **options)
            assert error.value.__cause__ is None
            space, agent_id = options.get("space"), options.get("agent_id")
            assert asked == [Access("sam", action, space, agent_id)], name
    assert Memory(store).recent(user_id="sam") == [record]


def test_a_call_that_does_several_things_asks_about_each():
    asked = []
    memory = Memory(access=lambda access: not asked.append(access.action))
    record = memory.add("x", user_id="ann", **TEAM)
    for call, actions in [
        (lambda: memory.update(record.id, user_id="ann", text="y", **TEAM), ["read", "write"]),
        (lambda: memory.merge_duplicates(user_id="ann", **TEAM), ["read", "write", "delete"]),
    ]:
        asked.clear()
        call()
        assert asked == actions
    # An update returns the memory, so it must not be a way around reading.
    writer = Memory(access=lambda access: access.action == "write")
    with pytest.raises(AccessDenied, match="read"):
        writer.update(record.id, user_id="eve", metadata={}, **TEAM)


@pytest.mark.parametrize("answer", [None, 1, "yes", {"allowed": False}, object()])
def test_only_true_is_a_yes(answer):
    memory = Memory(access=lambda access: answer)
    with pytest.raises(AccessDenied) as error:
        memory.recent(user_id="sam")
    assert "must return True or False" in str(error.value.__cause__)


def test_a_check_that_fails_denies_and_says_why():
    def broken(access):
        raise TimeoutError("no answer")

    with pytest.raises(AccessDenied) as error:
        Memory(access=broken).add("x", user_id="sam")
    assert isinstance(error.value.__cause__, TimeoutError)


def test_an_async_check_works_with_async_memory_only():
    async def check(access):
        await asyncio.sleep(0)
        return team(access)

    async def main():
        memory = AsyncMemory(access=check)
        await memory.add("x", user_id="ann", **TEAM)
        assert len(await memory.recent(user_id="sam", **TEAM)) == 1
        with pytest.raises(AccessDenied):
            await memory.forget_space(user_id="sam", **TEAM)
        assert await memory.forget_space(user_id="ann", **TEAM) == 1

    asyncio.run(main())
    # Without anyone to wait for it, its answer is a coroutine, which is not a yes.
    with pytest.warns(RuntimeWarning), pytest.raises(AccessDenied):
        Memory(access=check).recent(user_id="sam")


def test_a_space_needs_a_check_and_no_user_can_pass_for_one():
    store = InMemoryStore()
    owner = Memory(store, access=team).add("secret", user_id="ann", **TEAM).user_id
    for memory in (Memory(store), Memory(store, access=lambda access: True)):
        with pytest.raises(ValueError, match="user_id must not start with"):
            memory.recent(user_id=owner)
        with pytest.raises(ValueError, match="user_id must not start with"):
            memory.forget_user(user_id=owner)
    with pytest.raises(ValueError, match="needs an access check"):
        Memory(store).recent(user_id="ann", **TEAM)
    with pytest.raises(ValueError, match="space must not be empty"):
        Memory(store, access=team).recent(user_id="ann", space=" ")


def test_learning_and_merging_work_in_a_space():
    model = ScriptedModel(
        facts(("Deploys are on Mondays", "deploy on Mondays"), ("Uses Go", "use Go")),
        lambda prompt: {
            "decisions": [
                decide(prompt, 1, "replaces", "Deploys are on Tuesdays"),
                {"fact": 2, "decision": "new"},
            ]
        },
    )
    memory = Memory(access=team, model=model)
    old = memory.add("Deploys are on Tuesdays", user_id="ann", **TEAM)
    learned = memory.learn("We deploy on Mondays now, and use Go", user_id="ann", **TEAM)
    assert [r.id for r in learned.updated] == [old.id]
    assert [r.space for r in learned.added] == ["payments"]
    memory.add("uses go", user_id="ann", **TEAM)
    assert len(memory.merge_duplicates(user_id="ann", **TEAM)) == 1
    with pytest.raises(AccessDenied):
        memory.learn("We use Rust", user_id="sam", **TEAM)


def test_learning_a_known_fact_again_can_make_it_last_in_a_space():
    memory = Memory(access=team, model=ScriptedModel(facts(("Uses Go", "use Go"))))
    end = datetime.now(timezone.utc) + timedelta(days=1)
    memory.add("Uses Go", user_id="ann", expires_at=end, **TEAM)
    [record] = memory.learn("We use Go", user_id="ann", **TEAM).updated
    assert record.expires_at is None


def test_tools_tell_the_model_what_is_not_allowed(caplog):
    memory = Memory(access=team)
    anns = SharedMemoryTools(memory, user_id="ann", **TEAM)
    sams = SharedMemoryTools(memory, user_id="sam", **TEAM)
    eves = SharedMemoryTools(memory, user_id="eve", **TEAM)
    assert anns.save_shared_memory("Deploys are on Tuesdays").startswith("Saved")
    [record] = memory.recent(user_id="ann", **TEAM)
    assert record.id in sams.search_shared_memory("deploys")
    assert record.id in sams.list_shared_memories()
    assert "team" in sams.recall("deploys")
    denied = "Not done: this user is not allowed to do that."
    assert sams.save_shared_memory("x") == sams.forget_shared_memory(record.id) == denied
    assert eves.search_shared_memory("deploys") == eves.list_shared_memories() == denied
    with pytest.raises(AccessDenied):
        eves.recall("deploys")
    assert "search_shared_memory" in anns.forget_shared_memory("made-up")
    assert MemoryTools(memory, user_id="ann").search_memory("deploys") == "Nothing found."
    assert anns.forget_shared_memory(record.id) == "Deleted."
    assert not caplog.records

    writer = MemoryTools(Memory(access=lambda access: access.action != "read"), user_id="sam")
    assert writer.save_memory("Likes tea").startswith("Saved")
    assert writer.forget_memory("made-up").startswith("Nothing changed")

    with caplog.at_level(logging.WARNING):
        answer = MemoryTools(Memory(access=lambda access: 1 / 0), user_id="sam").save_memory("x")
    assert "could not be checked" in answer
    assert "division by zero" in caplog.text


# The ready-made checks, against a stand-in for the servers


@pytest.fixture
def server():
    """Answers with server.answer, and keeps what it was asked."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            found.asked.append((self.path, self.headers.get("Authorization"), body))
            status, answer, headers = found.answer
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

        do_GET = do_POST

        def log_message(self, *args):
            pass

    found = HTTPServer(("127.0.0.1", 0), Handler)
    found.url = f"http://127.0.0.1:{found.server_port}"
    found.asked = []
    thread = threading.Thread(target=found.serve_forever)
    thread.start()
    yield found
    found.shutdown()
    thread.join()
    found.server_close()


SAMS_OWN = Access("sam", "read", None, None)
SHARED = Access("sam", "write", "payments", "bot")


def test_openfga_is_asked_about_a_relation(server):
    server.answer = 200, {"allowed": True}, {}
    check = OpenFGA(server.url + "/", "store1", model_id="model1", token=lambda: "key")
    assert check(SHARED) is True and check(SAMS_OWN) is True
    [shared, own] = server.asked
    assert shared == (
        "/stores/store1/check",
        "Bearer key",
        {
            "authorization_model_id": "model1",
            "tuple_key": {
                "user": "user:sam",
                "relation": "can_write",
                "object": "memory_space:payments",
            },
        },
    )
    own_thing = {"user": "user:sam", "object": "personal_memory:sam"}
    assert own[2]["tuple_key"] == {**own_thing, "relation": "can_read"}
    assert own[2]["contextual_tuples"] == {"tuple_keys": [{**own_thing, "relation": "owner"}]}


def test_openfga_can_use_your_own_types_and_never_a_group_as_the_user(server):
    server.answer = 200, {"allowed": False}, {}
    check = OpenFGA(
        server.url, "s", user_type="person", space_type="team", relations={"read": "member"}
    )
    for user_id, sent in [("*", "%2A"), ("a#member", "a%23member"), ("a: %b", "a%3A%20%25b")]:
        assert check(Access(user_id, "read", "payments", None)) is False
        assert server.asked[-1][2]["tuple_key"] == {
            "user": f"person:{sent}",
            "relation": "member",
            "object": "team:payments",
        }
    assert server.asked[-1][1] is None


def test_cerbos_is_asked_about_a_resource(server):
    allow = {"results": [{"actions": {"read": "EFFECT_ALLOW", "write": "EFFECT_DENY"}}]}
    server.answer = 200, allow, {}
    people = {"sam": {"id": "admin", "roles": ["employee"], "attr": {"teams": ["payments"]}}}
    check = Cerbos(server.url, principal=people.__getitem__)
    assert check(SAMS_OWN) is True and check(SHARED) is False
    [own, shared] = [body for _, _, body in server.asked]
    assert own["principal"] == {**people["sam"], "id": "sam"}
    assert own["resources"] == [
        {
            "resource": {"kind": "memory", "id": "user:sam", "attr": {"owner": "sam"}},
            "actions": ["read"],
        }
    ]
    assert shared["resources"][0]["resource"] == {
        "kind": "memory",
        "id": "space:payments",
        "attr": {"space": "payments", "agent_id": "bot"},
    }
    Cerbos(server.url)(SAMS_OWN)
    assert server.asked[-1][2]["principal"] == {"id": "sam", "roles": ["user"]}


def test_open_policy_agent_is_asked_for_a_rule(server):
    check = OpenPolicyAgent(server.url, token="key")
    for answer, allowed in [
        ({"result": True}, True),
        ({"result": False}, False),
        ({}, False),
        ({"result": {"allow": False}}, False),
        ({"result": "true"}, False),
    ]:
        server.answer = 200, answer, {}
        assert check(SHARED) is allowed
    asked = {"user_id": "sam", "action": "write", "space": "payments", "agent_id": "bot"}
    assert server.asked[0] == ("/v1/data/memorbit/allow", "Bearer key", {"input": asked})
    OpenPolicyAgent(server.url, path="/app/may")(SHARED)
    assert server.asked[-1][0] == "/v1/data/app/may"


def test_answers_that_make_no_sense_deny(server):
    checks = [OpenFGA(server.url, "s"), Cerbos(server.url), OpenPolicyAgent(server.url)]
    yes = {"allowed": True, "result": True, "results": [{"actions": {"read": "EFFECT_ALLOW"}}]}
    for check in checks:
        memory = Memory(access=check)
        server.answer = 200, yes, {}
        assert memory.recent(user_id="sam") == []
        for answer in [
            (500, yes, {}),
            (403, yes, {}),
            (200, b"<html>", {}),
            (200, [yes], {}),
            (302, yes, {"Location": server.url + "/elsewhere"}),
        ]:
            server.answer = answer
            with pytest.raises(AccessDenied) as error:
                memory.recent(user_id="sam")
            assert error.value.__cause__
    assert all(path != "/elsewhere" for path, _, _ in server.asked)


def test_a_slow_or_missing_server_denies(server):
    server.shutdown()  # It still accepts connections, but nobody answers.
    slow = Memory(access=OpenPolicyAgent(server.url, timeout=0.1))
    with pytest.raises(AccessDenied):
        slow.recent(user_id="sam")
    with pytest.raises(AccessDenied):
        Memory(access=OpenPolicyAgent("http://127.0.0.1:1")).recent(user_id="sam")
    with pytest.raises(ValueError, match="http"):
        OpenPolicyAgent("file:///etc")


def test_casbin_can_get_the_values_of_your_model():
    class Enforcer:
        def enforce(self, *values):
            asked.append(values)
            return True

    asked = []
    assert Casbin(Enforcer())(SHARED) and Casbin(Enforcer())(SAMS_OWN)
    assert Casbin(Enforcer(), request=lambda a: (a.user_id, "acme", a.space, a.action))(SHARED)
    assert asked == [
        ("user:sam", "space:payments", "write"),
        ("user:sam", "user:sam", "read"),
        ("sam", "acme", "payments", "write"),
    ]


# The policies in examples/access, on the real access systems


def send(url, data, method="POST"):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    kind = "text/plain" if isinstance(data, bytes) else "application/json"
    request = urllib.request.Request(url, body, {"Content-Type": kind}, method=method)
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response) if response.status == 200 or response.status == 201 else None


def address(name):
    variable = f"MEMORBIT_TEST_{name}"
    if not (url := os.environ.get(variable)):
        pytest.skip(f"set {variable} to the server's address to run this")
    return url


def real_openfga():
    url = address("OPENFGA")
    store = send(f"{url}/stores", {"name": f"memorbit_test_{uuid.uuid4().hex}"})["id"]
    model = json.loads((POLICIES / "openfga.json").read_text())
    send(f"{url}/stores/{store}/authorization-models", model)
    thing = "memory_space:payments"
    tuples = [
        {"user": "user:sam", "relation": "member", "object": thing},
        {"user": "user:ann", "relation": "editor", "object": thing},
    ]
    send(f"{url}/stores/{store}/write", {"writes": {"tuple_keys": tuples}})
    return OpenFGA(url, store)


def real_cerbos():
    roles = {"sam": "member", "ann": "editor"}

    def principal(user_id):
        if user_id not in roles:
            return {"roles": ["user"]}
        return {"roles": [roles[user_id]], "attr": {"teams": ["payments"]}}

    return Cerbos(address("CERBOS"), principal=principal)


def real_opa():
    url = address("OPA")
    send(f"{url}/v1/policies/memorbit", (POLICIES / "memorbit.rego").read_bytes(), "PUT")
    send(f"{url}/v1/data/members", {"sam": ["payments"]}, "PUT")
    send(f"{url}/v1/data/editors", {"ann": ["payments"]}, "PUT")
    return OpenPolicyAgent(url)


def real_casbin():
    casbin = pytest.importorskip("casbin")
    files = POLICIES / "casbin_model.conf", POLICIES / "casbin_policy.csv"
    return Casbin(casbin.Enforcer(*map(str, files)))


@pytest.mark.parametrize("make", [real_openfga, real_cerbos, real_opa, real_casbin])
def test_the_example_policies_on_a_real_system(make):
    memory = Memory(access=make())

    def denied(call, *args, **kwargs):
        with pytest.raises(AccessDenied) as error:
            call(*args, **kwargs)
        assert error.value.__cause__ is None, repr(error.value.__cause__)

    record = memory.add("Deploys are on Tuesdays", user_id="ann", **TEAM)
    assert memory.recent(user_id="sam", **TEAM) == memory.recent(user_id="ann", **TEAM) == [record]
    denied(memory.add, "x", user_id="sam", **TEAM)
    denied(memory.update, record.id, user_id="sam", text="x", **TEAM)
    denied(memory.forget, record.id, user_id="sam", **TEAM)
    denied(memory.recent, user_id="ann", space="sales")
    # Names that mean something else in one of the systems.
    for user_id in ["eve", "*", "payments-editor", "editor", "a#member", "https://id.example/1#2"]:
        denied(memory.recent, user_id=user_id, **TEAM)
        own = memory.add("own", user_id=user_id, agent_id="bot")
        assert memory.get(own.id, user_id=user_id, agent_id="bot") == own
        assert memory.forget_user(user_id=user_id) == 1
    assert memory.forget_space(user_id="ann", **TEAM) == 1
