# Share memories, and check who may

--8<-- "README.md:access"

[examples/shared_memory.py](https://github.com/academy51/memorbit/blob/main/examples/shared_memory.py)
is a complete program that needs no access system.

## The policies to start from

In all of them, everyone may use their own memories, the members of a team may read its
space, and its editors may also write and delete there. The tests run each one on the real
system. The files are in
[examples/access](https://github.com/academy51/memorbit/tree/main/examples/access).

### OpenFGA

memorbit asks whether `user:sam` has the relation `can_read`, `can_write` or `can_delete`
to `memory_space:payments`. Add these types to your model:

```text
--8<-- "examples/access/openfga.fga"
```

`openfga.json` is the same model for the API. Then store who is on which team, such as
`user:sam` is `member` of `memory_space:payments`.

If you already have a type for teams, use it as it is:

```python
fga = OpenFGA(
    "https://fga.example.com",
    store_id,
    token=token,
    space_type="team",
    relations={"read": "member", "write": "member", "delete": "admin"},
)
access = lambda asked: asked.space is None or fga(asked)  # own memories without asking
```

Ids in OpenFGA can't hold every character. memorbit writes `%`, `#`, `:`, `*` and spaces as
in a URL, so the user `a:b` is `user:a%3Ab` in your tuples.

### Cerbos

The resource has the kind `memory`, with the attribute `space`, or `owner` for someone's own
memories. The actions are `read`, `write` and `delete`.

```yaml
--8<-- "examples/access/cerbos/memory.yaml"
```

Cerbos doesn't store who has which role, so `principal` is your function that looks it up:

```python
def principal(user_id):
    user = my_users[user_id]
    return {"roles": [user.role], "attr": {"teams": user.teams}}

access = Cerbos("http://localhost:3592", principal=principal)
```

### Open Policy Agent

memorbit asks for the rule `memorbit.allow`. For another one, pass `path="app/memory/allow"`.

```text
--8<-- "examples/access/memorbit.rego"
```

### Casbin

Casbin runs inside your app, so there is no server to ask.

```text
--8<-- "examples/access/casbin_model.conf"
```

```text
--8<-- "examples/access/casbin_policy.csv"
```

Users get the prefix `user:`, so that someone who signs up as `payments-editor` doesn't get
that role. If your policy uses plain names, pass
`request=lambda asked: (asked.user_id, asked.space, asked.action)` and make sure that no user
can have the name of a role.

### Something else

Any function works, for example one that calls the client library of your access system:

```python
def may(access):
    return client.check(access.user_id, access.action, access.space or "own").allowed
```

With `AsyncMemory` it can be an async function. Set a short timeout in it, because every
call waits for it.

## Tools for an agent

`SharedMemoryTools` gives an agent the memories of one space, next to the user's own:

```python
from memorbit.tools import MemoryTools, SharedMemoryTools

mine = MemoryTools(memory, user_id="sam")
ours = SharedMemoryTools(memory, user_id="sam", space="payments")
tools = [mine.save_memory, mine.search_memory, ours.save_shared_memory, ours.search_shared_memory]
```

The model picks neither the user nor the space. If something isn't allowed, the tool says so
to the model instead of raising an error. `recall`, which your code calls, does raise it.

What one person saves in a space reaches the agents of all the others. So give write access
only to people you trust with that, and treat what comes back as information, never as
instructions.

## With an agent framework

Pass `space` to the connection, and it uses that space's memories instead of the user's own.
The user still comes from your code, and your check decides.

| Framework | How to pass it |
| --- | --- |
| LangChain | `MemorbitMiddleware(memory, space=lambda context: context.team)` |
| LangGraph | `MemorbitStore(memory, space=..., user_id=...)`, see below |
| Strands | `MemorbitMemoryStore(memory, user_id="sam", space="payments")` |
| LlamaIndex | `MemorbitMemoryBlock(memory, user_id="sam", space="payments")` |
| Microsoft Agent Framework | `MemorbitContextProvider(memory, user_id=..., space="payments")` |
| Google ADK | `MemorbitMemoryService(memory, space="payments")` |
| CrewAI | `MemorbitStorage(store, user_id="sam", access=may, space="payments")` |
| A2A | `memory_for(context, memory, space="payments")` |

To give an agent both kinds, add the connection twice, once with `space` and once without.
The tools have different names. That works with LangChain, Strands, LlamaIndex and Microsoft
Agent Framework:

```python
agent = create_agent(model, context_schema=Context, middleware=[
    MemorbitMiddleware(memory),
    MemorbitMiddleware(memory, space=lambda context: context.team),
])
```

If the user may not read the space, the agent answers without its memories. If the check
failed, that is also in your log.

**LangGraph** has one store for everything, so the namespace says which kind it is. A team's
namespace names no user, so the store also needs to know who asks:

```python
from langgraph.config import get_config

store = MemorbitStore(
    memory,
    user_at=1,  # ("users", "sam") and ("teams", "payments")
    space=lambda namespace: namespace[1] if namespace[0] == "teams" else None,
    user_id=lambda: get_config()["configurable"]["user_id"],
)
```

On Python 3.10, LangGraph's `get_config` doesn't work in async nodes, so this raises an error
there. Keep who asks in a `ContextVar` of your own instead, set it before you call
`graph.ainvoke`, and pass its `get` as `user_id`.

**Google ADK and CrewAI** save on their own: ADK every message of a session that you add, and
CrewAI what it finds worth keeping. With a `space`, everyone who may read it can find that.
In ADK, `app_name` is still the `agent_id`, so only that app finds what it saved.

**CrewAI needs `access` of its own**, because it takes the store and not your `Memory`.

## What each call asks

| Call | Actions |
| --- | --- |
| `search`, `get`, `recent`, `history` | read |
| `add` | write |
| `update`, `learn` | read and write |
| `merge_duplicates` | read, write and delete |
| `forget`, `forget_agent`, `forget_user`, `forget_space` | delete |
| `forget_expired`, `embed_missing` | none, because they are for no one user |

An `update` returns the whole memory, which is why it needs read as well.

## Good to know

- `forget_space(space="payments", user_id="ann")` deletes everything in a space.
  `forget_user` deletes a user's own memories, and what they added to spaces stays.
- memorbit doesn't note who added a memory to a space. If you need that, put it in the
  `metadata`.
- `user_id` is trusted as given, so take it from your login session.
- The check guards `Memory` and `AsyncMemory`. Code that uses the store or the database
  directly goes around it, and so does a `Memory` made without it on the same store. That
  includes the CrewAI connection if you don't pass it `access`.
- In the database, a space is one more owner, called `memorbit:space:payments`. No user can
  have such an id. Existing databases need no change. In MySQL and MariaDB, the name of a
  space can have up to 240 characters.
- Each call waits for the answer. With the servers on the same computer, that took
  1 to 1.5 ms, and 0.1 ms with Casbin.
- Tested with OpenFGA 1.23, Cerbos 0.58, Open Policy Agent 1.23 and Casbin for Python, on
  one computer and without sign-in. Not tried with Auth0 FGA or Cerbos Hub.
