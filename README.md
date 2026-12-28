# memorbit

<!-- --8<-- [start:intro] -->
Long-term memory for AI agents and chat agents. A Rust core that you can use from
Python, Node.js and Rust. Start in memory, then move to SQLite, Postgres, MySQL, Redis
or MongoDB by changing one line.

> Early version. The API may change between releases. Databases upgrade
> themselves, but keep a backup of important data.
<!-- --8<-- [end:intro] -->

[How it is built](https://github.com/academy51/memorbit/blob/main/docs/architecture.md) ·
[Compared with others](https://github.com/academy51/memorbit/blob/main/docs/comparison.md) ·
[Examples](https://github.com/academy51/memorbit/blob/main/docs/examples.md) ·
[Search quality](https://github.com/academy51/memorbit/blob/main/docs/quality.md) ·
[Contributing](https://github.com/academy51/memorbit/blob/main/CONTRIBUTING.md) ·
[Changelog](https://github.com/academy51/memorbit/blob/main/CHANGELOG.md) ·
[Security](https://github.com/academy51/memorbit/blob/main/SECURITY.md)

## Install

<!-- --8<-- [start:install] -->
With Python 3.10 or newer:

```sh
pip install memorbit
```

Some features need extra packages. Name the feature to add them, for example
`pip install "memorbit[langchain]"`.

There are ready-made packages for Linux (x86-64 and ARM, glibc 2.28 or newer), macOS
(Intel and Apple silicon) and Windows (x86-64). Anywhere else, pip builds memorbit
from source, which needs a current [Rust](https://rustup.rs) and a C compiler. On Linux
it also needs `pkg-config` and the OpenSSL headers
(`apt install build-essential pkg-config libssl-dev`).

To get the newest code, run `pip install git+https://github.com/academy51/memorbit`. To
work on it, clone it and run `pip install .` in its folder. Both build from source.

For Node.js, see [below](https://github.com/academy51/memorbit#use-it-from-javascript-and-typescript).
It is not on crates.io yet.
<!-- --8<-- [end:install] -->

## Use it from Python

<!-- --8<-- [start:python] -->
```python
from memorbit import Memory, SQLiteStore

memory = Memory(SQLiteStore("memory.db"))  # or Memory() to keep it in memory

fact = memory.add("Allergic to peanuts", user_id="sam")
memory.add("Prefers short answers", user_id="sam", agent_id="support")

for result in memory.search("Any peanuts in this?", user_id="sam", agent_id="support"):
    print(result.score, result.record.text)

memory.update(fact.id, user_id="sam", text="Allergic to all nuts")
memory.forget(fact.id, user_id="sam")
```

`memory.recent()` lists the newest memories and `memory.get()` fetches one.

### When a fact changes

An update keeps the same id and keeps the old text as history. Searches return
only the current text.

```python
job = memory.add("Works at Acme", user_id="sam")
memory.update(job.id, user_id="sam", text="Works at Globex")

for version in memory.history(job.id, user_id="sam"):  # newest first
    print(version.text, version.valid_from, version.valid_to)
```

`valid_to` is `None` for the current version. Changing only the metadata edits it
in place and keeps no history. Forgetting a memory deletes all its versions.

### Search the past

`as_of` searches what was known at an earlier time. Each memory has the text it had
then, and memories added later are not found.

```python
from datetime import datetime, timedelta, timezone

last_month = datetime.now(timezone.utc) - timedelta(days=30)
for result in memory.search("Where does Sam work?", user_id="sam", as_of=last_month):
    print(result.record.text, result.record.valid_to)  # None if it is still current
```

What you forget is gone from the past too, and so are memories that have expired since.
The time needs a time zone. Metadata has no history of its own, so each text comes with the
metadata it had last.

### Who sees what

| Call with | Finds and can change |
| --- | --- |
| `user_id` | memories shared by all of that user's agents |
| `user_id` and `agent_id` | that agent's own memories, plus the shared ones |

One user's memories are never returned for another user. A memory outside the
scope behaves as if it does not exist. The ids are trusted as given, so take
`user_id` from your login session, not from the model or the request body.

To share memories between users, see
[Share memories, and check who may](https://github.com/academy51/memorbit#share-memories-and-check-who-may).

To delete in bulk, use `forget_agent(user_id=..., agent_id=...)` for one agent's
own memories, or `forget_user(user_id=...)` for all of a user's own memories. Both
delete the history too. Database backups are yours to manage.
<!-- --8<-- [end:python] -->

## Use it from JavaScript and TypeScript

<!-- --8<-- [start:javascript] -->
The Node.js package runs the same Rust core as the Python one, so both behave the same
and can share a database. It has its own TypeScript types.

It is not on npm yet, so `npm install memorbit` does not work. Install it from the code.
You need Node.js 22.12 or newer, Git, a current [Rust](https://rustup.rs) and a C
compiler. On Linux you also need `make` and Perl (`apt install build-essential perl`).

```sh
npm install --allow-git=root github:academy51/memorbit
```

The first build takes a few minutes. npm 12 refuses packages from Git without
`--allow-git=root`. Older versions don't need it.

```ts
import { Memory, SQLiteStore } from "memorbit";

const store = await SQLiteStore.open("memory.db");
const memory = new Memory({ store }); // or new Memory() to keep it in memory

const fact = await memory.add("Allergic to peanuts", { userId: "sam" });
await memory.add("Prefers short answers", { userId: "sam", agentId: "support" });

const found = await memory.search("Any peanuts in this?", { userId: "sam", agentId: "support" });
for (const { score, record } of found) {
  console.log(score, record.text);
}

await memory.update(fact.id, { userId: "sam", text: "Allergic to all nuts" });
await memory.forget(fact.id, { userId: "sam" });
```

Everything else is as in the Python guides, with these differences:

- Names are in camel case, such as `forgetUser` and `expiresAt`, and a missing value is
  `null`.
- `keepExpired` is in milliseconds, and `null` keeps expired memories until you call
  `forgetExpired`.
- Every call returns a promise and runs on another thread, so it doesn't hold up your
  server. Up to 16 calls run at once. Change that with `maxThreads`.
- `search` takes a `Date` as `asOf`, to search what was known then.
- You connect to a database with `await PostgresStore.connect(url)`, and in the same way
  with `MySQLStore`, `RedisStore` and `MongoDBStore`.
- `new Memory({ store, embedder: "local" })` searches by meaning with a small model on
  your own computer, and `await memory.embedMissing()` includes the memories you already
  have. `downloadModel()` gets the model ahead of time.
- `embedder` and `model` may be async functions:

```ts
const memory = new Memory({
  store: await PostgresStore.connect("postgresql://..."),
  embedder: (text) => myModel.embed(text), // any list of numbers
  embeddingModel: "my-model",
  model: async (prompt) => (await client.responses.create({ model: "...", input: prompt })).output_text,
});
const learned = await memory.learn(messages, { userId: "sam" });
```

- `access` takes your own function, normal or async, and a refusal is an
  `AccessDeniedError`. The ready-made checks for OpenFGA and others are only in Python.
- Unusable values, such as an empty `userId`, raise an `InvalidError`.
- `Date` has no microseconds, so times are cut to milliseconds when you read them. Whole
  numbers above 2^53 in metadata that Python saved lose digits when you read them. The
  database keeps both as they were.

Not there yet: Elasticsearch, OpenSearch, DynamoDB, Cosmos DB, stores of your own and
the agent framework connections, which are written in Python. It needs Node.js, so it
doesn't run in browsers or edge functions, and it was not tried with Bun or Deno.
<!-- --8<-- [end:javascript] -->

## A chat agent that remembers

<!-- --8<-- [start:chat-agent] -->
[examples/chat_agent.py](https://github.com/academy51/memorbit/blob/main/examples/chat_agent.py) runs without an API key. The heart of it:

```python
def reply(self, text):
    found = self.memory.search(text, **self.scope)         # 1. recall
    facts = "\n".join(f"- {r.record.text}" for r in found)
    answer = self.llm([
        {"role": "system", "content": f"What you know about this user:\n{facts}"},
        {"role": "user", "content": text},
    ])                                                     # 2. answer
    self.memory.add(text, **self.scope)                    # 3. remember
    return answer
```

Run it, say "My dog is called Rex", quit, run it again and ask "What is my dog called?".
<!-- --8<-- [end:chat-agent] -->

## Learn from conversations

<!-- --8<-- [start:learning] -->
`add` saves exactly what you give it. `learn` reads a conversation and works out what
is worth keeping. It needs a language model, which you pass as a function from a prompt
to the model's answer, so any provider or a local model will do:

```python
def ask(prompt: str) -> str:
    return client.responses.create(model="...", input=prompt).output_text  # OpenAI, for example

memory = Memory(store, model=ask)
memory.add("Works at Acme", user_id="sam")

learned = memory.learn(
    [
        {"role": "assistant", "content": "How was your week?"},
        {"role": "user", "content": "Great, I left Acme and joined Globex!"},
    ],
    user_id="sam",
)
learned.updated  # "Works at Globex". The history still has "Works at Acme"
learned.added    # new memories
learned.skipped  # what was not saved, and why
```

Memory libraries tend to fill up with junk and stale facts, so the model only proposes,
and memorbit checks before it saves:

- **The user must have said it.** The model has to quote the words behind each fact, and
  they must be in a message with the role `user`. That keeps out inventions, the
  assistant's own claims and old memories in the system prompt. Code blocks, quoted
  lines and longer texts in quotation marks don't count, because people paste them.
- **Known facts are skipped**, also when they are worded differently.
- **Outdated facts are updated**, with the old text kept as history. `learn` itself never
  deletes anything.
- **Passwords, keys and card numbers are skipped** when they are easy to recognise.
- **Facts that end get an end.** "I'm in Paris until Friday" [expires](https://github.com/academy51/memorbit#let-memories-expire)
  after Friday. It doesn't replace "Lives in Oslo", which lasts longer.
- **Agents keep to themselves.** With an `agent_id`, `learn` reads the memories shared by
  all the user's agents but doesn't change them.

If the model fails or its answer makes no sense, `learn` raises an error and saves
nothing. Each call asks the model for facts, a second time if it finds none, and once more
if there are memories to compare them with. So call it after a conversation or every few
messages, away from the reply that the user is waiting for. Pass each message once. To
steer it, add `instructions="Only save food preferences."`.

The quote shows that the user said those words, not that the model understood them. Text
pasted without quotation marks looks like the user's own, so leave out documents and web
pages.

How much `learn` finds depends on the model. In 24 made-up chats with 104 facts,
gpt-oss-20b found 95, and the smaller Qwen3 4B found 66. The small one often wrote facts
from other languages in English, and once got a city wrong. Larger hosted models were not
tried. You can [measure your own model](https://github.com/academy51/memorbit/blob/main/benchmarks/README.md#learning-benchmark)
on the same chats.

### Merge duplicates

Memories saved with `add` can repeat each other. This turns equal ones into one:

```python
for merged in memory.merge_duplicates(user_id="sam"):
    print(merged.kept.text, len(merged.removed))
```

It ignores case, spacing and a final full stop, and needs no model. With
`use_model=True` it also asks the model which memories say the same in other words, and
keeps every wording in the history. A memory with a history or metadata of its own is
left alone if merging would lose it.
<!-- --8<-- [end:learning] -->

## Let memories expire

<!-- --8<-- [start:expiry] -->
Some things are only true for a while. Give those memories an end:

```python
from datetime import datetime, timedelta, timezone

next_week = datetime.now(timezone.utc) + timedelta(days=7)
trip = memory.add("In Paris for work", user_id="sam", expires_at=next_week)
memory.update(trip.id, user_id="sam", expires_at=None)  # it lasts after all
```

From that moment on, searches and lists leave the memory out. Soon after, it is deleted
for good, with its history. The first call to a `Memory` that adds, updates, searches,
lists or learns does that, and then one such call an hour, for all users. That call takes
a little longer. A memory without `expires_at` never expires.

To keep expired memories for a while, in case an end was wrong, or until you say so:

```python
memory = Memory(store, keep_expired=timedelta(days=30))  # hidden, but not deleted yet
memory = Memory(store, keep_expired=None)                # only forget_expired deletes them
memory.forget_expired()                                  # deletes them now, returns how many
```

Until a memory is deleted, `history` and `forget` still work with its id. If deleting
fails, for example because the database user may not delete, the call that tried it still
succeeds. `forget_expired` raises the error, so call it once to check. An app that is not
running deletes nothing.
<!-- --8<-- [end:expiry] -->

## Share memories, and check who may

<!-- --8<-- [start:access] -->
Memories that belong to a team or a project go in a **space**. Who may use which space is
not for memorbit to decide: it asks the access system you already have, or a function of
yours, before every call.

```python
from memorbit import Access, AccessDenied, Memory

def may(access: Access) -> bool:
    if access.space is None:
        return True  # everyone may use their own memories
    return access.action in my_roles.actions(access.user_id, access.space)

memory = Memory(store, access=may)
memory.add("We deploy on Tuesdays", user_id="ann", space="payments")
memory.search("When do we deploy?", user_id="sam", space="payments")  # or AccessDenied
```

With a `space`, a call uses that space's memories instead of the user's own, and `user_id`
is who asks. The check gets the `user_id`, the `action` (`"read"`, `"write"` or
`"delete"`), the `space` (`None` for their own memories) and the `agent_id`.

- **Anything but `True` is a no.** If the check returns something else, raises an error
  or its server doesn't answer, the call raises `AccessDenied` and does nothing. The
  error's `__cause__` says what went wrong.
- **It is asked about own memories too**, so you can lock someone out completely.
- **Nothing is remembered.** A role you take away counts from the next call on.
- Without a check, a call with a `space` raises an error, so nothing is shared by accident.

These ask the usual access systems, and need no extra packages:

```python
from memorbit.access import Casbin, Cerbos, OpenFGA, OpenPolicyAgent

access = OpenFGA("http://localhost:8080", store_id)
access = Cerbos("http://localhost:3592", principal=roles_and_teams_of)
access = OpenPolicyAgent("http://localhost:8181")
access = Casbin(casbin.Enforcer("model.conf", "policy.csv"))
```

[Set up each one](https://github.com/academy51/memorbit/blob/main/docs/access.md), with a
policy to start from.
<!-- --8<-- [end:access] -->

## Use it from async code

<!-- --8<-- [start:async] -->
`AsyncMemory` has the same methods, and you await each one. Use it in FastAPI and
other async servers, where a blocking call would hold up every other request:

```python
from memorbit import AsyncMemory, PostgresStore

memory = AsyncMemory(PostgresStore("postgresql://..."), embedder=embed)

async def recall(text: str, user_id: str) -> list[str]:
    found = await memory.search(text, user_id=user_id)
    return [result.record.text for result in found]
```

- Create it once, when your app starts. Opening a database store blocks.
- `embed` may be a normal or an async function, and so may the `model` for `learn` and
  the `access` check.
- The work runs on up to 16 threads. Change that with `max_threads`.
- Cancelling a call stops the wait, but the change may still be saved.
<!-- --8<-- [end:async] -->

## Use it with agent frameworks

<!-- --8<-- [start:frameworks] -->
Installing memorbit alone brings in none of these. Add what you use:

```sh
pip install "memorbit[langchain]"
# or langgraph, a2a, strands, google-adk, llama-index, agent-framework, crewai
```

| Framework | Extra | What memorbit plugs in as | Example |
| --- | --- | --- | --- |
| LangChain | `langchain` | agent middleware | [frameworks/langchain_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/langchain_agent.py) |
| LangGraph | `langgraph` | a LangGraph store | [frameworks/langgraph_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/langgraph_agent.py) |
| A2A | `a2a` | tools inside your `AgentExecutor` | [a2a_agent.py](https://github.com/academy51/memorbit/blob/main/examples/a2a_agent.py) |
| Strands | `strands` | a store for `MemoryManager` | [frameworks/strands_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/strands_agent.py) |
| Google ADK | `google-adk` | a memory service | [frameworks/google_adk_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/google_adk_agent.py) |
| LlamaIndex | `llama-index` | a memory block | [frameworks/llama_index_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/llama_index_agent.py) |
| Microsoft Agent Framework | `agent-framework` | a context provider | [frameworks/microsoft_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/microsoft_agent.py) |
| CrewAI | `crewai` | storage for CrewAI's own memory | [frameworks/crewai_crew.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/crewai_crew.py) |
| OpenAI Agents SDK | none | plain tools | [frameworks/openai_agents.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/openai_agents.py) |
| Pydantic AI | none | plain tools | [frameworks/pydantic_ai_agent.py](https://github.com/academy51/memorbit/blob/main/examples/frameworks/pydantic_ai_agent.py) |

Each example holds two separate conversations, and the second one uses what the user
said in the first. Pass it the name of a model that you have a key for.

**LangChain.** The middleware puts matching memories in the system prompt before
each run. It also gives the agent tools to save, search and forget memories.

```python
from langchain.agents import create_agent
from memorbit.langchain import MemorbitMiddleware

agent = create_agent(model, middleware=[MemorbitMiddleware(memory)], context_schema=Context)
agent.invoke({"messages": [("user", "What is my dog called?")]}, context=Context(user_id="sam"))
```

`Context` is your own class with a `user_id`. If yours is named differently, pass
`user_id=lambda context: context.account`. The model never sees or picks the user.

**LangGraph.** `MemorbitStore` is a LangGraph store, for memory that lasts across
threads. Keep using a LangGraph checkpointer for the conversation itself.

```python
from memorbit.langgraph import MemorbitStore

graph = builder.compile(checkpointer=checkpointer, store=MemorbitStore(memory))
```

Namespaces must contain the user id, first by default: `("sam", "memories")`. For
`("memories", "sam")` pass `user_at=1`. A call that names no user raises an error,
so you cannot search or list across users. Items do not expire. An item with one
text field is an ordinary memory, so `memory.search` finds it too.

**A2A** connects agents and has no place to plug in a memory. An agent you serve
over A2A can still remember its callers. Inside your `AgentExecutor`:

```python
from memorbit.a2a import memory_for

tools = memory_for(context, memory)  # the caller your server authenticated
remembered = tools.recall(context.get_user_input())
```

It raises an error for callers without authentication. If one agent calls on behalf
of many people, pass `user_id=` to tell them apart.
[examples/a2a_agent.py](https://github.com/academy51/memorbit/blob/main/examples/a2a_agent.py) is a complete server.

**Strands.** The agent finds matching memories before each model call, and gets
tools to save, correct and forget them.

```python
from strands import Agent
from strands.memory import MemoryManager
from memorbit.strands import MemorbitMemoryStore

store = MemorbitMemoryStore(memory, user_id="sam")
agent = Agent(model=model, memory_manager=MemoryManager(stores=[store]))
```

**Google ADK.** Pass the service to your `Runner` and give the agent ADK's
`preload_memory` tool. ADK's `app_name` becomes the `agent_id`.

```python
from memorbit.google_adk import MemorbitMemoryService

service = MemorbitMemoryService(memory)
runner = Runner(agent=agent, app_name="app", session_service=sessions, memory_service=service)
await service.add_session_to_memory(session)  # after a conversation
```

`add_session_to_memory` saves every message, as in ADK's own services. To save only
chosen facts, use `add_memory`, or give the agent the tools under "Anything else".

**LlamaIndex.** Add the block to a LlamaIndex `Memory`, and its tools to the agent.

```python
from llama_index.core.memory import Memory as ChatMemory
from memorbit.llama_index import MemorbitMemoryBlock

block = MemorbitMemoryBlock(memory, user_id="sam")
agent = FunctionAgent(llm=llm, tools=block.tools())
await agent.run(text, memory=ChatMemory.from_defaults(memory_blocks=[block]))
```

LlamaIndex puts the memories in a second system message. Some models, such as gpt-oss,
ignore all but the first. For those, add `insert_method="user"` to `from_defaults`.

**Microsoft Agent Framework.** The provider recalls memories and adds the tools.

```python
from memorbit.agent_framework import MemorbitContextProvider

provider = MemorbitContextProvider(memory, user_id=lambda session: session.state["user"])
agent = Agent(client, context_providers=[provider])
```

**CrewAI.** CrewAI has a memory of its own that decides what to remember. This keeps
its records in a memorbit store, one user at a time.

```python
from crewai import Memory as CrewMemory
from memorbit.crewai import MemorbitStorage

storage = MemorbitStorage(SQLiteStore("crew.db"), user_id="sam")
crew = Crew(agents=agents, tasks=tasks, memory=CrewMemory(storage=storage))
```

If you use an [access check](https://github.com/academy51/memorbit#share-memories-and-check-who-may),
pass it here too, as `access=`. This connection takes the store, so it doesn't see the check
of your `Memory`.

**A team's memories.** Each connection takes a `space`, and then uses the memories that a
team shares. [How to add them](https://github.com/academy51/memorbit/blob/main/docs/access.md#with-an-agent-framework).

**Anything else.** Most frameworks accept plain functions as tools:

```python
from memorbit.tools import MemoryTools

mine = MemoryTools(memory, user_id="sam")
tools = [mine.save_memory, mine.search_memory, mine.forget_memory]
remembered = mine.recall("What is my dog called?")  # add this to the system prompt
```

OpenAI Agents SDK, Pydantic AI and Agno, and the frameworks above, all turned these
into tools correctly in December 2026. Some want them wrapped first, such as
`function_tool(mine.save_memory)`.

Each framework above, except A2A, was also tried with a live model: gpt-oss-20b, a small
one. It saved and recalled facts through each. When a fact changed or should be forgotten, it sometimes
said so without calling the tool, so test that with your own model.
<!-- --8<-- [end:frameworks] -->

## Use it with coding agents

<!-- --8<-- [start:coding-agents] -->
`memorbit-mcp` gives Claude Code, Cursor and other tools that support
[MCP](https://modelcontextprotocol.io) a memory that lasts between sessions. It
runs on your machine and keeps everything in `~/.memorbit/memory.db`. Install it
as a command with [uv](https://docs.astral.sh/uv/):

```sh
uv tool install "memorbit[mcp]"
```

Then add it to the tools you use. They all share one memory.

**Claude Code**

```sh
claude mcp add --scope user memorbit -- memorbit-mcp
```

**Codex**

```sh
codex mcp add memorbit -- memorbit-mcp
```

**VS Code**

```sh
code --add-mcp '{"name":"memorbit","type":"stdio","command":"memorbit-mcp"}'
```

**Cursor**: put this in `~/.cursor/mcp.json`. Most other tools take the same JSON.

```json
{
  "mcpServers": {
    "memorbit": { "type": "stdio", "command": "memorbit-mcp" }
  }
}
```

If a tool can't find `memorbit-mcp`, give it the full path, which
`which memorbit-mcp` prints (`where` on Windows).

To try it, say "Remember that I prefer small commits", start a new session and ask
"What do you remember about me?". Agents decide for themselves when to use the
memory. If yours rarely does, add a line to its `AGENTS.md` or `CLAUDE.md`, such as
"Search memorbit before each task, and save lasting decisions to it."

The agent can search, list, save and permanently delete memories. What it finds
goes to the model you use, like the rest of your conversation.

| Setting | Or variable | Meaning |
| --- | --- | --- |
| `--store` | `MEMORBIT_STORE` | another SQLite file, or a database URL from [Storage](https://github.com/academy51/memorbit#storage) |
| `--user` | `MEMORBIT_USER` | whose memories to use. Required with a database URL. The model can't change it |
| `--agent` | `MEMORBIT_AGENT` | keep new memories to one project or agent. It still reads the shared ones |
| `--embedder local` | `MEMORBIT_EMBEDDER=local` | also [search by meaning](https://github.com/academy51/memorbit#search-by-meaning), with a small model on your computer. It is downloaded once, 57 MB |

Put a database URL that holds a password in the variable, because other programs
can see a command's arguments. Anyone who can change these settings can choose any
user, so don't share one database between people who may not see each other's
memories.

This one works only for tools on your own computer. For claude.ai, Claude's phone apps and
ChatGPT, host `memorbit-server`, where people sign in and each reaches only their own
memories: [how to host it](https://github.com/academy51/memorbit/blob/main/docs/hosting.md).

Without `--embedder local`, search matches words only. With it, memories you already have
are included too. All tools that share a memory need the same setting, because one that
runs without it saves memories that the others find by words only, until they next start.
To use a model of your own, start the server from
your own script: `create_server(memory, user_id="sam").run()`, with `create_server`
from `memorbit.mcp`.
<!-- --8<-- [end:coding-agents] -->

## Search by meaning

<!-- --8<-- [start:meaning] -->
By default search matches words, so "Which car do I own?" does not find "Drives a
Tesla". This matches by meaning as well, without an account or a key:

```python
memory = Memory(store, embedder="local")
```

memorbit then uses a small free model on your own computer. It downloads the model from
Hugging Face when it first needs it, 57 MB, and keeps it for next time. Your texts never
leave the computer.

- It is made for 40 languages, and finds a fact from a question in another one.
- It is fast, because it only looks up its words and averages them. For the same reason
  it doesn't notice word order, and misses links that take some thought: it can fail to
  find "Loves sushi" for "Any ideas for dinner?". On
  [public tests](https://github.com/academy51/memorbit/blob/main/docs/quality.md) it does better than words alone, and
  about as well as a common small model.
- While it is in use, it takes about 75 MB of memory, once for the whole process.
- The model is [bekko-static-embedding-v1](https://huggingface.co/hotchpotch/bekko-static-embedding-v1),
  under the MIT licence. memorbit accepts only the exact files it was tested with.

It is off by default, so that memorbit never downloads anything you didn't ask for.

**Without internet, or in a Docker image**, get the model ahead of time.
`memorbit.download_model()` does that and returns its folder. It is under your user's
cache folder. Set `MEMORBIT_MODELS` to keep it somewhere else, and to use a copy.

**To use a model of your own**, pass any function that turns text into a vector:

```python
memory = Memory(store, embedder=lambda text: my_model.embed(text))
```

Vectors from different models cannot be compared, so a store holds those of one
model. Name yours with `embedding_model="..."`, and memorbit raises an error if a
different one is used later. Without a name it can only check the vector size. To
change models, start a new store and add the memories again.

### If you already have memories

Memories saved without an embedder are found by their words only. After you add one, call
this once:

```python
memory.embed_missing()  # returns how many
```

It covers all users and changes nothing else. If it is interrupted, call it again and it
carries on. Old texts in the history stay as they were.
<!-- --8<-- [end:meaning] -->

## Keep the original message

<!-- --8<-- [start:sources] -->
A memory is usually a short fact taken from a longer message. To be able to check
it later, pass the message as `source`:

```python
memory = Memory(store, keep_sources=True)
memory.add("Allergic to peanuts", user_id="sam", source="Careful, peanuts nearly killed me!")
```

This is off by default, because messages can hold more personal data than facts
do. While it is off, `source` is dropped and never reaches the database. Old
versions keep their own message, and forgetting a memory deletes it.
<!-- --8<-- [end:sources] -->

## Storage

<!-- --8<-- [start:storage] -->
| Backend | Create it with | Good for |
| --- | --- | --- |
| In memory | `InMemoryStore()` | tests and short-lived agents |
| SQLite | `SQLiteStore("memory.db")` | local apps on one machine |
| Postgres | `PostgresStore("postgresql://...")` | servers and several processes |
| MySQL, MariaDB | `MySQLStore("mysql://user:password@host:3306/database")` | servers and several processes |
| Redis, Valkey | `RedisStore("redis://:password@host:6379/0")` | servers that already run Redis |
| MongoDB | `MongoDBStore("mongodb://user:password@host:27017/database")` | servers and several processes |
| Elasticsearch, OpenSearch | `ElasticsearchStore(client)`, `OpenSearchStore(client)` | many memories per user |
| Amazon DynamoDB | `DynamoDBStore("memorbit")` | apps on AWS, without a server to run |
| Azure Cosmos DB | `CosmosDBStore(client)` | apps on Azure, without a server to run |

**Supabase** is Postgres, so pass the connection string from your project's
Connect dialog to `PostgresStore`.

- The store turns on row level security for its tables when it finds Supabase's
  public `anon` role, so the public web API cannot read memories.
- It uses no named prepared statements, which Supabase's transaction pooler does
  not support.
- Connections are encrypted when the server offers it. To also check the server's
  identity, download the certificate from your database settings and pass
  `ssl_root_cert="path/to/certificate.crt"`.

To let signed-in users read and search their own memories from your app, add the
[Supabase extension](https://github.com/academy51/memorbit/blob/main/supabase/README.md).

This was tested on a real Supabase project with Postgres 17, through its session
pooler and its transaction pooler.

**Postgres** needs version 14 or newer. If the database has pgvector, `PostgresStore`
uses it to compare vectors, and works without it too. Change the text of a memory with
`update`, not with SQL, or searches will not see the new words.

**MySQL** needs version 8.0.17 or newer. **MariaDB** uses the same `MySQLStore`
and a URL that also starts with `mysql://`.

- The database in the URL must exist. The store creates its tables in it.
- `user_id` and `agent_id` can have up to 255 characters. Longer ones raise an
  error and are never cut short.
- Ids are compared exactly. MySQL's usual text rules would treat "sam" and "Sam"
  as the same user, so the tables use a stricter one. Keep it if you create the
  tables yourself.
- Connections are encrypted when the server offers it. To also check the server's
  identity, pass `ssl_root_cert`.

This was tested on MySQL 8.0 and 9.7 and MariaDB 10.11, and not yet on a hosted
service such as Amazon RDS or PlanetScale.

**Redis** keeps everything in the server's memory, so check two of its settings:

- Persistence decides what survives a restart or a crash. With `appendonly yes`
  and the default `appendfsync everysec`, a crash can lose about the last second.
  With snapshots only, it can lose minutes.
- Set `maxmemory-policy noeviction`. Other policies may delete memories without
  an error when the server is full.

The index for searches is in that memory too. For 10,000 short memories it took
6 MB, next to 5 MB for the memories, or 9 MB next to 73 MB with vectors of 1,536
numbers.

Use a `rediss://` URL to encrypt the connection and check the server, and
`ssl_root_cert` to trust your own certificate authority. Give each store on one
server its own `key_prefix`. On a cluster, each store stays on one node. This was
tested on Redis 7.0 and Valkey 7.2, and not yet on a hosted service.

**MongoDB** needs no replica set.

- The URL must name a database. For Atlas, add the name to the `mongodb+srv://`
  URL it gives you.
- A memory and all its old versions are one document, which MongoDB limits to
  16 MB. An update that would pass the limit raises an error and changes nothing.
- If your app's database user may not create indexes, pass `create_index=False`, and
  open the store once without it, as a user who may.
- Encryption is set in the URL, for example `?tls=true&tlsCAFile=ca.pem`.

This was tested on a single MongoDB 9.0 server, and not yet on Atlas or a
replica set.

### Search engines and cloud databases

These work from Python only. Each needs its database's own client library, which
memorbit alone doesn't install. You set up the client yourself, so every way to sign
in works, and DynamoDB can do without. Errors are the client's own.

**Elasticsearch** 8.12 or newer: `pip install "memorbit[elasticsearch]"`. Install a
client with the same major version as your server, for example `"elasticsearch<9"`.

```python
from elasticsearch import Elasticsearch
from memorbit.elasticsearch import ElasticsearchStore

store = ElasticsearchStore(Elasticsearch("https://localhost:9200", api_key=key))
```

**OpenSearch** 2.9 or newer: `pip install "memorbit[opensearch]"`. For Amazon
OpenSearch Service, sign in with your AWS role:

```python
import boto3
from memorbit.opensearch import OpenSearchStore
from opensearchpy import OpenSearch, Urllib3AWSV4SignerAuth, Urllib3HttpConnection

auth = Urllib3AWSV4SignerAuth(boto3.Session().get_credentials(), "us-east-1", "es")
store = OpenSearchStore(OpenSearch(
    "https://my-domain.us-east-1.es.amazonaws.com",
    http_auth=auth,
    connection_class=Urllib3HttpConnection,
))
```

- For both, the index picks at least 200 candidates by words and 200 by meaning,
  and memorbit ranks those. Scores can differ a little from other backends.
- Every change is visible to searches right away. That costs the server some work,
  so expect fewer writes per second than from a database.
- One search returns at most 10,000 memories. Elasticsearch takes vectors of up to
  4,096 numbers.
- A memory and all its old versions are one document.
- Amazon OpenSearch *Serverless* won't work: it lacks calls that the store needs.

These were tested on single local servers, Elasticsearch 8.12 and 9.2 and OpenSearch
2.9 and 3.3, without sign-in. They were not yet tried on Elastic Cloud, Amazon
OpenSearch Service or a cluster.

**Amazon DynamoDB**: `pip install "memorbit[dynamodb]"`.

```python
from memorbit.dynamodb import DynamoDBStore

store = DynamoDBStore("memorbit")  # uses your usual AWS region and credentials
```

- The store creates the table with on-demand billing if it is missing. If your role
  may not, pass `create_table=False`. The table needs the text keys `pk` and `sk`, and
  two indexes, so the easiest way is to let the store create it once as a role that may.
- Every read is strongly consistent, so a new memory is found right away. Only
  `forget_expired` may miss memories saved in the last moments, until its next run.
- AWS bills for each read, so a search reads a small index entry for each memory in
  scope, and then only the likely matches in full. With 10,000 memories and vectors of
  1,536 numbers, that is about 1,000 read units instead of 21,000. Without vectors it
  is about 400 instead of 600. Saving a memory costs 2 write units for its entry.
- A role that may not do everything needs `GetItem`, `BatchGetItem`, `Query`, `PutItem`,
  `DeleteItem`, `ConditionCheckItem` and `DescribeTable`, on the table and its indexes.
  A table made before there were index entries also needs `Scan`, once: the store adds
  them when it opens. Stop programs with the older memorbit first.
- One version of a memory can have 400 KB, and one user 10 GB. Beyond that, saving
  raises an error.

This was tested on Amazon's local version of DynamoDB, and not yet on AWS itself.

**Azure Cosmos DB**, with the NoSQL API: `pip install "memorbit[cosmosdb]" azure-identity`.

```python
from azure.cosmos import CosmosClient
from azure.identity import DefaultAzureCredential
from memorbit.cosmosdb import CosmosDBStore

client = CosmosClient("https://my-account.documents.azure.com", DefaultAzureCredential())
store = CosmosDBStore(client, create_container=False)
```

- With an account key, leave out `create_container=False` and the store creates the
  database and container `memorbit`. Azure's Entra ID sign-in, as above, can't create
  them, so make them first, with the partition key `/partition`.
- On an account with provisioned throughput, a container costs money even when idle.
- With the default *session* consistency, a process always sees its own changes, and
  another process may see them a moment later. Updates never overwrite each other.
- Azure bills for each read, so a search reads a small index entry for each memory in
  scope, and then only the likely matches in full. A container made before there were
  entries gets them when the store opens. Stop programs with the older memorbit first.
- One version of a memory can have about 1.5 MB, and one user 20 GB.

This was tested on Microsoft's Cosmos DB emulator, which doesn't check sign-in, and
not yet on Azure itself.

**Managed Postgres and MySQL**, such as Amazon RDS and Aurora or Azure Database, speak
the same language as the originals, so use `PostgresStore` or `MySQLStore` with a user
name and password. They were not tried yet.

### Reports with Presto or Trino

Presto and Trino run reports over other databases and store nothing themselves, so
memorbit has no backend for them. Presto can't update or delete rows in Postgres at
all, and Trino can't change two tables in one step, which keeping history needs. But
both can report on the memories you keep in Postgres:

```sql
SELECT user_id, count(*) AS memories, max(created_at) AS newest
FROM memorbit.public.memorbit_records GROUP BY user_id
```

Here `memorbit` is a catalog that uses the `postgresql` connector. Such queries see
**every** user's memories, so give the catalog a read-only database user and limit who
can use it. This was tried with Presto 0.300 and Trino 484 on Postgres 16.

### When a new version changes the tables

SQLite, Postgres, MySQL and MariaDB databases remember their version in a table
called `memorbit_upgrades`. When a newer memorbit opens one, it makes the missing
changes first and keeps your memories. Processes that start together take turns.
The changes are quick, but the first search for each user afterwards indexes that
user's memories, once. For 10,000 memories this took 0.5 to 5 seconds. It happens again
when a new version splits text into words in a better way.

Redis, MongoDB, Elasticsearch and OpenSearch have no tables to change. Memories that an
older version saved there are indexed the same way.

Stop every process with the older version first. In Elasticsearch and OpenSearch,
searches would miss what it changes. In the others, searches get slow while both run,
and the older version may find less.

- Make a backup first. There is no way back to the older version: a memorbit that
  is older than the database refuses to open it.
- If your app's database user may not change tables, pass `create_table=False`,
  and open the store once without it, as a user who may, after each upgrade.
- On Supabase with the extension, run the new files in
  [supabase/migrations](https://github.com/academy51/memorbit/tree/main/supabase/migrations) instead.

### Your own database

**In Python**, subclass `CustomStore`, implement its nine methods and pass it to
`Memory`. A tenth, `unembedded`, is needed only for `embed_missing`. [examples/custom_store.py](https://github.com/academy51/memorbit/blob/main/examples/custom_store.py) is a complete one
to start from. Search works without extra code; override `search` and
`search_as_of` to use an index in your database. To check yours, add it to [tests/conftest.py](https://github.com/academy51/memorbit/blob/main/tests/conftest.py)
and every shared test will run against it.

**In Rust**, implement the `Store` trait ([core/src/store.rs](https://github.com/academy51/memorbit/blob/main/core/src/store.rs)),
which has the same methods, and add yours to
[core/tests/all_backends.rs](https://github.com/academy51/memorbit/blob/main/core/tests/all_backends.rs). Rust is faster when a
search reads many memories, because each one doesn't have to pass through Python.
<!-- --8<-- [end:storage] -->

## Use it from Rust

<!-- --8<-- [start:rust] -->
```rust
use memorbit::{Memory, Metadata, Scope, stores::SqliteStore};
use std::sync::Arc;

let memory = Memory::new(Arc::new(SqliteStore::open("memory.db")?));
let sam = Scope::user("sam");
memory.add("Allergic to peanuts", &sam, Metadata::new())?;
let found = memory.search("Any peanuts in this?", &sam, 5)?;
```

`Memory::new(store).with_local_embedder()` also [searches by meaning](https://github.com/academy51/memorbit#search-by-meaning).
It needs the feature `local-embedder`, which is on by default.
<!-- --8<-- [end:rust] -->

## Limits today

<!-- --8<-- [start:limits] -->
- Python-written stores read all of a user's memories for each search, unless they
  bring their own. The others use an index. Elasticsearch and OpenSearch use theirs, and
  these use one that memorbit makes:

    | Time for one search, one user | SQLite | Postgres | MySQL | MariaDB | Redis | MongoDB | In memory |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | 10,000 memories, by words | 1 ms | 4 ms | 5 ms | 4 ms | 1 ms | 14 ms | 3 ms |
    | 100,000 memories, by words | 13 ms | 54 ms | 34 ms | 22 ms | 10 ms | 85 ms | 68 ms |
    | 10,000 memories, by meaning | 4 ms | 18 ms | 10 ms | 7 ms | 25 ms | 42 ms | 16 ms |

    Measured on a machine with 4 cores and the database on it, with vectors of 1,536
    numbers and pgvector in Postgres. Without pgvector that took 31 ms.

- DynamoDB and Cosmos DB read a short index entry for every memory in scope, so searches
  still take longer as a user's memories grow. On local
  versions of the two, with 10,000 memories, a search by words took 0.3 s and 0.6 s, and
  one by meaning 0.5 s and 1.6 s. Not measured on AWS or Azure.
- With more than about 250 memories, a search by meaning first picks likely ones by
  a short form of their vectors (from 256 numbers up), and can miss one. In a simulation
  of this step with the local model and 33,000 short messages, it kept all of the true
  top 5 and 99.9% of the top 20. In-memory search misses none.
- The local model is small. It averages the meanings of words, so it misses what only a
  larger model would understand.
- Word search finds forms of a word ("dogs" finds "dog") in English, Russian, Greek,
  Arabic, Hindi, Armenian and Tamil. Other languages in Latin letters get the English
  rules, which cover endings such as a plural "s". The rest, such as Telugu and Hebrew,
  match exact words only. Only English has a list of common words to ignore.
- Chinese, Japanese, Korean, Thai, Lao, Khmer and Burmese are matched by single
  characters and pairs of neighbours, not by dictionary words. That finds
  [about as much](https://github.com/academy51/memorbit/blob/main/docs/quality.md#other-languages),
  but takes more index space, and now and then a pair matches across two words.
- The balance between word and meaning scores is a starting guess, not tuned. See
  [how well search does](https://github.com/academy51/memorbit/blob/main/docs/quality.md)
  on a public benchmark.
- `learn` depends on your model. It was measured with two small ones, on 44 short made-up
  chats, and neither found everything. Its check for secrets knows English words and common key formats.
- A search as of a past date can't find what was forgotten, has expired, or was removed by
  `merge_duplicates` since. With 10,000 memories, 100 of them changed since, it took about
  as long as a search of the present, and up to four times as long in SQLite (17 ms). If
  many have changed, it takes longer, because their old texts are not indexed. Python-written
  stores read everything.
- An access check answers for a whole space. It doesn't get the single memory, so a rule
  such as "only who wrote it may delete it" can't be made yet. `memorbit-mcp` and
  `memorbit-server` use a user's own memories only.
- `AsyncMemory` runs the blocking calls on threads. Rust has only blocking calls.
<!-- --8<-- [end:limits] -->

## Tests

<!-- --8<-- [start:tests] -->
```sh
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest 'psycopg[binary]' 'pymysql[rsa]' redis pymongo casbin
pip install elasticsearch opensearch-py boto3 azure-cosmos
pip install langchain langgraph 'a2a-sdk[http-server]' mcp  # for the agent tests
pip install strands-agents google-adk llama-index-core agent-framework-core crewai  # Python 3.11 to 3.13
pip install openai-agents pydantic-ai-slim fastapi httpx  # for the examples
maturin develop && pytest   # every backend, from Python
cargo test -p memorbit     # every backend, from Rust
npm install && npm test    # the Node.js package; pytest then also runs it on every server
```

Tests for a database server do not run unless you point them at one. They create
and drop their own schema or database, so the user must be allowed to do that:

```sh
export MEMORBIT_TEST_POSTGRES=postgresql://user:password@localhost/dbname
export MEMORBIT_TEST_MYSQL=mysql://user:password@127.0.0.1:3306/mysql
export MEMORBIT_TEST_MARIADB=mysql://user:password@127.0.0.1:3307/mysql
export MEMORBIT_TEST_REDIS=redis://127.0.0.1:6379/0
export MEMORBIT_TEST_MONGODB=mongodb://127.0.0.1:27017/test
export MEMORBIT_TEST_ELASTICSEARCH=http://127.0.0.1:9200
export MEMORBIT_TEST_OPENSEARCH=http://127.0.0.1:9201
export MEMORBIT_TEST_DYNAMODB=http://127.0.0.1:8000
export MEMORBIT_TEST_COSMOSDB=http://127.0.0.1:8081
```

The access policies in `examples/access` are tested on real servers too, if there are any:

```sh
docker run -d -p 8180:8080 openfga/openfga run
docker run -d -p 8181:8181 openpolicyagent/opa run --server --addr 0.0.0.0:8181
docker run -d -p 3592:3592 -v "$PWD/examples/access/cerbos:/policies" ghcr.io/cerbos/cerbos
export MEMORBIT_TEST_OPENFGA=http://127.0.0.1:8180
export MEMORBIT_TEST_OPA=http://127.0.0.1:8181
export MEMORBIT_TEST_CERBOS=http://127.0.0.1:3592
```

With `MEMORBIT_TEST_LOCAL_MODEL=1` the tests also download and use the local embedding
model, 57 MB.
<!-- --8<-- [end:tests] -->

## Releasing

<!-- --8<-- [start:releasing] -->
1. Change the version in `Cargo.toml` and `package.json`, run `cargo check` to update `Cargo.lock`,
   and merge that to main.
2. If the dependencies changed, install
   [cargo-about](https://github.com/EmbarkStudios/cargo-about) and update their
   licence texts:
   `cargo about generate --locked --fail -m python/Cargo.toml --features vendored-openssl -c about.toml about.hbs -o THIRD_PARTY_LICENSES.txt`.
   The release workflow fails if this file is out of date.
3. Publish a GitHub release with a new tag, such as `v0.0.2` for version 0.0.2.
4. `release.yml` builds and tests the packages, then uploads them to PyPI. A
   version on PyPI can never be replaced, only followed by a new one.
<!-- --8<-- [end:releasing] -->

## Licence

[MIT](https://github.com/academy51/memorbit/blob/main/LICENSE). Free to use, change and share.
