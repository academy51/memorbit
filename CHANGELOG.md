# Changelog

Changes that users will notice, newest first. Versions follow
[Semantic Versioning](https://semver.org). Before 1.0, any release may change the API.

## Unreleased

Nothing yet.

## 0.0.4 (2026-12-28)

- The ready-made Linux packages work with glibc 2.17 or newer, so they install on older
  systems such as Amazon Linux 2 and CentOS 7. They needed glibc 2.28 before.

## 0.0.3 (2026-12-28)

- Memories that several users share: pass `space`, such as the name of a team. Whether the
  user may is up to your own access system.
- `Memory(access=...)` asks a function of yours before every call, and refuses with
  `AccessDenied` unless it says yes. `memorbit.access` asks OpenFGA, Cerbos, Casbin or Open
  Policy Agent. In JavaScript, `access` takes your own function.
- `SharedMemoryTools` gives an agent the memories of a space. The connections to LangChain,
  LangGraph, Strands, LlamaIndex, Microsoft Agent Framework, Google ADK, CrewAI and A2A take
  a `space` too. For CrewAI, pass `access` to `MemorbitStorage` as well.
- User ids can't start with `memorbit:space:` any more.
- In Rust, `Scope` has a new field, `space`.

## 0.0.2 (2026-12-28)

- A Node.js package with TypeScript types, on the same core and the same databases. It is
  not on npm yet, so install it from the code.
- Searches in DynamoDB and Cosmos DB read small index entries and the likely matches,
  not all of a user's memories. Tables that hold memories already are indexed when opened.
- Searches by words find other forms of a word, such as "dog" for "dogs", and work in
  Chinese, Japanese, Korean and Thai. Memories you already have are indexed again at each
  user's next search. Stop processes with an older version before you upgrade.
- `memorbit-server`, a memory connector to host for claude.ai, ChatGPT and other apps on
  the web. People sign in with Google or another OpenID Connect provider, and each
  reaches only their own memories.
- `search` takes `as_of`, a past time, and finds what was known then. In Rust it is
  `search_as_of`, in JavaScript the option `asOf`. It works with the memories you already
  have. Forgotten memories stay gone.
- Docs: how memorbit is built, how it compares with other libraries, an example for each
  agent framework, and examples for common jobs.
- Search by meaning without a model of your own: `embedder="local"`, or `--embedder local`
  for `memorbit-mcp`. It uses a small free model on your computer, downloaded once, 57 MB.
- `embed_missing` adds embeddings to memories that were saved without them.
- Searches by meaning over many memories miss fewer of the best matches.
- In Rust, stores of your own need the new `only_embedding` of `Changes` in `update`.
- Expired memories are deleted automatically, about once an hour while your app uses
  memorbit. `keep_expired` keeps them longer, or until you call `forget_expired`.
- `learn` finds more facts, above all how people want to be answered and what they say in
  passing. It gets ends such as "until Friday" right more often, and a model answer
  with a bracket wrong no longer loses its facts.
- A benchmark for `learn` that you can run with your own model.
- The memory tools for agents accept ids in brackets, as models often write them, and
  show similar older memories after a save, so that the model can remove outdated ones.
- With Strands, the model sees the ids of memories, so it can correct and forget them.

## 0.0.1 (2026-12-28)

The first release:

- Memories per user and per agent: add, search, update, list and forget.
- History: an update keeps the old text, with the dates it was current.
- Search by words, and by meaning with your own embedding function.
- A check that stops a store from mixing two embedding models.
- Original messages kept next to a memory, off by default.
- Storage in memory, SQLite, Postgres, MySQL or MariaDB, Redis or MongoDB, or in a
  database you connect in Python.
- Storage in Elasticsearch and OpenSearch, which pick matches with their own index.
- Storage in Amazon DynamoDB.
- Storage in Azure Cosmos DB.
- Learning from conversations with any language model: `learn` checks each fact against
  the user's own words before saving it, and `merge_duplicates` cleans up repeats.
- Memories that expire: give one an `expires_at`, and it is no longer found after that.
  `forget_expired` deletes what has expired.
- `AsyncMemory`, with the same methods for async code.
- Connections to LangChain, LangGraph, A2A, Strands, Google ADK, LlamaIndex, Microsoft
  Agent Framework and CrewAI, and plain tools for others.
- `memorbit-mcp`, a memory for Claude Code, Cursor and other coding agents.
- Databases made by an older version upgrade themselves when opened.
- Searches in SQLite, Postgres, MySQL, MariaDB, Redis and MongoDB use an index instead
  of reading all of a user's memories.
- A Supabase extension that lets signed-in users read, search and delete their own
  memories.
- A repeatable search quality benchmark, with published results.
