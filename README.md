# memorbit

Long-term memory for AI agents and chat agents. A Rust core with Python
bindings. Start in memory, then move to SQLite, Postgres, MySQL, Redis or MongoDB
by changing one line.

> Early version. The API and the database tables may change between releases, and
> there is no automatic upgrade yet, so do not keep your only copy of important
> data in it.

## Install

With Python 3.10 or newer:

```sh
pip install memorbit
```

There are ready-made packages for Linux (x86-64 and ARM, glibc 2.28 or newer),
macOS (Intel and Apple silicon) and Windows (x86-64). Anywhere else, pip builds
it from source, which needs [Rust](https://rustup.rs), a C compiler and, on
Linux, `pkg-config` and the OpenSSL headers
(`apt install build-essential pkg-config libssl-dev`). To build your own copy of
the code, run `pip install .` in its folder.

It is not on crates.io yet.

## Use it from Python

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

### Who sees what

| Call with | Finds and can change |
| --- | --- |
| `user_id` | memories shared by all of that user's agents |
| `user_id` and `agent_id` | that agent's own memories, plus the shared ones |

One user's memories are never returned for another user. A memory outside the
scope behaves as if it does not exist. The ids are trusted as given, so take
`user_id` from your login session, not from the model or the request body.

To delete in bulk, use `forget_agent(user_id=..., agent_id=...)` for one agent's
own memories, or `forget_user(user_id=...)` for everything about a user. Both
delete the history too. Database backups are yours to manage.

## A chat agent that remembers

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

## Search by meaning

By default search matches words, so "dinner" does not find "loves sushi". Pass
any function that turns text into a vector to match by meaning as well:

```python
memory = Memory(store, embedder=lambda text: my_model.embed(text))
```

Vectors from different models cannot be compared, so a store holds those of one
model. Name yours with `embedding_model="..."`, and memorbit raises an error if a
different one is used later. Without a name it can only check the vector size. To
change models, start a new store and add the memories again.

## Keep the original message

A memory is usually a short fact taken from a longer message. To be able to check
it later, pass the message as `source`:

```python
memory = Memory(store, keep_sources=True)
memory.add("Allergic to peanuts", user_id="sam", source="Careful, peanuts nearly killed me!")
```

This is off by default, because messages can hold more personal data than facts
do. While it is off, `source` is dropped and never reaches the database. Old
versions keep their own message, and forgetting a memory deletes it.

## Storage

| Backend | Create it with | Good for |
| --- | --- | --- |
| In memory | `InMemoryStore()` | tests and short-lived agents |
| SQLite | `SQLiteStore("memory.db")` | local apps on one machine |
| Postgres | `PostgresStore("postgresql://...")` | servers and several processes |
| MySQL, MariaDB | `MySQLStore("mysql://user:password@host:3306/database")` | servers and several processes |
| Redis, Valkey | `RedisStore("redis://:password@host:6379/0")` | servers that already run Redis |
| MongoDB | `MongoDBStore("mongodb://user:password@host:27017/database")` | servers and several processes |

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

This was tested on Postgres 16 set up like Supabase, and not yet on a real
Supabase project or through a pooler.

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

Use a `rediss://` URL to encrypt the connection and check the server, and
`ssl_root_cert` to trust your own certificate authority. Give each store on one
server its own `key_prefix`. On a cluster, each store stays on one node. This was
tested on Redis 7.0 and Valkey 7.2, and not yet on a hosted service.

**MongoDB** needs no replica set.

- The URL must name a database. For Atlas, add the name to the `mongodb+srv://`
  URL it gives you.
- A memory and all its old versions are one document, which MongoDB limits to
  16 MB. An update that would pass the limit raises an error and changes nothing.
- Encryption is set in the URL, for example `?tls=true&tlsCAFile=ca.pem`.

This was tested on a single MongoDB 9.0 server, and not yet on Atlas or a
replica set.

### Your own database

**In Python**, subclass `CustomStore`, implement its eight methods and pass it to
`Memory`. [examples/custom_store.py](https://github.com/academy51/memorbit/blob/main/examples/custom_store.py) is a complete one
to start from. Search works without extra code; override `search` to use an index
in your database. To check yours, add it to [tests/conftest.py](https://github.com/academy51/memorbit/blob/main/tests/conftest.py)
and every shared test will run against it.

**In Rust**, implement the `Store` trait ([core/src/store.rs](https://github.com/academy51/memorbit/blob/main/core/src/store.rs)),
which has the same methods, and add yours to
[core/tests/all_backends.rs](https://github.com/academy51/memorbit/blob/main/core/tests/all_backends.rs). Rust is faster when a
search reads many memories, because each one doesn't have to pass through Python.

## Use it from Rust

```rust
use memorbit::{Memory, Metadata, Scope, stores::SqliteStore};
use std::sync::Arc;

let memory = Memory::new(Arc::new(SqliteStore::open("memory.db")?));
let sam = Scope::user("sam");
memory.add("Allergic to peanuts", &sam, Metadata::new())?;
let found = memory.search("Any peanuts in this?", &sam, 5)?;
```

## Limits today

- Search reads all memories in scope and ranks them. On a small cloud machine,
  1,000 memories took 2 to 8 ms, or 9 to 29 ms with 1,536-number vectors, and
  10,000 memories took 27 to 50 ms without vectors.
  Native indexes (SQLite FTS5, pgvector) are the next step for larger sets.
- Word search has no stemming ("dogs" does not match "dog"), ignores common
  English words, and does not split Chinese, Japanese or Thai into words.
- The balance between word and meaning scores is a starting guess, not tuned.
- Memories are saved as given. Nothing extracts facts, merges duplicates or
  expires old memories. You decide when a new fact replaces an old one, by
  calling `update`.
- You can read one memory's history, but not search as of a past date.
- There are no database migrations yet.
- Calls are synchronous. Python threads can run at the same time as a call.

## Tests

```sh
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest 'psycopg[binary]' 'pymysql[rsa]' redis pymongo
maturin develop && pytest   # every backend, from Python
cargo test -p memorbit     # every backend, from Rust
```

Tests for a database server do not run unless you point them at one. They create
and drop their own schema or database, so the user must be allowed to do that:

```sh
export MEMORBIT_TEST_POSTGRES=postgresql://user:password@localhost/dbname
export MEMORBIT_TEST_MYSQL=mysql://user:password@127.0.0.1:3306/mysql
export MEMORBIT_TEST_MARIADB=mysql://user:password@127.0.0.1:3307/mysql
export MEMORBIT_TEST_REDIS=redis://127.0.0.1:6379/0
export MEMORBIT_TEST_MONGODB=mongodb://127.0.0.1:27017/test
```

## Releasing

1. Change the version in `Cargo.toml`, run `cargo check` to update `Cargo.lock`,
   and merge that to main.
2. If the dependencies changed, install
   [cargo-about](https://github.com/EmbarkStudios/cargo-about) and update their
   licence texts:
   `cargo about generate --locked --fail -m python/Cargo.toml --features vendored-openssl -c about.toml about.hbs -o THIRD_PARTY_LICENSES.txt`.
   The release workflow fails if this file is out of date.
3. Publish a GitHub release with a new tag, such as `v0.0.2` for version 0.0.2.
4. `release.yml` builds and tests the packages, then uploads them to PyPI. A
   version on PyPI can never be replaced, only followed by a new one.

## Licence

[MIT](https://github.com/academy51/memorbit/blob/main/LICENSE). Free to use, change and share.
