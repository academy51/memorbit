# How memorbit is built

memorbit is a library that runs inside your app. It needs no server of its own, no
background job and no network call except to the database, embedding model, language
model and access system that you pass in.

```text
 your app or agent
        │
        ├── Python: Memory, AsyncMemory     ├── framework connections
        ├── Node.js: Memory                 ├── plain tools, MCP server
        └── Rust: Memory                    │
        │                                   │
        └──────────────┬────────────────────┘
                       ▼
        Rust core
        ├── rules      who sees what, history, expiry, one embedding model per store
        ├── search     words (BM25) and meaning (vectors), combined
        └── learning   checks what a language model proposes before saving it
                       │
                       ▼
        Store: ten small operations that every database implements
        ├── in Rust      memory, SQLite, Postgres, MySQL, Redis, MongoDB
        └── in Python    Elasticsearch, OpenSearch, DynamoDB, Cosmos DB, your own
```

The rules live in one place, so every language and database gets the same ones.

## One memory

A memory is a **record**: a text, whose it is (`user_id`, and `agent_id` if it belongs to
one agent), your metadata, dates, and a vector if you use an embedder. The id stays the
same for as long as the memory exists. Changing the text adds a **version**.

Current records and replaced versions are kept apart, in two tables in the SQL databases.
Searches touch only the first, so a long history doesn't slow them down.

## What happens when you add

1. Empty ids and texts are refused.
2. Your embedder turns the text into a vector, if you have one. The store remembers which
   model its vectors come from and refuses another, because mixing them gives nonsense
   without any error.
3. The store saves the record with its search entries. If a crash cuts that short, the
   memory is still marked as not indexed, and the next search finishes the work.

`update` does the same, and moves the old text to the history in the
same step. Two updates at once both end up in the history.

## What happens when you search

1. The store looks only at one user's memories. That limit is part of the database query,
   not a filter on its results, so another user's memory is never even read into your app.
2. **Words.** Each word is saved as a number made from the user and the word. Looking it up
   finds that user's memories with that word, and other users' memories cost nothing.
3. **Meaning.** Next to each vector, the store saves a *sketch*: one bit for each number,
   which says whether it is above zero. A sketch is 32 times smaller than the vector.
   Comparing the query's vector with the sketches picks a few hundred likely memories, and only those are compared
   exactly.
4. Both scores are combined into one, as [Search](search.md) describes.

**Why sketches, and not the usual vector index?** Indexes such as HNSW cover all users
together. They look for near vectors first and filter by user afterwards, so a user with few
memories among many others can get too few results, or none. A sketch scan is limited to the
user from the start. The price: it looks at every sketch of that user, so its time grows with
the memories *per user*. It doesn't grow with the number of users.

DynamoDB and Cosmos DB keep the same entries in packed form. Elasticsearch and OpenSearch use
their own index to pick candidates, and memorbit ranks those.

## What happens when you learn

A language model reads the conversation and proposes facts, each with a quote. Then code, not
the model, decides:

- Is the quote really in a message by the user? If not, the fact is dropped.
- Does it look like a password, key or card number? Dropped.
- Is it already known, or does it make a memory out of date? The model compares, and an
  outdated memory gets a new version. `learn` never deletes.

Two repairs keep facts from getting lost. If the model finds nothing at all, it is asked to look
again, because models sometimes overlook a whole conversation. If its answer has a bracket too
many or too few, the facts in it are still read. An answer that was cut off is an error.

What was dropped, and why, comes back to you in `skipped`.

## How users are kept apart

- Every call needs a `user_id`, also those that name a memory by its id. There is no call that
  reads across users. Only deleting what has expired touches several, and it returns
  no more than a number.
- A memory that belongs to someone else behaves exactly like one that doesn't exist.
- The same tests for this run on every database.
- The framework connections take the user from your code. The model never sees or picks it.

A shared space is kept apart in the same way: in the database it is one more owner, with a
name that no user can have. Before a call reaches the store, the core asks your
[access check](access.md) whether the user may do that. All three languages go through that
one place, `core/src/access.rs`.

memorbit trusts the `user_id` you give it. [Security](security.md) says what stays your job.

## One test suite for every database

`tests/test_all_backends.py` and `core/tests/all_backends.rs` run the same tests against each
store: scope, history, expiry, ranking, odd characters, many threads at once. A new database
is one more line in each list. It counts as done when all of them pass.

## Choices and what they cost

| Choice | What it gives | What it costs |
| --- | --- | --- |
| A library first, with a server only if you want one | nothing to run or secure | each process needs access to the database |
| Rust core | one implementation for three languages, fast ranking | building from source needs Rust |
| You pass the models in as functions | any provider or a local model, and no required packages | you write one small function |
| Exact user scope before ranking | no missing results for small users | time grows with memories per user |
| Text is saved as given | nothing is lost or reworded | you decide what to save, or call `learn` |
| Old versions are kept | you can see what was true before | more storage, until you forget the memory |

## Where to read the code

| File | What it holds |
| --- | --- |
| [`core/src/store.rs`](https://github.com/academy51/memorbit/blob/main/core/src/store.rs) | records, scopes and the `Store` interface |
| [`core/src/memory.rs`](https://github.com/academy51/memorbit/blob/main/core/src/memory.rs) | the rules around it |
| [`core/src/ranking.rs`](https://github.com/academy51/memorbit/blob/main/core/src/ranking.rs) | scoring |
| [`core/src/stores/index.rs`](https://github.com/academy51/memorbit/blob/main/core/src/stores/index.rs) | word keys and sketches |
| [`core/src/learn.rs`](https://github.com/academy51/memorbit/blob/main/core/src/learn.rs) | prompts and checks for learning |
| [`python/memorbit/_custom.py`](https://github.com/academy51/memorbit/blob/main/python/memorbit/_custom.py) | the interface for your own store in Python |
