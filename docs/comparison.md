# Compared with other libraries

memorbit is new and small. The others here have been used by far more people. This page
says what memorbit does differently, where it did better in a test you can repeat, and
where another library is the better choice.

Checked on 28 December 2026, in the source code and the documentation of the versions named
below. If something is wrong or out of date, please
[open an issue](https://github.com/academy51/memorbit/issues).

## Which one to pick

**memorbit fits when** you want memory inside your own app, in a database you already have,
with strict separation of users and without a language model for every save.

**Another one fits better when you need:**

| You need | Look at |
| --- | --- |
| Relations between people, places and things, or when a fact was true and not only when it was saved | [Graphiti](https://github.com/getzep/graphiti) |
| A model that reorders the results, for the best ranking | [Hindsight](https://github.com/vectorize-io/hindsight), [Mem0](https://github.com/mem0ai/mem0) |
| A hosted service, a dashboard, or a vector database such as Pinecone or Qdrant | [Mem0](https://github.com/mem0ai/mem0) |
| Knowledge from documents, as a graph | [Cognee](https://github.com/topoteretes/cognee) |
| Only LangGraph, with nothing to add | [its own store](https://docs.langchain.com/oss/python/langgraph/persistence) |
| A project with a long record in production | any of these before memorbit |

## What each one does

| | memorbit | Mem0 2.2.1 | Graphiti 1.0.1 | LangGraph store 1.3.6 | Cognee 1.6.19 | Hindsight 1.4.1 |
| --- | --- | --- | --- | --- | --- | --- |
| Runs as | library, or MCP server | library | library | library | library or server | server |
| Hosted service by its makers | no | yes | yes, Zep | yes | yes | yes |
| Without a language model | everything but `learn` | [stores raw text][m-infer] | [needs one][g-llm] | everything | [with a small local model][c-local] | [stores raw text][h-llm] |
| Search | words, meaning, [a past time](https://github.com/academy51/memorbit#search-the-past) | words, meaning | words, meaning, graph, [a past time][g-old] | meaning | words, meaning, graph | words, meaning, graph, dates |
| When a fact changes | new version, old one kept as history | [new fact beside the old one][m-add] | [old fact gets an end date][g-old] | value is overwritten | not checked | [new version, old one kept as history][h-obs] |
| Calls by memory id also check the user | yes | [no][m-id] | [yours to build][g-you] | yes | not checked | [yes, one bank per user][h-bank] |
| Sends usage data unless you turn it off | no | [yes][m-tel] | [yes][g-tel] | none found | [yes][c-tel] | none found |
| Databases | 10, or your own | [25 vector stores][m-db] | [4 graph databases][g-db] | Postgres, Redis, MongoDB | several graph and vector stores | [Postgres, Oracle][h-db] |
| Size installed | 28 MB, 1 package | 133 MB, 33 | 94 MB, 28 | 57 MB, 38 | 1.4 GB, 169 | 1.1 GB, 200, or 7 GB with local models |

- **Calls by id** matter when an id reaches your app from outside, such as in a web address or
  from a model. In Mem0's library, `get`, `update`, `delete` and `history` take only the id,
  so your app has to check whose memory it is.
- **Size** is a plain `pip install` in an empty Python 3.13 environment on Linux, without a
  database driver or model. memorbit was built from source, the others came from PyPI.
- "None found" means that we saw none in the code, not that it is certain.
- [LangMem](https://github.com/langchain-ai/langmem) adds fact extraction on top of LangGraph's
  store. Its last release was in October 2025.
- [MemPalace](https://github.com/MemPalace/mempalace) also stores text as it is and needs no
  language model. It publishes a high score on the same benchmark as below. We did not run it,
  and its measure is different, so its number doesn't belong in our table.

## The same search test for three libraries

We gave three libraries the same 470 questions, the same messages and the same vectors, on
28 December 2026, with memorbit as it was on `main` that day, newer than 0.0.1. No language
model was involved. This is the retrieval test from
[Search quality](quality.md).

| Out of 470 questions | memorbit | Mem0 2.2.1, raw text | LangGraph 1.3.6, in memory |
| --- | --- | --- | --- |
| **Chats:** at least one with the answer in the top 5 | 98.7% | 98.3% | 97.9% |
| **Chats:** all of those needed in the top 5 | 91.1% | 90.8% | 87.2% |
| **Chats:** all of those needed in the top 10 | 96.4% | 95.3% | 93.8% |
| **Messages:** at least one with the answer in the top 5 | 85.7% | 79.8% | 74.9% |
| **Messages:** all of those needed in the top 5 | 57.9% | 48.1% | 41.1% |
| **Messages:** all of those needed in the top 10 | 77.2% | 71.3% | 60.2% |

- **Finding the right chat: memorbit and Mem0 are equal.** The differences are smaller than
  chance could explain. LangGraph is close behind.
- **Finding the right message: memorbit was ahead**, by about 10 points over Mem0 and 17 over
  LangGraph for all the messages needed in the top 5.

One user with 5,000 messages, on a machine with 4 cores, without the time for the embedding
model:

| Middle value | memorbit, SQLite | Mem0, Qdrant in a local folder | LangGraph, in memory |
| --- | --- | --- | --- |
| Search | 3 ms | 103 ms | 58 ms |
| Save, on average | 1.2 ms | 9.9 ms | under 0.1 ms, but nothing is written to disk |

These are the ways to run each one inside your app, without a server. Qdrant's local folder is
meant for small projects, and Mem0 with a Qdrant server would search faster. In a real app the
embedding model usually takes longer than any of these.

**How each was set up:** memorbit with its defaults and SQLite. Mem0 with `infer=False`, its word
search and word stems turned on, and no minimum score. LangGraph's `InMemoryStore` with a vector
index. Each question got a new, empty library. All used all-MiniLM-L6-v2 and returned 50 results.

## What this doesn't show

- **Mem0 is built to extract facts with a language model**, and here it stored raw messages.
  Its boost for names needs those facts, so it had no effect. With a model, and with a
  reranker, results would differ.
- **Mem0 publishes much higher answer scores** for its hosted service. Those count correct
  answers, not found messages, so they can't be compared with this table.
- **LangGraph's in-memory store** searches by meaning only. The Postgres one was not run.
- **Nobody but us has checked this**, and we wrote one of the three. The
  [script](https://github.com/academy51/memorbit/blob/main/benchmarks/compare.py) is there to
  repeat it. If your library is set up badly in it, tell us and we will run it again.
- **Graphiti, Cognee and Hindsight were not run.** They build facts or a graph from the text,
  most often with a language model, and the result depends on that model.

[m-infer]: https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/docs/core-concepts/memory-operations/add.mdx?plain=1#L184
[m-add]: https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/docs/core-concepts/memory-evaluation.mdx?plain=1#L42
[m-id]: https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L1222
[m-tel]: https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/telemetry.py#L14
[m-db]: https://github.com/mem0ai/mem0/tree/01e71093f862b7a76d83384433f7be3a955da06e/mem0/vector_stores
[g-llm]: https://github.com/getzep/graphiti/blob/226a2b6433ee7298da68b90695259d43e8473e6e/README.md?plain=1#L167
[g-old]: https://github.com/getzep/graphiti/blob/226a2b6433ee7298da68b90695259d43e8473e6e/README.md?plain=1#L126
[g-you]: https://github.com/getzep/graphiti/blob/226a2b6433ee7298da68b90695259d43e8473e6e/README.md?plain=1#L82
[g-tel]: https://github.com/getzep/graphiti/blob/226a2b6433ee7298da68b90695259d43e8473e6e/README.md?plain=1#L981
[g-db]: https://github.com/getzep/graphiti/blob/226a2b6433ee7298da68b90695259d43e8473e6e/README.md?plain=1#L165
[c-local]: https://github.com/topoteretes/cognee/blob/8cbd05c2780a4855a10419054de1f81e15f8f3a1/README.md?plain=1#L145
[c-tel]: https://github.com/topoteretes/cognee/blob/8cbd05c2780a4855a10419054de1f81e15f8f3a1/cognee/shared/utils.py#L575
[h-llm]: https://github.com/vectorize-io/hindsight/blob/fc7ea87f381ddba852e4038da6d8fb1539415ec7/hindsight-docs/docs/developer/configuration.mdx?plain=1#L2003
[h-obs]: https://github.com/vectorize-io/hindsight/blob/fc7ea87f381ddba852e4038da6d8fb1539415ec7/hindsight-docs/docs/developer/observations.mdx?plain=1#L39
[h-bank]: https://github.com/vectorize-io/hindsight/blob/fc7ea87f381ddba852e4038da6d8fb1539415ec7/README.md?plain=1#L385
[h-db]: https://github.com/vectorize-io/hindsight/blob/fc7ea87f381ddba852e4038da6d8fb1539415ec7/hindsight-docs/docs/developer/storage.md
