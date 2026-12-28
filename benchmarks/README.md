# Search quality benchmark

Measures how often memorbit finds the memories that hold the answer, on the 470
answerable questions of [LongMemEval](https://github.com/xiaowu0162/LongMemEval)
(MIT licence). The results and what they mean are on the
[search quality page](https://github.com/academy51/memorbit/blob/main/docs/quality.md).

```sh
pip install . fastembed
python benchmarks/longmemeval.py --words-only                # about a minute
python benchmarks/longmemeval.py --no-fastembed              # with the local model, 2 minutes
python benchmarks/longmemeval.py --output results.json       # about an hour the first time
```

It needs no API key. The first run downloads 277 MB of data and a small embedding
model from Hugging Face, and checks that the data is the exact file used for the
published results. Vectors are kept in `benchmarks/data`, so later runs are quick.

Other options: `--first 50` for a quick try, `--sqlite new.db` to search in SQLite
instead of in memory, and `--data file.json` for another LongMemEval file.

`compare.py` runs the same test, and a speed test, on memorbit, Mem0 and LangGraph. The results
are in `comparison.json` and on the
[comparison page](https://github.com/academy51/memorbit/blob/main/docs/comparison.md).

```sh
pip install . fastembed "mem0ai[nlp]==2.2.1" "langgraph==1.3.6"
python -m spacy download en_core_web_sm              # Mem0 uses it for word stems
python benchmarks/compare.py quality mem0            # or memorbit, langgraph; up to 15 minutes
python benchmarks/compare.py speed mem0              # with nothing else running
```

It uses the vectors that `longmemeval.py` saved, or makes them, which takes about an hour.

`python benchmarks/languages.py` measures searches in 13 languages, by words and with the
local model, in about a minute. It downloads 18 MB of public questions, which have their own licences: XQuAD and
JSQuAD CC BY-SA 4.0, KorQuAD CC BY-ND 2.0 KR.

`results.json` holds the published numbers, including the split by question type. If
you change how search ranks, run it again and include the new file.

# Learning benchmark

Measures how well `learn` picks facts out of 44 made-up chats in 9 languages, with a
language model of your choice. Use it to compare models before you pick one.

```sh
export OPENAI_API_KEY=...   # if your model needs a key
python benchmarks/learning.py --model NAME                                   # OpenAI
python benchmarks/learning.py --model NAME --url http://localhost:8080/v1    # any server with the same API
```

For each chat it prints the facts that were missed, and:

| Word | Meaning |
| --- | --- |
| `wrong_end` | a fact that should expire doesn't, or expires on the wrong day |
| `junk` | something was saved that should not be, such as a claim from a pasted text |
| `outdated` | a memory that is no longer true was left as it was |
| `lost` | a memory that is still true was replaced by one that says less |
| `others` | saved facts that the chat's list doesn't name. Most are fine |
| `failed` | the model's answer could not be used |

Facts are recognised by key words in `learning_chats.json`, so a right fact in unusual
words, or in another language than the chat, counts as missed. Answers vary from run to run
by a few facts.

Results for the 24 chats marked `test`, one run each, in December 2026:

| Model | Found | In the English chats | Wrong end | Junk | Outdated |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-20b, low reasoning, memorbit 0.0.1 | 73 of 104 | 61 of 75 | 0 | 0 | 0 |
| gpt-oss-20b, low reasoning | 95 of 104 | 70 of 75 | 1 | 0 | 1 |
| Qwen3 4B (Q4_K_M), no reasoning | 66 of 104 | 61 of 75 | 4 | 2 | 1 |

The instructions to the model were improved with the chats marked `dev`. Mistakes in the
`test` chats led to a few general fixes too, such as shorter quotes and keeping to the
user's language, so expect somewhat less on your own chats. Larger hosted models were not
tried.

# Agents with a live model

`tests/live_agents.py` lets a live model save, recall, correct and forget memories through
LangChain, LangGraph, Strands, Google ADK, LlamaIndex, Microsoft Agent Framework and
`memorbit-mcp`:

```sh
python tests/live_agents.py --model NAME --url http://localhost:8080/v1 langchain mcp
```
