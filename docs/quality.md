# Search quality

How often does a search find the memories that hold the answer? This was measured on
28 December 2026 with [LongMemEval](https://github.com/xiaowu0162/LongMemEval), a
public benchmark of long chat histories under the MIT licence.

| Out of 470 questions | Words only | Words and meaning |
| --- | --- | --- |
| **Chats:** at least one with the answer in the top 5 | 95.1% | **98.1%** |
| **Chats:** all of those needed in the top 5 | 82.1% | **89.6%** |
| **Chats:** all of those needed in the top 10 | 89.1% | **96.4%** |
| **Messages:** at least one with the answer in the top 5 | 79.1% | **84.5%** |
| **Messages:** all of those needed in the top 5 | 54.9% | **56.4%** |
| **Messages:** all of those needed in the top 10 | 68.9% | **75.5%** |

Many questions need facts from several chats, which is why finding *all* of them is
harder. By chance alone, these percentages can be off by up to about 5 points, so
the 1.5 point gain in the fifth row means little.

**What to take from it:** pass an embedder if you can, and give your model about 10
memories instead of the usual 5 when a question may need several.

## By kind of question

All the chats needed, in the top 5:

| Kind | Questions | Words only | Words and meaning |
| --- | --- | --- | --- |
| Something the user said | 64 | 100% | 100% |
| Something the assistant said | 56 | 100% | 100% |
| A fact that changed later | 72 | 98.6% | 100% |
| A preference that is only implied | 30 | 66.7% | 96.7% |
| Dates and order of events | 127 | 77.2% | 83.5% |
| Facts spread over several chats | 121 | 63.6% | 77.7% |

## What these numbers don't say

- **They are not answer scores.** No language model answered anything. Don't compare
  them with the accuracy that other memory products publish for LongMemEval.
- For a changed fact, finding the chats says nothing about whether a model would pick
  the newer fact.
- Each message was saved as it was, about 490 per user. `learn`, `merge_duplicates`
  and `update` were not used, and larger histories are harder.
- The chats are in English, and many were written by language models.
- The 30 questions that have no answer in the history were left out, so this doesn't
  show how memorbit behaves when there is nothing to find.

## How it was measured

- **Data:** the cleaned "S" version of September 2025. The script pins the exact file.
- **Each question:** the user's whole history goes into memorbit, one memory per
  message, and the question is the search. A chat ranks where its best message does.
- **Embedding model:** all-MiniLM-L6-v2, small and free, run on a normal processor. It
  reads only the first 256 tokens of a message, so a larger model may do better.
- **Settings:** memorbit's defaults. The 70% meaning and 30% words balance was chosen
  before this test and not adjusted to it.
- **Storage:** in memory. SQLite gave exactly the same numbers. Other databases
  were not measured.

Run it yourself with the
[benchmark script](https://github.com/academy51/memorbit/blob/main/benchmarks/README.md).
It needs no API key. The
[full results](https://github.com/academy51/memorbit/blob/main/benchmarks/results.json)
include more measures.
