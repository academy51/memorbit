# Search quality

How often does a search find the memories that hold the answer? This was measured on
28 December 2026 with [LongMemEval](https://github.com/xiaowu0162/LongMemEval), a
public benchmark of long chat histories under the MIT licence.

| Out of 470 questions | Words only | With `embedder="local"` | With all-MiniLM-L6-v2 |
| --- | --- | --- | --- |
| **Chats:** at least one with the answer in the top 5 | 96.4% | 98.3% | 98.7% |
| **Chats:** all of those needed in the top 5 | 84.9% | 90.2% | 91.1% |
| **Chats:** all of those needed in the top 10 | 90.6% | 95.7% | 96.4% |
| **Messages:** at least one with the answer in the top 5 | 82.3% | 86.6% | 85.7% |
| **Messages:** all of those needed in the top 5 | 58.1% | 63.8% | 57.9% |
| **Messages:** all of those needed in the top 10 | 71.3% | 77.5% | 77.2% |

Many questions need facts from several chats, which is why finding *all* of them is
harder. By chance alone, these percentages can be off by up to about 5 points.

Version 0.0.1 did 1 to 3 points worse in most rows, because it could not match forms of a word.

**What to take from it:** turn on `embedder="local"` or pass a model of your own, and
give your language model about 10 memories instead of the usual 5 when a question may need several.

## By kind of question

All the chats needed, in the top 5:

| Kind | Questions | Words only | `embedder="local"` | all-MiniLM-L6-v2 |
| --- | --- | --- | --- | --- |
| Something the user said | 64 | 98.4% | 100% | 100% |
| Something the assistant said | 56 | 100% | 100% | 100% |
| A fact that changed later | 72 | 97.2% | 100% | 100% |
| A preference that is only implied | 30 | 76.7% | 90.0% | 96.7% |
| Dates and order of events | 127 | 78.7% | 82.7% | 85.0% |
| Facts spread over several chats | 121 | 71.9% | 82.6% | 81.8% |

## Other languages

How often a search finds the sentence with the answer among the first 5,
out of 1,190 questions for each language:

| Language | memorbit 0.0.1, exact words | Words now | With `embedder="local"` |
| --- | --- | --- | --- |
| English | 88.4% | **90.5%** | 92.7% |
| Chinese | 9.7% | **90.3%** | 90.3% |
| Japanese | 20.4% | **86.2%** | 84.9% |
| Thai | 15.0% | **75.9%** | 76.0% |
| Korean | 78.8% | **90.2%** | 90.3% |
| Arabic | 73.8% | **83.4%** | 86.6% |
| Russian | 74.9% | **86.3%** | 89.7% |
| Hindi | 82.9% | **87.5%** | 89.8% |
| Greek | 79.5% | **85.5%** | 88.9% |
| Spanish | 85.1% | **85.7%** | 90.3% |
| German | 77.8% | **79.6%** | 87.0% |
| Turkish | 76.6% | **77.0%** | 84.6% |
| Vietnamese | 91.1% | **91.1%** | 91.0% |

- **The local model** helps most in German, Turkish and Spanish, and not at all in Chinese,
  Japanese, Thai, Korean and Vietnamese. Most of these questions share words with the
  answer, so they show little of what it adds for questions that don't.
- **Chinese, Japanese, Thai and Korean** are split into characters and pairs of
  neighbours. Splitting them with a dictionary (ICU) was tried too, and did no better.
- **Arabic, Russian, Hindi, Greek and English** words are cut down to a stem.
- **Spanish, German and Turkish** get the English rules, which help a little. With rules
  of their own they would gain about 2 to 5 points more, but memorbit can't tell the
  language of a short text reliably.

Compare the columns, not the languages: the texts and their sentences differ. Except for
Japanese ([JSQuAD](https://github.com/yahoojapan/JGLUE)) and Korean
([KorQuAD](https://korquad.github.io)), these are the same questions, translated
([XQuAD](https://github.com/google-deepmind/xquad)). They are about encyclopedia texts,
not chats.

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
- **Embedding models:** the one that `embedder="local"` uses, and all-MiniLM-L6-v2, small and free, run on a normal processor. It
  reads only the first 256 tokens of a message, so a larger model may do better.
- **Settings:** memorbit's defaults. The 70% meaning and 30% words balance was chosen
  before this test and not adjusted to it.
- **Storage:** in memory. SQLite gave exactly the same numbers. Other databases
  were not measured.

[Compared with other libraries](comparison.md) has the same test for Mem0 and LangGraph.

Run it yourself with the
[benchmark script](https://github.com/academy51/memorbit/blob/main/benchmarks/README.md).
It needs no API key. The
[full results](https://github.com/academy51/memorbit/blob/main/benchmarks/results.json)
include more measures.
