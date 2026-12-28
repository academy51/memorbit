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
