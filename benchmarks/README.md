# Search quality benchmark

Measures how often memorbit finds the memories that hold the answer, on the 470
answerable questions of [LongMemEval](https://github.com/xiaowu0162/LongMemEval)
(MIT licence). The results and what they mean are on the
[search quality page](https://github.com/academy51/memorbit/blob/main/docs/quality.md).

```sh
pip install . fastembed
python benchmarks/longmemeval.py --words-only                # about a minute
python benchmarks/longmemeval.py --output results.json       # about an hour the first time
```

It needs no API key. The first run downloads 277 MB of data and a small embedding
model from Hugging Face, and checks that the data is the exact file used for the
published results. Vectors are kept in `benchmarks/data`, so later runs are quick.

Other options: `--first 50` for a quick try, `--sqlite new.db` to search in SQLite
instead of in memory, and `--data file.json` for another LongMemEval file.

`python benchmarks/languages.py` measures searches by words in 13 languages, in about half
a minute. It downloads 18 MB of public questions, which have their own licences: XQuAD and
JSQuAD CC BY-SA 4.0, KorQuAD CC BY-ND 2.0 KR.

`results.json` holds the published numbers, including the split by question type. If
you change how search ranks, run it again and include the new file.
