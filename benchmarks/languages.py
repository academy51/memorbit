"""Measure how well search works in other languages, by words and with memorbit's own model.

    python benchmarks/languages.py

The data are public sets of questions about paragraphs. Every sentence becomes one
memory, each question is a search, and the score says how often the sentence that
holds the answer came back among the first five.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from memorbit import Memory

DATA = Path(__file__).parent / "data"
# The same 1,190 questions, translated by people. CC BY-SA 4.0.
XQUAD = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.{}.json"
SOURCES = {
    "English": XQUAD.format("en"),
    "Chinese": XQUAD.format("zh"),
    # CC BY-SA 4.0.
    "Japanese": "https://raw.githubusercontent.com/yahoojapan/JGLUE/"
    "main/datasets/jsquad-v1.3/valid-v1.3.json",
    "Thai": XQUAD.format("th"),
    # CC BY-ND 2.0 KR.
    "Korean": "https://raw.githubusercontent.com/korquad/korquad.github.io/"
    "master/dataset/KorQuAD_v1.0_dev.json",
    "Arabic": XQUAD.format("ar"),
    "Russian": XQUAD.format("ru"),
    "Hindi": XQUAD.format("hi"),
    "Greek": XQUAD.format("el"),
    "Spanish": XQUAD.format("es"),
    "German": XQUAD.format("de"),
    "Turkish": XQUAD.format("tr"),
    "Vietnamese": XQUAD.format("vi"),
}
MOST_QUESTIONS = 1_190
# After a full stop, but not the one in "3.5".
SENTENCE_END = re.compile(r"(?<=[。！？।\n])|(?<=[.!?؟])\s+")
# Thai has no full stop. Its spaces are between phrases, so take several of those.
THAI_SENTENCE = re.compile(r"(?=[\u0e00-\u0e7f]).{100,}? (?=[\u0e00-\u0e7f])")


def load(language: str) -> list[dict[str, Any]]:
    path = DATA / f"{language}.json"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(SOURCES[language]) as answer:
            path.write_bytes(answer.read())
    articles: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["data"]
    return [paragraph for article in articles for paragraph in article["paragraphs"]]


def split(text: str) -> list[tuple[int, str]]:
    """Return each sentence, after the place where it ends."""
    ends = [match.end() for match in SENTENCE_END.finditer(text)]
    ends += [match.end() for match in THAI_SENTENCE.finditer(text)]
    places = sorted({0, *ends, len(text)})
    return [(b, text[a:b]) for a, b in zip(places, places[1:], strict=False) if text[a:b].strip()]


def measure(language: str, memory: Memory) -> tuple[int, int, float]:
    questions = []
    sentences = 0
    for paragraph in load(language):
        ids = []
        for end, sentence in split(paragraph["context"]):
            ids.append((end, memory.add(sentence, user_id="u").id))
        sentences += len(ids)
        for question in paragraph["qas"]:
            start = question["answers"][0]["answer_start"]
            wanted = next(id for end, id in ids if start < end)
            questions.append((question["question"], wanted))
    questions = questions[:MOST_QUESTIONS]
    found = sum(
        wanted in [result.record.id for result in memory.search(question, user_id="u", limit=5)]
        for question, wanted in questions
    )
    return sentences, len(questions), 100 * found / len(questions)


def main() -> None:
    print(f"{'':12}{'sentences':>10}{'questions':>10}{'words':>10}{'own model':>11}")
    for language in SOURCES:
        sentences, questions, words = measure(language, Memory())
        _, _, meaning = measure(language, Memory(embedder="local"))
        print(
            f"{language:12}{sentences:10,}{questions:10,}{words:9.1f}%{meaning:10.1f}%", flush=True
        )


if __name__ == "__main__":
    main()
