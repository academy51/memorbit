"""Run the same search test and speed test on memorbit and other memory libraries.

    pip install fastembed "mem0ai[nlp]==2.2.1" "langgraph==1.3.6"
    python benchmarks/compare.py quality memorbit
    python benchmarks/compare.py speed memorbit

Every library gets the same messages, the same vectors from the same model and the
same questions, and returns 50 results. None of them calls a language model, so this
compares storing and searching, not picking out facts or answering.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("OPENAI_API_KEY", "unused")  # Mem0 asks for one when it starts

from longmemeval import (
    LIMIT,
    Question,
    Vectors,
    average,
    embed_all,
    load_questions,
    messages,
    metrics,
)

DIMENSIONS = 384


class Library(Protocol):
    """One library, holding the memories of any number of users."""

    def add(self, user: str, key: str, role: str, text: str) -> None: ...

    def search(self, user: str, query: str) -> list[str]:
        """Return the keys of the best matches, best first."""


class Memorbit:
    package = "memorbit"

    def __init__(self, vectors: Vectors, folder: str) -> None:
        from memorbit import Memory, SQLiteStore

        store = SQLiteStore(Path(folder) / "memory.db")
        self.memory = Memory(store, embedder=vectors.__getitem__)

    def add(self, user: str, key: str, role: str, text: str) -> None:
        self.memory.add(text, user_id=user, metadata={"key": key})

    def search(self, user: str, query: str) -> list[str]:
        found = self.memory.search(query, user_id=user, limit=LIMIT)
        return [r.record.metadata["key"] for r in found]


class Mem0:
    """Mem0 with infer=False, which stores the text without a language model.

    Its search has all the parts that the open source version offers: vectors, BM25
    (from fastembed) and word stems (from spaCy). Its boost for names stays idle,
    because Mem0 collects names only when a language model extracts the facts.
    """

    package = "mem0ai"

    def __init__(self, vectors: Vectors, folder: str) -> None:
        from mem0 import Memory

        self.memory = Memory.from_config(
            {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "path": f"{folder}/qdrant",
                        "embedding_model_dims": DIMENSIONS,
                        "on_disk": True,
                    },
                },
                "embedder": {"provider": "fastembed", "config": {"model": _model_name()}},
                "history_db_path": f"{folder}/history.db",
            }
        )
        # The shared vectors, in place of computing the same ones again. Mem0 also
        # embeds the names it sees in a question, which are not among them.
        compute = self.memory.embedding_model.embed

        def embed(text: str, *args: Any) -> list[float]:
            return vectors[text].tolist() if text in vectors else compute(text, *args)

        self.memory.embedding_model.embed = embed

    def add(self, user: str, key: str, role: str, text: str) -> None:
        message = {"role": role, "content": text}
        self.memory.add([message], user_id=user, metadata={"key": key}, infer=False)

    def search(self, user: str, query: str) -> list[str]:
        found = self.memory.search(query, filters={"user_id": user}, top_k=LIMIT, threshold=0.0)
        return [r["metadata"]["key"] for r in found["results"]]


class LangGraph:
    """LangGraph's in-memory store, which LangMem builds on. It searches by vectors only."""

    package = "langgraph"

    def __init__(self, vectors: Vectors, folder: str) -> None:
        from langgraph.store.memory import InMemoryStore

        def embed(texts: list[str]) -> list[list[float]]:
            return [vectors[text].tolist() for text in texts]

        self.store = InMemoryStore(index={"dims": DIMENSIONS, "embed": embed, "fields": ["text"]})

    def add(self, user: str, key: str, role: str, text: str) -> None:
        self.store.put((user,), key, {"text": text})

    def search(self, user: str, query: str) -> list[str]:
        return [item.key for item in self.store.search((user,), query=query, limit=LIMIT)]


LIBRARIES = {"memorbit": Memorbit, "mem0": Mem0, "langgraph": LangGraph}


def _model_name() -> str:
    from longmemeval import MODEL

    return MODEL


def score(name: str, questions: list[Question], vectors: Vectors) -> list[dict[str, Any]]:
    """Give each question a new, empty library, so that nothing else is in its index."""
    rows = []
    for question in questions:
        user = question["question_id"]
        sessions, wanted = {}, set()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            library = LIBRARIES[name](vectors, folder)
            for i, (session, role, text, evidence) in enumerate(messages(question)):
                key = str(i)
                sessions[key] = session
                if evidence:
                    wanted.add(key)
                library.add(user, key, role, text)
            found = library.search(user, question["question"])
            del library
        ranked_sessions = list(dict.fromkeys(sessions[key] for key in found))
        rows.append(
            {
                "session": metrics(ranked_sessions, set(question["answer_session_ids"])),
                "message": metrics(found, wanted),
            }
        )
    return rows


def quality(name: str, questions: list[Question], vectors: Vectors, jobs: int) -> dict[str, Any]:
    parts = [questions[i::jobs] for i in range(jobs)]
    needed = [
        {t: vectors[t] for q in part for t in [q["question"], *(m[2] for m in messages(q))]}
        for part in parts
    ]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for part in pool.map(score, [name] * jobs, parts, needed) for r in part]
    return {
        "questions": len(rows),
        "session": average([r["session"] for r in rows]),
        "message": average([r["message"] for r in rows]),
    }


def speed(name: str, questions: list[Question], vectors: Vectors, count: int) -> dict[str, Any]:
    """Time single adds and searches with one user's memories. Vectors are ready beforehand."""
    texts = list(dict.fromkeys((m[1], m[2]) for q in questions for m in messages(q)))[:count]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        library = LIBRARIES[name](vectors, folder)
        library.search("sam", questions[0]["question"])  # loads whatever loads late
        started = time.perf_counter()
        for i, (role, text) in enumerate(texts):
            library.add("sam", str(i), role, text)
        adding = time.perf_counter() - started
        times = []
        for question in questions[:100]:
            started = time.perf_counter()
            library.search("sam", question["question"])
            times.append(time.perf_counter() - started)
    return {
        "memories": len(texts),
        "add_ms": round(adding / len(texts) * 1000, 2),
        "search_ms_median": round(statistics.median(times) * 1000, 2),
        "search_ms_p95": round(statistics.quantiles(times, n=20)[-1] * 1000, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=["quality", "speed"])
    parser.add_argument("library", choices=LIBRARIES)
    parser.add_argument("--first", type=int, help="use only the first N questions")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--memories", type=int, default=5_000, help="for the speed test")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "comparison.json")
    args = parser.parse_args()

    # All questions, because the saved vectors belong to the whole set.
    questions = load_questions(None)
    vectors = embed_all(
        [m[2] for q in questions for m in messages(q)] + [q["question"] for q in questions]
    )
    questions = questions[: args.first]
    if args.test == "quality":
        result = quality(args.library, questions, vectors, args.jobs)
    else:
        result = speed(args.library, questions, vectors, args.memories)
    print(json.dumps(result, indent=2))
    saved = json.loads(args.results.read_text()) if args.results.exists() else {}
    entry = saved.setdefault(args.library, {})
    entry["version"] = version(LIBRARIES[args.library].package)
    entry[args.test] = result
    args.results.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
