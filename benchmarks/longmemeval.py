"""Measure how well memorbit finds the right memories, with LongMemEval.

    pip install fastembed
    python benchmarks/longmemeval.py

Every message of a chat history becomes one memory. Each question is then a search,
and the score says whether the messages that hold the answer came back near the top.
No language model answers anything, so these are search scores, not answer scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

from memorbit import InMemoryStore, Memory, SQLiteStore

DATA = Path(__file__).parent / "data"
# The September 2025 cleaned release, "S" size, under the MIT licence.
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    f"{REVISION}/longmemeval_s_cleaned.json"
)
DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CUTOFFS = (1, 5, 10)
# Enough messages to cover ten sessions, and few enough that stores use their index.
LIMIT = 50

Question = dict[str, Any]
Vectors = dict[str, list[float]]


def metrics(ranked: list[str], wanted: set[str]) -> dict[str, float]:
    """Score one ranking of distinct ids against the ids that should be found."""
    scores = {}
    for k in CUTOFFS:
        top = ranked[:k]
        scores[f"any@{k}"] = float(bool(wanted & set(top)))
        scores[f"all@{k}"] = float(wanted <= set(top))
    gain = sum(1 / math.log2(i + 2) for i, id in enumerate(ranked[:10]) if id in wanted)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(wanted), 10)))
    scores["ndcg@10"] = gain / ideal
    return scores


def messages(question: Question) -> list[tuple[str, str, str, bool]]:
    """Return (session id, role, text, whether it holds evidence) for each message."""
    return [
        (session_id, message["role"], message["content"], bool(message.get("has_answer")))
        for session_id, session in zip(
            question["haystack_session_ids"], question["haystack_sessions"], strict=True
        )
        for message in session
        if message["content"].strip()
    ]


def evaluate(question: Question, memory: Memory) -> dict[str, dict[str, float]]:
    """Store one question's history, search it, and score sessions and messages."""
    user = question["question_id"]
    wanted_messages = set()
    for session_id, _, text, evidence in messages(question):
        record = memory.add(text, user_id=user, metadata={"session": session_id})
        if evidence:
            wanted_messages.add(record.id)
    found = memory.search(question["question"], user_id=user, limit=LIMIT)
    memory.forget_user(user_id=user)
    # A session ranks where its best message does.
    sessions = list(dict.fromkeys(r.record.metadata["session"] for r in found))
    scores = {"session": metrics(sessions, set(question["answer_session_ids"]))}
    if wanted_messages:  # a few questions have no message marked as evidence
        scores["message"] = metrics([r.record.id for r in found], wanted_messages)
    return scores


def load_questions(path: Path | None) -> list[Question]:
    if path is None:
        path = DATA / "longmemeval_s_cleaned.json"
        if not path.exists():
            print(f"Downloading {DATASET_URL}")
            DATA.mkdir(exist_ok=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(DATASET_URL, partial)
            partial.rename(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != DATASET_SHA256:
            raise SystemExit(f"{path} is not the expected file. Delete it and run again.")
    questions: list[Question] = json.loads(path.read_text(encoding="utf-8"))
    # These have no answer in the history, so there is nothing to find.
    return [q for q in questions if not q["question_id"].endswith("_abs")]


def embed_all(texts: Iterable[str]) -> Vectors:
    """Embed each distinct text once, and keep the vectors on disk."""
    import numpy as np
    from fastembed import TextEmbedding

    # Similar lengths together, so that short texts are not padded to long ones.
    unique = sorted(set(texts), key=lambda text: (len(text), text))
    key = hashlib.sha256("\0".join([MODEL, *unique]).encode()).hexdigest()[:16]
    folder = DATA / f"vectors-{key}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Embedding {len(unique):,} texts with {MODEL}, or reading them from {folder}")
    model = None
    vectors: Vectors = {}
    # Each part is saved when it is done, so a stopped run can carry on.
    for start in range(0, len(unique), 5_000):
        part = unique[start : start + 5_000]
        saved = folder / f"{start}.npy"
        if not saved.exists():
            model = model or TextEmbedding(MODEL)
            partial = folder / "partial.npy"
            np.save(partial, np.array(list(model.embed(part)), dtype="float32"))
            partial.replace(saved)
            print(f"  {start + len(part):,}", flush=True)
        vectors.update(zip(part, np.load(saved), strict=True))
    return vectors


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(sum(r[name] for r in rows) / len(rows), 4) for name in rows[0]}


def run(
    questions: list[Question],
    new_memory: Callable[[], Memory],
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
    with new_memory() as memory:
        for question in questions:
            for level, scores in evaluate(question, memory).items():
                rows[level].append(scores)
                if level == "session":
                    by_type[question["question_type"]].append(scores)
    return {
        "session": {"questions": len(rows["session"]), **average(rows["session"])},
        "message": {"questions": len(rows["message"]), **average(rows["message"])},
        "session_by_type": {
            name: {"questions": len(group), **average(group)}
            for name, group in sorted(by_type.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, help="a LongMemEval file you already have")
    parser.add_argument("--first", type=int, help="use only the first N questions, for a quick try")
    parser.add_argument("--words-only", action="store_true", help="skip both embedding models")
    parser.add_argument("--no-fastembed", action="store_true", help=f"skip {MODEL}, which is slow")
    parser.add_argument("--sqlite", type=Path, help="keep memories in this new SQLite file")
    parser.add_argument("--output", type=Path, help="write the results here as JSON")
    args = parser.parse_args()

    questions = load_questions(args.data)[: args.first]

    def store() -> InMemoryStore | SQLiteStore:
        return SQLiteStore(args.sqlite) if args.sqlite else InMemoryStore()

    results = {"words": run(questions, lambda: Memory(store()))}
    if not args.words_only:
        results["words and memorbit's own model"] = run(
            questions, lambda: Memory(store(), embedder="local")
        )
    if not (args.words_only or args.no_fastembed):
        texts = [m[2] for q in questions for m in messages(q)]
        vectors = embed_all(texts + [q["question"] for q in questions])
        results["words and meaning"] = run(
            questions,
            lambda: Memory(store(), embedder=vectors.__getitem__, embedding_model=MODEL),
        )

    report = {
        "dataset": "LongMemEval-S cleaned" if args.data is None else args.data.name,
        "memorbit": version("memorbit"),
        "store": "SQLite" if args.sqlite else "in memory",
        "embedding_model": None if args.words_only or args.no_fastembed else MODEL,
        "python": platform.python_version(),
        "results": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for mode, result in results.items():
        print(f"\n{mode}")
        for level in ("session", "message"):
            print(f"  {level:8}", "  ".join(f"{k} {v}" for k, v in result[level].items()))


if __name__ == "__main__":
    main()
