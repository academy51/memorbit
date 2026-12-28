"""Find memories by meaning with a small free model on your own computer.

    pip install memorbit fastembed
    python examples/search_by_meaning.py

The first run downloads the model, about 90 MB. After that nothing leaves the computer.
"""

from collections.abc import Callable, Iterable

from memorbit import InMemoryStore, Memory

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def local_embedder() -> Callable[[str], Iterable[float]]:
    from fastembed import TextEmbedding

    model = TextEmbedding(MODEL)
    return lambda text: next(iter(model.embed([text])))


def main(embed: Callable[[str], Iterable[float]]) -> None:
    facts = ["Loves sushi and ramen", "Has a dog called Rex", "Works night shifts at a hospital"]
    by_words = Memory(InMemoryStore())
    by_meaning = Memory(InMemoryStore(), embedder=embed, embedding_model=MODEL)
    for fact in facts:
        by_words.add(fact, user_id="sam")
        by_meaning.add(fact, user_id="sam")

    for question in ("Any ideas for dinner?", "Can I call at 9 in the morning?"):
        print(question)
        for name, memory in (("words", by_words), ("meaning", by_meaning)):
            best = memory.search(question, user_id="sam", limit=1)
            print(f"  by {name}:", best[0].record.text if best else "nothing")


if __name__ == "__main__":
    main(local_embedder())
