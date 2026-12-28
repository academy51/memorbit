import asyncio
import os
import shutil
import subprocess
import sys

import pytest
from conftest import needs_model

from memorbit import AsyncMemory, Memory, SQLiteStore, download_model


@needs_model
@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Loves sushi", "What should we have for dinner?"),
        ("Drives a 2019 Tesla Model 3", "Which car do I own?"),
        ("Lebt in München", "Which city do I live in?"),
        ("猫を二匹飼っています", "Do I have a cat?"),
        ("Le gusta nadar en el mar", "swimming in the sea"),
    ],
)
def test_finds_meaning_without_shared_words(text, question):
    memory = Memory(embedder="local")
    for other in (text, "Works at Acme as a designer", "Boss is called Helen", "Wears glasses"):
        memory.add(other, user_id="sam")
    assert memory.search(question, user_id="sam")[0].record.text == text


@needs_model
def test_embeddings_are_the_same_on_every_system():
    """The first numbers of what the model's own code gives, scaled to length 1."""
    memory = Memory(embedder="local")
    for text, expected in REFERENCE.items():
        embedding = memory.add(text, user_id="sam").embedding
        assert len(embedding) == 256
        assert embedding[:4] == pytest.approx(expected, abs=1e-5)
    # Nothing the model could read: only invisible characters.
    assert set(memory.add("\u200b", user_id="sam").embedding) == {0.0}


REFERENCE = {
    "Loves sushi": [-0.090699, 0.017632, 0.048294, 0.068253],
    "Café-Besuch, 3x pro Woche!": [-0.02717, 0.027248, 0.119738, -0.076538],
    "猫を二匹飼っています": [-0.036203, 0.070796, 0.017382, 0.133675],
    "मुझे क्रिकेट पसंद है": [-0.097532, -0.036392, 0.051229, 0.021271],
    "ฉันชอบชาไทย": [0.021355, 0.011604, 0.007064, 0.082235],
}


@needs_model
def test_works_in_async_code_and_from_many_threads():
    async def main():
        async with AsyncMemory(embedder="local") as memory:
            await asyncio.gather(*(memory.add(f"Fact {i}", user_id="sam") for i in range(40)))
            await memory.add("Loves sushi", user_id="sam")
            [first, *_] = await memory.search("What is for dinner?", user_id="sam")
            assert first.record.text == "Loves sushi"
            assert await memory.embed_missing() == 0

    asyncio.run(main())


@needs_model
def test_the_store_remembers_the_model(tmp_path):
    with Memory(SQLiteStore(tmp_path / "memory.db"), embedder="local") as memory:
        memory.add("Loves sushi", user_id="sam")
    with Memory(
        SQLiteStore(tmp_path / "memory.db"), embedder=lambda text: [1.0] * 256, embedding_model="x"
    ) as other:
        with pytest.raises(ValueError, match="bekko-static-embedding-v1-256"):
            other.search("dinner", user_id="sam")


@needs_model
def test_a_copied_folder_needs_no_internet(tmp_path):
    folder = download_model()
    copy = shutil.copytree(folder, tmp_path / folder.name)
    result = offline(tmp_path, "print(memorbit.download_model())")
    assert result.stdout.strip() == str(copy)


def test_without_internet_the_error_says_what_to_do(tmp_path):
    result = offline(tmp_path, "memorbit.Memory(embedder='local').add('x', user_id='sam')")
    assert "ModelError: could not download the local embedding model" in result.stderr
    assert str(tmp_path) in result.stderr


def offline(models, code):
    # A proxy that isn't there keeps the program from reaching anything.
    names = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy")
    env = {key: value for key, value in os.environ.items() if key.upper() != "NO_PROXY"}
    env |= dict.fromkeys(names, "http://127.0.0.1:9") | {"MEMORBIT_MODELS": str(models)}
    return subprocess.run(
        [sys.executable, "-c", f"import memorbit; {code}"],
        env=env, capture_output=True, text=True, timeout=60,
    )


def test_only_local_has_a_name():
    with pytest.raises(ValueError, match='"local" or a function'):
        Memory(embedder="openai")
    with pytest.raises(ValueError, match="names its own"):
        Memory(embedder="local", embedding_model="mine")
