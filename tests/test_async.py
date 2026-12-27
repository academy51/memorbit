"""AsyncMemory. What the calls do is tested through Memory; this tests the waiting."""

import asyncio
import inspect
import time
from contextvars import ContextVar

import pytest
from memorbit import AsyncMemory, Memory, StorageError


def test_every_backend_works_from_async_code(store):
    async def main():
        async with AsyncMemory(store) as memory:
            scope = {"user_id": "u1", "agent_id": "a1"}
            await asyncio.gather(*(memory.add(f"pizza {i}", **scope) for i in range(20)))
            assert len(await memory.recent(**scope)) == 20
            assert len(await memory.recent(**scope, limit=3)) == 3
            found = await memory.search("pizza 7", **scope, limit=1)
            id = found[0].record.id
            assert (await memory.update(id, **scope, text="sushi")).version == 2
            assert (await memory.get(id, **scope)).text == "sushi"
            assert [r.text for r in await memory.history(id, **scope)] == ["sushi", "pizza 7"]
            assert await memory.forget(id, **scope) is True
            assert await memory.forget_agent(**scope) == 19
            await memory.add("shared", user_id="u1")
            assert await memory.forget_user(user_id="u1") == 1

    asyncio.run(main())


def test_it_has_the_same_methods_and_arguments_as_memory():
    def signatures(cls):
        return {
            name: [
                (p.name, p.kind, p.default)
                for p in inspect.signature(method).parameters.values()
                if p.name != "self"
            ]
            for name, method in inspect.getmembers(cls, callable)
            if not name.startswith("_")
        }

    assert signatures(AsyncMemory) == signatures(Memory)


def test_the_event_loop_stays_free_during_a_slow_call():
    def slow(text):
        time.sleep(0.3)
        return [1.0]

    async def main():
        memory = AsyncMemory(embedder=slow)
        adding = asyncio.create_task(memory.add("x", user_id="u1"))
        ticks = 0
        while not adding.done():
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks > 5

    asyncio.run(main())


def test_an_async_embedder_runs_on_the_callers_loop():
    request = ContextVar("request")

    async def embed(text):
        assert asyncio.get_running_loop() is loop
        assert request.get() == "r1"
        await asyncio.to_thread(time.sleep, 0.01)
        return [1.0, float(len(text))]

    async def main():
        nonlocal loop
        loop = asyncio.get_running_loop()
        request.set("r1")
        memory = AsyncMemory(embedder=embed, max_threads=4)
        # More at once than there are threads, here or in asyncio's own pool.
        added = await asyncio.gather(*(memory.add("x" * i, user_id="u1") for i in range(1, 100)))
        assert added[4].embedding == [1.0, 5.0]
        assert len(await memory.search("x", user_id="u1", limit=3)) == 3

    loop = None
    asyncio.run(main())


def test_errors_reach_the_caller():
    async def broken(text):
        raise TimeoutError("embedding service is down")

    async def main():
        with pytest.raises(TimeoutError, match="embedding service is down"):
            await AsyncMemory(embedder=broken).add("x", user_id="u1")
        memory = AsyncMemory()
        with pytest.raises(ValueError, match="user_id"):
            await memory.add("x", user_id="")
        await memory.close()
        await memory.close()
        with pytest.raises(StorageError, match="closed"):
            await memory.add("x", user_id="u1")

    asyncio.run(main())


def test_a_cancelled_call_does_not_hang_the_program():
    async def never(text):
        await asyncio.Event().wait()

    async def main():
        memory = AsyncMemory(embedder=never)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(memory.add("x", user_id="u1"), timeout=0.1)
        assert await memory.recent(user_id="u1") == []

    started = time.monotonic()
    asyncio.run(main())
    assert time.monotonic() - started < 5
