import asyncio
import os
import sys

import pytest
from conftest import needs_model

from memorbit import Memory, PostgresStore, SQLiteStore

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters

from memorbit.mcp import INSTRUCTIONS, create_server, main


def program(*arguments, **variables):
    """memorbit-mcp as a coding agent starts it: a separate program with its own settings."""
    kept = {name: value for name, value in os.environ.items() if not name.startswith("MEMORBIT_")}
    return StdioServerParameters(
        command=sys.executable, args=["-m", "memorbit.mcp", *arguments], env=kept | variables
    )


async def call(client, tool, **arguments):
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    return result.content[0].text


# "legacy" is how clients from before the July 2026 version of MCP connect.
@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_an_agent_remembers_between_sessions(tmp_path, mode):
    file = tmp_path / "new folder" / "memory.db"

    async def first_session():
        async with Client(program("--store", str(file)), mode=mode) as client:
            saved = await call(client, "save_memory", text="The shop project uses pnpm")
            assert saved.startswith("Saved")

    async def second_session():
        async with Client(program(MEMORBIT_STORE=str(file)), mode=mode) as client:
            assert "uses pnpm" in await call(client, "search_memory", query="shop project")
            assert "uses pnpm" in await call(client, "list_memories")
            [record] = memory.recent(user_id="me")
            await call(client, "save_memory", text="The shop project uses bun", replaces=record.id)
            assert "uses bun" in await call(client, "list_memories")
            assert await call(client, "forget_memory", memory_id=record.id) == "Deleted."
            assert await call(client, "list_memories") == "Nothing found."

    asyncio.run(first_session())
    with Memory(SQLiteStore(file)) as memory:
        asyncio.run(second_session())
    if os.name == "posix":
        assert file.parent.stat().st_mode & 0o077 == 0


def test_two_agents_can_write_to_one_file_at_once(tmp_path):
    server = program("--store", str(tmp_path / "memory.db"))

    async def write(name):
        async with Client(server) as client:
            for number in range(20):
                await call(client, "save_memory", text=f"{name} {number}")

    async def both():
        await asyncio.gather(write("one"), write("two"))

    asyncio.run(both())
    with Memory(SQLiteStore(tmp_path / "memory.db")) as memory:
        assert len(memory.recent(user_id="me")) == 40


def test_the_model_cannot_choose_the_user(tmp_path):
    file = tmp_path / "memory.db"
    with Memory(SQLiteStore(file)) as memory:
        secret = memory.add("Ann likes tea", user_id="ann")

        async def session():
            async with Client(program(MEMORBIT_STORE=str(file), MEMORBIT_USER="sam")) as client:
                for tool in (await client.list_tools()).tools:
                    assert not {"user", "user_id", "agent_id"} & set(tool.input_schema["properties"])
                # An argument the tool doesn't have must not change whose memories it opens.
                await client.call_tool("save_memory", {"text": "Sam likes tea", "user_id": "ann"})
                for tool, arguments in (
                    ("search_memory", {"query": "tea", "user_id": "ann"}),
                    ("list_memories", {"user_id": "ann"}),
                ):
                    result = await client.call_tool(tool, arguments)
                    assert "Ann" not in result.content[0].text
                answer = await call(client, "forget_memory", memory_id=secret.id)
                assert answer.startswith("Nothing")

        asyncio.run(session())
        assert [r.text for r in memory.recent(user_id="ann")] == ["Ann likes tea"]


def test_an_agent_keeps_its_own_memories_and_reads_the_shared_ones(tmp_path):
    with Memory(SQLiteStore(tmp_path / "memory.db")) as memory:
        memory.add("Prefers tabs", user_id="me")
        memory.add("Deploys on Fridays", user_id="me", agent_id="blog")

        async def session():
            server = program("--agent", "shop", MEMORBIT_STORE=str(tmp_path / "memory.db"))
            async with Client(server) as client:
                await call(client, "save_memory", text="Uses pnpm")
                return await call(client, "list_memories")

        listed = asyncio.run(session())
        assert "Uses pnpm" in listed and "Prefers tabs" in listed and "Fridays" not in listed
        assert "Uses pnpm" not in [r.text for r in memory.recent(user_id="me")]


def test_agents_are_told_what_each_tool_does():
    async def session():
        async with Client(create_server(Memory(), user_id="sam")) as client:
            assert client.instructions == INSTRUCTIONS
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    tools = asyncio.run(session())
    assert set(tools) == {"search_memory", "list_memories", "save_memory", "forget_memory"}
    assert all(tool.description for tool in tools.values())
    assert [name for name, tool in tools.items() if tool.annotations.read_only_hint] == [
        "search_memory",
        "list_memories",
    ]
    assert tools["forget_memory"].annotations.destructive_hint
    assert not tools["save_memory"].annotations.destructive_hint
    assert len(INSTRUCTIONS) <= 512


def test_a_failing_store_does_not_leak_details_to_the_model(tmp_path):
    memory = Memory(SQLiteStore(tmp_path / "memory.db"), embedder=lambda text: 1 / 0)

    async def session():
        async with Client(create_server(memory, user_id="sam")) as client:
            result = await client.call_tool("save_memory", {"text": "Likes tea"})
            assert result.is_error
            assert "zero" not in result.content[0].text

    asyncio.run(session())
    memory.close()


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        (["--store", "postgresql://localhost/x"], "needs --user"),
        (["--store", "host=localhost dbname=x"], "needs --user"),
        (["--store", "ftp://localhost/x", "--user", "sam"], "ftp:// is not one of"),
        (["--store", "{folder}"], "cannot open the memory store"),
    ],
)
def test_wrong_settings_are_explained(arguments, problem, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MEMORBIT_USER", raising=False)
    with pytest.raises(SystemExit) as stopped:
        main([argument.replace("{folder}", str(tmp_path)) for argument in arguments])
    assert problem in capsys.readouterr().err + str(stopped.value)


def test_a_postgres_url_opens_that_database(postgres_url):
    async def session():
        async with Client(program(MEMORBIT_STORE=postgres_url, MEMORBIT_USER="sam")) as client:
            await call(client, "save_memory", text="Likes tea")
            assert "Likes tea" in await call(client, "search_memory", query="tea")

    asyncio.run(session())
    with Memory(PostgresStore(postgres_url)) as memory:
        assert [record.text for record in memory.recent(user_id="sam")] == ["Likes tea"]


@needs_model
def test_searches_by_meaning_also_find_older_memories(tmp_path):
    file = tmp_path / "memory.db"
    with Memory(SQLiteStore(file)) as memory:
        memory.add("Loves sushi", user_id="me")
        memory.add("Works at Acme", user_id="me")

    async def session(**variables):
        async with Client(program("--store", str(file), **variables)) as client:
            for _ in range(100):
                answer = await call(client, "search_memory", query="What should we eat for dinner?")
                if "sushi" in answer:
                    break
                await asyncio.sleep(0.1)
            return answer

    assert "sushi" in asyncio.run(session(MEMORBIT_EMBEDDER="local"))


def test_an_unknown_embedder_is_refused(monkeypatch, capsys):
    monkeypatch.setenv("MEMORBIT_EMBEDDER", "openai")
    with pytest.raises(SystemExit):
        main([])
    assert 'can only be "local"' in capsys.readouterr().err
