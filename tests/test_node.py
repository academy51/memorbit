"""The Node.js package on every database, and next to Python on the same one."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import mysql_database

from memorbit import Memory, SQLiteStore

ROOT = Path(__file__).parent.parent
SAM = {"user_id": "sam"}

pytestmark = pytest.mark.skipif(
    not (ROOT / "node" / "dist" / "memorbit.node").exists() or not shutil.which("node"),
    reason="run npm install in the main folder to build the Node.js package",
)


def node(*args, **variables):
    result = subprocess.run(
        ["node", *args],
        cwd=ROOT,
        env={**os.environ, **variables},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("name", ["postgres", "mysql", "mariadb", "redis", "mongodb"])
def test_every_server(name, request):
    prefix = ""
    if name in ("mysql", "mariadb"):
        with mysql_database(name) as url:
            run_backend_tests("mysql", url)
        return
    if name == "redis":
        url, _, prefix = request.getfixturevalue("redis_keys")
    else:
        url = request.getfixturevalue(f"{name}_url")
    run_backend_tests(name, url, prefix)


def run_backend_tests(name, url, prefix=""):
    node(
        "--test",
        "node/test/backends.test.ts",
        MEMORBIT_TEST_NODE_STORE=name,
        MEMORBIT_TEST_NODE_URL=url,
        MEMORBIT_TEST_NODE_PREFIX=prefix,
    )


def test_python_and_node_share_a_database(tmp_path):
    path = tmp_path / "shared.db"
    # JavaScript has no whole numbers this large, so it must not write them back.
    metadata = {"big": 2**60 + 1, "é": [1.0, None]}
    with Memory(SQLiteStore(path), embedder=lambda text: [0.1, 0.2]) as memory:
        job = memory.add("Works at Acme", **SAM, metadata=metadata)
    script = """
        import { Memory, SQLiteStore } from "memorbit";
        const sam = { userId: "sam" };
        const store = await SQLiteStore.open(process.env.DATABASE);
        const memory = new Memory({ store, embedder: () => [0.1, 0.2] });
        const [{ record }] = await memory.search("acme", sam);
        await memory.update(record.id, { ...sam, text: "Works at Globex" });
        await memory.add("Lives in Oslo", { ...sam, agentId: "support", metadata: { é: "ü" } });
        console.log(JSON.stringify([record.text, record.createdAt, [...record.embedding]]));
    """
    text, created_at, embedding = json.loads(
        node("--input-type=module", "-e", script, DATABASE=str(path))
    )
    assert text == "Works at Acme"
    assert created_at == job.created_at.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    assert embedding == job.embedding
    with Memory(SQLiteStore(path)) as memory:
        new, old = memory.history(job.id, **SAM)
        assert (new.text, new.version, new.metadata) == ("Works at Globex", 2, metadata)
        assert (old.text, old.created_at, old.valid_from) == (job.text, job.created_at, job.valid_from)
        [found] = memory.search("oslo", **SAM, agent_id="support")
        assert found.record.metadata == {"é": "ü"}
