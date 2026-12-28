// What does not depend on the storage: conversions, errors, callbacks and exits.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { promisify } from "node:util";
import { Worker } from "node:worker_threads";

import {
  downloadModel,
  InMemoryStore,
  InvalidError,
  Memory,
  ModelError,
  PostgresStore,
  SQLiteStore,
  StorageError,
} from "memorbit";

const folder = mkdtempSync(join(tmpdir(), "memorbit-"));
after(() => rmSync(folder, { recursive: true, force: true }));

const sam = { userId: "sam" };
const root = join(import.meta.dirname, "..", "..");

/** Runs a script in a process of its own, which must end by itself. */
async function run(script: string): Promise<string> {
  const args = ["--input-type=module", "-e", script];
  const { stdout } = await promisify(execFile)(process.execPath, args, { cwd: root, timeout: 20_000 });
  return stdout.trim();
}

test("a missing or wrong user is refused", async () => {
  const memory = new Memory();
  for (const userId of [undefined, null, 7, "", " ", "a\0b"]) {
    const scope = { userId } as unknown as { userId: string };
    await assert.rejects(memory.add("x", scope), InvalidError);
    await assert.rejects(memory.search("x", scope), InvalidError);
    await assert.rejects(memory.recent(scope), InvalidError);
    await assert.rejects(memory.forgetUser(scope), InvalidError);
  }
  await assert.rejects(memory.recent({ ...sam, agentId: 7 as unknown as string }), InvalidError);
  await assert.rejects(memory.recent({ userId: "" }), { message: "userId must not be empty" });
});

test("a wrong keepExpired is refused", () => {
  for (const keepExpired of [-1, NaN, "1"]) {
    assert.throws(() => new Memory({ keepExpired: keepExpired as number }), InvalidError);
  }
});

test("forgetUser with an agent is refused", async () => {
  const memory = new Memory();
  await memory.add("x", sam);
  await assert.rejects(memory.forgetUser({ ...sam, agentId: "a" } as { userId: string }), InvalidError);
  assert.equal((await memory.recent(sam)).length, 1);
});

test("other unusable values are refused", async () => {
  const memory = new Memory();
  const { id } = await memory.add("x", sam);
  for (const limit of [0, -1, 1.5, NaN, 2 ** 32]) {
    await assert.rejects(memory.search("x", { ...sam, limit }), InvalidError);
    await assert.rejects(memory.recent({ ...sam, limit }), InvalidError);
  }
  await assert.rejects(memory.update(id, sam), { message: "pass text, metadata or expiresAt" });
  await assert.rejects(memory.add("", sam), InvalidError);
  for (const expiresAt of [new Date(NaN), new Date(0), new Date(8.64e15), "2030-01-01" as unknown as Date]) {
    await assert.rejects(memory.add("x", { ...sam, expiresAt }), InvalidError, String(expiresAt));
  }
  for (const asOf of [new Date(NaN), new Date(Date.now() + 1e8), "2020-01-01" as unknown as Date]) {
    await assert.rejects(memory.search("x", { ...sam, asOf }), InvalidError, String(asOf));
  }
  for (const metadata of [null, [1], "x"]) {
    await assert.rejects(memory.add("x", { ...sam, metadata: metadata as unknown as {} }), InvalidError);
  }
  assert.throws(() => new Memory({ store: {} as InMemoryStore }), InvalidError);
  assert.throws(() => new Memory({ maxThreads: 0 }), InvalidError);
});

test("the caller's own errors come back unchanged", async () => {
  const error = Object.assign(new RangeError("quota"), { retryAfter: 3 });
  const same = (thrown: unknown) => thrown === error;
  for (const fail of [() => { throw error; }, () => Promise.reject(error)]) {
    await assert.rejects(new Memory({ embedder: fail }).add("x", sam), same);
    await assert.rejects(new Memory({ model: fail }).learn("I like tea", sam), same);
  }
  const text = new Memory({ embedder: () => Promise.reject("just text") });
  await assert.rejects(text.add("x", sam), (thrown) => thrown === "just text");
});

test("what callbacks return is checked", async () => {
  for (const vector of [[], [NaN], [1e300], ["a"]]) {
    const memory = new Memory({ embedder: () => vector as number[] });
    await assert.rejects(memory.add("x", sam), InvalidError);
  }
  const wrong = new Memory({ model: () => ({}) as string });
  await assert.rejects(wrong.learn("I like tea", sam), TypeError);
  const nonsense = new Memory({ model: () => "Sorry, no." });
  await assert.rejects(nonsense.learn("I like tea", sam), ModelError);
});

test("learning adds, updates and skips", async () => {
  const prompts: string[] = [];
  const answers = [
    {
      facts: [
        { text: "Works at Globex", quote: "joined Globex" },
        { text: "Has a dog", quote: "my dog" },
        { text: "Is rich", quote: "I am rich" },
      ],
    },
    {
      decisions: [
        { fact: 1, decision: "replaces", memory: 1 },
        { fact: 2, decision: "new", memory: null },
      ],
    },
  ];
  const model = async (prompt: string) => {
    prompts.push(prompt);
    return JSON.stringify(answers.shift());
  };
  const memory = new Memory({ model });
  const job = await memory.add("Works at Acme", sam);
  const learned = await memory.learn(
    [
      { role: "system", content: null },
      { role: "assistant", content: "How are you? I am rich" },
      {
        role: "user",
        content: [{ type: "text", text: "I joined Globex!" }, { type: "image", image: "..." }, "Bye, my dog waits"],
      },
    ],
    { ...sam, metadata: { chat: 7 }, instructions: "Be brief." },
  );
  assert.deepEqual(learned.updated.map((record) => [record.id, record.text]), [[job.id, "Works at Globex"]]);
  assert.deepEqual(learned.added.map((record) => [record.text, record.metadata]), [["Has a dog", { chat: 7 }]]);
  assert.deepEqual(learned.skipped, [{ text: "Is rich", reason: "not_said_by_user" }]);
  assert.match(prompts[0]!, /Be brief\./);
  assert.equal(prompts.length, 2);
});

test("duplicates are merged", async () => {
  const memory = new Memory();
  const first = await memory.add("Likes tea", sam);
  const second = await memory.add("likes  tea.", sam);
  assert.deepEqual(await memory.mergeDuplicates(sam), [{ kept: first, removed: [second] }]);
  await assert.rejects(memory.mergeDuplicates({ ...sam, useModel: true }), {
    name: "InvalidError",
    message: "useModel needs a language model, and this memory has none",
  });
});

test("memories survive reopening, and a closed store says so", async () => {
  const path = join(folder, "reopen.db");
  const memory = new Memory({ store: await SQLiteStore.open(path) });
  const added = await memory.add("Allergic to peanuts", sam);
  await memory.close();
  await memory.close();
  await assert.rejects(memory.recent(sam), { name: "StorageError", message: /the store is closed/ });
  const again = new Memory({ store: await SQLiteStore.open(path) });
  assert.deepEqual(await again.recent(sam), [added]);
  await again[Symbol.asyncDispose]();
  await assert.rejects(again.recent(sam), StorageError);
});

test("failures to connect say why", async () => {
  await assert.rejects(SQLiteStore.open(join(folder, "no", "such.db")), StorageError);
  await assert.rejects(
    PostgresStore.connect("postgresql://nobody@127.0.0.1:1/none"),
    (error: Error) => error instanceof StorageError && /refused/i.test(error.message),
  );
});

test("no more calls run at once than maxThreads", async () => {
  let running = 0;
  let most = 0;
  const embedder = async () => {
    most = Math.max(most, ++running);
    await new Promise((resolve) => setTimeout(resolve, 10));
    running--;
    return [1];
  };
  const memory = new Memory({ embedder, maxThreads: 3 });
  await Promise.all(Array.from({ length: 12 }, (_, i) => memory.add(`${i}`, sam)));
  assert.equal(most, 3);
});

test("waiting for an embedder leaves Node's own threads free", async () => {
  // Looking up a host name takes one of Node's four threads. If the calls that wait
  // for it held them all, this would never end.
  const { lookup } = await import("node:dns/promises");
  const embedder = async () => [(await lookup("localhost")).family];
  const memory = new Memory({ embedder });
  await Promise.all(Array.from({ length: 30 }, (_, i) => memory.add(`${i}`, sam)));
  assert.equal((await memory.recent(sam)).length, 30);
});

test("an open memory does not keep the process running, but a call does", async () => {
  const out = await run(`
    import { Memory } from "memorbit";
    const memory = new Memory({ embedder: async () => [1] });
    memory.add("x", { userId: "sam" }).then((record) => console.log(record.text));
  `);
  assert.equal(out, "x");
});

test("CommonJS code can require it", async () => {
  const script = `const { Memory } = require("memorbit"); console.log(typeof Memory)`;
  const { stdout } = await promisify(execFile)(process.execPath, ["-e", script], { cwd: root });
  assert.equal(stdout.trim(), "function");
});

test("worker threads can use it and stop", async () => {
  const script = `
    import { parentPort } from "node:worker_threads";
    import { Memory } from ${JSON.stringify(import.meta.resolve("memorbit"))};
    const memory = new Memory({ embedder: async () => [1] });
    parentPort.postMessage((await memory.add("x", { userId: "sam" })).text);
  `;
  for (let i = 0; i < 3; i++) {
    const worker = new Worker(new URL(`data:text/javascript,${encodeURIComponent(script)}`));
    const messages: unknown[] = [];
    worker.on("message", (message) => messages.push(message));
    const code = await new Promise((resolve, reject) => worker.on("exit", resolve).on("error", reject));
    assert.deepEqual([messages, code], [["x"], 0]);
  }
});

test("the version is the same as in Rust and Python", () => {
  const read = (name: string) => readFileSync(join(root, name), "utf8");
  const { version } = JSON.parse(read("package.json")) as { version: string };
  assert.equal(/^version = "(.+)"$/m.exec(read("Cargo.toml"))?.[1], version);
});

test("an unknown embedder is refused", () => {
  assert.throws(() => new Memory({ embedder: "openai" as "local" }), InvalidError);
  assert.throws(() => new Memory({ embedder: "local", embeddingModel: "x" }), InvalidError);
});

const skip = process.env.MEMORBIT_TEST_LOCAL_MODEL
  ? false
  : "set MEMORBIT_TEST_LOCAL_MODEL=1 to download the local model, 57 MB, and run this";

test("the local model finds meaning, also in older memories", { skip }, async () => {
  assert.match(await downloadModel(), /bekko/);
  const store = new InMemoryStore();
  const before = new Memory({ store });
  for (const text of ["Drives a Tesla", "Works at Acme", "Wears glasses"]) {
    await before.add(text, sam);
  }
  const memory = new Memory({ store, embedder: "local" });
  assert.equal(await memory.embedMissing(), 3);
  assert.equal(await memory.embedMissing(), 0);
  const [best] = await memory.search("Which car do I own?", sam);
  assert.equal(best?.record.text, "Drives a Tesla");
  assert.equal(best.record.version, 1);
  assert.equal(best.record.embedding?.length, 256);
});
