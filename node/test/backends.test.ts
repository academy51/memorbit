// The shared contract. Every test here runs against every backend. On its own this
// covers in-memory and SQLite storage. tests/test_node.py runs it for each database
// server, with a throwaway database.
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";

import {
  InMemoryStore,
  InvalidError,
  Memory,
  MongoDBStore,
  MySQLStore,
  PostgresStore,
  RedisStore,
  SQLiteStore,
  StorageError,
  type SearchResult,
  type Store,
} from "memorbit";

const folder = mkdtempSync(join(tmpdir(), "memorbit-"));
after(() => rmSync(folder, { recursive: true, force: true }));

const {
  MEMORBIT_TEST_NODE_STORE: server,
  MEMORBIT_TEST_NODE_URL: url = "",
  MEMORBIT_TEST_NODE_PREFIX: keyPrefix,
} = process.env;
const servers: Record<string, (url: string) => Promise<Store>> = {
  postgres: (url) => PostgresStore.connect(url),
  mysql: (url) => MySQLStore.connect(url),
  redis: (url) => RedisStore.connect(url, { keyPrefix }),
  mongodb: (url) => MongoDBStore.connect(url),
};
const backends: Record<string, () => Promise<Store>> = server
  ? { [server]: () => servers[server]!(url) }
  : {
      "in memory": async () => new InMemoryStore(),
      SQLite: () => SQLiteStore.open(join(folder, "memory.db")),
    };

/** A toy embedder with two meanings: food and travel. */
function embedder(text: string): number[] {
  const words = text.toLowerCase().split(" ");
  const about = (topic: string[]) => words.filter((word) => topic.includes(word)).length + 0.1;
  return [about(["pizza", "eat", "dinner", "sushi"]), about(["flight", "paris", "trip"])];
}

const texts = (found: SearchResult[]) => found.map((result) => result.record.text);

for (const [name, open] of Object.entries(backends)) {
  describe(name, () => {
    let store: Store;
    let memory: Memory;
    before(async () => {
      store = await open();
      memory = new Memory({ store });
    });
    after(() => store.close());
    // The tests share a store, so each has users of its own.
    const user = () => ({ userId: randomUUID() });

    test("add then get returns an equal record", async () => {
      const agent = { ...user(), agentId: "support" };
      const metadata = { nested: { list: [1, 2.5, null, "é"] }, z: true, a: false };
      const start = Date.now();
      const added = await memory.add("Allergic to peanuts 🥜", { ...agent, metadata });
      assert.deepEqual(await memory.get(added.id, agent), added);
      assert.deepEqual({ ...added, id: 0, createdAt: 0, updatedAt: 0, validFrom: 0 }, {
        id: 0,
        text: "Allergic to peanuts 🥜",
        source: null,
        userId: agent.userId,
        agentId: "support",
        space: null,
        createdAt: 0,
        updatedAt: 0,
        metadata,
        embedding: null,
        version: 1,
        validFrom: 0,
        validTo: null,
        expiresAt: null,
      });
      assert.deepEqual(Object.keys(added.metadata), ["nested", "z", "a"]);
      assert(added.createdAt.getTime() >= start - 1 && added.createdAt.getTime() <= Date.now() + 1);
    });

    test("users and agents see only what is theirs", async () => {
      const [sam, eve] = [user(), user()];
      const shared = await memory.add("Lives in Oslo", sam);
      const own = await memory.add("Prefers short answers", { ...sam, agentId: "support" });
      for (const other of [eve, { ...eve, agentId: "support" }]) {
        assert.equal(await memory.get(shared.id, other), null);
        assert.equal(await memory.update(shared.id, { ...other, text: "x" }), null);
        assert.equal(await memory.forget(shared.id, other), false);
        assert.deepEqual(await memory.recent(other), []);
        assert.deepEqual(await memory.history(shared.id, other), []);
        assert.deepEqual(await memory.search("Oslo", other), []);
      }
      assert.deepEqual(await memory.recent(sam), [shared]);
      assert.deepEqual(await memory.recent({ ...sam, agentId: null }), [shared]);
      assert.deepEqual(await memory.recent({ ...sam, agentId: "sales" }), [shared]);
      assert.deepEqual(await memory.recent({ ...sam, agentId: "support" }), [own, shared]);
    });

    test("search ranks by words and limits", async () => {
      const sam = user();
      for (const text of ["Has a cat", "Rex is a brown dog", "The dog eats dog food"]) {
        await memory.add(text, sam);
      }
      const found = await memory.search("dog food", sam);
      assert.deepEqual(texts(found), ["The dog eats dog food", "Rex is a brown dog"]);
      assert(found[0]!.score > found[1]!.score);
      assert.equal((await memory.search("dog food", { ...sam, limit: 1 })).length, 1);
      assert.equal((await memory.recent({ ...sam, limit: 2 })).length, 2);
      assert.deepEqual(await memory.search("  ", sam), []);
    });

    test("an update keeps the old text as history", async () => {
      const sam = user();
      const old = await memory.add("Works at Acme", { ...sam, metadata: { k: 1 } });
      const current = await memory.update(old.id, { ...sam, text: "Works at Globex" });
      assert(current);
      assert.deepEqual([current.id, current.version, current.metadata], [old.id, 2, { k: 1 }]);
      assert.deepEqual(await memory.history(old.id, sam), [
        current,
        { ...old, validTo: current.validFrom },
      ]);
      const changed = await memory.update(old.id, { ...sam, metadata: {} });
      assert.deepEqual([changed?.version, changed?.metadata], [2, {}]);
      assert.equal((await memory.history(old.id, sam)).length, 2);
    });

    test("embedMissing includes memories saved without an embedder", async () => {
      const sam = user();
      const old = await memory.add("Loves sushi", sam);
      const other = new Memory({ store, embedder, embeddingModel: "toy" });
      assert.deepEqual(await other.search("dinner", sam), []);
      assert((await other.embedMissing()) >= 1);
      const [found] = await other.search("dinner", sam);
      assert.deepEqual({ ...found?.record, embedding: null }, old);
      assert.equal(await other.embedMissing(), 0);
    });

    test("a search as of a past date finds what was known then", async () => {
      const sam = user();
      const old = await memory.add("Works at Acme", sam);
      await sleep(5); // Dates have no microseconds.
      const current = await memory.update(old.id, { ...sam, text: "Works at Globex" });
      assert(current);
      const then = async (query: string, asOf: Date) =>
        (await memory.search(query, { ...sam, asOf })).map((found) => found.record);
      assert.deepEqual(await then("works", old.createdAt), [{ ...old, validTo: current.validFrom }]);
      assert.deepEqual(await then("works", current.validFrom), [current]);
      assert.deepEqual(await then("Acme", current.validFrom), []);
      assert.deepEqual(await then("works", new Date(old.createdAt.getTime() - 1)), []);
      await memory.forget(old.id, sam);
      assert.deepEqual(await then("works", old.createdAt), []);
    });

    test("forgetting deletes for good", async () => {
      const sam = user();
      const agent = { ...sam, agentId: "support" };
      const [one] = [await memory.add("One", sam), await memory.add("Two", sam)];
      await memory.add("Three", agent);
      assert.equal(await memory.forget(one.id, sam), true);
      assert.deepEqual(await memory.history(one.id, sam), []);
      assert.equal(await memory.forgetAgent(agent), 1);
      assert.deepEqual((await memory.recent(agent)).map((record) => record.text), ["Two"]);
      assert.equal(await memory.forgetUser(sam), 1);
      assert.deepEqual(await memory.recent(agent), []);
    });

    test("an expired memory is hidden until it is deleted", async () => {
      const sam = user();
      const expiresAt = new Date(Date.now() + 700);
      const trip = await memory.add("In Paris", { ...sam, expiresAt });
      const kept = await memory.add("In Oslo", { ...sam, expiresAt });
      assert.deepEqual(trip.expiresAt, expiresAt);
      // Leaving it out keeps it, and null clears it.
      assert.deepEqual((await memory.update(trip.id, { ...sam, text: "In Rome" }))?.expiresAt, expiresAt);
      assert.equal((await memory.update(kept.id, { ...sam, expiresAt: null }))?.expiresAt, null);
      await sleep(expiresAt.getTime() - Date.now() + 50);
      assert.deepEqual((await memory.recent(sam)).map((record) => record.id), [kept.id]);
      assert.equal((await memory.history(trip.id, sam)).length, 2);
      assert.equal(await memory.forgetExpired(), 1);
      assert.deepEqual(await memory.history(trip.id, sam), []);
    });

    test("expired memories are deleted without asking", async () => {
      const sam = user();
      const trip = await memory.add("In Paris", { ...sam, expiresAt: new Date(Date.now() + 700) });
      await sleep(750);
      for (const keepExpired of [null, 60_000, Infinity]) {
        assert.deepEqual(await new Memory({ store, keepExpired }).recent(sam), []);
        assert.equal((await memory.history(trip.id, sam)).length, 1);
      }
      assert.deepEqual(await new Memory({ store }).recent(sam), []);
      assert.deepEqual(await memory.history(trip.id, sam), []);
    });

    test("your own id is used and never overwrites", async () => {
      const [sam, eve] = [user(), user()];
      const id = randomUUID();
      const added = await memory.add("Mine", { ...sam, id });
      assert.equal(added.id, id.replaceAll("-", ""));
      await assert.rejects(memory.add("Theirs", { ...eve, id }), StorageError);
      await assert.rejects(memory.add("Bad", { ...sam, id: "7" }), InvalidError);
    });

    test("many calls at once lose nothing", async () => {
      const sam = user();
      const fact = await memory.add("0", sam);
      const numbers = Array.from({ length: 60 }, (_, i) => i + 1);
      await Promise.all(
        numbers.map((i) =>
          i % 3 ? memory.add(`Fact ${i}`, sam) : memory.update(fact.id, { ...sam, text: `${i}` }),
        ),
      );
      assert.equal((await memory.recent(sam)).length, 41);
      const versions = (await memory.history(fact.id, sam)).map((record) => record.version);
      assert.deepEqual(versions, Array.from({ length: 21 }, (_, i) => 21 - i));
    });

    // Last, because from here on the store holds embeddings.
    test("an embedder finds meaning, and another model is refused", async () => {
      const sam = user();
      const smart = new Memory({ store, embedder, embeddingModel: "toy", keepSources: true });
      const added = await smart.add("Loves sushi", { ...sam, source: "Sushi! I love it" });
      await smart.add("Paris in May", sam);
      assert.deepEqual(added.embedding, Float32Array.from(embedder("Loves sushi")));
      assert.deepEqual(await smart.get(added.id, sam), added);
      assert.equal(added.source, "Sushi! I love it");
      assert.equal(texts(await smart.search("dinner", sam))[0], "Loves sushi");
      const other = new Memory({ store, embedder, embeddingModel: "other" });
      await assert.rejects(other.add("x", sam), InvalidError);
    });
  });
}
