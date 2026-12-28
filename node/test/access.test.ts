// The access check and shared spaces.
import assert from "node:assert/strict";
import { test } from "node:test";

import { type Access, type AccessCheck, AccessDeniedError, InMemoryStore, InvalidError, Memory } from "memorbit";

const editors = new Set(["ann"]);
const teams: AccessCheck = ({ userId, action, space }) =>
  space === null || (space === "payments" && (action === "read" || editors.has(userId)));

const ann = { userId: "ann", space: "payments" };
const sam = { userId: "sam", space: "payments" };

test("a space is shared by those whom the check allows", async () => {
  const memory = new Memory({ access: teams });
  const added = await memory.add("Deploys are on Tuesdays", ann);
  assert.equal(added.space, "payments");
  await memory.add("Likes tea", { userId: "sam" });

  const found = await memory.search("deploys", sam);
  assert.deepEqual(found.map(({ record }) => record.text), ["Deploys are on Tuesdays"]);
  assert.equal((await memory.recent({ userId: "sam" }))[0]?.space, null);
  await assert.rejects(memory.update(added.id, { ...sam, text: "x" }), AccessDeniedError);
  await assert.rejects(memory.forget(added.id, sam), AccessDeniedError);
  await assert.rejects(memory.forgetSpace(sam), AccessDeniedError);
  await assert.rejects(memory.recent({ userId: "sam", space: "sales" }), {
    name: "AccessDeniedError",
    message: '"sam" may not read memories in the space "sales"',
  });

  await memory.add("Agent note", { ...ann, agentId: "a" });
  assert.equal(await memory.forgetAgent({ ...ann, agentId: "a" }), 1);
  assert.equal(await memory.forgetUser({ userId: "ann" }), 0);
  assert.equal(await memory.forgetSpace(ann), 1);
  assert.equal((await memory.recent({ userId: "sam" })).length, 1);
});

test("the check gets the whole question", async () => {
  const asked: Access[] = [];
  const memory = new Memory({
    access: async (access) => {
      asked.push(access);
      return true;
    },
  });
  await memory.recent({ userId: "sam" });
  await memory.add("x", { ...ann, agentId: "a" });
  assert.deepEqual(asked, [
    { userId: "sam", action: "read", space: null, agentId: null },
    { userId: "ann", action: "write", space: "payments", agentId: "a" },
  ]);
});

test("a check that fails or gives no clear answer denies", async () => {
  const store = new InMemoryStore();
  await new Memory({ store }).add("secret", { userId: "sam" });
  const broken: [unknown, RegExp][] = [
    [() => { throw new Error("server is down"); }, /server is down/],
    [async () => { throw new Error("server is down"); }, /server is down/],
    [() => undefined, /must return true or false, not undefined/],
    [() => ({ allowed: false }), /must return true or false/],
    [() => 1, /must return true or false/],
  ];
  for (const [access, reason] of broken) {
    const memory = new Memory({ store, access: access as AccessCheck });
    await assert.rejects(memory.recent({ userId: "sam" }), (error: Error) => {
      assert.ok(error instanceof AccessDeniedError);
      assert.match(error.message, reason);
      return true;
    });
  }
});

test("a space needs a check, and no user can pass for one", async () => {
  const store = new InMemoryStore();
  const { userId } = await new Memory({ store, access: () => true }).add("secret", ann);
  const memory = new Memory({ store });
  await assert.rejects(memory.recent(ann), InvalidError);
  await assert.rejects(memory.recent({ userId }), InvalidError);
  await assert.rejects(memory.forgetUser({ userId }), InvalidError);
  await assert.rejects(memory.forgetUser(ann), InvalidError);
  assert.throws(() => new Memory({ access: "yes" as unknown as AccessCheck }), InvalidError);
});
