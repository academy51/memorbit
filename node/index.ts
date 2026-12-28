/**
 * Long-term memory for AI agents and chat agents, with pluggable storage.
 *
 * ```ts
 * import { Memory } from "memorbit";
 *
 * const memory = new Memory();
 * await memory.add("Allergic to peanuts", { userId: "sam" });
 * const found = await memory.search("Any peanuts in this?", { userId: "sam" });
 * found[0]?.record.text; // "Allergic to peanuts"
 * ```
 *
 * @module
 */
import { createRequire } from "node:module";

const native = createRequire(import.meta.url)("./memorbit.node") as Native;

/**
 * Whose memories a call may touch.
 *
 * With an agentId, that is the agent's own memories and the user's shared ones.
 * Without it, only the shared ones. The ids are trusted as given, so take userId
 * from your login session, not from the model or the request body.
 */
export interface Scope {
  userId: string;
  agentId?: string | null | undefined;
  /**
   * Use the memories of this shared space, such as a team, instead of the user's own.
   * userId is then who asks. Needs {@link MemoryOptions.access}.
   */
  space?: string | null | undefined;
}

/** What someone wants to do, as an {@link AccessCheck} gets it. */
export interface Access {
  /** Who asks. */
  userId: string;
  /** A call that does several things asks about each: update needs read and write. */
  action: "read" | "write" | "delete";
  /** The shared space they want to use, or null for their own memories. */
  space: string | null;
  agentId: string | null;
}

/** Returns true to allow something. Anything else, or an error, denies it. */
export type AccessCheck = (access: Access) => boolean | Promise<boolean>;

/** Anything that JSON can hold. */
export type Metadata = Record<string, unknown>;

/**
 * One version of a memory. The id stays the same when the text changes, and
 * version goes up by one.
 *
 * This is a copy: changing it does not change what is stored.
 */
export interface MemoryRecord {
  id: string;
  text: string;
  /** The original message, if it was kept. */
  source: string | null;
  userId: string;
  /** Null when all the user's agents share this memory. */
  agentId: string | null;
  /**
   * The shared space that the memory belongs to. Null if it is a user's own. In a space,
   * userId is a name that memorbit made for the space.
   */
  space: string | null;
  createdAt: Date;
  updatedAt: Date;
  metadata: Metadata;
  embedding: Float32Array | null;
  version: number;
  /** When this text was saved. */
  validFrom: Date;
  /** When newer text replaced it. Null for the current version. */
  validTo: Date | null;
  /** When this memory stops being found. Null for never, and for replaced versions. */
  expiresAt: Date | null;
}

export interface SearchResult {
  record: MemoryRecord;
  score: number;
}

/**
 * A fact that the model proposed and that was not saved.
 *
 * - `already_known`: a memory already says this.
 * - `not_said_by_user`: the quote that should back it is not in the user's messages.
 * - `secret`: it looks like a password, a key or a card number.
 * - `unclear`: the model's answer about this fact made no sense.
 */
export interface Skipped {
  text: string;
  reason: "already_known" | "not_said_by_user" | "secret" | "unclear";
}

/** What {@link Memory.learn} did. The old text of updated memories is in their history. */
export interface Learned {
  added: MemoryRecord[];
  updated: MemoryRecord[];
  skipped: Skipped[];
}

/** Several memories that became one. `removed` holds the others as they were. */
export interface Merged {
  kept: MemoryRecord;
  removed: MemoryRecord[];
}

/**
 * A message as chat APIs have them. Content is a string, or a list of parts, of
 * which only those with a text count.
 */
export interface Message {
  role: string;
  content?: string | readonly (string | object)[] | null | undefined;
}

/** Turns text into a vector, usually by calling an embedding model. */
export type Embedder = (text: string) => Iterable<number> | Promise<Iterable<number>>;

/** Sends a prompt to a language model and returns its answer. Any model will do. */
export type Model = (prompt: string) => string | Promise<string>;

export interface MemoryOptions {
  /** Where to keep memories. Without it, they stay in this process. */
  store?: Store | undefined;
  /**
   * Search by meaning as well as by keyword.
   *
   * "local" uses a small model that runs in this process and knows 40 languages. It is
   * downloaded when it is first needed, once per computer (57 MB), and your texts stay
   * on this computer. Or pass a function that calls a model of your own. If the store
   * already holds memories, call {@link Memory.embedMissing} once.
   */
  embedder?: Embedder | "local" | undefined;
  /** Names the model behind the embedder, so that the store refuses another one. */
  embeddingModel?: string | undefined;
  /** Used by {@link Memory.learn}, and by {@link Memory.mergeDuplicates} if you ask it to. */
  model?: Model | undefined;
  /**
   * Asked before every call for a user, also about their own memories. If it returns
   * false or fails, the call fails with an {@link AccessDeniedError}. forgetExpired and
   * embedMissing are for no one user, so they don't ask.
   *
   * With it, users can share memories in a {@link Scope.space}.
   */
  access?: AccessCheck | undefined;
  /**
   * Keep the original messages passed as `source`. Off by default, because messages
   * can hold more personal data than facts do.
   */
  keepSources?: boolean | undefined;
  /**
   * How long expired memories stay in the database, hidden, in milliseconds. 0 by
   * default. The first call and then one call an hour also delete, for every user,
   * what expired longer ago than that. If that fails, the call itself still succeeds.
   * With null they stay until you call {@link Memory.forgetExpired}.
   */
  keepExpired?: number | null | undefined;
  /** How many calls may run at once. The others wait. 16 by default. */
  maxThreads?: number | undefined;
}

export interface AddOptions extends Scope {
  metadata?: Metadata | undefined;
  /** The original message. Dropped unless `keepSources` is on. */
  source?: string | undefined;
  /**
   * A UUID of your own that is new to the whole store, not only to this user.
   * Random by default. The record holds it without hyphens.
   */
  id?: string | undefined;
  /**
   * From then on the memory is no longer found, and it is deleted soon after, as
   * {@link MemoryOptions.keepExpired} says.
   */
  expiresAt?: Date | null | undefined;
}

export interface UpdateOptions extends Scope {
  text?: string | undefined;
  /** Replaces all the metadata. The old metadata is not kept. */
  metadata?: Metadata | undefined;
  /** The original message the new text came from. */
  source?: string | undefined;
  /** Null makes the memory last. */
  expiresAt?: Date | null | undefined;
}

export interface LearnOptions extends Scope {
  /** For new memories. */
  metadata?: Metadata | undefined;
  /** Added to the prompt, such as "Only save food preferences". */
  instructions?: string | undefined;
}

/** Something passed to memorbit cannot be used, such as an empty userId. */
export class InvalidError extends Error {
  override name = "InvalidError";
}

/**
 * The access check said no, or it failed. The message then says why. Nothing was read or
 * changed.
 */
export class AccessDeniedError extends Error {
  override name = "AccessDeniedError";
}

/** The database failed. */
export class StorageError extends Error {
  override name = "StorageError";
}

/**
 * The language model's answer cannot be used, or the local embedding model cannot be
 * downloaded. Nothing was saved.
 */
export class ModelError extends Error {
  override name = "ModelError";
}

/**
 * Downloads the local embedding model, 57 MB, unless it is already there. Returns its
 * folder.
 *
 * `new Memory({ embedder: "local" })` does this when it first needs the model. Call it
 * yourself to do that ahead of time, for example while building a container image.
 *
 * The folder is in the user's cache folder. To choose another, set the environment
 * variable `MEMORBIT_MODELS`. A copy of the folder works on any computer.
 */
export async function downloadModel(): Promise<string> {
  return call(() => native.downloadModel());
}

const connections = new WeakMap<Store, NativeStore>();

/** A built-in storage backend. Several memories can share one. */
export abstract class Store {
  /** @internal */
  constructor(connection: NativeStore) {
    connections.set(this, connection);
  }

  /** Closes the connections. Calls that are already running still finish. */
  async close(): Promise<void> {
    await connectionOf(this).close();
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}

/** Keeps memories in this process. They are gone when it ends. */
export class InMemoryStore extends Store {
  constructor() {
    super(native.Store.inMemory());
  }
}

/** Keeps memories in one SQLite file, which several processes can share. */
export class SQLiteStore extends Store {
  /** Creates the tables, or upgrades them if they are from an older version. */
  static async open(path: string): Promise<SQLiteStore> {
    return new SQLiteStore(await call(() => native.Store.sqlite(string("path", path))));
  }
}

export interface SqlOptions {
  /** 10 by default. */
  maxConnections?: number | undefined;
  /**
   * Pass false if the database user may not create or change tables. Tables that
   * need an upgrade are then an error.
   */
  createTable?: boolean | undefined;
  /** The path of a PEM file, to check the server's certificate. */
  sslRootCert?: string | undefined;
}

/** Keeps memories in Postgres, including hosted Postgres such as Supabase. */
export class PostgresStore extends Store {
  /** Creates the tables, or upgrades them if they are from an older version. */
  static async connect(url: string, options: SqlOptions = {}): Promise<PostgresStore> {
    const { maxConnections = 10, createTable = true, sslRootCert } = options;
    return new PostgresStore(
      await call(() =>
        native.Store.postgres(string("url", url), count("maxConnections", maxConnections), createTable, sslRootCert),
      ),
    );
  }
}

/** Keeps memories in MySQL 8.0.17 or newer, or in MariaDB. */
export class MySQLStore extends Store {
  /**
   * The url looks like `mysql://user:password@host:3306/database`. Creates the
   * tables, or upgrades them if they are from an older version.
   */
  static async connect(url: string, options: SqlOptions = {}): Promise<MySQLStore> {
    const { maxConnections = 10, createTable = true, sslRootCert } = options;
    return new MySQLStore(
      await call(() =>
        native.Store.mysql(string("url", url), count("maxConnections", maxConnections), createTable, sslRootCert),
      ),
    );
  }
}

export interface RedisOptions {
  /** 10 by default. */
  maxConnections?: number | undefined;
  /** Give each store on one server its own. "memorbit" by default. */
  keyPrefix?: string | undefined;
  /** The path of a PEM file, to trust your own certificate authority. */
  sslRootCert?: string | undefined;
}

/**
 * Keeps memories in Redis or Valkey. Whether they survive a restart depends on the
 * server's persistence settings.
 */
export class RedisStore extends Store {
  /** The url looks like `redis://:password@host:6379/0`, or `rediss://` to encrypt. */
  static async connect(url: string, options: RedisOptions = {}): Promise<RedisStore> {
    const { maxConnections = 10, keyPrefix = "memorbit", sslRootCert } = options;
    return new RedisStore(
      await call(() =>
        native.Store.redis(string("url", url), count("maxConnections", maxConnections), keyPrefix, sslRootCert),
      ),
    );
  }
}

export interface MongoDBOptions {
  /** 10 by default. */
  maxConnections?: number | undefined;
  /** Pass false if the indexes exist and the database user may not create them. */
  createIndex?: boolean | undefined;
}

/** Keeps memories in MongoDB, including MongoDB Atlas. */
export class MongoDBStore extends Store {
  /** The url must name the database, as in `mongodb://user:password@host:27017/database`. */
  static async connect(url: string, options: MongoDBOptions = {}): Promise<MongoDBStore> {
    const { maxConnections = 10, createIndex = true } = options;
    return new MongoDBStore(
      await call(() =>
        native.Store.mongodb(string("url", url), count("maxConnections", maxConnections), createIndex),
      ),
    );
  }
}

/**
 * Long-term memory for agents, scoped by user and, optionally, by agent.
 *
 * Calls run on other threads, so they don't hold up your server. Create it once,
 * when your app starts.
 */
export class Memory {
  readonly #store: Store;
  readonly #native: NativeMemory;

  constructor(options: MemoryOptions = {}) {
    const { store = new InMemoryStore(), embedder, model, access, keepSources = false, keepExpired = 0 } = options;
    const connection = connectionOf(store);
    const isLocal = embedder === "local";
    if (typeof embedder === "string" && !isLocal) {
      throw new InvalidError(`embedder must be "local" or a function, not "${String(embedder)}"`);
    }
    if (isLocal && options.embeddingModel !== undefined) {
      throw new InvalidError("the local embedder names its own embeddingModel");
    }
    // These run for native code, which expects a promise and never looks inside.
    const embed =
      typeof embedder === "function"
        ? async (text: string) => Float32Array.from(await embedder(text))
        : undefined;
    const ask =
      model &&
      (async (prompt: string) => {
        const answer: unknown = await model(prompt);
        if (typeof answer !== "string") {
          throw new TypeError(`model must return its answer as a string, not ${kind(answer)}`);
        }
        return answer;
      });
    const allows =
      access &&
      (async (asked: string) => {
        const answer: unknown = await access(JSON.parse(asked) as Access);
        if (typeof answer !== "boolean") {
          throw new TypeError(`the access check must return true or false, not ${kind(answer)}`);
        }
        return answer;
      });
    if (access !== undefined && typeof access !== "function") {
      throw new InvalidError(`access must be a function, not ${kind(access)}`);
    }
    if (keepExpired !== null && !(typeof keepExpired === "number" && keepExpired >= 0)) {
      throw new InvalidError("keepExpired must be null, or milliseconds that are not negative");
    }
    const maxThreads = count("maxThreads", options.maxThreads ?? 16);
    this.#store = store;
    this.#native = new native.Memory(
      connection,
      keepSources,
      keepExpired,
      maxThreads,
      embed,
      isLocal,
      options.embeddingModel,
      ask,
      allows,
    );
  }

  /** Stores a memory. Without agentId, all of the user's agents share it. */
  async add(text: string, options: AddOptions): Promise<MemoryRecord> {
    const { metadata, source, id, expiresAt } = options;
    return toRecord(
      await call(() =>
        this.#native.add(string("text", text), scope(options), json(metadata), source, id, time("expiresAt", expiresAt)),
      ),
    );
  }

  /**
   * Picks out what the user said about themselves and saves what is new.
   *
   * Takes a string from the user, or messages as chat APIs have them. Only those
   * with the role "user" count as said by the user. The others help the model
   * understand them.
   *
   * The model is asked for facts, a second time if it finds none, and then to
   * compare them with what is saved. A fact is saved only if the user's own words
   * back it. One that is known is skipped. One that makes a memory out of date
   * updates that memory, and the old text stays in its history. Nothing is deleted.
   *
   * With an agentId, new facts belong to that agent, and memories shared by all the
   * user's agents are read but not changed. A fact that is only true for a time,
   * such as a trip, gets an expiresAt.
   *
   * If this fails before storage is reached, nothing was saved. It is safe to call
   * it again, because facts that were saved are then known.
   */
  async learn(messages: string | Iterable<Message>, options: LearnOptions): Promise<Learned> {
    const { metadata, instructions } = options;
    const conversation =
      typeof messages === "string" ? [{ role: "user", text: messages }] : Array.from(messages, toMessage);
    const learned = await call(() =>
      this.#native.learn(conversation, scope(options), json(metadata), instructions),
    );
    return {
      added: learned.added.map(toRecord),
      updated: learned.updated.map(toRecord),
      skipped: learned.skipped,
    };
  }

  /**
   * Turns memories that say the same thing into one, and returns what was done.
   *
   * It compares texts, ignoring case, spacing and a final full stop. With useModel
   * it also asks the model which memories mean the same in other words. Their texts
   * stay in the history of the memory that is kept.
   *
   * A memory stays if it has a history of its own, or metadata that the kept one
   * lacks, or if it would last longer. With an agentId, only that agent's own
   * memories are merged.
   */
  async mergeDuplicates(options: Scope & { useModel?: boolean | undefined }): Promise<Merged[]> {
    const merged = await call(() =>
      this.#native.mergeDuplicates(scope(options), options.useModel ?? false),
    );
    return merged.map(({ kept, removed }) => ({ kept: toRecord(kept), removed: removed.map(toRecord) }));
  }

  /**
   * Returns the memories that best match the query, highest score first. 5 by default.
   *
   * With asOf, a time in the past, this searches what was known then: each memory with
   * the text it had, and none that was added later. A text that has been replaced since
   * comes with its validTo. Memories that were forgotten or have expired since are not
   * found.
   */
  async search(
    query: string,
    options: Scope & { limit?: number | undefined; asOf?: Date | undefined },
  ): Promise<SearchResult[]> {
    const { limit = 5, asOf } = options;
    const found = await call(() =>
      this.#native.search(
        string("query", query),
        scope(options),
        count("limit", limit),
        time("asOf", asOf),
      ),
    );
    return found.map(({ record, score }) => ({ record: toRecord(record), score }));
  }

  /** Returns null if the memory is not in scope. */
  async get(id: string, options: Scope): Promise<MemoryRecord | null> {
    const record = await call(() => this.#native.get(string("id", id), scope(options)));
    return record && toRecord(record);
  }

  /** Returns memories newest first, all of them unless you pass a limit. */
  async recent(options: Scope & { limit?: number | undefined }): Promise<MemoryRecord[]> {
    const { limit } = options;
    const records = await call(() =>
      this.#native.recent(scope(options), limit === undefined ? limit : count("limit", limit)),
    );
    return records.map(toRecord);
  }

  /** Returns every version of a memory, newest first. The first is the current one. */
  async history(id: string, options: Scope): Promise<MemoryRecord[]> {
    const versions = await call(() => this.#native.history(string("id", id), scope(options)));
    return versions.map(toRecord);
  }

  /**
   * Changes what you pass and keeps the rest. Returns null if not in scope.
   *
   * New text keeps the old version in the history.
   */
  async update(id: string, options: UpdateOptions): Promise<MemoryRecord | null> {
    const { text, metadata, source, expiresAt } = options;
    const record = await call(() =>
      this.#native.update(
        string("id", id),
        scope(options),
        text,
        json(metadata),
        source,
        expiresAt === undefined,
        time("expiresAt", expiresAt),
      ),
    );
    return record && toRecord(record);
  }

  /** Permanently deletes one memory and its history. Returns whether it was in scope. */
  async forget(id: string, options: Scope): Promise<boolean> {
    return call(() => this.#native.forget(string("id", id), scope(options)));
  }

  /** Permanently deletes one agent's own memories of a user, keeping shared ones. */
  async forgetAgent(options: Scope & { agentId: string }): Promise<number> {
    string("agentId", options.agentId);
    return call(() => this.#native.forgetAgent(scope(options)));
  }

  /**
   * Permanently deletes all of a user's own memories, across all agents. What they added
   * to spaces stays.
   */
  async forgetUser(options: { userId: string }): Promise<number> {
    // Someone who passes an agent here means forgetAgent, and would lose the rest.
    if ("agentId" in options) {
      throw new InvalidError("forgetUser deletes the memories of all agents; use forgetAgent for one");
    }
    if ("space" in options) {
      throw new InvalidError("forgetUser deletes a user's own memories; use forgetSpace for a space");
    }
    return call(() => this.#native.forgetUser(string("userId", options.userId)));
  }

  /** Permanently deletes everything in a space, across all agents. userId is who asks. */
  async forgetSpace(options: { space: string; userId: string }): Promise<number> {
    if ("agentId" in options) {
      throw new InvalidError("forgetSpace deletes the memories of all agents; use forgetAgent for one");
    }
    const { space, userId } = options;
    return call(() => this.#native.forgetSpace(string("space", space), string("userId", userId)));
  }

  /**
   * Permanently deletes every user's expired memories with their history now, and
   * returns how many there were. Other calls do this too, once an hour, unless
   * {@link MemoryOptions.keepExpired} says otherwise.
   */
  async forgetExpired(): Promise<number> {
    return call(() => this.#native.forgetExpired());
  }

  /**
   * Embeds the memories of all users that were saved without an embedder, so that
   * searches find them by meaning too. Returns how many there were.
   *
   * Call it once after you add an embedder to a store that is already in use. Other
   * calls can go on meanwhile. If it stops halfway, call it again: it goes on with
   * what is left. Old versions in the history stay as they are.
   */
  async embedMissing(): Promise<number> {
    return call(() => this.#native.embedMissing());
  }

  /** Closes the store, also for other memories that share it. */
  async close(): Promise<void> {
    await this.#store.close();
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}

function connectionOf(store: Store): NativeStore {
  const connection = connections.get(store);
  if (!connection) {
    throw new InvalidError(`store must be one of memorbit's stores, not ${kind(store)}`);
  }
  return connection;
}

/** Runs native code, and gives its errors a class and the names used here. */
async function call<T>(run: () => Promise<T>): Promise<T> {
  try {
    return await run();
  } catch (error) {
    const [, name, message] =
      (error instanceof Error && /^memorbit:(\w+):(.*)$/s.exec(error.message)) || [];
    switch (name) {
      case "InvalidError":
        throw new InvalidError(camelCase(message));
      case "StorageError":
        throw new StorageError(message);
      case "AccessDeniedError":
        throw new AccessDeniedError(message);
      case "ModelError":
        throw new ModelError(message);
      default:
        throw error;
    }
  }
}

function camelCase(message = ""): string {
  return message.replace(/\b(user_id|agent_id|expires_at|embedding_model|use_model)\b/g, (name) =>
    name.replace(/_(\w)/, (_, letter: string) => letter.toUpperCase()),
  );
}

// JavaScript callers have no types to stop them, and a missing user must never
// turn into a user called "undefined".
function string(name: string, value: unknown): string {
  if (typeof value !== "string") {
    throw new InvalidError(`${name} must be a string, not ${kind(value)}`);
  }
  return value;
}

function scope({ userId, agentId, space }: Scope): Scope {
  return {
    userId: string("userId", userId),
    agentId: agentId == null ? undefined : string("agentId", agentId),
    space: space == null ? undefined : string("space", space),
  };
}

function count(name: string, value: number): number {
  if (!Number.isInteger(value) || value < 1 || value > 0xffffffff) {
    throw new InvalidError(`${name} must be a whole number of at least 1`);
  }
  return value;
}

function time(name: string, value: Date | null | undefined): number | undefined {
  if (value == null) return undefined;
  if (!(value instanceof Date) || Number.isNaN(value.getTime())) {
    throw new InvalidError(`${name} must be a valid Date`);
  }
  return value.getTime();
}

function json(metadata: Metadata | undefined): string | undefined {
  if (metadata === undefined) return undefined;
  if (typeof metadata !== "object" || metadata === null || Array.isArray(metadata)) {
    throw new InvalidError(`metadata must be an object, not ${kind(metadata)}`);
  }
  return JSON.stringify(metadata);
}

function kind(value: unknown): string {
  if (value === null) return "null";
  return typeof value === "object" ? (value.constructor?.name ?? "object") : typeof value;
}

function toMessage({ role, content }: Message): NativeMessage {
  const parts = typeof content === "string" ? [content] : (content ?? []);
  const texts = Array.from(parts, (part) => {
    if (typeof part === "string") return part;
    return "text" in part && typeof part.text === "string" ? part.text : undefined;
  });
  return { role: string("role", role), text: texts.filter((text) => text !== undefined).join("\n") };
}

function toRecord(record: NativeRecord): MemoryRecord {
  const { id, text, source, userId, agentId, space, createdAt, updatedAt } = record;
  const { metadata, embedding, version, validFrom, validTo, expiresAt } = record;
  return {
    id,
    text,
    source: source ?? null,
    userId,
    agentId: agentId ?? null,
    space: space ?? null,
    createdAt: new Date(createdAt),
    updatedAt: new Date(updatedAt),
    metadata: JSON.parse(metadata) as Metadata,
    embedding: embedding ?? null,
    version,
    validFrom: new Date(validFrom),
    validTo: validTo == null ? null : new Date(validTo),
    expiresAt: expiresAt == null ? null : new Date(expiresAt),
  };
}

// What src/lib.rs offers.

interface NativeStore {
  close(): Promise<void>;
}

interface NativeRecord {
  id: string;
  text: string;
  source?: string;
  userId: string;
  agentId?: string;
  space?: string;
  createdAt: number;
  updatedAt: number;
  metadata: string;
  embedding?: Float32Array;
  version: number;
  validFrom: number;
  validTo?: number;
  expiresAt?: number;
}

interface NativeMessage {
  role: string;
  text: string;
}

interface NativeMemory {
  add(
    text: string,
    scope: Scope,
    metadata?: string,
    source?: string,
    id?: string,
    expiresAt?: number,
  ): Promise<NativeRecord>;
  learn(
    messages: NativeMessage[],
    scope: Scope,
    metadata?: string,
    instructions?: string,
  ): Promise<{ added: NativeRecord[]; updated: NativeRecord[]; skipped: Skipped[] }>;
  mergeDuplicates(
    scope: Scope,
    useModel: boolean,
  ): Promise<{ kept: NativeRecord; removed: NativeRecord[] }[]>;
  search(
    query: string,
    scope: Scope,
    limit: number,
    asOf?: number,
  ): Promise<{ record: NativeRecord; score: number }[]>;
  get(id: string, scope: Scope): Promise<NativeRecord | null>;
  recent(scope: Scope, limit?: number): Promise<NativeRecord[]>;
  history(id: string, scope: Scope): Promise<NativeRecord[]>;
  update(
    id: string,
    scope: Scope,
    text: string | undefined,
    metadata: string | undefined,
    source: string | undefined,
    keepsExpiry: boolean,
    expiresAt?: number,
  ): Promise<NativeRecord | null>;
  forget(id: string, scope: Scope): Promise<boolean>;
  forgetAgent(scope: Scope): Promise<number>;
  forgetUser(userId: string): Promise<number>;
  forgetSpace(space: string, userId: string): Promise<number>;
  forgetExpired(): Promise<number>;
  embedMissing(): Promise<number>;
}

interface Native {
  downloadModel(): Promise<string>;
  Store: {
    inMemory(): NativeStore;
    sqlite(path: string): Promise<NativeStore>;
    postgres(url: string, maxConnections: number, createTable: boolean, sslRootCert?: string): Promise<NativeStore>;
    mysql(url: string, maxConnections: number, createTable: boolean, sslRootCert?: string): Promise<NativeStore>;
    redis(url: string, maxConnections: number, keyPrefix: string, sslRootCert?: string): Promise<NativeStore>;
    mongodb(url: string, maxConnections: number, createIndex: boolean): Promise<NativeStore>;
  };
  Memory: new (
    store: NativeStore,
    keepSources: boolean,
    keepExpired: number | null,
    maxThreads: number,
    embedder: ((text: string) => Promise<Float32Array>) | undefined,
    localEmbedder: boolean,
    embeddingModel?: string,
    model?: (prompt: string) => Promise<string>,
    access?: (asked: string) => Promise<boolean>,
  ) => NativeMemory;
}
