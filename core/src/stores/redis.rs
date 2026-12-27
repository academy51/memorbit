use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::Duration;

use chrono::{DateTime, Utc};
use redis::{Client, RedisError, Script, TlsCertificates};
use serde_json::{Value, json};

use super::{pack, unpack};
use crate::{Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, Store};

// Each user has four keys, so forgetting a user deletes exactly those:
//
//   records  hash        id -> the current version
//   owners   hash        id -> agent id, only for memories that are not shared
//   index    sorted set  id, by the time it was created
//   history  hash        "id:version" -> a replaced version
//
// All users share three more:
//
//   ids      set         every id, to keep two users from using the same one
//   expires  sorted set  id, by the time it expires, if it does
//   expiring hash        id -> user id, for the ones in "expires"
//
// Redis runs a script as one step, so nothing sees a half-finished change.
// Every script that takes a memory's id checks its owner in the same step.
const VISIBLE: &str = "
local function visible(owners, id, agent)
    local owner = redis.call('HGET', owners, id)
    return not owner or owner == agent
end
local function expired(id, now)
    local time = redis.call('ZSCORE', KEYS[6], id)
    return time and tonumber(time) <= tonumber(now)
end
";
const EXPIRE: &str = "
local function expire(id, time, user)
    if time == '' then
        redis.call('ZREM', KEYS[6], id)
        redis.call('HDEL', KEYS[7], id)
    else
        redis.call('ZADD', KEYS[6], time, id)
        redis.call('HSET', KEYS[7], id, user)
    end
end
";
const REMOVE: &str = "
local function remove(id)
    redis.call('HDEL', KEYS[1], id)
    redis.call('HDEL', KEYS[2], id)
    redis.call('ZREM', KEYS[3], id)
    redis.call('SREM', KEYS[5], id)
    redis.call('ZREM', KEYS[6], id)
    redis.call('HDEL', KEYS[7], id)
    local version = 1
    while redis.call('HDEL', KEYS[4], id .. ':' .. version) == 1 do
        version = version + 1
    end
end
";

static INSERT: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{EXPIRE}
if redis.call('SADD', KEYS[5], ARGV[1]) == 0 then
    return redis.error_reply('ERR a memory with this id already exists')
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
expire(ARGV[1], ARGV[4], ARGV[5])
if ARGV[6] then redis.call('HSET', KEYS[2], ARGV[1], ARGV[6]) end
redis.call('ZADD', KEYS[3], ARGV[3], ARGV[1])
"
    ))
});
static GET: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}
if expired(ARGV[1], ARGV[2]) or not visible(KEYS[2], ARGV[1], ARGV[3]) then return false end
return redis.call('HGET', KEYS[1], ARGV[1])"
    ))
});
static RECENT_IDS: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}
local found = {{}}
local limit = tonumber(ARGV[1])
for _, id in ipairs(redis.call('ZREVRANGE', KEYS[3], 0, -1)) do
    if #found == limit then break end
    if visible(KEYS[2], id, ARGV[3]) and not expired(id, ARGV[2]) then found[#found + 1] = id end
end
return found"
    ))
});
static HISTORY: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}
local current = redis.call('HGET', KEYS[1], ARGV[1])
if not current or not visible(KEYS[2], ARGV[1], ARGV[2]) then return {{}} end
local versions = {{}}
local version = 1
local old = redis.call('HGET', KEYS[4], ARGV[1] .. ':' .. version)
while old do
    versions[version] = old
    version = version + 1
    old = redis.call('HGET', KEYS[4], ARGV[1] .. ':' .. version)
end
versions[version] = current
return versions"
    ))
});
/// Saves a change only if the record is still the one it was worked out from.
static REPLACE: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{EXPIRE}
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then return 0 end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[3])
expire(ARGV[1], ARGV[4], ARGV[5])
if ARGV[6] then redis.call('HSET', KEYS[4], ARGV[6], ARGV[7]) end
return 1"
    ))
});
static DELETE: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}{REMOVE}
if redis.call('HEXISTS', KEYS[1], ARGV[1]) == 0 then return 0 end
if not visible(KEYS[2], ARGV[1], ARGV[2]) then return 0 end
remove(ARGV[1])
return 1"
    ))
});
static DELETE_AGENT: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{REMOVE}
local count = 0
local owners = redis.call('HGETALL', KEYS[2])
for i = 1, #owners, 2 do
    if owners[i + 1] == ARGV[1] then
        remove(owners[i])
        count = count + 1
    end
end
return count"
    ))
});
static DELETE_USER: LazyLock<Script> = LazyLock::new(|| {
    Script::new(
        "
local ids = redis.call('HKEYS', KEYS[1])
for _, id in ipairs(ids) do
    redis.call('SREM', KEYS[5], id)
    redis.call('ZREM', KEYS[6], id)
    redis.call('HDEL', KEYS[7], id)
end
redis.call('UNLINK', KEYS[1], KEYS[2], KEYS[3], KEYS[4])
return #ids",
    )
});

/// Lists some memories that have expired, each followed by its user.
static EXPIRED: LazyLock<Script> = LazyLock::new(|| {
    Script::new(
        "
local found = {}
for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[2])) do
    found[#found + 1] = id
    found[#found + 1] = redis.call('HGET', KEYS[2], id)
end
return found",
    )
});
/// Checks the time again, because an update may have extended it.
static DELETE_EXPIRED: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}{REMOVE}
if not expired(ARGV[1], ARGV[2]) then return 0 end
remove(ARGV[1])
return 1"
    ))
});

/// How many records to ask for at once. Redis serves other clients in between.
const BATCH: usize = 200;

pub struct RedisOptions {
    pub max_connections: u32,
    /// Starts the name of every key, so that one server can hold several stores.
    pub key_prefix: String,
    /// A PEM file with the certificate authority to trust, in place of the
    /// system's own. Needs a `rediss://` URL.
    pub ssl_root_cert: Option<PathBuf>,
}

impl Default for RedisOptions {
    fn default() -> Self {
        Self { max_connections: 10, key_prefix: "memorbit".into(), ssl_root_cert: None }
    }
}

/// Keeps memories in Redis or Valkey.
///
/// Redis works in memory. Whether memories survive a restart, and how many of
/// the latest ones a crash can lose, depends on the server's persistence settings.
pub struct RedisStore {
    pool: r2d2::Pool<Client>,
    prefix: String,
}

impl RedisStore {
    /// Connects to a URL such as `redis://:password@host:6379/0`. With
    /// `rediss://` the connection is encrypted and the server is checked.
    pub fn connect(url: &str, options: RedisOptions) -> Result<Self> {
        if options.max_connections == 0 {
            return Err(Error::Invalid("max_connections must be at least 1".into()));
        }
        let client = match &options.ssl_root_cert {
            None => Client::open(url)?,
            Some(_) if !url.starts_with("rediss://") => {
                return Err(Error::Invalid("ssl_root_cert needs a rediss:// URL".into()));
            }
            Some(path) => {
                let root_cert = Some(std::fs::read(path).map_err(Error::storage)?);
                Client::build_with_tls(url, TlsCertificates { client_tls: None, root_cert })?
            }
        };
        // Connect once outside the pool: the pool would hide a wrong password
        // behind a timeout.
        let mut connection = client.get_connection_with_timeout(Duration::from_secs(10))?;
        redis::cmd("PING").exec(&mut connection)?;
        let pool = r2d2::Pool::builder()
            .max_size(options.max_connections)
            .min_idle(Some(0))
            .build_unchecked(client);
        Ok(Self { pool, prefix: options.key_prefix })
    }

    fn connection(&self) -> Result<r2d2::PooledConnection<Client>> {
        self.pool.get().map_err(Error::storage)
    }

    /// A user's four keys and the three shared ones.
    fn keys(&self, user_id: &str) -> [String; 7] {
        let user = |name: &str| self.key(&format!("user:{user_id}:{name}"));
        let [ids, expires, expiring] = ["ids", "expires", "expiring"].map(|name| self.key(name));
        [user("records"), user("owners"), user("index"), user("history"), ids, expires, expiring]
    }

    /// The braces keep a store on one node of a cluster, which scripts require.
    fn key(&self, name: &str) -> String {
        format!("{{{}}}:{name}", self.prefix)
    }

    fn run<T: redis::FromRedisValue>(
        &self,
        script: &Script,
        user_id: &str,
        args: &[&[u8]],
    ) -> Result<T> {
        let mut call = script.prepare_invoke();
        call.key(&self.keys(user_id)[..]);
        for arg in args {
            call.arg(*arg);
        }
        Ok(call.invoke(&mut *self.connection()?)?)
    }

    fn get_saved(&self, id: &str, scope: &Scope) -> Result<Option<Vec<u8>>> {
        let now = now();
        self.run(&GET, &scope.user_id, &with_agent(vec![id.as_bytes(), now.as_bytes()], scope))
    }
}

impl Store for RedisStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let saved = encode(record)?;
        let created_at = record.created_at.timestamp_micros().to_string();
        let expires_at = score(record.expires_at);
        let mut args = vec![
            record.id.as_bytes(),
            &saved,
            created_at.as_bytes(),
            expires_at.as_bytes(),
            record.user_id.as_bytes(),
        ];
        args.extend(record.agent_id.as_deref().map(str::as_bytes));
        self.run(&INSERT, &record.user_id, &args)
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        self.get_saved(id, scope)?.as_deref().map(decode).transpose()
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        let limit = limit.map_or("-1".to_owned(), |limit| limit.to_string());
        let now = now();
        let args = with_agent(vec![limit.as_bytes(), now.as_bytes()], scope);
        let ids: Vec<Vec<u8>> = self.run(&RECENT_IDS, &scope.user_id, &args)?;
        let [records, ..] = self.keys(&scope.user_id);
        let mut connection = self.connection()?;
        let mut found = Vec::with_capacity(ids.len());
        for ids in ids.chunks(BATCH) {
            // A memory forgotten since the ids were read is missing here.
            let saved: Vec<Option<Vec<u8>>> =
                redis::cmd("HMGET").arg(&records).arg(ids).query(&mut *connection)?;
            for saved in saved.into_iter().flatten() {
                found.push(decode(&saved)?);
            }
        }
        Ok(found)
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let versions: Vec<Vec<u8>> =
            self.run(&HISTORY, &scope.user_id, &with_agent(vec![id.as_bytes()], scope))?;
        versions.iter().rev().map(|saved| decode(saved)).collect()
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        // If another update gets in between, start again from its result. One of
        // the competing updates always succeeds, so this ends.
        loop {
            let Some(saved) = self.get_saved(id, scope)? else { return Ok(None) };
            let Revision { current, replaced } = decode(&saved)?.revise(changes);
            let new = encode(&current)?;
            let expires_at = score(current.expires_at);
            let user_id = current.user_id.as_bytes();
            let mut args = vec![id.as_bytes(), &saved, &new, expires_at.as_bytes(), user_id];
            let old = match &replaced {
                None => None,
                Some(old) => Some((format!("{id}:{}", old.version), encode(old)?)),
            };
            if let Some((field, old)) = &old {
                args.extend([field.as_bytes(), old]);
            }
            if self.run(&REPLACE, &scope.user_id, &args)? {
                return Ok(Some(current));
            }
        }
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        self.run(&DELETE, &scope.user_id, &with_agent(vec![id.as_bytes()], scope))
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        match agent_id {
            Some(agent_id) => self.run(&DELETE_AGENT, user_id, &[agent_id.as_bytes()]),
            None => self.run(&DELETE_USER, user_id, &[]),
        }
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        let now = now.timestamp_micros().to_string();
        let mut count = 0;
        loop {
            // In batches, so that Redis serves other clients in between.
            let found: Vec<(Vec<u8>, String)> = EXPIRED
                .key(self.key("expires"))
                .key(self.key("expiring"))
                .arg(&now)
                .arg(BATCH)
                .invoke(&mut *self.connection()?)?;
            if found.is_empty() {
                return Ok(count);
            }
            for (id, user_id) in found {
                count += self.run::<u64>(&DELETE_EXPIRED, &user_id, &[&id, now.as_bytes()])?;
            }
        }
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        let key = self.key("embedding");
        let ours = json!({ "name": model.name, "dimensions": model.dimensions }).to_string();
        let mut connection = self.connection()?;
        redis::cmd("SETNX").arg(&key).arg(ours).exec(&mut *connection)?;
        let saved: Vec<u8> = redis::cmd("GET").arg(&key).query(&mut *connection)?;
        let saved: Value = serde_json::from_slice(&saved).map_err(Error::storage)?;
        Ok(EmbeddingModel {
            name: optional_text(&saved, "name"),
            dimensions: number(&saved, "dimensions")?,
        })
    }
}

impl From<RedisError> for Error {
    fn from(error: RedisError) -> Self {
        Self::storage(error)
    }
}

fn now() -> String {
    score(Some(Utc::now()))
}

/// A time for a sorted set, or nothing for a memory that lasts.
fn score(time: Option<DateTime<Utc>>) -> String {
    time.map(|time| time.timestamp_micros().to_string()).unwrap_or_default()
}

/// Without an agent the argument is left out, and equals no owner.
fn with_agent<'a>(mut args: Vec<&'a [u8]>, scope: &'a Scope) -> Vec<&'a [u8]> {
    args.extend(scope.agent_id.as_deref().map(str::as_bytes));
    args
}

/// One line of JSON, then the embedding's bytes if there is one.
fn encode(record: &Record) -> Result<Vec<u8>> {
    let mut saved = serde_json::to_vec(&json!({
        "id": record.id,
        "text": record.text,
        "source": record.source,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "created_at": record.created_at.timestamp_micros(),
        "updated_at": record.updated_at.timestamp_micros(),
        "metadata": record.metadata,
        "version": record.version,
        "valid_from": record.valid_from.timestamp_micros(),
        "valid_to": record.valid_to.map(|time| time.timestamp_micros()),
        "expires_at": record.expires_at.map(|time| time.timestamp_micros()),
    }))
    .map_err(Error::storage)?;
    if let Some(embedding) = &record.embedding {
        saved.push(b'\n');
        saved.extend(pack(embedding));
    }
    Ok(saved)
}

fn decode(saved: &[u8]) -> Result<Record> {
    // JSON escapes line breaks, so the first one ends it.
    let (json, embedding) = match saved.iter().position(|byte| *byte == b'\n') {
        None => (saved, None),
        Some(end) => (&saved[..end], Some(unpack(&saved[end + 1..]))),
    };
    let mut fields: Value = serde_json::from_slice(json).map_err(Error::storage)?;
    let metadata: Metadata =
        serde_json::from_value(fields["metadata"].take()).map_err(Error::storage)?;
    Ok(Record {
        id: text(&fields, "id")?,
        text: text(&fields, "text")?,
        source: optional_text(&fields, "source"),
        user_id: text(&fields, "user_id")?,
        agent_id: optional_text(&fields, "agent_id"),
        created_at: time(&fields, "created_at")?,
        updated_at: time(&fields, "updated_at")?,
        metadata,
        embedding,
        version: number(&fields, "version")?,
        valid_from: time(&fields, "valid_from")?,
        valid_to: optional_time(&fields, "valid_to")?,
        expires_at: optional_time(&fields, "expires_at")?,
    })
}

fn optional_text(fields: &Value, name: &str) -> Option<String> {
    fields[name].as_str().map(str::to_owned)
}

fn text(fields: &Value, name: &str) -> Result<String> {
    optional_text(fields, name).ok_or_else(|| unreadable(name))
}

fn number<T: TryFrom<i64>>(fields: &Value, name: &str) -> Result<T> {
    fields[name].as_i64().and_then(|value| value.try_into().ok()).ok_or_else(|| unreadable(name))
}

fn time(fields: &Value, name: &str) -> Result<DateTime<Utc>> {
    DateTime::from_timestamp_micros(number(fields, name)?).ok_or_else(|| unreadable(name))
}

fn optional_time(fields: &Value, name: &str) -> Result<Option<DateTime<Utc>>> {
    if fields[name].is_null() { Ok(None) } else { time(fields, name).map(Some) }
}

fn unreadable(name: &str) -> Error {
    Error::storage(format!("a saved memory has no readable {name}"))
}
