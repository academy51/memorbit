use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::Duration;

use chrono::{DateTime, Utc};
use redis::{Client, RedisError, Script, TlsCertificates};
use serde_json::{Value, json};

use super::index::{Entry, Member, Past, QuerySketch, Shortlist};
use super::{index, pack, unpack};
use crate::ranking::query_words;
use crate::{
    Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, SearchResult, Store,
    Unembedded,
};

// Each user has eight keys, so forgetting a user deletes exactly those:
//
//   records  hash        id -> the current version
//   owners   hash        id -> agent id, only for memories that are not shared
//   index    sorted set  id, by the time it was created
//   history  hash        "id:version" -> a replaced version
//
// and five for searches, which index.rs explains. In these a memory has a number,
// because postings with ids would take several times the space of the memories.
//
//   words     hash  a word's key, then a block -> postings: the number of a memory
//                   with this word, and how often the word occurs there. A block is
//                   for 1024 numbers, so that a change rewrites little.
//                   One stands for all memories, see SCOPE. "next" is the next number.
//   members   hash  number -> when it was created, how many words it has, its id
//   sketches  hash  number -> the sketch of the embedding, if it has one
//   indexed   hash  id -> its number and the keys of its words, to remove it again
//   ends      sorted set  number, by the time the memory expires, if it does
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
const INDEX: &str = "
local function field(key, number)
    return key .. struct.pack('>I4', math.floor(number / 1024))
end
-- An agent's words have their own keys. So if all of its memories go, their
-- postings can too, without looking for this one.
local function unindex(id, whole_agent)
    local entry = redis.call('HGET', KEYS[11], id)
    if not entry then return end
    local packed = entry:sub(1, 4)
    local number = struct.unpack('>I4', packed)
    for i = 5, #entry, 8 do
        local word = field(entry:sub(i, i + 7), number)
        local postings = not whole_agent and redis.call('HGET', KEYS[8], word)
        if not postings or #postings == 8 then
            redis.call('HDEL', KEYS[8], word)
        else
            local at = postings:find(packed, 1, true)
            while at % 8 ~= 1 do at = postings:find(packed, at + 1, true) end
            redis.call('HSET', KEYS[8], word, postings:sub(1, at - 1) .. postings:sub(at + 8))
        end
    end
    redis.call('HDEL', KEYS[9], packed)
    redis.call('HDEL', KEYS[10], packed)
    redis.call('HDEL', KEYS[11], id)
    redis.call('ZREM', KEYS[12], packed)
    return number
end
-- Copies when a memory expires, by its number.
local function save_end(id)
    local entry = redis.call('HGET', KEYS[11], id)
    if not entry then return end
    local time = redis.call('ZSCORE', KEYS[6], id)
    if time then
        redis.call('ZADD', KEYS[12], time, entry:sub(1, 4))
    else
        redis.call('ZREM', KEYS[12], entry:sub(1, 4))
    end
end
-- Takes the key and count of each word, starting with the one for all memories.
local function index(id, created_at, words, sketch)
    local number = unindex(id) or redis.call('HINCRBY', KEYS[8], 'next', 1) - 1
    local packed = struct.pack('>I4', number)
    local keys = {}
    for i = 1, #words, 12 do
        local key = words:sub(i, i + 7)
        local word = field(key, number)
        local postings = redis.call('HGET', KEYS[8], word) or ''
        redis.call('HSET', KEYS[8], word, postings .. packed .. words:sub(i + 8, i + 11))
        keys[#keys + 1] = key
    end
    redis.call('HSET', KEYS[9], packed, created_at .. words:sub(9, 12) .. id)
    if sketch ~= '' then redis.call('HSET', KEYS[10], packed, sketch) end
    redis.call('HSET', KEYS[11], id, packed .. table.concat(keys))
    save_end(id)
end
";
const REMOVE: &str = "
local function remove(id, whole_agent)
    unindex(id, whole_agent)
    if redis.call('HLEN', KEYS[11]) == 0 then redis.call('DEL', KEYS[8]) end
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
        "{EXPIRE}{INDEX}
if redis.call('SADD', KEYS[5], ARGV[1]) == 0 then
    return redis.error_reply('ERR a memory with this id already exists')
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
expire(ARGV[1], ARGV[4], ARGV[5])
if ARGV[9] then redis.call('HSET', KEYS[2], ARGV[1], ARGV[9]) end
redis.call('ZADD', KEYS[3], ARGV[3], ARGV[1])
index(ARGV[1], ARGV[6], ARGV[7], ARGV[8])"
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
        "{EXPIRE}{INDEX}
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then return 0 end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[3])
expire(ARGV[1], ARGV[4], ARGV[5])
if ARGV[7] ~= '' then
    index(ARGV[1], ARGV[6], ARGV[7], ARGV[8])
else
    save_end(ARGV[1])
end
if ARGV[9] then redis.call('HSET', KEYS[4], ARGV[9], ARGV[10]) end
return 1"
    ))
});
/// Indexes a record if it is still the one the entry was made from. Removes the
/// entry of a record that is gone.
static REINDEX: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{INDEX}
local saved = redis.call('HGET', KEYS[1], ARGV[1])
if not saved then
    unindex(ARGV[1])
elseif saved == ARGV[2] then
    index(ARGV[1], ARGV[3], ARGV[4], ARGV[5])
end"
    ))
});
/// Returns whether every record is indexed, the numbers of those that have expired,
/// and the postings of each word key.
static LOOK_UP: LazyLock<Script> = LazyLock::new(|| {
    Script::new(
        "
local found = {
    redis.call('HLEN', KEYS[1]) == redis.call('HLEN', KEYS[11]) and '1' or '',
    table.concat(redis.call('ZRANGEBYSCORE', KEYS[12], '-inf', ARGV[1])),
}
local last = math.floor((tonumber(redis.call('HGET', KEYS[8], 'next')) or 0) / 1024)
for i = 2, #ARGV do
    local blocks = {}
    for block = 0, last do
        local word = ARGV[i] .. struct.pack('>I4', block)
        blocks[#blocks + 1] = redis.call('HGET', KEYS[8], word) or ''
    end
    found[i + 1] = table.concat(blocks)
end
return found",
    )
});
static DELETE: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{VISIBLE}{INDEX}{REMOVE}
if redis.call('HEXISTS', KEYS[1], ARGV[1]) == 0 then return 0 end
if not visible(KEYS[2], ARGV[1], ARGV[2]) then return 0 end
remove(ARGV[1])
return 1"
    ))
});
static DELETE_AGENT: LazyLock<Script> = LazyLock::new(|| {
    Script::new(&format!(
        "{INDEX}{REMOVE}
local count = 0
local owners = redis.call('HGETALL', KEYS[2])
for i = 1, #owners, 2 do
    if owners[i + 1] == ARGV[1] then
        remove(owners[i], true)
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
redis.call('UNLINK', KEYS[8], KEYS[9], KEYS[10], KEYS[11], KEYS[12])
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
        "{VISIBLE}{INDEX}{REMOVE}
if not expired(ARGV[1], ARGV[2]) then return 0 end
remove(ARGV[1])
return 1"
    ))
});

/// How many records to ask for at once. Redis serves other clients in between.
const BATCH: usize = 200;
/// How many members or sketches, which are much smaller.
const INDEX_BATCH: usize = 2000;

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

    /// A user's keys, with the three shared ones in the middle.
    fn keys(&self, user_id: &str) -> [String; 12] {
        let user = |name: &str| self.key(&format!("user:{user_id}:{name}"));
        [
            user("records"),
            user("owners"),
            user("index"),
            user("history"),
            self.key("ids"),
            self.key("expires"),
            self.key("expiring"),
            user("words"),
            user("members"),
            user("sketches"),
            user("indexed"),
            user("ends"),
        ]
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

    /// Reads fields of a hash, in batches. Returns `None` for those not there.
    fn get_fields<T: redis::ToRedisArgs>(
        &self,
        key: &str,
        fields: &[T],
        batch: usize,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        let mut connection = self.connection()?;
        let mut found = Vec::with_capacity(fields.len());
        for fields in fields.chunks(batch) {
            let values: Vec<Option<Vec<u8>>> =
                redis::cmd("HMGET").arg(key).arg(fields).query(&mut *connection)?;
            found.extend(values);
        }
        Ok(found)
    }

    /// The versions that were current at a past time and have been replaced since.
    fn replaced(&self, user_id: &str, as_of: DateTime<Utc>) -> Result<Vec<Record>> {
        let [_, _, _, history, ..] = self.keys(user_id);
        let mut connection = self.connection()?;
        let mut versions = Vec::new();
        let mut cursor = 0_u64;
        loop {
            let (next, found): (_, Vec<(Vec<u8>, Vec<u8>)>) = redis::cmd("HSCAN")
                .arg(&history)
                .arg(cursor)
                .arg("COUNT")
                .arg(BATCH)
                .query(&mut *connection)?;
            for (_, saved) in found {
                versions.push(decode(&saved)?);
            }
            versions.retain(|version| version.was_current(as_of));
            cursor = next;
            if cursor == 0 {
                return Ok(versions);
            }
        }
    }

    /// Finds the numbers of the records with each word, and how often it occurs
    /// there, without those that have expired. Also tells whether every record of the
    /// user is in the index.
    fn look_up(&self, scope: &Scope, words: &[String]) -> Result<(bool, Vec<Postings>)> {
        let keys: Vec<_> = words
            .iter()
            .flat_map(|word| index::scope_keys(scope, word))
            .map(i64::to_be_bytes)
            .collect();
        let now = now();
        let mut args = vec![now.as_bytes()];
        args.extend(keys.iter().map(|key| &key[..]));
        let found: Vec<Vec<u8>> = self.run(&LOOK_UP, &scope.user_id, &args)?;
        let [complete, expired, postings @ ..] = &found[..] else {
            return Err(unreadable("index"));
        };
        let expired: HashSet<u32> =
            expired.as_chunks().0.iter().map(|number| u32::from_be_bytes(*number)).collect();
        let hits = postings.chunks(keys.len() / words.len()).map(|postings| {
            let postings = postings.iter().flat_map(|postings| postings.as_chunks::<8>().0);
            let postings = postings.map(|&[a, b, c, d, count @ ..]| {
                (u32::from_be_bytes([a, b, c, d]), u32::from_be_bytes(count))
            });
            postings
                .filter(|(number, _)| !expired.contains(number))
                .map(|(number, count)| (i64::from(number), count))
                .collect()
        });
        Ok((!complete.is_empty(), hits.collect()))
    }

    /// Indexes what an older memorbit has written, and `outdated`, which are the
    /// numbers of records that it has indexed.
    fn catch_up(&self, user_id: &str, outdated: &[Vec<u8>]) -> Result<()> {
        let [records, .., members, _, indexed, _] = self.keys(user_id);
        let (saved, indexed): (HashSet<Vec<u8>>, HashSet<Vec<u8>>) =
            redis::pipe().hkeys(&records).hkeys(indexed).query(&mut *self.connection()?)?;
        let mut different: HashSet<_> = saved.symmetric_difference(&indexed).cloned().collect();
        for member in self.get_fields(&members, outdated, INDEX_BATCH)?.into_iter().flatten() {
            different.insert(member.get(12..).ok_or_else(|| unreadable("index"))?.to_vec());
        }
        let different: Vec<_> = different.into_iter().collect();
        for ids in different.chunks(BATCH) {
            for (id, saved) in ids.iter().zip(self.get_fields(&records, ids, BATCH)?) {
                let Some(saved) = saved else {
                    self.run::<()>(&REINDEX, user_id, &[id])?;
                    continue;
                };
                let entry = PackedEntry::new(&decode(&saved)?);
                let [created_at, words, sketch] = entry.args();
                self.run::<()>(&REINDEX, user_id, &[id, &saved, created_at, words, sketch])?;
            }
        }
        Ok(())
    }

    /// Searches the present, or what was current at a time in the past.
    fn search_at(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Vec<SearchResult>> {
        let mut words = index::OLD_SCOPES.map(str::to_owned).to_vec();
        words.push(index::SCOPE.to_owned());
        let of_query = query_words(query);
        words.extend(of_query.iter().cloned());
        let (complete, mut hits) = self.look_up(scope, &words)?;
        let outdated: Vec<_> = hits.drain(..index::OLD_SCOPES.len()).flatten().collect();
        if !complete || !outdated.is_empty() {
            let numbers: Vec<_> =
                outdated.iter().map(|&(n, _)| (n as u32).to_be_bytes().to_vec()).collect();
            self.catch_up(&scope.user_id, &numbers)?;
            hits = self.look_up(scope, &words)?.1.split_off(index::OLD_SCOPES.len());
        }

        let [records, .., members_key, sketches, _, _] = self.keys(&scope.user_id);
        let everything = hits.remove(0);
        let records_in_scope = everything.len();
        let words_in_scope = everything.iter().map(|&(_, words)| u64::from(words)).sum();
        // A search by words needs only the memories that have one of them.
        let wanted: BTreeSet<i64> = match (embedding, as_of) {
            (None, None) => hits.iter().flatten().map(|&(number, _)| number).collect(),
            _ => everything.iter().map(|&(number, _)| number).collect(),
        };
        let fields: Vec<_> = wanted.iter().map(|&number| (number as u32).to_be_bytes()).collect();
        let fields: Vec<_> = fields.iter().map(|field| &field[..]).collect();
        let sketch = QuerySketch::new(embedding);
        let theirs = if sketch.sketch.is_some() {
            self.get_fields(&sketches, &fields, INDEX_BATCH)?
        } else {
            vec![None; fields.len()]
        };
        let mut ids = HashMap::with_capacity(fields.len());
        let mut members = Vec::with_capacity(fields.len());
        let saved = self.get_fields(&members_key, &fields, INDEX_BATCH)?;
        for ((number, saved), theirs) in wanted.into_iter().zip(saved).zip(theirs) {
            // A memory forgotten since the look-up is missing here.
            let Some(saved) = saved else { continue };
            let member = saved.split_first_chunk().and_then(|(created_at, rest)| {
                let (words, id) = rest.split_first_chunk()?;
                Some((i64::from_be_bytes(*created_at), u32::from_be_bytes(*words), id))
            });
            let (created_at, words, id) = member.ok_or_else(|| unreadable("index"))?;
            ids.insert(number, String::from_utf8(id.to_vec()).map_err(Error::storage)?);
            let similarity = sketch.similarity(theirs.as_deref());
            members.push(Member { number, created_at, words, similarity });
        }
        let (past, mut shortlist) = match as_of {
            None => {
                let totals = (records_in_scope, words_in_scope);
                (Past::default(), Shortlist::with_totals(members, totals.0, totals.1))
            }
            Some(as_of) => {
                let numbers: HashMap<_, _> = ids.iter().map(|(&number, id)| (id, number)).collect();
                let replaced = self.replaced(&scope.user_id, as_of)?.into_iter();
                let replaced =
                    replaced.filter_map(|record| Some((*numbers.get(&record.id)?, record)));
                let past = Past::new(as_of, replaced.collect(), &mut members, &sketch);
                (past, Shortlist::new(members))
            }
        };
        for (word, mut hits) in of_query.iter().zip(hits) {
            hits.extend(past.hits(word));
            shortlist.add_word(&hits);
        }
        let candidates = shortlist.best(index::candidates(limit, embedding), embedding.is_some());

        let names: Vec<_> = candidates
            .iter()
            .filter_map(|candidate| ids.get(&past.current(candidate.number)))
            .collect();
        let mut found = HashMap::new();
        for saved in self.get_fields(&records, &names, BATCH)?.iter().flatten() {
            let record = decode(saved)?;
            // Another agent may have taken over the id since the look-up, and the
            // memory may have expired.
            let in_scope = record.agent_id.is_none() || record.agent_id == scope.agent_id;
            if in_scope && !record.is_expired(Utc::now()) {
                found.insert(record.id.clone(), record);
            }
        }
        past.settle(self, scope, found.values_mut())?;
        Ok(index::rank_found(candidates, found, &ids, &past, embedding, limit))
    }
}

/// The numbers of the memories with a word, and how often it occurs there.
type Postings = Vec<(i64, u32)>;

/// What the scripts need to index a record.
struct PackedEntry {
    created_at: [u8; 8],
    /// The key and count of each word, starting with [`index::SCOPE`].
    words: Vec<u8>,
    /// Empty when there is none.
    sketch: Vec<u8>,
}

impl PackedEntry {
    fn new(record: &Record) -> Self {
        let Entry { scope, words, word_count, sketch } = Entry::new(record);
        let words = [(scope, word_count)].into_iter().chain(words);
        Self {
            created_at: record.created_at.timestamp_micros().to_be_bytes(),
            words: words
                .flat_map(|(key, count)| key.to_be_bytes().into_iter().chain(count.to_be_bytes()))
                .collect(),
            sketch: sketch.unwrap_or_default(),
        }
    }

    fn args(&self) -> [&[u8]; 3] {
        [&self.created_at, &self.words, &self.sketch]
    }
}

impl Store for RedisStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let saved = encode(record)?;
        let created_at = record.created_at.timestamp_micros().to_string();
        let expires_at = score(record.expires_at);
        let entry = PackedEntry::new(record);
        let mut args = vec![
            record.id.as_bytes(),
            &saved,
            created_at.as_bytes(),
            expires_at.as_bytes(),
            record.user_id.as_bytes(),
        ];
        args.extend(entry.args());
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
        let saved = self.get_fields(&records, &ids, BATCH)?;
        // A memory forgotten since the ids were read is missing here.
        saved.iter().flatten().map(|saved| decode(saved)).collect()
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
            // The embedding can change even if the text stays the same.
            let entry = changes.text.is_some().then(|| PackedEntry::new(&current));
            args.extend(entry.as_ref().map_or([&[][..]; 3], PackedEntry::args));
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

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        let now = Utc::now();
        // In a pattern, these characters stand for others.
        let mut pattern = String::new();
        for c in self.key("user:").chars() {
            pattern.extend(['*', '?', '[', ']', '\\'].contains(&c).then_some('\\'));
            pattern.push(c);
        }
        let pattern = pattern + "*:records";
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        let mut cursor = 0_u64;
        loop {
            let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                .arg(cursor)
                .arg(&["MATCH", &pattern, "COUNT", "1000"])
                .query(&mut *self.connection()?)?;
            // Redis may return a key twice.
            for key in keys.into_iter().filter(|key| seen.insert(key.clone())) {
                let ids: Vec<Vec<u8>> =
                    redis::cmd("HKEYS").arg(&key).query(&mut *self.connection()?)?;
                for ids in ids.chunks(BATCH) {
                    for saved in self.get_fields(&key, ids, BATCH)?.iter().flatten() {
                        let record = decode(saved)?;
                        if record.embedding.is_none() && !record.is_expired(now) {
                            missing.push(Unembedded {
                                id: record.id,
                                scope: Scope {
                                    user_id: record.user_id,
                                    agent_id: record.agent_id,
                                    space: None,
                                },
                                text: record.text,
                            });
                        }
                    }
                }
            }
            if next == 0 {
                return Ok(missing);
            }
            cursor = next;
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

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, None)
    }

    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, Some(as_of))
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
