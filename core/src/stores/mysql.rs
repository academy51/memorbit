use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use chrono::{DateTime, NaiveDateTime, Utc};
use mysql::prelude::{FromValue, Queryable};
use mysql::{
    Conn, DriverError, Opts, OptsBuilder, Pool, PoolConstraints, PoolOpts, PooledConn, Row,
    SslOpts, TxOpts, params,
};

use super::index::{INDEXED, Member, Past, QuerySketch, Shortlist};
use super::{index, pack, unpack, upgrades};
use crate::ranking::{count_words, query_words};
use crate::{
    Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, SearchResult, Store,
    Unembedded,
};

// Replaced versions live in their own table, so searches never read them, and
// the foreign key deletes them together with their record. Only InnoDB enforces
// foreign keys.
//
// COLLATION is filled in with one that compares text exactly. MySQL's defaults
// ignore case, accents or trailing spaces, which would let the user "sam" read
// the memories of "Sam".
//
// Metadata is LONGTEXT because MySQL's JSON type reorders keys and rounds large
// numbers. Times are DATETIME in UTC because TIMESTAMP ends in 2038.
const TABLES: [&str; 3] = [
    "CREATE TABLE IF NOT EXISTS memorbit_records (
        id VARCHAR(255) NOT NULL PRIMARY KEY,
        user_id VARCHAR(255) NOT NULL,
        agent_id VARCHAR(255),
        text LONGTEXT NOT NULL,
        source LONGTEXT,
        metadata LONGTEXT NOT NULL,
        embedding LONGBLOB,
        created_at DATETIME(6) NOT NULL,
        updated_at DATETIME(6) NOT NULL,
        version INTEGER NOT NULL,
        valid_from DATETIME(6) NOT NULL,
        INDEX memorbit_records_scope (user_id, agent_id, created_at)
    ) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE COLLATION",
    "CREATE TABLE IF NOT EXISTS memorbit_history (
        id VARCHAR(255) NOT NULL,
        version INTEGER NOT NULL,
        text LONGTEXT NOT NULL,
        source LONGTEXT,
        metadata LONGTEXT NOT NULL,
        embedding LONGBLOB,
        updated_at DATETIME(6) NOT NULL,
        valid_from DATETIME(6) NOT NULL,
        valid_to DATETIME(6) NOT NULL,
        PRIMARY KEY (id, version),
        FOREIGN KEY (id) REFERENCES memorbit_records (id) ON DELETE CASCADE
    ) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE COLLATION",
    "CREATE TABLE IF NOT EXISTS memorbit_embedding (
        id INTEGER NOT NULL PRIMARY KEY,
        name TEXT,
        dimensions INTEGER UNSIGNED NOT NULL
    ) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE COLLATION",
];
/// See index.rs. A record's number stands for its id, and "indexed" tells which
/// version of the record the index has. It falls behind when an older memorbit, which
/// has no index, is still writing. The next search of that user then catches up.
const SEARCH_INDEX: [&str; 3] = [
    "ALTER TABLE memorbit_records
        ADD COLUMN number BIGINT NOT NULL AUTO_INCREMENT UNIQUE,
        ADD COLUMN indexed INTEGER,
        ADD COLUMN unindexed INTEGER AS (IF(indexed <=> version, NULL, 1)) VIRTUAL,
        ADD INDEX memorbit_records_unindexed (user_id, unindexed)",
    "CREATE TABLE IF NOT EXISTS memorbit_words (
        word BIGINT NOT NULL,
        number BIGINT NOT NULL,
        count INTEGER UNSIGNED NOT NULL,
        PRIMARY KEY (word, number),
        FOREIGN KEY (number) REFERENCES memorbit_records (number) ON DELETE CASCADE
    ) ENGINE = InnoDB",
    "CREATE TABLE IF NOT EXISTS memorbit_sketches (
        scope BIGINT NOT NULL,
        number BIGINT NOT NULL,
        created_at BIGINT NOT NULL,
        words INTEGER UNSIGNED NOT NULL,
        sketch VARBINARY(512),
        PRIMARY KEY (scope, number),
        FOREIGN KEY (number) REFERENCES memorbit_records (number) ON DELETE CASCADE
    ) ENGINE = InnoDB",
];
/// When a memory stops being found. Null means never.
const EXPIRY: &str = "
    ALTER TABLE memorbit_records
        ADD COLUMN expires_at DATETIME(6),
        ADD INDEX memorbit_records_expiry (expires_at),
        ADD INDEX memorbit_records_user_expiry (user_id, expires_at)";
/// Finds the records that were indexed by other word rules. See INDEXED in index.rs.
/// The older column stays, for an older memorbit that is still running.
const WORD_RULES_2: &str = "
    ALTER TABLE memorbit_records
        ADD COLUMN unindexed_2 INTEGER AS (IF(indexed <=> version * 256 + 2, NULL, 1)) VIRTUAL,
        ADD INDEX memorbit_records_unindexed_2 (user_id, unindexed_2)";
/// See upgrades.rs. MySQL cannot undo a change to a table, so an upgrade that was
/// cut short runs again from the start and has to pass over what is already there.
const UPGRADES: [&[&str]; 4] = [&TABLES, &SEARCH_INDEX, &[EXPIRY], &[WORD_RULES_2]];

const SELECT_CURRENT: &str = "
SELECT number, id, user_id, agent_id, text, source, metadata, embedding, created_at,
       updated_at, version, valid_from, NULL AS valid_to, expires_at
FROM memorbit_records
WHERE user_id = :user_id AND (agent_id IS NULL OR agent_id = :agent_id)";
/// Leaves out what has expired.
const LIVE: &str = "AND (expires_at IS NULL OR expires_at > UTC_TIMESTAMP(6))";
const SELECT_REPLACED: &str = "
SELECT r.number, r.id, r.user_id, r.agent_id, h.text, h.source, h.metadata, h.embedding,
       r.created_at, h.updated_at, h.version, h.valid_from, h.valid_to, NULL AS expires_at
FROM memorbit_history h JOIN memorbit_records r ON r.id = h.id
WHERE r.user_id = :user_id AND (r.agent_id IS NULL OR r.agent_id = :agent_id)";

/// Run on every new connection. Strict mode makes the server refuse a value that
/// does not fit instead of cutting it short. Read committed locks fewer rows.
const SESSION: [&str; 2] = [
    "SET SESSION sql_mode = 'STRICT_ALL_TABLES,NO_ENGINE_SUBSTITUTION'",
    "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED",
];

/// The longest id the tables can hold, in characters.
const MAX_ID_LENGTH: usize = 255;
const POOL_TIMEOUT: Duration = Duration::from_secs(30);
const DEADLOCK: u16 = 1213;
const COLUMN_EXISTS: u16 = 1060;
const MAX_ATTEMPTS: u32 = 10;

pub struct MySqlOptions {
    pub max_connections: u32,
    /// Creates the tables, or upgrades them if they are from an older version. Turn
    /// off if the connecting user may not do that.
    pub create_table: bool,
    /// A PEM file with a certificate authority to trust, besides the system's
    /// own. When set, the server's certificate and host name are checked. When
    /// not, the connection is encrypted if the server offers it but not checked,
    /// as the mysql client does by default.
    pub ssl_root_cert: Option<PathBuf>,
}

impl Default for MySqlOptions {
    fn default() -> Self {
        Self { max_connections: 10, create_table: true, ssl_root_cert: None }
    }
}

/// Keeps memories in MySQL 8.0.17 or newer, or in MariaDB.
pub struct MySqlStore {
    pool: Pool,
}

impl MySqlStore {
    /// Connects to a URL such as `mysql://user:password@host:3306/database`.
    pub fn connect(url: &str, options: MySqlOptions) -> Result<Self> {
        let constraints = PoolConstraints::new(0, options.max_connections as usize)
            .filter(|constraints| constraints.max() > 0)
            .ok_or_else(|| Error::Invalid("max_connections must be at least 1".into()))?;
        let given = Opts::from_url(url).map_err(Error::storage)?;
        let mut builder = OptsBuilder::from_opts(given.clone())
            // Otherwise the driver may move a localhost connection to a socket
            // file, which can belong to another server than the one on the port.
            .prefer_socket(false)
            .init(SESSION.to_vec())
            // A reset between uses would discard the prepared statements.
            .pool_opts(PoolOpts::new().with_constraints(constraints).with_reset_connection(false));
        if given.get_tcp_connect_timeout().is_none() {
            builder = builder.tcp_connect_timeout(Some(Duration::from_secs(10)));
        }
        let mut encrypt_if_offered = false;
        if let Some(path) = options.ssl_root_cert {
            builder = builder.ssl_opts(SslOpts::default().with_root_cert_path(Some(path)));
        } else if given.get_ssl_opts().is_none() {
            encrypt_if_offered = true;
            builder = builder.ssl_opts(
                SslOpts::default()
                    .with_danger_accept_invalid_certs(true)
                    .with_danger_skip_domain_validation(true),
            );
        }

        // Connect once outside the pool, to learn what the server supports.
        let mut connection = match Conn::new(builder.clone()) {
            Err(mysql::Error::DriverError(DriverError::TlsNotSupported)) if encrypt_if_offered => {
                builder = builder.ssl_opts(None);
                Conn::new(builder.clone())?
            }
            result => result?,
        };
        let saved = saved_version(&mut connection)?;
        if upgrades::needed(saved, UPGRADES.len())? {
            if !options.create_table {
                return Err(upgrades::not_allowed(saved, UPGRADES.len()));
            }
            upgrade(&mut connection)?;
        }
        drop(connection);
        Ok(Self { pool: Pool::new(builder)? })
    }

    fn connection(&self) -> Result<PooledConn> {
        Ok(self.pool.try_get_conn(POOL_TIMEOUT)?)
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
        let mut connection = self.connection()?;
        catch_up(&mut connection, &scope.user_id)?;
        let keys = |word: &str| {
            let key = |agent_id| index::word_key(&scope.user_id, agent_id, word);
            // Without an agent both are the same.
            (key(None), key(scope.agent_id.as_deref()))
        };

        let sketch = QuerySketch::new(embedding);
        let (shared, own) = keys("");
        let sketch_column = if sketch.sketch.is_some() { "sketch" } else { "NULL" };
        let mut members = connection.exec_map(
            format!(
                "SELECT number, created_at, words, {sketch_column} FROM memorbit_sketches
                 WHERE scope IN (?, ?) AND number NOT IN (
                     SELECT number FROM memorbit_records
                     WHERE user_id = ? AND expires_at <= UTC_TIMESTAMP(6)
                 )"
            ),
            (shared, own, &scope.user_id),
            |(number, created_at, words, theirs): (_, _, _, Option<Vec<u8>>)| Member {
                number,
                created_at,
                words,
                similarity: sketch.similarity(theirs.as_deref()),
            },
        )?;
        let past = match as_of {
            None => Past::default(),
            Some(as_of) => {
                let rows: Vec<Row> = connection.exec(
                    format!("{SELECT_REPLACED} AND h.valid_from <= :as_of AND h.valid_to > :as_of"),
                    params! {
                        "user_id" => &scope.user_id,
                        "agent_id" => &scope.agent_id,
                        "as_of" => as_of.naive_utc(),
                    },
                )?;
                let read = |mut row: Row| Ok((take(&mut row, "number")?, to_record(row)?));
                let replaced = rows.into_iter().map(read).collect::<Result<_>>()?;
                Past::new(as_of, replaced, &mut members, &sketch)
            }
        };
        let mut shortlist = Shortlist::new(members);
        for word in query_words(query) {
            let mut hits: Vec<(i64, u32)> = connection.exec(
                "SELECT number, count FROM memorbit_words WHERE word IN (?, ?)",
                keys(&word),
            )?;
            hits.extend(past.hits(&word));
            shortlist.add_word(&hits);
        }
        let count = index::candidates(limit, embedding);
        let candidates = shortlist.best(count, embedding.is_some());

        let numbers = |numbers: &mut dyn Iterator<Item = i64>| {
            numbers.map(|number| number.to_string()).collect::<Vec<_>>().join(",")
        };
        let mut embeddings: HashMap<i64, Option<Vec<u8>>> = HashMap::new();
        if embedding.is_some() {
            for batch in candidates.chunks(1000) {
                embeddings.extend(connection.query::<(i64, _), _>(format!(
                    "SELECT number, embedding FROM memorbit_records WHERE number IN ({})",
                    numbers(&mut batch.iter().map(|candidate| candidate.number))
                ))?);
            }
        }
        let candidates = candidates.into_iter().map(|candidate| {
            let theirs = match past.embedding(candidate.number) {
                Some(theirs) => Some(theirs.to_vec()),
                None => embeddings.remove(&candidate.number).flatten().as_deref().map(unpack),
            };
            (candidate, theirs)
        });
        let ranked = index::rank_candidates(candidates.collect(), embedding, limit);
        if ranked.is_empty() {
            return Ok(Vec::new());
        }

        let rows: Vec<Row> = connection.exec(
            format!(
                "{SELECT_CURRENT} {LIVE} AND number IN ({})",
                numbers(&mut ranked.iter().map(|&(number, _)| past.current(number)))
            ),
            params! { "user_id" => &scope.user_id, "agent_id" => &scope.agent_id },
        )?;
        let mut records = HashMap::new();
        for mut row in rows {
            records.insert(take::<i64>(&mut row, "number")?, to_record(row)?);
        }
        past.settle(self, scope, records.values_mut())?;
        let result = |(number, score)| {
            let current = records.remove(&past.current(number))?;
            Some(SearchResult { record: past.version(number, current)?, score })
        };
        Ok(ranked.into_iter().filter_map(result).collect())
    }
}

fn saved_version(connection: &mut Conn) -> Result<usize> {
    let table: Option<String> = connection.query_first(
        "SELECT table_name FROM information_schema.tables
         WHERE table_schema = DATABASE() AND table_name = 'memorbit_upgrades'",
    )?;
    if table.is_none() {
        return Ok(0);
    }
    let version = "SELECT coalesce(max(version), 0) FROM memorbit_upgrades";
    Ok(connection.query_first(version)?.unwrap_or(0))
}

fn upgrade(connection: &mut Conn) -> Result<()> {
    // Processes that start together take turns, so look again once it is ours.
    // Closing the connection, which happens next, also gives the lock back.
    let lock = "SELECT GET_LOCK(CONCAT('memorbit ', MD5(DATABASE())), 600)";
    if connection.query_first::<Option<u8>, _>(lock)?.flatten() != Some(1) {
        return Err(Error::storage("another process is still upgrading this database"));
    }
    let saved = saved_version(connection)?;
    upgrades::needed(saved, UPGRADES.len())?;
    let version: String = connection.query_first("SELECT VERSION()")?.unwrap_or_default();
    let collation =
        if version.contains("MariaDB") { "utf8mb4_nopad_bin" } else { "utf8mb4_0900_bin" };
    connection.query_drop(
        "CREATE TABLE IF NOT EXISTS memorbit_upgrades (
            version INTEGER NOT NULL PRIMARY KEY,
            upgraded_at DATETIME(6) NOT NULL
        ) ENGINE = InnoDB",
    )?;
    for (i, statements) in UPGRADES.iter().enumerate().skip(saved) {
        for statement in *statements {
            let statement = statement.replace("COLLATION", collation);
            match retry(|| Ok(connection.query_drop(&statement)?)) {
                Err(error) if has_code(&error, COLUMN_EXISTS) => {}
                result => result?,
            }
        }
        connection.exec_drop(
            "INSERT INTO memorbit_upgrades (version, upgraded_at) VALUES (?, UTC_TIMESTAMP(6))",
            (i + 1,),
        )?;
    }
    Ok(())
}

/// InnoDB resolves a deadlock by undoing one of the transactions in full and
/// expects its client to run it again.
fn retry<T>(mut run: impl FnMut() -> Result<T>) -> Result<T> {
    let mut attempt = 1;
    loop {
        match run() {
            Err(error) if has_code(&error, DEADLOCK) && attempt < MAX_ATTEMPTS => {
                std::thread::sleep(Duration::from_millis(5) * attempt);
                attempt += 1;
            }
            result => return result,
        }
    }
}

fn has_code(error: &Error, code: u16) -> bool {
    let Error::Storage(error) = error else { return false };
    matches!(error.downcast_ref(), Some(mysql::Error::MySqlError(error)) if error.code == code)
}

/// What the index needs to know about a record.
struct Unindexed {
    number: i64,
    user_id: String,
    agent_id: Option<String>,
    text: String,
    sketch: Option<Vec<u8>>,
    created_at: i64,
}

/// Adds records to the index. The caller sets "indexed" in the same transaction.
fn index_records(connection: &mut impl Queryable, records: &[Unindexed]) -> Result<()> {
    // Only numbers go into these statements, so nothing needs escaping.
    let (mut words, mut sketches) = (Vec::new(), Vec::new());
    for Unindexed { number, user_id, agent_id, text, sketch, created_at } in records {
        let key = |word: &str| index::word_key(user_id, agent_id.as_deref(), word);
        let (counts, total) = count_words(text);
        words.extend(counts.iter().map(|(word, n)| format!("({},{number},{n})", key(word))));
        let sketch = sketch.as_ref().map_or("NULL".to_owned(), |bytes| {
            let digits: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            format!("x'{digits}'")
        });
        sketches.push(format!("({},{number},{created_at},{total},{sketch})", key("")));
    }
    if !words.is_empty() {
        connection.query_drop(format!(
            "INSERT INTO memorbit_words (word, number, count) VALUES {}",
            words.join(",")
        ))?;
    }
    Ok(connection.query_drop(format!(
        "INSERT INTO memorbit_sketches (scope, number, created_at, words, sketch) VALUES {}",
        sketches.join(",")
    ))?)
}

fn unindex(connection: &mut impl Queryable, number: i64) -> Result<()> {
    connection.exec_drop("DELETE FROM memorbit_words WHERE number = ?", (number,))?;
    Ok(connection.exec_drop("DELETE FROM memorbit_sketches WHERE number = ?", (number,))?)
}

/// Indexes what an older memorbit has written or indexed for this user.
fn catch_up(connection: &mut PooledConn, user_id: &str) -> Result<()> {
    const BATCH: usize = 500;
    let any = "SELECT 1 FROM memorbit_records WHERE user_id = ? AND unindexed_2 = 1 LIMIT 1";
    if connection.exec_first::<u8, _, _>(any, (user_id,))?.is_none() {
        return Ok(());
    }
    loop {
        let found = retry(|| {
            let mut transaction = connection.start_transaction(TxOpts::default())?;
            let rows: Vec<Row> = transaction.exec(
                "SELECT number, user_id, agent_id, text, embedding, created_at, indexed
                 FROM memorbit_records WHERE user_id = ? AND unindexed_2 = 1
                 ORDER BY number LIMIT ? FOR UPDATE",
                (user_id, BATCH),
            )?;
            let mut records = Vec::new();
            for mut row in rows {
                let number = take(&mut row, "number")?;
                if take::<Option<i32>>(&mut row, "indexed")?.is_some() {
                    unindex(&mut transaction, number)?;
                }
                let embedding: Option<Vec<u8>> = take(&mut row, "embedding")?;
                let created_at: NaiveDateTime = take(&mut row, "created_at")?;
                records.push(Unindexed {
                    number,
                    user_id: take(&mut row, "user_id")?,
                    agent_id: take(&mut row, "agent_id")?,
                    text: take(&mut row, "text")?,
                    sketch: embedding.and_then(|bytes| index::sketch(&unpack(&bytes))),
                    created_at: created_at.and_utc().timestamp_micros(),
                });
            }
            if !records.is_empty() {
                index_records(&mut transaction, &records)?;
                let numbers: Vec<_> = records.iter().map(|r| r.number.to_string()).collect();
                transaction.query_drop(format!(
                    "UPDATE memorbit_records SET indexed = {INDEXED} WHERE number IN ({})",
                    numbers.join(",")
                ))?;
            }
            transaction.commit()?;
            Ok(records.len())
        })?;
        if found < BATCH {
            return Ok(());
        }
    }
}

impl Unindexed {
    fn new(number: i64, record: &Record) -> Self {
        Self {
            number,
            user_id: record.user_id.clone(),
            agent_id: record.agent_id.clone(),
            text: record.text.clone(),
            sketch: record.embedding.as_deref().and_then(index::sketch),
            created_at: record.created_at.timestamp_micros(),
        }
    }
}

impl Store for MySqlStore {
    fn insert(&self, record: &Record) -> Result<()> {
        check_length("id", &record.id)?;
        check_length("user_id", &record.user_id)?;
        record.agent_id.as_deref().map_or(Ok(()), |id| check_length("agent_id", id))?;
        let mut connection = self.connection()?;
        let params = params! {
            "id" => &record.id,
            "user_id" => &record.user_id,
            "agent_id" => &record.agent_id,
            "text" => &record.text,
            "source" => &record.source,
            "metadata" => to_json(&record.metadata)?,
            "embedding" => record.embedding.as_deref().map(pack),
            "created_at" => record.created_at.naive_utc(),
            "updated_at" => record.updated_at.naive_utc(),
            "version" => record.version,
            "valid_from" => record.valid_from.naive_utc(),
            "expires_at" => record.expires_at.map(|time| time.naive_utc()),
        };
        retry(|| {
            let mut transaction = connection.start_transaction(TxOpts::default())?;
            transaction.exec_drop(
                format!(
                    "INSERT INTO memorbit_records
                        (id, user_id, agent_id, text, source, metadata, embedding, created_at,
                         updated_at, version, valid_from, indexed, expires_at)
                     VALUES (:id, :user_id, :agent_id, :text, :source, :metadata, :embedding,
                         :created_at, :updated_at, :version, :valid_from, {}, :expires_at)",
                    INDEXED.replace("version", ":version")
                ),
                &params,
            )?;
            let number = transaction.last_insert_id().unwrap_or_default().cast_signed();
            index_records(&mut transaction, &[Unindexed::new(number, record)])?;
            Ok(transaction.commit()?)
        })
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let row = self.connection()?.exec_first(
            format!("{SELECT_CURRENT} {LIVE} AND id = :id"),
            params! { "user_id" => &scope.user_id, "agent_id" => &scope.agent_id, "id" => id },
        )?;
        row.map(to_record).transpose()
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        // MySQL has no way to say "no limit" other than a very large one.
        let limit = limit.map_or(u64::MAX, |limit| limit as u64);
        let rows: Vec<Row> = self.connection()?.exec(
            format!("{SELECT_CURRENT} {LIVE} ORDER BY created_at DESC, id DESC LIMIT :limit"),
            params! {
                "user_id" => &scope.user_id, "agent_id" => &scope.agent_id, "limit" => limit,
            },
        )?;
        rows.into_iter().map(to_record).collect()
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let rows: Vec<Row> = self.connection()?.exec(
            format!(
                "{SELECT_CURRENT} AND id = :id UNION ALL {SELECT_REPLACED} AND r.id = :id
                 ORDER BY version DESC"
            ),
            params! { "user_id" => &scope.user_id, "agent_id" => &scope.agent_id, "id" => id },
        )?;
        rows.into_iter().map(to_record).collect()
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        let mut connection = self.connection()?;
        retry(|| {
            let mut transaction = connection.start_transaction(TxOpts::default())?;
            // Locking the row makes other updates of this record wait for this one.
            let row = transaction.exec_first(
                format!("{SELECT_CURRENT} {LIVE} AND id = :id FOR UPDATE"),
                params! { "user_id" => &scope.user_id, "agent_id" => &scope.agent_id, "id" => id },
            )?;
            let Some(row) = row else { return Ok(None) };
            let Revision { current, replaced } = to_record(row)?.revise(changes);
            if let Some(old) = replaced {
                transaction.exec_drop(
                    "INSERT INTO memorbit_history
                        (id, version, text, source, metadata, embedding, updated_at, valid_from,
                         valid_to)
                     VALUES (:id, :version, :text, :source, :metadata, :embedding, :updated_at,
                         :valid_from, :valid_to)",
                    params! {
                        "id" => &old.id,
                        "version" => old.version,
                        "text" => &old.text,
                        "source" => &old.source,
                        "metadata" => to_json(&old.metadata)?,
                        "embedding" => old.embedding.as_deref().map(pack),
                        "updated_at" => old.updated_at.naive_utc(),
                        "valid_from" => old.valid_from.naive_utc(),
                        "valid_to" => old.valid_to.map(|time| time.naive_utc()),
                    },
                )?;
            }
            transaction.exec_drop(
                format!(
                    "UPDATE memorbit_records SET
                        text = :text, source = :source, metadata = :metadata,
                        embedding = :embedding, updated_at = :updated_at, version = :version,
                        valid_from = :valid_from, indexed = IF(:reindex, {}, indexed),
                        expires_at = :expires_at
                     WHERE id = :id",
                    INDEXED.replace("version", ":version")
                ),
                params! {
                    "id" => &current.id,
                    "text" => &current.text,
                    "source" => &current.source,
                    "metadata" => to_json(&current.metadata)?,
                    "embedding" => current.embedding.as_deref().map(pack),
                    "updated_at" => current.updated_at.naive_utc(),
                    "version" => current.version,
                    "valid_from" => current.valid_from.naive_utc(),
                    "reindex" => changes.text.is_some(),
                    "expires_at" => current.expires_at.map(|time| time.naive_utc()),
                },
            )?;
            if changes.text.is_some() {
                let number = "SELECT number FROM memorbit_records WHERE id = ?";
                let number = transaction.exec_first(number, (&current.id,))?.unwrap_or_default();
                unindex(&mut transaction, number)?;
                index_records(&mut transaction, &[Unindexed::new(number, &current)])?;
            }
            transaction.commit()?;
            Ok(Some(current))
        })
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let mut connection = self.connection()?;
        let params =
            params! { "id" => id, "user_id" => &scope.user_id, "agent_id" => &scope.agent_id };
        retry(|| {
            Ok(connection.exec_drop(
                "DELETE FROM memorbit_records
                 WHERE id = :id AND user_id = :user_id
                     AND (agent_id IS NULL OR agent_id = :agent_id)",
                &params,
            )?)
        })?;
        Ok(connection.affected_rows() > 0)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let mut connection = self.connection()?;
        let params = params! { "user_id" => user_id, "agent_id" => agent_id };
        retry(|| {
            Ok(connection.exec_drop(
                "DELETE FROM memorbit_records
                 WHERE user_id = :user_id AND (:agent_id IS NULL OR agent_id = :agent_id)",
                &params,
            )?)
        })?;
        Ok(connection.affected_rows())
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        let mut connection = self.connection()?;
        let params = params! { "now" => now.naive_utc() };
        retry(|| {
            Ok(connection
                .exec_drop("DELETE FROM memorbit_records WHERE expires_at <= :now", &params)?)
        })?;
        Ok(connection.affected_rows())
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        Ok(self.connection()?.query_map(
            format!(
                "SELECT id, user_id, agent_id, text FROM memorbit_records
                 WHERE embedding IS NULL {LIVE}"
            ),
            |(id, user_id, agent_id, text)| Unembedded {
                id,
                scope: Scope { user_id, agent_id, space: None },
                text,
            },
        )?)
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        let mut connection = self.connection()?;
        let params = params! { "name" => &model.name, "dimensions" => model.dimensions };
        retry(|| {
            // Assigning id to itself keeps the saved row. INSERT IGNORE would also
            // hide other errors.
            Ok(connection.exec_drop(
                "INSERT INTO memorbit_embedding (id, name, dimensions)
                 VALUES (1, :name, :dimensions) ON DUPLICATE KEY UPDATE id = id",
                &params,
            )?)
        })?;
        let mut row: Row = connection
            .query_first("SELECT name, dimensions FROM memorbit_embedding WHERE id = 1")?
            .ok_or_else(|| Error::storage("the embedding model was not saved"))?;
        Ok(EmbeddingModel {
            name: take(&mut row, "name")?,
            dimensions: take(&mut row, "dimensions")?,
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

impl From<mysql::Error> for Error {
    fn from(error: mysql::Error) -> Self {
        Self::storage(error)
    }
}

fn check_length(name: &str, value: &str) -> Result<()> {
    if value.chars().count() > MAX_ID_LENGTH {
        return Err(Error::Invalid(format!(
            "{name} must not be longer than {MAX_ID_LENGTH} characters in MySQL"
        )));
    }
    Ok(())
}

fn to_json(metadata: &Metadata) -> Result<String> {
    serde_json::to_string(metadata).map_err(Error::storage)
}

fn to_record(mut row: Row) -> Result<Record> {
    let metadata: String = take(&mut row, "metadata")?;
    Ok(Record {
        id: take(&mut row, "id")?,
        user_id: take(&mut row, "user_id")?,
        agent_id: take(&mut row, "agent_id")?,
        text: take(&mut row, "text")?,
        source: take(&mut row, "source")?,
        metadata: serde_json::from_str(&metadata).map_err(Error::storage)?,
        embedding: take::<Option<Vec<u8>>>(&mut row, "embedding")?.as_deref().map(unpack),
        created_at: take::<NaiveDateTime>(&mut row, "created_at")?.and_utc(),
        updated_at: take::<NaiveDateTime>(&mut row, "updated_at")?.and_utc(),
        version: take(&mut row, "version")?,
        valid_from: take::<NaiveDateTime>(&mut row, "valid_from")?.and_utc(),
        valid_to: take::<Option<NaiveDateTime>>(&mut row, "valid_to")?.map(|time| time.and_utc()),
        expires_at: take::<Option<NaiveDateTime>>(&mut row, "expires_at")?
            .map(|time| time.and_utc()),
    })
}

fn take<T: FromValue>(row: &mut Row, column: &str) -> Result<T> {
    row.take_opt(column)
        .ok_or_else(|| Error::storage(format!("the result has no column {column}")))?
        .map_err(Error::storage)
}
