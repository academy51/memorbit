use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::types::Type;
use rusqlite::{
    CachedStatement, Connection, ErrorCode, OptionalExtension, Row, ToSql, Transaction,
    TransactionBehavior, params,
};

use super::index::{INDEXED, Member, Past, QuerySketch, Shortlist};
use super::{index, pack, unpack, upgrades};
use crate::ranking::{count_words, query_words};
use crate::{
    Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, SearchResult, Store,
    Unembedded,
};

// Replaced versions live in their own table, so searches never read them, and
// the foreign key deletes them together with their record.
const TABLES: &str = "
CREATE TABLE IF NOT EXISTS memorbit_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    agent_id TEXT,
    text TEXT NOT NULL,
    source TEXT,
    metadata TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL,
    valid_from TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memorbit_records_scope
    ON memorbit_records (user_id, agent_id, created_at);
CREATE TABLE IF NOT EXISTS memorbit_history (
    id TEXT NOT NULL REFERENCES memorbit_records (id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    text TEXT NOT NULL,
    source TEXT,
    metadata TEXT NOT NULL,
    embedding BLOB,
    updated_at TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS memorbit_embedding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT,
    dimensions INTEGER NOT NULL
);
";

// See index.rs. A record's number stands for its id, and "indexed" tells which
// version of the record the index has. It falls behind when an older memorbit, which
// has no index, is still writing. The next search of that user then catches up.
const SEARCH_INDEX: &str = "
ALTER TABLE memorbit_records ADD COLUMN number INTEGER;
ALTER TABLE memorbit_records ADD COLUMN indexed INTEGER;
CREATE UNIQUE INDEX memorbit_records_number ON memorbit_records (number);
CREATE INDEX memorbit_records_unindexed
    ON memorbit_records (user_id) WHERE indexed IS NOT version;
CREATE TABLE memorbit_words (
    word INTEGER NOT NULL,
    number INTEGER NOT NULL REFERENCES memorbit_records (number) ON DELETE CASCADE,
    count INTEGER NOT NULL,
    PRIMARY KEY (word, number)
) WITHOUT ROWID;
CREATE INDEX memorbit_words_number ON memorbit_words (number);
CREATE TABLE memorbit_sketches (
    scope INTEGER NOT NULL,
    number INTEGER NOT NULL REFERENCES memorbit_records (number) ON DELETE CASCADE,
    created_at INTEGER NOT NULL,
    words INTEGER NOT NULL,
    sketch BLOB,
    PRIMARY KEY (scope, number)
) WITHOUT ROWID;
CREATE INDEX memorbit_sketches_number ON memorbit_sketches (number);
";

/// When a memory stops being found. Null means never.
const EXPIRY: &str = "
ALTER TABLE memorbit_records ADD COLUMN expires_at TEXT;
CREATE INDEX memorbit_records_expiry
    ON memorbit_records (expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX memorbit_records_user_expiry
    ON memorbit_records (user_id, expires_at) WHERE expires_at IS NOT NULL;
";

/// Finds the records that were indexed by other word rules. See INDEXED in index.rs.
const WORD_RULES_2: &str = "
DROP INDEX memorbit_records_unindexed;
CREATE INDEX memorbit_records_unindexed
    ON memorbit_records (user_id) WHERE indexed IS NOT version * 256 + 2;
";

/// See upgrades.rs.
const UPGRADES: [fn(&Transaction<'_>) -> rusqlite::Result<()>; 4] = [
    create_tables,
    |transaction| transaction.execute_batch(SEARCH_INDEX),
    |transaction| transaction.execute_batch(EXPIRY),
    |transaction| transaction.execute_batch(WORD_RULES_2),
];

const SELECT_CURRENT: &str = "
SELECT number, id, user_id, agent_id, text, source, metadata, embedding, created_at, updated_at,
       version, valid_from, NULL AS valid_to, expires_at
FROM memorbit_records
WHERE user_id = ?1 AND (agent_id IS NULL OR agent_id = ?2)";
/// Leaves out what has expired. SQLite's own clock stops at milliseconds, which is
/// close enough here.
const LIVE: &str = "AND (expires_at IS NULL OR expires_at > strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))";
const SELECT_REPLACED: &str = "
SELECT r.number, r.id, r.user_id, r.agent_id, h.text, h.source, h.metadata, h.embedding,
       r.created_at, h.updated_at, h.version, h.valid_from, h.valid_to, NULL AS expires_at
FROM memorbit_history h JOIN memorbit_records r ON r.id = h.id
WHERE r.user_id = ?1 AND (r.agent_id IS NULL OR r.agent_id = ?2)";

/// Keeps memories in one SQLite file. Safe to share between threads.
pub struct SqliteStore {
    connection: Mutex<Connection>,
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut connection = Connection::open(path)?;
        use_wal(&connection)?;
        connection.execute_batch("PRAGMA foreign_keys = ON;")?;
        if upgrades::needed(saved_version(&connection)?, UPGRADES.len())? {
            upgrade(&mut connection)?;
        }
        Ok(Self { connection: Mutex::new(connection) })
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        self.connection.lock().unwrap_or_else(PoisonError::into_inner)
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
        let mut connection = self.lock();
        catch_up(&mut connection, &scope.user_id)?;
        // One transaction, so that every step sees the same memories.
        let connection = connection.transaction()?;
        let keys = |word: &str| {
            let key = |agent_id| index::word_key(&scope.user_id, agent_id, word);
            // Without an agent both are the same.
            [key(None), key(scope.agent_id.as_deref())]
        };

        let sketch = QuerySketch::new(embedding);
        let [shared, own] = keys("");
        let mut members = connection
            .prepare_cached(
                "SELECT number, created_at, words, sketch FROM memorbit_sketches
                 WHERE scope IN (?1, ?2) AND number NOT IN (
                     SELECT number FROM memorbit_records
                     WHERE user_id = ?3 AND expires_at <= ?4 AND number IS NOT NULL
                 )",
            )?
            .query_map(params![shared, own, scope.user_id, to_text(Utc::now())], |row| {
                Ok(Member {
                    number: row.get(0)?,
                    created_at: row.get(1)?,
                    words: row.get(2)?,
                    similarity: sketch.similarity(row.get_ref(3)?.as_blob_or_null()?),
                })
            })?
            .collect::<Result<_, _>>()?;
        let past = match as_of {
            None => Past::default(),
            Some(as_of) => {
                let replaced = connection
                    .prepare_cached(&format!(
                        "{SELECT_REPLACED} AND h.valid_from <= ?3 AND h.valid_to > ?3"
                    ))?
                    .query_map(params![scope.user_id, scope.agent_id, to_text(as_of)], |row| {
                        Ok((row.get("number")?, to_record(row)?))
                    })?
                    .collect::<Result<_, _>>()?;
                Past::new(as_of, replaced, &mut members, &sketch)
            }
        };
        let mut shortlist = Shortlist::new(members);
        for word in query_words(query) {
            let mut hits: Vec<_> = connection
                .prepare_cached("SELECT number, count FROM memorbit_words WHERE word IN (?1, ?2)")?
                .query_map(keys(&word), |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<Result<_, _>>()?;
            hits.extend(past.hits(&word));
            shortlist.add_word(&hits);
        }
        let count = index::candidates(limit, embedding);

        let mut find: CachedStatement<'_> = connection
            .prepare_cached("SELECT embedding FROM memorbit_records WHERE number = ?1")?;
        let mut candidates = Vec::new();
        for candidate in shortlist.best(count, embedding.is_some()) {
            let mut theirs = past.embedding(candidate.number).map(<[f32]>::to_vec);
            if embedding.is_some() && theirs.is_none() {
                let read = |row: &Row<'_>| Ok(row.get_ref(0)?.as_blob_or_null()?.map(unpack));
                theirs = find.query_row([candidate.number], read).optional()?.flatten();
            }
            candidates.push((candidate, theirs));
        }

        let mut get =
            connection.prepare_cached(&format!("{SELECT_CURRENT} {LIVE} AND number = ?3"))?;
        let mut results = Vec::new();
        for (number, score) in index::rank_candidates(candidates, embedding, limit) {
            let params = params![scope.user_id, scope.agent_id, past.current(number)];
            let current = get.query_row(params, to_record).optional()?;
            let record = current.and_then(|current| past.version(number, current));
            results.extend(record.map(|record| SearchResult { record, score }));
        }
        Ok(results)
    }
}

/// Lets others read while one connection writes. SQLite doesn't wait for its turn
/// here, as it does elsewhere, so a second process that opens a new file at the
/// same moment would fail.
fn use_wal(connection: &Connection) -> rusqlite::Result<()> {
    let start = Instant::now();
    loop {
        match connection.execute_batch("PRAGMA journal_mode = WAL;") {
            Err(error)
                if error.sqlite_error_code() == Some(ErrorCode::DatabaseBusy)
                    && start.elapsed() < Duration::from_secs(5) =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            result => return result,
        }
    }
}

fn saved_version(connection: &Connection) -> Result<usize> {
    if !has_column(connection, "memorbit_upgrades", "version")? {
        return Ok(0);
    }
    let version = "SELECT coalesce(max(version), 0) FROM memorbit_upgrades";
    let version: i64 = connection.query_row(version, [], |row| row.get(0))?;
    usize::try_from(version).map_err(Error::storage)
}

fn upgrade(connection: &mut Connection) -> Result<()> {
    // Another process may be upgrading too, so look again once it is our turn.
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let saved = saved_version(&transaction)?;
    upgrades::needed(saved, UPGRADES.len())?;
    transaction.execute_batch(
        "CREATE TABLE IF NOT EXISTS memorbit_upgrades (
            version INTEGER PRIMARY KEY, upgraded_at TEXT NOT NULL
         )",
    )?;
    for (i, upgrade) in UPGRADES.iter().enumerate().skip(saved) {
        upgrade(&transaction)?;
        transaction.execute(
            "INSERT INTO memorbit_upgrades (version, upgraded_at) VALUES (?1, ?2)",
            params![i as i64 + 1, to_text(Utc::now())],
        )?;
    }
    Ok(transaction.commit()?)
}

fn create_tables(transaction: &Transaction<'_>) -> rusqlite::Result<()> {
    transaction.execute_batch(TABLES)?;
    // The very first tables, from before versions were counted, had no source.
    for table in ["memorbit_records", "memorbit_history"] {
        if !has_column(transaction, table, "source")? {
            transaction.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN source TEXT"))?;
        }
    }
    Ok(())
}

fn has_column(connection: &Connection, table: &str, column: &str) -> rusqlite::Result<bool> {
    connection
        .prepare("SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2")?
        .exists(params![table, column])
}

/// Brings the index up to date with a record that was just saved.
fn index_record(transaction: &Transaction<'_>, id: &str) -> rusqlite::Result<()> {
    let run = |sql: &str, params: &[&dyn ToSql]| transaction.prepare_cached(sql)?.execute(params);
    let mut find = transaction.prepare_cached(
        "SELECT user_id, agent_id, text, embedding, created_at, number
         FROM memorbit_records WHERE id = ?1",
    )?;
    let mut rows = find.query([id])?;
    let Some(row) = rows.next()? else { return Ok(()) };
    let (user_id, agent_id): (String, Option<String>) = (row.get(0)?, row.get(1)?);
    let (counts, words) = count_words(row.get_ref(2)?.as_str()?);
    let sketch = row.get_ref(3)?.as_blob_or_null()?.and_then(|bytes| index::sketch(&unpack(bytes)));
    let created_at = to_time(row, "created_at")?.timestamp_micros();

    let number = match row.get("number")? {
        Some(number) => number,
        None => transaction
            .prepare_cached("SELECT coalesce(max(number), 0) + 1 FROM memorbit_records")?
            .query_row([], |row| row.get::<_, i64>(0))?,
    };
    // A new number can have entries too, if something without foreign keys, such as
    // the sqlite3 shell, deleted the record that had it before.
    run("DELETE FROM memorbit_words WHERE number = ?1", &[&number])?;
    run("DELETE FROM memorbit_sketches WHERE number = ?1", &[&number])?;
    run(
        &format!("UPDATE memorbit_records SET number = ?2, indexed = {INDEXED} WHERE id = ?1"),
        &[&id, &number],
    )?;
    let key = |word: &str| index::word_key(&user_id, agent_id.as_deref(), word);
    for (word, count) in counts {
        run(
            "INSERT INTO memorbit_words (word, number, count) VALUES (?1, ?2, ?3)",
            &[&key(&word), &number, &count],
        )?;
    }
    run(
        "INSERT INTO memorbit_sketches (scope, number, created_at, words, sketch)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        &[&key(""), &number, &created_at, &words, &sketch],
    )?;
    Ok(())
}

/// Indexes what an older memorbit has written or indexed for this user.
fn catch_up(connection: &mut Connection, user_id: &str) -> Result<()> {
    let unindexed =
        format!("FROM memorbit_records WHERE user_id = ?1 AND indexed IS NOT {INDEXED}");
    let found = |connection: &Connection| {
        connection.prepare_cached(&format!("SELECT 1 {unindexed} LIMIT 1"))?.exists([user_id])
    };
    if !found(connection)? {
        return Ok(());
    }
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let ids: Vec<String> = transaction
        .prepare(&format!("SELECT id {unindexed} ORDER BY created_at"))?
        .query_map([user_id], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    for id in ids {
        index_record(&transaction, &id)?;
    }
    Ok(transaction.commit()?)
}

impl Store for SqliteStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let mut connection = self.lock();
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        transaction.execute(
            "INSERT INTO memorbit_records
                (id, user_id, agent_id, text, metadata, embedding, created_at, updated_at,
                 version, valid_from, source, expires_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                record.id,
                record.user_id,
                record.agent_id,
                record.text,
                to_json(&record.metadata)?,
                record.embedding.as_deref().map(pack),
                to_text(record.created_at),
                to_text(record.updated_at),
                record.version,
                to_text(record.valid_from),
                record.source,
                record.expires_at.map(to_text),
            ],
        )?;
        index_record(&transaction, &record.id)?;
        Ok(transaction.commit()?)
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        Ok(self
            .lock()
            .query_row(
                &format!("{SELECT_CURRENT} {LIVE} AND id = ?3"),
                params![scope.user_id, scope.agent_id, id],
                to_record,
            )
            .optional()?)
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        // SQLite reads a negative limit as no limit.
        let limit = limit.map_or(-1, |limit| i64::try_from(limit).unwrap_or(i64::MAX));
        let connection = self.lock();
        let mut statement = connection.prepare_cached(&format!(
            "{SELECT_CURRENT} {LIVE} ORDER BY created_at DESC, id DESC LIMIT ?3"
        ))?;
        let rows = statement.query_map(params![scope.user_id, scope.agent_id, limit], to_record)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let connection = self.lock();
        let mut statement = connection.prepare_cached(&format!(
            "{SELECT_CURRENT} AND id = ?3 UNION ALL {SELECT_REPLACED} AND r.id = ?3
             ORDER BY version DESC"
        ))?;
        let rows = statement.query_map(params![scope.user_id, scope.agent_id, id], to_record)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        let mut connection = self.lock();
        // Take the write lock before reading, so no other process can change the
        // record in between.
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let found = transaction
            .query_row(
                &format!("{SELECT_CURRENT} {LIVE} AND id = ?3"),
                params![scope.user_id, scope.agent_id, id],
                to_record,
            )
            .optional()?;
        let Some(record) = found else { return Ok(None) };
        let Revision { current, replaced } = record.revise(changes);
        if let Some(old) = replaced {
            transaction.execute(
                "INSERT INTO memorbit_history
                    (id, version, text, metadata, embedding, updated_at, valid_from, valid_to,
                     source)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    old.id,
                    old.version,
                    old.text,
                    to_json(&old.metadata)?,
                    old.embedding.as_deref().map(pack),
                    to_text(old.updated_at),
                    to_text(old.valid_from),
                    old.valid_to.map(to_text),
                    old.source,
                ],
            )?;
        }
        transaction.execute(
            "UPDATE memorbit_records SET
                text = ?2, metadata = ?3, embedding = ?4, updated_at = ?5, version = ?6,
                valid_from = ?7, source = ?8, expires_at = ?9
             WHERE id = ?1",
            params![
                current.id,
                current.text,
                to_json(&current.metadata)?,
                current.embedding.as_deref().map(pack),
                to_text(current.updated_at),
                current.version,
                to_text(current.valid_from),
                current.source,
                current.expires_at.map(to_text),
            ],
        )?;
        if changes.text.is_some() {
            index_record(&transaction, &current.id)?;
        }
        transaction.commit()?;
        Ok(Some(current))
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let deleted = self.lock().execute(
            "DELETE FROM memorbit_records
             WHERE id = ?1 AND user_id = ?2 AND (agent_id IS NULL OR agent_id = ?3)",
            params![id, scope.user_id, scope.agent_id],
        )?;
        Ok(deleted > 0)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let deleted = self.lock().execute(
            "DELETE FROM memorbit_records WHERE user_id = ?1 AND (?2 IS NULL OR agent_id = ?2)",
            params![user_id, agent_id],
        )?;
        Ok(deleted as u64)
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        let deleted = self
            .lock()
            .execute("DELETE FROM memorbit_records WHERE expires_at <= ?1", [to_text(now)])?;
        Ok(deleted as u64)
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        let connection = self.lock();
        let mut statement = connection.prepare(&format!(
            "SELECT id, user_id, agent_id, text FROM memorbit_records
             WHERE embedding IS NULL {LIVE}"
        ))?;
        let found = statement.query_map([], |row| {
            let scope = Scope { user_id: row.get(1)?, agent_id: row.get(2)?, space: None };
            Ok(Unembedded { id: row.get(0)?, scope, text: row.get(3)? })
        })?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        let connection = self.lock();
        connection.execute(
            "INSERT INTO memorbit_embedding (id, name, dimensions) VALUES (1, ?1, ?2)
             ON CONFLICT DO NOTHING",
            params![model.name, model.dimensions],
        )?;
        Ok(connection.query_row("SELECT name, dimensions FROM memorbit_embedding", [], |row| {
            Ok(EmbeddingModel { name: row.get(0)?, dimensions: row.get(1)? })
        })?)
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

impl From<rusqlite::Error> for Error {
    fn from(error: rusqlite::Error) -> Self {
        Self::storage(error)
    }
}

fn to_json(metadata: &Metadata) -> Result<String> {
    serde_json::to_string(metadata).map_err(Error::storage)
}

/// Always six decimals, so that text order is time order.
fn to_text(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Micros, true)
}

fn to_time(row: &Row<'_>, column: &str) -> rusqlite::Result<DateTime<Utc>> {
    row.get::<_, String>(column)?.parse().map_err(|error| invalid(row, column, error))
}

fn to_record(row: &Row<'_>) -> rusqlite::Result<Record> {
    let optional_time = |column: &str| match row.get::<_, Option<String>>(column)? {
        None => Ok(None),
        Some(_) => to_time(row, column).map(Some),
    };
    Ok(Record {
        id: row.get("id")?,
        user_id: row.get("user_id")?,
        agent_id: row.get("agent_id")?,
        text: row.get("text")?,
        source: row.get("source")?,
        metadata: serde_json::from_str(&row.get::<_, String>("metadata")?)
            .map_err(|error| invalid(row, "metadata", error))?,
        embedding: row.get::<_, Option<Vec<u8>>>("embedding")?.as_deref().map(unpack),
        created_at: to_time(row, "created_at")?,
        updated_at: to_time(row, "updated_at")?,
        version: row.get("version")?,
        valid_from: to_time(row, "valid_from")?,
        valid_to: optional_time("valid_to")?,
        expires_at: optional_time("expires_at")?,
    })
}

fn invalid(
    row: &Row<'_>,
    column: &str,
    error: impl std::error::Error + Send + Sync + 'static,
) -> rusqlite::Error {
    let index = row.as_ref().column_index(column).unwrap_or_default();
    rusqlite::Error::FromSqlConversionFailure(index, Type::Text, Box::new(error))
}
