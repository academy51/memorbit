use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::types::Type;
use rusqlite::{
    Connection, ErrorCode, OptionalExtension, Row, Transaction, TransactionBehavior, params,
};

use super::{pack, unpack, upgrades};
use crate::{Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, Store};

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
/// See upgrades.rs.
const UPGRADES: [fn(&Transaction<'_>) -> rusqlite::Result<()>; 1] = [create_tables];

const SELECT_CURRENT: &str = "
SELECT id, user_id, agent_id, text, source, metadata, embedding, created_at, updated_at,
       version, valid_from, NULL AS valid_to
FROM memorbit_records
WHERE user_id = ?1 AND (agent_id IS NULL OR agent_id = ?2)";
const SELECT_REPLACED: &str = "
SELECT r.id, r.user_id, r.agent_id, h.text, h.source, h.metadata, h.embedding,
       r.created_at, h.updated_at, h.version, h.valid_from, h.valid_to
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

impl Store for SqliteStore {
    fn insert(&self, record: &Record) -> Result<()> {
        self.lock().execute(
            "INSERT INTO memorbit_records
                (id, user_id, agent_id, text, metadata, embedding, created_at, updated_at,
                 version, valid_from, source)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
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
            ],
        )?;
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        Ok(self
            .lock()
            .query_row(
                &format!("{SELECT_CURRENT} AND id = ?3"),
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
            "{SELECT_CURRENT} ORDER BY created_at DESC, id DESC LIMIT ?3"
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
                &format!("{SELECT_CURRENT} AND id = ?3"),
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
                valid_from = ?7, source = ?8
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
            ],
        )?;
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

fn to_record(row: &Row<'_>) -> rusqlite::Result<Record> {
    let time = |column: &str| -> rusqlite::Result<DateTime<Utc>> {
        row.get::<_, String>(column)?.parse().map_err(|error| invalid(row, column, error))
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
        created_at: time("created_at")?,
        updated_at: time("updated_at")?,
        version: row.get("version")?,
        valid_from: time("valid_from")?,
        valid_to: match row.get::<_, Option<String>>("valid_to")? {
            None => None,
            Some(_) => Some(time("valid_to")?),
        },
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
