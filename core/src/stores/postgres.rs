use std::path::PathBuf;
use std::time::Duration;

use native_tls::{Certificate, TlsConnector};
use postgres::config::SslMode;
use postgres::types::{ToSql, Type};
use postgres::{Config, Row};
use postgres_native_tls::MakeTlsConnector;
use r2d2_postgres::{PostgresConnectionManager, r2d2};

use super::{pack, unpack};
use crate::{Changes, Error, Metadata, Record, Result, Revision, Scope, Store};

// Replaced versions live in their own table, so searches never read them, and
// the foreign key deletes them together with their record.
//
// The lock stops processes that start together from racing to create the table.
//
// Supabase can serve tables over a public web API through its "anon" role. Row
// level security with no policies keeps memories out of that API. The tables'
// owner, which is the role this store connects as, is not affected.
const SCHEMA: &str = "
BEGIN;
SELECT pg_advisory_xact_lock(hashtext('memorbit_records'));
CREATE TABLE IF NOT EXISTS memorbit_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    agent_id TEXT,
    text TEXT NOT NULL,
    metadata JSON NOT NULL,
    embedding BYTEA,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    version INTEGER NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS memorbit_records_scope
    ON memorbit_records (user_id, agent_id, created_at);
CREATE TABLE IF NOT EXISTS memorbit_history (
    id TEXT NOT NULL REFERENCES memorbit_records (id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata JSON NOT NULL,
    embedding BYTEA,
    updated_at TIMESTAMPTZ NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (id, version)
);
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'anon') THEN
        ALTER TABLE memorbit_records ENABLE ROW LEVEL SECURITY;
        ALTER TABLE memorbit_history ENABLE ROW LEVEL SECURITY;
    END IF;
END $$;
COMMIT;
";
const SELECT_CURRENT: &str = "
SELECT id, user_id, agent_id, text, metadata::text AS metadata, embedding, created_at,
       updated_at, version, valid_from, NULL::timestamptz AS valid_to
FROM memorbit_records
WHERE user_id = $1 AND (agent_id IS NULL OR agent_id = $2)";
const SELECT_REPLACED: &str = "
SELECT r.id, r.user_id, r.agent_id, h.text, h.metadata::text, h.embedding, r.created_at,
       h.updated_at, h.version, h.valid_from, h.valid_to
FROM memorbit_history h JOIN memorbit_records r ON r.id = h.id
WHERE r.user_id = $1 AND (r.agent_id IS NULL OR r.agent_id = $2)";

pub struct PostgresOptions {
    pub max_connections: u32,
    /// Turn off if the table exists and the connecting role may not create tables.
    pub create_table: bool,
    /// A PEM file with the certificate authority to trust. When set, the server's
    /// certificate and host name are checked. When not, the connection is
    /// encrypted if the server offers it but not checked, as psql does by default.
    pub ssl_root_cert: Option<PathBuf>,
}

impl Default for PostgresOptions {
    fn default() -> Self {
        Self { max_connections: 10, create_table: true, ssl_root_cert: None }
    }
}

/// Keeps memories in Postgres, including hosted Postgres such as Supabase.
pub struct PostgresStore {
    pool: r2d2::Pool<PostgresConnectionManager<MakeTlsConnector>>,
}

type Param<'a> = (&'a (dyn ToSql + Sync), Type);

impl PostgresStore {
    pub fn connect(url: &str, options: PostgresOptions) -> Result<Self> {
        if options.max_connections == 0 {
            return Err(Error::Invalid("max_connections must be at least 1".into()));
        }
        let mut config: Config = url.parse()?;
        if config.get_connect_timeout().is_none() {
            config.connect_timeout(Duration::from_secs(10));
        }
        let mut tls = TlsConnector::builder();
        if let Some(path) = &options.ssl_root_cert {
            let pem = std::fs::read(path).map_err(Error::storage)?;
            tls.disable_built_in_roots(true)
                .add_root_certificate(Certificate::from_pem(&pem).map_err(Error::storage)?);
            config.ssl_mode(SslMode::Require);
        } else {
            tls.danger_accept_invalid_certs(true).danger_accept_invalid_hostnames(true);
        }
        let tls = MakeTlsConnector::new(tls.build().map_err(Error::storage)?);

        // Connect once outside the pool: the pool would hide a wrong password
        // behind a timeout.
        let mut client = config.connect(tls.clone())?;
        if options.create_table {
            client.batch_execute(SCHEMA)?;
        }
        drop(client);

        let pool = r2d2::Pool::builder()
            .max_size(options.max_connections)
            .min_idle(Some(0))
            .build_unchecked(PostgresConnectionManager::new(config, tls));
        Ok(Self { pool })
    }

    /// Runs one statement. `query_typed` avoids named prepared statements, which
    /// do not work through transaction poolers such as Supabase's.
    fn run(&self, sql: &str, params: &[Param<'_>]) -> Result<Vec<Row>> {
        Ok(self.pool.get().map_err(Error::storage)?.query_typed(sql, params)?)
    }
}

impl Store for PostgresStore {
    fn insert(&self, record: &Record) -> Result<()> {
        self.run(
            "INSERT INTO memorbit_records
                (id, user_id, agent_id, text, metadata, embedding, created_at, updated_at,
                 version, valid_from)
             VALUES ($1, $2, $3, $4, $5::json, $6, $7, $8, $9, $10)",
            &[
                (&record.id, Type::TEXT),
                (&record.user_id, Type::TEXT),
                (&record.agent_id, Type::TEXT),
                (&record.text, Type::TEXT),
                (&to_json(&record.metadata)?, Type::TEXT),
                (&record.embedding.as_deref().map(pack), Type::BYTEA),
                (&record.created_at, Type::TIMESTAMPTZ),
                (&record.updated_at, Type::TIMESTAMPTZ),
                (&record.version, Type::INT4),
                (&record.valid_from, Type::TIMESTAMPTZ),
            ],
        )?;
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let rows = self.run(
            &format!("{SELECT_CURRENT} AND id = $3"),
            &[(&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT), (&id, Type::TEXT)],
        )?;
        rows.first().map(to_record).transpose()
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        // Postgres reads a null limit as no limit.
        let limit = limit.map(|limit| i64::try_from(limit).unwrap_or(i64::MAX));
        let rows = self.run(
            &format!("{SELECT_CURRENT} ORDER BY created_at DESC, id DESC LIMIT $3"),
            &[(&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT), (&limit, Type::INT8)],
        )?;
        rows.iter().map(to_record).collect()
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let rows = self.run(
            &format!(
                "{SELECT_CURRENT} AND id = $3 UNION ALL {SELECT_REPLACED} AND r.id = $3
                 ORDER BY version DESC"
            ),
            &[(&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT), (&id, Type::TEXT)],
        )?;
        rows.iter().map(to_record).collect()
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        let mut client = self.pool.get().map_err(Error::storage)?;
        let mut transaction = client.transaction()?;
        // Locking the row makes other updates of this record wait for this one.
        let rows = transaction.query_typed(
            &format!("{SELECT_CURRENT} AND id = $3 FOR UPDATE"),
            &[(&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT), (&id, Type::TEXT)],
        )?;
        let Some(row) = rows.first() else { return Ok(None) };
        let Revision { current, replaced } = to_record(row)?.revise(changes);
        if let Some(old) = replaced {
            transaction.query_typed(
                "INSERT INTO memorbit_history
                    (id, version, text, metadata, embedding, updated_at, valid_from, valid_to)
                 VALUES ($1, $2, $3, $4::json, $5, $6, $7, $8)",
                &[
                    (&old.id, Type::TEXT),
                    (&old.version, Type::INT4),
                    (&old.text, Type::TEXT),
                    (&to_json(&old.metadata)?, Type::TEXT),
                    (&old.embedding.as_deref().map(pack), Type::BYTEA),
                    (&old.updated_at, Type::TIMESTAMPTZ),
                    (&old.valid_from, Type::TIMESTAMPTZ),
                    (&old.valid_to, Type::TIMESTAMPTZ),
                ],
            )?;
        }
        transaction.query_typed(
            "UPDATE memorbit_records SET
                text = $2, metadata = $3::json, embedding = $4, updated_at = $5, version = $6,
                valid_from = $7
             WHERE id = $1",
            &[
                (&current.id, Type::TEXT),
                (&current.text, Type::TEXT),
                (&to_json(&current.metadata)?, Type::TEXT),
                (&current.embedding.as_deref().map(pack), Type::BYTEA),
                (&current.updated_at, Type::TIMESTAMPTZ),
                (&current.version, Type::INT4),
                (&current.valid_from, Type::TIMESTAMPTZ),
            ],
        )?;
        transaction.commit()?;
        Ok(Some(current))
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let rows = self.run(
            "DELETE FROM memorbit_records
             WHERE id = $1 AND user_id = $2 AND (agent_id IS NULL OR agent_id = $3)
             RETURNING id",
            &[(&id, Type::TEXT), (&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT)],
        )?;
        Ok(!rows.is_empty())
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let rows = self.run(
            "WITH deleted AS (
                DELETE FROM memorbit_records
                WHERE user_id = $1 AND ($2 IS NULL OR agent_id = $2) RETURNING 1
             ) SELECT count(*) FROM deleted",
            &[(&user_id, Type::TEXT), (&agent_id, Type::TEXT)],
        )?;
        Ok(rows[0].get::<_, i64>(0) as u64)
    }
}

impl From<postgres::Error> for Error {
    fn from(error: postgres::Error) -> Self {
        Self::storage(error)
    }
}

fn to_json(metadata: &Metadata) -> Result<String> {
    serde_json::to_string(metadata).map_err(Error::storage)
}

fn to_record(row: &Row) -> Result<Record> {
    Ok(Record {
        id: row.try_get("id")?,
        user_id: row.try_get("user_id")?,
        agent_id: row.try_get("agent_id")?,
        text: row.try_get("text")?,
        metadata: serde_json::from_str(row.try_get("metadata")?).map_err(Error::storage)?,
        embedding: row.try_get::<_, Option<&[u8]>>("embedding")?.map(unpack),
        created_at: row.try_get("created_at")?,
        updated_at: row.try_get("updated_at")?,
        version: row.try_get("version")?,
        valid_from: row.try_get("valid_from")?,
        valid_to: row.try_get("valid_to")?,
    })
}
