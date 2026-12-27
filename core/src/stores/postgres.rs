use std::path::PathBuf;
use std::time::Duration;

use native_tls::{Certificate, TlsConnector};
use postgres::config::SslMode;
use postgres::types::{ToSql, Type};
use postgres::{Client, Config, GenericClient, Row};
use postgres_native_tls::MakeTlsConnector;
use r2d2_postgres::{PostgresConnectionManager, r2d2};

use super::upgrades;
use crate::{Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope, Store};

/// See upgrades.rs. Each entry ends by saving its version in memorbit_upgrades.
/// Supabase projects run the same SQL from supabase/migrations.
const UPGRADES: [&str; 1] =
    [concat!(include_str!("postgres.sql"), include_str!("postgres_upgrades.sql"))];
const SELECT_CURRENT: &str = "
SELECT id, user_id, agent_id, text, source, metadata::text AS metadata, embedding,
       created_at, updated_at, version, valid_from, NULL::timestamptz AS valid_to
FROM memorbit_records
WHERE user_id = $1 AND (agent_id IS NULL OR agent_id = $2)";
const SELECT_REPLACED: &str = "
SELECT r.id, r.user_id, r.agent_id, h.text, h.source, h.metadata::text, h.embedding,
       r.created_at, h.updated_at, h.version, h.valid_from, h.valid_to
FROM memorbit_history h JOIN memorbit_records r ON r.id = h.id
WHERE r.user_id = $1 AND (r.agent_id IS NULL OR r.agent_id = $2)";

pub struct PostgresOptions {
    pub max_connections: u32,
    /// Creates the tables, or upgrades them if they are from an older version. Turn
    /// off if the connecting role may not do that.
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
        let saved = saved_version(&mut client)?;
        if upgrades::needed(saved, UPGRADES.len())? {
            if !options.create_table {
                return Err(upgrades::not_allowed(saved, UPGRADES.len()));
            }
            upgrade(&mut client)?;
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

fn saved_version(client: &mut impl GenericClient) -> Result<usize> {
    let exists = "SELECT to_regclass('memorbit_upgrades') IS NOT NULL";
    if !client.query_typed(exists, &[])?[0].try_get::<_, bool>(0)? {
        return Ok(0);
    }
    let version = "SELECT coalesce(max(version), 0) FROM memorbit_upgrades";
    let version: i32 = client.query_typed(version, &[])?[0].try_get(0)?;
    usize::try_from(version).map_err(Error::storage)
}

fn upgrade(client: &mut Client) -> Result<()> {
    let mut transaction = client.transaction()?;
    // Processes that start together take turns, so look again once it is ours.
    transaction.batch_execute("SELECT pg_advisory_xact_lock(hashtext('memorbit_records'))")?;
    let saved = saved_version(&mut transaction)?;
    upgrades::needed(saved, UPGRADES.len())?;
    for upgrade in &UPGRADES[saved..] {
        transaction.batch_execute(upgrade)?;
    }
    Ok(transaction.commit()?)
}

impl Store for PostgresStore {
    fn insert(&self, record: &Record) -> Result<()> {
        self.run(
            "INSERT INTO memorbit_records
                (id, user_id, agent_id, text, metadata, embedding, created_at, updated_at,
                 version, valid_from, source)
             VALUES ($1, $2, $3, $4, $5::json, $6, $7, $8, $9, $10, $11)",
            &[
                (&record.id, Type::TEXT),
                (&record.user_id, Type::TEXT),
                (&record.agent_id, Type::TEXT),
                (&record.text, Type::TEXT),
                (&to_json(&record.metadata)?, Type::TEXT),
                (&record.embedding, Type::FLOAT4_ARRAY),
                (&record.created_at, Type::TIMESTAMPTZ),
                (&record.updated_at, Type::TIMESTAMPTZ),
                (&record.version, Type::INT4),
                (&record.valid_from, Type::TIMESTAMPTZ),
                (&record.source, Type::TEXT),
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
                    (id, version, text, metadata, embedding, updated_at, valid_from, valid_to,
                     source)
                 VALUES ($1, $2, $3, $4::json, $5, $6, $7, $8, $9)",
                &[
                    (&old.id, Type::TEXT),
                    (&old.version, Type::INT4),
                    (&old.text, Type::TEXT),
                    (&to_json(&old.metadata)?, Type::TEXT),
                    (&old.embedding, Type::FLOAT4_ARRAY),
                    (&old.updated_at, Type::TIMESTAMPTZ),
                    (&old.valid_from, Type::TIMESTAMPTZ),
                    (&old.valid_to, Type::TIMESTAMPTZ),
                    (&old.source, Type::TEXT),
                ],
            )?;
        }
        transaction.query_typed(
            "UPDATE memorbit_records SET
                text = $2, metadata = $3::json, embedding = $4, updated_at = $5, version = $6,
                valid_from = $7, source = $8
             WHERE id = $1",
            &[
                (&current.id, Type::TEXT),
                (&current.text, Type::TEXT),
                (&to_json(&current.metadata)?, Type::TEXT),
                (&current.embedding, Type::FLOAT4_ARRAY),
                (&current.updated_at, Type::TIMESTAMPTZ),
                (&current.version, Type::INT4),
                (&current.valid_from, Type::TIMESTAMPTZ),
                (&current.source, Type::TEXT),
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

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        self.run(
            "INSERT INTO memorbit_embedding (id, name, dimensions) VALUES (1, $1, $2)
             ON CONFLICT DO NOTHING",
            &[(&model.name, Type::TEXT), (&i64::from(model.dimensions), Type::INT8)],
        )?;
        let rows = self.run("SELECT name, dimensions::int8 FROM memorbit_embedding", &[])?;
        let dimensions = u32::try_from(rows[0].try_get::<_, i64>(1)?).map_err(Error::storage)?;
        Ok(EmbeddingModel { name: rows[0].try_get(0)?, dimensions })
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
        source: row.try_get("source")?,
        metadata: serde_json::from_str(row.try_get("metadata")?).map_err(Error::storage)?,
        embedding: row.try_get("embedding")?,
        created_at: row.try_get("created_at")?,
        updated_at: row.try_get("updated_at")?,
        version: row.try_get("version")?,
        valid_from: row.try_get("valid_from")?,
        valid_to: row.try_get("valid_to")?,
    })
}
