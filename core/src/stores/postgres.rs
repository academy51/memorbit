use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use chrono::{DateTime, Utc};
use native_tls::{Certificate, TlsConnector};
use postgres::config::SslMode;
use postgres::types::{FromSql, ToSql, Type};
use postgres::{Client, Config, GenericClient, Row};
use postgres_native_tls::MakeTlsConnector;
use r2d2_postgres::{PostgresConnectionManager, r2d2};

use super::index::{self, INDEXED, Member, Past, QuerySketch, Shortlist};
use super::upgrades;
use crate::ranking::{self, count_words, query_words};
use crate::{
    BoxError, Changes, EmbeddingModel, Error, Metadata, Record, Result, Revision, Scope,
    SearchResult, Store, Unembedded,
};

/// See upgrades.rs. Each entry ends by saving its version in memorbit_upgrades.
/// Supabase projects run the same SQL from supabase/migrations.
const UPGRADES: [&str; 4] = [
    concat!(include_str!("postgres.sql"), include_str!("postgres_upgrades.sql")),
    include_str!("postgres_search_index.sql"),
    include_str!("postgres_expiry.sql"),
    include_str!("postgres_word_rules_2.sql"),
];
const SELECT_CURRENT: &str = "
SELECT id, user_id, agent_id, text, source, metadata::text AS metadata, embedding,
       created_at, updated_at, version, valid_from, NULL::timestamptz AS valid_to,
       expires_at
FROM memorbit_records
WHERE user_id = $1 AND (agent_id IS NULL OR agent_id = $2)";
/// Leaves out what has expired.
const LIVE: &str = "AND (expires_at IS NULL OR expires_at > now())";
const SELECT_REPLACED: &str = "
SELECT r.id, r.user_id, r.agent_id, h.text, h.source, h.metadata::text, h.embedding,
       r.created_at, h.updated_at, h.version, h.valid_from, h.valid_to,
       NULL::timestamptz AS expires_at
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
    /// The schema that pgvector is in, if the database has it.
    pgvector: Option<String>,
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
        let pgvector = client.query_typed(
            "SELECT quote_ident(n.nspname)
             FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
             WHERE e.extname = 'vector' AND has_schema_privilege(n.oid, 'USAGE')",
            &[],
        )?;
        let pgvector = pgvector.first().map(|row| row.try_get(0)).transpose()?;
        drop(client);

        let pool = r2d2::Pool::builder()
            .max_size(options.max_connections)
            .min_idle(Some(0))
            .build_unchecked(PostgresConnectionManager::new(config, tls));
        Ok(Self { pool, pgvector })
    }

    /// Indexes what an older memorbit has written or indexed for this user.
    fn catch_up(&self, user_id: &str) -> Result<()> {
        const BATCH: usize = 1000;
        loop {
            let rows = self.run(
                &format!(
                    "SELECT id, version, text, embedding FROM memorbit_records
                     WHERE user_id = $1 AND indexed IS DISTINCT FROM {INDEXED} LIMIT $2"
                ),
                &[(&user_id, Type::TEXT), (&(BATCH as i64), Type::INT8)],
            )?;
            let (mut ids, mut versions, mut words, mut sketches) = (vec![], vec![], vec![], vec![]);
            for row in &rows {
                ids.push(row.try_get::<_, &str>("id")?);
                versions.push(row.try_get::<_, i32>("version")?);
                let keys = word_keys(user_id, row.try_get("text")?);
                let keys: Vec<_> = keys.iter().map(i64::to_string).collect();
                words.push(format!("{{{}}}", keys.join(",")));
                let embedding: Option<Vec<f32>> = row.try_get("embedding")?;
                sketches.push(embedding.as_deref().and_then(sketch));
            }
            // A record that has changed since is left for the next search.
            self.run(
                &format!(
                    "UPDATE memorbit_records SET
                        indexed = {INDEXED}, words = new_words::bigint[],
                        word_count = cardinality(new_words::bigint[]), sketch = new_sketch::varbit
                     FROM unnest($1, $2, $3, $4) AS new (read_id, read_version, new_words, new_sketch)
                     WHERE id = read_id AND version = read_version"
                ),
                &[
                    (&ids, Type::TEXT_ARRAY),
                    (&versions, Type::INT4_ARRAY),
                    (&words, Type::TEXT_ARRAY),
                    (&sketches, Type::TEXT_ARRAY),
                ],
            )?;
            if rows.len() < BATCH {
                return Ok(());
            }
        }
    }

    /// Runs one statement. `query_typed` avoids named prepared statements, which
    /// do not work through transaction poolers such as Supabase's.
    fn run(&self, sql: &str, params: &[Param<'_>]) -> Result<Vec<Row>> {
        Ok(self.pool.get().map_err(Error::storage)?.query_typed(sql, params)?)
    }
}

fn saved_version(client: &mut impl GenericClient) -> Result<usize> {
    // Not to_regclass: it can answer from a cache that is older than the lock which
    // upgrade() has just waited for. Reading a table brings the cache up to date.
    let exists = "SELECT EXISTS (
        SELECT FROM pg_catalog.pg_class
        WHERE relname = 'memorbit_upgrades' AND pg_catalog.pg_table_is_visible(oid)
    )";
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

/// The words of a text as the index has them. A word that occurs twice is there
/// twice.
fn word_keys(user_id: &str, text: &str) -> Vec<i64> {
    let mut keys = Vec::new();
    for (word, count) in count_words(text).0 {
        let key = index::word_key(user_id, None, &word);
        keys.extend(std::iter::repeat_n(key, count as usize));
    }
    keys
}

/// A sketch in the form that Postgres reads bits in.
fn sketch(embedding: &[f32]) -> Option<String> {
    Some(index::sketch(embedding)?.iter().map(|byte| format!("{byte:08b}")).collect())
}

/// The embedding of a query in a form that Postgres can quickly compare with sketches.
///
/// Counting the bits that differ is quick, but treats all numbers of the query alike.
/// So they are put in groups of about the same size, small ones apart from large ones,
/// and what differs in a group counts as much as its average number. Among 33,000
/// messages this did as well as using each number, as [`index::QuerySketch`] does.
#[derive(Default)]
struct QuerySigns {
    sketch: Option<String>,
    /// For each group, which bits are in it.
    groups: Vec<String>,
    /// The similarity if no bit differs, and what each bit in a group takes off.
    weights: Vec<f64>,
}

impl QuerySigns {
    const GROUPS: usize = 3;

    fn new(embedding: Option<&[f32]>) -> Self {
        let Some((embedding, sketch)) = embedding.and_then(|e| Some((e, sketch(e)?))) else {
            return Self::default();
        };
        let scale = index::length(embedding) * index::usual_spread(embedding.len());
        let mut places: Vec<_> = (0..embedding.len()).collect();
        places.sort_by(|&a, &b| embedding[a].abs().total_cmp(&embedding[b].abs()));
        let (mut groups, mut weights) = (Vec::new(), vec![0.0]);
        for group in places.chunks(embedding.len().div_ceil(Self::GROUPS)) {
            // As long as the sketch, which is in whole bytes.
            let mut bits = vec![b'0'; sketch.len()];
            group.iter().for_each(|&place| bits[place] = b'1');
            groups.push(bits.into_iter().map(char::from).collect());
            let sum: f64 = group.iter().map(|&place| f64::from(embedding[place].abs())).sum();
            // A query of only zeros is like nothing.
            let share = if scale > 0.0 { sum / scale } else { 0.0 };
            weights[0] += share;
            weights.push(2.0 * share / group.len() as f64);
        }
        Self { sketch: Some(sketch), groups, weights }
    }
}

/// Does what rank_records does, in the database. Returns the records that may be
/// among the best, newest first, each with its keyword score.
///
/// With pgvector the database also compares the full embeddings, and only the best
/// records have to travel. Without it, the caller does that.
///
/// Parameters: user, agent, words to look for, how many records to compare in
/// full, embedding, how many records to return, and the three parts of [`QuerySigns`].
fn search_sql(by_meaning: bool, pgvector: Option<&str>) -> String {
    const IN_SCOPE: &str = "r.user_id = $1 AND (r.agent_id IS NULL OR r.agent_id = $2)
        AND (r.expires_at IS NULL OR r.expires_at > now())";
    let (k1, b, vector_weight) = (ranking::K1, ranking::B, ranking::VECTOR_WEIGHT);
    let shortlist = if by_meaning {
        format!(
            "SELECT m.id, coalesce(k.score, 0) AS keyword
             FROM members m LEFT JOIN keywords k ON k.id = m.id
             ORDER BY {vector_weight} * m.similarity
                 + (1 - {vector_weight}) * coalesce(k.score, 0) DESC, m.created_at DESC, m.id DESC
             LIMIT $4"
        )
    } else {
        "SELECT id, score AS keyword FROM keywords
         ORDER BY score DESC, created_at DESC, id DESC LIMIT $4"
            .to_owned()
    };
    let (similarity, best) = match pgvector.filter(|_| by_meaning) {
        None => ("NULL::float8".to_owned(), String::new()),
        // The distance to a vector of only zeros is not a number.
        Some(schema) => (
            format!(
                "CASE WHEN cardinality(current.embedding) = cardinality($5)
                 THEN greatest(1 - coalesce(nullif(current.embedding::{schema}.vector
                     OPERATOR({schema}.<=>) $5::{schema}.vector, 'NaN'), 1), 0)
                 ELSE 0 END"
            ),
            format!(
                "ORDER BY {vector_weight} * similarity + (1 - {vector_weight}) * keyword DESC,
                     created_at DESC, id DESC
                 LIMIT $6"
            ),
        ),
    };
    let similarity_to_sketch = (1..=QuerySigns::GROUPS).fold("$9[1]".to_owned(), |sum, i| {
        let next = i + 1;
        format!("{sum} - $9[{next}] * bit_count((r.sketch # $7::varbit) & ($8::varbit[])[{i}])")
    });
    format!(
        "WITH members AS (
            SELECT r.id, r.created_at, r.word_count, CASE
                WHEN length(r.sketch) = length($7::varbit)
                THEN least(greatest({similarity_to_sketch}, 0), 1)
                ELSE 0 END AS similarity
            FROM memorbit_records r WHERE {IN_SCOPE} AND r.word_count IS NOT NULL
        ), totals AS MATERIALIZED (
            SELECT count(*)::float8 AS records,
                greatest(sum(word_count)::float8 / greatest(count(*), 1), 1) AS average_length
            FROM members
        ), hits AS MATERIALIZED (
            SELECT r.id, r.created_at, r.word_count, w.word,
                cardinality(array_positions(r.words, w.word))::float8 AS count
            FROM memorbit_records r CROSS JOIN unnest($3) AS w (word)
            WHERE {IN_SCOPE} AND r.words && $3
        ), weights AS (
            SELECT word, ln(1 + (records - count(*) + 0.5) / (count(*) + 0.5)) AS idf
            FROM hits CROSS JOIN totals WHERE count > 0 GROUP BY word, records
        ), sums AS (
            SELECT h.id, h.created_at, sum(
                w.idf * h.count * ({k1} + 1)
                / (h.count + {k1} * (1 - {b} + {b} * h.word_count / t.average_length))
                ORDER BY h.word
            ) AS score
            FROM hits h JOIN weights w ON w.word = h.word CROSS JOIN totals t
            WHERE h.count > 0 GROUP BY h.id, h.created_at
        ), keywords AS (
            SELECT id, created_at, score / max(score) OVER () AS score FROM sums
        ), shortlist AS (
            {shortlist}
        )
        SELECT u.unindexed, found.*
        FROM (
            SELECT EXISTS (
                SELECT FROM memorbit_records
                WHERE user_id = $1 AND indexed IS DISTINCT FROM {INDEXED}
            ) AS unindexed
        ) u LEFT JOIN (
            SELECT * FROM (
                SELECT s.keyword, {similarity} AS similarity, current.*
                FROM shortlist s JOIN ({SELECT_CURRENT}) current ON current.id = s.id
            ) compared {best}
        ) found ON true
        ORDER BY found.created_at DESC, found.id DESC"
    )
}

impl Store for PostgresStore {
    fn insert(&self, record: &Record) -> Result<()> {
        self.run(
            &format!(
                "INSERT INTO memorbit_records
                    (id, user_id, agent_id, text, metadata, embedding, created_at, updated_at,
                     version, valid_from, source, indexed, words, word_count, sketch, expires_at)
                 VALUES ($1, $2, $3, $4, $5::json, $6, $7, $8, $9, $10, $11, {}, $12,
                     cardinality($12), $13::varbit, $14)",
                INDEXED.replace("version", "$9")
            ),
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
                (&word_keys(&record.user_id, &record.text), Type::INT8_ARRAY),
                (&record.embedding.as_deref().and_then(sketch), Type::TEXT),
                (&record.expires_at, Type::TIMESTAMPTZ),
            ],
        )?;
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let rows = self.run(
            &format!("{SELECT_CURRENT} {LIVE} AND id = $3"),
            &[(&scope.user_id, Type::TEXT), (&scope.agent_id, Type::TEXT), (&id, Type::TEXT)],
        )?;
        rows.first().map(to_record).transpose()
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        // Postgres reads a null limit as no limit.
        let limit = limit.map(|limit| i64::try_from(limit).unwrap_or(i64::MAX));
        let rows = self.run(
            &format!("{SELECT_CURRENT} {LIVE} ORDER BY created_at DESC, id DESC LIMIT $3"),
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
            &format!("{SELECT_CURRENT} {LIVE} AND id = $3 FOR UPDATE"),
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
            &format!(
                "UPDATE memorbit_records SET
                    text = $2, metadata = $3::json, embedding = $4, updated_at = $5, version = $6,
                    valid_from = $7, source = $8, indexed = {}, words = $9,
                    word_count = cardinality($9), sketch = $10::varbit, expires_at = $11
                 WHERE id = $1",
                INDEXED.replace("version", "$6")
            ),
            &[
                (&current.id, Type::TEXT),
                (&current.text, Type::TEXT),
                (&to_json(&current.metadata)?, Type::TEXT),
                (&current.embedding, Type::FLOAT4_ARRAY),
                (&current.updated_at, Type::TIMESTAMPTZ),
                (&current.version, Type::INT4),
                (&current.valid_from, Type::TIMESTAMPTZ),
                (&current.source, Type::TEXT),
                (&word_keys(&current.user_id, &current.text), Type::INT8_ARRAY),
                (&current.embedding.as_deref().and_then(sketch), Type::TEXT),
                (&current.expires_at, Type::TIMESTAMPTZ),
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

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        let rows = self.run(
            "WITH deleted AS (
                DELETE FROM memorbit_records WHERE expires_at <= $1 RETURNING 1
             ) SELECT count(*) FROM deleted",
            &[(&now, Type::TIMESTAMPTZ)],
        )?;
        Ok(rows[0].get::<_, i64>(0) as u64)
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        let sql = format!(
            "SELECT id, user_id, agent_id, text FROM memorbit_records
             WHERE embedding IS NULL {LIVE}"
        );
        let found = |row: &Row| {
            let scope = Scope { user_id: row.try_get(1)?, agent_id: row.try_get(2)?, space: None };
            Ok(Unembedded { id: row.try_get(0)?, scope, text: row.try_get(3)? })
        };
        self.run(&sql, &[])?.iter().map(found).collect()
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

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        let words: Vec<i64> =
            query_words(query).iter().map(|w| index::word_key(&scope.user_id, None, w)).collect();
        let QuerySigns { sketch, groups, weights } = QuerySigns::new(embedding);
        // Null, which Postgres reads as no limit, compares them all.
        let count = index::candidates(limit, embedding)
            .map(|count| i64::try_from(count).unwrap_or(i64::MAX));
        let sql = search_sql(embedding.is_some(), self.pgvector.as_deref());
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let params = [
            (&scope.user_id as _, Type::TEXT),
            (&scope.agent_id as _, Type::TEXT),
            (&words as _, Type::INT8_ARRAY),
            (&count as _, Type::INT8),
            (&embedding as _, Type::FLOAT4_ARRAY),
            (&limit as _, Type::INT8),
            (&sketch as _, Type::TEXT),
            (&groups as _, Type::TEXT_ARRAY),
            (&weights as _, Type::FLOAT8_ARRAY),
        ];
        let mut rows = self.run(&sql, &params)?;
        if rows[0].try_get("unindexed")? {
            self.catch_up(&scope.user_id)?;
            rows = self.run(&sql, &params)?;
        }

        let mut results = Vec::new();
        for row in &rows {
            // One row without a record says that nothing was found.
            if row.try_get::<_, Option<&str>>("id")?.is_none() {
                continue;
            }
            let record = to_record(row)?;
            let similarity = match (embedding, row.try_get("similarity")?) {
                (None, _) => None,
                (Some(_), Some(similarity)) => Some(similarity),
                (Some(ours), None) => {
                    Some(record.embedding.as_deref().map_or(0.0, |e| ranking::cosine(ours, e)))
                }
            };
            let score = ranking::combine(similarity, row.try_get("keyword")?);
            results.push(SearchResult { record, score });
        }
        results.retain(|result| result.score > 0.0);
        // The rows come newest first, and this keeps that order for equal scores.
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(results)
    }

    /// Unlike `search`, this ranks here and not in the database, which has no words or
    /// sketches of past texts.
    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        self.catch_up(&scope.user_id)?;
        let words = query_words(query);
        let keys: Vec<_> = words.iter().map(|w| index::word_key(&scope.user_id, None, w)).collect();
        let in_scope = [(&scope.user_id as _, Type::TEXT), (&scope.agent_id as _, Type::TEXT)];
        let [user, agent] = in_scope.clone();

        let sketch = QuerySketch::new(embedding);
        let (mut ids, mut numbers) = (HashMap::new(), HashMap::new());
        let (mut members, mut hits) = (Vec::new(), vec![Vec::new(); words.len()]);
        let rows = self.run(
            &format!(
                "SELECT id, created_at, word_count, CASE WHEN $4 THEN sketch END AS sketch,
                     CASE WHEN words && $3 THEN ARRAY(
                         SELECT cardinality(array_positions(words, word)) FROM unnest($3) AS word
                     ) END AS counts
                 FROM memorbit_records
                 WHERE user_id = $1 AND (agent_id IS NULL OR agent_id = $2) {LIVE}
                     AND created_at <= $5 AND word_count IS NOT NULL"
            ),
            &[
                user.clone(),
                agent.clone(),
                (&keys, Type::INT8_ARRAY),
                (&sketch.sketch.is_some(), Type::BOOL),
                (&as_of, Type::TIMESTAMPTZ),
            ],
        )?;
        for (number, row) in (0_i64..).zip(&rows) {
            let id: &str = row.try_get("id")?;
            ids.insert(number, id.to_owned());
            numbers.insert(id, number);
            let counts: Option<Vec<i32>> = row.try_get("counts")?;
            for (hits, count) in hits.iter_mut().zip(counts.unwrap_or_default()) {
                if count > 0 {
                    hits.push((number, count.unsigned_abs()));
                }
            }
            let theirs: Option<Bits> = row.try_get("sketch")?;
            members.push(Member {
                number,
                created_at: row.try_get::<_, DateTime<Utc>>("created_at")?.timestamp_micros(),
                words: row.try_get::<_, i32>("word_count")?.unsigned_abs(),
                similarity: sketch.similarity(theirs.map(|bits| bits.0)),
            });
        }

        let replaced = self.run(
            &format!("{SELECT_REPLACED} AND h.valid_from <= $3 AND h.valid_to > $3"),
            &[user.clone(), agent.clone(), (&as_of, Type::TIMESTAMPTZ)],
        )?;
        let replaced = replaced.iter().map(to_record).collect::<Result<Vec<_>>>()?.into_iter();
        let replaced = replaced.filter_map(|r| Some((*numbers.get(r.id.as_str())?, r))).collect();
        let past = Past::new(as_of, replaced, &mut members, &sketch);
        let mut shortlist = Shortlist::new(members);
        for (word, mut hits) in words.iter().zip(hits) {
            hits.extend(past.hits(word));
            shortlist.add_word(&hits);
        }
        let candidates = shortlist.best(index::candidates(limit, embedding), embedding.is_some());

        let names: Vec<_> = candidates.iter().map(|c| &ids[&past.current(c.number)]).collect();
        let rows = self.run(
            &format!("{SELECT_CURRENT} {LIVE} AND id = ANY($3)"),
            &[user, agent, (&names, Type::TEXT_ARRAY)],
        )?;
        let records = rows.iter().map(|row| to_record(row).map(|r| (r.id.clone(), r)));
        let mut records: HashMap<_, _> = records.collect::<Result<_>>()?;
        past.settle(self, scope, records.values_mut())?;
        Ok(index::rank_found(candidates, records, &ids, &past, embedding, limit))
    }
}

/// The bytes of a varbit. A sketch fills them, so there are no spare bits.
struct Bits<'a>(&'a [u8]);

impl<'a> FromSql<'a> for Bits<'a> {
    fn from_sql(_: &Type, raw: &'a [u8]) -> Result<Self, BoxError> {
        // The number of bits comes first.
        Ok(Self(raw.get(4..).ok_or("a sketch is damaged")?))
    }

    fn accepts(ty: &Type) -> bool {
        *ty == Type::VARBIT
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
        expires_at: row.try_get("expires_at")?,
    })
}
