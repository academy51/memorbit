//! Node.js bindings. The behaviour lives in the core crate; this only converts.
//! Everything public is in ../index.ts, which wraps these classes.

use std::path::PathBuf;
use std::sync::Arc;

use chrono::{DateTime, TimeDelta, Utc};
use memorbit as core;
use memorbit::stores::{
    ClosableStore, InMemoryStore, MongoOptions, MongoStore, MySqlOptions, MySqlStore,
    PostgresOptions, PostgresStore, RedisOptions, RedisStore, SqliteStore,
};
use napi::Status;
use napi::bindgen_prelude::{Float32Array, Promise};
use napi::threadsafe_function::ThreadsafeFunction;
use napi_derive::napi;
use tokio::runtime::Handle;
use tokio::sync::Semaphore;

/// A function from JavaScript. Weak, so that a memory doesn't keep the process running.
type Callback<T> = ThreadsafeFunction<String, Promise<T>, String, Status, false, true>;

#[napi(js_name = "Store")]
pub struct JsStore(ClosableStore);

#[napi]
impl JsStore {
    #[napi(factory)]
    pub fn in_memory() -> Self {
        Self(ClosableStore::new(InMemoryStore::default()))
    }

    #[napi]
    pub async fn sqlite(path: String) -> napi::Result<JsStore> {
        connect(move || SqliteStore::open(path)).await
    }

    #[napi]
    pub async fn postgres(
        url: String,
        max_connections: u32,
        create_table: bool,
        ssl_root_cert: Option<String>,
    ) -> napi::Result<JsStore> {
        let ssl_root_cert = ssl_root_cert.map(PathBuf::from);
        let options = PostgresOptions { max_connections, create_table, ssl_root_cert };
        connect(move || PostgresStore::connect(&url, options)).await
    }

    #[napi]
    pub async fn mysql(
        url: String,
        max_connections: u32,
        create_table: bool,
        ssl_root_cert: Option<String>,
    ) -> napi::Result<JsStore> {
        let ssl_root_cert = ssl_root_cert.map(PathBuf::from);
        let options = MySqlOptions { max_connections, create_table, ssl_root_cert };
        connect(move || MySqlStore::connect(&url, options)).await
    }

    #[napi]
    pub async fn redis(
        url: String,
        max_connections: u32,
        key_prefix: String,
        ssl_root_cert: Option<String>,
    ) -> napi::Result<JsStore> {
        let ssl_root_cert = ssl_root_cert.map(PathBuf::from);
        let options = RedisOptions { max_connections, key_prefix, ssl_root_cert };
        connect(move || RedisStore::connect(&url, options)).await
    }

    #[napi]
    pub async fn mongodb(
        url: String,
        max_connections: u32,
        create_index: bool,
    ) -> napi::Result<JsStore> {
        let options = MongoOptions { max_connections, create_index };
        connect(move || MongoStore::connect(&url, options)).await
    }

    #[napi]
    pub async fn close(&self) -> napi::Result<()> {
        let store = self.0.clone();
        blocking(move || {
            store.close();
            Ok(())
        })
        .await
    }
}

/// Times are in milliseconds, and metadata is JSON.
#[napi(object, object_from_js = false)]
pub struct JsRecord {
    pub id: String,
    pub text: String,
    pub source: Option<String>,
    pub user_id: String,
    pub agent_id: Option<String>,
    pub space: Option<String>,
    pub created_at: f64,
    pub updated_at: f64,
    pub metadata: String,
    pub embedding: Option<Float32Array>,
    pub version: i32,
    pub valid_from: f64,
    pub valid_to: Option<f64>,
    pub expires_at: Option<f64>,
}

#[napi(object, object_from_js = false)]
pub struct JsSearchResult {
    pub record: JsRecord,
    pub score: f64,
}

#[napi(object, object_from_js = false)]
pub struct JsSkipped {
    pub text: String,
    pub reason: String,
}

#[napi(object, object_from_js = false)]
pub struct JsLearned {
    pub added: Vec<JsRecord>,
    pub updated: Vec<JsRecord>,
    pub skipped: Vec<JsSkipped>,
}

#[napi(object, object_from_js = false)]
pub struct JsMerged {
    pub kept: JsRecord,
    pub removed: Vec<JsRecord>,
}

#[napi(object, object_to_js = false)]
pub struct JsMessage {
    pub role: String,
    pub text: String,
}

#[napi(object, object_to_js = false)]
pub struct JsScope {
    pub user_id: String,
    pub agent_id: Option<String>,
    pub space: Option<String>,
}

#[napi(js_name = "Memory")]
pub struct JsMemory {
    inner: Arc<core::Memory>,
    /// Calls wait here, on no thread, while too many others are running.
    running: Arc<Semaphore>,
}

#[napi]
impl JsMemory {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)] // They are named options in JavaScript.
    pub fn new(
        store: &JsStore,
        keep_sources: bool,
        keep_expired: Option<f64>,
        max_threads: u32,
        embedder: Option<Callback<Float32Array>>,
        local_embedder: bool,
        embedding_model: Option<String>,
        model: Option<Callback<String>>,
        access: Option<Callback<bool>>,
    ) -> Self {
        // More milliseconds than a number can count is as good as forever.
        let keep_expired =
            keep_expired.and_then(|time| chrono::TimeDelta::try_milliseconds(time as i64));
        let mut inner = core::Memory::new(Arc::new(store.0.clone()))
            .keep_sources(keep_sources)
            .keep_expired(keep_expired);
        if local_embedder {
            inner = inner.with_local_embedder();
        }
        if let Some(name) = embedding_model {
            inner = inner.with_embedding_model(name);
        }
        if let Some(embedder) = embedder {
            inner = inner.with_embedder(Box::new(move |text| {
                let vector = wait_for(&embedder, text)?;
                Ok(vector.to_vec())
            }));
        }
        if let Some(model) = model {
            inner = inner.with_model(Box::new(move |prompt| Ok(wait_for(&model, prompt)?)));
        }
        if let Some(access) = access {
            inner = inner.with_access_check(Box::new(move |asked| {
                let asked = serde_json::json!({
                    "userId": asked.user_id,
                    "action": asked.action.as_str(),
                    "space": asked.space,
                    "agentId": asked.agent_id,
                });
                Ok(wait_for(&access, &asked.to_string())?)
            }));
        }
        let running = Arc::new(Semaphore::new(max_threads as usize));
        Self { inner: Arc::new(inner), running }
    }

    #[napi]
    pub async fn add(
        &self,
        text: String,
        scope: JsScope,
        metadata: Option<String>,
        source: Option<String>,
        id: Option<String>,
        expires_at: Option<f64>,
    ) -> napi::Result<JsRecord> {
        self.run(move |memory| {
            let options = core::AddOptions {
                id: id.as_deref(),
                source: source.as_deref(),
                metadata: to_metadata(metadata)?.unwrap_or_default(),
                expires_at: expires_at.map(|time| to_time("expires_at", time)).transpose()?,
            };
            memory.add_with(&text, &scope.into(), options).map(from_record)
        })
        .await
    }

    #[napi]
    pub async fn learn(
        &self,
        messages: Vec<JsMessage>,
        scope: JsScope,
        metadata: Option<String>,
        instructions: Option<String>,
    ) -> napi::Result<JsLearned> {
        self.run(move |memory| {
            let messages: Vec<_> =
                messages.into_iter().map(|m| core::Message::new(m.role, m.text)).collect();
            let metadata = to_metadata(metadata)?.unwrap_or_default();
            let learned =
                memory.learn(&messages, &scope.into(), &metadata, instructions.as_deref())?;
            let skipped = learned.skipped.into_iter();
            Ok(JsLearned {
                added: from_records(learned.added),
                updated: from_records(learned.updated),
                skipped: skipped
                    .map(|fact| JsSkipped { text: fact.text, reason: fact.reason.as_str().into() })
                    .collect(),
            })
        })
        .await
    }

    #[napi]
    pub async fn merge_duplicates(
        &self,
        scope: JsScope,
        use_model: bool,
    ) -> napi::Result<Vec<JsMerged>> {
        self.run(move |memory| {
            let merged = memory.merge_duplicates(&scope.into(), use_model)?.into_iter();
            Ok(merged
                .map(|one| JsMerged {
                    kept: from_record(one.kept),
                    removed: from_records(one.removed),
                })
                .collect())
        })
        .await
    }

    #[napi]
    pub async fn search(
        &self,
        query: String,
        scope: JsScope,
        limit: u32,
        as_of: Option<f64>,
    ) -> napi::Result<Vec<JsSearchResult>> {
        self.run(move |memory| {
            let (scope, limit) = (scope.into(), limit as usize);
            let found = match as_of {
                None => memory.search(&query, &scope, limit)?,
                // The times in JavaScript were cut to milliseconds. This takes in all of
                // the last one, so that a memory's own createdAt finds it.
                Some(as_of) => {
                    let end = to_time("as_of", as_of)? + TimeDelta::microseconds(999);
                    memory.search_as_of(&query, &scope, limit, end)?
                }
            };
            Ok(found
                .into_iter()
                .map(|one| JsSearchResult { record: from_record(one.record), score: one.score })
                .collect())
        })
        .await
    }

    #[napi]
    pub async fn get(&self, id: String, scope: JsScope) -> napi::Result<Option<JsRecord>> {
        self.run(move |memory| Ok(memory.get(&id, &scope.into())?.map(from_record))).await
    }

    #[napi]
    pub async fn recent(&self, scope: JsScope, limit: Option<u32>) -> napi::Result<Vec<JsRecord>> {
        self.run(move |memory| {
            memory.recent(&scope.into(), limit.map(|limit| limit as usize)).map(from_records)
        })
        .await
    }

    #[napi]
    pub async fn history(&self, id: String, scope: JsScope) -> napi::Result<Vec<JsRecord>> {
        self.run(move |memory| memory.history(&id, &scope.into()).map(from_records)).await
    }

    /// `keeps_expiry` tells an `expires_at` that was left out from one that is null.
    #[napi]
    #[allow(clippy::too_many_arguments)] // They are named options in JavaScript.
    pub async fn update(
        &self,
        id: String,
        scope: JsScope,
        text: Option<String>,
        metadata: Option<String>,
        source: Option<String>,
        keeps_expiry: bool,
        expires_at: Option<f64>,
    ) -> napi::Result<Option<JsRecord>> {
        self.run(move |memory| {
            let expires_at = expires_at.map(|time| to_time("expires_at", time)).transpose()?;
            let options = core::UpdateOptions {
                text: text.as_deref(),
                source: source.as_deref(),
                metadata: to_metadata(metadata)?,
                expires_at: (!keeps_expiry).then_some(expires_at),
            };
            Ok(memory.update_with(&id, &scope.into(), options)?.map(from_record))
        })
        .await
    }

    #[napi]
    pub async fn forget(&self, id: String, scope: JsScope) -> napi::Result<bool> {
        self.run(move |memory| memory.forget(&id, &scope.into())).await
    }

    #[napi]
    pub async fn forget_agent(&self, scope: JsScope) -> napi::Result<f64> {
        self.run(move |memory| Ok(memory.forget_agent_in(&scope.into())? as f64)).await
    }

    #[napi]
    pub async fn forget_user(&self, user_id: String) -> napi::Result<f64> {
        self.run(move |memory| Ok(memory.forget_user(&user_id)? as f64)).await
    }

    #[napi]
    pub async fn forget_space(&self, space: String, user_id: String) -> napi::Result<f64> {
        self.run(move |memory| Ok(memory.forget_space(&space, &user_id)? as f64)).await
    }

    #[napi]
    pub async fn forget_expired(&self) -> napi::Result<f64> {
        self.run(move |memory| Ok(memory.forget_expired()? as f64)).await
    }

    #[napi]
    pub async fn embed_missing(&self) -> napi::Result<f64> {
        self.run(move |memory| Ok(memory.embed_missing()? as f64)).await
    }
}

impl JsMemory {
    async fn run<T: Send + 'static>(
        &self,
        call: impl FnOnce(&core::Memory) -> core::Result<T> + Send + 'static,
    ) -> napi::Result<T> {
        let memory = self.inner.clone();
        let permit = self.running.clone().acquire_owned().await.map_err(from_display)?;
        blocking(move || {
            let result = call(&memory);
            drop(permit);
            result
        })
        .await
    }
}

#[napi]
pub async fn download_model() -> napi::Result<String> {
    blocking(|| Ok(core::download_model()?.to_string_lossy().into_owned())).await
}

async fn connect<S: core::Store + 'static>(
    open: impl FnOnce() -> core::Result<S> + Send + 'static,
) -> napi::Result<JsStore> {
    blocking(move || open().map(|store| JsStore(ClosableStore::new(store)))).await
}

/// Runs on tokio's threads for blocking work, not on Node's own four. An embedder
/// may need one of those, for example to look up a host name, while a call waits
/// for it here.
async fn blocking<T: Send + 'static>(
    call: impl FnOnce() -> core::Result<T> + Send + 'static,
) -> napi::Result<T> {
    tokio::task::spawn_blocking(call).await.map_err(from_display)?.map_err(from_error)
}

fn wait_for<T: napi::bindgen_prelude::FromNapiValue + Send + 'static>(
    function: &Callback<T>,
    text: &str,
) -> napi::Result<T> {
    let text = text.to_owned();
    Handle::current().block_on(async { function.call_async(text).await?.await })
}

impl From<JsScope> for core::Scope {
    fn from(scope: JsScope) -> Self {
        Self { user_id: scope.user_id, agent_id: scope.agent_id, space: scope.space }
    }
}

fn to_metadata(json: Option<String>) -> core::Result<Option<core::Metadata>> {
    json.map(|json| serde_json::from_str(&json))
        .transpose()
        .map_err(|error| core::Error::Invalid(format!("metadata cannot be stored: {error}")))
}

fn to_time(name: &str, milliseconds: f64) -> core::Result<DateTime<Utc>> {
    DateTime::from_timestamp_millis(milliseconds as i64)
        .ok_or_else(|| core::Error::Invalid(format!("{name} is out of range")))
}

fn from_time(time: DateTime<Utc>) -> f64 {
    time.timestamp_millis() as f64
}

fn from_records(records: Vec<core::Record>) -> Vec<JsRecord> {
    records.into_iter().map(from_record).collect()
}

fn from_record(record: core::Record) -> JsRecord {
    JsRecord {
        space: record.space().map(str::to_owned),
        id: record.id,
        text: record.text,
        source: record.source,
        user_id: record.user_id,
        agent_id: record.agent_id,
        created_at: from_time(record.created_at),
        updated_at: from_time(record.updated_at),
        metadata: serde_json::Value::from(record.metadata).to_string(),
        embedding: record.embedding.map(Float32Array::new),
        version: record.version,
        valid_from: from_time(record.valid_from),
        valid_to: record.valid_to.map(from_time),
        expires_at: record.expires_at.map(from_time),
    }
}

/// index.ts turns the prefix into the class of the error.
fn from_error(error: core::Error) -> napi::Error {
    let class = match &error {
        core::Error::Invalid(_) => "InvalidError",
        core::Error::Storage(_) => "StorageError",
        core::Error::Embedder(_) | core::Error::Model(_) => "ModelError",
        core::Error::Denied(_) | core::Error::AccessCheck(_) => "AccessDeniedError",
    };
    let message = format!("memorbit:{class}:{error}");
    match error {
        // The caller's own function failed, so give back its own exception.
        core::Error::Embedder(error) | core::Error::Model(error) => match error.downcast() {
            Ok(error) => *error,
            Err(_) => napi::Error::from_reason(message),
        },
        _ => napi::Error::from_reason(message),
    }
}

fn from_display(error: impl std::fmt::Display) -> napi::Error {
    napi::Error::from_reason(error.to_string())
}
