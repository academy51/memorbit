//! Python bindings. The behaviour lives in the core crate; this only converts.

use std::path::PathBuf;
use std::sync::Arc;

use ::memorbit as core;
use chrono::{DateTime, FixedOffset, TimeDelta, Utc};
use core::stores::{
    ClosableStore, MongoOptions, MySqlOptions, PostgresOptions, RedisOptions, SqliteStore,
};
use core::{Access, AddOptions, BoxError, Error, Message, Metadata, Scope, UpdateOptions};
use pyo3::exceptions::{PyException, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyType};

mod custom;
mod packed;

use custom::PythonStore;

pyo3::create_exception!(memorbit, StorageError, PyException, "The database failed.");
pyo3::create_exception!(memorbit, AccessDenied, PyException, "Not allowed.");
pyo3::create_exception!(memorbit, ModelError, PyException, "A model cannot be used.");

#[pyclass(frozen, subclass, name = "Store", module = "memorbit")]
struct PyStore(ClosableStore);

#[pymethods]
impl PyStore {
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.0.close());
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct InMemoryStore;

#[pymethods]
impl InMemoryStore {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyStore(
            ClosableStore::new(core::stores::InMemoryStore::default()),
        ))
        .add_subclass(Self)
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct SQLiteStore;

#[pymethods]
impl SQLiteStore {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<PyClassInitializer<Self>> {
        let store = py.detach(|| SqliteStore::open(path)).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyStore(ClosableStore::new(store))).add_subclass(Self))
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct PostgresStore;

#[pymethods]
impl PostgresStore {
    #[new]
    #[pyo3(signature = (url, *, max_connections=10, create_table=true, ssl_root_cert=None))]
    fn new(
        py: Python<'_>,
        url: &str,
        max_connections: u32,
        create_table: bool,
        ssl_root_cert: Option<PathBuf>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = PostgresOptions { max_connections, create_table, ssl_root_cert };
        let store =
            py.detach(|| core::stores::PostgresStore::connect(url, options)).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyStore(ClosableStore::new(store))).add_subclass(Self))
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct MySQLStore;

#[pymethods]
impl MySQLStore {
    #[new]
    #[pyo3(signature = (url, *, max_connections=10, create_table=true, ssl_root_cert=None))]
    fn new(
        py: Python<'_>,
        url: &str,
        max_connections: u32,
        create_table: bool,
        ssl_root_cert: Option<PathBuf>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = MySqlOptions { max_connections, create_table, ssl_root_cert };
        let store =
            py.detach(|| core::stores::MySqlStore::connect(url, options)).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyStore(ClosableStore::new(store))).add_subclass(Self))
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct RedisStore;

#[pymethods]
impl RedisStore {
    #[new]
    #[pyo3(signature = (
        url, *, max_connections=10, key_prefix="memorbit".to_owned(), ssl_root_cert=None
    ))]
    fn new(
        py: Python<'_>,
        url: &str,
        max_connections: u32,
        key_prefix: String,
        ssl_root_cert: Option<PathBuf>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = RedisOptions { max_connections, key_prefix, ssl_root_cert };
        let store =
            py.detach(|| core::stores::RedisStore::connect(url, options)).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyStore(ClosableStore::new(store))).add_subclass(Self))
    }
}

#[pyclass(frozen, extends = PyStore, module = "memorbit")]
struct MongoDBStore;

#[pymethods]
impl MongoDBStore {
    #[new]
    #[pyo3(signature = (url, *, max_connections=10, create_index=true))]
    fn new(
        py: Python<'_>,
        url: &str,
        max_connections: u32,
        create_index: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = MongoOptions { max_connections, create_index };
        let store =
            py.detach(|| core::stores::MongoStore::connect(url, options)).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyStore(ClosableStore::new(store))).add_subclass(Self))
    }
}

/// The expires_at of an update: `...` keeps it, None clears it.
struct NewExpiry(Option<Option<DateTime<Utc>>>);

impl<'py> FromPyObject<'_, 'py> for NewExpiry {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if value.is(PyEllipsis::get(value.py())) {
            return Ok(Self(None));
        }
        let time: Option<DateTime<FixedOffset>> = value.extract()?;
        Ok(Self(Some(time.map(|time| time.to_utc()))))
    }
}

#[pyclass(frozen, module = "memorbit")]
struct Memory {
    inner: core::Memory,
    store: ClosableStore,
    /// Set for a store written in Python, which has its own close method.
    custom: Option<Py<PyAny>>,
}

#[pymethods]
#[allow(clippy::too_many_arguments)] // They are keyword arguments in Python.
impl Memory {
    #[new]
    #[pyo3(signature = (
        store=None, *, embedder=None, embedding_model=None, model=None, keep_sources=false,
        keep_expired=Some(TimeDelta::zero()), access=None
    ))]
    fn new(
        py: Python<'_>,
        store: Option<Bound<'_, PyAny>>,
        embedder: Option<Py<PyAny>>,
        embedding_model: Option<String>,
        model: Option<Py<PyAny>>,
        keep_sources: bool,
        keep_expired: Option<TimeDelta>,
        access: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if keep_expired.is_some_and(|time| time < TimeDelta::zero()) {
            return Err(PyValueError::new_err("keep_expired must not be negative"));
        }
        let mut custom = None;
        let store = match store {
            None => ClosableStore::new(core::stores::InMemoryStore::default()),
            Some(store) => match store.cast::<PyStore>() {
                Ok(native) => native.get().0.clone(),
                Err(_) => {
                    let store = PythonStore::new(&store)?;
                    custom = Some(store.object());
                    ClosableStore::new(store)
                }
            },
        };
        let mut inner = core::Memory::new(Arc::new(store.clone()))
            .keep_sources(keep_sources)
            .keep_expired(keep_expired);
        let local = match &embedder {
            None => None,
            Some(embedder) => embedder.extract::<String>(py).ok(),
        };
        if let Some(name) = local {
            check_local(&name, embedding_model.as_deref())?;
            inner = inner.with_local_embedder();
        } else {
            if let Some(name) = embedding_model {
                inner = inner.with_embedding_model(name);
            }
            if let Some(embedder) = embedder {
                inner = inner.with_embedder(Box::new(move |text| {
                    Python::attach(|py| embed(py, &embedder, text)).map_err(BoxError::from)
                }));
            }
        }
        if let Some(model) = model {
            inner = inner.with_model(Box::new(move |prompt| {
                Python::attach(|py| ask(py, &model, prompt)).map_err(BoxError::from)
            }));
        }
        if let Some(check) = access {
            inner = inner.with_access_check(Box::new(move |access| {
                Python::attach(|py| allows(py, &check, access)).map_err(BoxError::from)
            }));
        }
        Ok(Self { inner, store, custom })
    }

    #[pyo3(signature = (text, *, user_id, agent_id=None, metadata=None, source=None, id=None, expires_at=None, space=None))]
    fn add<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        user_id: String,
        agent_id: Option<String>,
        metadata: Option<Bound<'py, PyAny>>,
        source: Option<&str>,
        id: Option<&str>,
        expires_at: Option<DateTime<FixedOffset>>,
        space: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let scope = Scope { user_id, agent_id, space };
        let metadata = metadata.map(to_metadata).transpose()?.unwrap_or_default();
        let expires_at = expires_at.map(|time| time.to_utc());
        let options = AddOptions { id, source, metadata, expires_at };
        let record = py.detach(|| self.inner.add_with(text, &scope, options)).map_err(to_py_err)?;
        to_record(py, record)
    }

    #[pyo3(signature = (messages, *, user_id, agent_id=None, metadata=None, instructions=None, space=None))]
    fn learn<'py>(
        &self,
        py: Python<'py>,
        messages: &Bound<'py, PyAny>,
        user_id: String,
        agent_id: Option<String>,
        metadata: Option<Bound<'py, PyAny>>,
        instructions: Option<&str>,
        space: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let scope = Scope { user_id, agent_id, space };
        let metadata = metadata.map(to_metadata).transpose()?.unwrap_or_default();
        let messages = to_messages(messages)?;
        let learned = py
            .detach(|| self.inner.learn(&messages, &scope, &metadata, instructions))
            .map_err(to_py_err)?;
        let class = model(py, &SKIPPED, "Skipped")?;
        let skipped = learned
            .skipped
            .into_iter()
            .map(|fact| class.call1((fact.text, fact.reason.as_str())))
            .collect::<PyResult<Vec<_>>>()?;
        let (added, updated) = (to_records(py, learned.added)?, to_records(py, learned.updated)?);
        model(py, &LEARNED, "Learned")?.call1((added, updated, skipped))
    }

    #[pyo3(signature = (*, user_id, agent_id=None, use_model=false, space=None))]
    fn merge_duplicates<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        agent_id: Option<String>,
        use_model: bool,
        space: Option<String>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let merged =
            py.detach(|| self.inner.merge_duplicates(&scope, use_model)).map_err(to_py_err)?;
        let class = model(py, &MERGED, "Merged")?;
        merged
            .into_iter()
            .map(|one| class.call1((to_record(py, one.kept)?, to_records(py, one.removed)?)))
            .collect()
    }

    #[pyo3(signature = (query, *, user_id, agent_id=None, limit=5, as_of=None, space=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        user_id: String,
        agent_id: Option<String>,
        limit: i64,
        as_of: Option<DateTime<FixedOffset>>,
        space: Option<String>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let limit = to_limit(limit);
        let search = || match as_of {
            None => self.inner.search(query, &scope, limit),
            Some(as_of) => self.inner.search_as_of(query, &scope, limit, as_of.to_utc()),
        };
        let found = py.detach(search).map_err(to_py_err)?;
        let class = model(py, &SEARCH_RESULT, "SearchResult")?;
        found
            .into_iter()
            .map(|result| class.call1((to_record(py, result.record)?, result.score)))
            .collect()
    }

    #[pyo3(signature = (id, *, user_id, agent_id=None, space=None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        id: &str,
        user_id: String,
        agent_id: Option<String>,
        space: Option<String>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let record = py.detach(|| self.inner.get(id, &scope)).map_err(to_py_err)?;
        record.map(|record| to_record(py, record)).transpose()
    }

    #[pyo3(signature = (*, user_id, agent_id=None, limit=None, space=None))]
    fn recent<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        agent_id: Option<String>,
        limit: Option<i64>,
        space: Option<String>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let limit = limit.map(to_limit);
        let records = py.detach(|| self.inner.recent(&scope, limit)).map_err(to_py_err)?;
        to_records(py, records)
    }

    #[pyo3(signature = (id, *, user_id, agent_id=None, space=None))]
    fn history<'py>(
        &self,
        py: Python<'py>,
        id: &str,
        user_id: String,
        agent_id: Option<String>,
        space: Option<String>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let versions = py.detach(|| self.inner.history(id, &scope)).map_err(to_py_err)?;
        to_records(py, versions)
    }

    #[pyo3(signature = (id, *, user_id, agent_id=None, text=None, metadata=None, source=None, expires_at=NewExpiry(None), space=None))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        id: &str,
        user_id: String,
        agent_id: Option<String>,
        text: Option<&str>,
        metadata: Option<Bound<'py, PyAny>>,
        source: Option<&str>,
        expires_at: NewExpiry,
        space: Option<String>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let scope = Scope { user_id, agent_id, space };
        let metadata = metadata.map(to_metadata).transpose()?;
        let options = UpdateOptions { text, source, metadata, expires_at: expires_at.0 };
        let record =
            py.detach(|| self.inner.update_with(id, &scope, options)).map_err(to_py_err)?;
        record.map(|record| to_record(py, record)).transpose()
    }

    #[pyo3(signature = (id, *, user_id, agent_id=None, space=None))]
    fn forget(
        &self,
        py: Python<'_>,
        id: &str,
        user_id: String,
        agent_id: Option<String>,
        space: Option<String>,
    ) -> PyResult<bool> {
        let scope = Scope { user_id, agent_id, space };
        py.detach(|| self.inner.forget(id, &scope)).map_err(to_py_err)
    }

    #[pyo3(signature = (*, user_id, agent_id, space=None))]
    fn forget_agent(
        &self,
        py: Python<'_>,
        user_id: String,
        agent_id: String,
        space: Option<String>,
    ) -> PyResult<u64> {
        let scope = Scope { user_id, agent_id: Some(agent_id), space };
        py.detach(|| self.inner.forget_agent_in(&scope)).map_err(to_py_err)
    }

    #[pyo3(signature = (*, user_id))]
    fn forget_user(&self, py: Python<'_>, user_id: &str) -> PyResult<u64> {
        py.detach(|| self.inner.forget_user(user_id)).map_err(to_py_err)
    }

    #[pyo3(signature = (*, space, user_id))]
    fn forget_space(&self, py: Python<'_>, space: &str, user_id: &str) -> PyResult<u64> {
        py.detach(|| self.inner.forget_space(space, user_id)).map_err(to_py_err)
    }

    fn forget_expired(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| self.inner.forget_expired()).map_err(to_py_err)
    }

    fn embed_missing(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| self.inner.embed_missing()).map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let was_open = self.store.is_open();
        py.detach(|| self.store.close());
        if let Some(custom) = self.custom.as_ref().filter(|_| was_open) {
            custom.call_method0(py, intern!(py, "close"))?;
        }
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, py: Python<'_>, _exc: Bound<'_, PyAny>) -> PyResult<()> {
        self.close(py)
    }
}

fn check_local(embedder: &str, embedding_model: Option<&str>) -> PyResult<()> {
    if embedder != "local" {
        let message = format!("embedder must be \"local\" or a function, not {embedder:?}");
        return Err(PyValueError::new_err(message));
    }
    if embedding_model.is_some() {
        return Err(PyValueError::new_err("the local embedder names its own embedding_model"));
    }
    Ok(())
}

#[pyfunction]
fn download_model(py: Python<'_>) -> PyResult<PathBuf> {
    py.detach(core::download_model).map_err(to_py_err)
}

fn embed(py: Python<'_>, embedder: &Py<PyAny>, text: &str) -> PyResult<Vec<f32>> {
    // Going through an iterator also accepts numpy arrays.
    embedder.bind(py).call1((text,))?.try_iter()?.map(|value| value?.extract()).collect()
}

fn ask(py: Python<'_>, model: &Py<PyAny>, prompt: &str) -> PyResult<String> {
    let answer = model.bind(py).call1((prompt,))?;
    answer.extract().map_err(|_| {
        let found = answer.get_type();
        PyTypeError::new_err(format!("model must return its answer as a string, not {found}"))
    })
}

fn allows(py: Python<'_>, check: &Py<PyAny>, access: &Access) -> PyResult<bool> {
    let Access { user_id, action, space, agent_id } = access;
    let access =
        model(py, &ACCESS, "Access")?.call1((user_id, action.as_str(), space, agent_id))?;
    let answer = check.bind(py).call1((access,))?;
    // Not whatever Python takes for true: a response or a coroutine would be too.
    answer.cast::<PyBool>().map(|answer| answer.is_true()).map_err(|_| {
        let found = answer.get_type();
        PyTypeError::new_err(format!("the access check must return True or False, not {found}"))
    })
}

/// Takes one string from the user, or messages as chat APIs have them.
fn to_messages(messages: &Bound<'_, PyAny>) -> PyResult<Vec<Message>> {
    if let Ok(text) = messages.extract::<String>() {
        return Ok(vec![Message::new("user", text)]);
    }
    messages
        .try_iter()?
        .map(|message| {
            let message = message?;
            let role: String = message.get_item("role")?.extract()?;
            Ok(Message::new(role, to_text(&message.get_item("content")?)?))
        })
        .collect()
}

/// Content is a string, or a list of parts such as text, images and tool calls.
fn to_text(content: &Bound<'_, PyAny>) -> PyResult<String> {
    if content.is_none() {
        return Ok(String::new());
    }
    if let Ok(text) = content.extract() {
        return Ok(text);
    }
    let mut texts: Vec<String> = Vec::new();
    for part in content.try_iter()? {
        let part = part?;
        if let Ok(text) = part.extract() {
            texts.push(text);
        } else if let Ok(text) = part.get_item("text") {
            texts.push(text.extract()?);
        }
    }
    Ok(texts.join("\n"))
}

/// Zero is what the core rejects, so negative limits get the same error.
fn to_limit(limit: i64) -> usize {
    usize::try_from(limit).unwrap_or(0)
}

fn to_metadata(metadata: Bound<'_, PyAny>) -> PyResult<Metadata> {
    let py = metadata.py();
    let options = PyDict::new(py);
    options.set_item("allow_nan", false)?;
    let dict = py.get_type::<PyDict>().call1((metadata,))?;
    let json: String =
        py.import("json")?.call_method("dumps", (dict,), Some(&options))?.extract()?;
    serde_json::from_str(&json)
        .map_err(|error| PyValueError::new_err(format!("metadata cannot be stored: {error}")))
}

static ACCESS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static RECORD: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static SEARCH_RESULT: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static LEARNED: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static SKIPPED: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static MERGED: PyOnceLock<Py<PyType>> = PyOnceLock::new();

fn model<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyType>>,
    name: &str,
) -> PyResult<&'py Bound<'py, PyType>> {
    cell.import(py, "memorbit._models", name)
}

fn to_records(py: Python<'_>, records: Vec<core::Record>) -> PyResult<Vec<Bound<'_, PyAny>>> {
    records.into_iter().map(|record| to_record(py, record)).collect()
}

fn to_record(py: Python<'_>, record: core::Record) -> PyResult<Bound<'_, PyAny>> {
    let json = serde_json::to_string(&record.metadata)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let fields = PyDict::new(py);
    fields.set_item("id", record.id)?;
    fields.set_item("text", record.text)?;
    fields.set_item("source", record.source)?;
    fields.set_item("user_id", record.user_id)?;
    fields.set_item("agent_id", record.agent_id)?;
    fields.set_item("created_at", record.created_at)?;
    fields.set_item("updated_at", record.updated_at)?;
    fields.set_item("metadata", py.import("json")?.call_method1("loads", (json,))?)?;
    fields.set_item("embedding", record.embedding)?;
    fields.set_item("version", record.version)?;
    fields.set_item("valid_from", record.valid_from)?;
    fields.set_item("valid_to", record.valid_to)?;
    fields.set_item("expires_at", record.expires_at)?;
    model(py, &RECORD, "Record")?.call((), Some(&fields))
}

fn to_py_err(error: Error) -> PyErr {
    match error {
        Error::Denied(_) => AccessDenied::new_err(error.to_string()),
        // One exception for every no. The cause says what went wrong.
        Error::AccessCheck(cause) => Python::attach(|py| {
            let denied = AccessDenied::new_err("access denied, because the check failed");
            denied.set_cause(py, cause.downcast::<PyErr>().ok().map(|cause| *cause));
            denied
        }),
        Error::Invalid(message) => PyValueError::new_err(message),
        // The embedder is the caller's own function, so give back its own exception.
        // Any other error is from the local one.
        Error::Embedder(error) => match error.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(error) => ModelError::new_err(error.to_string()),
        },
        // So is the model.
        Error::Model(error) => match error.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(error) => ModelError::new_err(Error::Model(error).to_string()),
        },
        // A store written in Python raises its own exceptions too.
        Error::Storage(error) => match error.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(error) => StorageError::new_err(Error::Storage(error).to_string()),
        },
    }
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Memory>()?;
    module.add_class::<PyStore>()?;
    module.add_class::<InMemoryStore>()?;
    module.add_class::<SQLiteStore>()?;
    module.add_class::<PostgresStore>()?;
    module.add_class::<MySQLStore>()?;
    module.add_class::<RedisStore>()?;
    module.add_class::<MongoDBStore>()?;
    module.add_class::<custom::PyChanges>()?;
    module.add_function(wrap_pyfunction!(custom::rank_records, module)?)?;
    module.add_function(wrap_pyfunction!(custom::count_words, module)?)?;
    module.add_function(wrap_pyfunction!(custom::query_words, module)?)?;
    module.add_function(wrap_pyfunction!(custom::revise, module)?)?;
    module.add_function(wrap_pyfunction!(download_model, module)?)?;
    module.add_function(wrap_pyfunction!(packed::pack_entry, module)?)?;
    module.add_function(wrap_pyfunction!(packed::shortlist_size, module)?)?;
    module.add_function(wrap_pyfunction!(packed::shortlist, module)?)?;
    module.add_function(wrap_pyfunction!(packed::rank_shortlist, module)?)?;
    module.add("WORD_RULES", core::words::WORD_RULES)?;
    module.add("AccessDenied", module.py().get_type::<AccessDenied>())?;
    module.add("ModelError", module.py().get_type::<ModelError>())?;
    module.add("StorageError", module.py().get_type::<StorageError>())
}
