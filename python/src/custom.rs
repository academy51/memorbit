//! Stores written in Python. See python/memorbit/_custom.py for the interface.

use std::collections::HashMap;

use ::memorbit as core;
use chrono::{DateTime, FixedOffset, Utc};
use core::{Changes, EmbeddingModel, Error, Scope, SearchResult, Store, Unembedded};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

use crate::{SEARCH_RESULT, model, to_metadata, to_record};

static CUSTOM_STORE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static EMBEDDING_MODEL: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static REVISION: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static SCOPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// What an update changes. Python stores only pass it on to `Record.revise`.
#[pyclass(frozen, name = "Changes", module = "memorbit")]
pub struct PyChanges(Changes);

pub struct PythonStore(Py<PyAny>);

impl PythonStore {
    pub fn new(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let class = CUSTOM_STORE.import(object.py(), "memorbit._custom", "CustomStore")?;
        if !object.is_instance(class)? {
            let found = object.get_type().name()?;
            return Err(PyTypeError::new_err(format!(
                "store must be one of memorbit's stores or a CustomStore, not {found}"
            )));
        }
        Ok(Self(object.clone().unbind()))
    }

    pub fn object(&self) -> Py<PyAny> {
        Python::attach(|py| self.0.clone_ref(py))
    }

    fn with<T>(
        &self,
        call: impl for<'py> FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> core::Result<T> {
        Python::attach(|py| call(self.0.bind(py))).map_err(Error::storage)
    }
}

impl Store for PythonStore {
    fn insert(&self, record: &core::Record) -> core::Result<()> {
        self.with(|store| {
            store.call_method1("insert", (to_record(store.py(), record.clone())?,))?;
            Ok(())
        })
    }

    fn get(&self, id: &str, scope: &Scope) -> core::Result<Option<core::Record>> {
        self.with(|store| optional(store.call_method1("get", (id, to_scope(store.py(), scope)?))?))
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> core::Result<Vec<core::Record>> {
        self.with(|store| {
            records(store.call_method1("recent", (to_scope(store.py(), scope)?, limit))?)
        })
    }

    fn history(&self, id: &str, scope: &Scope) -> core::Result<Vec<core::Record>> {
        self.with(|store| {
            records(store.call_method1("history", (id, to_scope(store.py(), scope)?))?)
        })
    }

    fn update(
        &self,
        id: &str,
        scope: &Scope,
        changes: &Changes,
    ) -> core::Result<Option<core::Record>> {
        self.with(|store| {
            let scope = to_scope(store.py(), scope)?;
            optional(store.call_method1("update", (id, scope, PyChanges(changes.clone())))?)
        })
    }

    fn delete(&self, id: &str, scope: &Scope) -> core::Result<bool> {
        self.with(|store| {
            store.call_method1("delete", (id, to_scope(store.py(), scope)?))?.extract()
        })
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> core::Result<u64> {
        self.with(|store| store.call_method1("delete_all", (user_id, agent_id))?.extract())
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> core::Result<u64> {
        self.with(|store| store.call_method1("delete_expired", (now,))?.extract())
    }

    fn unembedded(&self) -> core::Result<Vec<Unembedded>> {
        self.with(|store| {
            store
                .call_method0("unembedded")?
                .try_iter()?
                .map(|record| {
                    let record = from_record(&record?)?;
                    let scope =
                        Scope { user_id: record.user_id, agent_id: record.agent_id, space: None };
                    Ok(Unembedded { id: record.id, scope, text: record.text })
                })
                .collect()
        })
    }

    fn register_embedding(&self, ours: &EmbeddingModel) -> core::Result<EmbeddingModel> {
        self.with(|store| {
            let class = model(store.py(), &EMBEDDING_MODEL, "EmbeddingModel")?;
            let ours = class.call1((ours.name.as_deref(), ours.dimensions))?;
            let saved = store.call_method1("register_embedding", (ours,))?;
            Ok(EmbeddingModel {
                name: saved.getattr("name")?.extract()?,
                dimensions: saved.getattr("dimensions")?.extract()?,
            })
        })
    }

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> core::Result<Vec<SearchResult>> {
        self.with(|store| {
            let scope = to_scope(store.py(), scope)?;
            let embedding = embedding.map(<[f32]>::to_vec);
            search_results(store.call_method1("search", (scope, query, embedding, limit))?)
        })
    }

    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> core::Result<Vec<SearchResult>> {
        self.with(|store| {
            let scope = to_scope(store.py(), scope)?;
            let embedding = embedding.map(<[f32]>::to_vec);
            let args = (scope, query, embedding, limit, as_of);
            search_results(store.call_method1("search_as_of", args)?)
        })
    }
}

/// The words that a search finds a text by, how often each occurs, and how many there
/// are in all.
#[pyfunction]
pub fn count_words(text: &str) -> (HashMap<String, u32>, u32) {
    core::words::count_words(text)
}

/// The words of a query to look for among those of count_words.
#[pyfunction]
pub fn query_words(query: &str) -> Vec<String> {
    core::words::query_words(query)
}

/// Ranks records as the built-in stores do.
#[pyfunction]
pub fn rank_records<'py>(
    py: Python<'py>,
    records: Bound<'py, PyAny>,
    query: &str,
    embedding: Option<Vec<f32>>,
    limit: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let results = core::rank_records(self::records(records)?, query, embedding.as_deref(), limit);
    to_results(py, results)
}

pub fn to_results(py: Python<'_>, results: Vec<SearchResult>) -> PyResult<Vec<Bound<'_, PyAny>>> {
    let class = model(py, &SEARCH_RESULT, "SearchResult")?;
    results
        .into_iter()
        .map(|result| class.call1((to_record(py, result.record)?, result.score)))
        .collect()
}

#[pyfunction]
pub fn revise<'py>(
    record: &Bound<'py, PyAny>,
    changes: PyRef<'py, PyChanges>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = record.py();
    let revision = from_record(record)?.revise(&changes.0);
    let replaced = revision.replaced.map(|old| to_record(py, old)).transpose()?;
    model(py, &REVISION, "Revision")?.call1((to_record(py, revision.current)?, replaced))
}

fn to_scope<'py>(py: Python<'py>, scope: &Scope) -> PyResult<Bound<'py, PyAny>> {
    model(py, &SCOPE, "Scope")?.call1((&scope.user_id, scope.agent_id.as_deref()))
}

fn records(list: Bound<'_, PyAny>) -> PyResult<Vec<core::Record>> {
    list.try_iter()?.map(|record| from_record(&record?)).collect()
}

fn search_results(list: Bound<'_, PyAny>) -> PyResult<Vec<SearchResult>> {
    let read = |result: Bound<'_, PyAny>| {
        let record = from_record(&result.getattr("record")?)?;
        Ok(SearchResult { record, score: result.getattr("score")?.extract()? })
    };
    list.try_iter()?.map(|result| read(result?)).collect()
}

fn optional(record: Bound<'_, PyAny>) -> PyResult<Option<core::Record>> {
    if record.is_none() { Ok(None) } else { from_record(&record).map(Some) }
}

pub fn from_record(record: &Bound<'_, PyAny>) -> PyResult<core::Record> {
    // Any time zone will do, but a time without one is refused.
    let time = |name: &str| -> PyResult<DateTime<Utc>> {
        Ok(record.getattr(name)?.extract::<DateTime<FixedOffset>>()?.to_utc())
    };
    let optional_time = |name: &str| {
        if record.getattr(name)?.is_none() { Ok(None) } else { time(name).map(Some) }
    };
    Ok(core::Record {
        id: record.getattr("id")?.extract()?,
        text: record.getattr("text")?.extract()?,
        source: record.getattr("source")?.extract()?,
        user_id: record.getattr("user_id")?.extract()?,
        agent_id: record.getattr("agent_id")?.extract()?,
        created_at: time("created_at")?,
        updated_at: time("updated_at")?,
        metadata: to_metadata(record.getattr("metadata")?)?,
        embedding: record.getattr("embedding")?.extract()?,
        version: record.getattr("version")?.extract()?,
        valid_from: time("valid_from")?,
        valid_to: optional_time("valid_to")?,
        expires_at: optional_time("expires_at")?,
    })
}
