use std::sync::{Arc, PoisonError, RwLock};

use chrono::{DateTime, Utc};

use crate::{
    Changes, EmbeddingModel, Error, Record, Result, Scope, SearchResult, Store, Unembedded,
};

/// A store that can be closed while other objects still refer to it. Its clones
/// share one store. The bindings for other languages use this.
#[derive(Clone)]
pub struct ClosableStore(Arc<RwLock<Option<Arc<dyn Store>>>>);

impl ClosableStore {
    pub fn new(store: impl Store + 'static) -> Self {
        Self(Arc::new(RwLock::new(Some(Arc::new(store)))))
    }

    pub fn is_open(&self) -> bool {
        self.open().is_ok()
    }

    /// Lets go of the store. Calls that are already running still finish.
    pub fn close(&self) {
        let store = self.0.write().unwrap_or_else(PoisonError::into_inner).take();
        drop(store);
    }

    fn open(&self) -> Result<Arc<dyn Store>> {
        let store = self.0.read().unwrap_or_else(PoisonError::into_inner).clone();
        store.ok_or_else(|| Error::storage("the store is closed"))
    }
}

impl Store for ClosableStore {
    fn insert(&self, record: &Record) -> Result<()> {
        self.open()?.insert(record)
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        self.open()?.get(id, scope)
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        self.open()?.recent(scope, limit)
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        self.open()?.history(id, scope)
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        self.open()?.update(id, scope, changes)
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        self.open()?.delete(id, scope)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        self.open()?.delete_all(user_id, agent_id)
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        self.open()?.delete_expired(now)
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        self.open()?.unembedded()
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        self.open()?.register_embedding(model)
    }

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.open()?.search(scope, query, embedding, limit)
    }

    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        self.open()?.search_as_of(scope, query, embedding, limit, as_of)
    }
}
