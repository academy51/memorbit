use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use crate::{Changes, EmbeddingModel, Error, Record, Result, Scope, Store};

/// Keeps memories in a map. They are gone when the process ends.
#[derive(Default)]
pub struct InMemoryStore {
    entries: Mutex<HashMap<String, Entry>>,
    embedding: OnceLock<EmbeddingModel>,
}

struct Entry {
    current: Record,
    /// Oldest first.
    replaced: Vec<Record>,
}

impl InMemoryStore {
    fn lock(&self) -> MutexGuard<'_, HashMap<String, Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Store for InMemoryStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let entry = Entry { current: record.clone(), replaced: Vec::new() };
        let mut entries = self.lock();
        if entries.contains_key(&record.id) {
            return Err(Error::storage("a memory with this id already exists"));
        }
        entries.insert(record.id.clone(), entry);
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let entries = self.lock();
        Ok(entries.get(id).map(|e| &e.current).filter(|r| scope.contains(r)).cloned())
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        let entries = self.lock();
        let mut found: Vec<_> =
            entries.values().map(|e| &e.current).filter(|r| scope.contains(r)).collect();
        found.sort_by_key(|record| Reverse((record.created_at, &record.id)));
        Ok(found.into_iter().take(limit.unwrap_or(usize::MAX)).cloned().collect())
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let entries = self.lock();
        let Some(entry) = entries.get(id).filter(|e| scope.contains(&e.current)) else {
            return Ok(Vec::new());
        };
        Ok(std::iter::once(&entry.current).chain(entry.replaced.iter().rev()).cloned().collect())
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        let mut entries = self.lock();
        let Some(entry) = entries.get_mut(id).filter(|e| scope.contains(&e.current)) else {
            return Ok(None);
        };
        let revision = entry.current.clone().revise(changes);
        entry.replaced.extend(revision.replaced);
        entry.current = revision.current;
        Ok(Some(entry.current.clone()))
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let mut entries = self.lock();
        let visible = entries.get(id).is_some_and(|e| scope.contains(&e.current));
        if visible {
            entries.remove(id);
        }
        Ok(visible)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let mut entries = self.lock();
        let before = entries.len();
        entries.retain(|_, entry| {
            entry.current.user_id != user_id
                || agent_id.is_some_and(|agent| entry.current.agent_id.as_deref() != Some(agent))
        });
        Ok((before - entries.len()) as u64)
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        Ok(self.embedding.get_or_init(|| model.clone()).clone())
    }
}
