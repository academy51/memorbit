use std::sync::{Arc, Mutex, PoisonError};

use chrono::{DateTime, Utc};

use crate::stores::InMemoryStore;
use crate::{
    BoxError, Changes, Error, Metadata, NewText, Record, Result, Scope, SearchResult, Store,
};

/// Turns text into a vector, usually by calling an embedding model.
pub type Embedder = Box<dyn Fn(&str) -> Result<Vec<f32>, BoxError> + Send + Sync>;

/// Long-term memory for agents, scoped by user and, optionally, by agent.
///
/// Calls block. Inside an async runtime, run them on a blocking thread.
pub struct Memory {
    store: Arc<dyn Store>,
    embedder: Option<Embedder>,
}

impl Memory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        Self { store, embedder: None }
    }

    pub fn in_memory() -> Self {
        Self::new(Arc::new(InMemoryStore::default()))
    }

    /// Search by meaning as well as by keyword.
    pub fn with_embedder(mut self, embedder: Embedder) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Stores a memory. If the scope has no agent, all the user's agents share it.
    pub fn add(&self, text: &str, scope: &Scope, metadata: Metadata) -> Result<Record> {
        check_scope(scope)?;
        check("text", text)?;
        let embedding = self.embed(text)?;
        let now = now();
        let record = Record {
            id: uuid::Uuid::new_v4().simple().to_string(),
            text: text.to_owned(),
            user_id: scope.user_id.clone(),
            agent_id: scope.agent_id.clone(),
            created_at: now,
            updated_at: now,
            metadata,
            embedding,
            version: 1,
            valid_from: now,
            valid_to: None,
        };
        self.store.insert(&record)?;
        Ok(record)
    }

    /// Returns the memories that best match the query, highest score first.
    pub fn search(&self, query: &str, scope: &Scope, limit: usize) -> Result<Vec<SearchResult>> {
        check_scope(scope)?;
        check_limit(limit)?;
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let embedding = self.embed(query)?;
        self.store.search(scope, query, embedding.as_deref(), limit)
    }

    pub fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        check_scope(scope)?;
        check("id", id)?;
        self.store.get(id, scope)
    }

    /// Returns memories newest first.
    pub fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        check_scope(scope)?;
        limit.map_or(Ok(()), check_limit)?;
        self.store.recent(scope, limit)
    }

    /// Returns every version of a memory, newest first. The first is the current
    /// one. Returns nothing if the memory is not in scope.
    pub fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        check_scope(scope)?;
        check("id", id)?;
        self.store.history(id, scope)
    }

    /// Replaces the text, the metadata, or both. Returns `None` if not in scope.
    ///
    /// The id stays the same. New text keeps the old version in the history;
    /// replaced metadata is not kept.
    pub fn update(
        &self,
        id: &str,
        scope: &Scope,
        text: Option<&str>,
        metadata: Option<Metadata>,
    ) -> Result<Option<Record>> {
        check_scope(scope)?;
        check("id", id)?;
        if text.is_none() && metadata.is_none() {
            return Err(Error::Invalid("pass text, metadata or both".into()));
        }
        let text = match text {
            None => None,
            Some(text) => {
                check("text", text)?;
                Some(NewText { text: text.to_owned(), embedding: self.embed(text)? })
            }
        };
        self.store.update(id, scope, &Changes { updated_at: now(), text, metadata })
    }

    /// Permanently deletes one memory and its history. Returns whether it existed in scope.
    pub fn forget(&self, id: &str, scope: &Scope) -> Result<bool> {
        check_scope(scope)?;
        check("id", id)?;
        self.store.delete(id, scope)
    }

    /// Permanently deletes one agent's own memories of a user, keeping shared ones.
    pub fn forget_agent(&self, user_id: &str, agent_id: &str) -> Result<u64> {
        check("user_id", user_id)?;
        check("agent_id", agent_id)?;
        self.store.delete_all(user_id, Some(agent_id))
    }

    /// Permanently deletes everything about a user, across all agents.
    pub fn forget_user(&self, user_id: &str) -> Result<u64> {
        check("user_id", user_id)?;
        self.store.delete_all(user_id, None)
    }

    fn embed(&self, text: &str) -> Result<Option<Vec<f32>>> {
        let Some(embedder) = &self.embedder else { return Ok(None) };
        let vector = embedder(text).map_err(Error::Embedder)?;
        if vector.is_empty() || vector.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid(
                "the embedder returned an empty or non-finite vector".into(),
            ));
        }
        Ok(Some(vector))
    }
}

/// The time in microseconds, which is what databases keep. Never the same twice
/// in one process, so that "newest first" holds even where the clock is coarse.
fn now() -> DateTime<Utc> {
    static LAST: Mutex<i64> = Mutex::new(0);
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    *last = Utc::now().timestamp_micros().max(*last + 1);
    DateTime::from_timestamp_micros(*last).unwrap_or_default()
}

fn check_scope(scope: &Scope) -> Result<()> {
    check("user_id", &scope.user_id)?;
    scope.agent_id.as_deref().map_or(Ok(()), |agent_id| check("agent_id", agent_id))
}

fn check(name: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(Error::Invalid(format!("{name} must not be empty")));
    }
    // Postgres rejects NUL, so reject it for every backend.
    if value.contains('\0') {
        return Err(Error::Invalid(format!("{name} must not contain NUL characters")));
    }
    Ok(())
}

fn check_limit(limit: usize) -> Result<()> {
    if limit == 0 {
        return Err(Error::Invalid("limit must be at least 1".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::now;

    #[test]
    fn times_always_increase() {
        let times: Vec<_> = (0..10_000).map(|_| now()).collect();
        assert!(times.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
