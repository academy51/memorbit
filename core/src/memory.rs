use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use chrono::{DateTime, Utc};

use crate::stores::InMemoryStore;
use crate::{
    BoxError, Changes, EmbeddingModel, Error, Metadata, NewText, Record, Result, Scope,
    SearchResult, Store,
};

/// Turns text into a vector, usually by calling an embedding model.
pub type Embedder = Box<dyn Fn(&str) -> Result<Vec<f32>, BoxError> + Send + Sync>;

/// Long-term memory for agents, scoped by user and, optionally, by agent.
///
/// Calls block. Inside an async runtime, run them on a blocking thread.
pub struct Memory {
    store: Arc<dyn Store>,
    embedder: Option<Embedder>,
    embedding_model: Option<String>,
    /// The vector size that the store accepted, once it has.
    dimensions: OnceLock<u32>,
    keep_sources: bool,
}

impl Memory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        Self {
            store,
            embedder: None,
            embedding_model: None,
            dimensions: OnceLock::new(),
            keep_sources: false,
        }
    }

    pub fn in_memory() -> Self {
        Self::new(Arc::new(InMemoryStore::default()))
    }

    /// Search by meaning as well as by keyword.
    pub fn with_embedder(mut self, embedder: Embedder) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Names the model behind the embedder, so that a store filled by one model
    /// refuses another. Without a name, only the vector size is checked.
    pub fn with_embedding_model(mut self, name: impl Into<String>) -> Self {
        self.embedding_model = Some(name.into());
        self
    }

    /// Keeps the original message passed as `source`. Off by default, because
    /// messages can hold more personal data than the facts taken from them.
    pub fn keep_sources(mut self, keep: bool) -> Self {
        self.keep_sources = keep;
        self
    }

    /// Stores a memory. If the scope has no agent, all the user's agents share it.
    pub fn add(&self, text: &str, scope: &Scope, metadata: Metadata) -> Result<Record> {
        self.add_from(text, None, scope, metadata)
    }

    /// Stores a memory with the original message it came from. The message is
    /// dropped unless [`Memory::keep_sources`] is on.
    pub fn add_from(
        &self,
        text: &str,
        source: Option<&str>,
        scope: &Scope,
        metadata: Metadata,
    ) -> Result<Record> {
        let id = uuid::Uuid::new_v4().simple().to_string();
        self.add_with_id(&id, text, source, scope, metadata)
    }

    /// Like [`Memory::add_from`], with a UUID of your own as the id. Fails if
    /// the store already has it, even for another user, so make it random or
    /// derive it from the user. The record holds it without hyphens.
    pub fn add_with_id(
        &self,
        id: &str,
        text: &str,
        source: Option<&str>,
        scope: &Scope,
        metadata: Metadata,
    ) -> Result<Record> {
        check_scope(scope)?;
        let id = uuid::Uuid::parse_str(id)
            .map_err(|_| Error::Invalid("id must be a UUID".into()))?
            .simple()
            .to_string();
        let source = self.source(source)?;
        check("text", text)?;
        let embedding = self.embed(text)?;
        let now = now();
        let record = Record {
            id,
            text: text.to_owned(),
            source,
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
        self.update_from(id, scope, text, None, metadata)
    }

    /// Like [`Memory::update`], with the original message the new text came from.
    /// The message is dropped unless [`Memory::keep_sources`] is on.
    pub fn update_from(
        &self,
        id: &str,
        scope: &Scope,
        text: Option<&str>,
        source: Option<&str>,
        metadata: Option<Metadata>,
    ) -> Result<Option<Record>> {
        check_scope(scope)?;
        check("id", id)?;
        if text.is_none() && metadata.is_none() {
            return Err(Error::Invalid("pass text, metadata or both".into()));
        }
        if text.is_none() && source.is_some() {
            return Err(Error::Invalid("a source needs the text that came from it".into()));
        }
        let source = self.source(source)?;
        let text = match text {
            None => None,
            Some(text) => {
                check("text", text)?;
                Some(NewText { text: text.to_owned(), source, embedding: self.embed(text)? })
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
        self.check_model(u32::try_from(vector.len()).unwrap_or(u32::MAX))?;
        Ok(Some(vector))
    }

    fn check_model(&self, dimensions: u32) -> Result<()> {
        if self.dimensions.get() == Some(&dimensions) {
            return Ok(());
        }
        let ours = EmbeddingModel { name: self.embedding_model.clone(), dimensions };
        let saved = self.store.register_embedding(&ours)?;
        let same_name = match (&ours.name, &saved.name) {
            (Some(ours), Some(saved)) => ours == saved,
            _ => true,
        };
        if saved.dimensions != dimensions || !same_name {
            return Err(Error::Invalid(format!(
                "this store holds embeddings from {}, but the embedder is {}; use the same \
                 model, or a new store",
                describe(&saved),
                describe(&ours),
            )));
        }
        self.dimensions.set(dimensions).ok();
        Ok(())
    }

    fn source(&self, source: Option<&str>) -> Result<Option<String>> {
        source.map_or(Ok(()), |source| check("source", source))?;
        Ok(source.filter(|_| self.keep_sources).map(str::to_owned))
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

fn describe(model: &EmbeddingModel) -> String {
    let name = model.name.as_deref().unwrap_or("an unnamed model");
    format!("{name} with {} dimensions", model.dimensions)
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
