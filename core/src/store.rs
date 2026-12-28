use chrono::{DateTime, Utc};

use crate::{Error, Result, rank_records};

pub type Metadata = serde_json::Map<String, serde_json::Value>;

/// Whose memories an operation may touch.
///
/// With an agent, the scope covers that agent's own memories and the user's
/// shared ones. Without one, it covers only the shared ones.
///
/// With a space, the scope covers the memories of that space instead of the user's own,
/// and the user is the one who asks. That needs a [`Memory`](crate::Memory) with an
/// access check. Stores never see a space: to them, it is one more user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub user_id: String,
    pub agent_id: Option<String>,
    pub space: Option<String>,
}

impl Scope {
    pub fn user(user_id: impl Into<String>) -> Self {
        Self { user_id: user_id.into(), agent_id: None, space: None }
    }

    pub fn agent(user_id: impl Into<String>, agent_id: impl Into<String>) -> Self {
        Self { user_id: user_id.into(), agent_id: Some(agent_id.into()), space: None }
    }

    /// The same user and agent, in a space that is shared with others.
    pub fn in_space(self, space: impl Into<String>) -> Self {
        Self { space: Some(space.into()), ..self }
    }

    pub fn contains(&self, record: &Record) -> bool {
        record.user_id == self.user_id
            && (record.agent_id.is_none() || record.agent_id == self.agent_id)
    }
}

/// One version of a memory. `agent_id` is `None` when all the user's agents share it.
///
/// The id stays the same when the text changes, and `version` goes up by one.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub id: String,
    pub text: String,
    /// The original message this memory came from, if the caller kept it.
    pub source: Option<String>,
    pub user_id: String,
    pub agent_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub metadata: Metadata,
    pub embedding: Option<Vec<f32>>,
    pub version: i32,
    /// When this text was saved.
    pub valid_from: DateTime<Utc>,
    /// When newer text replaced it. `None` for the current version.
    pub valid_to: Option<DateTime<Utc>>,
    /// When this memory stops being found. `None` for never, and for replaced versions.
    pub expires_at: Option<DateTime<Utc>>,
}

impl Record {
    /// The shared space that the memory belongs to. `None` if it is a user's own.
    pub fn space(&self) -> Option<&str> {
        crate::access::space_of(&self.user_id)
    }

    pub fn is_expired(&self, now: DateTime<Utc>) -> bool {
        self.expires_at.is_some_and(|end| end <= now)
    }

    /// Whether this version was the current one at a time in the past.
    pub fn was_current(&self, as_of: DateTime<Utc>) -> bool {
        self.valid_from <= as_of && self.valid_to.is_none_or(|end| as_of < end)
    }

    /// Works out what an update should store. Backends call this on the current
    /// record, inside the same transaction that saves the result.
    pub fn revise(self, changes: &Changes) -> Revision {
        let mut current = self.clone();
        if !changes.only_embedding {
            current.updated_at = changes.updated_at;
        }
        if let Some(metadata) = &changes.metadata {
            current.metadata = metadata.clone();
        }
        if let Some(expires_at) = changes.expires_at {
            current.expires_at = expires_at;
        }
        let mut replaced = None;
        if let Some(new) = &changes.text {
            if changes.only_embedding && new.text != self.text {
                return Revision { current: self, replaced: None };
            }
            current.embedding = new.embedding.clone();
            if new.text != self.text {
                // Never earlier than valid_from, even if the clock went back.
                let now = changes.updated_at.max(self.valid_from);
                current.text = new.text.clone();
                current.source = new.source.clone();
                current.version += 1;
                current.valid_from = now;
                replaced = Some(Self { valid_to: Some(now), expires_at: None, ..self });
            }
        }
        Revision { current, replaced }
    }
}

/// The result of an update: the new current record, and the version to keep as
/// history if the text changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Revision {
    pub current: Record,
    pub replaced: Option<Record>,
}

/// The fields an update sets. `None` leaves a field as it is.
#[derive(Clone, Debug)]
pub struct Changes {
    pub updated_at: DateTime<Utc>,
    pub text: Option<NewText>,
    pub metadata: Option<Metadata>,
    /// `Some(None)` makes the memory last.
    pub expires_at: Option<Option<DateTime<Utc>>>,
    /// Set to give a memory the embedding in `text` and change nothing else. If its
    /// text is another one by now, the embedding doesn't fit, and nothing changes.
    pub only_embedding: bool,
}

/// A record without an embedding.
#[derive(Clone, Debug, PartialEq)]
pub struct Unembedded {
    pub id: String,
    /// The one that the record belongs to.
    pub scope: Scope,
    pub text: String,
}

/// New text always replaces the embedding and the source too, since the old ones
/// no longer fit.
#[derive(Clone, Debug)]
pub struct NewText {
    pub text: String,
    pub source: Option<String>,
    pub embedding: Option<Vec<f32>>,
}

/// What made the embeddings in a store. Vectors from different models cannot be
/// compared, so a store holds those of one model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingModel {
    pub name: Option<String>,
    pub dimensions: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SearchResult {
    pub record: Record,
    pub score: f64,
}

/// Implement this to add a backend.
///
/// Every method that takes a [`Scope`] must enforce it inside the storage
/// query. A record outside the scope is treated like one that does not exist.
/// Only `history` and `search_as_of` return replaced versions; everything else sees
/// current ones.
///
/// `get`, `recent`, `update` and the searches treat an expired record as if it did not
/// exist, also inside the query, so that a limit counts only what is returned.
/// `history` and the deletes still reach it until `delete_expired` removes it.
pub trait Store: Send + Sync {
    /// Saves a new record. Fails if the id is taken, whoever owns it.
    fn insert(&self, record: &Record) -> Result<()>;

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>>;

    /// Returns the records in scope, newest first.
    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>>;

    /// Returns every version of one record, newest first, or nothing if it is
    /// not in scope.
    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>>;

    /// Atomically applies the changes with [`Record::revise`], keeps the replaced
    /// version if there is one, and returns the current record.
    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>>;

    /// Deletes a record with all its versions. Returns whether it was in scope.
    fn delete(&self, id: &str, scope: &Scope) -> Result<bool>;

    /// Deletes all of a user's records with all their versions, or only those
    /// owned by one agent. Returns the number of records, not versions.
    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64>;

    /// Deletes the records of all users that had expired by `now`, with all their
    /// versions. Returns the number of records.
    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64>;

    /// Returns the records of all users that have no embedding and have not expired.
    ///
    /// Only [`Memory::embed_missing`](crate::Memory::embed_missing) needs this.
    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        Err(Error::Invalid("this store cannot list the memories without an embedding".into()))
    }

    /// Saves the embedding model if the store has none yet, and returns the saved
    /// one. The caller compares the two.
    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel>;

    /// Returns the best matches, highest score first.
    ///
    /// This default reads the whole scope and ranks it here, so every backend
    /// gives the same results. Override it to use a native index.
    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        Ok(rank_records(self.recent(scope, None)?, query, embedding, limit))
    }

    /// Like `search`, but among the versions that were current at `as_of`, a time in
    /// the past. A record that was added later is not found. Neither is one that has
    /// been deleted or has expired since.
    ///
    /// This default reads the whole scope, and the history of each record that has
    /// changed since.
    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        let mut found = Vec::new();
        for record in self.recent(scope, None)? {
            if record.was_current(as_of) {
                found.push(record);
            } else if record.created_at <= as_of {
                let versions = self.history(&record.id, scope)?;
                found.extend(versions.into_iter().find(|version| version.was_current(as_of)));
            }
        }
        Ok(rank_records(found, query, embedding, limit))
    }
}
