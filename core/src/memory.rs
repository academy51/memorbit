use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use chrono::{DateTime, TimeDelta, Utc};

use crate::access::{self, Action};
use crate::learn::{self, Decision};
use crate::stores::InMemoryStore;
use crate::{
    AccessCheck, BoxError, Changes, EmbeddingModel, Error, Learned, Merged, Message, Metadata,
    NewText, Record, Result, Scope, SearchResult, SkipReason, Store, Unembedded,
};

/// Turns text into a vector, usually by calling an embedding model.
pub type Embedder = Box<dyn Fn(&str) -> Result<Vec<f32>, BoxError> + Send + Sync>;

/// Sends a prompt to a language model and returns its answer. Any model will do.
pub type Model = Box<dyn Fn(&str) -> Result<String, BoxError> + Send + Sync>;

// How many memories the model compares new facts with: the best matches for each
// fact, plus the newest, because "Moved to Paris" shares no word with "Lives in
// London". Starting values, not tuned against a benchmark.
const MATCHES_PER_FACT: usize = 5;
const NEWEST: usize = 20;
/// How many memories the model looks through at once for duplicates.
const MERGE_BATCH: usize = 200;
/// How often calls also delete what has expired.
const CLEANING_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// What [`Memory::add_with`] can save besides the text.
#[derive(Clone, Debug, Default)]
pub struct AddOptions<'a> {
    /// A UUID of your own, or `None` for a random one. Adding fails if the store
    /// already has it, even for another user, so make it random or derive it from
    /// the user. The record holds it without hyphens.
    pub id: Option<&'a str>,
    /// The original message. Dropped unless [`Memory::keep_sources`] is on.
    pub source: Option<&'a str>,
    pub metadata: Metadata,
    /// When the memory stops being found. `None` for never.
    pub expires_at: Option<DateTime<Utc>>,
}

/// What [`Memory::update_with`] changes. `None` leaves a field as it is.
#[derive(Clone, Debug, Default)]
pub struct UpdateOptions<'a> {
    pub text: Option<&'a str>,
    /// The original message the new text came from. Dropped unless
    /// [`Memory::keep_sources`] is on.
    pub source: Option<&'a str>,
    pub metadata: Option<Metadata>,
    /// `Some(None)` makes the memory last.
    pub expires_at: Option<Option<DateTime<Utc>>>,
}

/// Long-term memory for agents, scoped by user and, optionally, by agent.
///
/// Calls block. Inside an async runtime, run them on a blocking thread.
pub struct Memory {
    store: Arc<dyn Store>,
    embedder: Option<Embedder>,
    embedding_model: Option<String>,
    model: Option<Model>,
    /// The vector size that the store accepted, once it has.
    dimensions: OnceLock<u32>,
    keep_sources: bool,
    keep_expired: Option<TimeDelta>,
    next_cleaning: Mutex<Option<Instant>>,
    access: Option<AccessCheck>,
}

impl Memory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        Self {
            store,
            embedder: None,
            embedding_model: None,
            model: None,
            dimensions: OnceLock::new(),
            keep_sources: false,
            keep_expired: Some(TimeDelta::zero()),
            next_cleaning: Mutex::new(None),
            access: None,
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

    /// Search by meaning with a small model that runs in this process and knows 40
    /// languages. Your texts stay on this computer.
    ///
    /// The model is downloaded when it is first needed, once per computer (57 MB).
    /// See [`download_model`](crate::download_model) to do that ahead of time. If the
    /// store already holds memories, call [`Memory::embed_missing`] once.
    #[cfg(feature = "local-embedder")]
    pub fn with_local_embedder(self) -> Self {
        self.with_embedder(Box::new(crate::local::embed)).with_embedding_model(crate::local::NAME)
    }

    /// Names the model behind the embedder, so that a store filled by one model
    /// refuses another. Without a name, only the vector size is checked.
    pub fn with_embedding_model(mut self, name: impl Into<String>) -> Self {
        self.embedding_model = Some(name.into());
        self
    }

    /// Lets [`Memory::learn`] pick facts out of conversations. Nothing else uses it,
    /// apart from [`Memory::merge_duplicates`] on request.
    pub fn with_model(mut self, model: Model) -> Self {
        self.model = Some(model);
        self
    }

    /// Asks before every call for a user whether they may do that, also with their own
    /// memories. If the check says no or fails, the call changes and returns nothing.
    ///
    /// With a check, users can also share memories in a [space](Scope::in_space).
    /// [`Memory::forget_expired`] and [`Memory::embed_missing`] are for no one user, so
    /// they don't ask.
    pub fn with_access_check(mut self, check: AccessCheck) -> Self {
        self.access = Some(check);
        self
    }

    /// Keeps the original message passed as `source`. Off by default, because
    /// messages can hold more personal data than the facts taken from them.
    pub fn keep_sources(mut self, keep: bool) -> Self {
        self.keep_sources = keep;
        self
    }

    /// How long expired memories stay in the database, hidden. No time by default.
    /// `None` keeps them until you call [`Memory::forget_expired`].
    ///
    /// The first call and then one call an hour also delete, for every user, what
    /// expired longer ago than this. If that fails, the call itself still succeeds,
    /// and it is tried again an hour later.
    pub fn keep_expired(mut self, time: Option<TimeDelta>) -> Self {
        // Less than no time would delete memories that have not expired.
        self.keep_expired = time.map(|time| time.max(TimeDelta::zero()));
        self
    }

    /// Stores a memory. If the scope has no agent, all the user's agents share it.
    pub fn add(&self, text: &str, scope: &Scope, metadata: Metadata) -> Result<Record> {
        self.add_with(text, scope, AddOptions { metadata, ..AddOptions::default() })
    }

    /// Stores a memory with more than its text and metadata.
    pub fn add_with(&self, text: &str, scope: &Scope, options: AddOptions<'_>) -> Result<Record> {
        let scope = &self.enter(scope, &[Action::Write])?;
        let id = match options.id {
            None => new_id(),
            Some(id) => uuid::Uuid::parse_str(id)
                .map_err(|_| Error::Invalid("id must be a UUID".into()))?
                .simple()
                .to_string(),
        };
        let source = self.source(options.source)?;
        let expires_at = options.expires_at.map(check_expiry).transpose()?;
        check("text", text)?;
        let new = NewText { text: text.to_owned(), source, embedding: self.embed(text)? };
        let record = self.insert(id, new, scope, options.metadata, expires_at)?;
        self.clean();
        Ok(record)
    }

    fn insert(
        &self,
        id: String,
        new: NewText,
        scope: &Scope,
        metadata: Metadata,
        expires_at: Option<DateTime<Utc>>,
    ) -> Result<Record> {
        let now = now();
        let record = Record {
            id,
            text: new.text,
            source: new.source,
            user_id: scope.user_id.clone(),
            agent_id: scope.agent_id.clone(),
            created_at: now,
            updated_at: now,
            metadata,
            embedding: new.embedding,
            version: 1,
            valid_from: now,
            valid_to: None,
            expires_at,
        };
        self.store.insert(&record)?;
        Ok(record)
    }

    /// Returns the memories that best match the query, highest score first.
    pub fn search(&self, query: &str, scope: &Scope, limit: usize) -> Result<Vec<SearchResult>> {
        let scope = &self.enter(scope, &[Action::Read])?;
        check_limit(limit)?;
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let embedding = self.embed(query)?;
        let found = self.store.search(scope, query, embedding.as_deref(), limit)?;
        self.clean();
        Ok(found)
    }

    /// Searches what was known at a time in the past: each memory with the text it had
    /// then, and none that was added later.
    ///
    /// A replaced text comes with the `valid_to` at which it was replaced. Memories that
    /// were forgotten or have expired since are not found, whatever the time.
    pub fn search_as_of(
        &self,
        query: &str,
        scope: &Scope,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        let scope = &self.enter(scope, &[Action::Read])?;
        check_limit(limit)?;
        // The clock that `as_of` comes from may be a little ahead of this one.
        if as_of > Utc::now() + TimeDelta::minutes(1) {
            return Err(Error::Invalid("as_of must not be in the future".into()));
        }
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let embedding = self.embed(query)?;
        let found = self.store.search_as_of(scope, query, embedding.as_deref(), limit, as_of)?;
        self.clean();
        Ok(found)
    }

    pub fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let scope = &self.enter(scope, &[Action::Read])?;
        check("id", id)?;
        self.store.get(id, scope)
    }

    /// Returns memories newest first.
    pub fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        let scope = &self.enter(scope, &[Action::Read])?;
        limit.map_or(Ok(()), check_limit)?;
        let records = self.store.recent(scope, limit)?;
        self.clean();
        Ok(records)
    }

    /// Returns every version of a memory, newest first. The first is the current
    /// one. Returns nothing if the memory is not in scope.
    pub fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let scope = &self.enter(scope, &[Action::Read])?;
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
        self.update_with(id, scope, UpdateOptions { text, metadata, ..UpdateOptions::default() })
    }

    /// Like [`Memory::update`], for everything that can change.
    pub fn update_with(
        &self,
        id: &str,
        scope: &Scope,
        options: UpdateOptions<'_>,
    ) -> Result<Option<Record>> {
        // Reading too, because this returns the whole memory.
        self.change(id, &self.enter(scope, &[Action::Read, Action::Write])?, options)
    }

    /// Updates in a scope that `enter` returned.
    fn change(
        &self,
        id: &str,
        scope: &Scope,
        options: UpdateOptions<'_>,
    ) -> Result<Option<Record>> {
        let UpdateOptions { text, source, metadata, expires_at } = options;
        check("id", id)?;
        if text.is_none() && metadata.is_none() && expires_at.is_none() {
            return Err(Error::Invalid("pass text, metadata or expires_at".into()));
        }
        if text.is_none() && source.is_some() {
            return Err(Error::Invalid("a source needs the text that came from it".into()));
        }
        let source = self.source(source)?;
        let expires_at = expires_at.map(|end| end.map(check_expiry).transpose()).transpose()?;
        let text = match text {
            None => None,
            Some(text) => {
                check("text", text)?;
                Some(NewText { text: text.to_owned(), source, embedding: self.embed(text)? })
            }
        };
        let changes =
            Changes { updated_at: now(), text, metadata, expires_at, only_embedding: false };
        let updated = self.store.update(id, scope, &changes)?;
        self.clean();
        Ok(updated)
    }

    /// Permanently deletes one memory and its history. Returns whether it existed in scope.
    pub fn forget(&self, id: &str, scope: &Scope) -> Result<bool> {
        let scope = &self.enter(scope, &[Action::Delete])?;
        check("id", id)?;
        self.store.delete(id, scope)
    }

    /// Permanently deletes one agent's own memories of a user, keeping shared ones.
    pub fn forget_agent(&self, user_id: &str, agent_id: &str) -> Result<u64> {
        self.forget_agent_in(&Scope::agent(user_id, agent_id))
    }

    /// Like [`Memory::forget_agent`], for a scope that may be a space. It must have an
    /// agent.
    pub fn forget_agent_in(&self, scope: &Scope) -> Result<u64> {
        if scope.agent_id.is_none() {
            return Err(Error::Invalid("agent_id must not be empty".into()));
        }
        let scope = self.enter(scope, &[Action::Delete])?;
        self.store.delete_all(&scope.user_id, scope.agent_id.as_deref())
    }

    /// Permanently deletes all of a user's own memories, across all agents. What they
    /// added to spaces stays.
    pub fn forget_user(&self, user_id: &str) -> Result<u64> {
        let scope = self.enter(&Scope::user(user_id), &[Action::Delete])?;
        self.store.delete_all(&scope.user_id, None)
    }

    /// Permanently deletes everything in a space, across all agents. `user_id` is who
    /// asks for it.
    pub fn forget_space(&self, space: &str, user_id: &str) -> Result<u64> {
        let scope = self.enter(&Scope::user(user_id).in_space(space), &[Action::Delete])?;
        self.store.delete_all(&scope.user_id, None)
    }

    /// Permanently deletes every user's expired memories with their history now, and
    /// returns how many there were. Other calls do this too, once an hour, unless
    /// [`Memory::keep_expired`] says otherwise.
    pub fn forget_expired(&self) -> Result<u64> {
        self.store.delete_expired(Utc::now())
    }

    /// Embeds the memories of all users that were saved without an embedder, so that
    /// searches find them by meaning too. Returns how many there were.
    ///
    /// Call it once after you add an embedder to a store that is already in use. Other
    /// calls can go on meanwhile. If it stops halfway, call it again: it goes on with
    /// what is left. Old versions in the history stay as they are.
    pub fn embed_missing(&self) -> Result<u64> {
        if self.embedder.is_none() {
            return Err(Error::Invalid("embed_missing needs an embedder".into()));
        }
        let mut count = 0;
        for Unembedded { id, scope, text } in self.store.unembedded()? {
            let embedding = self.embed(&text)?;
            let changes = Changes {
                updated_at: now(),
                text: Some(NewText { text, source: None, embedding }),
                metadata: None,
                expires_at: None,
                only_embedding: true,
            };
            let updated = self.store.update(&id, &scope, &changes)?;
            count += u64::from(updated.is_some_and(|record| record.embedding.is_some()));
        }
        Ok(count)
    }

    /// Every call for a user starts here. Returns the scope to use in the store.
    fn enter(&self, scope: &Scope, actions: &[Action]) -> Result<Scope> {
        check_scope(scope)?;
        access::enter(self.access.as_ref(), scope, actions)
    }

    fn clean(&self) {
        let before = self.keep_expired.and_then(|keep| Utc::now().checked_sub_signed(keep));
        let Some(before) = before else { return };
        {
            let mut next = self.next_cleaning.lock().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            if next.is_some_and(|next| now < next) {
                return;
            }
            *next = Some(now + CLEANING_INTERVAL);
        }
        // The caller asked for something else, and that has worked.
        self.store.delete_expired(before).ok();
    }

    /// Picks out what the user said about themselves and saves what is new.
    ///
    /// Asks the model for facts, a second time if it finds none, and then to compare
    /// them with what is already saved. A fact is saved only if the user's own words back it. One that
    /// is already known is skipped, and one that makes a memory out of date updates
    /// it and keeps the old text as history. Nothing is ever deleted.
    ///
    /// With an agent in the scope, new facts belong to that agent, and memories
    /// shared by all the user's agents are read but not changed. `metadata` is for
    /// new memories. `instructions` are added to the prompt that picks out facts.
    ///
    /// Nothing is saved until all the model's answers are in. If storage then fails
    /// halfway, call it again: what was saved is already known.
    pub fn learn(
        &self,
        messages: &[Message],
        scope: &Scope,
        metadata: &Metadata,
        instructions: Option<&str>,
    ) -> Result<Learned> {
        let scope = &self.enter(scope, &[Action::Read, Action::Write])?;
        let mut learned = Learned::default();
        let model = self.model("learn")?;
        if !learn::user_spoke(messages) {
            return Ok(learned);
        }
        let prompt = learn::facts_prompt(messages, instructions, Utc::now());
        let answer = ask(model, &prompt)?;
        let (mut facts, mut skipped) = learn::read_facts(&answer, messages, Utc::now())?;
        if facts.is_empty() && skipped.is_empty() {
            let answer = ask(model, &learn::second_look_prompt(&prompt))?;
            (facts, skipped) = learn::read_facts(&answer, messages, Utc::now())?;
        }
        learned.skipped = skipped;
        if facts.is_empty() {
            return Ok(learned);
        }

        let mut known = self.store.recent(scope, Some(NEWEST))?;
        let mut candidates = Vec::new();
        for fact in facts {
            let embedding = self.embed(&fact.text)?;
            let found =
                self.store.search(scope, &fact.text, embedding.as_deref(), MATCHES_PER_FACT)?;
            for SearchResult { record, .. } in found {
                if known.iter().all(|other| other.id != record.id) {
                    known.push(record);
                }
            }
            candidates.push((fact, embedding));
        }
        let mut same = Vec::new();
        candidates.retain(|(fact, _)| {
            let known = known.iter().position(|memory| learn::same_text(&memory.text, &fact.text));
            same.extend(known.map(|index| (index, fact.text.clone(), fact.expires_at)));
            known.is_none()
        });
        let decisions = if known.is_empty() || candidates.is_empty() {
            candidates.iter().map(|_| Some(Decision::New)).collect()
        } else {
            let facts: Vec<_> = candidates.iter().map(|(fact, _)| fact).collect();
            let answer = ask(model, &learn::compare_prompt(&facts, &known))?;
            learn::read_decisions(&answer, facts.len(), known.len())?
        };

        let mut replaced = HashSet::new();
        for ((fact, embedding), decision) in candidates.into_iter().zip(decisions) {
            let old = match decision {
                None => {
                    learned.skip(&fact.text, SkipReason::Unclear);
                    continue;
                }
                Some(Decision::Same(index)) => {
                    same.push((index, fact.text, fact.expires_at));
                    continue;
                }
                Some(Decision::New) => None,
                // What one agent learned must not reach the others through a shared
                // memory, and "In Paris this week" must not take "Lives in Oslo" along
                // when it expires. A second fact that replaces the same memory is new.
                Some(Decision::Replaces(index)) => Some(&known[index]).filter(|old| {
                    old.agent_id == scope.agent_id
                        && !lasts_longer(old.expires_at, fact.expires_at)
                        && replaced.insert(index)
                }),
            };
            let source = self.source(Some(&fact.source))?;
            let text = NewText { text: fact.text, source, embedding };
            let updated = match old {
                None => None,
                Some(old) => {
                    let text = Some(text.clone());
                    let expires_at = Some(fact.expires_at);
                    let changes = Changes {
                        updated_at: now(),
                        text,
                        metadata: None,
                        expires_at,
                        only_embedding: false,
                    };
                    self.store.update(&old.id, scope, &changes)?
                }
            };
            match updated {
                Some(record) => learned.updated.push(record),
                // Also if someone forgot the old memory in the meantime.
                None => {
                    let metadata = metadata.clone();
                    learned.added.push(self.insert(
                        new_id(),
                        text,
                        scope,
                        metadata,
                        fact.expires_at,
                    )?);
                }
            }
        }
        for (index, text, expires_at) in same {
            let memory = &known[index];
            // "Is vegan" said again after "Is vegan this month" must not expire.
            if memory.agent_id == scope.agent_id && lasts_longer(expires_at, memory.expires_at) {
                let options =
                    UpdateOptions { expires_at: Some(expires_at), ..UpdateOptions::default() };
                learned.updated.extend(self.change(&memory.id, scope, options)?);
            } else {
                learned.skip(&text, SkipReason::AlreadyKnown);
            }
        }
        self.clean();
        Ok(learned)
    }

    /// Turns memories that say the same thing into one, and returns what it did.
    ///
    /// It compares texts, ignoring case, spacing and a final full stop. With
    /// `use_model` it also asks the model which memories mean the same in other
    /// words. Their texts all stay in the history of the one that is kept.
    ///
    /// A memory stays if it has a history of its own, or metadata that the kept one
    /// lacks, or if it would last longer. With an agent in the scope, only that
    /// agent's own memories are merged.
    pub fn merge_duplicates(&self, scope: &Scope, use_model: bool) -> Result<Vec<Merged>> {
        let scope = &self.enter(scope, &[Action::Read, Action::Write, Action::Delete])?;
        let model = if use_model { Some(self.model("use_model")?) } else { None };
        let mut memories = self.store.recent(scope, None)?;
        memories.retain(|memory| memory.agent_id == scope.agent_id);
        memories.reverse(); // Oldest first.

        let mut same: HashMap<String, Vec<Record>> = HashMap::new();
        let mut order = Vec::new();
        for memory in memories {
            let key = learn::text_key(&memory.text);
            let group = same.entry(key.clone()).or_default();
            if group.is_empty() {
                order.push(key);
            }
            group.push(memory);
        }
        let mut merged = Vec::new();
        let mut left = Vec::new();
        for mut group in order.into_iter().filter_map(|key| same.remove(&key)) {
            // Keep the one with the most to lose, or else the oldest.
            group.sort_by_key(|memory| {
                (memory.version == 1, memory.metadata.is_empty(), memory.expires_at.map(Reverse))
            });
            left.extend(self.merge(group, scope, &mut merged)?);
        }
        let Some(model) = model else { return Ok(merged) };

        left.sort_by_key(|memory| memory.valid_from);
        for batch in left.chunks(MERGE_BATCH).filter(|batch| batch.len() > 1) {
            let answer = ask(model, &learn::duplicates_prompt(batch))?;
            for mut group in learn::read_groups(&answer, batch.len())? {
                // Oldest first, so that the newest wording ends up as the current one.
                group.sort_unstable();
                let group = group.into_iter().map(|index| batch[index].clone()).collect();
                self.merge(group, scope, &mut merged)?;
            }
        }
        Ok(merged)
    }

    /// Merges what it can into the first of the group, and returns what is left.
    fn merge(
        &self,
        group: Vec<Record>,
        scope: &Scope,
        merged: &mut Vec<Merged>,
    ) -> Result<Vec<Record>> {
        let mut group = group.into_iter();
        let Some(mut kept) = group.next() else { return Ok(Vec::new()) };
        let (mut removed, mut left) = (Vec::new(), Vec::new());
        for memory in group {
            let nothing_to_lose = memory.version == 1
                && (memory.metadata.is_empty() || memory.metadata == kept.metadata)
                && !lasts_longer(memory.expires_at, kept.expires_at);
            // Someone may have changed or forgotten either one since they were read.
            let unchanged = |memory: &Record| -> Result<bool> {
                Ok(self.store.get(&memory.id, scope)?.as_ref() == Some(memory))
            };
            if !nothing_to_lose || !unchanged(&memory)? || !unchanged(&kept)? {
                left.push(memory);
                continue;
            }
            if !learn::same_text(&kept.text, &memory.text) {
                let text = Some(NewText {
                    text: memory.text.clone(),
                    source: memory.source.clone(),
                    embedding: memory.embedding.clone(),
                });
                let changes = Changes {
                    updated_at: now(),
                    text,
                    metadata: None,
                    expires_at: None,
                    only_embedding: false,
                };
                let Some(updated) = self.store.update(&kept.id, scope, &changes)? else {
                    left.push(memory);
                    continue;
                };
                kept = updated;
            }
            self.store.delete(&memory.id, scope)?;
            removed.push(memory);
        }
        if !removed.is_empty() {
            merged.push(Merged { kept: kept.clone(), removed });
        }
        left.push(kept);
        Ok(left)
    }

    fn model(&self, needed_by: &str) -> Result<&Model> {
        self.model.as_ref().ok_or_else(|| {
            Error::Invalid(format!("{needed_by} needs a language model, and this memory has none"))
        })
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

fn check_expiry(end: DateTime<Utc>) -> Result<DateTime<Utc>> {
    if end <= Utc::now() {
        return Err(Error::Invalid("expires_at must be in the future".into()));
    }
    // Databases keep microseconds.
    Ok(DateTime::from_timestamp_micros(end.timestamp_micros()).unwrap_or(end))
}

fn ask(model: &Model, prompt: &str) -> Result<String> {
    model(prompt).map_err(Error::Model)
}

fn lasts_longer(a: Option<DateTime<Utc>>, b: Option<DateTime<Utc>>) -> bool {
    match (a, b) {
        (_, None) => false,
        (None, Some(_)) => true,
        (Some(a), Some(b)) => a > b,
    }
}

fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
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
    scope.agent_id.as_deref().map_or(Ok(()), |agent_id| check("agent_id", agent_id))?;
    scope.space.as_deref().map_or(Ok(()), |space| check("space", space))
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
