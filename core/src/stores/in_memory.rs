use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use chrono::{DateTime, Utc};

use crate::ranking::{Bm25, combine, cosine, count_words, query_words};
use crate::{
    Changes, EmbeddingModel, Error, Record, Result, Scope, SearchResult, Store, Unembedded,
};

/// Keeps memories in a map. They are gone when the process ends.
#[derive(Default)]
pub struct InMemoryStore {
    contents: Mutex<Contents>,
    embedding: OnceLock<EmbeddingModel>,
}

#[derive(Default)]
struct Contents {
    entries: HashMap<String, Entry>,
    /// The ids of each user's records.
    users: HashMap<String, HashSet<String>>,
}

struct Entry {
    current: Record,
    /// Oldest first.
    replaced: Vec<Record>,
    /// How often each word is in the current text, and how many there are.
    words: (HashMap<String, u32>, u32),
}

impl Contents {
    fn get(&self, id: &str, scope: &Scope) -> Option<&Entry> {
        self.entries.get(id).filter(|entry| scope.contains(&entry.current))
    }

    /// Every record in the scope that has not expired.
    fn unexpired(&self, scope: &Scope) -> impl Iterator<Item = &Entry> {
        let now = Utc::now();
        let ids = self.users.get(&scope.user_id).into_iter().flatten();
        ids.filter_map(|id| self.get(id, scope)).filter(move |e| !e.current.is_expired(now))
    }

    fn remove(&mut self, id: &str) {
        let Some(entry) = self.entries.remove(id) else { return };
        let user_id = &entry.current.user_id;
        if let Some(ids) = self.users.get_mut(user_id) {
            ids.remove(id);
            if ids.is_empty() {
                self.users.remove(user_id);
            }
        }
    }
}

impl InMemoryStore {
    fn lock(&self) -> MutexGuard<'_, Contents> {
        self.contents.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Searches the present, or what was current at a time in the past.
    fn search_at(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Vec<SearchResult>> {
        let contents = self.lock();
        let versions = contents.unexpired(scope).filter_map(|entry| match as_of {
            Some(time) if !entry.current.was_current(time) => {
                let old = entry.replaced.iter().find(|version| version.was_current(time))?;
                Some((old, Cow::Owned(count_words(&old.text))))
            }
            _ => Some((&entry.current, Cow::Borrowed(&entry.words))),
        });
        let versions: Vec<_> = versions.collect();
        let words = versions.iter().map(|(_, words)| u64::from(words.1)).sum();
        let bm25 = Bm25::new(versions.len(), words);
        let mut keyword = vec![0.0; versions.len()];
        for word in query_words(query) {
            let (places, hits): (Vec<_>, Vec<_>) = versions
                .iter()
                .enumerate()
                .filter_map(|(i, (_, words))| Some((i, (*words.0.get(&word)?, words.1))))
                .unzip();
            for (i, gain) in places.into_iter().zip(bm25.score(hits.into_iter())) {
                keyword[i] += gain;
            }
        }
        let best = keyword.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
        let mut scored: Vec<_> = versions
            .into_iter()
            .zip(keyword)
            .map(|((record, _), keyword)| {
                let theirs = record.embedding.as_deref();
                let similarity =
                    embedding.map(|ours| theirs.map_or(0.0, |theirs| cosine(ours, theirs)));
                (combine(similarity, keyword / best), record)
            })
            .filter(|&(score, _)| score > 0.0)
            .collect();
        scored.sort_unstable_by(|(a_score, a), (b_score, b)| {
            let newest_first = (b.created_at, &b.id).cmp(&(a.created_at, &a.id));
            b_score.total_cmp(a_score).then(newest_first)
        });
        scored.truncate(limit);
        let result =
            |(score, record): (f64, &Record)| SearchResult { record: record.clone(), score };
        Ok(scored.into_iter().map(result).collect())
    }
}

impl Store for InMemoryStore {
    fn insert(&self, record: &Record) -> Result<()> {
        let words = count_words(&record.text);
        let entry = Entry { current: record.clone(), replaced: Vec::new(), words };
        let mut contents = self.lock();
        if contents.entries.contains_key(&record.id) {
            return Err(Error::storage("a memory with this id already exists"));
        }
        contents.users.entry(record.user_id.clone()).or_default().insert(record.id.clone());
        contents.entries.insert(record.id.clone(), entry);
        Ok(())
    }

    fn get(&self, id: &str, scope: &Scope) -> Result<Option<Record>> {
        let found = self.lock().get(id, scope).map(|entry| entry.current.clone());
        Ok(found.filter(|record| !record.is_expired(Utc::now())))
    }

    fn recent(&self, scope: &Scope, limit: Option<usize>) -> Result<Vec<Record>> {
        let contents = self.lock();
        let mut found: Vec<_> = contents.unexpired(scope).map(|entry| &entry.current).collect();
        found.sort_by_key(|record| Reverse((record.created_at, &record.id)));
        Ok(found.into_iter().take(limit.unwrap_or(usize::MAX)).cloned().collect())
    }

    fn history(&self, id: &str, scope: &Scope) -> Result<Vec<Record>> {
        let contents = self.lock();
        let Some(entry) = contents.get(id, scope) else { return Ok(Vec::new()) };
        Ok(std::iter::once(&entry.current).chain(entry.replaced.iter().rev()).cloned().collect())
    }

    fn update(&self, id: &str, scope: &Scope, changes: &Changes) -> Result<Option<Record>> {
        let mut contents = self.lock();
        let visible = |entry: &&mut Entry| {
            scope.contains(&entry.current) && !entry.current.is_expired(Utc::now())
        };
        let Some(entry) = contents.entries.get_mut(id).filter(visible) else { return Ok(None) };
        let revision = entry.current.clone().revise(changes);
        entry.replaced.extend(revision.replaced);
        entry.current = revision.current;
        if changes.text.is_some() {
            entry.words = count_words(&entry.current.text);
        }
        Ok(Some(entry.current.clone()))
    }

    fn delete(&self, id: &str, scope: &Scope) -> Result<bool> {
        let mut contents = self.lock();
        let visible = contents.get(id, scope).is_some();
        if visible {
            contents.remove(id);
        }
        Ok(visible)
    }

    fn delete_all(&self, user_id: &str, agent_id: Option<&str>) -> Result<u64> {
        let mut contents = self.lock();
        let mut ids: Vec<_> = contents.users.get(user_id).into_iter().flatten().cloned().collect();
        if agent_id.is_some() {
            ids.retain(|id| contents.entries[id].current.agent_id.as_deref() == agent_id);
        }
        ids.iter().for_each(|id| contents.remove(id));
        Ok(ids.len() as u64)
    }

    fn delete_expired(&self, now: DateTime<Utc>) -> Result<u64> {
        let mut contents = self.lock();
        let expired = |entry: &&Entry| entry.current.is_expired(now);
        let ids: Vec<_> =
            contents.entries.values().filter(expired).map(|e| e.current.id.clone()).collect();
        ids.iter().for_each(|id| contents.remove(id));
        Ok(ids.len() as u64)
    }

    fn unembedded(&self) -> Result<Vec<Unembedded>> {
        let now = Utc::now();
        let contents = self.lock();
        let records = contents.entries.values().map(|entry| &entry.current);
        let missing = records.filter(|r| r.embedding.is_none() && !r.is_expired(now));
        let found = missing.map(|record| Unembedded {
            id: record.id.clone(),
            scope: Scope {
                user_id: record.user_id.clone(),
                agent_id: record.agent_id.clone(),
                space: None,
            },
            text: record.text.clone(),
        });
        Ok(found.collect())
    }

    fn register_embedding(&self, model: &EmbeddingModel) -> Result<EmbeddingModel> {
        Ok(self.embedding.get_or_init(|| model.clone()).clone())
    }

    fn search(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, None)
    }

    fn search_as_of(
        &self,
        scope: &Scope,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
        as_of: DateTime<Utc>,
    ) -> Result<Vec<SearchResult>> {
        self.search_at(scope, query, embedding, limit, Some(as_of))
    }
}
