//! What the stores save next to each record so that a search does not have to
//! read them all.
//!
//! **Words.** For each word of a text, the stores save a number made from the
//! user and the word. Looking one up finds the records of that user with that
//! word, and other users' records cost nothing. Which words a text has can change with
//! a new memorbit, see [`WORD_RULES`](crate::words::WORD_RULES). Then the next search
//! of each user indexes their records again.
//!
//! **Sketches.** A sketch has one bit for each number of an embedding: whether it
//! is above zero. Adding up the numbers of a query's embedding, each with
//! the sign that a sketch has in its place, gives a good idea of how alike the two
//! are. A search does this for every sketch in scope, which is quick because they are
//! small, and then compares the best [`candidates`] by their full embeddings. In a scope with no
//! more records than that, the result is exact.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};

use crate::ranking::{Bm25, combine, cosine, count_words};
use crate::{Record, Result, Scope, SearchResult, Store};

/// Shorter embeddings are quick to compare in full, and their sketches say little.
/// Longer ones than any model makes today would not fit in a database index.
pub(super) const SKETCHED: std::ops::RangeInclusive<usize> = 256..=4096;

/// What the column "indexed" holds for a record that the index is up to date with: its
/// version, and WORD_RULES. The first word rules saved the version alone.
///
/// An older memorbit may still be writing to the same database. It takes these records
/// for out of date and indexes them in its own way, and then this one does it again. So
/// while both run, searches are slow but right.
pub(super) const INDEXED: &str = "version * 256 + 2";

/// Stands for all records in a scope, where a word would be. In stores that have no
/// column "indexed", this also tells which word rules a record was indexed by.
#[cfg(any(feature = "mongodb", feature = "redis"))]
pub(super) const SCOPE: &str = " 2";
/// The same for each of the word rules before.
#[cfg(any(feature = "mongodb", feature = "redis"))]
pub(super) const OLD_SCOPES: [&str; 1] = [""];

/// A number for a word in the memories of one user, or of one of their agents.
///
/// This is the FNV-1a hash. Databases keep the results, so it must never change.
pub(super) fn word_key(user_id: &str, agent_id: Option<&str>, word: &str) -> i64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    // Ids and words never contain NUL, so it can keep them apart.
    for part in [Some(user_id), agent_id, Some(word)].into_iter().flatten() {
        for &byte in part.as_bytes().iter().chain(&[0]) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash.cast_signed()
}

pub(super) fn sketch(embedding: &[f32]) -> Option<Vec<u8>> {
    SKETCHED.contains(&embedding.len()).then(|| {
        let bits = |values: &[f32]| {
            values.iter().enumerate().fold(0, |byte, (i, &v)| byte | u8::from(v > 0.0) << (7 - i))
        };
        embedding.chunks(8).map(bits).collect()
    })
}

/// Embeddings with fewer numbers than this have sketches that say less, so a search
/// compares more of them in full. They are shorter, so it reads about as much.
const ENOUGH_BITS: usize = 768;

/// How many records a search compares in full. Returns `None` for all of them,
/// which is needed when there are no sketches to tell them apart by.
///
/// Among 33,000 messages embedded by memorbit's local model (256 numbers), this found
/// 100% of the true top 5 and 99.9% of the true top 20.
pub(super) fn candidates(limit: usize, embedding: Option<&[f32]>) -> Option<usize> {
    match embedding {
        None => Some(limit),
        Some(embedding) if SKETCHED.contains(&embedding.len()) => {
            let more = ENOUGH_BITS.div_ceil(embedding.len());
            Some(limit.saturating_mul(10).saturating_add(200).saturating_mul(more))
        }
        Some(_) => None,
    }
}

/// Compares the full embedding of a query with sketches. That tells more than
/// comparing two sketches, so fewer records have to be read.
pub(super) struct SketchReader {
    /// For each byte of a sketch, what each of its values adds to the sum.
    tables: Vec<[f32; 256]>,
    length: f64,
}

impl SketchReader {
    pub fn new(embedding: &[f32]) -> Self {
        let table = |values: &[f32]| {
            std::array::from_fn(|byte| {
                let sign = |i: usize| if byte >> (7 - i) & 1 == 1 { 1.0 } else { -1.0 };
                values.iter().enumerate().map(|(i, value)| value * sign(i)).sum()
            })
        };
        Self { tables: embedding.chunks(8).map(table).collect(), length: length(embedding) }
    }

    /// Estimates how alike two embeddings are, from 0 to 1. Takes the [`spread`] of
    /// the one that the sketch was made from.
    pub fn similarity(&self, sketch: &[u8], spread: f64) -> f64 {
        let scale = self.length * spread;
        if sketch.len() != self.tables.len() || scale <= 0.0 {
            return 0.0;
        }
        let parts = self.tables.iter().zip(sketch).map(|(table, &byte)| table[usize::from(byte)]);
        (f64::from(parts.sum::<f32>()) / scale).clamp(0.0, 1.0)
    }
}

/// How much of an embedding its sketch can tell: more if its numbers are all about as
/// far from zero as each other, less if a few are much farther.
pub(super) fn spread(embedding: &[f32]) -> f64 {
    let sum: f64 = embedding.iter().map(|&value| f64::from(value.abs())).sum();
    let length = length(embedding);
    if length > 0.0 { sum / length } else { 0.0 }
}

/// The [`spread`] of an embedding whose numbers are distributed normally, as they
/// about are. For stores that don't save the real one.
pub(super) fn usual_spread(dimensions: usize) -> f64 {
    (dimensions as f64 * std::f64::consts::FRAC_2_PI).sqrt()
}

pub(super) fn length(embedding: &[f32]) -> f64 {
    embedding.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt()
}

/// Compares a query with saved sketches.
pub(super) struct QuerySketch {
    pub sketch: Option<Vec<u8>>,
    reader: Option<SketchReader>,
    spread: f64,
}

impl QuerySketch {
    pub fn new(embedding: Option<&[f32]>) -> Self {
        let sketch = embedding.and_then(sketch);
        let sketched = embedding.filter(|_| sketch.is_some());
        Self {
            sketch,
            reader: sketched.map(SketchReader::new),
            spread: sketched.map_or(0.0, |embedding| usual_spread(embedding.len())),
        }
    }

    /// Estimates how alike two embeddings are, from 0 to 1.
    pub fn similarity(&self, theirs: Option<&[u8]>) -> f64 {
        match (&self.reader, theirs) {
            (Some(ours), Some(theirs)) => ours.similarity(theirs, self.spread),
            _ => 0.0,
        }
    }
}

/// What a store without tables saves with a record.
#[cfg(any(feature = "mongodb", feature = "redis"))]
pub(super) struct Entry {
    /// The key of [`SCOPE`].
    pub scope: i64,
    /// The key of each word, and how often it occurs.
    pub words: Vec<(i64, u32)>,
    pub word_count: u32,
    pub sketch: Option<Vec<u8>>,
}

#[cfg(any(feature = "mongodb", feature = "redis"))]
impl Entry {
    pub fn new(record: &Record) -> Self {
        let key = |word: &str| word_key(&record.user_id, record.agent_id.as_deref(), word);
        let (counts, word_count) = count_words(&record.text);
        Self {
            scope: key(SCOPE),
            words: counts.iter().map(|(word, &count)| (key(word), count)).collect(),
            word_count,
            sketch: record.embedding.as_deref().and_then(sketch),
        }
    }
}

/// The keys to look up for a word: that of shared records, and that of the agent's.
#[cfg(any(feature = "mongodb", feature = "redis"))]
pub(super) fn scope_keys(scope: &Scope, word: &str) -> Vec<i64> {
    let mut keys = vec![word_key(&scope.user_id, None, word)];
    keys.extend(scope.agent_id.as_deref().map(|id| word_key(&scope.user_id, Some(id), word)));
    keys
}

/// Finishes a search in a store that reads whole records. Those that are gone by
/// now are missing from `records`.
#[cfg(any(feature = "mongodb", feature = "postgres", feature = "redis"))]
pub(super) fn rank_found(
    candidates: Vec<Candidate>,
    mut records: HashMap<String, Record>,
    ids: &HashMap<i64, String>,
    past: &Past,
    embedding: Option<&[f32]>,
    limit: usize,
) -> Vec<SearchResult> {
    let mut found = HashMap::new();
    let candidates = candidates.into_iter().filter_map(|candidate| {
        let current = records.remove(ids.get(&past.current(candidate.number))?)?;
        let record = past.version(candidate.number, current)?;
        let theirs = embedding.and_then(|_| record.embedding.clone());
        found.insert(candidate.number, record);
        Some((candidate, theirs))
    });
    let ranked = rank_candidates(candidates.collect(), embedding, limit);
    let result = |(number, score)| Some(SearchResult { record: found.remove(&number)?, score });
    ranked.into_iter().filter_map(result).collect()
}

/// One record in the scope of a search. The number stands for its id.
pub(super) struct Member {
    pub number: i64,
    /// In microseconds.
    pub created_at: i64,
    pub words: u32,
    /// From [`QuerySketch::similarity`].
    pub similarity: f64,
}

/// Works out which records of a scope to look at, from the index alone.
pub(super) struct Shortlist {
    members: Vec<Member>,
    keyword: Vec<f64>,
    bm25: Bm25,
}

pub(super) struct Candidate {
    pub number: i64,
    pub created_at: i64,
    pub keyword: f64,
}

impl Shortlist {
    pub fn new(members: Vec<Member>) -> Self {
        let words = members.iter().map(|member| u64::from(member.words)).sum();
        let records = members.len();
        Self::with_totals(members, records, words)
    }

    /// For a search by words alone, `members` can leave out records that have none
    /// of them, as long as the totals are for the whole scope.
    pub fn with_totals(mut members: Vec<Member>, records: usize, words: u64) -> Self {
        members.sort_unstable_by_key(|member| member.number);
        let bm25 = Bm25::new(records, words);
        Self { keyword: vec![0.0; members.len()], members, bm25 }
    }

    /// Takes the number of each record with the word, and how often it occurs there.
    pub fn add_word(&mut self, hits: &[(i64, u32)]) {
        let place = |number: i64| self.members.binary_search_by_key(&number, |m| m.number).ok();
        let hits: Vec<_> =
            hits.iter().filter_map(|&(number, count)| Some((place(number)?, count))).collect();
        let gains = self.bm25.score(hits.iter().map(|&(i, count)| (count, self.members[i].words)));
        for ((i, _), gain) in hits.into_iter().zip(gains) {
            self.keyword[i] += gain;
        }
    }

    /// Returns the records with the best scores, as far as the index can tell.
    pub fn best(self, count: Option<usize>, by_meaning: bool) -> Vec<Candidate> {
        let best = self.keyword.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
        let scored = self.members.into_iter().zip(self.keyword).filter_map(|(member, keyword)| {
            let keyword = keyword / best;
            let score = combine(by_meaning.then_some(member.similarity), keyword);
            let Member { number, created_at, .. } = member;
            (by_meaning || keyword > 0.0)
                .then_some((score, Candidate { number, created_at, keyword }))
        });
        top(scored.collect(), count.unwrap_or(usize::MAX))
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }
}

/// Gives the candidates their final scores, from their full embeddings. Returns
/// the numbers of the best records, highest score first.
pub(super) fn rank_candidates(
    candidates: Vec<(Candidate, Option<Vec<f32>>)>,
    embedding: Option<&[f32]>,
    limit: usize,
) -> Vec<(i64, f64)> {
    let scored = candidates.into_iter().map(|(candidate, theirs)| {
        let similarity = embedding.map(|ours| theirs.map_or(0.0, |theirs| cosine(ours, &theirs)));
        (combine(similarity, candidate.keyword), candidate)
    });
    let scored = scored.filter(|&(score, _)| score > 0.0).collect();
    top(scored, limit).into_iter().map(|(score, candidate)| (candidate.number, score)).collect()
}

/// Lets a search see the texts that were current at a time in the past.
///
/// The index has only current texts. Those that have replaced another since then give
/// way to the one before, which takes part under a number below zero. The default is
/// for a search of the present, and changes nothing.
#[derive(Default)]
pub(super) struct Past {
    as_of: Option<DateTime<Utc>>,
    versions: Vec<PastVersion>,
}

struct PastVersion {
    /// The number of the record in the index.
    current: i64,
    record: Record,
    words: HashMap<String, u32>,
}

impl Past {
    /// Turns the members of today into those of `as_of`. `replaced` has the versions
    /// that were current then and no longer are, each with the number of its record.
    ///
    /// Read them after the members. A record that changes in between is then in both,
    /// and not lost.
    pub fn new(
        as_of: DateTime<Utc>,
        replaced: Vec<(i64, Record)>,
        members: &mut Vec<Member>,
        sketch_of_query: &QuerySketch,
    ) -> Self {
        members.retain(|member| member.created_at <= as_of.timestamp_micros());
        let mut replaced: HashMap<_, _> = replaced.into_iter().collect();
        let mut versions = Vec::new();
        for member in members {
            // The members are in scope and have not expired, so neither has this.
            let Some(record) = replaced.remove(&member.number) else { continue };
            let (words, total) = count_words(&record.text);
            let theirs = record.embedding.as_deref().and_then(sketch);
            versions.push(PastVersion { current: member.number, record, words });
            member.number = -(versions.len() as i64);
            member.words = total;
            member.similarity = sketch_of_query.similarity(theirs.as_deref());
        }
        Self { as_of: Some(as_of), versions }
    }

    /// The past texts with a word, and how often it occurs there.
    pub fn hits(&self, word: &str) -> impl Iterator<Item = (i64, u32)> {
        let numbers = (1..).map(|i: i64| -i);
        numbers.zip(&self.versions).filter_map(move |(i, v)| Some((i, *v.words.get(word)?)))
    }

    /// The number that the index has for the record of a member.
    pub fn current(&self, number: i64) -> i64 {
        self.get(number).map_or(number, |version| version.current)
    }

    /// The embedding of a past version, which the index doesn't have.
    pub fn embedding(&self, number: i64) -> Option<&[f32]> {
        self.get(number)?.record.embedding.as_deref()
    }

    /// Reads the past version of records that got a new text after `replaced` was read.
    /// Takes the current records that a search has found.
    #[cfg(any(feature = "mongodb", feature = "mysql", feature = "postgres", feature = "redis"))]
    pub fn settle<'a>(
        &self,
        store: &dyn Store,
        scope: &Scope,
        found: impl Iterator<Item = &'a mut Record>,
    ) -> Result<()> {
        let Some(as_of) = self.as_of else { return Ok(()) };
        let known: HashSet<_> = self.versions.iter().map(|v| v.record.id.as_str()).collect();
        for record in found.filter(|record| record.valid_from > as_of) {
            if !known.contains(record.id.as_str()) {
                let versions = store.history(&record.id, scope)?;
                if let Some(old) = versions.into_iter().find(|v| v.was_current(as_of)) {
                    *record = old;
                }
            }
        }
        Ok(())
    }

    /// The version that a member stands for. Takes its current record.
    pub fn version(&self, number: i64, current: Record) -> Option<Record> {
        match self.get(number) {
            Some(version) => Some(version.record.clone()),
            None => Some(current).filter(|r| self.as_of.is_none_or(|time| r.valid_from <= time)),
        }
    }

    fn get(&self, number: i64) -> Option<&PastVersion> {
        self.versions.get(usize::try_from(-1 - number).ok()?)
    }
}

/// The highest scores first, and the newest first where they are equal.
fn top(mut scored: Vec<(f64, Candidate)>, count: usize) -> Vec<(f64, Candidate)> {
    let order = |(a_score, a): &(f64, Candidate), (b_score, b): &(f64, Candidate)| {
        b_score.total_cmp(a_score).then((b.created_at, b.number).cmp(&(a.created_at, a.number)))
    };
    if count < scored.len() {
        scored.select_nth_unstable_by(count, order);
        scored.truncate(count);
    }
    scored.sort_unstable_by(order);
    scored
}

#[cfg(test)]
mod tests {
    use super::{INDEXED, SCOPE};
    use crate::words::WORD_RULES;

    #[test]
    fn the_index_knows_the_word_rules() {
        assert_eq!(INDEXED, format!("version * 256 + {WORD_RULES}"));
        assert_eq!(SCOPE, format!(" {WORD_RULES}"));
    }
}
