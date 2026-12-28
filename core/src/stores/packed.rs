//! A search index for databases that can't search by themselves, and bill for every
//! read. The stores written in Python use it.
//!
//! Next to each memory, such a store keeps one small entry with what a search needs
//! to know about it. A search reads the entries in scope, which are far smaller than
//! the memories, and then only the memories that [`shortlist`] picks.
//!
//! An entry is one item for all words, not one per word, because these databases
//! bill each item that is written. Saving a memory would cost many times more.

use std::collections::HashMap;

use super::index::{Candidate, Member, SKETCHED, Shortlist, rank_candidates, sketch, word_key};
use crate::ranking::{count_words, query_words};
use crate::{Error, Record, Result, SearchResult};

pub use crate::ranking::WORD_RULES;

/// Bytes of a word's key that are kept. Two words of one search share a key by
/// chance about once in 100,000 searches of 100,000 memories.
const KEY: usize = 5;
/// Amazon DynamoDB allows 400 KB for an entry. Only texts of a hundred pages or more
/// have more different words than this. The rarest of theirs are left out.
const MOST_WORDS: usize = 50_000;
/// The rules for words, `created_at` in microseconds, the number of words in the
/// text, the [`spread`] of the embedding, and the length of the sketch.
const HEADER: usize = 1 + 8 + 4 + 4 + 2;
/// Sketches with fewer bits say less, so more memories are read to make up for it.
const ENOUGH_BITS: usize = 1536;

/// Makes the entry of a memory. The first byte is [`WORD_RULES`]. If that has changed
/// since, make the entry again.
///
/// The sketch follows the header, and then each word: its key and how often it occurs.
pub fn pack_entry(record: &Record) -> Vec<u8> {
    let (counts, total) = count_words(&record.text);
    let mut words: Vec<_> =
        counts.iter().map(|(word, &count)| (count, short_key(&record.user_id, word))).collect();
    words.sort_unstable_by(|a, b| b.cmp(a));
    words.truncate(MOST_WORDS);
    let embedding = record.embedding.as_deref().unwrap_or_default();
    let sketch = sketch(embedding).unwrap_or_default();

    let mut entry = vec![WORD_RULES];
    entry.extend(record.created_at.timestamp_micros().to_le_bytes());
    entry.extend(total.to_le_bytes());
    entry.extend(spread(embedding).to_le_bytes());
    entry.extend((sketch.len() as u16).to_le_bytes());
    entry.extend(sketch);
    for (count, key) in words {
        entry.extend(key);
        // Above this, one more makes no difference to a score.
        entry.push(u8::try_from(count).unwrap_or(u8::MAX));
    }
    entry
}

/// How many memories a search has to read in full. `None` means all of them, because
/// entries have no sketch of an embedding this short. Then entries are no help.
///
/// Among 20,000 texts embedded by OpenAI's text-embedding-3-large and
/// text-embedding-ada-002 (1,536 numbers), this found all of the true top 5 in 600
/// searches. With embeddings cut to 384 numbers, it found 99.9% of them.
pub fn shortlist_size(limit: usize, embedding: Option<&[f32]>) -> Option<usize> {
    match embedding {
        None => Some(limit),
        Some(embedding) if SKETCHED.contains(&embedding.len()) => {
            let more = ENOUGH_BITS.div_ceil(embedding.len());
            Some(limit.saturating_mul(4).saturating_add(30).saturating_mul(more))
        }
        Some(_) => None,
    }
}

/// Picks the memories to read. Returns their places in `entries`, and how well their
/// words match, for [`rank_shortlist`].
///
/// `entries` must be all those in scope, because how rare a word is counts too.
pub fn shortlist(
    entries: &[&[u8]],
    user_id: &str,
    query: &str,
    embedding: Option<&[f32]>,
    size: usize,
) -> Result<Vec<(usize, f64)>> {
    let keys: Vec<_> = query_words(query).iter().map(|word| short_key(user_id, word)).collect();
    let mut hits = vec![Vec::new(); keys.len()];
    let similarity = embedding.map(SketchReader::new);
    let mut members = Vec::with_capacity(entries.len());
    for (number, entry) in (0_i64..).zip(entries) {
        let entry = Entry::read(entry)
            .ok_or_else(|| Error::storage("an entry of the search index is damaged"))?;
        members.push(Member {
            number,
            created_at: entry.created_at,
            words: entry.word_count,
            similarity: similarity
                .as_ref()
                .map_or(0.0, |ours| ours.similarity(entry.sketch, entry.spread)),
        });
        for word in entry.words.as_chunks::<{ KEY + 1 }>().0 {
            if let Some(i) = keys.iter().position(|key| key[..] == word[..KEY]) {
                hits[i].push((number, u32::from(word[KEY])));
            }
        }
    }
    let mut shortlist = Shortlist::new(members);
    for hits in &hits {
        shortlist.add_word(hits);
    }
    let best = shortlist.best(Some(size), embedding.is_some());
    Ok(best.into_iter().map(|found| (found.number as usize, found.keyword)).collect())
}

/// Gives the memories their final scores, from their full embeddings, and returns the
/// best ones. Takes each with its second value from [`shortlist`].
pub fn rank_shortlist(
    found: Vec<(Record, f64)>,
    embedding: Option<&[f32]>,
    limit: usize,
) -> Vec<SearchResult> {
    let mut records = HashMap::new();
    let mut candidates = Vec::with_capacity(found.len());
    for (number, (record, keyword)) in (0_i64..).zip(found) {
        let created_at = record.created_at.timestamp_micros();
        let theirs = embedding.and_then(|_| record.embedding.clone());
        candidates.push((Candidate { number, created_at, keyword }, theirs));
        records.insert(number, record);
    }
    rank_candidates(candidates, embedding, limit)
        .into_iter()
        .filter_map(|(number, score)| {
            Some(SearchResult { record: records.remove(&number)?, score })
        })
        .collect()
}

fn short_key(user_id: &str, word: &str) -> [u8; KEY] {
    let [a, b, c, d, e, ..] = word_key(user_id, None, word).to_le_bytes();
    [a, b, c, d, e]
}

struct Entry<'a> {
    created_at: i64,
    word_count: u32,
    spread: f32,
    sketch: &'a [u8],
    words: &'a [u8],
}

impl<'a> Entry<'a> {
    fn read(bytes: &'a [u8]) -> Option<Self> {
        let (header, rest) = bytes.split_at_checked(HEADER)?;
        let sketch_length = u16::from_le_bytes(header[17..].try_into().ok()?);
        let (sketch, words) = rest.split_at_checked(sketch_length.into())?;
        Some(Self {
            created_at: i64::from_le_bytes(header[1..9].try_into().ok()?),
            word_count: u32::from_le_bytes(header[9..13].try_into().ok()?),
            spread: f32::from_le_bytes(header[13..17].try_into().ok()?),
            sketch,
            words,
        })
    }
}

/// How much of an embedding its sketch can tell: more if its numbers are all about as
/// far from zero as each other, less if a few are much farther.
fn spread(embedding: &[f32]) -> f32 {
    let sum: f64 = embedding.iter().map(|&value| f64::from(value.abs())).sum();
    let length = length(embedding);
    if length > 0.0 { (sum / length) as f32 } else { 0.0 }
}

fn length(embedding: &[f32]) -> f64 {
    embedding.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt()
}

/// Compares the full embedding of a query with sketches. That tells more than
/// comparing two sketches, so fewer memories have to be read.
struct SketchReader {
    /// For each byte of a sketch, what each of its values adds to the sum.
    tables: Vec<[f32; 256]>,
    length: f64,
}

impl SketchReader {
    fn new(embedding: &[f32]) -> Self {
        let table = |values: &[f32]| {
            std::array::from_fn(|byte| {
                let sign = |i: usize| if byte >> (7 - i) & 1 == 1 { 1.0 } else { -1.0 };
                values.iter().enumerate().map(|(i, value)| value * sign(i)).sum()
            })
        };
        Self { tables: embedding.chunks(8).map(table).collect(), length: length(embedding) }
    }

    /// Estimates how alike two embeddings are, from 0 to 1.
    fn similarity(&self, sketch: &[u8], spread: f32) -> f64 {
        let scale = self.length * f64::from(spread);
        if sketch.len() != self.tables.len() || scale <= 0.0 {
            return 0.0;
        }
        let parts = self.tables.iter().zip(sketch).map(|(table, &byte)| table[usize::from(byte)]);
        (f64::from(parts.sum::<f32>()) / scale).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use chrono::DateTime;

    use super::*;
    use crate::{Metadata, rank_records};

    fn record(number: usize, text: String, embedding: Option<Vec<f32>>) -> Record {
        let time = DateTime::from_timestamp_micros(1_800_000_000_000_000 + number as i64).unwrap();
        Record {
            id: format!("{number:032x}"),
            text,
            source: None,
            user_id: "sam".into(),
            agent_id: None,
            created_at: time,
            updated_at: time,
            metadata: Metadata::new(),
            embedding,
            version: 1,
            valid_from: time,
            valid_to: None,
            expires_at: None,
        }
    }

    /// Numbers that look random, the same on every run.
    fn vector(seed: usize, length: usize) -> Vec<f32> {
        let mut state = seed as u64 + 1;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..length).map(|_| next() + next()).collect()
    }

    fn search(records: &[Record], query: &str, embedding: Option<&[f32]>) -> Vec<SearchResult> {
        let entries: Vec<_> = records.iter().map(pack_entry).collect();
        let entries: Vec<_> = entries.iter().map(Vec::as_slice).collect();
        let size = shortlist_size(5, embedding).unwrap();
        let found = shortlist(&entries, "sam", query, embedding, size).unwrap();
        assert!(found.len() <= size);
        let found = found.into_iter().map(|(i, keyword)| (records[i].clone(), keyword)).collect();
        rank_shortlist(found, embedding, 5)
    }

    fn newest_first(mut records: Vec<Record>) -> Vec<Record> {
        records.reverse();
        records
    }

    #[test]
    fn finds_the_same_as_reading_everything() {
        let topics = ["tea", "green tea", "coffee", "a dog", "the sea, the sea"];
        let records: Vec<_> = (0..400)
            .map(|i| {
                let text = format!("likes {} and number {}", topics[i % 5], i % 37);
                record(i, text, (i % 7 > 0).then(|| vector(i, 300)))
            })
            .collect();
        for query in ["green tea", "sea 12", "likes", "the", "nothing here", ""] {
            let expected = rank_records(newest_first(records.clone()), query, None, 5);
            assert_eq!(search(&records, query, None), expected, "{query}");
            // Close to one of the records, as a real question is.
            let ours: Vec<_> =
                vector(33, 300).iter().zip(vector(999, 300)).map(|(a, b)| a + 0.5 * b).collect();
            let expected = rank_records(newest_first(records.clone()), query, Some(&ours), 1);
            assert_eq!(search(&records, query, Some(&ours))[..1], expected, "{query}");
        }
    }

    #[test]
    fn long_texts_and_repeated_words_fit() {
        let text = (0..60_000).map(|i| format!("w{i} ")).collect::<String>() + &"tea ".repeat(300);
        let long = record(1, text, Some(vector(1, 4096)));
        assert!(pack_entry(&long).len() < 310_000);
        assert_eq!(search(&[long], "tea", None).len(), 1);
    }

    #[test]
    fn embeddings_without_a_direction_or_of_another_length_match_nothing() {
        let records = [record(1, "tea".into(), Some(vector(1, 300)))];
        assert_eq!(search(&records, "", Some(&vec![0.0; 300])), []);
        assert_eq!(search(&records, "", Some(&vector(1, 301))), []);
        assert_eq!(shortlist_size(5, Some(&[1.0; 255])), None);
    }

    #[test]
    fn a_damaged_entry_is_an_error() {
        let entry = pack_entry(&record(1, "tea".into(), Some(vector(1, 300))));
        for bytes in [&entry[..0], &entry[..HEADER - 1], &entry[..HEADER + 3]] {
            assert!(shortlist(&[bytes], "sam", "tea", None, 5).is_err());
        }
    }
}
