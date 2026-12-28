//! Backend-independent scoring: BM25 keywords, plus cosine similarity if embedded.

use std::collections::HashMap;

pub(crate) use crate::words::{count_words, query_words};
use crate::{Record, SearchResult};

// Starting values, not tuned against a benchmark.
pub(crate) const VECTOR_WEIGHT: f64 = 0.7;
pub(crate) const K1: f64 = 1.5;
pub(crate) const B: f64 = 0.75;

/// Scores records against a query and returns the best, highest score first.
///
/// Scores run from 0 to 1, and records that do not match at all are left out.
pub fn rank_records(
    records: Vec<Record>,
    query: &str,
    embedding: Option<&[f32]>,
    limit: usize,
) -> Vec<SearchResult> {
    let mut keyword = bm25(query, &records);
    let best = keyword.iter().copied().fold(0.0, f64::max);
    if best > 0.0 {
        keyword.iter_mut().for_each(|score| *score /= best);
    }
    let mut results: Vec<_> = records
        .into_iter()
        .zip(keyword)
        .map(|(record, keyword)| {
            let similarity =
                embedding.map(|ours| record.embedding.as_deref().map_or(0.0, |e| cosine(ours, e)));
            SearchResult { record, score: combine(similarity, keyword) }
        })
        .filter(|result| result.score > 0.0)
        .collect();
    results.sort_by(|a, b| b.score.total_cmp(&a.score));
    results.truncate(limit);
    results
}

/// Scores one query word at a time. Common words count less, and so does a word
/// in a long text.
pub(crate) struct Bm25 {
    records: f64,
    average_length: f64,
}

impl Bm25 {
    pub(crate) fn new(records: usize, words: u64) -> Self {
        let average_length = (words as f64 / (records as f64).max(1.0)).max(1.0);
        Self { records: records as f64, average_length }
    }

    /// Returns what each of the records with this word gains. Takes how often it
    /// occurs in them, and their lengths.
    pub(crate) fn score(&self, hits: impl ExactSizeIterator<Item = (u32, u32)>) -> Vec<f64> {
        let containing = hits.len() as f64;
        let idf = (1.0 + (self.records - containing + 0.5) / (containing + 0.5)).ln();
        hits.map(|(count, length)| {
            let count = f64::from(count);
            let norm = K1 * (1.0 - B + B * f64::from(length) / self.average_length);
            idf * count * (K1 + 1.0) / (count + norm)
        })
        .collect()
    }
}

/// The final score. `keyword` is relative to the best match, so from 0 to 1.
pub(crate) fn combine(similarity: Option<f64>, keyword: f64) -> f64 {
    match similarity {
        None => keyword,
        Some(similarity) => VECTOR_WEIGHT * similarity + (1.0 - VECTOR_WEIGHT) * keyword,
    }
}

fn bm25(query: &str, records: &[Record]) -> Vec<f64> {
    let words = query_words(query);
    let mut hits: HashMap<&str, Vec<(usize, u32)>> =
        words.iter().map(|word| (word.as_str(), Vec::new())).collect();
    let mut lengths = Vec::with_capacity(records.len());
    for (i, record) in records.iter().enumerate() {
        let (counts, length) = count_words(&record.text);
        lengths.push(length);
        for (word, hits) in &mut hits {
            hits.extend(counts.get(*word).map(|&count| (i, count)));
        }
    }
    let bm25 = Bm25::new(records.len(), lengths.iter().map(|&length| u64::from(length)).sum());
    let mut scores = vec![0.0; records.len()];
    for word in &words {
        let hits = &hits[word.as_str()];
        let gains = bm25.score(hits.iter().map(|&(i, count)| (count, lengths[i])));
        for (&(i, _), gain) in hits.iter().zip(gains) {
            scores[i] += gain;
        }
    }
    scores
}

/// How alike two embeddings are, from 0 to 1.
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
    // Memory refuses to mix models, but a store may be filled in other ways.
    if a.len() != b.len() {
        return 0.0;
    }
    let norm = (f64::from(dot(a, a)) * f64::from(dot(b, b))).sqrt();
    if norm > 0.0 { (f64::from(dot(a, b)) / norm).clamp(0.0, 1.0) } else { 0.0 }
}

/// Adds in 16 separate sums, which the compiler turns into vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let mut sums = [0.0; 16];
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}
