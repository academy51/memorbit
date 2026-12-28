//! Backend-independent scoring: BM25 keywords, plus cosine similarity if embedded.

use std::collections::{HashMap, HashSet};

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::{Record, SearchResult};

// Starting values, not tuned against a benchmark.
pub(crate) const VECTOR_WEIGHT: f64 = 0.7;
pub(crate) const K1: f64 = 1.5;
pub(crate) const B: f64 = 0.75;

const STOPWORDS: &str = "a an and are as at be been by can could did do does for from had has \
    have how i in is it its me my of on or our she he should so that the their them they this to \
    us was we were what when where which who whom why will with would you your";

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

/// Splits into lowercase words. Combining marks stay, so Indic words stay whole.
fn tokenize(text: &str) -> Vec<String> {
    let folded = text.nfkc().collect::<String>().to_lowercase();
    folded
        .split(|c: char| !c.is_alphanumeric() && !is_combining_mark(c))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The words of a query that are worth looking for, each once.
pub(crate) fn query_words(query: &str) -> Vec<String> {
    let stopwords: HashSet<&str> = STOPWORDS.split_whitespace().collect();
    let mut words = tokenize(query);
    // A fixed order, so that floating point sums are the same on every run.
    words.sort();
    words.dedup();
    if words.iter().any(|word| !stopwords.contains(word.as_str())) {
        words.retain(|word| !stopwords.contains(word.as_str()));
    }
    words
}

/// Raise this whenever [`count_words`] would split a text into other words than
/// before. Indexes that were saved with another number are then made again.
pub const WORD_RULES: u8 = 1;

/// How often each word occurs in a text, and how many words it has in all.
pub(crate) fn count_words(text: &str) -> (HashMap<String, u32>, u32) {
    let mut counts = HashMap::new();
    let mut total = 0;
    for word in tokenize(text) {
        *counts.entry(word).or_default() += 1;
        total += 1;
    }
    (counts, total)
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

#[cfg(test)]
mod tests {
    use super::tokenize;

    #[test]
    fn tokenize_handles_punctuation_case_and_indic_marks() {
        assert_eq!(tokenize("Hi, REX-2!"), ["hi", "rex", "2"]);
        assert_eq!(tokenize("తెలుగు పాటలు"), ["తెలుగు", "పాటలు"]);
        assert_eq!(tokenize("हिन्दी"), ["हिन्दी"]);
        assert!(tokenize(" ?! ").is_empty());
    }
}
