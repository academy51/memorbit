//! Backend-independent scoring: BM25 keywords, plus cosine similarity if embedded.

use std::collections::{HashMap, HashSet};

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::{Record, SearchResult};

// Starting values, not tuned against a benchmark.
const VECTOR_WEIGHT: f64 = 0.7;
const K1: f64 = 1.5;
const B: f64 = 0.75;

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
            let score = match embedding {
                None => keyword,
                Some(query) => {
                    let similarity = record.embedding.as_deref().map_or(0.0, |e| cosine(query, e));
                    VECTOR_WEIGHT * similarity + (1.0 - VECTOR_WEIGHT) * keyword
                }
            };
            SearchResult { record, score }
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

fn bm25(query: &str, records: &[Record]) -> Vec<f64> {
    let words: HashSet<String> = tokenize(query).into_iter().collect();
    let stopwords: HashSet<&str> = STOPWORDS.split_whitespace().collect();
    let mut terms: Vec<&String> =
        words.iter().filter(|word| !stopwords.contains(word.as_str())).collect();
    if terms.is_empty() {
        terms = words.iter().collect();
    }
    // A fixed order, so that floating point sums are the same on every run.
    terms.sort();

    let mut lengths = Vec::with_capacity(records.len());
    let mut counts: HashMap<&str, Vec<(usize, f64)>> =
        terms.iter().map(|term| (term.as_str(), Vec::new())).collect();
    for (i, record) in records.iter().enumerate() {
        let tokens = tokenize(&record.text);
        lengths.push(tokens.len() as f64);
        for token in &tokens {
            if let Some(hits) = counts.get_mut(token.as_str()) {
                match hits.last_mut() {
                    Some((last, count)) if *last == i => *count += 1.0,
                    _ => hits.push((i, 1.0)),
                }
            }
        }
    }

    let total = records.len() as f64;
    let average = (lengths.iter().sum::<f64>() / total.max(1.0)).max(1.0);
    let mut scores = vec![0.0; records.len()];
    for term in terms {
        let hits = &counts[term.as_str()];
        let containing = hits.len() as f64;
        let idf = (1.0 + (total - containing + 0.5) / (containing + 0.5)).ln();
        for &(i, count) in hits {
            let norm = K1 * (1.0 - B + B * lengths[i] / average);
            scores[i] += idf * count * (K1 + 1.0) / (count + norm);
        }
    }
    scores
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    // Memory refuses to mix models, but a store may be filled in other ways.
    if a.len() != b.len() {
        return 0.0;
    }
    let (mut dot, mut a_squared, mut b_squared) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        a_squared += x * x;
        b_squared += y * y;
    }
    let norm = (a_squared * b_squared).sqrt();
    if norm > 0.0 { (dot / norm).clamp(0.0, 1.0) } else { 0.0 }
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
