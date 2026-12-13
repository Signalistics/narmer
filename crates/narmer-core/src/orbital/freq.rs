//! Fixed-memory Space-Saving (heavy-hitters) word frequency sketch (§3.5).
//!
//! Tracks approximate top-K word counts over arbitrarily long documents in O(K) memory
//! without growing with input length.

use std::collections::HashMap;

use crate::orbital::gate::extract_content_words;

/// Space-Saving approximate frequency tracker with fixed entry capacity.
#[derive(Clone, Debug)]
pub struct FrequencySketch {
    capacity: usize,
    /// Word -> (estimated_count, overestimation_error).
    counts: HashMap<String, (u64, u64)>,
    total_words: u64,
}

impl FrequencySketch {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        Self {
            capacity: cap,
            counts: HashMap::with_capacity(cap),
            total_words: 0,
        }
    }

    pub fn clear(&mut self) {
        self.counts.clear();
        self.total_words = 0;
    }

    pub fn total_words(&self) -> u64 {
        self.total_words
    }

    /// Updates the sketch with all content words in `text`.
    pub fn ingest_text(&mut self, text: &str) {
        for word in extract_content_words(text) {
            self.observe(word);
        }
    }

    /// Observes a single normalized token using the Space-Saving replacement rule.
    pub fn observe(&mut self, word: String) {
        self.total_words += 1;
        if let Some((cnt, _err)) = self.counts.get_mut(&word) {
            *cnt += 1;
            return;
        }
        if self.counts.len() < self.capacity {
            self.counts.insert(word, (1, 0));
            return;
        }
        // Replace the minimum-count entry, inheriting its count + 1 as upper bound.
        if let Some((min_key, min_cnt)) = self
            .counts
            .iter()
            .min_by_key(|(_, (cnt, _))| *cnt)
            .map(|(k, &(cnt, _))| (k.clone(), cnt))
        {
            self.counts.remove(&min_key);
            self.counts.insert(word, (min_cnt + 1, min_cnt));
        }
    }

    /// Returns the top `k` words ordered by descending estimated count.
    pub fn top_k(&self, k: usize) -> Vec<(String, u64)> {
        let mut items: Vec<(String, u64)> = self
            .counts
            .iter()
            .map(|(w, &(c, _))| (w.clone(), c))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(k);
        items
    }

    /// Formats a compact summary statement suitable for storing as an orbital summary record.
    pub fn summary_statement(&self, top_n: usize) -> Option<String> {
        if self.counts.is_empty() {
            return None;
        }
        let top = self.top_k(top_n);
        let list: Vec<String> = top.into_iter().map(|(w, c)| format!("{w} ({c})")).collect();
        Some(format!(
            "Document most frequent common words summary: {}.",
            list.join(", ")
        ))
    }

    pub fn resident_bytes(&self) -> usize {
        self.counts
            .iter()
            .map(|(k, _)| k.capacity() + std::mem::size_of::<(String, (u64, u64))>())
            .sum()
    }
}
