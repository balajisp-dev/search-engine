//! Lesson 7: collections and sorting. HashMap (Counter), sort_by, and a top-k min-heap.
//!
//! The tie rule (same as the Python engine): higher score first; on equal scores, the smaller doc
//! position wins. Every search mode must follow it, so results compare equal across modes.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

// ---- part 1: HashMap ----

/// How many times each token appears: Python's Counter(tokens).
pub fn term_counts(tokens: &[&str]) -> HashMap<String, u32> {
    let mut freq: HashMap<String, u32> = HashMap::new();
    for token in tokens {
        *freq.entry(token.to_string()).or_insert(0) += 1;
    }
    freq
}

// ---- part 2: sorting ----

/// Sort (doc, score) pairs best first: score high to low, then doc low to high.
pub fn sort_results(results: &mut [(u32, f64)]) {
    results.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

// ---- part 3: top-k heap ----

/// One scored doc. Ordered so that a GREATER Entry is a BETTER result:
/// higher score is better; on equal scores, the smaller doc is better.
/// (Given: this is the `impl Ord` that lets BinaryHeap compare entries; see the lesson.)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    pub doc: u32,
    pub score: f64,
}

impl Eq for Entry {}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score) // higher score = greater
            .then(other.doc.cmp(&self.doc)) // equal score: smaller doc = greater (note: reversed)
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Keeps the best k entries seen so far. The heap's top is the WORST kept entry, so it can be
/// compared with (and replaced by) each new doc in O(log k): Python's heapq min-heap.
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Reverse<Entry>>, // Reverse turns Rust's max-heap into a min-heap
}

impl TopK {
    pub fn new(k: usize) -> TopK {
        TopK {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    /// Offer a scored doc: keep it if there is room, or if it is better than the worst kept entry
    /// (which is then dropped).
    pub fn push(&mut self, doc: u32, score: f64) {
        let new_entry = Entry { doc, score };
        if self.heap.len() < self.k {
            self.heap.push(Reverse(new_entry));
            return;
        }
        let worst = self.heap.peek();
        if let Some(Reverse(entry)) = worst
            && new_entry > *entry
        {
            self.heap.pop();
            self.heap.push(Reverse(new_entry));
        }
    }

    /// theta: the k-th best score so far, i.e. what a new doc must beat. None until k docs are kept.
    pub fn theta(&self) -> Option<f64> {
        if self.heap.len() < self.k {
            return None;
        }
        if let Some(Reverse(worst)) = self.heap.peek() {
            return Some(worst.score);
        }
        None
    }

    /// The kept entries as (doc, score), best first. Consumes the TopK (it takes `self`).
    pub fn into_sorted(self) -> Vec<(u32, f64)> {
        let mut result: Vec<(u32, f64)> = Vec::with_capacity(self.heap.len());
        for Reverse(item) in self.heap.into_sorted_vec() {
            result.push((item.doc, item.score));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_counts_like_counter() {
        let counts = term_counts(&["cell", "cancer", "cell", "cell"]);
        assert_eq!(counts.len(), 2);
        assert_eq!(counts["cell"], 3);
        assert_eq!(counts["cancer"], 1);
        assert!(term_counts(&[]).is_empty());
    }

    #[test]
    fn sort_results_tie_rule() {
        let mut results = vec![(9, 1.0), (4, 2.5), (7, 1.0), (2, 0.5), (5, 2.5)];
        sort_results(&mut results);
        assert_eq!(
            results,
            vec![(4, 2.5), (5, 2.5), (7, 1.0), (9, 1.0), (2, 0.5)]
        );
    }

    #[test]
    fn entry_order_matches_tie_rule() {
        let a = Entry { doc: 1, score: 2.0 };
        let b = Entry { doc: 9, score: 2.0 };
        let c = Entry { doc: 0, score: 1.0 };
        assert!(a > b); // same score: smaller doc is better
        assert!(b > c); // higher score is better
    }

    #[test]
    fn topk_keeps_best_k() {
        let mut top = TopK::new(2);
        for (doc, score) in [(0, 1.0), (1, 5.0), (2, 3.0), (3, 0.5)] {
            top.push(doc, score);
        }
        assert_eq!(top.into_sorted(), vec![(1, 5.0), (2, 3.0)]);
    }

    #[test]
    fn theta_is_none_until_full() {
        let mut top = TopK::new(3);
        top.push(0, 1.0);
        top.push(1, 4.0);
        assert_eq!(top.theta(), None);
        top.push(2, 2.0);
        assert_eq!(top.theta(), Some(1.0)); // the 3rd best so far
        top.push(3, 3.0); // beats 1.0, so 1.0 is dropped
        assert_eq!(top.theta(), Some(2.0));
    }

    #[test]
    fn ties_keep_the_smaller_doc() {
        // the Phase 3 bug: docs 5 and 9 tie at 8.0, then doc 20 (9.0) pushes one out. Doc 9 must go.
        let mut top = TopK::new(2);
        top.push(5, 8.0);
        top.push(9, 8.0);
        top.push(20, 9.0);
        assert_eq!(top.into_sorted(), vec![(20, 9.0), (5, 8.0)]);
    }

    #[test]
    fn a_later_tie_does_not_get_in() {
        // a doc that only ties theta can't enter (docs arrive in increasing doc order)
        let mut top = TopK::new(1);
        top.push(3, 2.0);
        top.push(8, 2.0);
        assert_eq!(top.into_sorted(), vec![(3, 2.0)]);
    }

    #[test]
    fn k_larger_than_input() {
        let mut top = TopK::new(10);
        top.push(1, 1.0);
        assert_eq!(top.theta(), None);
        assert_eq!(top.into_sorted(), vec![(1, 1.0)]);
    }

    #[test]
    fn topk_matches_sort_everything() {
        // 1000 docs in increasing doc order with many tied scores; top 37 must equal "sort all, cut"
        let all: Vec<(u32, f64)> = (0..1000)
            .map(|d| (d, ((d * 7919) % 50) as f64 / 4.0))
            .collect();
        let mut top = TopK::new(37);
        for &(doc, score) in &all {
            top.push(doc, score);
        }
        let mut expected = all.clone();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expected.truncate(37);
        assert_eq!(top.into_sorted(), expected);
    }
}
