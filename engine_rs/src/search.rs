//! The port: document-at-a-time search over a Segment, with WAND and Block-Max WAND skipping.
//! The Rust twin of MyBM25Retriever.search in engine_py/bm25.py (modes daat / wand / bmw).
//!
//! One call per query: Python analyzes the query, counts terms, and hands the counts here;
//! this returns the top k (doc position, score), best first, with the tie rule
//! (higher score first, then smaller doc position).
//!
//! The pieces you need already exist:
//!   scoring::{idf, length_norm, tf_part}   BM25 math            (Lesson 1)
//!   Segment::cursor, BlockCursor            walking + skipping   (Lessons 8-9)
//!   TopK                                    heap + theta + ties  (Lesson 7)

use crate::block_cursor::BlockCursor;
use crate::cursor::EXHAUSTED;
use crate::scoring::{idf, length_norm, tf_part};
use crate::segment::Segment;
use crate::topk::{self, TopK};
use std::collections::HashMap;

/// Which search loop to run. An enum is a type with a fixed set of choices (see the lesson).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    Daat, // score every doc, no skipping
    Wand, // skip docs whose term upper bounds can't beat theta
    Bmw,  // also skip runs of docs whose block maxes can't beat theta
}

/// Work counters for one search (the latency chart's "postings scored" and "blocks decoded").
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Stats {
    pub postings_scored: u64,
    pub blocks_decoded: u64,
}

/// One query term during a search: its cursor plus what scoring needs.
/// (Given, so the loop is what you write. Build one per distinct query term.)
pub struct QueryTerm<'a> {
    pub cursor: BlockCursor<'a>,
    pub idf: f64,   // idf(n, df) of the term
    pub count: u32, // how many times the term appears in the query
}

impl QueryTerm<'_> {
    /// The most this term can add to any doc's score: ub x count.
    pub fn max_score(&self) -> f64 {
        self.cursor.ub() * self.count as f64
    }
}

/// BM25 contribution of one posting: idf x tf_part x count. `doc` is the posting's doc position.
pub fn posting_score(seg: &Segment, term: &QueryTerm, doc: u32, tf: u32) -> f64 {
    let l = length_norm(seg.docs_len[doc as usize], seg.avgdl);
    term.idf * tf_part(tf, l) * term.count as f64
}

/// Top `k` docs for the query, as (doc position, score), best first.
/// `terms` = (term, count in the query) for each DISTINCT query term.
pub fn search(
    seg: &Segment,
    terms: &[(&str, u32)],
    k: usize,
    mode: Mode,
) -> (Vec<(u32, f64)>, Stats) {
    // Given: the setup (one QueryTerm per distinct term) and the stats/result plumbing.
    let mut query: Vec<QueryTerm> = terms
        .iter()
        .map(|&(term, count)| QueryTerm {
            cursor: seg.cursor(term),
            idf: idf(seg.n, seg.df(term)),
            count,
        })
        .collect();
    let mut top = TopK::new(k);
    let mut stats = Stats::default();
    if query.is_empty() {
        return (Vec::new(), stats);
    }

    // ---- your part: the document-at-a-time loop ----
    //
    // Repeat until every cursor is exhausted:
    //   1. (Wand / Bmw, once `top` is full) find the pivot with max_score(); no pivot -> stop.
    //      (Bmw) check the block maxes at the pivot (cursor.block_max_at); if they can't beat
    //      theta, jump the cursors to the target (with the cap) and start the next round.
    //      Otherwise advance the cursors before the pivot to it.
    //   2. min_doc = the smallest cursor.doc(); EXHAUSTED -> stop.
    //   3. Score min_doc: add posting_score for every cursor sitting on it (stats.postings_scored
    //      += 1 each), and move those cursors on with next().
    //   4. top.push(min_doc, score).
    //
    // Mode::Daat skips step 1. Mode::Wand never does the block-max check.
    let _ = (&mut query, &mut top, &mut stats, mode);
    let mut min_doc = 1000000;
    while min_doc != EXHAUSTED {
        query.sort_by_key(|t| t.cursor.doc());
        let mut running_total = 0.0;
        if mode != Mode::Daat
            && let Some(theta) = top.theta()
        {
            let mut pivot: u32 = u32::MAX;
            let mut target: u32 = pivot;
            for t in &query {
                running_total += t.max_score();
                if running_total > theta {
                    pivot = t.cursor.doc();
                    target = pivot;
                    break;
                }
            }
            if pivot == u32::MAX {
                break;
            }
            if mode == Mode::Bmw {
                let mut total_block_max = 0.0;
                let mut min_last_doc = EXHAUSTED;
                for t in &query {
                    if t.cursor.doc() <= pivot {
                        let (block_max, last_doc) = t.cursor.block_max_at(pivot);
                        total_block_max += block_max * t.count as f64;
                        min_last_doc = min_last_doc.min(last_doc);
                    }
                }
                if total_block_max > theta {
                    target = pivot;
                } else {
                    target = min_last_doc.saturating_add(1);
                    for t in &query {
                        if t.cursor.doc() > pivot {
                            target = target.min(t.cursor.doc());
                        }
                    }
                    for t in &mut query {
                        if t.cursor.doc() < target {
                            t.cursor.advance(target);
                        }
                    }
                    continue;
                }
            }
            for t in &mut query {
                if t.cursor.doc() <= pivot {
                    t.cursor.advance(target);
                }
            }
        }
        query.sort_by_key(|t| t.cursor.doc());
        min_doc = query[0].cursor.doc();
        if min_doc == EXHAUSTED {
            break;
        }
        let mut doc_score = 0.0;
        for t in &mut query {
            if t.cursor.doc() == min_doc {
                doc_score += posting_score(seg, t, t.cursor.doc(), t.cursor.tf());
                t.cursor.next();
                stats.postings_scored += 1;
            }
        }
        top.push(min_doc, doc_score);
    }

    #[allow(unreachable_code)]
    {
        stats.blocks_decoded = query.iter().map(|t| t.cursor.blocks_decoded as u64).sum();
        (top.into_sorted(), stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor::EXHAUSTED;
    use std::path::PathBuf;

    fn scifact() -> Option<Segment> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../indexes/scifact/segment_0");
        path.exists().then(|| Segment::open(&path).unwrap())
    }

    /// The answer key: score EVERY matching doc (no skipping), sort with the tie rule, cut at k.
    fn exhaustive(seg: &Segment, terms: &[(&str, u32)], k: usize) -> Vec<(u32, f64)> {
        let mut scores: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        for &(term, count) in terms {
            let t = QueryTerm {
                cursor: seg.cursor(term),
                idf: idf(seg.n, seg.df(term)),
                count,
            };
            let mut cursor = seg.cursor(term);
            while cursor.doc() != EXHAUSTED {
                *scores.entry(cursor.doc()).or_insert(0.0) +=
                    posting_score(seg, &t, cursor.doc(), cursor.tf());
                cursor.next();
            }
        }
        let mut all: Vec<(u32, f64)> = scores.into_iter().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    fn ids(results: &[(u32, f64)]) -> Vec<u32> {
        results.iter().map(|&(d, _)| d).collect()
    }

    /// Test queries built from real SciFact terms: common, rare, mixed, repeated, unseen.
    fn queries() -> Vec<Vec<(&'static str, u32)>> {
        vec![
            vec![("cancer", 1)],
            vec![("cancer", 1), ("cell", 1)],
            vec![("aspirin", 1), ("cancer", 1), ("risk", 1)],
            vec![("cell", 2), ("cancer", 1)], // a repeated query term counts twice
            vec![("vitamin", 1), ("defici", 1), ("bone", 1)],
            vec![("zzzqqq", 1)],                 // unseen: no results
            vec![("zzzqqq", 1), ("aspirin", 1)], // unseen + seen
            vec![
                ("protein", 1),
                ("express", 1),
                ("gene", 1),
                ("regul", 1),
                ("mous", 1),
                ("tumor", 1),
            ],
        ]
    }

    #[test]
    fn every_mode_matches_exhaustive() {
        let Some(seg) = scifact() else { return };
        for terms in queries() {
            for k in [1, 10, 100] {
                let expected = exhaustive(&seg, &terms, k);
                for mode in [Mode::Daat, Mode::Wand, Mode::Bmw] {
                    let (got, _) = search(&seg, &terms, k, mode);
                    assert_eq!(ids(&got), ids(&expected), "{mode:?} k={k} {terms:?}");
                    for (g, e) in got.iter().zip(&expected) {
                        assert!((g.1 - e.1).abs() < 1e-9, "{mode:?} score {terms:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn skipping_scores_fewer_postings() {
        let Some(seg) = scifact() else { return };
        let terms = [
            ("protein", 1),
            ("express", 1),
            ("gene", 1),
            ("cancer", 1),
            ("cell", 1),
        ];
        let (_, daat) = search(&seg, &terms, 10, Mode::Daat);
        let (_, wand) = search(&seg, &terms, 10, Mode::Wand);
        let (_, bmw) = search(&seg, &terms, 10, Mode::Bmw);
        assert!(
            wand.postings_scored < daat.postings_scored,
            "{wand:?} vs {daat:?}"
        );
        assert!(
            bmw.postings_scored <= wand.postings_scored,
            "{bmw:?} vs {wand:?}"
        );
    }

    #[test]
    fn empty_query_returns_nothing() {
        let Some(seg) = scifact() else { return };
        let (got, stats) = search(&seg, &[], 10, Mode::Bmw);
        assert!(got.is_empty());
        assert_eq!(stats.postings_scored, 0);
    }
}
