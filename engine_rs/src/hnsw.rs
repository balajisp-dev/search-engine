//! Phase 4: HNSW (Hierarchical Navigable Small World) graph, built step by step.
//!
//! Step B: `search_layer`, the two-heap search within one layer of the graph (concept 2).
//! Step C (now): `insert` / `build` / `search` on ONE layer (every node at level 0), choosing
//!   neighbours the simple way (the m closest). Step D swaps in the diversity heuristic, and
//!   step E adds the random levels and the top-down descent (concept 3).
//!
//! Layout: links[node][layer] = the neighbours of `node` at `layer` (a node at level L has L + 1
//! lists, one per layer 0..=L). Node ids are u32 indexes into `vectors`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

use crate::vectors::Vectors;

/// One node seen during a search: its distance to the query, and its id.
/// Ordered by distance (then id), so a GREATER Candidate is FARTHER from the query.
/// (Given: the same trick as Entry in topk.rs, since f32 has no Ord.)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub dist: f32,
    pub id: u32,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.id.cmp(&other.id))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// The two heaps of concept 2, with Rust's max-heap:
//   candidates: BinaryHeap<Reverse<Candidate>>   top = CLOSEST   ("where do I look next?")
//   results:    BinaryHeap<Candidate>            top = FARTHEST  ("the worst of my best ef")

/// Build settings (concept 4).
#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub m: usize,               // max links per node on layers >= 1
    pub m0: usize,              // max links per node on layer 0 (usually 2 * m)
    pub ef_construction: usize, // the ef used while inserting
    pub seed: u64,              // for the random levels (step E); same seed = same graph
}

impl Default for Params {
    fn default() -> Params {
        Params {
            m: 16,
            m0: 32,
            ef_construction: 100,
            seed: 42,
        }
    }
}

pub struct Hnsw {
    vectors: Vectors,
    params: Params,
    links: Vec<Vec<Vec<u32>>>, // links[node][layer]
    entry_point: u32,
    top_layer: usize,
}

impl Hnsw {
    /// A one-layer graph from hand-written links (links[node] = its layer-0 neighbours).
    /// Used by the tests until insert/build exist.
    pub fn from_layer0_links(vectors: Vectors, links: Vec<Vec<u32>>, entry_point: u32) -> Hnsw {
        assert_eq!(vectors.len(), links.len(), "one link list per vector");
        Hnsw {
            vectors,
            params: Params::default(),
            links: links.into_iter().map(|l| vec![l]).collect(),
            entry_point,
            top_layer: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Neighbours of `node` at `layer` (empty if the node isn't on that layer).
    pub fn neighbours(&self, node: u32, layer: usize) -> &[u32] {
        self.links[node as usize]
            .get(layer)
            .map_or(&[], |l| l.as_slice())
    }

    /// The two-heap search within one layer (concept 2).
    ///
    /// Starts from `entry_points`, explores closest-first, keeps the best `ef` nodes found, and
    /// stops when the closest unexplored candidate is farther than the worst kept result (with
    /// the results full). Returns the kept results as (distance, id), closest first.
    pub fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[u32],
        ef: usize,
        layer: usize,
    ) -> Vec<(f32, u32)> {
        // Given: the three structures. Your part is the loop.
        let mut visited: HashSet<u32> = HashSet::new();
        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut ans: Vec<(f32, u32)> = Vec::new();
        for entry_point in entry_points {
            let score = self.vectors.distance_to(*entry_point, query);
            candidates.push(Reverse(Candidate {
                dist: score,
                id: *entry_point,
            }));
            results.push(Candidate {
                dist: score,
                id: *entry_point,
            });
            if results.len() > ef {
                results.pop();
            }
            visited.insert(*entry_point);
        }
        while let Some(Reverse(candidate)) = candidates.pop() {
            if results.len() >= ef && candidate.dist > results.peek().unwrap().dist {
                break;
            }

            for neighbour in self.neighbours(candidate.id, layer) {
                if visited.contains(neighbour) {
                    continue;
                }
                let score = self.vectors.distance_to(*neighbour, query);
                if results.len() < ef || score < results.peek().unwrap().dist {
                    results.push(Candidate {
                        dist: score,
                        id: *neighbour,
                    });
                    if results.len() > ef {
                        results.pop();
                    }
                    candidates.push(Reverse(Candidate {
                        dist: score,
                        id: *neighbour,
                    }));
                }
                visited.insert(*neighbour);
            }
        }
        for item in results.into_iter() {
            ans.push((item.dist, item.id));
        }
        ans.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ans
    }

    // ---- step C: build the graph (one layer for now) ----

    /// Build a graph over all `vectors`, inserting them in id order (0, 1, 2, ...).
    /// (Given.)
    pub fn build(vectors: Vectors, params: Params) -> Hnsw {
        let n = vectors.len();
        let mut graph = Hnsw {
            vectors,
            params,
            links: vec![Vec::new(); n], // every node starts with no layers; insert fills them in
            entry_point: 0,
            top_layer: 0,
        };
        for id in 0..n as u32 {
            graph.insert(id);
        }
        graph
    }

    /// Insert node `id` (its vector is already in `self.vectors`) into the graph.
    ///
    /// Step C (one layer):
    ///   - the very first node: it becomes the entry point, with one empty link list
    ///   - otherwise: search layer 0 from the entry point with ef = ef_construction, choose
    ///     up to m0 neighbours, link both ways, and trim any neighbour that now has > m0 links
    pub fn insert(&mut self, id: u32) {
        if id == 0 {
            self.entry_point = id;
            self.links[id as usize] = vec![Vec::new()];
        } else {
            let query = self.vectors.get(id).to_vec();
            let candidates =
                self.search_layer(&query, &[self.entry_point], self.params.ef_construction, 0);
            let shortlisted_neighbours = self.select_neighbours(&candidates, self.params.m0);
            self.links[id as usize] = vec![shortlisted_neighbours.clone()];
            for &nb in &shortlisted_neighbours {
                let nb = nb as usize;
                self.links[nb][0].push(id);
                if self.links[nb][0].len() > self.params.m0 {
                    let nb_vec = self.vectors.get(nb as u32);
                    let mut ranked: Vec<(f32, u32)> = self.links[nb][0]
                        .iter()
                        .map(|&x| (self.vectors.distance_to(x, nb_vec), x))
                        .collect();
                    ranked.sort_by(|&x, &y| (x.0.total_cmp(&y.0).then(x.1.cmp(&y.1))));
                    let updated_nb_links = self.select_neighbours(&ranked, self.params.m0);
                    self.links[nb][0] = updated_nb_links;
                }
            }
        }
    }

    /// Choose up to `m` neighbours from `candidates` ((distance, id), closest first).
    /// Step C: simply the m closest. (Step D replaces this with the diversity heuristic.)
    pub fn select_neighbours(&self, candidates: &[(f32, u32)], m: usize) -> Vec<u32> {
        let mut res: Vec<u32> = Vec::new();
        for &candidate in candidates.iter().take(m) {
            res.push(candidate.1);
        }
        res
    }

    /// The k nearest nodes to `query` (distance, id), closest first, searching with `ef`
    /// (at least k). Step C: one layer, starting from the entry point.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(f32, u32)> {
        let mut res = self.search_layer(query, &[self.entry_point], ef.max(k), 0);
        res.truncate(k);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2-D unit vector whose distance (1 - cos) to the query [1, 0] is exactly `d`.
    fn at_distance(d: f32) -> [f32; 2] {
        let cos = 1.0 - d;
        [cos, (1.0 - cos * cos).sqrt()]
    }

    const QUERY: [f32; 2] = [1.0, 0.0];

    /// The concept-2 graph. Distances to the query: A .80, B .60, C .65, D .50, E .40, F .10.
    ///        A
    ///      /   \
    ///     B     C
    ///     |     |
    ///     D     E
    ///           |
    ///           F   <- the true nearest
    fn concept2_graph() -> Hnsw {
        let dists = [0.80, 0.60, 0.65, 0.50, 0.40, 0.10]; // A B C D E F = ids 0..5
        let data: Vec<f32> = dists.iter().flat_map(|&d| at_distance(d)).collect();
        let (a, b, c, d, e, f) = (0, 1, 2, 3, 4, 5);
        let links = vec![
            vec![b, c], // A
            vec![a, d], // B
            vec![a, e], // C
            vec![b],    // D
            vec![c, f], // E
            vec![e],    // F
        ];
        Hnsw::from_layer0_links(Vectors::new(2, data), links, a)
    }

    fn ids(results: &[(f32, u32)]) -> Vec<u32> {
        results.iter().map(|&(_, i)| i).collect()
    }

    #[test]
    fn ef1_is_plain_greedy_and_gets_stuck_at_d() {
        let g = concept2_graph();
        let got = g.search_layer(&QUERY, &[0], 1, 0);
        assert_eq!(ids(&got), vec![3]); // D: the local minimum
    }

    #[test]
    fn ef2_still_misses_f() {
        let g = concept2_graph();
        let got = g.search_layer(&QUERY, &[0], 2, 0);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, 3); // best found is D, F was never reached
    }

    #[test]
    fn ef3_escapes_and_finds_f() {
        let g = concept2_graph();
        let got = g.search_layer(&QUERY, &[0], 3, 0);
        assert_eq!(ids(&got), vec![5, 4, 3]); // F .10, E .40, D .50
        assert!((got[0].0 - 0.10).abs() < 1e-6);
    }

    #[test]
    fn results_are_sorted_and_at_most_ef() {
        let g = concept2_graph();
        for ef in 1..=8 {
            let got = g.search_layer(&QUERY, &[0], ef, 0);
            assert!(got.len() <= ef.min(6));
            assert!(
                got.windows(2).all(|w| w[0].0 <= w[1].0),
                "ef={ef}: not closest-first"
            );
        }
    }

    #[test]
    fn starting_next_to_the_answer() {
        let g = concept2_graph();
        let got = g.search_layer(&QUERY, &[4], 1, 0); // start at E: one hop from F
        assert_eq!(ids(&got), vec![5]);
    }

    #[test]
    fn complete_graph_with_big_ef_is_exact() {
        // every node linked to every other: a big enough ef must return the exact answer
        let (n, dim) = (60, 8);
        let mut data = Vec::with_capacity(n * dim);
        let mut state: u32 = 777;
        for _ in 0..n * dim {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5);
        }
        for row in data.chunks_mut(dim) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x /= norm);
        }
        let links: Vec<Vec<u32>> = (0..n as u32)
            .map(|i| (0..n as u32).filter(|&j| j != i).collect())
            .collect();
        let vectors = Vectors::new(dim, data.clone());
        let query = Vectors::new(dim, data).get(11).to_vec();
        let g = Hnsw::from_layer0_links(vectors, links, 0);
        let got = g.search_layer(&query, &[0], n, 0);
        let exact = g.vectors.exact_knn(&query, n);
        assert_eq!(ids(&got), ids(&exact));
    }

    #[test]
    fn several_entry_points() {
        // starting from both A and E at once: E's side is explored too, so F is found even at ef=1
        let g = concept2_graph();
        let got = g.search_layer(&QUERY, &[0, 4], 1, 0);
        assert_eq!(ids(&got), vec![5]);
    }

    // ---- step C: build + search on random data ----

    /// `n` random unit vectors in `dim` dimensions (a tiny LCG, so every run is identical).
    fn random_unit_vectors(n: usize, dim: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n * dim {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5);
        }
        for row in data.chunks_mut(dim) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x /= norm);
        }
        data
    }

    const N: usize = 2000;
    const DIM: usize = 64; // high enough that small ef visibly misses neighbours
    const QUERIES: usize = 50;
    /// A correct single-layer build with the simple rule reaches ~1.0 here (calibrated on a
    /// reference build: ef=10 0.67, ef=50 0.98, ef=200 1.00).
    const RECALL_EF200: f64 = 0.97;

    fn random_graph() -> Hnsw {
        Hnsw::build(
            Vectors::new(DIM, random_unit_vectors(N, DIM, 1)),
            Params::default(),
        )
    }

    /// Queries are NOT in the graph (a different seed), like real search.
    fn random_queries() -> Vectors {
        Vectors::new(DIM, random_unit_vectors(QUERIES, DIM, 2))
    }

    /// Mean recall@k of graph.search vs exact search, over all queries.
    fn recall_at(graph: &Hnsw, queries: &Vectors, k: usize, ef: usize) -> f64 {
        let mut found = 0;
        for q in 0..queries.len() as u32 {
            let query = queries.get(q);
            let truth: HashSet<u32> = graph
                .vectors
                .exact_knn(query, k)
                .into_iter()
                .map(|(_, i)| i)
                .collect();
            found += graph
                .search(query, k, ef)
                .iter()
                .filter(|(_, i)| truth.contains(i))
                .count();
        }
        found as f64 / (queries.len() * k) as f64
    }

    #[test]
    fn first_nodes() {
        // one node: the entry point, no links. Two nodes: linked to each other.
        let one = Hnsw::build(Vectors::new(2, vec![1.0, 0.0]), Params::default());
        assert_eq!(one.entry_point, 0);
        assert!(one.neighbours(0, 0).is_empty());
        let two = Hnsw::build(Vectors::new(2, vec![1.0, 0.0, 0.0, 1.0]), Params::default());
        assert_eq!(two.neighbours(0, 0), &[1]);
        assert_eq!(two.neighbours(1, 0), &[0]);
    }

    #[test]
    fn link_lists_are_valid() {
        let g = random_graph();
        for node in 0..N as u32 {
            let links = g.neighbours(node, 0);
            assert!(!links.is_empty(), "node {node} has no links");
            assert!(
                links.len() <= g.params.m0,
                "node {node}: {} links > m0",
                links.len()
            );
            assert!(!links.contains(&node), "node {node} links to itself");
            let unique: HashSet<&u32> = links.iter().collect();
            assert_eq!(
                unique.len(),
                links.len(),
                "node {node} has a duplicate link"
            );
        }
    }

    #[test]
    fn every_node_is_reachable() {
        // walking links from the entry point must reach every node: no islands
        let g = random_graph();
        let mut seen = vec![false; N];
        let mut stack = vec![g.entry_point];
        seen[g.entry_point as usize] = true;
        while let Some(node) = stack.pop() {
            for &nb in g.neighbours(node, 0) {
                if !seen[nb as usize] {
                    seen[nb as usize] = true;
                    stack.push(nb);
                }
            }
        }
        assert_eq!(seen.iter().filter(|&&s| s).count(), N);
    }

    #[test]
    fn search_returns_k_sorted_results() {
        let g = random_graph();
        let queries = random_queries();
        let got = g.search(queries.get(0), 10, 50);
        assert_eq!(got.len(), 10);
        assert!(got.windows(2).all(|w| w[0].0 <= w[1].0));
        assert_eq!(
            g.search(queries.get(0), 10, 1).len(),
            10,
            "ef below k is raised to k"
        );
    }

    #[test]
    fn a_stored_vector_finds_itself() {
        let g = random_graph();
        for id in [0u32, 7, 999, 1999] {
            let query = g.vectors.get(id).to_vec();
            assert_eq!(g.search(&query, 1, 50)[0].1, id);
        }
    }

    #[test]
    fn recall_rises_with_ef() {
        let g = random_graph();
        let queries = random_queries();
        let r10 = recall_at(&g, &queries, 10, 10);
        let r50 = recall_at(&g, &queries, 10, 50);
        let r200 = recall_at(&g, &queries, 10, 200);
        println!("recall@10: ef=10 {r10:.3}  ef=50 {r50:.3}  ef=200 {r200:.3}");
        assert!(
            r10 <= r50 && r50 <= r200,
            "recall must not drop as ef grows"
        );
        assert!(r200 >= RECALL_EF200, "recall@10 at ef=200 is {r200:.3}");
    }
}
