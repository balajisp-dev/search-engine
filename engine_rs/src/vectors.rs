//! Phase 4, step A: a flat store of embedding vectors, the distance between them, and exact
//! (brute-force) k-nearest-neighbour search, the answer key every HNSW test is measured against.
//!
//! All vectors are unit length (the embedding model normalizes them), so
//!     cosine similarity = dot product        and        distance = 1 - dot product
//! Distance 0 = identical direction, 1 = unrelated, 2 = opposite. Smaller is closer.
//!
//! Everything is f32 (embeddings arrive as float32; half the memory of f64, faster loops).

/// `n` vectors of `dim` floats each, stored row after row in one flat array
/// (row i is data[i*dim .. (i+1)*dim]).
pub struct Vectors {
    dim: usize,
    data: Vec<f32>,
}

impl Vectors {
    /// Wrap a flat array. Panics if its length is not a multiple of `dim`.
    pub fn new(dim: usize, data: Vec<f32>) -> Vectors {
        assert!(
            dim > 0 && data.len().is_multiple_of(dim),
            "data length must be a multiple of dim"
        );
        Vectors { dim, data }
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row `i` as a slice (a view into `data`: no copy).
    pub fn get(&self, i: u32) -> &[f32] {
        &self.data[i as usize * self.dim..(i as usize + 1) * self.dim]
    }

    /// 1 - dot(a, b). Both slices have `dim` entries.
    pub fn distance(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
        1.0 - dot
    }

    /// Distance from the stored vector `i` to `query`.
    pub fn distance_to(&self, i: u32, query: &[f32]) -> f32 {
        Self::distance(self.get(i), query)
    }

    /// Exact k nearest neighbours of `query`: (distance, index), closest first; ties by smaller
    /// index. Compares against every vector (the brute-force answer key).
    pub fn exact_knn(&self, query: &[f32], k: usize) -> Vec<(f32, u32)> {
        let mut results: Vec<(f32, u32)> = Vec::new();
        let mut i: u32 = 0;
        while i < (self.data.len() / self.dim) as u32 {
            results.push((self.distance_to(i, query), i));
            i += 1;
        }
        results.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        results.truncate(k);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    // four unit vectors in 2-D: east, north, north-east, west
    fn compass() -> Vectors {
        let r = std::f32::consts::FRAC_1_SQRT_2;
        Vectors::new(2, vec![1.0, 0.0, 0.0, 1.0, r, r, -1.0, 0.0])
    }

    #[test]
    fn len_and_get() {
        let v = compass();
        assert_eq!((v.len(), v.dim()), (4, 2));
        assert_eq!(v.get(0), &[1.0, 0.0]);
        assert_eq!(v.get(3), &[-1.0, 0.0]);
    }

    #[test]
    fn distance_values() {
        let v = compass();
        assert!(close(Vectors::distance(v.get(0), v.get(0)), 0.0)); // same direction
        assert!(close(Vectors::distance(v.get(0), v.get(1)), 1.0)); // at right angles
        assert!(close(Vectors::distance(v.get(0), v.get(3)), 2.0)); // opposite
        assert!(close(
            v.distance_to(2, &[1.0, 0.0]),
            1.0 - std::f32::consts::FRAC_1_SQRT_2
        )); // 45 degrees
        assert!(close(
            Vectors::distance(v.get(0), v.get(1)),
            Vectors::distance(v.get(1), v.get(0))
        )); // symmetric
    }

    #[test]
    fn exact_knn_orders_closest_first() {
        let v = compass();
        let query = [1.0, 0.0]; // east
        let got = v.exact_knn(&query, 3);
        let ids: Vec<u32> = got.iter().map(|&(_, i)| i).collect();
        assert_eq!(ids, vec![0, 2, 1]); // east itself, then north-east, then north
        assert!(close(got[0].0, 0.0));
        assert!(
            got.windows(2).all(|w| w[0].0 <= w[1].0),
            "distances must be increasing"
        );
    }

    #[test]
    fn exact_knn_ties_by_index_and_k_larger_than_n() {
        // north and south are equally far (distance 1) from east: the smaller index wins
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let v = Vectors::new(2, vec![1.0, 0.0, 0.0, -1.0, 0.0, 1.0, r, r]);
        let got = v.exact_knn(&[1.0, 0.0], 10);
        let ids: Vec<u32> = got.iter().map(|&(_, i)| i).collect();
        assert_eq!(ids, vec![0, 3, 1, 2]); // k > n: just everything, in order
    }

    #[test]
    fn exact_knn_on_random_data_matches_a_naive_scan() {
        // 500 random unit vectors in 16-D; the closest one by a plain min must come first
        let (n, dim) = (500, 16);
        let mut data = Vec::with_capacity(n * dim);
        let mut state: u32 = 12345;
        for _ in 0..n * dim {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223); // tiny LCG: reproducible
            data.push((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5);
        }
        for row in data.chunks_mut(dim) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x /= norm);
        }
        let v = Vectors::new(dim, data);
        let query = v.get(7).to_vec();
        let got = v.exact_knn(&query, 5);
        assert_eq!(got[0].1, 7); // a vector's nearest neighbour is itself
        let best = (0..n as u32)
            .min_by(|&a, &b| {
                v.distance_to(a, &query)
                    .total_cmp(&v.distance_to(b, &query))
            })
            .unwrap();
        assert_eq!(got[0].1, best);
        assert_eq!(got.len(), 5);
    }
}
