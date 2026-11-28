//! Lesson 8: the real postings cursor. It BORROWS the segment's bytes and this term's block
//! headers (lifetime 'a), and decodes a block only when it lands in it.
//!
//! This is your Lesson 5 Cursor (doc / tf / next / advance) plus your Lesson 6 block functions,
//! the Rust twin of engine_py's PostingsCursor:
//!   - block n's bytes are  bytes[header.offset .. header.offset + header.length]
//!   - it holds BLOCK_SIZE postings, except the last block (what's left of df)
//!   - its gaps start from the previous block's last_doc (0 for block 0)
//!   - advance(target) skips whole blocks using last_doc, without decoding them

use crate::blocks::Header;
use crate::cursor::EXHAUSTED;
use crate::varint::decode_block;

/// Postings per block (must match engine_py/segment.py's BLOCK_SIZE).
pub const BLOCK_SIZE: usize = 128;
pub struct BlockCursor<'a> {
    bytes: &'a [u8],           // ALL of postings.bin (borrowed, never copied)
    headers: &'a [Header],     // only this term's headers (borrowed)
    df: usize,                 // this term's number of postings
    ub: f64,                   // this term's upper bound
    block: usize,              // index (into headers) of the current block
    postings: Vec<(u32, u32)>, // the current block, decoded (owned: we create it)
    i: usize,                  // position inside `postings`
    pub blocks_decoded: usize, // how many blocks were decoded (tests use it to prove skipping)
}

impl<'a> BlockCursor<'a> {
    /// A cursor on the term's first posting (decodes block 0). Exhausted at once if there are no
    /// headers (an unseen term).
    pub fn new(bytes: &'a [u8], headers: &'a [Header], df: usize, ub: f64) -> BlockCursor<'a> {
        //find the terms first posting block index
        let mut cursor = BlockCursor {
            bytes,
            headers,
            df,
            ub,
            block: 0,
            postings: vec![],
            i: 0,
            blocks_decoded: 0,
        };
        cursor.load_block(0);
        cursor
    }

    /// Decode block n and point at its first posting. Past the last block: exhausted
    /// (empty postings).
    fn load_block(&mut self, n: usize) {
        if n >= self.headers.len() {
            self.i = 0;
            self.block = n;
            self.postings = vec![];
            return;
        }
        let pre_last_doc = if n == 0 {
            0
        } else {
            self.headers[n - 1].last_doc
        };
        self.postings = decode_block(
            &self.bytes[self.headers[n].offset..self.headers[n].offset + self.headers[n].length],
            BLOCK_SIZE.min(self.df - BLOCK_SIZE * n),
            pre_last_doc,
        );
        self.block = n;
        self.i = 0;
        self.blocks_decoded += 1;
    }

    /// Doc position of the current posting, or EXHAUSTED.
    pub fn doc(&self) -> u32 {
        if self.i >= self.postings.len() {
            return EXHAUSTED;
        }
        self.postings[self.i].0
    }

    /// tf of the current posting (0 when exhausted).
    pub fn tf(&self) -> u32 {
        if self.i >= self.postings.len() {
            return 0;
        }
        self.postings[self.i].1
    }

    /// The term's upper bound.
    pub fn ub(&self) -> f64 {
        self.ub
    }

    /// Move to the next posting, loading the next block when this one runs out.
    pub fn next(&mut self) {
        if self.i + 1 >= self.postings.len() {
            self.load_block(self.block + 1);
            return;
        }
        self.i += 1;
    }

    /// Move to the first posting with doc >= target. Never moves backwards.
    /// Skip whole blocks with last_doc < target WITHOUT decoding them; decode only the block that
    /// can contain target.
    pub fn advance(&mut self, target: u32) {
        if target <= self.doc() {
            return;
        }
        let mut block_iter = self.block;
        while block_iter < self.headers.len() && target > self.headers[block_iter].last_doc {
            block_iter += 1;
        }
        if block_iter > self.headers.len() {
            self.postings = vec![];
            return;
        }
        if self.block != block_iter {
            self.load_block(block_iter);
        }
        for (index, (doc_pos, _)) in self.postings.iter().enumerate() {
            if doc_pos >= &target {
                self.i = index;
                return;
            }
        }
        self.postings = vec![];
    }

    /// (block_max, last_doc) of the block that would contain target, looking from the current
    /// block onward, WITHOUT moving or decoding. (0.0, EXHAUSTED) past the end.
    /// Hint: Lesson 6's block_max_at, on the headers from the current block on.
    pub fn block_max_at(&self, target: u32) -> (f64, u32) {
        let mut block_iter = self.block;
        while block_iter < self.headers.len() && target > self.headers[block_iter].last_doc {
            block_iter += 1;
        }
        if block_iter >= self.headers.len() {
            return (0.0, EXHAUSTED);
        }
        (
            self.headers[block_iter].block_max,
            self.headers[block_iter].last_doc,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::varint::encode_block;

    /// Write a postings list the way engine_py's write_segment does: blocks of BLOCK_SIZE, each
    /// encoded from the previous block's last doc. Returns (bytes, headers). block_max is a fake
    /// but recognisable value: the block's index + 0.5.
    fn build(postings: &[(u32, u32)]) -> (Vec<u8>, Vec<Header>) {
        let mut bytes = Vec::new();
        let mut headers = Vec::new();
        let mut prev = 0;
        for (n, block) in postings.chunks(BLOCK_SIZE).enumerate() {
            let encoded = encode_block(block, prev);
            let last_doc = block[block.len() - 1].0;
            headers.push(Header {
                last_doc,
                offset: bytes.len(),
                length: encoded.len(),
                block_max: n as f64 + 0.5,
            });
            bytes.extend_from_slice(&encoded);
            prev = last_doc;
        }
        (bytes, headers)
    }

    /// "common": every doc 0..300 (3 blocks: last docs 127, 255, 299), docs < 20 have tf 2.
    fn common() -> Vec<(u32, u32)> {
        (0..300).map(|d| (d, if d < 20 { 2 } else { 1 })).collect()
    }

    fn walk(cursor: &mut BlockCursor) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        while cursor.doc() != EXHAUSTED {
            out.push((cursor.doc(), cursor.tf()));
            cursor.next();
        }
        out
    }

    #[test]
    fn starts_on_first_posting_and_decodes_one_block() {
        let (bytes, headers) = build(&common());
        let cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        assert_eq!((cursor.doc(), cursor.tf()), (0, 2));
        assert_eq!(cursor.blocks_decoded, 1);
    }

    #[test]
    fn next_walks_every_posting_across_blocks() {
        let (bytes, headers) = build(&common());
        let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        assert_eq!(walk(&mut cursor), common());
    }

    #[test]
    fn unseen_term_is_exhausted() {
        let cursor = BlockCursor::new(&[], &[], 0, 0.0);
        assert_eq!(cursor.doc(), EXHAUSTED);
        assert_eq!(cursor.blocks_decoded, 0);
    }

    #[test]
    fn advance_targets() {
        let (bytes, headers) = build(&common());
        for (target, expected) in [
            (0, 0),
            (50, 50),
            (127, 127),
            (128, 128),
            (255, 255),
            (299, 299),
            (300, EXHAUSTED),
        ] {
            let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
            cursor.advance(target);
            assert_eq!(cursor.doc(), expected, "advance({target})");
        }
    }

    #[test]
    fn advance_skips_blocks_without_decoding() {
        let (bytes, headers) = build(&common());
        let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        cursor.advance(299); // from block 0 straight into block 2: block 1 is never decoded
        assert_eq!(cursor.doc(), 299);
        assert_eq!(cursor.blocks_decoded, 2);

        let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        cursor.advance(300); // past the end: the headers alone say so
        assert_eq!(cursor.blocks_decoded, 1);

        let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        cursor.advance(100); // inside block 0: nothing new to decode
        assert_eq!(cursor.blocks_decoded, 1);
    }

    #[test]
    fn advance_never_moves_backwards_and_mixes_with_next() {
        let (bytes, headers) = build(&common());
        let mut cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        cursor.advance(200);
        cursor.advance(50);
        assert_eq!(cursor.doc(), 200);
        cursor.next();
        assert_eq!(cursor.doc(), 201);
        let rest: Vec<(u32, u32)> = common().into_iter().filter(|&(d, _)| d >= 201).collect();
        assert_eq!(walk(&mut cursor), rest);
    }

    #[test]
    fn advance_matches_brute_force_on_a_sparse_list() {
        // every 3rd doc up to 3000: 1000 postings in 8 blocks (the last one partly full)
        let postings: Vec<(u32, u32)> = (0..1000).map(|k| (k * 3, k % 4 + 1)).collect();
        let (bytes, headers) = build(&postings);
        assert_eq!(headers.len(), 8);
        let mut cursor = BlockCursor::new(&bytes, &headers, postings.len(), 1.0);
        for target in (0..3100).step_by(37) {
            cursor.advance(target);
            let expected = postings
                .iter()
                .map(|&(d, _)| d)
                .find(|&d| d >= target)
                .unwrap_or(EXHAUSTED);
            assert_eq!(cursor.doc(), expected, "advance({target})");
        }
    }

    #[test]
    fn block_max_at_looks_ahead_without_moving() {
        let (bytes, headers) = build(&common());
        let cursor = BlockCursor::new(&bytes, &headers, 300, 1.0);
        assert_eq!(cursor.block_max_at(10), (0.5, 127));
        assert_eq!(cursor.block_max_at(200), (1.5, 255));
        assert_eq!(cursor.block_max_at(299), (2.5, 299));
        assert_eq!(cursor.block_max_at(300), (0.0, EXHAUSTED));
        assert_eq!(cursor.doc(), 0); // did not move
        assert_eq!(cursor.blocks_decoded, 1); // did not decode
    }

    #[test]
    fn real_scifact_cancer() {
        // "cancer" in the SciFact segment: df 816 in 7 blocks (headers copied from blocks.json)
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../indexes/scifact/segment_0/postings.bin");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        }; // skip if the index isn't built
        let rows = [
            (774, 169755, 256, 4.186360279218025),
            (1456, 170011, 256, 4.023208163651098),
            (2259, 170267, 256, 4.119549013038132),
            (3063, 170523, 256, 4.08492414711304),
            (3866, 170779, 256, 4.201735175904021),
            (4793, 171035, 256, 4.152593438497353),
            (5179, 171291, 96, 4.387287274784444),
        ];
        let headers: Vec<Header> = rows
            .iter()
            .map(|&(last_doc, offset, length, block_max)| Header {
                last_doc,
                offset,
                length,
                block_max,
            })
            .collect();

        let mut cursor = BlockCursor::new(&bytes, &headers, 816, 4.387287274784444);
        let all = walk(&mut cursor);
        assert_eq!(all.len(), 816);
        assert!(
            all.windows(2).all(|w| w[0].0 < w[1].0),
            "docs must be strictly increasing"
        );
        assert_eq!(all[all.len() - 1].0, 5179);

        let mut cursor = BlockCursor::new(&bytes, &headers, 816, 4.387287274784444);
        cursor.advance(5179); // the last doc: skips blocks 1-5
        assert_eq!(cursor.doc(), 5179);
        assert_eq!(cursor.blocks_decoded, 2);
    }
}
