//! Lesson 9: open a real segment folder written by engine_py/segment.py.
//!
//! ```text
//! meta.json     {"format": 2, "N", "avgdl", "num_terms", "block_size", "k1", "b"}
//! docs.json     {"doc_ids": [...], "docs_len": [...]}
//! terms.json    {term: [df, ub, first_header, num_headers]}
//! blocks.json   [[last_doc, offset, length, block_max], ...]
//! postings.bin  mmapped, never read into memory up front
//! ```
//!
//! Segment owns everything; segment.cursor(term) hands out a BlockCursor that BORROWS it
//! (Lesson 8), so no cursor can outlive the segment.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::block_cursor::BlockCursor;
use crate::blocks::{Header, check_format};

// ---- given: the shapes of the JSON files (serde fills these in from the text) ----

/// meta.json. #[derive(Deserialize)] = "serde, write the JSON-reading code for me".
/// Fields not listed here (num_terms, block_size) are simply ignored.
#[derive(Deserialize)]
struct Meta {
    format: u32,
    #[serde(rename = "N")] // the JSON key is "N"; Rust field names are lowercase
    n: u32,
    avgdl: f64,
    k1: f64,
    b: f64,
}

/// docs.json
#[derive(Deserialize)]
struct Docs {
    doc_ids: Vec<String>,
    docs_len: Vec<u32>,
}

// terms.json is a JSON object {term: [df, ub, first_header, num_headers]}: serde reads it straight
// into  HashMap<String, (u32, f64, usize, usize)>  (a JSON array becomes a tuple).
// blocks.json is a JSON array of 4-element arrays: serde reads it into
// Vec<(u32, usize, usize, f64)>  (last_doc, offset, length, block_max).

/// Read a JSON file into any type serde knows how to fill (T: DeserializeOwned is a trait bound,
/// Lesson 7a: "T can be any type that has the skill of being read from JSON").
/// Every error (missing file, bad JSON) becomes Err(message naming the file).
fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

// ---- your part ----

/// One term's entry from terms.json.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermInfo {
    pub df: u32,
    pub ub: f64,
    pub first_header: usize,
    pub num_headers: usize,
}

/// An open segment: owns the metadata, the term dictionary, all block headers and the mmap of
/// postings.bin.
pub struct Segment {
    pub n: u32,
    pub avgdl: f64,
    pub k1: f64,
    pub b: f64,
    pub doc_ids: Vec<String>,
    pub docs_len: Vec<u32>,
    terms: HashMap<String, TermInfo>,
    headers: Vec<Header>,
    mmap: Mmap,
}

impl Segment {
    /// Open the segment folder at `path`. Order: meta.json first, and check its format (stop at
    /// once on the wrong one); then docs, terms and blocks; then mmap postings.bin.
    pub fn open(path: &Path) -> Result<Segment, String> {
        let meta: Meta = read_json(&path.join("meta.json"))?;
        check_format(meta.format)?;
        let docs: Docs = read_json(&path.join("docs.json"))?;
        let terms: HashMap<String, (u32, f64, usize, usize)> = read_json(&path.join("terms.json"))?;
        let mut converted_terms: HashMap<String, TermInfo> = HashMap::with_capacity(terms.len());
        for (term, (df, ub, first_header, num_headers)) in terms {
            converted_terms.insert(
                term,
                TermInfo {
                    df,
                    ub,
                    first_header,
                    num_headers,
                },
            );
        }
        let blocks: Vec<(u32, usize, usize, f64)> = read_json(&path.join("blocks.json"))?;
        let mut converted_blocks: Vec<Header> = Vec::with_capacity(blocks.len());
        for (last_doc, offset, length, block_max) in blocks {
            converted_blocks.push(Header {
                last_doc,
                offset,
                length,
                block_max,
            });
        }
        let file = File::open(path.join("postings.bin")).map_err(|e| e.to_string())?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
        Ok(Segment {
            n: meta.n,
            avgdl: meta.avgdl,
            k1: meta.k1,
            b: meta.b,
            doc_ids: docs.doc_ids,
            docs_len: docs.docs_len,
            terms: converted_terms,
            headers: converted_blocks,
            mmap,
        })
    }

    /// Number of docs containing `term` (0 if unseen).
    pub fn df(&self, term: &str) -> u32 {
        if !self.terms.contains_key(term) {
            return 0;
        }
        self.terms[term].df
    }

    /// The term's entry, or None if unseen.
    pub fn term_info(&self, term: &str) -> Option<TermInfo> {
        if self.terms.contains_key(term) {
            return Some(self.terms[term]);
        }
        None
    }

    /// A cursor over `term`'s postings, borrowing this segment. An unseen term gets an
    /// exhausted cursor (no headers, df 0, ub 0).
    pub fn cursor(&self, term: &str) -> BlockCursor<'_> {
        match self.terms.get(term) {
            None => BlockCursor::new(&self.mmap, &[], 0, 0.0),
            Some(info) => BlockCursor::new(
                &self.mmap,
                &self.headers[info.first_header..info.first_header + info.num_headers],
                info.df as usize,
                info.ub,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor::EXHAUSTED;
    use std::path::PathBuf;

    fn scifact() -> Option<Segment> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../indexes/scifact/segment_0");
        if !path.exists() {
            return None; // skip if the index isn't built
        }
        Some(Segment::open(&path).expect("SciFact segment should open"))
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
    fn opens_scifact_metadata() {
        let Some(seg) = scifact() else { return };
        assert_eq!(seg.n, 5183);
        assert!((seg.avgdl - 156.68030098398611).abs() < 1e-9);
        assert_eq!((seg.k1, seg.b), (1.5, 0.75));
        assert_eq!(seg.doc_ids.len(), 5183);
        assert_eq!(seg.docs_len.len(), 5183);
        assert_eq!(seg.doc_ids[0], "4983");
    }

    #[test]
    fn term_lookup() {
        let Some(seg) = scifact() else { return };
        assert_eq!(seg.df("cancer"), 816);
        assert_eq!(seg.df("aspirin"), 18);
        assert_eq!(seg.df("zzzqqq"), 0);
        let info = seg.term_info("cancer").unwrap();
        assert_eq!((info.first_header, info.num_headers), (5414, 7));
        assert!((info.ub - 4.387287274784444).abs() < 1e-12);
        assert_eq!(seg.term_info("zzzqqq"), None);
    }

    #[test]
    fn cursor_reads_aspirin_exactly() {
        let Some(seg) = scifact() else { return };
        let expected = vec![
            (76, 1),
            (105, 1),
            (694, 3),
            (1182, 4),
            (1378, 12),
            (1671, 1),
            (2012, 1),
            (2529, 15),
            (2778, 1),
            (3262, 1),
            (3646, 9),
            (4128, 1),
            (4151, 1),
            (4323, 1),
            (4705, 9),
            (4709, 1),
            (4885, 10),
            (4916, 1),
        ];
        assert_eq!(walk(&mut seg.cursor("aspirin")), expected);
    }

    #[test]
    fn cursor_walks_and_skips_cancer() {
        let Some(seg) = scifact() else { return };
        assert_eq!(walk(&mut seg.cursor("cancer")).len(), 816);
        let mut cursor = seg.cursor("cancer");
        cursor.advance(5179);
        assert_eq!(cursor.doc(), 5179);
        assert_eq!(cursor.blocks_decoded, 2);
        assert!((cursor.ub() - 4.387287274784444).abs() < 1e-12);
    }

    #[test]
    fn unseen_term_cursor_is_exhausted() {
        let Some(seg) = scifact() else { return };
        let cursor = seg.cursor("zzzqqq");
        assert_eq!(cursor.doc(), EXHAUSTED);
        assert_eq!(cursor.ub(), 0.0);
    }

    #[test]
    fn every_cursor_matches_df() {
        // every term: walking its cursor yields exactly df postings, in increasing doc order
        let Some(seg) = scifact() else { return };
        let mut terms: Vec<&String> = seg.terms.keys().collect();
        terms.sort();
        for term in terms.into_iter().step_by(97) {
            let postings = walk(&mut seg.cursor(term));
            assert_eq!(postings.len() as u32, seg.df(term), "{term}");
            assert!(postings.windows(2).all(|w| w[0].0 < w[1].0), "{term}");
        }
    }

    #[test]
    fn missing_folder_is_err() {
        assert!(Segment::open(Path::new("/no/such/segment")).is_err());
    }

    #[test]
    fn wrong_format_is_err_with_message() {
        // a fake segment folder whose meta.json says format 1
        let dir = std::env::temp_dir().join(format!("engine_rs_fmt_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("meta.json"),
            r#"{"format": 1, "N": 1, "avgdl": 1.0, "k1": 1.5, "b": 0.75}"#,
        )
        .unwrap();
        let err = Segment::open(&dir)
            .err()
            .expect("format 1 must be rejected");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(err.contains("format 1"), "{err}");
    }
}
