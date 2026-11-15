//! Lesson 6: block headers, with Option (maybe missing), Result (might fail) and match.
//!
//! A term's postings are cut into blocks of 128; each block has a header (one row of
//! blocks.json in the Python segment): [last_doc, offset, length, block_max].
//! Lesson 8's real cursor uses block_containing and block_max_at to skip blocks.

use crate::cursor::EXHAUSTED;
use crate::varint::decode_block;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// The segment format this code reads (must match engine_py/segment.py's FORMAT).
pub const FORMAT: u32 = 2;

/// One block's header: where its bytes are in postings.bin, and its bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub last_doc: u32,  // doc position of the block's last posting
    pub offset: usize,  // where the block's bytes start in postings.bin
    pub length: usize,  // how many bytes
    pub block_max: f64, // the most this term adds to any doc in the block
}

/// Index of the first block whose last_doc >= target (the block that would contain target),
/// or None if target is past the last block.
pub fn block_containing(headers: &[Header], target: u32) -> Option<usize> {
    for (index, header) in headers.iter().enumerate() {
        if target <= header.last_doc {
            return Some(index);
        }
    }
    None
}

/// (block_max, last_doc) of the block that would contain target, or (0.0, EXHAUSTED) past the end.
/// Use block_containing and a `match`.
pub fn block_max_at(headers: &[Header], target: u32) -> (f64, u32) {
    let block_index = block_containing(headers, target);
    match block_index {
        Some(index) => (headers[index].block_max, headers[index].last_doc),
        None => (0.0, EXHAUSTED),
    }
}

/// Ok(()) if `format` is the one this code reads, otherwise an Err with a helpful message
/// (like the ValueError in Python's SegmentReader).
pub fn check_format(format: u32) -> Result<(), String> {
    if format == 2 {
        return Ok(());
    }
    Err(format!(
        "segment format {format}, this code reads format {FORMAT}; rebuild the index"
    ))
}

/// Read postings.bin at `path` and decode one block: `count` postings, gaps from `start`.
/// Any file error (missing file, no permission) comes back as Err. Use `?`.
pub fn read_block(
    path: &Path,
    header: &Header,
    count: usize,
    start: u32,
) -> Result<Vec<(u32, u32)>, std::io::Error> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(header.offset as u64))?;
    let mut buffer = vec![0u8; header.length];
    file.read_exact(&mut buffer)?;
    let result = decode_block(&buffer, count, start);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn h(last_doc: u32, block_max: f64) -> Header {
        Header {
            last_doc,
            offset: 0,
            length: 0,
            block_max,
        }
    }

    // blocks ending at docs 127, 255 and 299, with different block maxes
    fn headers() -> Vec<Header> {
        vec![h(127, 1.5), h(255, 0.5), h(299, 2.0)]
    }

    // ---- part 1: Option ----

    #[test]
    fn block_containing_finds_the_block() {
        let hs = headers();
        assert_eq!(block_containing(&hs, 0), Some(0));
        assert_eq!(block_containing(&hs, 127), Some(0)); // a block's own last doc
        assert_eq!(block_containing(&hs, 128), Some(1));
        assert_eq!(block_containing(&hs, 299), Some(2));
    }

    #[test]
    fn block_containing_past_the_end_is_none() {
        assert_eq!(block_containing(&headers(), 300), None);
        assert_eq!(block_containing(&[], 0), None); // a term with no blocks
    }

    #[test]
    fn block_max_at_values() {
        let hs = headers();
        assert_eq!(block_max_at(&hs, 10), (1.5, 127));
        assert_eq!(block_max_at(&hs, 200), (0.5, 255));
        assert_eq!(block_max_at(&hs, 1000), (0.0, EXHAUSTED));
    }

    // ---- part 2: Result ----

    #[test]
    fn check_format_accepts_current() {
        assert_eq!(check_format(2), Ok(()));
    }

    #[test]
    fn check_format_rejects_others() {
        let err = check_format(1).unwrap_err(); // unwrap_err: "I expect an Err, give me its message"
        assert!(
            err.contains('1') && err.contains('2'),
            "message should name both formats: {err}"
        );
    }

    #[test]
    fn read_block_missing_file_is_err() {
        let header = Header {
            last_doc: 0,
            offset: 0,
            length: 1,
            block_max: 0.0,
        };
        assert!(read_block(Path::new("/no/such/postings.bin"), &header, 1, 0).is_err());
    }

    fn scifact_postings() -> Option<PathBuf> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../indexes/scifact/segment_0/postings.bin");
        if path.exists() { Some(path) } else { None }
    }

    #[test]
    fn read_block_aspirin_from_scifact() {
        let Some(path) = scifact_postings() else {
            return;
        }; // skip if the index isn't built
        // the real header of "aspirin" in blocks.json: [4916, 117287, 49, 12.35...]
        let header = Header {
            last_doc: 4916,
            offset: 117_287,
            length: 49,
            block_max: 12.350578931762554,
        };
        let postings = read_block(&path, &header, 18, 0).unwrap();
        assert_eq!(postings.len(), 18);
        assert_eq!(postings[0], (76, 1));
        assert_eq!(postings[17], (4916, 1));
    }

    #[test]
    fn read_block_second_cancer_block() {
        let Some(path) = scifact_postings() else {
            return;
        };
        // "cancer" block 1: gaps start from block 0's last_doc (774), and it ends at doc 1456
        let header = Header {
            last_doc: 1456,
            offset: 170_011,
            length: 256,
            block_max: 4.023208163651098,
        };
        let postings = read_block(&path, &header, 128, 774).unwrap();
        assert_eq!(postings.len(), 128);
        assert!(postings[0].0 > 774);
        assert_eq!(postings[127].0, header.last_doc);
    }
}
