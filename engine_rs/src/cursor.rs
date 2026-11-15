//! Lesson 5: an in-memory postings cursor (structs and impl).
//!
//! The same walking interface as engine_py's PostingsCursor, but over a postings list it owns,
//! with no blocks or files yet. Lesson 8 turns it into the real cursor that borrows a Segment and
//! decodes blocks lazily; the methods (and these tests) stay the same.
//!
//! A new cursor sits on its first posting. Past the last posting, doc() is EXHAUSTED.

/// doc() of a cursor past its last posting: bigger than any real doc position, so an exhausted
/// cursor always sorts last (the u32 version of Python's float("inf")).
pub const EXHAUSTED: u32 = u32::MAX;

/// Walks a postings list [(doc, tf), ...] sorted by doc.
pub struct Cursor {
    // your fields: what does the cursor need to remember?
    postings: Vec<(u32, u32)>,
    i: usize,
}

impl Cursor {
    /// A cursor positioned on the first posting (exhausted at once if `postings` is empty).
    pub fn new(postings: Vec<(u32, u32)>) -> Cursor {
        Cursor { postings, i: 0 }
    }

    /// Doc position of the current posting, or EXHAUSTED past the end.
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

    /// Move to the next posting. Does nothing once exhausted.
    pub fn next(&mut self) {
        if self.i >= self.postings.len() {
            return;
        }
        self.i += 1;
    }

    /// Move to the first posting with doc >= target. Never moves backwards.
    pub fn advance(&mut self, target: u32) {
        if self.i >= self.postings.len() || target < self.postings[self.i].0 {
            return;
        }
        while self.i < self.postings.len() && self.postings[self.i].0 < target {
            self.next();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // "rare": every 3rd doc from 0 to 297 (100 postings), tf 1 or 2
    fn rare() -> Vec<(u32, u32)> {
        (0..100).map(|k| (k * 3, k % 2 + 1)).collect()
    }

    /// Everything a cursor yields with next() until it is exhausted.
    fn walk(cursor: &mut Cursor) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        while cursor.doc() != EXHAUSTED {
            out.push((cursor.doc(), cursor.tf()));
            cursor.next();
        }
        out
    }

    #[test]
    fn starts_on_first_posting() {
        let cursor = Cursor::new(vec![(4, 2), (9, 1)]);
        assert_eq!((cursor.doc(), cursor.tf()), (4, 2));
    }

    #[test]
    fn next_walks_every_posting() {
        let mut cursor = Cursor::new(rare());
        assert_eq!(walk(&mut cursor), rare());
    }

    #[test]
    fn empty_cursor_is_exhausted() {
        let mut cursor = Cursor::new(vec![]);
        assert_eq!(cursor.doc(), EXHAUSTED);
        assert_eq!(cursor.tf(), 0);
        cursor.next();
        cursor.advance(5);
        assert_eq!(cursor.doc(), EXHAUSTED);
    }

    #[test]
    fn stays_exhausted() {
        let mut cursor = Cursor::new(vec![(1, 1)]);
        cursor.next();
        cursor.next();
        cursor.advance(0);
        assert_eq!(cursor.doc(), EXHAUSTED);
    }

    #[test]
    fn advance_targets() {
        // (target, where advance(target) must land)
        for (target, expected) in [
            (0, 0),
            (4, 6),
            (6, 6),
            (150, 150),
            (297, 297),
            (298, EXHAUSTED),
        ] {
            let mut cursor = Cursor::new(rare());
            cursor.advance(target);
            assert_eq!(cursor.doc(), expected, "advance({target})");
        }
    }

    #[test]
    fn advance_never_moves_backwards() {
        let mut cursor = Cursor::new(rare());
        cursor.advance(200);
        cursor.advance(50);
        assert_eq!(cursor.doc(), 201);
    }

    #[test]
    fn mixing_next_and_advance() {
        let mut cursor = Cursor::new(rare());
        cursor.next(); // 3
        cursor.advance(100); // 102
        cursor.next(); // 105
        assert_eq!(cursor.doc(), 105);
        let rest: Vec<(u32, u32)> = rare().into_iter().filter(|&(d, _)| d >= 105).collect();
        assert_eq!(walk(&mut cursor), rest);
    }

    #[test]
    fn advance_matches_brute_force() {
        let postings = rare();
        let mut cursor = Cursor::new(postings.clone());
        // increasing targets, some on postings and some between them
        for target in (0..310).step_by(7) {
            cursor.advance(target);
            let expected = postings
                .iter()
                .map(|&(d, _)| d)
                .find(|&d| d >= target)
                .unwrap_or(EXHAUSTED);
            assert_eq!(cursor.doc(), expected, "advance({target})");
        }
    }
}
