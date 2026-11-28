//! Lesson 10: the Python side of engine_rs (PyO3). Only compiled with the `python` feature,
//! which maturin turns on; plain `cargo test` skips this file.
//!
//! Build and install into the project's venv (from engine_rs/, with the venv active):
//!     maturin develop --release
//! Then in Python:
//!     import engine_rs
//!     seg = engine_rs.Segment("indexes/scifact/segment_0")
//!     seg.df("cancer"), seg.postings("aspirin")
//!
//! Rule: one Rust call does a whole piece of work (a term's postings now, a whole query later),
//! never one call per posting, because each Python -> Rust call has a fixed cost.

use std::path::Path;

use pyo3::exceptions::PyIOError;
use pyo3::prelude::*;

use crate::cursor::EXHAUSTED;
use crate::segment::Segment;

/// A segment, as a Python class: `engine_rs.Segment(path)`.
/// #[pyclass] = "PyO3, make this struct usable as a Python object".
/// (A pyclass can't hold borrows, so it OWNS the Segment; cursors are created inside methods.)
#[pyclass(name = "Segment")]
struct PySegment {
    inner: Segment,
}

#[pymethods] // these methods become Python methods
impl PySegment {
    /// Python: Segment(path). Opening errors (missing folder, wrong format) become OSError.
    #[new] // this is the Python constructor (__init__)
    fn new(path: &str) -> PyResult<PySegment> {
        let inner = Segment::open(Path::new(path)).map_err(PyIOError::new_err)?;
        Ok(PySegment { inner })
    }

    /// Python: seg.n  (a read-only attribute, thanks to #[getter])
    #[getter]
    fn n(&self) -> u32 {
        self.inner.n
    }

    /// Python: seg.avgdl
    #[getter]
    fn avgdl(&self) -> f64 {
        self.inner.avgdl
    }

    /// Python: seg.doc_ids  -> list[str]
    #[getter]
    fn doc_ids(&self) -> Vec<String> {
        self.inner.doc_ids.clone()
    }

    /// Python: seg.df(term) -> int
    fn df(&self, term: &str) -> u32 {
        self.inner.df(term)
    }

    /// Python: seg.postings(term) -> list[tuple[int, int]], every (doc, tf) of the term, walked
    /// with a cursor. [] for an unseen term.
    fn postings(&self, term: &str) -> Vec<(u32, u32)> {
        let mut cursor = self.inner.cursor(term);
        let mut postings: Vec<(u32, u32)> = Vec::new();
        while cursor.doc() != EXHAUSTED {
            postings.push((cursor.doc(), cursor.tf()));
            cursor.next();
        }
        postings
    }
}

/// The Python module itself: `import engine_rs`. The function name must match the crate name.
#[pymodule]
fn engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySegment>()?;
    Ok(())
}
