"""Cross-language check: the Rust engine (engine_rs, built with maturin) must read a segment exactly
as the Python SegmentReader does.

Build first:  cd engine_rs && maturin develop --release
Skipped if engine_rs isn't built or the SciFact index isn't there.
"""
from pathlib import Path

import pytest

engine_rs = pytest.importorskip("engine_rs")

from engine_py.segment import SegmentReader  # noqa: E402

SEGMENT = Path(__file__).resolve().parent.parent / "indexes" / "scifact" / "segment_0"
needs_index = pytest.mark.skipif(not SEGMENT.exists(), reason="build the SciFact index first (run_eval)")


@pytest.fixture(scope="module")
def both():
    return engine_rs.Segment(str(SEGMENT)), SegmentReader(SEGMENT)


@needs_index
def test_metadata_matches(both):
    rust, py = both
    assert rust.n == py.N
    assert rust.avgdl == pytest.approx(py.avgdl)
    assert rust.doc_ids == py.doc_ids


@needs_index
def test_known_terms(both):
    rust, py = both
    assert rust.df("cancer") == py.df("cancer") == 816
    assert rust.postings("aspirin") == py.postings("aspirin")
    assert rust.postings("zzzqqq") == [] and rust.df("zzzqqq") == 0


@needs_index
def test_every_50th_term_matches_python(both):
    rust, py = both
    terms = sorted(py.terms_json)
    for term in terms[::50]:
        assert rust.df(term) == py.df(term), term
        assert rust.postings(term) == py.postings(term), term


def test_missing_folder_raises_oserror():
    with pytest.raises(OSError):
        engine_rs.Segment("/no/such/segment")
