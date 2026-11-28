"""BM25 scoring over the inverted index.

Uses InvertedIndex fields: doc_ids, docs_len, postings, N, avgdl, df(term).

Matches bm25s's defaults: k1=1.5, b=0.75, Lucene IDF:

    IDF(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
    L        = 1 - b + b * dl / avgdl
    TF-part  = tf * (k1 + 1) / (tf + k1 * L)
    score    = sum over query terms of IDF(t) * TF-part

A query term repeated n times counts n times. Four search modes, all returning the same top k
(ties: smaller doc position first):

    taat  term-at-a-time: walk each term's whole postings list into a {doc: score} accumulator
    daat  document-at-a-time: one cursor per term, score one doc at a time into a size-k heap
    wand  daat + WAND: skip docs whose term upper bounds (ub) can't beat theta, the heap's k-th score
    bmw   wand + Block-Max WAND: also skip runs of docs whose block maxes can't beat theta

    rust-daat / rust-wand / rust-bmw   the same loops in Rust (engine_rs, built with
                                       `maturin develop --release`), one Rust call per query

stats counts work across searches: postings_scored (tf parts computed) and blocks_decoded.

bm25s's "lucene" method drops the constant (k1 + 1), so these scores are exactly 2.5x its scores;
the ranking is identical.
"""
from collections import Counter
from engine_py.analyzer import Analyzer
from engine_py.index import InvertedIndex
import heapq
from pathlib import Path
from engine_py.segment import EXHAUSTED, SegmentReader, write_segment
from engine_py import scoring


DEFAULT_INDEX_DIR=Path(__file__).resolve().parent.parent / "indexes" / "default"

class MyBM25Retriever:
    PYTHON_MODES = ("taat", "daat", "wand", "bmw")
    RUST_MODES = ("rust-daat", "rust-wand", "rust-bmw")
    MODES = PYTHON_MODES + RUST_MODES

    def __init__(self, k1: float = 1.5, b: float = 0.75,indexes_dir:Path=DEFAULT_INDEX_DIR,mode:str="bmw") -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if mode in self.RUST_MODES:
            try:
                import engine_rs  # noqa: F401  (only needed for the rust-* modes)
            except ImportError as e:
                raise ImportError("rust-* modes need engine_rs: cd engine_rs && maturin develop --release") from e
        self.mode=mode
        self.rust_segment=None   # engine_rs.Segment, opened for the rust-* modes
        self.name=f"my-bm25-{mode}"
        self.stats={"postings_scored":0,"blocks_decoded":0}
        self.k1 = k1
        self.b = b
        self.analyzer = Analyzer()
        self.path=indexes_dir / "segment_0"
        self.segment_reader:SegmentReader | None = None

    def index(self, docs: dict[str, str]) -> None:
        if self.segment_reader is not None:
            self.segment_reader.close()
        self.rust_segment=None   # drop Rust's mmap too before the files are rewritten

        inverted_index=InvertedIndex(self.analyzer)
        inverted_index.build(docs=docs)
        write_segment(inverted_index,self.path)
        self.open_segment()

    def open_segment(self) -> None:
        """Open the segment already written at self.path (for the rust-* modes, in Rust too)."""
        self.segment_reader=SegmentReader(self.path)
        if self.mode in self.RUST_MODES:
            import engine_rs
            self.rust_segment=engine_rs.Segment(str(self.path))

    def idf(self, term: str) -> float:
        return scoring.idf(N=self.segment_reader.N,df=self.segment_reader.df(term))

    def L(self,doc_len):
        return (1-self.b+(self.b*doc_len/self.segment_reader.avgdl))

    def tf(self,doc_pos:int,tf:int) -> float:
        doc_length=self.segment_reader.docs_len[doc_pos]
        L=self.L(doc_length)
        return ((self.k1+1)*tf/(tf+self.k1*L))
  
    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.mode=="taat":
            return self.search_taat(query,k)
        if self.mode in self.RUST_MODES:
            return self.search_rust(query,k)
        use_wand=self.mode in ("wand","bmw")
        use_block_max=self.mode=="bmw"
        tokens=self.analyzer.analyze(query)
        min_heap=[]
        freq=Counter(tokens)
        if not len(tokens):
            return []
        cursors={}
        idf_dict={}
        for term in freq.keys():
            cursors[term]=self.segment_reader.cursor(term)
            idf_dict[term]=self.idf(term)
        # sorted_dict={}
        # for cursor in cursors.values():
        #     doc_pos=cursor.doc()
        #     sorted_dict.setdefault(doc_pos,[])
        #     sorted_dict[doc_pos].append(cursor)
        while True:
            sorted_dict={}
            for cursor in cursors.values():
                doc_pos=cursor.doc()
                sorted_dict.setdefault(doc_pos,[])
                sorted_dict[doc_pos].append(cursor)
            if use_wand and len(min_heap)==k:
                ub_sum=0
                theta=min_heap[0][0]
                found_pivot=False
                for doc_pos,doc_cursors in sorted(sorted_dict.items()):
                    for cursor in doc_cursors:
                        ub_sum+=cursor.ub*freq[cursor.get_term()]
                        if ub_sum>theta:
                            if not use_block_max:
                                for cursor in cursors.values():
                                    if cursor.doc()<doc_pos:
                                        cursor.advance(doc_pos)
                                found_pivot=True
                                break

                            block_max_at=[(*cursor.block_max_at(doc_pos),freq[cursor.get_term()]) for cursor in cursors.values() if cursor.doc()<=doc_pos]
                            total_block_max=sum(item[0]*item[2] for item in block_max_at)
                            min_last_doc=min(item[1] for item in block_max_at)
                            # the cap: the check above ignored cursors past the pivot, so its bound
                            # only holds until the nearest one; never jump past it
                            target=min_last_doc+1
                            uncounted_docs=[c.doc() for c in cursors.values() if c.doc()>doc_pos]
                            if uncounted_docs:
                                target=min(target,min(uncounted_docs))

                            for cursor in cursors.values():
                                if cursor.doc()<=doc_pos:
                                    if total_block_max>theta:
                                        cursor.advance(doc_pos)
                                    else:
                                        cursor.advance(target)
                            found_pivot=True
                            break
                    if found_pivot:break
                if not found_pivot:break
            sorted_dict={}
            for cursor in cursors.values():
                doc_pos=cursor.doc()
                sorted_dict.setdefault(doc_pos,[])
                sorted_dict[doc_pos].append(cursor)

            min_doc=min(sorted_dict)
            if min_doc==EXHAUSTED:
                break
            doc_score=0
            for cursor in sorted_dict.get(min_doc,[]):
                doc_pos=cursor.doc()
                tf=cursor.tf()
                idf=idf_dict[cursor.get_term()]
                tf_part=self.tf(doc_pos=doc_pos,tf=tf)
                doc_score+=(idf*tf_part)*freq[cursor.get_term()]
                self.stats["postings_scored"]+=1
                cursor.next()
            entry=(doc_score,-1*min_doc)
            if len(min_heap)<k:
                heapq.heappush(min_heap,entry)
            elif doc_score>min_heap[0][0]:
                heapq.heappushpop(min_heap,entry)
        self.stats["blocks_decoded"]+=sum(cursor.blocks_decoded for cursor in cursors.values())
        final_top_k=sorted(min_heap, key=lambda e: (-e[0], -e[1]))
        return [(self.segment_reader.doc_ids[-1*doc_pos],score) for score,doc_pos in final_top_k]

    def search_taat(self, query: str, k: int) -> list[tuple[str, float]]:
        """The Phase 2 term-at-a-time search: decode each term's whole postings list."""
        tokens=self.analyzer.analyze(query)
        results={}
        for token in tokens:
            idf=self.idf(token)
            term_data=self.segment_reader.terms_json.get(token)
            if term_data:
                self.stats["blocks_decoded"]+=term_data[3]   # postings() decodes every block
            for doc_pos,tf in self.segment_reader.postings(token):
                tf_part=self.tf(doc_pos=doc_pos,tf=tf)
                self.stats["postings_scored"]+=1
                results[doc_pos]=results.get(doc_pos,0)+idf*tf_part
        # same tie rule as the heap modes: higher score first, then smaller doc position
        top=sorted(results.items(),key=lambda item:(-item[1],item[0]))[:k]
        return [(self.segment_reader.doc_ids[doc_pos],score) for doc_pos,score in top]

    def search_rust(self, query: str, k: int) -> list[tuple[str, float]]:
        """rust-daat / rust-wand / rust-bmw: analyze here, then one Rust call does the whole search."""
        freq=Counter(self.analyzer.analyze(query))
        if not freq:
            return []
        results,postings_scored,blocks_decoded=self.rust_segment.search(list(freq.items()),k,self.mode.removeprefix("rust-"))
        self.stats["postings_scored"]+=postings_scored
        self.stats["blocks_decoded"]+=blocks_decoded
        return [(self.segment_reader.doc_ids[doc_pos],score) for doc_pos,score in results]
