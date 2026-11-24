"""Incremental int8-compressed dense + pure-Python BM25 hybrid index."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .embedder import dequantize_int8, l2_normalize, quantize_int8
from .ingest import chunk_document
from .schemas import ChunkType, DocumentInput, TextChunk

if TYPE_CHECKING:
    from .embedder import OllamaEmbedder

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)*", re.IGNORECASE)


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize text while preserving financial pairs/tickers like EUR/USD or US10Y."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


@dataclass
class SearchResult:
    """Single hybrid retrieval hit."""

    chunk_id: str
    doc_id: str
    chunk_type: ChunkType
    chunk_index: int
    text: str
    score: float
    dense_score: float
    bm25_score: float


class BM25Scorer:
    """Minimal, dependency-free Okapi BM25 scorer."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    def fit(self, corpus_tokens: list[list[str]]) -> None:
        self.doc_freqs = [Counter(tokens) for tokens in corpus_tokens]
        self.doc_lens = [len(tokens) for tokens in corpus_tokens]
        n_docs = len(corpus_tokens)
        if n_docs == 0:
            self.avgdl = 0.0
            self.idf = {}
            return

        self.avgdl = sum(self.doc_lens) / n_docs if n_docs else 0.0
        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            df.update(counts.keys())

        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self.doc_freqs)
        if n_docs == 0 or not query_tokens:
            return np.zeros(n_docs, dtype=np.float32)

        scores = np.zeros(n_docs, dtype=np.float32)
        avgdl = self.avgdl or 1.0
        for idx, (tf_map, dl) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            total = 0.0
            for term in query_tokens:
                idf = self.idf.get(term)
                if idf is None:
                    continue
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                total += idf * (tf * (self.k1 + 1.0)) / denom
            scores[idx] = total
        return scores


def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo <= 1e-9:
        return np.zeros_like(arr, dtype=np.float32) if hi <= 0 else np.ones_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


class HybridIndex:
    """In-memory and int8-persisted dense + BM25 hybrid vector index."""

    def __init__(self) -> None:
        self.chunks: list[TextChunk] = []
        self.vectors: np.ndarray | None = None
        self.indexed_doc_ids: set[str] = set()
        self._bm25 = BM25Scorer()
        self._tokens: list[list[str]] = []

    def add_chunks(self, chunks: list[TextChunk], vectors: np.ndarray) -> None:
        """Add embedded chunks and rebuild the lightweight BM25 table."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have equal length")
        if not chunks:
            return

        norm_vecs = l2_normalize(vectors)
        self.chunks.extend(chunks)
        self.indexed_doc_ids.update(c.doc_id for c in chunks)
        self._tokens.extend(tokenize_lexical(c.text) for c in chunks)
        if self.vectors is None:
            self.vectors = norm_vecs
        else:
            self.vectors = np.vstack([self.vectors, norm_vecs])
        self._bm25.fit(self._tokens)

    def add_documents_incremental(
        self,
        docs: list[DocumentInput],
        embedder: "OllamaEmbedder",
        chunk_words: int = 350,
        overlap_words: int = 50,
        max_body_chunks: int = 12,
    ) -> dict[str, float | int]:
        """Chunk and embed only documents not yet present in `indexed_doc_ids`."""
        new_docs = [d for d in docs if d.id not in self.indexed_doc_ids]
        skipped_docs = len(docs) - len(new_docs)
        if not new_docs:
            return {
                "added_docs": 0,
                "skipped_docs": skipped_docs,
                "added_chunks": 0,
                "embed_ms": 0.0,
            }

        new_chunks: list[TextChunk] = []
        for doc in new_docs:
            new_chunks.extend(
                chunk_document(
                    doc,
                    chunk_words=chunk_words,
                    overlap_words=overlap_words,
                    max_body_chunks=max_body_chunks,
                )
            )

        t0 = time.perf_counter()
        vecs = embedder.embed([c.text for c in new_chunks])
        embed_ms = (time.perf_counter() - t0) * 1000.0
        self.add_chunks(new_chunks, vecs)
        return {
            "added_docs": len(new_docs),
            "skipped_docs": skipped_docs,
            "added_chunks": len(new_chunks),
            "embed_ms": round(embed_ms, 2),
        }

    def search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        alpha: float = 0.7,
        chunk_type: ChunkType | None = None,
    ) -> list[SearchResult]:
        """Search index with weighted fusion: `alpha * dense + (1 - alpha) * bm25`."""
        if not self.chunks or self.vectors is None:
            return []

        q_vec = l2_normalize(query_vec)[0]
        dense_raw = (self.vectors @ q_vec).astype(np.float32)
        bm25_raw = self._bm25.score_all(tokenize_lexical(query))

        if chunk_type is not None:
            mask = np.array([c.chunk_type == chunk_type for c in self.chunks], dtype=bool)
        else:
            mask = np.ones(len(self.chunks), dtype=bool)

        if not np.any(mask):
            return []

        valid_indices = np.where(mask)[0]
        dense_sub = _minmax_normalize(dense_raw[valid_indices])
        bm25_sub = _minmax_normalize(bm25_raw[valid_indices])

        if alpha >= 1.0:
            fused = dense_raw[valid_indices]
        elif alpha <= 0.0:
            fused = bm25_raw[valid_indices]
        else:
            fused = alpha * dense_sub + (1.0 - alpha) * bm25_sub

        order = np.argsort(fused)[::-1][:top_k]
        results: list[SearchResult] = []
        for pos in order:
            idx = int(valid_indices[int(pos)])
            c = self.chunks[idx]
            results.append(
                SearchResult(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    chunk_type=c.chunk_type,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    score=float(fused[int(pos)]),
                    dense_score=float(dense_raw[idx]),
                    bm25_score=float(bm25_raw[idx]),
                )
            )
        return results

    def save(self, directory: str | Path) -> dict[str, int]:
        """Persist vectors compressed in int8 (`vectors_int8.npz`) + JSON metadata."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        vec_path = out_dir / "vectors_int8.npz"
        meta_path = out_dir / "meta.json"

        if self.vectors is not None and len(self.vectors) > 0:
            q, scales = quantize_int8(self.vectors)
        else:
            q = np.zeros((0, 0), dtype=np.int8)
            scales = np.zeros((0,), dtype=np.float16)

        np.savez_compressed(vec_path, q=q, scales=scales)
        meta_path.write_text(
            json.dumps([c.model_dump() for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "vectors_bytes": vec_path.stat().st_size,
            "meta_bytes": meta_path.stat().st_size,
            "chunk_count": len(self.chunks),
            "doc_count": len(self.indexed_doc_ids),
        }

    @classmethod
    def load(cls, directory: str | Path) -> "HybridIndex":
        """Load index from `vectors_int8.npz` (or legacy `vectors.npz`) + `meta.json`."""
        in_dir = Path(directory)
        raw_meta = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
        chunks = [TextChunk(**item) for item in raw_meta]

        int8_path = in_dir / "vectors_int8.npz"
        legacy_path = in_dir / "vectors.npz"
        vecs = np.zeros((0, 0), dtype=np.float32)

        if int8_path.exists():
            with np.load(int8_path) as npz:
                q = npz["q"]
                scales = npz["scales"]
                if q.size > 0:
                    vecs = dequantize_int8(q, scales)
        elif legacy_path.exists():
            with np.load(legacy_path) as npz:
                vecs = npz["vectors"].astype(np.float32)

        inst = cls()
        if chunks:
            inst.chunks = chunks
            inst.indexed_doc_ids = {c.doc_id for c in chunks}
            inst.vectors = l2_normalize(vecs)
            inst._tokens = [tokenize_lexical(c.text) for c in chunks]
            inst._bm25.fit(inst._tokens)
        return inst
