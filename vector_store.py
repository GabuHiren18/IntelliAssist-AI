"""
vector_store.py
A minimal FAISS-backed vector store that keeps chunk metadata alongside the
index so retrieved results can be traced back to their source file and page
(needed for the "Source Citation Display" feature).
"""
from __future__ import annotations

import os
import pickle
from dataclasses import asdict
from typing import List, Tuple

import faiss
import numpy as np

from src.text_processor import Chunk
from src.embeddings import EmbeddingEngine
from config import VECTOR_STORE_DIR, TOP_K_RESULTS

INDEX_PATH = os.path.join(VECTOR_STORE_DIR, "index.faiss")
META_PATH = os.path.join(VECTOR_STORE_DIR, "chunks.pkl")


class VectorStore:
    def __init__(self, embedding_engine: EmbeddingEngine):
        self.embedding_engine = embedding_engine
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: List[Chunk] = []

    # ---- building -----------------------------------------------------
    def build(self, chunks: List[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index — the document(s) may be empty or unreadable.")
        texts = [c.text for c in chunks]
        vectors = self.embedding_engine.embed_texts(texts)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized vectors
        self.index.add(vectors)
        self.chunks = chunks

    def add(self, chunks: List[Chunk]) -> None:
        """Add more chunks to an already-built index (multi-document upload)."""
        if self.index is None:
            self.build(chunks)
            return
        texts = [c.text for c in chunks]
        vectors = self.embedding_engine.embed_texts(texts)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    # ---- searching ------------------------------------------------------
    def search(self, query: str, k: int = TOP_K_RESULTS) -> List[Tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        query_vec = self.embedding_engine.embed_query(query).reshape(1, -1)
        k = min(k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # ---- persistence ------------------------------------------------------
    def save(self) -> None:
        if self.index is None:
            return
        os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump([asdict(c) for c in self.chunks], f)

    def load(self) -> bool:
        if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
            return False
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "rb") as f:
            raw = pickle.load(f)
        self.chunks = [Chunk(**r) for r in raw]
        return True

    def is_empty(self) -> bool:
        return self.index is None or len(self.chunks) == 0
