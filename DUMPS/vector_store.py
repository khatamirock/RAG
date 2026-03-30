"""
core/vector_store.py — ChromaDB vector database wrapper

Responsibility: Store and search embeddings (vectors).

WHAT IS A VECTOR DATABASE?
  A regular database searches by exact match: "WHERE name = 'Alice'".
  A vector database searches by *similarity*: "find vectors closest to this one".
  ChromaDB does this locally — no signup, no server, just a folder on disk.

ChromaDB concepts:
  Collection → like a SQL table (we use one collection for all docs)
  Document   → the raw text of a chunk
  Embedding  → the vector for that chunk
  Metadata   → extra info: {"source": "report.pdf", "chunk_index": 3}
  ID         → unique string key per chunk
"""

import chromadb

from config import CHROMA_DB_PATH, COLLECTION_NAME, SIMILARITY_THRESHOLD
from core.chunker import Chunk


class VectorStore:
    """Thin wrapper around a ChromaDB persistent collection."""

    def __init__(self):
        # PersistentClient saves to disk → data survives restarts
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

        # get_or_create_collection: reuse existing collection on restart
        # cosine similarity: measures angle between vectors (good for text)
        self.collection = self.client.get_or_create_collection(
            name     = COLLECTION_NAME,
            metadata = {"hnsw:space": "cosine"},
        )

    # ── Write ──────────────────────────────────────────────────

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """
        Store chunks + their embeddings.
        Skips chunks whose ID already exists (safe to re-run).

        Returns the number of *new* chunks stored.
        """
        # Find which IDs are new
        all_ids      = [c.id for c in chunks]
        existing     = set(self.collection.get(ids=all_ids)["ids"])
        new_chunks   = [c for c in chunks   if c.id not in existing]
        new_embeds   = [e for c, e in zip(chunks, embeddings) if c.id not in existing]

        if not new_chunks:
            return 0

        self.collection.upsert(
            ids        = [c.id for c in new_chunks],
            embeddings = new_embeds,
            documents  = [c.text for c in new_chunks],
            metadatas  = [
                {"source": c.source, "chunk_index": c.chunk_index, "char_start": c.char_start}
                for c in new_chunks
            ],
        )
        return len(new_chunks)

    # ── Read ───────────────────────────────────────────────────

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        """
        Find the `top_k` most similar chunks.

        Returns a list of dicts:
            {"text": ..., "source": ..., "chunk_index": ..., "score": 0.0–1.0}
        where score=1 means identical, score=0 means completely unrelated.
        """
        n = min(top_k, self.count())
        if n == 0:
            return []

        results = self.collection.query(
            query_embeddings = [query_embedding],
            n_results        = n,
            include          = ["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = round(1 - dist, 3)   # cosine distance → similarity score
            if score >= SIMILARITY_THRESHOLD:
                hits.append({
                    "text":        doc,
                    "source":      meta.get("source", "unknown"),
                    "chunk_index": meta.get("chunk_index", 0),
                    "score":       score,
                })

        return hits

    def get_sources(self) -> list[str]:
        """Return unique document names currently in the store."""
        if self.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted(set(m["source"] for m in all_meta))

    def count(self) -> int:
        """Total number of chunks stored."""
        return self.collection.count()

    # ── Delete ─────────────────────────────────────────────────

    def delete_source(self, source_name: str):
        """Remove all chunks from a specific document."""
        results = self.collection.get(
            where   = {"source": source_name},
            include = [],
        )
        if results["ids"]:
            self.collection.delete(ids=results["ids"])

    def clear(self):
        """Wipe the entire collection."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name     = COLLECTION_NAME,
            metadata = {"hnsw:space": "cosine"},
        )
