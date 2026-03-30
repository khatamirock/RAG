"""
pipeline.py — RAG Pipeline orchestrator

This is the public API for the whole system.
It ties together: loader → chunker → embedder → vector_store → generator

External code (like app.py) only needs to import this one class.
"""

import google.generativeai as genai

from core.loader      import load_document
from core.chunker     import chunk_document
from core.embedder    import embed_chunks, embed_query
from core.vector_store import VectorStore
from core.generator   import Generator
from config           import TOP_K


class RAGPipeline:
    """
    High-level API for the RAG system.

    Typical usage:
        pipeline = RAGPipeline(api_key="...")
        pipeline.ingest_file("report.pdf")
        result = pipeline.query("What is the main finding?")
        print(result["answer"])
    """

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.vector_store = VectorStore()
        self.generator    = Generator()

    # ── Ingest ────────────────────────────────────────────────

    def ingest_file(self, source, filename: str | None = None) -> dict:
        """
        Full ingestion pipeline for one file.

        Args:
            source   : file path OR raw bytes (from Streamlit uploader)
            filename : required when source is bytes

        Returns:
            {"name": ..., "chunks_added": ..., "total_chunks": ..., "skipped": bool}
        """
        # 1. Load raw text
        text, name = load_document(source, filename)
        if not text.strip():
            return {"name": name, "chunks_added": 0, "total_chunks": 0, "skipped": True, "reason": "No text extracted"}

        # 2. Chunk
        chunks = chunk_document(text, name)
        if not chunks:
            return {"name": name, "chunks_added": 0, "total_chunks": 0, "skipped": True, "reason": "No chunks created"}

        # 3. Embed
        embeddings = embed_chunks([c.text for c in chunks])

        # 4. Store (skip already-stored chunks automatically)
        added = self.vector_store.add_chunks(chunks, embeddings)

        return {
            "name":         name,
            "chunks_added": added,
            "total_chunks": len(chunks),
            "skipped":      added == 0,
        }

    def ingest_bytes(self, file_bytes: bytes, filename: str) -> dict:
        """Convenience method for Streamlit uploaded files."""
        return self.ingest_file(source=file_bytes, filename=filename)

    # ── Query ─────────────────────────────────────────────────

    def query(self, question: str, top_k: int = TOP_K) -> dict:
        """
        Full query pipeline: embed question → retrieve → generate.

        Returns:
            {
                "answer":  str,
                "sources": [{"text": ..., "source": ..., "score": ...}, ...]
            }
        """
        if self.vector_store.count() == 0:
            return {
                "answer":  "No documents have been indexed yet. Please upload or load a document first.",
                "sources": [],
            }

        # 1. Embed the question
        q_embedding = embed_query(question)

        # 2. Retrieve relevant chunks
        chunks = self.vector_store.search(q_embedding, top_k=top_k)

        if not chunks:
            return {
                "answer":  "I couldn't find relevant content in your documents for this question. Try rephrasing.",
                "sources": [],
            }

        # 3. Generate answer
        answer = self.generator.generate(question, chunks)

        return {"answer": answer, "sources": chunks}

    # ── Utility ───────────────────────────────────────────────

    def get_indexed_sources(self) -> list[str]:
        """List all document names currently in the vector store."""
        return self.vector_store.get_sources()

    def get_chunk_count(self) -> int:
        return self.vector_store.count()

    def delete_source(self, source_name: str):
        """Remove a specific document from the index."""
        self.vector_store.delete_source(source_name)

    def clear_all(self):
        """Wipe the entire vector database."""
        self.vector_store.clear()
