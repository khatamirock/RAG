"""
core/chunker.py — Text chunking

Responsibility: Split long text into smaller, overlapping pieces.

WHY CHUNK?
  LLMs have context limits (~128k tokens for Gemini Flash).
  More importantly, smaller chunks = more *precise* retrieval.
  A 500-char chunk about "neural networks" retrieves better
  than a 10-page document that also discusses "neural networks".

WHY OVERLAP?
  A sentence that lands at a chunk boundary gets cut in half.
  Overlap ensures each important sentence appears fully in at least one chunk.
"""

from dataclasses import dataclass
from config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class Chunk:
    """A single piece of text with metadata."""
    text:        str
    source:      str   # filename this chunk came from
    chunk_index: int   # position within the document
    char_start:  int   # character offset in original text

    @property
    def id(self) -> str:
        """Unique ID for ChromaDB (must be unique across all chunks)."""
        return f"{self.source}__chunk_{self.chunk_index}"


def split_text(
    text:       str,
    source:     str,
    chunk_size: int = CHUNK_SIZE,
    overlap:    int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Slide a window over `text` and produce Chunk objects.

    Example  (chunk_size=10, overlap=3, text="ABCDEFGHIJKLM"):
      chunk 0: "ABCDEFGHIJ"   (start=0)
      chunk 1: "HIJKLM"       (start=7)
                ^^^  overlap

    Args:
        text       : full document text
        source     : filename (stored in metadata for citations)
        chunk_size : window size in characters
        overlap    : characters shared between consecutive chunks

    Returns:
        List of Chunk objects, skipping empty or tiny fragments.
    """
    chunks = []
    step   = chunk_size - overlap
    start  = 0
    index  = 0

    while start < len(text):
        end        = start + chunk_size
        chunk_text = text[start:end].strip()

        # Skip very short fragments — they're usually whitespace or stray chars
        if len(chunk_text) > 40:
            chunks.append(Chunk(
                text        = chunk_text,
                source      = source,
                chunk_index = index,
                char_start  = start,
            ))
            index += 1

        start += step

    return chunks


def chunk_document(text: str, source: str) -> list[Chunk]:
    """Convenience wrapper using config defaults."""
    return split_text(text, source)
