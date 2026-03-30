"""
core/embedder.py — Text embeddings via Gemini

Responsibility: Convert text → vector (list of floats).

WHAT IS AN EMBEDDING?
  An embedding turns text into a list of ~768 numbers.
  Texts with similar meaning get similar numbers.
  This lets us do math on meaning:
    "dog" and "puppy" → vectors that are close together
    "dog" and "democracy" → vectors far apart

  We use TWO task types:
    RETRIEVAL_DOCUMENT → when indexing your document chunks
    RETRIEVAL_QUERY    → when embedding the user's question
  This two-task approach improves retrieval accuracy.
"""

import time
import google.generativeai as genai

from config import EMBED_MODEL, EMBED_SLEEP_SECONDS


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    """
    Embed a single piece of text using Gemini.

    Args:
        text      : the text to embed
        task_type : "RETRIEVAL_DOCUMENT" for chunks, "RETRIEVAL_QUERY" for questions

    Returns:
        A list of floats (the embedding vector).
    """
    result = genai.embed_content(
        model     = EMBED_MODEL,
        content   = text,
        task_type = task_type,
    )
    time.sleep(EMBED_SLEEP_SECONDS)  # respect free-tier rate limits
    return result["embedding"]


def embed_chunks(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of document chunks.
    Shows a simple progress counter — useful during ingestion.
    """
    embeddings = []
    total = len(texts)
    for i, text in enumerate(texts):
        embeddings.append(embed_text(text, task_type="RETRIEVAL_DOCUMENT"))
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  Embedded {i + 1}/{total} chunks", end="\r")
    print()  # newline after progress
    return embeddings


def embed_query(query: str) -> list[float]:
    """Embed a user question (RETRIEVAL_QUERY gives better recall than DOCUMENT)."""
    return embed_text(query, task_type="RETRIEVAL_QUERY")
