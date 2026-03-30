"""
core/generator.py — LLM generation via Gemini

Responsibility: Build a RAG prompt from retrieved chunks and call Gemini.

THE KEY PROMPT DESIGN:
  A RAG prompt has two parts injected before the user's question:
    1. System instruction — tells the model to ONLY use provided context
    2. Context block      — the retrieved chunks pasted in

  Without the instruction, the model uses its own training data.
  With it, answers are grounded in YOUR documents.
"""

import google.generativeai as genai

from config import CHAT_MODEL


# ── System prompt ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful, precise assistant that answers questions based ONLY on the provided context.

Rules:
- Use ONLY the context provided below to answer. Do not use outside knowledge.
- If the answer is not in the context, say: "I don't have enough information in the provided documents to answer this."
- Cite which source(s) you used by mentioning the filename naturally in your answer.
- Be concise and clear. Use bullet points for lists.
- Do NOT make things up or guess."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Assemble the full prompt sent to Gemini.

    Structure:
        [SYSTEM]
        CONTEXT:
          [Source 1: file.pdf]
          <chunk text>
          ---
          [Source 2: notes.txt]
          <chunk text>

        QUESTION:
        <user question>
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}]\n{chunk['text']}"
        )
    context_block = "\n\n---\n\n".join(context_parts)

    return f"""{SYSTEM_PROMPT}

CONTEXT:
{context_block}

QUESTION:
{question}

ANSWER:"""


class Generator:
    """Wraps Gemini for text generation."""

    def __init__(self):
        self.model = genai.GenerativeModel(CHAT_MODEL)

    def generate(self, question: str, chunks: list[dict]) -> str:
        """
        Generate an answer grounded in the retrieved chunks.

        Args:
            question : the user's question
            chunks   : list of retrieved chunks from VectorStore.search()

        Returns:
            The model's text response.
        """
        if not chunks:
            return "No relevant content was found in your documents for this question."

        prompt   = build_prompt(question, chunks)
        response = self.model.generate_content(prompt)
        return response.text.strip()
