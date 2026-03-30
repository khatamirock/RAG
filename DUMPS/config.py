"""
config.py — All settings live here.
Change these to tune your RAG pipeline.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
CHROMA_DB_PATH  = str(ROOT_DIR / "chroma_db")      # where vectors are stored on disk
SAMPLE_DOCS_DIR = ROOT_DIR / "sample_docs"          # bundled demo documents

# ── Gemini Models ─────────────────────────────────────────────
EMBED_MODEL = "models/text-embedding-004"   # free, 768-dim vectors
CHAT_MODEL  = "gemini-1.5-flash"            # free tier: 15 RPM, 1M tokens/day

# ── Chunking ──────────────────────────────────────────────────
CHUNK_SIZE    = 600    # characters per chunk — bigger = more context, less precise
CHUNK_OVERLAP = 80     # characters shared between adjacent chunks (helps at boundaries)

# ── Retrieval ─────────────────────────────────────────────────
TOP_K                = 4      # how many chunks to retrieve per question
SIMILARITY_THRESHOLD = 0.3    # ignore chunks below this relevance score (0–1)

# ── Gemini API rate-limit safety ──────────────────────────────
EMBED_SLEEP_SECONDS = 0.05    # tiny pause between embedding calls

# ── Supported file types ──────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}

# ── ChromaDB collection name ──────────────────────────────────
COLLECTION_NAME = "rag_docs"
