"""
core/loader.py — Document loading

Responsibility: Read a file from disk (or bytes) and return plain text.
Supports: PDF, DOCX, TXT, MD

Each loader is a small, focused function — easy to extend with new formats.
"""

import io
from pathlib import Path

import PyPDF2           # pip install PyPDF2
import docx             # pip install python-docx

from config import SUPPORTED_EXTENSIONS


# ── Individual loaders ────────────────────────────────────────

def load_pdf(source) -> str:
    """
    Extract text from a PDF.
    `source` can be a file path (str/Path) or raw bytes (from Streamlit uploader).
    """
    if isinstance(source, (str, Path)):
        f = open(source, "rb")
    else:
        f = io.BytesIO(source)   # bytes from st.file_uploader

    text = ""
    try:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n[Page {i + 1}]\n{page_text}"
    finally:
        if isinstance(source, (str, Path)):
            f.close()

    return text


def load_docx(source) -> str:
    """
    Extract text from a Word document.
    `source` can be a file path or raw bytes.
    """
    if isinstance(source, (str, Path)):
        doc = docx.Document(str(source))
    else:
        doc = docx.Document(io.BytesIO(source))

    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def load_txt(source) -> str:
    """Read a plain text or markdown file."""
    if isinstance(source, (str, Path)):
        return Path(source).read_text(encoding="utf-8", errors="ignore")
    else:
        # bytes from uploader — decode to string
        return source.decode("utf-8", errors="ignore")


# ── Router ────────────────────────────────────────────────────

def load_document(source, filename: str | None = None) -> tuple[str, str]:
    """
    Auto-detect file type and load it.

    Args:
        source   : file path (str/Path) OR raw bytes from st.file_uploader
        filename : required when source is bytes, so we know the extension

    Returns:
        (text, name)  — the extracted text and a display name
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        ext  = path.suffix.lower()
        name = path.name
    else:
        if filename is None:
            raise ValueError("filename must be provided when source is bytes")
        ext  = Path(filename).suffix.lower()
        name = filename

    loaders = {
        ".pdf":  load_pdf,
        ".docx": load_docx,
        ".doc":  load_docx,
        ".txt":  load_txt,
        ".md":   load_txt,
    }

    if ext not in loaders:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    text = loaders[ext](source)
    return text, name
