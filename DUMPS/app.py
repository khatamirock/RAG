"""
app.py — Streamlit UI for the RAG Pipeline

Run with:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path
from pipeline import RAGPipeline
from config import SAMPLE_DOCS_DIR, SUPPORTED_EXTENSIONS, TOP_K, CHUNK_SIZE, CHUNK_OVERLAP

# ─────────────────────────────────────────────
#  Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title = "Simple RAG",
    page_icon  = "🔍",
    layout     = "wide",
)

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── General ───────────────────────── */
.stApp { background: #0f1117; }

/* ── Sidebar ───────────────────────── */
[data-testid="stSidebar"] {
    background: #161b27;
    border-right: 1px solid #2a3040;
}

/* ── Chat messages ─────────────────── */
[data-testid="stChatMessage"] {
    background: #1a2035;
    border: 1px solid #2a3040;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.75rem;
}

/* ── Source cards ──────────────────── */
.source-card {
    background: #1e2a3a;
    border: 1px solid #2a4060;
    border-left: 3px solid #4d8ef0;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    margin: 0.35rem 0;
    font-size: 0.82rem;
    color: #94a3b8;
}
.source-card strong { color: #60a5fa; }
.score-pill {
    display: inline-block;
    background: #1d3557;
    color: #60a5fa;
    border-radius: 20px;
    padding: 1px 8px;
    font-size: 0.75rem;
    font-weight: 600;
    float: right;
}

/* ── Doc tags ──────────────────────── */
.doc-tag {
    display: inline-block;
    background: #1e3a5f;
    color: #7dd3fc;
    border: 1px solid #2563eb44;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.78rem;
    margin: 2px;
}

/* ── Status banner ─────────────────── */
.status-bar {
    background: #132032;
    border: 1px solid #1e4060;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.85rem;
    color: #7dd3fc;
    margin-bottom: 1rem;
}

/* ── Step labels ───────────────────── */
.step-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #4d8ef0;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Session state helpers
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "messages":    [],      # chat history
        "pipeline":    None,    # RAGPipeline instance
        "api_key":     "AIzaSyDEYg65SMpfRU2rvk6cYc7QXLJnNiHyd2A",
        "top_k":       TOP_K,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def get_pipeline() -> RAGPipeline | None:
    """Return the cached pipeline (or None if no API key yet)."""
    if st.session_state.pipeline is None and st.session_state.api_key:
        try:
            st.session_state.pipeline = RAGPipeline(api_key=st.session_state.api_key)
        except Exception as e:
            st.error(f"Failed to initialise pipeline: {e}")
            return None
    return st.session_state.pipeline


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔍 Simple RAG")
    st.caption("Gemini + ChromaDB · 100% Free")
    st.divider()

    # ── API Key ───────────────────────────────
    st.markdown('<div class="step-label">① Gemini API Key</div>', unsafe_allow_html=True)
    api_input = st.text_input(
        "API Key",
        type        = "password",
        placeholder = "AIza...",
        value       = st.session_state.api_key,
        label_visibility = "collapsed",
    )
    if api_input != st.session_state.api_key:
        st.session_state.api_key     = api_input
        st.session_state.pipeline    = None   # reset on key change

    st.caption("Free key → [aistudio.google.com](https://aistudio.google.com)")
    st.divider()

    # ── Sample Documents ──────────────────────
    st.markdown('<div class="step-label">② Load Sample Docs</div>', unsafe_allow_html=True)

    sample_files = sorted(SAMPLE_DOCS_DIR.glob("*"))
    sample_names = [f.name for f in sample_files]

    selected_samples = st.multiselect(
        "Choose sample docs",
        options     = sample_names,
        placeholder = "Pick one or more…",
        label_visibility = "collapsed",
    )

    if st.button("📥 Load selected", use_container_width=True, disabled=not selected_samples):
        pipeline = get_pipeline()
        if not pipeline:
            st.error("Enter your API key first.")
        else:
            for name in selected_samples:
                path = SAMPLE_DOCS_DIR / name
                with st.spinner(f"Ingesting {name}…"):
                    result = pipeline.ingest_file(str(path))
                if result["skipped"]:
                    st.info(f"{name} — already indexed.")
                else:
                    st.success(f"{name} — {result['chunks_added']} chunks added.")

    st.divider()

    # ── Upload Your Own Docs ──────────────────
    st.markdown('<div class="step-label">③ Upload Your Own Docs</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drag & drop files",
        accept_multiple_files = True,
        type                  = [e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        label_visibility      = "collapsed",
    )

    if uploaded and st.button("📤 Index uploaded files", use_container_width=True):
        pipeline = get_pipeline()
        if not pipeline:
            st.error("Enter your API key first.")
        else:
            for f in uploaded:
                with st.spinner(f"Ingesting {f.name}…"):
                    result = pipeline.ingest_bytes(f.read(), f.name)
                if result["skipped"]:
                    st.info(f"{f.name} — already indexed.")
                else:
                    st.success(f"{f.name} — {result['chunks_added']} chunks added.")

    st.divider()

    # ── Settings ──────────────────────────────
    with st.expander("⚙️ Settings"):
        st.session_state.top_k = st.slider(
            "Chunks retrieved (top-k)",
            min_value = 1, max_value = 8, value = st.session_state.top_k,
            help="More chunks = more context, but slower & more token usage"
        )
        st.caption(f"Chunk size: {CHUNK_SIZE} chars  ·  Overlap: {CHUNK_OVERLAP} chars")

    # ── Indexed docs summary ──────────────────
    pipeline = get_pipeline()
    if pipeline:
        sources = pipeline.get_indexed_sources()
        count   = pipeline.get_chunk_count()

        st.markdown("**Indexed documents**")
        if sources:
            tags = "".join(f'<span class="doc-tag">📄 {s}</span>' for s in sources)
            st.markdown(tags, unsafe_allow_html=True)
            st.caption(f"{count} total chunks")
        else:
            st.caption("No documents indexed yet.")

        if sources and st.button("🗑️ Clear all", use_container_width=True):
            pipeline.clear_all()
            st.session_state.messages = []
            st.rerun()


# ─────────────────────────────────────────────
#  MAIN AREA
# ─────────────────────────────────────────────

st.markdown("# 💬 Ask your documents")

# ── Guard: no API key ────────────────────────
if not st.session_state.api_key:
    st.info("👈 Enter your **Gemini API key** in the sidebar to get started.")
    st.markdown("""
    **Quick start:**
    1. Get a free key at [aistudio.google.com](https://aistudio.google.com)
    2. Paste it in the sidebar
    3. Load a sample document (or upload your own PDF/DOCX/TXT)
    4. Ask questions!
    """)
    st.stop()

pipeline = get_pipeline()

# ── Status bar ───────────────────────────────
sources = pipeline.get_indexed_sources() if pipeline else []
count   = pipeline.get_chunk_count()    if pipeline else 0

if sources:
    doc_list = "  ·  ".join(sources)
    st.markdown(
        f'<div class="status-bar">✅ {count} chunks indexed from: {doc_list}</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status-bar">⚠️ No documents indexed yet — load samples or upload files in the sidebar.</div>',
        unsafe_allow_html=True,
    )

# ── Suggested questions ──────────────────────
if sources and not st.session_state.messages:
    st.markdown("**Try asking:**")
    suggestions = {
        "machine_learning.md": [
            "What is the difference between supervised and unsupervised learning?",
            "How does backpropagation work?",
            "What causes overfitting and how do you fix it?",
        ],
        "python_tips.md": [
            "What are list comprehensions and when should I use them?",
            "Why should I use virtual environments?",
            "How do generators save memory?",
        ],
        "space_exploration.md": [
            "What was the first human to walk on the Moon?",
            "What has Perseverance rover discovered on Mars?",
            "What is the Artemis program?",
        ],
    }
    shown = set()
    cols  = st.columns(3)
    col_i = 0
    for src in sources:
        for q in suggestions.get(src, [])[:2]:
            if q not in shown:
                with cols[col_i % 3]:
                    if st.button(q, use_container_width=True, key=f"sugg_{q[:20]}"):
                        st.session_state.messages.append({"role": "user", "content": q})
                        st.rerun()
                shown.add(q)
                col_i += 1
    st.divider()

# ── Chat history ─────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Show sources for assistant messages
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])} chunks)", expanded=False):
                for chunk in msg["sources"]:
                    pct = int(chunk["score"] * 100)
                    bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>📄 {chunk["source"]}</strong>'
                        f'<span class="score-pill">{pct}%</span>'
                        f'<br><small style="color:#64748b">{bar}</small>'
                        f'<br><br>{chunk["text"][:300]}{"…" if len(chunk["text"]) > 300 else ""}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# ── Chat input ───────────────────────────────
if prompt := st.chat_input("Ask a question about your documents…", disabled=not sources):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = pipeline.query(prompt, top_k=st.session_state.top_k)

        answer  = result["answer"]
        sources_used = result["sources"]

        st.markdown(answer)

        if sources_used:
            with st.expander(f"📚 Sources ({len(sources_used)} chunks)", expanded=False):
                for chunk in sources_used:
                    pct = int(chunk["score"] * 100)
                    bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>📄 {chunk["source"]}</strong>'
                        f'<span class="score-pill">{pct}%</span>'
                        f'<br><small style="color:#64748b">{bar}</small>'
                        f'<br><br>{chunk["text"][:300]}{"…" if len(chunk["text"]) > 300 else ""}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # Store in history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": sources_used,
    })

# ── Clear chat ───────────────────────────────
if st.session_state.messages:
    if st.button("🧹 Clear chat history", use_container_width=False):
        st.session_state.messages = []
        st.rerun()
