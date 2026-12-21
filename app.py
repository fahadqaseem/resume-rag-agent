"""Streamlit UI for the Resume RAG Agent (LangChain + LangGraph + Chroma + Gemini).

Run with:
    streamlit run app.py
"""
import hashlib
import html
import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from src import apple_fm
from src.agent import build_agent
from src.ingest import chunk_text
from src.retriever import build_components, combine_retrievers

DEFAULT_RESUME = Path("data/resume.tex")
SAMPLE_QUESTIONS = [
    ("Semantic (iPhone/iOS)", "What mobile phone or iPhone experience do I have?"),
    ("Keyword (MeshFlow)", "What did I find when reproducing MeshFlow?"),
    ("Off-topic (Grader test)", "Where did I work in Tokyo?"),
    ("Small talk (Router test)", "Hey!"),
]

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1120px;
}
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.1rem;
    color: #f8fafc;
}
.hero-header h1 {
    margin: 0 0 0.3rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.hero-header p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.96rem;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.85rem;
}
.pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid rgba(148, 163, 184, 0.3);
    background: rgba(15, 23, 42, 0.55);
    color: #e2e8f0;
}
.pill-cyan { border-color: rgba(56, 189, 248, 0.5); color: #7dd3fc; }
.pill-indigo { border-color: rgba(129, 140, 248, 0.5); color: #a5b4fc; }
.pill-emerald { border-color: rgba(52, 211, 153, 0.5); color: #6ee7b7; }
.pill-amber { border-color: rgba(251, 191, 36, 0.5); color: #fcd34d; }
.trace-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
    margin: 0.35rem 0 0.75rem 0;
}
.trace-node {
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.78rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.38);
    color: #38bdf8;
}
.trace-node-ok {
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.42);
    color: #10b981;
}
.trace-node-warn {
    background: rgba(251, 146, 60, 0.14);
    border-color: rgba(251, 146, 60, 0.45);
    color: #f97316;
}
.trace-arrow {
    color: #64748b;
    font-size: 0.85rem;
    font-weight: 700;
}
.chunk-card {
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    margin-bottom: 0.55rem;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(15, 23, 42, 0.04);
    font-size: 0.86rem;
    line-height: 1.45;
}
.chunk-kept { border-left: 4px solid #10b981; }
.chunk-dropped { border-left: 4px solid #ef4444; opacity: 0.78; }
.badge-kept, .badge-dropped {
    display: inline-block;
    padding: 0.12rem 0.48rem;
    border-radius: 6px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin-right: 0.45rem;
}
.badge-kept { background: rgba(16, 185, 129, 0.18); color: #059669; }
.badge-dropped { background: rgba(239, 68, 68, 0.16); color: #dc2626; }
.chunk-reason {
    color: #64748b;
    font-size: 0.8rem;
    margin: 0.25rem 0 0.4rem 0;
    font-style: italic;
}
.compare-card {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.6rem;
    font-size: 0.83rem;
    line-height: 1.42;
}
.rank-tag {
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.08rem 0.42rem;
    border-radius: 5px;
    background: rgba(99, 102, 241, 0.16);
    color: #6366f1;
    margin-bottom: 0.35rem;
}
</style>
"""


def _render_trace(steps: list[str]) -> str:
    parts = []
    for idx, step in enumerate(steps):
        if idx > 0:
            parts.append('<span class="trace-arrow">→</span>')
        css_cls = "trace-node"
        if step.startswith("generate") or step.startswith("small_talk"):
            css_cls = "trace-node trace-node-ok"
        elif step.startswith("fallback"):
            css_cls = "trace-node trace-node-warn"
        parts.append(f'<span class="{css_cls}">{html.escape(step)}</span>')
    return f'<div class="trace-row">{"".join(parts)}</div>'


def _render_graded_docs(graded_docs: list[dict]) -> str:
    cards = []
    for i, item in enumerate(graded_docs):
        kept = item.get("relevant", False)
        cls = "chunk-card chunk-kept" if kept else "chunk-card chunk-dropped"
        badge = '<span class="badge-kept">RELEVANT</span>' if kept else '<span class="badge-dropped">FILTERED</span>'
        reason = html.escape(item.get("reason", ""))
        content = html.escape(item.get("content", ""))
        cards.append(
            f'<div class="{cls}">'
            f'<div>{badge}<strong>Chunk {i + 1}</strong></div>'
            f'<div class="chunk-reason">{reason}</div>'
            f'<div>{content}</div>'
            f'</div>'
        )
    return "".join(cards)


@st.cache_resource(show_spinner="Chunking resume and loading Chroma vector store...")
def load_pipeline_components(raw_text: str, source_name: str, k: int, embedding_backend: str, _key_fingerprint: str):
    chunks = chunk_text(raw_text, source_name)
    bm25, dense, info = build_components(chunks, k=k, embedding_backend=embedding_backend)
    return chunks, bm25, dense, info


st.set_page_config(
    page_title="Resume RAG Agent",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuration")

    backend_label = st.radio(
        "Model backend",
        ["Gemini (Cloud API)", "Apple On-Device (100% Local)"],
        index=0,
    )
    use_apple = backend_label.startswith("Apple")
    backend = "apple" if use_apple else "gemini"
    embedding_backend = "local" if use_apple else "gemini"

    active_key = ""
    if use_apple:
        avail, status = apple_fm.is_available()
        if avail:
            st.success("Apple Foundation Model ready (offline)")
        else:
            st.error(f"Apple FM unavailable: {status}")
        st.caption("Embeddings: local `all-MiniLM-L6-v2` (ONNX)")
    else:
        api_key_env = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if api_key_env:
            st.success("Gemini API key loaded from environment / `.env`")
            active_key = api_key_env
        else:
            typed_key = st.text_input("Gemini API Key", type="password", placeholder="Paste GOOGLE_API_KEY...")
            if typed_key:
                os.environ["GOOGLE_API_KEY"] = typed_key
            active_key = typed_key
        st.caption("Embeddings: `models/gemini-embedding-001`")

    st.divider()
    st.markdown("#### Resume Source")
    uploaded = st.file_uploader("Upload a `.tex`, `.txt`, or `.md` file", type=["tex", "txt", "md"])
    if uploaded is not None:
        raw_text = uploaded.read().decode("utf-8", errors="ignore")
        source_name = uploaded.name
    elif DEFAULT_RESUME.exists():
        raw_text = DEFAULT_RESUME.read_text(encoding="utf-8")
        source_name = DEFAULT_RESUME.name
    else:
        st.error("No resume file found. Upload one above to begin.")
        st.stop()

    st.divider()
    st.markdown("#### Retrieval & Agent")
    mode_label = st.radio(
        "Search strategy",
        ["Hybrid (BM25 + Chroma)", "BM25 only (keyword)", "Chroma only (semantic)"],
        index=0,
    )
    mode_map = {
        "Hybrid (BM25 + Chroma)": "hybrid",
        "BM25 only (keyword)": "bm25",
        "Chroma only (semantic)": "dense",
    }
    mode = mode_map[mode_label]

    k = st.slider("Top-k chunks per retriever", min_value=1, max_value=6, value=3)
    bm25_weight = st.slider(
        "BM25 weight (vs. Chroma)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        disabled=(mode != "hybrid"),
    )
    enable_grader = st.toggle("Enable relevance grader node", value=True)
    if use_apple:
        model_name = "Apple SystemLanguageModel"
        st.caption("**Model:** on-device ~3B (4,096-token window)")
    else:
        model_name = st.text_input("Gemini model", value="gemini-3.5-flash-lite")

    key_fp = hashlib.sha256((active_key or "").encode()).hexdigest()[:8] if not use_apple else "local"
    chunks, bm25, dense, info = load_pipeline_components(raw_text, source_name, k, embedding_backend, key_fp)
    retriever = combine_retrievers(bm25, dense, mode=mode, bm25_weight=bm25_weight)
    agent = build_agent(retriever, model=model_name, enable_grader=enable_grader, backend=backend)

    st.divider()
    st.markdown("#### Index Status")
    st.caption(f"**Source:** `{source_name}`  \n**Chunks:** {len(chunks)} (`500` chars / `80` overlap)")
    if info["dense_error"]:
        st.warning(f"Chroma unavailable (BM25 fallback): {info['dense_error'][:120]}")
    elif info["cache_hit"]:
        st.info(f"Chroma cache hit (`{info['collection']}`)")
    else:
        st.success(f"Embedded & persisted (`{info['collection']}`)")

    if st.button("Clear chat history", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
grader_pill = "Grader: ON" if enable_grader else "Grader: OFF"
st.markdown(
    f"""
    <div class="hero-header">
      <h1>📄 Resume RAG Agent</h1>
      <p>Interactive Corrective RAG built with LangChain, LangGraph, Chroma &amp; Gemini or Apple On-Device Foundation Models — inspect routing, hybrid retrieval, and chunk grading on every turn.</p>
      <div class="pill-row">
        <span class="pill pill-cyan">{html.escape(mode_label)}</span>
        <span class="pill pill-indigo">{html.escape(grader_pill)}</span>
        <span class="pill pill-emerald">{len(chunks)} chunks indexed</span>
        <span class="pill pill-amber">{html.escape(model_name)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_compare, tab_arch = st.tabs(["💬 Chat & Trace", "⚖️ Compare Search", "🧭 How It Works"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    queued_prompt = None
    if not st.session_state.messages:
        st.caption("Try a sample question to see each RAG concept in action:")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for col, (label, prompt_text) in zip(cols, SAMPLE_QUESTIONS):
            with col:
                if st.button(label, help=prompt_text, width="stretch"):
                    queued_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("steps"):
                kept = sum(1 for d in msg.get("graded_docs", []) if d.get("relevant"))
                total = len(msg.get("graded_docs", []))
                exp_label = (
                    f"Inspect RAG pipeline · {kept}/{total} chunks kept"
                    if total > 0
                    else "Inspect RAG pipeline · skipped retrieval"
                )
                with st.expander(exp_label, expanded=False):
                    st.markdown(_render_trace(msg["steps"]), unsafe_allow_html=True)
                    if msg.get("graded_docs"):
                        st.markdown(_render_graded_docs(msg["graded_docs"]), unsafe_allow_html=True)

    user_prompt = st.chat_input("Ask a question about the resume...") or queued_prompt
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph pipeline..."):
                result = agent.invoke({"question": user_prompt})
            answer = result["answer"]
            steps = result.get("steps", [])
            graded_docs = result.get("graded_docs", [])

            st.markdown(answer)
            kept = sum(1 for d in graded_docs if d.get("relevant"))
            total = len(graded_docs)
            exp_label = (
                f"Inspect RAG pipeline · {kept}/{total} chunks kept"
                if total > 0
                else "Inspect RAG pipeline · skipped retrieval"
            )
            with st.expander(exp_label, expanded=True):
                st.markdown(_render_trace(steps), unsafe_allow_html=True)
                if graded_docs:
                    st.markdown(_render_graded_docs(graded_docs), unsafe_allow_html=True)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "steps": steps,
            "graded_docs": graded_docs,
        })

with tab_compare:
    st.markdown("Compare **exact keyword matching (BM25)**, **semantic vectors (Chroma)**, and **Hybrid RRF** side by side on any query.")
    cmp_query = st.text_input(
        "Test query",
        value="What mobile phone or iPhone experience do I have?",
        key="compare_query",
    )
    if cmp_query.strip():
        col_b, col_d, col_h = st.columns(3)
        bm25_docs = bm25.invoke(cmp_query)
        dense_docs = dense.invoke(cmp_query) if dense is not None else []
        hybrid_docs = (
            combine_retrievers(bm25, dense, mode="hybrid", bm25_weight=bm25_weight).invoke(cmp_query)
            if dense is not None
            else bm25_docs
        )

        with col_b:
            st.markdown(f"#### BM25 (Keyword) · `{len(bm25_docs)}`")
            for idx, d in enumerate(bm25_docs, 1):
                st.markdown(
                    f'<div class="compare-card"><span class="rank-tag">#{idx}</span><br>{html.escape(d.page_content)}</div>',
                    unsafe_allow_html=True,
                )

        with col_d:
            st.markdown(f"#### Chroma (Embeddings) · `{len(dense_docs)}`")
            if dense is None:
                st.info("Dense search unavailable — check your embedding backend in the sidebar.")
            for idx, d in enumerate(dense_docs, 1):
                st.markdown(
                    f'<div class="compare-card"><span class="rank-tag">#{idx}</span><br>{html.escape(d.page_content)}</div>',
                    unsafe_allow_html=True,
                )

        with col_h:
            st.markdown(f"#### Hybrid (RRF) · `{len(hybrid_docs)}`")
            for idx, d in enumerate(hybrid_docs, 1):
                st.markdown(
                    f'<div class="compare-card"><span class="rank-tag">#{idx}</span><br>{html.escape(d.page_content)}</div>',
                    unsafe_allow_html=True,
                )

with tab_arch:
    st.markdown("### Corrective RAG Flow (`src/agent.py`)")
    st.code(
        """START -> route -> retrieve (BM25 + Chroma -> RRF) -> grade -> generate -> END
           \\                                            \\-> fallback -> END  (0 relevant chunks)
            \\-> small_talk -> END                                             (greetings / thanks)""",
        language="text",
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**1. Ingest & Chunk**\n\nCleans LaTeX / text and splits into ~500-char chunks with 80-char overlap (`src/ingest.py`).")
    c2.markdown("**2. Hybrid Retrieve**\n\nRuns BM25 keyword search + Gemini embeddings in Chroma, fused with Reciprocal Rank Fusion (`src/retriever.py`).")
    c3.markdown("**3. Relevance Grader**\n\nOne structured Gemini call labels each chunk `RELEVANT` or `FILTERED` before generation (`src/agent.py`).")
    c4.markdown("**4. Grounded Answer**\n\nGenerates **only** from kept chunks—or routes to `fallback` if nothing relevant was found.")
