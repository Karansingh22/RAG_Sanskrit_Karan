import streamlit as st
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.abspath(os.path.dirname(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from tools.embedding import ingest_document
from agent.rag_agent import answer_sanskrit_query

st.set_page_config(
    page_title="Sanskrit RAG Assistant",
    page_icon="🕉️",
    layout="wide",
)

# Custom CSS for chat-like experience
st.markdown("""
<style>
    .chat-container {
        background-color: #0e1117;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        border: 1px solid #2d2d2d;
        line-height: 1.6;
        font-size: 1.1rem;
    }
    .stTextInput > div > div > input {
        background-color: #1a1c24;
    }
    .reference-header {
        font-size: 0.9rem;
        font-weight: bold;
        color: #888;
        margin-top: 10px;
    }
    .reference-item {
        font-size: 0.85rem;
        color: #666;
        margin-left: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🕉️ Sanskrit Intelligent Assistant")
st.caption("Powered by LangChain & CPU-optimized Qwen 2.5")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Data Management")
    st.write("Place Sanskrit files in `data/raw` to index them.")

    raw_dir = os.path.join(PROJECT_ROOT, "data", "raw")
    if not os.path.exists(raw_dir):
        os.makedirs(raw_dir)

    if st.button("🔄 Index Sanskrit Documents"):
        files = os.listdir(raw_dir)
        if not files:
            st.warning("No files found in data/raw")
        else:
            with st.spinner("Processing documents..."):
                for f in files:
                    fp = os.path.join(raw_dir, f)
                    if os.path.isfile(fp):
                        success, msg = ingest_document(fp)
                        if success:
                            st.success(f"✅ **{f}**")
                        else:
                            st.info(f"ℹ️ **{f}**: {msg}")

    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Context chunks", 1, 8, 3)

# ── Main Chat Interface ───────────────────────────────────────────────────────
st.header("Chat with the Expert")

query = st.text_input(
    "Your Question (English/Sanskrit/Hindi):",
    placeholder="e.g. What is the meaning of Dharma in the Vedas?",
)

if st.button("🚀 Ask Assistant", type="primary"):
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("🧠 Thinking..."):
            answer, sources = answer_sanskrit_query(query, top_k=top_k)

        # ── Display Answer ────────────────────────────────────────────────────
        st.subheader("💬 Answer")
        st.markdown(f'<div class="chat-container">{answer}</div>', unsafe_allow_html=True)

        # ── Simplified References at Bottom ──────────────────────────────────
        if sources:
            st.markdown('<div class="reference-header">📚 References</div>', unsafe_allow_html=True)
            for i, src in enumerate(sources, 1):
                st.markdown(
                    f'<div class="reference-item">[{i}] <b>{src["source"]}</b> (Page {src["page"]}) - <i>"{src["content"][:120]}..."</i></div>', 
                    unsafe_allow_html=True
                )
        elif "specialized assistant" not in answer:
            st.info("Respond based on internal knowledge (no specific document chunks found).")
