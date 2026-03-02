"""
app.py - AI-Powered ERP Knowledge Base Q&A Assistant
Streamlit chat UI connected to the RAG pipeline in rag_chain.py

Launch with:
    .venv/Scripts/streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="ERP Knowledge Base Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Guard: check ChromaDB exists before importing the chain ───────────────────
CHROMA_DIR = "chroma_db"
if not Path(CHROMA_DIR).exists() or not any(Path(CHROMA_DIR).iterdir()):
    st.error(
        "**ChromaDB vector store not found.**\n\n"
        "Please run the ingestion pipeline first:\n"
        "```\n.venv/Scripts/python ingest.py\n```"
    )
    st.stop()

# ── Import chain (after guard) ────────────────────────────────────────────────
from rag_chain import get_answer, GROQ_MODEL, EMBED_MODEL, TOP_K, _get_vector_store, _build_chain

# Pre-warm the model and chain on startup (cached — runs only once per session)
@st.cache_resource(show_spinner="Loading embedding model (~80 MB download on first run)...")
def load_chain():
    """Force model download at startup rather than on first query."""
    store = _get_vector_store()
    _build_chain()
    # Trigger actual embedding to force ONNX model download
    store.similarity_search("warmup", k=1)
    return True

load_chain()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ERP Q&A Assistant")
    st.markdown(
        """
        Ask any question about your ERP system.  
        Answers are grounded **exclusively** in the uploaded documentation —
        the assistant will never guess or hallucinate.
        """
    )
    st.divider()

    st.subheader("Configuration")
    st.markdown(f"**LLM:** `{GROQ_MODEL}` via Groq")
    st.markdown(f"**Embeddings:** `{EMBED_MODEL}`")
    st.markdown(f"**Retrieval:** Top `{TOP_K}` chunks from ChromaDB")
    st.divider()

    st.subheader("Knowledge Base")
    docs_dir = Path("docs")
    if docs_dir.exists():
        doc_files = sorted(docs_dir.iterdir())
        for f in doc_files:
            st.markdown(f"📄 `{f.name}`")
    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Built with LangChain · Groq · ChromaDB · Streamlit")

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("🤖 ERP Knowledge Base Q&A Assistant")
st.caption(
    "Ask questions about invoice reversal, tax configuration, GL setup, "
    "purchase orders, period-end closing, and more."
)

# Session state init
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📄 Retrieved from", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"- `{src}`")

# Check if last message is from user without a response (from button click)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    prompt = st.session_state.messages[-1]["content"]
    
    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                result  = get_answer(prompt)
                answer  = result["answer"]
                sources = result["sources"]
            except FileNotFoundError as e:
                answer  = f"**Setup error:** {e}"
                sources = []
            except Exception as e:
                answer  = (
                    f"**An error occurred:** {e}\n\n"
                    "Please check your `GROQ_API_KEY` in the `.env` file."
                )
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("📄 Retrieved from", expanded=False):
                for src in sources:
                    st.markdown(f"- `{src}`")

    # Save assistant message to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": sources,
    })

# ── User input ────────────────────────────────────────────────────────────────
elif prompt := st.chat_input("Ask an ERP question, e.g. 'How do I reverse a vendor invoice?'"):

    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                result  = get_answer(prompt)
                answer  = result["answer"]
                sources = result["sources"]
            except FileNotFoundError as e:
                answer  = f"**Setup error:** {e}"
                sources = []
            except Exception as e:
                answer  = (
                    f"**An error occurred:** {e}\n\n"
                    "Please check your `GROQ_API_KEY` in the `.env` file."
                )
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("📄 Retrieved from", expanded=False):
                for src in sources:
                    st.markdown(f"- `{src}`")

    # Save assistant message to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": sources,
    })

# ── Empty state hint ──────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.divider()
    st.subheader("Try asking:")
    example_questions = [
        "How do I reverse a posted vendor invoice?",
        "What are the steps to create a new tax code?",
        "How do I configure a purchase order approval workflow?",
        "What is the period-end closing checklist?",
        "How do I set up the Chart of Accounts in the GL module?",
    ]
    cols = st.columns(2)
    for i, q in enumerate(example_questions):
        with cols[i % 2]:
            if st.button(q, key=f"ex_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": q})
                st.rerun()
