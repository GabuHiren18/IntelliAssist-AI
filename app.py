"""
IntelliAssist AI: Smart Document AI Assistant
Main Streamlit application.

Run with:  streamlit run app.py
"""
import os
import time

import streamlit as st

from config import UPLOAD_DIR, SUPPORTED_EXTENSIONS, resolve_backend
from src.document_loader import load_document
from src.text_processor import split_into_chunks, extract_top_keywords
from src.embeddings import EmbeddingEngine
from src.vector_store import VectorStore
from src.llm_client import LLMClient
from src.rag_pipeline import RAGPipeline
from src.summarizer import Summarizer
from src.sentiment_analyzer import SentimentIntentAnalyzer

st.set_page_config(page_title="IntelliAssist AI", page_icon="🧠", layout="wide")


# --------------------------------------------------------------------------
# Cached resources (loaded once per server process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_engine():
    return EmbeddingEngine()


@st.cache_resource(show_spinner="Connecting to language model backend...")
def get_llm_client():
    return LLMClient()


@st.cache_resource(show_spinner="Loading summarisation model...")
def get_summarizer():
    return Summarizer()


@st.cache_resource(show_spinner="Loading sentiment model...")
def get_sentiment_analyzer():
    return SentimentIntentAnalyzer()


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of dicts: role, content, citations, analysis
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "raw_texts" not in st.session_state:
    st.session_state.raw_texts = {}  # filename -> concatenated text (for summarisation)


# --------------------------------------------------------------------------
# Sidebar: upload + settings
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 IntelliAssist AI")
    st.caption("Smart Document AI Assistant")

    backend = resolve_backend()
    backend_label = {"openai": "OpenAI GPT", "gemini": "Google Gemini", "local": "Local (Flan-T5, free)"}[backend]
    st.info(f"Answer generation backend: **{backend_label}**")

    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or DOCX",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Documents", type="primary"):
        embedding_engine = get_embedding_engine()
        if st.session_state.vector_store is None:
            st.session_state.vector_store = VectorStore(embedding_engine)

        progress = st.progress(0, text="Starting...")
        for i, uploaded in enumerate(uploaded_files):
            if uploaded.name in st.session_state.indexed_files:
                continue
            save_path = os.path.join(UPLOAD_DIR, uploaded.name)
            with open(save_path, "wb") as f:
                f.write(uploaded.getbuffer())

            progress.progress((i + 0.3) / len(uploaded_files), text=f"Reading {uploaded.name}...")
            pages = load_document(save_path)
            st.session_state.raw_texts[uploaded.name] = "\n".join(p.text for p in pages)

            progress.progress((i + 0.6) / len(uploaded_files), text=f"Chunking & embedding {uploaded.name}...")
            chunks = split_into_chunks(pages)
            st.session_state.vector_store.add(chunks)

            st.session_state.indexed_files.append(uploaded.name)
            progress.progress((i + 1) / len(uploaded_files), text=f"Done with {uploaded.name}")

        st.session_state.vector_store.save()
        progress.empty()
        st.success(f"Indexed {len(uploaded_files)} document(s).")

    if st.session_state.indexed_files:
        st.subheader("✅ Indexed Documents")
        for name in st.session_state.indexed_files:
            st.caption(f"• {name}")

    if st.session_state.chat_history and st.button("🗑️ Clear Conversation"):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main tabs
# --------------------------------------------------------------------------
tab_chat, tab_summary, tab_insights = st.tabs(["💬 Chat", "📝 Summarise", "📊 Document Insights"])

# ---- Chat tab --------------------------------------------------------------
with tab_chat:
    st.subheader("Ask questions about your documents")

    if not st.session_state.indexed_files:
        st.warning("Upload and index at least one document from the sidebar to get started.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "user" and msg.get("analysis"):
                a = msg["analysis"]
                st.caption(f"Sentiment: {a.sentiment} ({a.sentiment_score}) · Intent: {a.intent}")
            if msg["role"] == "assistant" and msg.get("citations"):
                with st.expander("📎 Sources used"):
                    for c in msg["citations"]:
                        st.markdown(f"**{c.source_file}**, page {c.page_number} — relevance {c.relevance}")
                        st.caption(c.snippet)

    user_question = st.chat_input("Ask a question about your uploaded documents...")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        with st.chat_message("user"):
            st.markdown(user_question)
            analyzer = get_sentiment_analyzer()
            analysis = analyzer.analyze(user_question)
            st.caption(f"Sentiment: {analysis.sentiment} ({analysis.sentiment_score}) · Intent: {analysis.intent}")
        st.session_state.chat_history[-1]["analysis"] = analysis

        with st.chat_message("assistant"):
            if st.session_state.vector_store is None or st.session_state.vector_store.is_empty():
                answer_text = "Please upload and index a document first — I don't have anything to search yet."
                citations = []
                st.markdown(answer_text)
            else:
                with st.spinner("Searching documents and generating answer..."):
                    llm_client = get_llm_client()
                    pipeline = RAGPipeline(st.session_state.vector_store, llm_client)
                    result = pipeline.answer(user_question)
                answer_text = result.answer
                citations = result.citations
                st.markdown(answer_text)
                if citations:
                    with st.expander("📎 Sources used"):
                        for c in citations:
                            st.markdown(f"**{c.source_file}**, page {c.page_number} — relevance {c.relevance}")
                            st.caption(c.snippet)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer_text, "citations": citations}
        )

# ---- Summarise tab -----------------------------------------------------
with tab_summary:
    st.subheader("Summarise an uploaded document")
    if not st.session_state.raw_texts:
        st.warning("Upload a document first to summarise it here.")
    else:
        selected_file = st.selectbox("Choose a document", list(st.session_state.raw_texts.keys()))
        style = st.radio("Summary style", ["concise", "detailed"], horizontal=True)
        if st.button("Generate Summary"):
            with st.spinner("Summarising..."):
                summarizer = get_summarizer()
                summary = summarizer.summarize(st.session_state.raw_texts[selected_file], style=style)
            st.success("Summary")
            st.write(summary)

# ---- Insights tab -----------------------------------------------------
with tab_insights:
    st.subheader("Quick document insights (keywords)")
    if not st.session_state.raw_texts:
        st.warning("Upload a document first to see insights here.")
    else:
        selected_file2 = st.selectbox("Choose a document", list(st.session_state.raw_texts.keys()), key="insights_select")
        if st.button("Extract Keywords"):
            keywords = extract_top_keywords(st.session_state.raw_texts[selected_file2], top_n=12)
            if keywords:
                st.write(", ".join(keywords))
            else:
                st.info("Not enough text to extract meaningful keywords.")
        word_count = len(st.session_state.raw_texts[selected_file2].split())
        st.caption(f"Approximate word count: {word_count}")
