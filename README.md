# IntelliAssist AI: Smart Document AI Assistant

An AI-powered chatbot that lets you upload documents (PDF / TXT / DOCX) and
ask questions about them. Built with a Retrieval-Augmented Generation (RAG)
pipeline: your documents are chunked, embedded, and stored in a FAISS vector
index; questions are answered using only the retrieved, relevant context,
with sources cited.

Capstone project — Major Project (Artificial Intelligence), LaunchED Global internship.

## Features
- 📄 Document upload: PDF, TXT, DOCX
- 💬 AI chatbot with RAG (retrieval-augmented generation)
- 🔎 Semantic search using sentence-transformer embeddings + FAISS
- 📝 Text summarisation (concise / detailed, map-reduce for long docs)
- 🙂 Sentiment & intent analysis on each user message
- 📎 Source citation display (file name + page number + relevance score)
- 🕘 Conversation history (persists for the session)
- 🖥️ Streamlit web interface

## Tech Stack
| Layer | Tool |
|---|---|
| Frontend | Streamlit |
| Backend / orchestration | Python, LangChain text splitters |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector DB | FAISS |
| Answer generation | OpenAI **or** Google Gemini **or** free local Flan-T5 (auto-fallback) |
| Summarisation | Hugging Face `distilbart-cnn-12-6` |
| Sentiment | Hugging Face DistilBERT (SST-2) |

## Project Structure
```
IntelliAssist_AI/
├── app.py                     # Streamlit app (entry point)
├── config.py                  # Settings, reads .env
├── requirements.txt
├── .env.example                # copy to .env and (optionally) add an API key
├── src/
│   ├── document_loader.py     # PDF/TXT/DOCX text extraction
│   ├── text_processor.py      # chunking + TF-IDF keyword extraction
│   ├── embeddings.py          # sentence-transformers wrapper
│   ├── vector_store.py        # FAISS index + persistence
│   ├── llm_client.py          # OpenAI / Gemini / local Flan-T5 switch
│   ├── rag_pipeline.py        # retrieval + grounded prompt + citations
│   ├── summarizer.py          # map-reduce summarisation
│   └── sentiment_analyzer.py  # sentiment + intent classification
└── data/                      # uploaded files land here at runtime
```

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Configure an LLM backend.**
   The app runs with **zero API cost** out of the box, using a local
   Flan-T5 model for answer generation. For higher-quality answers, copy
   `.env.example` to `.env` and add an API key:
   ```bash
   cp .env.example .env
   # then edit .env and set OPENAI_API_KEY or GEMINI_API_KEY, and LLM_BACKEND
   ```

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```
   Open the URL Streamlit prints (usually `http://localhost:8501`).

   > First run will download the embedding/summarisation/sentiment models
   > from Hugging Face (a few hundred MB total) — this needs an internet
   > connection once; models are then cached locally.

## How to Use
1. In the sidebar, upload one or more PDF/TXT/DOCX files and click
   **Process & Index Documents**.
2. Go to the **Chat** tab and ask questions — answers are grounded in your
   documents, with an expandable **Sources used** panel underneath each
   answer.
3. Use the **Summarise** tab to generate a concise or detailed summary of
   any uploaded document.
4. Use the **Document Insights** tab to pull top keywords and a word count.

## Notes for the Capstone Report
- **Architecture**: Upload → text extraction → chunking (`RecursiveCharacterTextSplitter`)
  → embedding (`all-MiniLM-L6-v2`) → FAISS index → on query: embed question →
  similarity search (top-k) → build grounded prompt → LLM generates answer →
  citations returned alongside the answer.
- **Why local fallback matters**: lets the project be demoed and evaluated
  without requiring anyone to hold a paid API key, while still supporting
  OpenAI/Gemini for production-quality answers if configured.
- **Known limitation**: scanned/image-only PDFs won't extract text (no OCR
  in this version) — a good "future work" point to mention in the report.
