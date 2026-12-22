"""
rag_pipeline.py
Retrieval-Augmented Generation: retrieves the most relevant chunks for a
user question from the vector store, builds a grounded prompt, and asks the
configured LLM backend to answer using only that context. Returns both the
answer text and the source citations used, for the "Source Citation Display"
feature.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.vector_store import VectorStore
from src.llm_client import LLMClient
from config import TOP_K_RESULTS

RAG_PROMPT_TEMPLATE = """You are IntelliAssist AI, a document assistant.
Answer the QUESTION using ONLY the CONTEXT below. Be concise and accurate.
If the context does not contain the answer, say: "I couldn't find that in the uploaded documents."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


@dataclass
class Citation:
    source_file: str
    page_number: int
    snippet: str
    relevance: float


@dataclass
class RAGResult:
    answer: str
    citations: List[Citation]


class RAGPipeline:
    def __init__(self, vector_store: VectorStore, llm_client: LLMClient):
        self.vector_store = vector_store
        self.llm_client = llm_client

    def answer(self, question: str, top_k: int = TOP_K_RESULTS) -> RAGResult:
        results = self.vector_store.search(question, k=top_k)

        if not results:
            return RAGResult(
                answer="No documents have been indexed yet. Please upload a document first.",
                citations=[],
            )

        context_blocks = []
        citations = []
        for chunk, score in results:
            context_blocks.append(f"[{chunk.source_file}, page {chunk.page_number}]\n{chunk.text}")
            citations.append(
                Citation(
                    source_file=chunk.source_file,
                    page_number=chunk.page_number,
                    snippet=chunk.text[:220] + ("..." if len(chunk.text) > 220 else ""),
                    relevance=round(score, 3),
                )
            )

        context = "\n\n---\n\n".join(context_blocks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
        answer = self.llm_client.generate(prompt)

        return RAGResult(answer=answer, citations=citations)
