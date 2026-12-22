"""
text_processor.py
Splits extracted document pages into overlapping chunks suitable for
embedding, and provides a lightweight TF-IDF keyword extractor used for
quick document insights (no embedding model required).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

from src.document_loader import PageText
from config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    page_number: int
    text: str


def split_into_chunks(pages: List[PageText]) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Chunk] = []
    counter = 0
    for page in pages:
        pieces = splitter.split_text(page.text)
        for piece in pieces:
            counter += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page.source_file}-p{page.page_number}-c{counter}",
                    source_file=page.source_file,
                    page_number=page.page_number,
                    text=piece,
                )
            )
    return chunks


def extract_top_keywords(text: str, top_n: int = 10) -> List[str]:
    """Quick TF-IDF based keyword extraction for a single document's text.
    Useful for the 'document insights' feature without calling any LLM."""
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    if len(sentences) < 2:
        sentences = [text]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=200)
        matrix = vectorizer.fit_transform(sentences)
        scores = matrix.sum(axis=0).A1
        vocab = vectorizer.get_feature_names_out()
        ranked = sorted(zip(vocab, scores), key=lambda x: x[1], reverse=True)
        return [word for word, _ in ranked[:top_n]]
    except ValueError:
        return []
