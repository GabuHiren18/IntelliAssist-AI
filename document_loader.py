"""
document_loader.py
Extracts raw text (with page numbers where available) from PDF, TXT and DOCX
files so it can be chunked and embedded downstream.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader
from docx import Document as DocxDocument


@dataclass
class PageText:
    """One page/section of extracted text plus its source metadata."""
    source_file: str
    page_number: int
    text: str


def load_pdf(file_path: str) -> List[PageText]:
    reader = PdfReader(file_path)
    filename = os.path.basename(file_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(PageText(source_file=filename, page_number=i, text=text))
    return pages


def load_txt(file_path: str) -> List[PageText]:
    filename = os.path.basename(file_path)
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return [PageText(source_file=filename, page_number=1, text=text)] if text else []


def load_docx(file_path: str) -> List[PageText]:
    filename = os.path.basename(file_path)
    doc = DocxDocument(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs).strip()
    return [PageText(source_file=filename, page_number=1, text=text)] if text else []


def load_document(file_path: str) -> List[PageText]:
    """Dispatch to the correct loader based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    if ext == ".txt":
        return load_txt(file_path)
    if ext == ".docx":
        return load_docx(file_path)
    raise ValueError(f"Unsupported file type: {ext}")
