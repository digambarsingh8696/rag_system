# app/ingestion.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
from uuid import uuid4

from pypdf import PdfReader
from qdrant_client.models import PointStruct

from app.embeddings import embed_texts
from app.vector_db import get_qdrant_client
from app.config import settings


@dataclass
class TextChunk:
    """
    Represents one chunk of text that will be stored in Qdrant.

    - chunk_id: unique id for this chunk (used as point id in Qdrant)
    - doc_id: which document this chunk belongs to
    - chunk_index: order of the chunk in the document (0,1,2,...)
    - text: actual text content of the chunk
    - page_start/page_end: which pages this chunk comes from (for source info)
    """
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    page_start: int
    page_end: int


def extract_text_from_pdf(file_path: str) -> List[Tuple[int, str]]:
    """
    Read a PDF file and return a list of (page_num, text) tuples.

    page_num is 1-based: first page = 1, second = 2, etc.
    """
    reader = PdfReader(file_path)
    pages: List[Tuple[int, str]] = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # Clean up whitespace a bit
        text = " ".join(text.split())
        if text.strip():
            pages.append((i + 1, text))

    return pages


def split_text_into_chunks(
    text: str,
    max_words: int = 200,
    overlap: int = 40,
) -> List[str]:
    """
    Split long text into smaller overlapping chunks.

    - max_words: approx chunk size
    - overlap: how many words overlap between consecutive chunks
      (overlap helps the model keep context across boundaries)

    This is a very simple word-based chunking; good enough to start.
    """
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    step = max_words - overlap
    if step <= 0:
        step = max_words  # safety fallback

    for start in range(0, len(words), step):
        end = start + max_words
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def build_chunks_for_document(
    doc_id: str,
    pages: List[Tuple[int, str]],
    max_words: int = 200,
    overlap: int = 40,
) -> List[TextChunk]:
    """
    Turn a list of (page_num, text) pages into TextChunk objects.

    We keep a global chunk_index across the whole document so later we
    know the order in which chunks appeared.
    """
    all_chunks: List[TextChunk] = []
    chunk_index = 0

    for page_num, page_text in pages:
        page_chunks = split_text_into_chunks(
            text=page_text,
            max_words=max_words,
            overlap=overlap,
        )
        for chunk_text in page_chunks:
            chunk = TextChunk(
                chunk_id=str(uuid4()),
                doc_id=doc_id,
                chunk_index=chunk_index,
                text=chunk_text,
                page_start=page_num,
                page_end=page_num,  # here we don't span multiple pages
            )
            all_chunks.append(chunk)
            chunk_index += 1

    return all_chunks


def index_pdf_document(file_path: str, title: str | None = None) -> str:
    """
    High-level function:
    - generates a new doc_id
    - extracts text from PDF
    - chunks it
    - embeds chunks
    - stores them in Qdrant

    Returns:
        doc_id (str): the id of this document, for future reference.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # 1) Create a unique document id
    doc_id = str(uuid4())

    # 2) Extract (page_num, text) from PDF
    pages = extract_text_from_pdf(str(path))
    if not pages:
        raise ValueError("No text found in PDF")

    # 3) Build TextChunk objects for the entire document
    chunks = build_chunks_for_document(doc_id=doc_id, pages=pages)

    if not chunks:
        raise ValueError("No chunks created from PDF text")

    # 4) Embed all chunk texts with bge-m3
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)  # shape: (num_chunks, dim)

    # 5) Prepare Qdrant points
    points: List[PointStruct] = []
    for chunk, vector in zip(chunks, embeddings):
        payload = {
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "text": chunk.text,
            "title": title or path.name,
        }

        points.append(
            PointStruct(
                id=chunk.chunk_id,
                vector=vector.tolist(),  # convert NumPy array to Python list
                payload=payload,
            )
        )

    # 6) Upsert (insert/update) into Qdrant
    client = get_qdrant_client()
    client.upsert(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        points=points,
    )

    return doc_id

