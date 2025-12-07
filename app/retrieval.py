# app/retrieval.py

from typing import List, Dict

from qdrant_client import models
from app.embeddings import embed_texts
from app.vector_db import get_qdrant_client
from app.config import settings


def search_similar_chunks(query: str, top_k: int = 5) -> List[Dict]:
    """
    1. Embed the user query
    2. Search similar vectors in Qdrant
    3. Return matched chunks with metadata
    """

    # 1) Embed query
    query_vector = embed_texts([query])[0]

    # 2) Vector search in Qdrant
    client = get_qdrant_client()
    results = client.search(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
    )

    # 3) Convert result into clean Python dict format
    matches = []
    for r in results:
        matches.append({
            "score": r.score,
            "text": r.payload.get("text"),
            "doc_id": r.payload.get("doc_id"),
            "chunk_index": r.payload.get("chunk_index"),
            "page_start": r.payload.get("page_start"),
            "title": r.payload.get("title"),
        })

    return matches


def build_prompt(question: str, chunks: List[Dict]) -> str:
    """
    Build the final prompt for LLM using retrieved chunks
    """
    context_blocks = []
    for c in chunks:
        block = f"[Doc: {c['title']}, Page: {c['page_start']}]\n{c['text']}\n"
        context_blocks.append(block)

    context = "\n---\n".join(context_blocks)

    prompt = f"""
You are a helpful AI assistant. 
Answer the question strictly using the context below. 
If the answer is not present in the context, say "I don't know".

Context:
{context}

Question: {question}

Answer:
""".strip()

    return prompt

