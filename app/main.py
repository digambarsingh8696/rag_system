from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import httpx

from app.schemas import EmbedRequest, EmbedResponse
from app.embeddings import embed_texts
from app.ingestion import index_pdf_document
from app.retrieval import search_similar_chunks, build_prompt

app = FastAPI(
    title="RAG System Backend",
    description="Open-source RAG backend with bge-m3 + Qdrant",
    version="0.1.0",
)


# Directory where uploaded documents will be stored
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "documents"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class AskRequest(BaseModel):
    question: str
    top_k: int = 5

@app.get("/health")
def health_check():
    """
    Simple health check endpoint.
    Use this to verify the API is running.
    """
    return {"status": "ok"}


@app.post("/ask")
async def ask_question(payload: AskRequest):
    """
    RAG Query:
    1. Embed question
    2. Search Qdrant for similar chunks
    3. Build prompt
    4. Call LLM (Ollama or local model)
    """

    # 1 & 2: retrieve context
    chunks = search_similar_chunks(payload.question, payload.top_k)

    # 3: build prompt for LLM
    prompt = build_prompt(payload.question, chunks)

    # 4: Call LLM (example: Ollama)
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "http://localhost:11434/api/generate",
            json={"model": "qwen2.5", "prompt": prompt}
        )

    answer = response.json().get("response", "")

    return {
        "question": payload.question,
        "answer": answer,
        "context_used": chunks
    }


@app.post("/embed", response_model=EmbedResponse)
def embed_endpoint(payload: EmbedRequest):
    """
    Temporary endpoint to test our embedding pipeline.

    - Takes a list of texts
    - Returns their embedding vectors
    """
    vectors = embed_texts(payload.texts)
    # Convert numpy array to Python list so FastAPI can serialize it to JSON
    return EmbedResponse(vectors=vectors.tolist())


@app.post("/upload_document")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document, index it into Qdrant, and return a doc_id.

    Steps:
    - Check file type (expect .pdf)
    - Save file to disk
    - Run indexing pipeline (extract -> chunk -> embed -> store in Qdrant)
    - Return generated doc_id to the client
    """
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save uploaded file to local storage
    file_path = UPLOAD_DIR / filename

    # If you want unique names, you can prefix with a UUID later
    contents = await file.read()
    file_path.write_bytes(contents)

    try:
        doc_id = index_pdf_document(str(file_path), title=filename)
    except Exception as e:
        # If indexing fails, we return an error with some info
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    return {
        "status": "indexed",
        "doc_id": doc_id,
        "filename": filename,
        "stored_path": str(file_path),
    }
