from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from app.config import settings


_qdrant_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """
    Singleton-style accessor for Qdrant client.
    We don't want to create a new client on every request.
    """
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
        )
    return _qdrant_client


def ensure_collection(dimension: int) -> None:
    """
    Make sure our Qdrant collection exists.
    If it doesn't, create it with the given vector dimension.

    We call this once after loading the embedding model
    (because only then we know the vector size).
    """
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION_NAME

    collections = client.get_collections().collections
    existing_names = {c.name for c in collections}

    if collection_name in existing_names:
        # Collection already exists, nothing to do
        return

    # Create a new collection for our document chunks
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=dimension,      # vector dimension (embedding size)
            distance=Distance.COSINE,  # similarity metric
        ),
    )

