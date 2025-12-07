from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer
import numpy as np

from app.config import settings
from app.vector_db import ensure_collection


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and cache it.

    We use @lru_cache so that the model is loaded only on the first call.
    Later calls return the same model object.
    """
    model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)

    # Determine embedding dimension
    test_vec = model.encode("test", normalize_embeddings=True)
    dimension = len(test_vec)

    # Ensure Qdrant collection exists with correct dimension
    ensure_collection(dimension=dimension)

    return model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of texts into vectors using bge-m3.

    Returns a NumPy array of shape (len(texts), dimension).
    """
    model = get_embedding_model()

    # bge models often recommend normalizing embeddings for cosine similarity.
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.array(embeddings)

