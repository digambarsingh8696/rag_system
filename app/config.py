import os
from dotenv import load_dotenv

# Load variables from .env file into environment
load_dotenv()


class Settings:
    """
    Central place to store configuration.
    This makes it easy to change host, port, model names in one file.
    """

    # Qdrant settings
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))

    # Embedding model name (we'll use bge-m3)
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "BAAI/bge-m3"
    )

    # Collection name in Qdrant for our chunks
    QDRANT_COLLECTION_NAME: str = os.getenv(
        "QDRANT_COLLECTION_NAME", "document_chunks"
    )


# Create a global settings object we can import anywhere
settings = Settings()

