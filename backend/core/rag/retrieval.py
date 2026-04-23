import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from .config import QDRANT_COLLECTION, EMBED_MODEL

_embeddings = None
_vector_store = None
_retriever = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            encode_kwargs={"normalize_embeddings": False},
        )
    return _embeddings


def get_retriever():
    global _retriever, _vector_store

    if _retriever is not None:
        return _retriever

    # ✅ In-memory Qdrant (no Docker needed)
    client = QdrantClient(":memory:")

    # ✅ Create collection if not exists
    collections = [c.name for c in client.get_collections().collections]

    if QDRANT_COLLECTION not in collections:
        client.recreate_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=768,  # must match embedding model
                distance=Distance.COSINE,
            ),
        )

    embeddings = get_embeddings()

    _vector_store = QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
    )

    # ✅ ADD SAMPLE DATA (you were missing this completely)
    _vector_store.add_texts([
        "DevOps is a combination of development and operations.",
        "CI/CD pipelines automate software delivery.",
        "Docker is used for containerization.",
        "Kubernetes is used for orchestration of containers.",
    ])

    _retriever = _vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4},
    )

    return _retriever