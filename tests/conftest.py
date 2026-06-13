"""Shared fixtures — all tests use the fast RandomEmbedder and in-memory ChromaDB."""

import pytest

from ingestion.chunker import RecursiveChunker
from ingestion.embedder import RandomEmbedder
from ingestion.transformers import TextTransformer
from pipeline.pipeline import IngestionPipeline
from store.vector_store import VectorStore


@pytest.fixture()
def embedder():
    return RandomEmbedder(dimension=64)


@pytest.fixture()
def chunker():
    return RecursiveChunker(chunk_size=200, chunk_overlap=30)


@pytest.fixture()
def store():
    return VectorStore(collection_name="test_collection")


@pytest.fixture()
def pipeline(chunker, embedder, store):
    return IngestionPipeline(
        chunker=chunker,
        embedder=embedder,
        store=store,
        transformer=TextTransformer(),
    )


SAMPLE_TEXT = (
    "Vector databases enable semantic search by storing high-dimensional embeddings. "
    "They support similarity queries using cosine distance or dot product. "
    "Unlike relational databases, they excel at approximate nearest-neighbour lookup. "
    "Popular implementations include ChromaDB, Pinecone, Weaviate, and Milvus."
)
