"""Embedding generation — real sentence-transformers model and a fast stub for tests."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""

    def embed_chunks(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        texts = [c.text for c in chunks]
        vectors = self.embed(texts)
        return list(zip(chunks, vectors))


class SentenceTransformerEmbedder(Embedder):
    """Wraps a sentence-transformers model with batched inference."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers") from exc

        logger.info("Loading embedding model '%s'", model_name)
        self._model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [v.tolist() for v in vectors]


class RandomEmbedder(Embedder):
    """Deterministic stub that produces fixed-length pseudo-random vectors.

    Uses a hash of each text so the same input always produces the same vector.
    Suitable for unit tests that need embedding-shaped data without a real model.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib
        import struct

        result = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            # Repeat digest bytes to fill dimension floats (4 bytes each).
            needed = self.dimension * 4
            raw = (digest * (needed // len(digest) + 1))[:needed]
            floats = list(struct.unpack(f"{self.dimension}f", raw))
            norm = sum(x**2 for x in floats) ** 0.5 or 1.0
            result.append([x / norm for x in floats])
        return result
