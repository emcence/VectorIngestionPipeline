"""ChromaDB-backed vector store with upsert, search, delete, and stats."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: dict


class VectorStore:
    """Manages a ChromaDB collection: upsert, similarity search, delete, and stats.

    Connection priority:
      1. ``host`` / ``port`` → HTTP client (remote server, e.g. compose service)
      2. ``persist_directory`` → embedded persistent client
      3. Neither → in-memory ephemeral client (tests / quick experiments)

    Environment variables ``CHROMA_HOST`` and ``CHROMA_PORT`` are read when the
    corresponding constructor arguments are not supplied, so the same code works
    locally (ephemeral) and inside the compose stack (HTTP) without changes.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ):
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError("Install chromadb: pip install chromadb") from exc

        resolved_host = host or os.environ.get("CHROMA_HOST")
        resolved_port = port or int(os.environ.get("CHROMA_PORT", "8000"))

        if resolved_host:
            self._client = chromadb.HttpClient(host=resolved_host, port=resolved_port)
            logger.info("Connected to ChromaDB server at %s:%s", resolved_host, resolved_port)
        elif persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
            logger.info("Using persistent ChromaDB at '%s'", persist_directory)
        else:
            self._client = chromadb.EphemeralClient()
            logger.info("Using in-memory ChromaDB")

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Connected to collection '%s'", collection_name)

    @classmethod
    def from_env(cls, collection_name: str = "documents") -> "VectorStore":
        """Construct a store purely from environment variables.

        Set ``CHROMA_HOST`` + ``CHROMA_PORT`` for a remote server, or
        ``CHROMA_PERSIST_DIR`` for a local persistent store.
        Falls back to an ephemeral in-memory store when nothing is set.
        """
        return cls(
            collection_name=collection_name,
            persist_directory=os.environ.get("CHROMA_PERSIST_DIR"),
        )

    # -- write -----------------------------------------------------------------

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add or update records. Existing ids are overwritten."""
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas or [{} for _ in ids],
        )
        logger.debug("Upserted %d vectors", len(ids))

    def delete_by_doc(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": doc_id})
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info("Deleted %d chunks for doc '%s'", len(results["ids"]), doc_id)

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._collection.delete(ids=ids)

    # -- read ------------------------------------------------------------------

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict | None = None,
    ) -> list[SearchResult]:
        """Return the n_results most similar chunks to the query embedding."""
        kwargs: dict = {"query_embeddings": [query_embedding], "n_results": n_results, "include": ["documents", "metadatas", "distances"]}
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results = []
        for chunk_id, doc, meta, dist in zip(
            raw["ids"][0],
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        ):
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    doc_id=meta.get("doc_id", ""),
                    text=doc,
                    score=1.0 - dist,  # cosine distance → similarity
                    metadata=meta,
                )
            )
        return results

    def get_stats(self) -> dict:
        return {
            "collection": self._collection.name,
            "count": self._collection.count(),
        }

    def reset(self) -> None:
        """Delete all vectors from the collection."""
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Collection '%s' reset", self._collection.name)
