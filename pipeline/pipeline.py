"""Orchestrates Extract → Transform → Chunk → Embed → Load."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

from ingestion.chunker import Chunk, RecursiveChunker
from ingestion.embedder import Embedder
from ingestion.extractors import RawDocument
from ingestion.transformers import TextTransformer
from store.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    docs_processed: int = 0
    chunks_created: int = 0
    vectors_upserted: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


class IngestionPipeline:
    """Wires together an extractor, transformer, chunker, embedder, and store.

    Usage::

        pipeline = IngestionPipeline(chunker=..., embedder=..., store=...)
        result = pipeline.run(extractor.extract("data/sample_docs.json"))
    """

    def __init__(
        self,
        chunker: RecursiveChunker,
        embedder: Embedder,
        store: VectorStore,
        transformer: TextTransformer | None = None,
    ):
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.transformer = transformer or TextTransformer()

    def run(self, documents: Iterator[RawDocument]) -> PipelineResult:
        result = PipelineResult()

        for doc in documents:
            try:
                result.docs_processed += 1
                cleaned = self.transformer.transform(doc)
                chunks = self.chunker.chunk(cleaned.content, doc_id=doc.id, metadata={"doc_id": doc.id, **doc.metadata})

                if not chunks:
                    logger.warning("Doc '%s' produced no chunks after cleaning", doc.id)
                    continue

                result.chunks_created += len(chunks)
                self._upsert_chunks(chunks)
                result.vectors_upserted += len(chunks)

            except Exception as exc:  # noqa: BLE001
                msg = f"Failed to process doc '{doc.id}': {exc}"
                logger.error(msg)
                result.errors.append(msg)

        logger.info(
            "Pipeline complete — docs=%d chunks=%d upserted=%d errors=%d",
            result.docs_processed,
            result.chunks_created,
            result.vectors_upserted,
            len(result.errors),
        )
        return result

    def _upsert_chunks(self, chunks: list[Chunk]) -> None:
        paired = self.embedder.embed_chunks(chunks)
        self.store.upsert(
            ids=[c.id for c, _ in paired],
            embeddings=[vec for _, vec in paired],
            documents=[c.text for c, _ in paired],
            metadatas=[c.metadata for c, _ in paired],
        )
