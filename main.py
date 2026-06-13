"""CLI demo: ingest sample docs, query the vector store, show top results."""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


def build_pipeline(persist_dir: str | None = None):
    from ingestion.chunker import RecursiveChunker
    from ingestion.embedder import SentenceTransformerEmbedder
    from ingestion.transformers import TextTransformer
    from pipeline.pipeline import IngestionPipeline
    from store.vector_store import VectorStore

    return IngestionPipeline(
        chunker=RecursiveChunker(chunk_size=512, chunk_overlap=64),
        embedder=SentenceTransformerEmbedder("all-MiniLM-L6-v2"),
        store=VectorStore(collection_name="demo", persist_directory=persist_dir),
        transformer=TextTransformer(),
    )


def cmd_ingest(args: argparse.Namespace) -> None:
    from ingestion.extractors import CSVExtractor, JSONExtractor

    pipeline = build_pipeline(args.persist)

    sources = list((DATA_DIR).glob("*.json")) + list((DATA_DIR).glob("*.csv"))
    if not sources:
        logger.error("No data files found in %s", DATA_DIR)
        sys.exit(1)

    for src in sources:
        logger.info("Ingesting %s", src.name)
        if src.suffix == ".json":
            extractor = JSONExtractor()
        else:
            extractor = CSVExtractor()
        result = pipeline.run(extractor.extract(str(src)))
        print(
            f"  {src.name}: {result.docs_processed} docs → "
            f"{result.chunks_created} chunks → "
            f"{result.vectors_upserted} vectors"
        )
        if not result.success:
            print(f"  Errors: {result.errors}")

    stats = pipeline.store.get_stats()
    print(f"\nCollection '{stats['collection']}': {stats['count']} total vectors")


def cmd_search(args: argparse.Namespace) -> None:
    from ingestion.embedder import SentenceTransformerEmbedder
    from store.vector_store import VectorStore

    store = VectorStore(collection_name="demo", persist_directory=args.persist)
    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")

    query_vec = embedder.embed([args.query])[0]
    results = store.search(query_vec, n_results=args.top_k)

    if not results:
        print("No results found. Have you run 'ingest' first?")
        return

    print(f"\nTop {len(results)} results for: \"{args.query}\"\n")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r.score:.3f}  doc={r.doc_id}")
        print(f"      {r.text[:200]}{'...' if len(r.text) > 200 else ''}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector ingestion demo")
    parser.add_argument("--persist", default=None, help="Directory for persistent ChromaDB storage")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Ingest all sample documents")

    search_p = sub.add_parser("search", help="Query the vector store")
    search_p.add_argument("query", help="Natural-language query string")
    search_p.add_argument("--top-k", type=int, default=3, help="Number of results to return")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "search":
        cmd_search(args)


if __name__ == "__main__":
    main()
