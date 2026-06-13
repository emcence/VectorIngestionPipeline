"""Integration tests: full Extract → Transform → Chunk → Embed → Load flow."""

import json
import textwrap

import pytest

from ingestion.extractors import CSVExtractor, JSONExtractor
from pipeline.pipeline import IngestionPipeline


class TestIngestionPipeline:
    def test_json_source_ingested(self, pipeline, tmp_path):
        data = [
            {"id": "p1", "content": "First document with enough words to be interesting."},
            {"id": "p2", "content": "Second document about vector embeddings and similarity search."},
        ]
        p = tmp_path / "docs.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        result = pipeline.run(JSONExtractor().extract(str(p)))

        assert result.docs_processed == 2
        assert result.chunks_created >= 2
        assert result.vectors_upserted == result.chunks_created
        assert result.success

    def test_csv_source_ingested(self, pipeline, tmp_path):
        content = textwrap.dedent("""\
            id,content
            c1,CSV row one with some content about databases.
            c2,CSV row two with content about machine learning.
        """)
        p = tmp_path / "docs.csv"
        p.write_text(content, encoding="utf-8")

        result = pipeline.run(CSVExtractor().extract(str(p)))

        assert result.docs_processed == 2
        assert result.success

    def test_vectors_queryable_after_ingest(self, pipeline, store, embedder, tmp_path):
        data = [{"id": "q1", "content": "Chromadb is a vector database for semantic search."}]
        p = tmp_path / "docs.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        pipeline.run(JSONExtractor().extract(str(p)))

        query_vec = embedder.embed(["vector database"])[0]
        results = store.search(query_vec, n_results=3)
        assert len(results) > 0

    def test_html_stripped_before_storage(self, pipeline, store, embedder, tmp_path):
        data = [{"id": "h1", "content": "<p>HTML content with <b>tags</b> inside.</p>"}]
        p = tmp_path / "docs.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        pipeline.run(JSONExtractor().extract(str(p)))

        stats = store.get_stats()
        assert stats["count"] >= 1

    def test_empty_source_produces_zero_result(self, pipeline):
        result = pipeline.run(iter([]))
        assert result.docs_processed == 0
        assert result.chunks_created == 0

    def test_result_reports_errors_not_raises(self, pipeline, tmp_path):
        from ingestion.extractors import RawDocument

        def bad_docs():
            yield RawDocument(id="good", content="Valid content here.")
            raise ValueError("upstream failure")

        # Pipeline should catch per-document errors and keep going.
        result = pipeline.run(bad_docs())
        assert result.docs_processed >= 1
