import pytest

from ingestion.chunker import RecursiveChunker


@pytest.fixture()
def chunker():
    return RecursiveChunker(chunk_size=100, chunk_overlap=20)


class TestRecursiveChunker:
    def test_short_text_is_single_chunk(self, chunker):
        chunks = chunker.chunk("Short text.", doc_id="d1")
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."

    def test_long_text_produces_multiple_chunks(self, chunker):
        long = " ".join(["word"] * 200)
        chunks = chunker.chunk(long, doc_id="d2")
        assert len(chunks) > 1

    def test_chunk_ids_are_unique(self, chunker):
        long = " ".join(["word"] * 200)
        chunks = chunker.chunk(long, doc_id="d3")
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_index_sequential(self, chunker):
        long = " ".join(["word"] * 200)
        chunks = chunker.chunk(long, doc_id="d4")
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_doc_id_propagated(self, chunker):
        chunks = chunker.chunk("Some text here.", doc_id="my_doc")
        assert all(c.doc_id == "my_doc" for c in chunks)

    def test_metadata_propagated(self, chunker):
        chunks = chunker.chunk("Some text here.", doc_id="d5", metadata={"source": "blog"})
        assert all(c.metadata["source"] == "blog" for c in chunks)

    def test_no_empty_chunks(self, chunker):
        text = "Line one.\n\nLine two.\n\nLine three."
        chunks = chunker.chunk(text, doc_id="d6")
        assert all(c.text.strip() for c in chunks)

    def test_overlap_raises_on_invalid_config(self):
        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=50, chunk_overlap=50)

    def test_respects_paragraph_boundaries(self):
        c = RecursiveChunker(chunk_size=80, chunk_overlap=10)
        text = "First paragraph content here.\n\nSecond paragraph content here."
        chunks = c.chunk(text, doc_id="d7")
        assert any("First" in ch.text for ch in chunks)
        assert any("Second" in ch.text for ch in chunks)
