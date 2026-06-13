import pytest

from ingestion.chunker import Chunk
from ingestion.embedder import RandomEmbedder


@pytest.fixture()
def emb():
    return RandomEmbedder(dimension=64)


class TestRandomEmbedder:
    def test_output_length_matches_dimension(self, emb):
        vectors = emb.embed(["hello world"])
        assert len(vectors[0]) == 64

    def test_batch_returns_one_vector_per_text(self, emb):
        texts = ["a", "b", "c"]
        vectors = emb.embed(texts)
        assert len(vectors) == 3

    def test_vectors_are_normalised(self, emb):
        vectors = emb.embed(["unit vector test"])
        norm = sum(x**2 for x in vectors[0]) ** 0.5
        assert abs(norm - 1.0) < 1e-5

    def test_same_text_same_vector(self, emb):
        v1 = emb.embed(["deterministic"])
        v2 = emb.embed(["deterministic"])
        assert v1 == v2

    def test_different_texts_different_vectors(self, emb):
        v1 = emb.embed(["apple"])
        v2 = emb.embed(["orange"])
        assert v1 != v2

    def test_embed_chunks_pairs_chunk_with_vector(self, emb):
        chunks = [
            Chunk(id="c1", text="first", doc_id="d1", chunk_index=0),
            Chunk(id="c2", text="second", doc_id="d1", chunk_index=1),
        ]
        paired = emb.embed_chunks(chunks)
        assert len(paired) == 2
        assert paired[0][0].id == "c1"
        assert len(paired[0][1]) == 64
