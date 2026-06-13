import pytest

from ingestion.embedder import RandomEmbedder
from store.vector_store import VectorStore


@pytest.fixture()
def store():
    return VectorStore(collection_name="test_vs")


@pytest.fixture()
def emb():
    return RandomEmbedder(dimension=64)


def _make_vectors(emb, texts):
    return emb.embed(texts)


class TestVectorStoreUpsert:
    def test_upsert_and_count(self, store, emb):
        vecs = _make_vectors(emb, ["doc one", "doc two"])
        store.upsert(ids=["id1", "id2"], embeddings=vecs, documents=["doc one", "doc two"])
        assert store.get_stats()["count"] == 2

    def test_upsert_idempotent(self, store, emb):
        vecs = _make_vectors(emb, ["text"])
        store.upsert(ids=["id_x"], embeddings=vecs, documents=["text"])
        store.upsert(ids=["id_x"], embeddings=vecs, documents=["text updated"])
        assert store.get_stats()["count"] == 1

    def test_empty_upsert_is_noop(self, store):
        store.upsert(ids=[], embeddings=[], documents=[])
        assert store.get_stats()["count"] == 0


class TestVectorStoreSearch:
    def test_search_returns_results(self, store, emb):
        texts = ["alpha content", "beta content", "gamma content"]
        vecs = _make_vectors(emb, texts)
        store.upsert(ids=["a", "b", "c"], embeddings=vecs, documents=texts)

        query_vec = _make_vectors(emb, ["alpha content"])[0]
        results = store.search(query_vec, n_results=2)
        assert len(results) == 2

    def test_search_score_between_zero_and_one(self, store, emb):
        vecs = _make_vectors(emb, ["some text"])
        store.upsert(ids=["s1"], embeddings=vecs, documents=["some text"])

        query_vec = _make_vectors(emb, ["some text"])[0]
        results = store.search(query_vec, n_results=1)
        assert 0.0 <= results[0].score <= 1.0 + 1e-6

    def test_search_with_metadata_filter(self, store, emb):
        vecs = _make_vectors(emb, ["tech doc", "news doc"])
        store.upsert(
            ids=["t1", "n1"],
            embeddings=vecs,
            documents=["tech doc", "news doc"],
            metadatas=[{"category": "tech", "doc_id": "t1"}, {"category": "news", "doc_id": "n1"}],
        )
        query_vec = _make_vectors(emb, ["doc"])[0]
        results = store.search(query_vec, n_results=5, where={"category": "tech"})
        assert all(r.metadata["category"] == "tech" for r in results)


class TestVectorStoreDelete:
    def test_delete_by_doc(self, store, emb):
        vecs = _make_vectors(emb, ["chunk a", "chunk b"])
        store.upsert(
            ids=["d1__c0", "d1__c1"],
            embeddings=vecs,
            documents=["chunk a", "chunk b"],
            metadatas=[{"doc_id": "d1"}, {"doc_id": "d1"}],
        )
        assert store.get_stats()["count"] == 2
        store.delete_by_doc("d1")
        assert store.get_stats()["count"] == 0

    def test_reset_clears_all(self, store, emb):
        vecs = _make_vectors(emb, ["data"])
        store.upsert(ids=["z1"], embeddings=vecs, documents=["data"])
        store.reset()
        assert store.get_stats()["count"] == 0
