from pathlib import Path

from backend.app.hr_retriever import RedisVLHRRetriever


class FakeVectorizer:
    def embed_many(self, texts, batch_size=32):
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed(self, text):
        _ = text
        return [0.1, 0.2, 0.3]


class FakeIndex:
    def __init__(self):
        self.loaded = []

    def clear(self):
        self.loaded = []
        return 0

    def load(self, docs, id_field=None):
        _ = id_field
        self.loaded = list(docs)
        return [d.get("chunk_id", "") for d in self.loaded]

    def query(self, _query):
        return [
            {
                "chunk_id": "hr-chunk-0001",
                "heading": "Leave Policy",
                "text": "Annual leave details",
                "vector_distance": "0.2",
            },
            {
                "chunk_id": "hr-chunk-0002",
                "heading": "Sick Leave",
                "text": "Sick leave details",
                "vector_distance": "0.5",
            },
        ]

    def info(self):
        return {"num_docs": len(self.loaded)}


def test_redisvl_retriever_index_loads_chunk_documents(tmp_path, monkeypatch):
    src = tmp_path / "policies.md"
    src.write_text(
        "# Leave\nEmployees get annual leave and sick leave details.\n\n"
        "# Benefits\nHealth and wellness benefits overview.",
        encoding="utf-8",
    )

    retriever = RedisVLHRRetriever(
        source_path=str(src),
        chunk_size=120,
        overlap=20,
        embedding_dims=3,
    )
    fake_index = FakeIndex()
    retriever._index = fake_index
    retriever._vectorizer = FakeVectorizer()
    monkeypatch.setattr(retriever, "_ensure_clients", lambda: True)

    result = retriever.index()

    assert result.indexed_chunks > 0
    assert fake_index.loaded
    row = fake_index.loaded[0]
    assert row["chunk_id"].startswith("hr-chunk-")
    assert row["source"] == "hr_policies"
    assert isinstance(row["embedding"], bytes)


def test_redisvl_retriever_maps_distance_to_similarity(monkeypatch):
    retriever = RedisVLHRRetriever(source_path=str(Path("hr_policies.md")), embedding_dims=3)
    retriever._index = FakeIndex()
    retriever._vectorizer = FakeVectorizer()
    monkeypatch.setattr(retriever, "_ensure_clients", lambda: True)

    chunks = retriever.retrieve("vacation policy", k=2)

    assert len(chunks) == 2
    assert chunks[0].score == 0.8
    assert chunks[0].chunk_id == "hr-chunk-0001"
