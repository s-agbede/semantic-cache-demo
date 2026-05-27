from backend.app.hr_retriever import MarkdownHRRetriever


def test_retriever_returns_location_specific_chunks():
    retriever = MarkdownHRRetriever()
    indexed = retriever.index()
    assert indexed.indexed_chunks > 0

    chunks = retriever.retrieve("What is the EMEA vacation entitlement?", k=3)
    assert chunks
    assert any("EMEA" in chunk.heading or "EMEA" in chunk.text for chunk in chunks)


def test_retriever_returns_global_fallback_chunks():
    retriever = MarkdownHRRetriever()
    retriever.index()

    chunks = retriever.retrieve("What is the global default vacation policy?", k=3)
    assert chunks
    assert any("Global Default" in chunk.heading or "GLOBAL" in chunk.text for chunk in chunks)
