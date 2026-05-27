from types import SimpleNamespace

from backend.app.service import DemoService


def _chunk(chunk_id: str, heading: str, text: str, score: float):
    return SimpleNamespace(chunk_id=chunk_id, heading=heading, text=text, score=score)


def test_select_chunks_prefers_user_location_then_global():
    chunks = [
        _chunk("1", "APAC Leave Entitlements", "Vacation: 18 days", 0.91),
        _chunk("2", "LATAM Leave Entitlements", "Vacation: 20 days", 0.90),
        _chunk("3", "EMEA Leave Entitlements", "Vacation: 25 days", 0.89),
        _chunk(
            "4",
            "Global Default Leave Entitlements (Fallback)",
            "Vacation: 20 days when location unknown",
            0.88,
        ),
    ]

    selected = DemoService._select_chunks_for_location(chunks, location="EMEA", k=3)
    ids = [c.chunk_id for c in selected]

    assert "3" in ids  # EMEA chunk
    assert "4" in ids  # global fallback chunk
    assert "1" not in ids and "2" not in ids  # unrelated regions excluded when target exists


def test_select_chunks_without_location_match_uses_global_then_backfills():
    chunks = [
        _chunk("1", "APAC Leave Entitlements", "Vacation: 18 days", 0.91),
        _chunk("2", "LATAM Leave Entitlements", "Vacation: 20 days", 0.90),
        _chunk("3", "Global Leave Principles", "Manager approval required", 0.80),
    ]

    selected = DemoService._select_chunks_for_location(chunks, location="EMEA", k=2)
    ids = [c.chunk_id for c in selected]

    assert "3" in ids
    assert len(selected) == 2
