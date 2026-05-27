from __future__ import annotations

"""Loader for curated FAQ seed data from ``sample_faqs.py``.

The workshop keeps FAQ data as plain Python tuples to make curation easy:
``sample_faqs = [(question, answer), ...]``.
This loader normalizes those rows into typed ``FAQEntry`` models.
"""

from dataclasses import dataclass
from importlib import util as importlib_util
from pathlib import Path

from .models import FAQEntry, FAQResponseVariant


@dataclass
class HRFAQLoader:
    dataset_path: Path | None = None

    @staticmethod
    def _default_path() -> Path:
        return Path(__file__).resolve().parents[2] / "sample_faqs.py"

    def _load_pairs(self) -> list[tuple[str, str]]:
        # Dynamic import keeps FAQ editing simple for students (no extra serialization layer).
        path = self.dataset_path or self._default_path()
        spec = importlib_util.spec_from_file_location("sample_faqs_module", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import sample FAQs from {path}")
        module = importlib_util.module_from_spec(spec)
        spec.loader.exec_module(module)

        rows = getattr(module, "sample_faqs", None)
        if not isinstance(rows, list):
            raise RuntimeError("sample_faqs.py must define a list named `sample_faqs`.")

        parsed: list[tuple[str, str]] = []
        for index, row in enumerate(rows):
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                raise RuntimeError(f"Invalid sample FAQ row at index {index}: expected (question, answer).")
            question = str(row[0]).strip()
            answer = str(row[1]).strip()
            if not question or not answer:
                continue
            parsed.append((question, answer))
        return parsed

    def entries(self) -> list[FAQEntry]:
        pairs = self._load_pairs()
        entries: list[FAQEntry] = []
        for i, (question, answer) in enumerate(pairs, start=1):
            entries.append(
                FAQEntry(
                    faq_id=f"HR-FAQ-{i:03d}",
                    question_canonical=question,
                    question_variants=[],
                    responses=[FAQResponseVariant(answer=answer, filters={}, is_default=True)],
                )
            )
        return entries

    def list_entries(self) -> list[dict]:
        return [entry.model_dump(mode="json") for entry in self.entries()]
