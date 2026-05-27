from __future__ import annotations

"""RAG retrievers for HR policy grounding.

This module provides two retriever implementations:
- ``RedisVLHRRetriever``: production-like vector retrieval using RedisVL + OpenAI embeddings.
- ``MarkdownHRRetriever``: pure in-memory lexical fallback for deterministic local dev/tests.

RedisVL references for students:
- SearchIndex basics: https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- VectorQuery usage: https://docs.redisvl.com/en/latest/
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import re
from typing import Any

from .config import settings

try:
    from redisvl.index import SearchIndex
    from redisvl.query import VectorQuery
    from redisvl.redis.utils import array_to_buffer
    from redisvl.utils.vectorize import OpenAITextVectorizer
except Exception:  # pragma: no cover
    SearchIndex = None
    VectorQuery = None
    OpenAITextVectorizer = None
    array_to_buffer = None

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    heading: str
    text: str
    score: float


@dataclass
class RetrieverIndexResult:
    indexed_chunks: int
    source_path: str
    last_indexed_at: datetime | None


@dataclass
class RetrieverStatus:
    backend: str
    indexed_chunks: int
    source_path: str
    last_indexed_at: datetime | None


@dataclass
class HRRetriever:
    """Common interface so service code can swap retriever backends cleanly."""

    def index(self) -> RetrieverIndexResult:
        raise NotImplementedError

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        raise NotImplementedError

    def status(self) -> RetrieverStatus:
        raise NotImplementedError


@dataclass
class NoopHRRetriever(HRRetriever):
    """No-op retriever used when RAG is disabled."""

    source_path: str = field(default_factory=lambda: settings.hr_policies_path)

    def index(self) -> RetrieverIndexResult:
        return RetrieverIndexResult(indexed_chunks=0, source_path=self.source_path, last_indexed_at=None)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        _ = (query, k)
        return []

    def status(self) -> RetrieverStatus:
        return RetrieverStatus(
            backend="noop",
            indexed_chunks=0,
            source_path=self.source_path,
            last_indexed_at=None,
        )


@dataclass
class RedisVLHRRetriever(HRRetriever):
    """RedisVL vector retriever over ``hr_policies.md`` chunks."""

    source_path: str = field(default_factory=lambda: settings.hr_policies_path)
    chunk_size: int = field(default_factory=lambda: settings.hr_rag_chunk_size)
    overlap: int = field(default_factory=lambda: settings.hr_rag_chunk_overlap)
    index_name: str = field(default_factory=lambda: settings.hr_rag_index_name)
    index_prefix: str = field(default_factory=lambda: settings.hr_rag_index_prefix)
    embedding_model: str = field(default_factory=lambda: settings.embedding_model)
    embedding_dims: int = field(default_factory=lambda: settings.hr_rag_embedding_dims)
    _index: Any | None = None
    _vectorizer: Any | None = None
    _indexed_chunks: int = 0
    _last_indexed_at: datetime | None = None
    _init_error: str | None = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _chunk_markdown(self, content: str) -> list[tuple[str, str]]:
        # Heading-aware chunking keeps retrieval context readable in the live activity panel.
        sections: list[tuple[str, str]] = []
        current_heading = "General"
        current_lines: list[str] = []

        for raw_line in content.splitlines():
            line = raw_line.rstrip()
            if line.strip().startswith("#"):
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines).strip()))
                    current_lines = []
                current_heading = line.strip().lstrip("#").strip() or "General"
                continue
            current_lines.append(line)

        if current_lines:
            sections.append((current_heading, "\n".join(current_lines).strip()))

        chunks: list[tuple[str, str]] = []
        for heading, text in sections:
            if not text:
                continue
            cleaned = re.sub(r"\s+", " ", text).strip()
            if len(cleaned) <= self.chunk_size:
                chunks.append((heading, cleaned))
                continue

            step = max(64, self.chunk_size - self.overlap)
            start = 0
            while start < len(cleaned):
                part = cleaned[start : start + self.chunk_size].strip()
                if part:
                    chunks.append((heading, part))
                if start + self.chunk_size >= len(cleaned):
                    break
                start += step

        return chunks

    def _schema_dict(self) -> dict[str, Any]:
        # RedisVL index schema mirroring a minimal RAG collection:
        # metadata fields + vector field for ANN search.
        return {
            "index": {
                "name": self.index_name,
                "prefix": self.index_prefix,
                "storage_type": "hash",
            },
            "fields": [
                {"name": "chunk_id", "type": "tag"},
                {"name": "heading", "type": "text"},
                {"name": "text", "type": "text"},
                {"name": "source", "type": "tag"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "algorithm": "hnsw",
                        "dims": self.embedding_dims,
                        "distance_metric": "cosine",
                        "datatype": "float32",
                    },
                },
            ],
        }

    def _ensure_clients(self) -> bool:
        if self._index is not None and self._vectorizer is not None:
            return True
        if not settings.use_redisvl:
            self._init_error = "USE_REDISVL=false"
            return False
        if not settings.openai_api_key:
            self._init_error = "OPENAI_API_KEY missing"
            return False
        if SearchIndex is None or VectorQuery is None or OpenAITextVectorizer is None or array_to_buffer is None:
            self._init_error = "redisvl dependencies unavailable"
            return False
        try:
            # OpenAITextVectorizer is the canonical RedisVL vectorizer for OpenAI embeddings.
            self._vectorizer = OpenAITextVectorizer(
                model=self.embedding_model,
                api_config={"api_key": settings.openai_api_key},
                dtype="float32",
            )
            self._index = SearchIndex.from_dict(
                self._schema_dict(),
                redis_url=settings.redis_url,
            )
            self._index.create(overwrite=False)
            self._init_error = None
            return True
        except Exception as exc:  # pragma: no cover
            self._index = None
            self._vectorizer = None
            self._init_error = str(exc)
            logger.exception("rag_retriever_init_failed")
            return False

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        # For cosine distance in Redis, lower is better, often in [0, 2].
        sim = 1.0 - distance
        return max(0.0, min(1.0, sim))

    def index(self) -> RetrieverIndexResult:
        path = Path(self.source_path)
        if not path.exists():
            self._indexed_chunks = 0
            self._last_indexed_at = None
            return RetrieverIndexResult(indexed_chunks=0, source_path=str(path), last_indexed_at=None)

        if not self._ensure_clients():
            return RetrieverIndexResult(
                indexed_chunks=0,
                source_path=str(path),
                last_indexed_at=self._last_indexed_at,
            )

        content = path.read_text(encoding="utf-8")
        chunks = self._chunk_markdown(content)
        if not chunks:
            self._indexed_chunks = 0
            self._last_indexed_at = datetime.now(timezone.utc)
            try:
                self._index.clear()
            except Exception:
                logger.exception("rag_index_clear_failed")
            return RetrieverIndexResult(
                indexed_chunks=0,
                source_path=str(path),
                last_indexed_at=self._last_indexed_at,
            )

        try:
            texts = [text for _, text in chunks]
            vectors = self._vectorizer.embed_many(texts, batch_size=32)
            docs = [
                {
                    "chunk_id": f"hr-chunk-{idx:04d}",
                    "heading": heading,
                    "text": text,
                    "source": "hr_policies",
                    "embedding": array_to_buffer(vector, dtype="float32"),
                }
                for idx, ((heading, text), vector) in enumerate(zip(chunks, vectors), start=1)
            ]

            # Rebuild index schema on each reindex so embedding model/dimension changes are applied.
            # Some tests/fakes may not expose `create`, so fall back to clear+load.
            create_fn = getattr(self._index, "create", None)
            if callable(create_fn):
                create_fn(overwrite=True)
            else:
                clear_fn = getattr(self._index, "clear", None)
                if callable(clear_fn):
                    clear_fn()
            self._index.load(docs, id_field="chunk_id")
            self._indexed_chunks = len(docs)
            self._last_indexed_at = datetime.now(timezone.utc)
        except Exception:
            logger.exception("rag_index_failed")
            self._indexed_chunks = 0
            self._last_indexed_at = datetime.now(timezone.utc)

        return RetrieverIndexResult(
            indexed_chunks=self._indexed_chunks,
            source_path=str(path),
            last_indexed_at=self._last_indexed_at,
        )

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        if not self._ensure_clients():
            return []
        if k <= 0:
            k = 1

        try:
            # Query embedding + VectorQuery is the standard RedisVL retrieval pattern.
            query_vector = self._vectorizer.embed(query)
            vector_query = VectorQuery(
                vector=array_to_buffer(query_vector, dtype="float32"),
                vector_field_name="embedding",
                return_fields=["chunk_id", "heading", "text", "vector_distance"],
                num_results=k,
                return_score=True,
                dtype="float32",
            )
            results = self._index.query(vector_query)
        except Exception:
            logger.exception("rag_retrieve_failed")
            return []

        chunks: list[RetrievedChunk] = []
        for row in results:
            distance_raw = row.get("vector_distance", 1.0)
            try:
                distance = float(distance_raw)
            except Exception:
                distance = 1.0
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(row.get("chunk_id", "")),
                    heading=str(row.get("heading", "General")),
                    text=str(row.get("text", "")),
                    score=round(self._distance_to_similarity(distance), 4),
                )
            )
        return chunks

    def status(self) -> RetrieverStatus:
        backend = "redisvl_vector"
        if not settings.use_redisvl:
            backend = "redisvl_disabled"
        elif self._init_error:
            backend = "redisvl_unavailable"

        indexed_chunks = self._indexed_chunks
        if self._index is not None:
            try:
                info = self._index.info()
                indexed_chunks = int(info.get("num_docs", indexed_chunks))
            except Exception:
                pass

        return RetrieverStatus(
            backend=backend,
            indexed_chunks=indexed_chunks,
            source_path=self.source_path,
            last_indexed_at=self._last_indexed_at,
        )


@dataclass
class MarkdownHRRetriever(HRRetriever):
    """Lexical fallback retriever (no Redis/OpenAI dependency)."""

    source_path: str = field(default_factory=lambda: settings.hr_policies_path)
    chunk_size: int = field(default_factory=lambda: settings.hr_rag_chunk_size)
    overlap: int = field(default_factory=lambda: settings.hr_rag_chunk_overlap)
    _rows: list[dict] = field(default_factory=list)
    _last_indexed_at: datetime | None = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _counts(self, text: str) -> dict[str, float]:
        bag: dict[str, float] = {}
        for token in self._tokenize(text):
            bag[token] = bag.get(token, 0.0) + 1.0
        return bag

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        shared = set(a.keys()) & set(b.keys())
        if not shared:
            return 0.0
        dot = sum(a[t] * b[t] for t in shared)
        na = math.sqrt(sum(v * v for v in a.values())) or 1.0
        nb = math.sqrt(sum(v * v for v in b.values())) or 1.0
        return max(0.0, min(1.0, dot / (na * nb)))

    def _chunk_markdown(self, content: str) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        current_heading = "General"
        current_lines: list[str] = []

        for raw_line in content.splitlines():
            line = raw_line.rstrip()
            if line.strip().startswith("#"):
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines).strip()))
                    current_lines = []
                current_heading = line.strip().lstrip("#").strip() or "General"
                continue
            current_lines.append(line)

        if current_lines:
            sections.append((current_heading, "\n".join(current_lines).strip()))

        chunks: list[tuple[str, str]] = []
        for heading, text in sections:
            if not text:
                continue
            cleaned = re.sub(r"\s+", " ", text).strip()
            if len(cleaned) <= self.chunk_size:
                chunks.append((heading, cleaned))
                continue

            step = max(64, self.chunk_size - self.overlap)
            start = 0
            while start < len(cleaned):
                part = cleaned[start : start + self.chunk_size].strip()
                if part:
                    chunks.append((heading, part))
                if start + self.chunk_size >= len(cleaned):
                    break
                start += step
        return chunks

    def index(self) -> RetrieverIndexResult:
        path = Path(self.source_path)
        if not path.exists():
            self._rows = []
            self._last_indexed_at = None
            return RetrieverIndexResult(indexed_chunks=0, source_path=str(path), last_indexed_at=None)

        content = path.read_text(encoding="utf-8")
        chunks = self._chunk_markdown(content)
        self._rows = [
            {
                "chunk_id": f"hr-chunk-{idx:04d}",
                "heading": heading,
                "text": text,
                "counts": self._counts(text),
            }
            for idx, (heading, text) in enumerate(chunks, start=1)
        ]
        self._last_indexed_at = datetime.now(timezone.utc)
        return RetrieverIndexResult(
            indexed_chunks=len(self._rows),
            source_path=str(path),
            last_indexed_at=self._last_indexed_at,
        )

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        if not self._rows:
            return []
        query_counts = self._counts(query)
        scored: list[tuple[float, dict]] = []
        for row in self._rows:
            score = self._cosine(query_counts, row["counts"])
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[: max(1, k)]
        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                heading=row["heading"],
                text=row["text"],
                score=round(score, 4),
            )
            for score, row in top
        ]

    def status(self) -> RetrieverStatus:
        return RetrieverStatus(
            backend="markdown_memory",
            indexed_chunks=len(self._rows),
            source_path=self.source_path,
            last_indexed_at=self._last_indexed_at,
        )
