from __future__ import annotations

"""Semantic cache adapter layer.

Primary behavior:
- Require RedisVL semantic cache for runtime lookups.
- Keep an in-memory mirror for provenance and metadata-filtered rows.
- Provide semantic similarity utilities for workshop experimentation.

RedisVL references for students:
- Getting started: https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- Semantic cache: https://docs.redisvl.com/en/latest/
"""

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from .config import settings

try:
    # RedisVL dependencies are required for runtime operation.
    from redisvl.extensions.cache.llm.semantic import SemanticCache as RedisVLSemanticCache
    from redisvl.utils.vectorize import OpenAITextVectorizer
except Exception:  # pragma: no cover
    RedisVLSemanticCache = None
    OpenAITextVectorizer = None

logger = logging.getLogger(__name__)
SIMILARITY_EMBEDDING_MODEL_OPTIONS = (
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
)


@dataclass
class CacheMatch:
    hit: bool
    answer: str | None = None
    similarity: float = 0.0
    provenance: dict[str, Any] | None = None


class SemanticCacheAdapter:
    """Unified cache API used by the service layer.

    ``SemanticCacheAdapter`` expects RedisVL to be available and configured.
    In-memory rows are used for provenance and metadata-filtered cache entries.
    """

    def __init__(self) -> None:
        # Canonical in-memory rows used for provenance and metadata-filtered matching.
        self._memory_store: list[dict[str, Any]] = []
        # RedisVL SemanticCache client (set when RedisVL is successfully initialized).
        self._redis_cache: Any | None = None
        # Default embedding vectorizer used by RedisVL cache and similarity endpoint.
        self._vectorizer: Any | None = None
        # Active backend mode shown in admin status (`redisvl`).
        self._backend_mode: str = "redisvl"
        # Human-readable initialization state.
        self._backend_reason: str | None = None
        # Per-model vectorizer cache for the semantic similarity playground.
        self._similarity_vectorizers: dict[str, Any] = {}
        # Small embedding memoization cache keyed by (model_name, text).
        self._embedding_cache: dict[tuple[str, str], list[float]] = {}
        # Similarity threshold used for cache hit acceptance.
        self._threshold = settings.cache_similarity_threshold
        self._init_redisvl()

    def _init_redisvl(self) -> None:
        """Initialize RedisVL semantic cache + vectorizer.

        RedisVL ``SemanticCache`` uses distance threshold, so we translate:
            similarity_threshold -> distance_threshold = 1 - similarity_threshold
        """
        self._redis_cache = None
        self._vectorizer = None
        self._backend_mode = "redisvl"
        self._backend_reason = None
        if not settings.use_redisvl:
            raise RuntimeError("RedisVL is required. Set USE_REDISVL=true.")
        if RedisVLSemanticCache is None or OpenAITextVectorizer is None:
            raise RuntimeError("RedisVL dependencies are required but unavailable.")
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for RedisVL vectorization.")
        try:
            vectorizer = self._build_default_vectorizer()
            self._redis_cache = RedisVLSemanticCache(
                name=settings.redisvl_cache_name,
                redis_url=settings.redis_url,
                distance_threshold=1 - self._threshold,
                vectorizer=vectorizer,
            )
            self._vectorizer = vectorizer
            logger.info("redisvl_initialized cache_name=%s", settings.redisvl_cache_name)
        except Exception as exc:
            logger.exception("redisvl_init_failed")
            raise RuntimeError(f"RedisVL initialization failed: {exc}") from exc

    @staticmethod
    def _build_default_vectorizer() -> Any:
        """Build default OpenAI vectorizer for RedisVL."""
        try:
            return OpenAITextVectorizer(
                model=settings.embedding_model,
                api_config={"api_key": settings.openai_api_key},
            )
        except Exception as exc:
            logger.exception("default_vectorizer_init_failed")
            raise RuntimeError(f"Failed to initialize OpenAITextVectorizer: {exc}") from exc

    def init(self, *, similarity_threshold: float | None = None) -> None:
        """Reinitialize cache backend and optionally update similarity threshold."""
        if similarity_threshold is not None:
            self._threshold = max(0.0, min(1.0, float(similarity_threshold)))
        self._init_redisvl()

    def status(self) -> dict[str, Any]:
        """Return current cache backend/status details for admin diagnostics."""
        return {
            "backend": self._backend_mode,
            "reason": self._backend_reason,
            "similarity_threshold": self._threshold,
            "cache_name": settings.redisvl_cache_name,
            "redis_url": settings.redis_url,
            "use_redisvl": settings.use_redisvl,
        }

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _expires_at_for_origin(self, origin: str) -> datetime | None:
        # Long-lived curated cache rows, shorter-lived live-generated rows.
        if origin == "faq_seed":
            return self._now() + timedelta(days=7)
        if origin == "llm_live":
            return self._now() + timedelta(hours=6)
        return None

    def _resolve_expires_at(self, origin: str, ttl_seconds: int | None) -> datetime | None:
        if ttl_seconds is not None and ttl_seconds > 0:
            return self._now() + timedelta(seconds=int(ttl_seconds))
        return self._expires_at_for_origin(origin)

    def _prune_expired(self) -> None:
        now = self._now()
        self._memory_store = [
            row
            for row in self._memory_store
            if row.get("expires_at") is None or row.get("expires_at") > now
        ]

    @staticmethod
    def _normalize_vector(vec: list[float]) -> list[float]:
        if not vec:
            return vec
        norm = math.sqrt(sum(float(v) * float(v) for v in vec)) or 1.0
        return [float(v) / norm for v in vec]

    @staticmethod
    def _cosine_dense(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        size = min(len(a), len(b))
        if size <= 0:
            return 0.0
        dot = sum(float(a[i]) * float(b[i]) for i in range(size))
        na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(size))) or 1.0
        nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(size))) or 1.0
        raw = dot / (na * nb)
        return max(0.0, min(1.0, raw))

    def available_similarity_models(self) -> list[str]:
        """List embedding models exposed in the similarity playground selector."""
        ordered: list[str] = [settings.embedding_model, *SIMILARITY_EMBEDDING_MODEL_OPTIONS]
        unique: list[str] = []
        for model in ordered:
            value = (model or "").strip()
            if value and value not in unique:
                unique.append(value)
        return unique

    def _vectorizer_for_similarity(self, model_name: str) -> Any | None:
        name = (model_name or "").strip()
        if not name or OpenAITextVectorizer is None or not settings.openai_api_key:
            return None
        cached = self._similarity_vectorizers.get(name)
        if cached is not None:
            return cached
        try:
            # Keep one vectorizer instance per model to avoid repeated client init cost.
            vectorizer = OpenAITextVectorizer(
                model=name,
                api_config={"api_key": settings.openai_api_key},
                dtype="float32",
            )
            self._similarity_vectorizers[name] = vectorizer
            return vectorizer
        except Exception:
            logger.exception("similarity_vectorizer_init_failed model=%s", name)
            return None

    def _embed_text(
        self,
        text: str,
        *,
        embedding_model: str | None = None,
    ) -> tuple[list[float], str, str]:
        selected_model = (embedding_model or settings.embedding_model or "").strip() or settings.embedding_model
        value = (text or "").strip()
        if not value:
            return [], "embedding_unavailable", selected_model

        cache_key = (selected_model, value)
        cached = self._embedding_cache.get(cache_key)
        if cached is not None:
            return cached, "openai_embedding_cosine", selected_model

        vectorizer = self._vectorizer if selected_model == settings.embedding_model else None
        if vectorizer is None:
            vectorizer = self._vectorizer_for_similarity(selected_model)

        if vectorizer is not None:
            try:
                vec = vectorizer.embed(value)
                if isinstance(vec, list) and vec:
                    normalized = self._normalize_vector([float(v) for v in vec])
                    self._embedding_cache[cache_key] = normalized
                    return normalized, "openai_embedding_cosine", selected_model
            except Exception:
                logger.exception("embedding_generation_failed model=%s", selected_model)
                return [], "embedding_error", selected_model

        return [], "embedding_unavailable", selected_model

    def semantic_similarity(
        self,
        phrase_a: str,
        phrase_b: str,
        *,
        embedding_model: str | None = None,
    ) -> tuple[float, str, str]:
        """Compute semantic similarity using embeddings (no lexical/hash fallback)."""
        a = (phrase_a or "").strip()
        b = (phrase_b or "").strip()
        selected_model = (embedding_model or settings.embedding_model or "").strip() or settings.embedding_model
        if not a or not b:
            return 0.0, "embedding_unavailable", selected_model

        va, method_a, _ = self._embed_text(a, embedding_model=selected_model)
        vb, method_b, _ = self._embed_text(b, embedding_model=selected_model)
        method = "openai_embedding_cosine" if method_a == method_b == "openai_embedding_cosine" else method_a
        if not va or not vb:
            return 0.0, method, selected_model
        return self._cosine_dense(va, vb), method, selected_model

    def lookup(self, prompt: str, scope: str, user_id: str) -> CacheMatch:
        """Lookup cache entry without metadata filtering."""
        return self.lookup_with_metadata(prompt=prompt, scope=scope, user_id=user_id, metadata={})

    def _augmented_prompt(self, prompt: str, scope: str, metadata: dict[str, str]) -> str:
        # Keep semantic similarity focused on the question text.
        # Metadata filtering is handled separately as structured filters.
        _ = (scope, metadata)
        return prompt

    @staticmethod
    def _metadata_subset_match(candidate_metadata: dict[str, str], request_metadata: dict[str, str]) -> bool:
        for key, value in candidate_metadata.items():
            if request_metadata.get(key) != value:
                return False
        return True

    def _best_memory_match(
        self,
        lookup_prompt: str,
        scope: str,
        metadata: dict[str, str],
        use_user_filter: bool,
    ) -> tuple[dict[str, Any], float] | None:
        current, _, _ = self._embed_text(lookup_prompt)
        if not current:
            return None
        best_row: dict[str, Any] | None = None
        best_sim = 0.0
        best_specificity = -1
        best_created = datetime.min.replace(tzinfo=timezone.utc)
        for row in self._memory_store:
            if row.get("scope") != scope:
                continue
            row_metadata = row.get("metadata", {})
            if use_user_filter and not self._metadata_subset_match(row_metadata, metadata):
                continue
            row_embedding = row.get("embedding")
            if not isinstance(row_embedding, list) or not row_embedding:
                row_prompt = self._augmented_prompt(
                    prompt=str(row.get("prompt", "")),
                    scope=str(row.get("scope", scope)),
                    metadata=row_metadata,
                )
                row_embedding, _, _ = self._embed_text(row_prompt)
                row["embedding"] = row_embedding
            sim = self._cosine_dense(current, row_embedding)
            if sim < self._threshold:
                continue
            specificity = len(row_metadata)
            created = row.get("created_at") or datetime.min.replace(tzinfo=timezone.utc)
            if (
                best_row is None
                or specificity > best_specificity
                or (specificity == best_specificity and sim > best_sim)
                or (specificity == best_specificity and sim == best_sim and created > best_created)
            ):
                best_row = row
                best_sim = sim
                best_specificity = specificity
                best_created = created
        if best_row:
            return best_row, best_sim
        return None

    @staticmethod
    def _provenance_for_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "entry_id": row.get("entry_id"),
            "origin": row.get("origin"),
            "faq_id": row.get("faq_id"),
            "canonical_question": row.get("canonical_question"),
            "filter_applied": row.get("filter_applied"),
            "created_at": row.get("created_at"),
            "expires_at": row.get("expires_at"),
            "admission_reason": row.get("admission_reason"),
            "model_rationale": row.get("model_rationale"),
        }

    @staticmethod
    def _redis_check_to_row(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            return result
        if isinstance(result, list) and result and isinstance(result[0], dict):
            return result[0]
        return None

    @staticmethod
    def _redis_row_similarity(row: dict[str, Any]) -> float:
        if "similarity" in row and row["similarity"] is not None:
            try:
                return max(0.0, min(1.0, float(row["similarity"])))
            except Exception:
                return 0.0
        if "vector_distance" in row and row["vector_distance"] is not None:
            try:
                sim = 1.0 - float(row["vector_distance"])
                return max(0.0, min(1.0, sim))
            except Exception:
                return 0.0
        return 0.0

    def lookup_with_metadata(self, prompt: str, scope: str, user_id: str, metadata: dict[str, str]) -> CacheMatch:
        """Lookup cache entry with optional metadata subset filtering."""
        self._prune_expired()
        use_user_filter = scope == "global_user_filter"
        lookup_prompt = self._augmented_prompt(prompt=prompt, scope=scope, metadata=metadata)

        memory_best = self._best_memory_match(
            lookup_prompt=lookup_prompt,
            scope=scope,
            metadata=metadata,
            use_user_filter=use_user_filter,
        )

        if not use_user_filter:
            if self._redis_cache is None:
                raise RuntimeError(
                    "Semantic cache is not initialized. Ensure RedisVL cache init is implemented and successful."
                )
            try:
                # RedisVL semantic lookup for global scope.
                result = self._redis_cache.check(prompt=lookup_prompt)
                redis_row = self._redis_check_to_row(result)
                if redis_row:
                    response = redis_row.get("response") or redis_row.get("llm_response")
                    similarity = self._redis_row_similarity(redis_row)
                    provenance = self._provenance_for_row(memory_best[0]) if memory_best else None
                    if provenance and memory_best is not None:
                        memory_best[0]["last_similarity"] = similarity
                    logger.debug("cache_hit_backend=redisvl similarity=%.4f", similarity)
                    return CacheMatch(hit=True, answer=response, similarity=similarity, provenance=provenance)
            except Exception as exc:
                logger.exception("redisvl_lookup_failed")
                raise RuntimeError(f"RedisVL lookup failed: {exc}") from exc
            logger.debug("cache_miss_backend=redisvl")
            return CacheMatch(hit=False)

        if memory_best is not None:
            # Metadata-filtered scope rows are served from the in-memory provenance mirror.
            row, similarity = memory_best
            row["last_similarity"] = similarity
            logger.debug("cache_hit_backend=memory similarity=%.4f", similarity)
            return CacheMatch(
                hit=True,
                answer=row["answer"],
                similarity=similarity,
                provenance=self._provenance_for_row(row),
            )

        logger.debug("cache_miss_backend=memory")
        return CacheMatch(hit=False)

    def store(self, prompt: str, answer: str, scope: str, user_id: str) -> None:
        """Store cache entry without metadata fields."""
        self.store_with_metadata(prompt=prompt, answer=answer, scope=scope, user_id=user_id, metadata={})

    def add_programmatic_entry(
        self,
        *,
        query: str,
        response: str,
        ttl_seconds: int | None = None,
    ) -> bool:
        """Programmatically add an entry to primary cache (workshop/admin helper)."""
        return self.store_with_metadata(
            prompt=query,
            answer=response,
            scope="global",
            user_id="workshop-admin",
            metadata={},
            origin="llm_live",
            admission_reason="workshop_programmatic_add",
            ttl_seconds=ttl_seconds,
        )

    def store_with_metadata(
        self,
        prompt: str,
        answer: str,
        scope: str,
        user_id: str,
        metadata: dict[str, str],
        *,
        origin: str = "llm_live",
        faq_id: str | None = None,
        canonical_question: str | None = None,
        filter_applied: str | None = None,
        admission_reason: str | None = None,
        ttl_seconds: int | None = None,
        model_rationale: str | None = None,
    ) -> bool:
        """Store cache entry with metadata/provenance and duplicate protection."""
        self._prune_expired()
        store_prompt = self._augmented_prompt(prompt=prompt, scope=scope, metadata=metadata)
        for row in self._memory_store:
            if (
                row.get("prompt") == prompt
                and row.get("answer") == answer
                and row.get("scope") == scope
                and row.get("metadata", {}) == metadata
                and row.get("origin") == origin
                and row.get("faq_id") == faq_id
            ):
                logger.debug("cache_store_skipped_duplicate scope=%s origin=%s", scope, origin)
                return False
        should_store_in_redis = self._redis_cache is not None and scope != "global_user_filter" and not metadata
        if should_store_in_redis:
            try:
                # Mirror writes into RedisVL only for globally shareable answers.
                self._redis_cache.store(prompt=store_prompt, response=answer, ttl=ttl_seconds)
                logger.debug("cache_store_backend=redisvl")
            except Exception as exc:
                logger.exception("redisvl_store_failed")
                raise RuntimeError(f"RedisVL store failed: {exc}") from exc

        self._memory_store.append(
            {
                "entry_id": f"cache-{uuid4().hex[:12]}",
                "prompt": prompt,
                "answer": answer,
                "embedding": self._embed_text(store_prompt)[0],
                "scope": scope,
                "user_id": user_id,
                "metadata": dict(metadata),
                "origin": origin,
                "faq_id": faq_id,
                "canonical_question": canonical_question,
                "filter_applied": filter_applied,
                "created_at": self._now(),
                "expires_at": self._resolve_expires_at(origin=origin, ttl_seconds=ttl_seconds),
                "last_similarity": None,
                "admission_reason": admission_reason,
                "model_rationale": model_rationale,
            }
        )
        logger.debug("cache_store_backend=memory user_id=%s scope=%s origin=%s", user_id, scope, origin)
        return True

    def list_entries(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        origin: str | None = None,
        user_id: str | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Return paginated cache entries for UI/admin inspection."""
        self._prune_expired()
        filters = metadata_filters or {}
        rows = list(self._memory_store)

        if origin:
            rows = [r for r in rows if r.get("origin") == origin]
        if user_id:
            rows = [r for r in rows if r.get("user_id") == user_id]
        for key, value in filters.items():
            rows = [r for r in rows if r.get("metadata", {}).get(key) == value]

        rows.sort(key=lambda r: r.get("created_at"), reverse=True)
        total = len(rows)
        sliced = rows[offset : offset + limit]

        items = [
            {
                "entry_id": r.get("entry_id"),
                "prompt": r.get("prompt"),
                "answer": r.get("answer"),
                "scope": r.get("scope"),
                "user_id": r.get("user_id"),
                "metadata": r.get("metadata", {}),
                "origin": r.get("origin", "llm_live"),
                "faq_id": r.get("faq_id"),
                "canonical_question": r.get("canonical_question"),
                "filter_applied": r.get("filter_applied"),
                "created_at": r.get("created_at"),
                "expires_at": r.get("expires_at"),
                "last_similarity": r.get("last_similarity"),
                "admission_reason": r.get("admission_reason"),
                "model_rationale": r.get("model_rationale"),
            }
            for r in sliced
        ]
        return total, items

    def get_threshold(self) -> float:
        """Get current similarity threshold used for cache-hit acceptance."""
        return self._threshold

    def set_threshold(self, threshold: float) -> float:
        """Update threshold and reinitialize backend so RedisVL uses new distance cutoff."""
        self._threshold = max(0.0, min(1.0, threshold))
        self._init_redisvl()
        logger.info("cache_threshold_updated similarity_threshold=%.3f", self._threshold)
        return self._threshold

    def clear(self) -> int:
        """Clear memory mirror (and Redis cache when available)."""
        self._prune_expired()
        cleared = len(self._memory_store)
        self._memory_store = []
        if self._redis_cache is not None:
            try:
                clear_fn = getattr(self._redis_cache, "clear", None)
                if callable(clear_fn):
                    clear_fn()
            except Exception:
                logger.exception("redisvl_clear_failed")
        logger.info("cache_cleared memory_entries=%s", cleared)
        return cleared
