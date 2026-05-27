from __future__ import annotations

"""Semantic cache adapter layer.

Primary behavior:
- Use RedisVL semantic cache when configured and available.
- Keep an in-memory mirror for provenance, filtering, and local fallback.
- Provide semantic similarity utilities for workshop experimentation.

RedisVL references for students:
- Getting started: https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- Semantic cache: https://docs.redisvl.com/en/latest/
"""

import hashlib
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import httpx

from .config import settings

try:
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
    "hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF",
)


@dataclass
class CacheMatch:
    hit: bool
    answer: str | None = None
    similarity: float = 0.0
    provenance: dict[str, Any] | None = None


@dataclass
class SecondaryCacheStore:
    """Simple in-memory fallback store for responses not admitted to primary cache."""

    _rows: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _prune_expired(self) -> None:
        now = self._now()
        self._rows = [r for r in self._rows if r.get("expires_at") is None or r.get("expires_at") > now]

    def store(
        self,
        query: str,
        response: str,
        ttl_seconds: int | None = None,
        rationale: str | None = None,
    ) -> str:
        self._prune_expired()
        expires_at = None
        if ttl_seconds is not None and ttl_seconds > 0:
            expires_at = self._now() + timedelta(seconds=int(ttl_seconds))
        entry_id = f"secondary-{uuid4().hex[:12]}"
        self._rows.append(
            {
                "entry_id": entry_id,
                "query": query,
                "response": response,
                "model_rationale": rationale,
                "created_at": self._now(),
                "expires_at": expires_at,
            }
        )
        logger.debug("secondary_cache_store entry_id=%s ttl_seconds=%s", entry_id, ttl_seconds)
        return entry_id

    def clear(self) -> int:
        self._prune_expired()
        count = len(self._rows)
        self._rows = []
        return count


class SemanticCacheAdapter:
    """Unified cache API used by the service layer.

    ``SemanticCacheAdapter`` keeps runtime behavior deterministic:
    - RedisVL-backed semantic lookup when available.
    - In-memory semantic lookup fallback when RedisVL is unavailable.
    - Metadata-aware matching for user/location-specific cache entries.
    """

    def __init__(self) -> None:
        # Canonical in-memory rows used for provenance, metadata filtering,
        # and local fallback semantic matching.
        self._memory_store: list[dict[str, Any]] = []
        # RedisVL SemanticCache client (set when RedisVL is successfully initialized).
        self._redis_cache: Any | None = None
        # Default embedding vectorizer used by RedisVL cache and similarity endpoint.
        self._vectorizer: Any | None = None
        # Active backend mode shown in admin status (`redisvl` or `memory`).
        self._backend_mode: str = "memory"
        # Human-readable reason for fallback mode or initialization state.
        self._backend_reason: str | None = "not_initialized"
        # Per-model vectorizer cache for the semantic similarity playground.
        self._similarity_vectorizers: dict[str, Any] = {}
        # Small embedding memoization cache keyed by (model_name, text).
        self._embedding_cache: dict[tuple[str, str], list[float]] = {}
        # Similarity threshold used for cache hit acceptance.
        self._threshold = settings.cache_similarity_threshold
        self._init_redisvl()

    def _init_redisvl(self) -> None:
        """Initialize RedisVL semantic cache + vectorizer, or fall back to memory.

        RedisVL ``SemanticCache`` uses distance threshold, so we translate:
            similarity_threshold -> distance_threshold = 1 - similarity_threshold
        """
        # Always reset to a known-safe memory mode before attempting Redis init.
        self._redis_cache = None
        self._vectorizer = None
        self._backend_mode = "memory"
        self._backend_reason = None
        if not settings.use_redisvl or RedisVLSemanticCache is None:
            # Explicitly annotate why RedisVL path is unavailable for easier troubleshooting.
            self._backend_reason = (
                "USE_REDISVL=false"
                if not settings.use_redisvl
                else "redisvl_dependency_unavailable"
            )
            logger.info("redisvl_disabled_or_unavailable reason=%s", self._backend_reason)
            return
        try:
            vectorizer = self._build_default_vectorizer()
            self._redis_cache = RedisVLSemanticCache(
                name=settings.redisvl_cache_name,
                redis_url=settings.redis_url,
                distance_threshold=1 - self._threshold,
                vectorizer=vectorizer,
            )
            self._vectorizer = vectorizer
            # RedisVL path is active; memory store remains as local provenance mirror.
            self._backend_mode = "redisvl"
            self._backend_reason = None
            logger.info("redisvl_initialized cache_name=%s", settings.redisvl_cache_name)
        except Exception as exc:
            # Any init error falls back to memory so app startup remains resilient.
            self._redis_cache = None
            self._vectorizer = None
            self._backend_mode = "memory"
            self._backend_reason = f"redisvl_init_failed: {exc}"
            logger.exception("redisvl_init_failed_falling_back_to_memory")

    @staticmethod
    def _build_default_vectorizer() -> Any | None:
        """Build default OpenAI vectorizer for RedisVL, if available.

        Workshop note:
        - Students are not expected to implement vectorizer internals.
        - If key/dependencies are missing, ``None`` keeps the adapter in a safe fallback path.
        """
        if OpenAITextVectorizer is None or not settings.openai_api_key:
            return None
        try:
            return OpenAITextVectorizer(
                model=settings.embedding_model,
                api_config={"api_key": settings.openai_api_key},
            )
        except Exception:
            logger.exception("default_vectorizer_init_failed")
            return None

    def init(self, *, similarity_threshold: float | None = None) -> None:
        if similarity_threshold is not None:
            self._threshold = max(0.0, min(1.0, float(similarity_threshold)))
        self._init_redisvl()

    def status(self) -> dict[str, Any]:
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
    def _hash_embedding(text: str, dims: int = 256) -> list[float]:
        # Deterministic local fallback embedding (character 3-gram hashing).
        # This keeps workshop behavior stable even when OpenAI embeddings are unavailable.
        cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
        if not cleaned:
            return []
        if len(cleaned) < 3:
            cleaned = f"{cleaned}  "
        vector = [0.0] * dims
        for idx in range(len(cleaned) - 2):
            gram = cleaned[idx : idx + 3]
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=16).digest()
            slot = int.from_bytes(digest[0:4], "big") % dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vector[slot] += sign
        return SemanticCacheAdapter._normalize_vector(vector)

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
        ordered: list[str] = [settings.embedding_model, *SIMILARITY_EMBEDDING_MODEL_OPTIONS]
        unique: list[str] = []
        for model in ordered:
            value = (model or "").strip()
            if value and value not in unique:
                unique.append(value)
        return unique

    def _vectorizer_for_similarity(self, model_name: str) -> Any | None:
        name = (model_name or "").strip()
        if not name or self._is_ollama_embedding_model(name) or OpenAITextVectorizer is None or not settings.openai_api_key:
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

    @staticmethod
    def _is_ollama_embedding_model(model_name: str) -> bool:
        name = (model_name or "").strip().lower()
        return bool(name) and (name.startswith("hf.co/") or name.startswith("ollama/"))

    @staticmethod
    def _extract_ollama_embedding(payload: Any) -> list[float] | None:
        if not isinstance(payload, dict):
            return None
        if isinstance(payload.get("embedding"), list) and payload["embedding"]:
            return [float(v) for v in payload["embedding"]]
        embeddings = payload.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            first = embeddings[0]
            if isinstance(first, list) and first:
                return [float(v) for v in first]
            if all(isinstance(v, (int, float)) for v in embeddings):
                return [float(v) for v in embeddings]
        return None

    def _embed_with_ollama(self, model_name: str, text: str) -> list[float] | None:
        base_url = (settings.ollama_base_url or "").strip().rstrip("/")
        if not base_url:
            return None
        timeout = max(1.0, float(settings.ollama_timeout_seconds))
        headers = {"Content-Type": "application/json"}
        with httpx.Client(timeout=timeout) as client:
            # Preferred Ollama embedding endpoint.
            try:
                res = client.post(
                    f"{base_url}/api/embed",
                    json={"model": model_name, "input": text},
                    headers=headers,
                )
                if res.is_success:
                    vec = self._extract_ollama_embedding(res.json())
                    if vec:
                        return vec
            except Exception:
                logger.exception("ollama_embed_failed endpoint=/api/embed model=%s", model_name)

            # Compatibility fallback for older endpoints.
            try:
                res = client.post(
                    f"{base_url}/api/embeddings",
                    json={"model": model_name, "prompt": text},
                    headers=headers,
                )
                if res.is_success:
                    vec = self._extract_ollama_embedding(res.json())
                    if vec:
                        return vec
            except Exception:
                logger.exception("ollama_embed_failed endpoint=/api/embeddings model=%s", model_name)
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
            return [], "hash_embedding_fallback", selected_model

        cache_key = (selected_model, value)
        cached = self._embedding_cache.get(cache_key)
        if cached is not None:
            method = "ollama_embedding_cosine" if self._is_ollama_embedding_model(selected_model) else "openai_embedding_cosine"
            return cached, method, selected_model

        if self._is_ollama_embedding_model(selected_model):
            vec = self._embed_with_ollama(selected_model, value)
            if vec:
                normalized = self._normalize_vector(vec)
                self._embedding_cache[cache_key] = normalized
                return normalized, "ollama_embedding_cosine", selected_model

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
                logger.exception("embedding_generation_failed_fallback model=%s", selected_model)

        return self._hash_embedding(value), "hash_embedding_fallback", selected_model

    def semantic_similarity(
        self,
        phrase_a: str,
        phrase_b: str,
        *,
        embedding_model: str | None = None,
    ) -> tuple[float, str, str]:
        a = (phrase_a or "").strip()
        b = (phrase_b or "").strip()
        selected_model = (embedding_model or settings.embedding_model or "").strip() or settings.embedding_model
        if not a or not b:
            return 0.0, "hash_embedding_fallback", selected_model

        va, method_a, _ = self._embed_text(a, embedding_model=selected_model)
        vb, method_b, _ = self._embed_text(b, embedding_model=selected_model)
        method = method_a if method_a == method_b else "hash_embedding_fallback"
        return self._cosine_dense(va, vb), method, selected_model

    def lookup(self, prompt: str, scope: str, user_id: str) -> CacheMatch:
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
        self._prune_expired()
        use_user_filter = scope == "global_user_filter"
        lookup_prompt = self._augmented_prompt(prompt=prompt, scope=scope, metadata=metadata)

        memory_best = self._best_memory_match(
            lookup_prompt=lookup_prompt,
            scope=scope,
            metadata=metadata,
            use_user_filter=use_user_filter,
        )

        if self._redis_cache is not None and not use_user_filter:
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
            except Exception:
                logger.exception("redisvl_lookup_failed")

        if memory_best is not None:
            # In-memory fallback supports metadata subset matching and provenance.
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
        self.store_with_metadata(prompt=prompt, answer=answer, scope=scope, user_id=user_id, metadata={})

    def add_programmatic_entry(
        self,
        *,
        query: str,
        response: str,
        ttl_seconds: int | None = None,
    ) -> bool:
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
            except Exception:
                logger.exception("redisvl_store_failed")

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
        return self._threshold

    def set_threshold(self, threshold: float) -> float:
        self._threshold = max(0.0, min(1.0, threshold))
        self._init_redisvl()
        logger.info("cache_threshold_updated similarity_threshold=%.3f", self._threshold)
        return self._threshold

    def clear(self) -> int:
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
