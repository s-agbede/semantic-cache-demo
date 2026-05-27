from __future__ import annotations

"""Core orchestration service for the demo runtime.

Request flow implemented here:
1) semantic cache lookup
2) optional RAG retrieval on miss
3) LLM generation
4) storage decision (tool-driven or deterministic writeback)
5) telemetry + response shaping
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from dataclasses import dataclass, field
from uuid import uuid4
from typing import Any

from .cache import SemanticCacheAdapter
from .config import settings
from .costing import estimate_cost_usd
from .hr_faq_loader import HRFAQLoader
from .hr_retriever import HRRetriever, NoopHRRetriever, RedisVLHRRetriever
from .llm import LLMClient
from .models import (
    CacheEntriesResponse,
    CacheEntryView,
    CacheAddEntryResult,
    CacheOrigin,
    CacheStatusView,
    CacheScope,
    CacheSeedResult,
    ChatResponse,
    DemoRequest,
    DemoResult,
    LiveWritebackPolicyView,
    SUPPORTED_LOCATIONS,
    RagReindexResult,
    RagStatusView,
    SimilarityModelsResponse,
    SimilarityResult,
    SessionCreateResponse,
    SourceType,
    TelemetryEvent,
    TokenUsage,
    WorkshopResetResult,
    normalize_location,
)
from .telemetry import TelemetryStore

logger = logging.getLogger(__name__)

def _estimated_cache_hit_savings(prompt: str) -> float:
    """Approximate avoided LLM cost for a cache hit.

    This is intentionally coarse and deterministic for workshop demos.
    """
    prompt_tokens = max(12, len(prompt.split()) * 2)
    completion_tokens = max(40, int(prompt_tokens * 0.6))
    avoided_usage = TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return estimate_cost_usd(avoided_usage)


@dataclass
class DemoService:
    cache: SemanticCacheAdapter = field(default_factory=SemanticCacheAdapter)
    faq: HRFAQLoader = field(default_factory=HRFAQLoader)
    llm: LLMClient = field(default_factory=LLMClient)
    telemetry: TelemetryStore = field(default_factory=TelemetryStore)
    _curated_seed_version: str = "hr-faq-v1"
    _curated_seed_done: bool = False
    _live_writeback_enabled: bool = True
    _rag_enabled: bool = settings.enable_hr_rag
    retriever: HRRetriever = field(default_factory=lambda: RedisVLHRRetriever() if settings.enable_hr_rag else NoopHRRetriever())

    def __post_init__(self) -> None:
        # Bind cache tools once so the model can choose where to store responses.
        if self._rag_enabled and isinstance(self.retriever, NoopHRRetriever):
            self.retriever = RedisVLHRRetriever()
        if not self._rag_enabled and isinstance(self.retriever, RedisVLHRRetriever):
            self.retriever = NoopHRRetriever()
        bind_tools = getattr(self.llm, "bind_cache_tools", None)
        if callable(bind_tools):
            bind_tools(
                primary_store=self._store_primary_cache_tool,
            )

    @staticmethod
    def _location_metadata(location: str) -> dict[str, str]:
        if location in SUPPORTED_LOCATIONS:
            return {"location": location}
        return {}

    @classmethod
    def _sanitize_tool_filters(cls, filters: dict[str, str] | None) -> dict[str, str]:
        if not isinstance(filters, dict):
            return {}
        raw_location = filters.get("location")
        location = normalize_location(str(raw_location) if raw_location is not None else None)
        return cls._location_metadata(location)

    @staticmethod
    def _request_location(req: DemoRequest) -> str:
        return normalize_location(req.location or req.region)

    @staticmethod
    def _detect_locations(text: str) -> set[str]:
        token = text.upper()
        found: set[str] = set()
        if "EMEA" in token:
            found.add("EMEA")
        if "APAC" in token:
            found.add("APAC")
        if "LATAM" in token:
            found.add("LATAM")
        return found

    @classmethod
    def _infer_policy_scope(cls, chunks: list) -> tuple[str, set[str]]:
        if not chunks:
            return "unknown", set()
        combined = " ".join(
            f"{getattr(chunk, 'heading', '')} {getattr(chunk, 'text', '')}" for chunk in chunks
        )
        normalized = combined.lower()
        locations = cls._detect_locations(combined)
        global_markers = (
            "global",
            "all employees",
            "all locations",
            "company-wide",
            "regardless of location",
            "fallback",
        )
        has_global_marker = any(marker in normalized for marker in global_markers)

        if not locations:
            return "global", set()
        if len(locations) == 1 and not has_global_marker:
            return "location_specific", locations
        return "mixed", locations

    @classmethod
    def _chunk_text(cls, chunk: Any) -> str:
        return f"{getattr(chunk, 'heading', '')} {getattr(chunk, 'text', '')}".strip()

    @classmethod
    def _is_global_chunk(cls, chunk: Any) -> bool:
        text = cls._chunk_text(chunk).lower()
        locations = cls._detect_locations(text)
        if not locations:
            return True
        global_markers = (
            "global default",
            "fallback",
            "all locations",
            "all employees",
            "global baseline",
            "global leave",
            "global benefits",
        )
        return any(marker in text for marker in global_markers)

    @classmethod
    def _select_chunks_for_location(cls, chunks: list, location: str, k: int) -> list:
        """Pick retrieval chunks aligned to the active user location.

        Preference order:
        1) location-matching chunks
        2) global/fallback chunks
        3) high-score backfill
        """
        if not chunks:
            return []
        top_k = max(1, int(k or 1))
        if location not in SUPPORTED_LOCATIONS:
            return chunks[:top_k]

        target_chunks: list = []
        global_chunks: list = []
        other_chunks: list = []

        for chunk in chunks:
            text = cls._chunk_text(chunk)
            locs = cls._detect_locations(text)
            if location in locs:
                target_chunks.append(chunk)
                continue
            if cls._is_global_chunk(chunk):
                global_chunks.append(chunk)
                continue
            other_chunks.append(chunk)

        if target_chunks:
            selected = [*target_chunks, *global_chunks]
            selected.sort(key=lambda c: float(getattr(c, "score", 0.0) or 0.0), reverse=True)
            return selected[:top_k]
        elif global_chunks:
            selected = [*global_chunks]
        else:
            selected = [*chunks]

        selected.sort(key=lambda c: float(getattr(c, "score", 0.0) or 0.0), reverse=True)
        if len(selected) >= top_k:
            return selected[:top_k]

        # Backfill with remaining rows (highest score first), keeping uniqueness by chunk_id.
        seen = {str(getattr(c, "chunk_id", id(c))) for c in selected}
        remaining = sorted(
            [*other_chunks, *target_chunks, *global_chunks, *chunks],
            key=lambda c: float(getattr(c, "score", 0.0) or 0.0),
            reverse=True,
        )
        for chunk in remaining:
            chunk_key = str(getattr(chunk, "chunk_id", id(chunk)))
            if chunk_key in seen:
                continue
            selected.append(chunk)
            seen.add(chunk_key)
            if len(selected) >= top_k:
                break
        return selected[:top_k]

    def _store_primary_cache_tool(
        self,
        query: str,
        response: str,
        filters: dict[str, str] | None,
        ttl_seconds: int | None,
        rationale: str | None,
    ) -> bool:
        metadata = self._sanitize_tool_filters(filters)
        scope = CacheScope.GLOBAL_USER_FILTER.value if metadata else CacheScope.GLOBAL.value
        return self.cache.store_with_metadata(
            prompt=query,
            answer=response,
            scope=scope,
            user_id="tool-cache",
            metadata=metadata,
            origin=CacheOrigin.LLM_LIVE.value,
            canonical_question=query,
            filter_applied=self._applied_filter_label(metadata),
            admission_reason="agent_tool_primary_cache",
            ttl_seconds=ttl_seconds,
            model_rationale=rationale,
        )

    def _writeback_after_llm_miss(self, req: DemoRequest, llm_text: str) -> tuple[str, str]:
        if not self._live_writeback_enabled:
            return "not_written", "live_writeback_disabled"
        inserted = self.cache.add_programmatic_entry(
            query=req.prompt,
            response=llm_text,
            ttl_seconds=None,
        )
        if inserted:
            return "stored_to_cache", "workshop_miss_writeback"
        return "already_in_cache", "duplicate_entry"

    @staticmethod
    def _provenance_parts(provenance: dict | None) -> tuple[
        CacheOrigin | None,
        str | None,
        str | None,
        str | None,
        object | None,
        object | None,
        str | None,
        str | None,
    ]:
        if not provenance:
            return None, None, None, None, None, None, None, None
        origin_raw = provenance.get("origin")
        origin = CacheOrigin(origin_raw) if origin_raw in {e.value for e in CacheOrigin} else None
        return (
            origin,
            provenance.get("faq_id"),
            provenance.get("canonical_question"),
            provenance.get("filter_applied"),
            provenance.get("created_at"),
            provenance.get("expires_at"),
            provenance.get("admission_reason"),
            provenance.get("model_rationale"),
        )

    def new_session(self) -> SessionCreateResponse:
        return SessionCreateResponse(
            user_id=f"user-{uuid4().hex[:6]}",
            session_id=f"session-{uuid4().hex[:8]}",
        )

    def _log_event(self, req: DemoRequest, result: DemoResult) -> None:
        self.telemetry.add(
            TelemetryEvent(
                user_id=req.user_id,
                session_id=req.session_id,
                prompt=req.prompt,
                cache_enabled=req.cache_enabled,
                cache_scope=req.cache_scope,
                source=result.source,
                location=req.location,
                region=req.region,
                role=req.role,
                similarity_score=result.similarity_score,
                latency_ms=result.latency_ms,
                prompt_tokens=result.token_usage.prompt_tokens,
                completion_tokens=result.token_usage.completion_tokens,
                total_tokens=result.token_usage.total_tokens,
                estimated_cost_usd=result.estimated_cost_usd,
                actual_saved_usd=result.actual_saved_usd,
                potential_saved_usd=result.potential_saved_usd,
            )
        )

    @staticmethod
    def _format_retrieved_policy_context(chunks: list) -> str:
        if not chunks:
            return ""
        lines = []
        for chunk in chunks:
            lines.append(f"[{chunk.chunk_id}] {chunk.heading} (score={chunk.score:.4f})")
            lines.append(chunk.text)
            lines.append("")
        return "\n".join(lines).strip()

    @staticmethod
    def _rag_chunk_preview(chunk: object, max_chars: int = 220) -> str:
        chunk_id = getattr(chunk, "chunk_id", "chunk")
        heading = getattr(chunk, "heading", "Policy")
        score = float(getattr(chunk, "score", 0.0) or 0.0)
        text = " ".join(str(getattr(chunk, "text", "")).split())
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        return f"[{chunk_id}] {heading} (score={score:.3f}) — {text}"

    async def _llm_generate(self, prompt: str, profile_context: str):
        async_generate = getattr(self.llm, "agenerate", None)
        if callable(async_generate):
            try:
                return await async_generate(prompt, profile_context=profile_context)
            except TypeError:
                return await async_generate(prompt)
        try:
            return self.llm.generate(prompt, profile_context=profile_context)
        except TypeError:
            return self.llm.generate(prompt)

    async def _llm_generate_grounded(self, prompt: str, policy_context: str, profile_context: str):
        async_generate_grounded = getattr(self.llm, "agenerate_grounded", None)
        if callable(async_generate_grounded):
            return await async_generate_grounded(prompt, policy_context, profile_context)
        generate_grounded = getattr(self.llm, "generate_grounded", None)
        if callable(generate_grounded):
            return generate_grounded(prompt, policy_context, profile_context)
        # Test doubles and minimal clients may only implement generate/agenerate.
        return await self._llm_generate(prompt, profile_context)

    def chat(self, req: DemoRequest) -> ChatResponse:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.achat(req))
        raise RuntimeError("chat() called in async context; use await achat().")

    async def achat(self, req: DemoRequest) -> ChatResponse:
        return await self._run_chat(req)

    async def astream(self, req: DemoRequest) -> AsyncIterator[dict]:
        queue: asyncio.Queue[dict | None] = asyncio.Queue()

        async def emit(event: dict) -> None:
            await queue.put(event)

        async def run_and_publish() -> None:
            try:
                response = await self._run_chat(req, emit=emit)
                await emit({"type": "final", "response": response.model_dump(mode="json")})
            except Exception as exc:
                logger.exception("chat_stream_failed")
                await emit({"type": "error", "message": str(exc)})
            finally:
                await queue.put(None)

        runner = asyncio.create_task(run_and_publish())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if not runner.done():
                runner.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await runner

    async def _emit_stage(
        self,
        emit: Callable[[dict], Awaitable[None]] | None,
        *,
        stage: str,
        status: str,
        message: str,
        **extra,
    ) -> None:
        if emit is None:
            return
        payload: dict = {
            "type": "stage",
            "stage": stage,
            "status": status,
            "message": message,
        }
        payload.update(extra)
        await emit(payload)

    async def _run_chat(
        self,
        req: DemoRequest,
        emit: Callable[[dict], Awaitable[None]] | None = None,
    ) -> ChatResponse:
        # Stage 1: cache lookup (location-filtered scope first, then global scope).
        start = time.perf_counter()
        location = self._request_location(req)
        scoped_metadata = self._location_metadata(location)
        policy_scope = "unknown"
        policy_locations: set[str] = set()
        profile_context = f"location={location}; policy_scope={policy_scope}"
        await self._emit_stage(
            emit,
            stage="cache_lookup",
            status="started",
            message="Checking semantic cache for similar queries.",
        )
        lookup_start = time.perf_counter()
        match = None
        if scoped_metadata:
            match = self.cache.lookup_with_metadata(
                prompt=req.prompt,
                scope=CacheScope.GLOBAL_USER_FILTER.value,
                user_id=req.user_id,
                metadata=scoped_metadata,
            )
        if match is None or not match.hit:
            match = self.cache.lookup_with_metadata(
                prompt=req.prompt,
                scope=CacheScope.GLOBAL.value,
                user_id=req.user_id,
                metadata={},
            )
        cache_lookup_ms = (time.perf_counter() - lookup_start) * 1000
        await self._emit_stage(
            emit,
            stage="cache_lookup",
            status="completed",
            message="Cache lookup complete.",
            hit=match.hit,
            similarity=round(match.similarity, 4),
            location=location,
            elapsed_ms=round(cache_lookup_ms, 2),
        )

        origin, faq_id, canonical_question, filter_applied, created_at, _, admission_reason, model_rationale = self._provenance_parts(match.provenance)

        if req.cache_enabled and match.hit and match.answer:
            # Cache hit short-circuit: no retrieval/LLM call needed.
            await self._emit_stage(
                emit,
                stage="cache_serve",
                status="completed",
                message="Served answer directly from semantic cache.",
            )
            post_start = time.perf_counter()
            saved = _estimated_cache_hit_savings(req.prompt)
            post_processing_ms = (time.perf_counter() - post_start) * 1000
            total_ms = (time.perf_counter() - start) * 1000
            result = DemoResult(
                answer=match.answer,
                source=SourceType.CACHE,
                similarity_score=match.similarity,
                latency_ms=round(total_ms, 2),
                token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                estimated_cost_usd=0.0,
                actual_saved_usd=saved,
                potential_saved_usd=0.0,
                origin=origin,
                faq_id=faq_id,
                canonical_question=canonical_question,
                filter_applied=filter_applied,
                created_at=created_at,
                served_similarity=match.similarity,
                cache_write_status="served_from_cache",
                cache_write_reason=admission_reason,
                model_rationale=model_rationale,
                rag_used=False,
                tool_events=[],
                cache_lookup_ms=round(cache_lookup_ms, 2),
                retrieval_ms=0.0,
                llm_generation_ms=0.0,
                post_processing_ms=round(post_processing_ms, 2),
                total_ms=round(total_ms, 2),
            )
            self._log_event(req, result)
            logger.info(
                "chat_result source=cache user_id=%s session_id=%s latency_ms=%.2f similarity=%.4f saved_usd=%.8f",
                req.user_id,
                req.session_id,
                result.latency_ms,
                result.similarity_score,
                result.actual_saved_usd,
            )
            return ChatResponse(request=req, result=result)

        rag_used = False
        policy_context = ""
        retrieval_ms = 0.0
        if self._rag_enabled:
            # Stage 2: retrieval (only on miss path when RAG is enabled).
            await self._emit_stage(
                emit,
                stage="retrieval",
                status="started",
                message="RAG enabled, retrieving policy context.",
            )
            retrieval_start = time.perf_counter()
            retrieve_k = max(settings.hr_rag_top_k * 4, settings.hr_rag_top_k)
            raw_chunks = self.retriever.retrieve(req.prompt, k=retrieve_k)
            candidate_chunks = [
                chunk
                for chunk in raw_chunks
                if float(getattr(chunk, "score", 0.0) or 0.0) >= settings.hr_rag_min_score
            ]
            chunks = self._select_chunks_for_location(
                candidate_chunks,
                location=location,
                k=settings.hr_rag_top_k,
            )
            policy_scope, policy_locations = self._infer_policy_scope(chunks)
            policy_locations_label = ",".join(sorted(policy_locations)) if policy_locations else "none"
            profile_context = (
                f"location={location}; policy_scope={policy_scope}; policy_locations={policy_locations_label}"
            )
            policy_context = self._format_retrieved_policy_context(chunks)
            if policy_context:
                rag_used = True
            retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
            await self._emit_stage(
                emit,
                stage="retrieval",
                status="completed",
                message="Retrieval complete.",
                rag_used=rag_used,
                retrieved_count=len(raw_chunks),
                relevant_count=len(chunks),
                policy_scope=policy_scope,
                policy_locations=policy_locations_label,
                min_score=settings.hr_rag_min_score,
                elapsed_ms=round(retrieval_ms, 2),
            )
            if emit is not None and chunks:
                for chunk in chunks[:2]:
                    await emit(
                        {
                            "type": "rag_chunk",
                            "message": self._rag_chunk_preview(chunk),
                        }
                    )

        await self._emit_stage(
            emit,
            stage="llm_generation",
            status="started",
            message="Cache miss, calling LLM.",
        )
        # Stage 3: generation.
        llm_start = time.perf_counter()
        if rag_used:
            llm_response = await self._llm_generate_grounded(
                prompt=req.prompt,
                policy_context=policy_context,
                profile_context=profile_context,
            )
        else:
            llm_response = await self._llm_generate(req.prompt, profile_context=profile_context)
        llm_generation_ms = (time.perf_counter() - llm_start) * 1000
        await self._emit_stage(
            emit,
            stage="llm_generation",
            status="completed",
            message="LLM generation complete.",
            elapsed_ms=round(llm_generation_ms, 2),
            prompt_tokens=llm_response.usage.prompt_tokens,
            completion_tokens=llm_response.usage.completion_tokens,
            total_tokens=llm_response.usage.total_tokens,
        )
        if emit is not None:
            for tool_event in list(llm_response.tool_events):
                await emit({"type": "tool", "message": tool_event})

        llm_cost = estimate_cost_usd(llm_response.usage)
        await self._emit_stage(
            emit,
            stage="storage",
            status="started",
            message="Applying cache storage policy.",
        )
        # Stage 4: storage decision.
        # If the LLM called storage tools, honor that choice.
        # Otherwise use deterministic workshop writeback policy.
        post_start = time.perf_counter()
        potential_saved = llm_cost if (not req.cache_enabled and match.hit) else 0.0
        storage_decision = getattr(llm_response, "storage_decision", "unknown")
        if storage_decision == "primary":
            cache_status = "stored_by_llm_tool_primary"
            cache_reason = "llm_tool_decision"
        else:
            cache_status, cache_reason = self._writeback_after_llm_miss(req=req, llm_text=llm_response.text)
        post_processing_ms = (time.perf_counter() - post_start) * 1000
        total_ms = (time.perf_counter() - start) * 1000
        await self._emit_stage(
            emit,
            stage="storage",
            status="completed",
            message="Storage policy applied.",
            cache_write_status=cache_status,
            cache_write_reason=cache_reason,
            elapsed_ms=round(post_processing_ms, 2),
        )
        await self._emit_stage(
            emit,
            stage="total",
            status="completed",
            message="Request complete.",
            elapsed_ms=round(total_ms, 2),
        )

        result = DemoResult(
            answer=llm_response.text,
            source=SourceType.LLM,
            similarity_score=match.similarity if match.hit else 0.0,
            latency_ms=round(total_ms, 2),
            token_usage=llm_response.usage,
            estimated_cost_usd=llm_cost,
            actual_saved_usd=0.0,
            potential_saved_usd=round(potential_saved, 8),
            origin=CacheOrigin.LLM_LIVE,
            faq_id=faq_id if match.hit else None,
            canonical_question=canonical_question if match.hit else None,
            filter_applied=filter_applied if match.hit else None,
            created_at=None,
            served_similarity=match.similarity if match.hit else None,
            cache_write_status=cache_status,
            cache_write_reason=cache_reason,
            model_rationale=getattr(llm_response, "storage_rationale", None),
            rag_used=rag_used,
            tool_events=list(llm_response.tool_events),
            cache_lookup_ms=round(cache_lookup_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            llm_generation_ms=round(llm_generation_ms, 2),
            post_processing_ms=round(post_processing_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self._log_event(req, result)
        logger.info(
            "chat_result source=llm user_id=%s session_id=%s latency_ms=%.2f similarity=%.4f cost_usd=%.8f rag_used=%s",
            req.user_id,
            req.session_id,
            result.latency_ms,
            result.similarity_score,
            result.estimated_cost_usd,
            rag_used,
        )
        return ChatResponse(request=req, result=result)

    def get_cache_threshold(self) -> float:
        """Return active semantic-cache similarity threshold."""
        return self.cache.get_threshold()

    def set_cache_threshold(self, threshold: float) -> float:
        """Update semantic-cache threshold (applies immediately)."""
        return self.cache.set_threshold(threshold)

    def semantic_similarity(
        self,
        phrase_a: str,
        phrase_b: str,
        embedding_model: str | None = None,
    ) -> SimilarityResult:
        """Compare two phrases using embedding cosine similarity."""
        score, method, selected_model = self.cache.semantic_similarity(
            phrase_a=phrase_a,
            phrase_b=phrase_b,
            embedding_model=embedding_model,
        )
        return SimilarityResult(similarity=round(score, 4), method=method, embedding_model=selected_model)

    def similarity_models(self) -> SimilarityModelsResponse:
        """Return supported embedding models for similarity comparisons."""
        models = self.cache.available_similarity_models()
        return SimilarityModelsResponse(models=models, default_model=models[0] if models else settings.embedding_model)

    def cache_status(self) -> CacheStatusView:
        """Expose cache backend mode/config for admin UI and workshop checks."""
        raw = self.cache.status()
        return CacheStatusView(
            backend=str(raw.get("backend", "redisvl")),
            reason=raw.get("reason"),
            similarity_threshold=float(raw.get("similarity_threshold", self.cache.get_threshold())),
            cache_name=str(raw.get("cache_name", settings.redisvl_cache_name)),
            redis_url=str(raw.get("redis_url", settings.redis_url)),
            use_redisvl=bool(raw.get("use_redisvl", settings.use_redisvl)),
            live_writeback_enabled=self._live_writeback_enabled,
        )

    def init_cache(self, *, similarity_threshold: float, enable_live_writeback: bool = True) -> CacheStatusView:
        """Reinitialize cache backend and set live-writeback policy."""
        self.cache.init(similarity_threshold=similarity_threshold)
        self._live_writeback_enabled = enable_live_writeback
        logger.info(
            "cache_initialized threshold=%.3f live_writeback_enabled=%s",
            similarity_threshold,
            enable_live_writeback,
        )
        return self.cache_status()

    def add_programmatic_cache_entry(
        self,
        *,
        query: str,
        response: str,
        ttl_seconds: int | None = None,
    ) -> CacheAddEntryResult:
        """Add a cache entry explicitly via admin/workshop action."""
        inserted = self.cache.add_programmatic_entry(
            query=query,
            response=response,
            ttl_seconds=ttl_seconds,
        )
        status = "inserted" if inserted else "duplicate"
        logger.info(
            "cache_programmatic_add status=%s ttl_seconds=%s query=%s",
            status,
            ttl_seconds,
            query[:120],
        )
        return CacheAddEntryResult(
            inserted=inserted,
            status=status,
            query=query,
            ttl_seconds=ttl_seconds,
        )

    def get_live_writeback_policy(self) -> LiveWritebackPolicyView:
        """Get whether miss-path LLM responses are eligible for automatic writeback."""
        return LiveWritebackPolicyView(enabled=self._live_writeback_enabled)

    def set_live_writeback_policy(self, enabled: bool) -> LiveWritebackPolicyView:
        """Enable/disable automatic miss-path cache writeback."""
        self._live_writeback_enabled = enabled
        logger.info("live_writeback_policy_updated enabled=%s", enabled)
        return LiveWritebackPolicyView(enabled=self._live_writeback_enabled)

    @staticmethod
    def _applied_filter_label(filters: dict[str, str]) -> str:
        if not filters:
            return "default"
        return ",".join(f"{k}={v}" for k, v in sorted(filters.items()))

    def seed_cache_from_faq(self) -> CacheSeedResult:
        """Seed curated HR FAQ entries into semantic cache."""
        rows = self.faq.list_entries()
        inserted = 0
        attempted = 0
        for entry in rows:
            questions = [entry["question_canonical"], *entry.get("question_variants", [])]
            for response in entry.get("responses", []):
                answer = response.get("answer", "")
                if not answer:
                    continue
                filters = {k: str(v) for k, v in response.get("filters", {}).items()}
                location = normalize_location(filters.get("location"))
                metadata = self._location_metadata(location)
                scope = CacheScope.GLOBAL_USER_FILTER.value if metadata else CacheScope.GLOBAL.value
                for question in questions:
                    attempted += 1
                    was_inserted = self.cache.store_with_metadata(
                        prompt=question,
                        answer=answer,
                        scope=scope,
                        user_id="faq-seed",
                        metadata=metadata,
                        origin=CacheOrigin.FAQ_SEED.value,
                        faq_id=entry.get("faq_id"),
                        canonical_question=entry.get("question_canonical"),
                        filter_applied=self._applied_filter_label(metadata),
                        admission_reason="curated_hr_faq_seed",
                    )
                    if was_inserted:
                        inserted += 1

        skipped = max(0, attempted - inserted)
        return CacheSeedResult(
            inserted=inserted,
            total_faq_entries=len(rows),
            prompts_seeded=attempted,
            skipped=skipped,
        )

    def ensure_curated_cache_seeded(self) -> CacheSeedResult:
        """Idempotently seed curated FAQ cache once per process lifecycle."""
        if self._curated_seed_done:
            rows = self.faq.list_entries()
            logger.info(
                "curated_seed_skipped reason=already_seeded version=%s total_faq_entries=%s",
                self._curated_seed_version,
                len(rows),
            )
            return CacheSeedResult(inserted=0, total_faq_entries=len(rows), prompts_seeded=0, skipped=0)

        logger.info("curated_seed_started version=%s", self._curated_seed_version)
        start = time.perf_counter()
        result = self.seed_cache_from_faq()
        self._curated_seed_done = True
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "curated_seed_completed version=%s inserted=%s skipped=%s attempted=%s duration_ms=%.2f",
            self._curated_seed_version,
            result.inserted,
            result.skipped,
            result.prompts_seeded,
            duration_ms,
        )
        return result

    def get_cache_entries(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        origin: str | None = None,
        user_id: str | None = None,
    ) -> CacheEntriesResponse:
        """Return paginated cache inspector rows for UI/admin."""
        total, items = self.cache.list_entries(
            limit=limit,
            offset=offset,
            origin=origin,
            user_id=user_id,
            metadata_filters={},
        )
        typed_items = [CacheEntryView.model_validate(item) for item in items]
        return CacheEntriesResponse(total=total, items=typed_items)

    def reset_workshop_state(self, reseed: bool = False) -> WorkshopResetResult:
        """Clear cache + telemetry and optionally reseed curated FAQ entries."""
        cache_entries_cleared = self.cache.clear()
        telemetry_events_cleared = len(self.telemetry.events)

        self.telemetry.events = []
        self._curated_seed_done = False

        seeded_inserted = 0
        if reseed:
            seeded = self.ensure_curated_cache_seeded()
            seeded_inserted = seeded.inserted

        logger.info(
            "workshop_state_reset cache_entries_cleared=%s telemetry_events_cleared=%s reseeded=%s seeded_inserted=%s",
            cache_entries_cleared,
            telemetry_events_cleared,
            reseed,
            seeded_inserted,
        )
        return WorkshopResetResult(
            cache_entries_cleared=cache_entries_cleared,
            telemetry_events_cleared=telemetry_events_cleared,
            reseeded=reseed,
            seeded_inserted=seeded_inserted,
        )

    def get_rag_status(self) -> RagStatusView:
        """Return current RAG backend/index status."""
        status = self.retriever.status()
        return RagStatusView(
            enabled=self._rag_enabled,
            backend=status.backend,
            indexed_chunks=status.indexed_chunks,
            source_path=status.source_path,
            last_indexed_at=status.last_indexed_at,
        )

    def reindex_rag(self) -> RagReindexResult:
        """Rebuild HR policy retrieval index from source markdown."""
        result = self.retriever.index()
        status = self.retriever.status()
        logger.info(
            "rag_reindex_complete enabled=%s backend=%s indexed_chunks=%s source_path=%s",
            self._rag_enabled,
            status.backend,
            result.indexed_chunks,
            result.source_path,
        )
        return RagReindexResult(
            enabled=self._rag_enabled,
            backend=status.backend,
            indexed_chunks=result.indexed_chunks,
            source_path=result.source_path,
            last_indexed_at=result.last_indexed_at,
        )

    def set_rag_enabled(self, enabled: bool) -> RagStatusView:
        """Toggle RAG path on/off for miss-time grounding."""
        self._rag_enabled = enabled
        self.retriever = RedisVLHRRetriever() if enabled else NoopHRRetriever()
        status = self.retriever.status()
        logger.info(
            "rag_enabled_updated enabled=%s backend=%s indexed_chunks=%s",
            self._rag_enabled,
            status.backend,
            status.indexed_chunks,
        )
        return RagStatusView(
            enabled=self._rag_enabled,
            backend=status.backend,
            indexed_chunks=status.indexed_chunks,
            source_path=status.source_path,
            last_indexed_at=status.last_indexed_at,
        )
