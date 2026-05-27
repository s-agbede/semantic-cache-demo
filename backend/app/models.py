from __future__ import annotations

"""Pydantic API contracts used by backend routes, service, and frontend."""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


LOCATION_GLOBAL = "GLOBAL"
LOCATION_EMEA = "EMEA"
LOCATION_APAC = "APAC"
LOCATION_LATAM = "LATAM"
SUPPORTED_LOCATIONS = {LOCATION_EMEA, LOCATION_APAC, LOCATION_LATAM}

_LOCATION_ALIASES = {
    "EMEA": LOCATION_EMEA,
    "EUROPEMIDDLEEASTAFRICA": LOCATION_EMEA,
    "EUROPEMIDDLEEASTANDAFRICA": LOCATION_EMEA,
    "APAC": LOCATION_APAC,
    "ASIAPACIFIC": LOCATION_APAC,
    "LATAM": LOCATION_LATAM,
    "LATINAMERICA": LOCATION_LATAM,
}


def normalize_location(value: str | None) -> str:
    if value is None:
        return LOCATION_GLOBAL
    token = value.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
    if not token:
        return LOCATION_GLOBAL
    return _LOCATION_ALIASES.get(token, LOCATION_GLOBAL)


class CacheScope(str, Enum):
    GLOBAL = "global"
    GLOBAL_USER_FILTER = "global_user_filter"


class SourceType(str, Enum):
    LLM = "llm"
    CACHE = "cache"
    NO_MATCH = "no_match"


class CacheOrigin(str, Enum):
    FAQ_SEED = "faq_seed"
    LLM_LIVE = "llm_live"


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DemoRequest(StrictBaseModel):
    prompt: str = Field(min_length=2, max_length=4000)
    user_id: str = Field(min_length=3, max_length=128)
    session_id: str = Field(min_length=3, max_length=128)
    cache_enabled: bool = True
    cache_scope: CacheScope = CacheScope.GLOBAL
    location: str | None = Field(default=None, max_length=64)
    # Deprecated fields retained for backward compatibility with prior clients.
    region: str | None = Field(default=None, max_length=64)
    role: str | None = Field(default=None, max_length=64)
    employment_type: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def normalize_location_fields(self) -> "DemoRequest":
        raw_location = self.location or self.region
        canonical = normalize_location(raw_location)
        self.location = canonical
        if self.region is None and canonical in SUPPORTED_LOCATIONS:
            self.region = canonical
        return self


class TokenUsage(StrictBaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def total_matches_components(self) -> "TokenUsage":
        computed = self.prompt_tokens + self.completion_tokens
        if self.total_tokens != computed:
            self.total_tokens = computed
        return self


class DemoResult(StrictBaseModel):
    answer: str = Field(min_length=1)
    source: SourceType
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    token_usage: TokenUsage
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    actual_saved_usd: float = Field(default=0.0, ge=0.0)
    potential_saved_usd: float = Field(default=0.0, ge=0.0)
    origin: CacheOrigin | None = None
    faq_id: str | None = None
    canonical_question: str | None = None
    filter_applied: str | None = None
    created_at: datetime | None = None
    served_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    cache_write_status: str | None = None
    cache_write_reason: str | None = None
    model_rationale: str | None = None
    rag_used: bool = False
    tool_events: list[str] = Field(default_factory=list)
    cache_lookup_ms: float = Field(default=0.0, ge=0.0)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    llm_generation_ms: float = Field(default=0.0, ge=0.0)
    post_processing_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class ChatResponse(StrictBaseModel):
    request: DemoRequest
    result: DemoResult
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SessionCreateResponse(StrictBaseModel):
    user_id: str = Field(min_length=3, max_length=128)
    session_id: str = Field(min_length=3, max_length=128)


class SessionMetrics(StrictBaseModel):
    session_id: str = Field(min_length=1)
    request_count: int = Field(default=0, ge=0)
    llm_call_count: int = Field(default=0, ge=0)
    cache_served_count: int = Field(default=0, ge=0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    actual_saved_usd: float = Field(default=0.0, ge=0.0)
    potential_saved_usd: float = Field(default=0.0, ge=0.0)


class CumulativeMetrics(StrictBaseModel):
    request_count: int = Field(default=0, ge=0)
    llm_call_count: int = Field(default=0, ge=0)
    cache_served_count: int = Field(default=0, ge=0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit_count: int = Field(default=0, ge=0)
    cache_miss_count: int = Field(default=0, ge=0)
    actual_saved_usd: float = Field(default=0.0, ge=0.0)
    potential_saved_usd: float = Field(default=0.0, ge=0.0)


class TelemetryEvent(StrictBaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    user_id: str = Field(min_length=3, max_length=128)
    session_id: str = Field(min_length=3, max_length=128)
    prompt: str = Field(min_length=2, max_length=4000)
    cache_enabled: bool
    cache_scope: CacheScope
    source: SourceType
    location: str | None = Field(default=None, max_length=64)
    region: str | None = Field(default=None, max_length=64)
    role: str | None = Field(default=None, max_length=64)
    similarity_score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    actual_saved_usd: float = Field(ge=0.0)
    potential_saved_usd: float = Field(ge=0.0)

    @field_validator("total_tokens")
    @classmethod
    def validate_total_tokens(cls, value: int, info):
        prompt_tokens = info.data.get("prompt_tokens", 0)
        completion_tokens = info.data.get("completion_tokens", 0)
        expected = prompt_tokens + completion_tokens
        if value != expected:
            raise ValueError(f"total_tokens must equal prompt_tokens + completion_tokens ({expected})")
        return value


class ExportFormat(str, Enum):
    JSON = "json"
    CSV = "csv"


class FAQResponseVariant(StrictBaseModel):
    answer: str = Field(min_length=1, max_length=8000)
    filters: dict[str, str] = Field(default_factory=dict)
    is_default: bool = False


class FAQEntry(StrictBaseModel):
    faq_id: str = Field(min_length=3, max_length=64)
    question_canonical: str = Field(min_length=4, max_length=512)
    question_variants: list[str] = Field(default_factory=list)
    responses: list[FAQResponseVariant] = Field(min_length=1)


class CacheThresholdView(StrictBaseModel):
    similarity_threshold: float = Field(ge=0.0, le=1.0)


class CacheThresholdUpdate(StrictBaseModel):
    similarity_threshold: float = Field(ge=0.0, le=1.0)


class SimilarityRequest(StrictBaseModel):
    phrase_a: str = Field(min_length=1, max_length=4000)
    phrase_b: str = Field(min_length=1, max_length=4000)
    embedding_model: str | None = Field(default=None, max_length=128)


class SimilarityResult(StrictBaseModel):
    similarity: float = Field(ge=0.0, le=1.0)
    method: str = Field(min_length=1)
    embedding_model: str | None = None


class SimilarityModelsResponse(StrictBaseModel):
    models: list[str] = Field(default_factory=list)
    default_model: str = Field(min_length=1)


class CacheSeedResult(StrictBaseModel):
    inserted: int = Field(default=0, ge=0)
    total_faq_entries: int = Field(default=0, ge=0)
    prompts_seeded: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)


class CacheEntryView(StrictBaseModel):
    entry_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)
    origin: CacheOrigin
    faq_id: str | None = None
    canonical_question: str | None = None
    filter_applied: str | None = None
    created_at: datetime
    expires_at: datetime | None = None
    last_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    admission_reason: str | None = None
    model_rationale: str | None = None


class CacheEntriesResponse(StrictBaseModel):
    total: int = Field(default=0, ge=0)
    items: list[CacheEntryView] = Field(default_factory=list)


class CacheStatusView(StrictBaseModel):
    backend: str = Field(min_length=1)
    reason: str | None = None
    similarity_threshold: float = Field(ge=0.0, le=1.0)
    cache_name: str = Field(min_length=1)
    redis_url: str = Field(min_length=1)
    use_redisvl: bool
    live_writeback_enabled: bool


class CacheInitRequest(StrictBaseModel):
    similarity_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    enable_live_writeback: bool = True


class CacheAddEntryRequest(StrictBaseModel):
    query: str = Field(min_length=2, max_length=4000)
    response: str = Field(min_length=1, max_length=8000)
    ttl_seconds: int | None = Field(default=None, ge=1, le=7 * 24 * 60 * 60)


class CacheAddEntryResult(StrictBaseModel):
    inserted: bool
    status: str = Field(min_length=1)
    query: str = Field(min_length=2, max_length=4000)
    ttl_seconds: int | None = Field(default=None, ge=1, le=7 * 24 * 60 * 60)


class LiveWritebackPolicyView(StrictBaseModel):
    enabled: bool = True


class WorkshopResetResult(StrictBaseModel):
    cache_entries_cleared: int = Field(default=0, ge=0)
    telemetry_events_cleared: int = Field(default=0, ge=0)
    reseeded: bool = False
    seeded_inserted: int = Field(default=0, ge=0)


class RagStatusView(StrictBaseModel):
    enabled: bool
    backend: str
    indexed_chunks: int = Field(default=0, ge=0)
    source_path: str
    last_indexed_at: datetime | None = None


class RagReindexResult(StrictBaseModel):
    enabled: bool
    backend: str
    indexed_chunks: int = Field(default=0, ge=0)
    source_path: str
    last_indexed_at: datetime | None = None


class RagConfigUpdate(StrictBaseModel):
    enabled: bool
