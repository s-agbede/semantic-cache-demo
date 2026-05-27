from __future__ import annotations

"""LLM integration layer built on PydanticAI.

Responsibilities:
- Configure OpenAI-backed agent when key is available.
- Expose primary storage tool for model-driven cache decisions.
- Normalize usage/tool outputs into a stable ``LLMResponse`` shape.
"""

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import settings
from .models import TokenUsage

try:
    from pydantic_ai import Agent, RunContext
except Exception:  # pragma: no cover
    Agent = None
    RunContext = None

try:
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider
except Exception:  # pragma: no cover
    OpenAIResponsesModel = None
    OpenAIProvider = None

logger = logging.getLogger(__name__)
PRIMARY_CACHE_TOOL_NAME = "cache_response"
PRIMARY_CACHE_TTL_SECONDS_DEFAULT = 6 * 60 * 60


@dataclass
class LLMResponse:
    text: str
    usage: TokenUsage
    storage_decision: str = "unknown"
    storage_rationale: str | None = None
    tool_events: list[str] = field(default_factory=list)


@dataclass
class CacheToolDeps:
    store_primary: Callable[[str, str, dict[str, str] | None, int | None, str | None], bool]


class LLMClient:
    def __init__(self) -> None:
        self._agent = None
        self._model = settings.openai_model
        self._tool_deps: CacheToolDeps | None = None
        self._init_agent(api_key=settings.openai_api_key)

    @staticmethod
    def _read_key_from_env_file() -> str:
        env_file = Path(".env")
        if not env_file.exists():
            return ""
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip()
        return ""

    def _init_agent(self, api_key: str) -> None:
        if not api_key:
            return
        if Agent is None or OpenAIResponsesModel is None or OpenAIProvider is None:
            return
        if self._agent is not None:
            return
        try:
            provider_model = OpenAIResponsesModel(
                model_name=self._normalize_openai_model_name(self._model),
                provider=OpenAIProvider(api_key=api_key),
            )
            self._agent = Agent(
                model=provider_model,
                system_prompt=(
                    # Keep the prompt explicit about storage-tool behavior so students can
                    # correlate model decisions with observed cache activity in the UI.
                    "You are a friendly HR policy assistant for an internal workshop demo. "
                    "Provide clear, practical answers in a natural conversational tone. "
                    "Use short paragraphs, not bullet points, unless the user explicitly asks for bullets. "
                    "Keep answers concise and helpful. "
                    "After producing each answer, make an explicit storage decision. "
                    "Default behavior: if the answer is policy-grounded, stable, and reusable by other employees, call `cache_response`. "
                    "After producing each answer, you may optionally call `cache_response` once, or skip storage entirely. "
                    "Only skip tool calls when the answer is not reusable (for example: clarifying follow-up, insufficient context, or highly user-specific/private content). "
                    "When you do call a tool, always pass the exact user query and your final answer. "
                    "Include a short `rationale` explaining why this storage decision is appropriate. Be clear on why. "
                    "You will receive `location` and `policy_scope` in user metadata. "
                    "Treat `location` as authoritative when it is EMEA, APAC, or LATAM. "
                    "When location is known, answer directly for that location and avoid conditional phrasing like 'if you are based in'. "
                    "Only include location filters when the final answer is truly location-specific from policy context. "
                    "When both location-specific policy and global fallback policy are present, prefer the location-specific policy for the user's location. "
                    "Use global fallback only when the user's location-specific policy is absent from context. "
                    "Examples that SHOULD typically use `cache_response`: leave entitlement days, carryover limits, sick leave counts, parental leave, and benefits eligibility from the policy context. "
                    "When calling `cache_response`, include `filters` like this: "
                    "`{'location': 'EMEA'}`, `{'location': 'APAC'}`, or `{'location': 'LATAM'}` when the answer depends on location-specific policy. "
                    "If the answer is generic or location evidence is missing, pass `filters={}`. "
                    "If you call a storage tool, keep rationale brief and specific to this answer. "
                    "If you skip storage, you MUST append exactly one machine-readable line: "
                    "<storage_skip_reason>short reason here</storage_skip_reason>"
                ),
            )
            self._register_cache_tools()
            logger.info("pydantic_ai_agent_initialized model=%s", self._model)
        except Exception:
            self._agent = None
            logger.exception("pydantic_ai_agent_init_failed")

    def _register_cache_tools(self) -> None:
        if self._agent is None or RunContext is None:
            return

        @self._agent.tool
        def cache_response(
            ctx: RunContext[CacheToolDeps],
            query: str,
            response: str,
            filters: dict[str, str] | None = None,
            ttl_seconds: int | None = PRIMARY_CACHE_TTL_SECONDS_DEFAULT,
            rationale: str | None = None,
        ) -> str:
            """Cache a query-response pair in the primary semantic cache with optional filters and TTL."""
            deps = ctx.deps
            if deps is None:
                return "Primary cache tool unavailable: no cache deps bound."
            logger.info(
                "tool_call name=%s ttl_seconds=%s filters=%s rationale=%s query=%s",
                PRIMARY_CACHE_TOOL_NAME,
                ttl_seconds,
                filters,
                (rationale or "")[:120],
                query[:120],
            )
            inserted = deps.store_primary(query, response, filters, ttl_seconds, rationale)
            if inserted:
                return "Stored in primary semantic cache."
            return "Primary semantic cache already had an equivalent entry."

    def bind_cache_tools(
        self,
        *,
        primary_store: Callable[[str, str, dict[str, str] | None, int | None, str | None], bool],
    ) -> None:
        self._tool_deps = CacheToolDeps(
            store_primary=primary_store,
        )

    @staticmethod
    def _apply_profile_context(prompt: str, profile_context: str | None) -> str:
        if not profile_context:
            return prompt
        return f"User question: {prompt}\n\nUser metadata: {profile_context}"

    @staticmethod
    def _normalize_openai_model_name(model: str) -> str:
        value = (model or "").strip()
        for prefix in ("openai:", "openai-chat:", "openai-responses:"):
            if value.startswith(prefix):
                return value[len(prefix) :]
        return value or "gpt-4.1-mini"

    def _ensure_agent(self) -> None:
        if self._agent is not None:
            return
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            api_key = self._read_key_from_env_file()
        self._init_agent(api_key=api_key)
        if self._agent is None:
            raise RuntimeError(
                "No LLM provider is configured. Set OPENAI_API_KEY (and optionally OPENAI_MODEL) to enable live responses."
            )

    @staticmethod
    def _usage_from_result(result: object) -> TokenUsage:
        usage = getattr(result, "usage", None)
        if callable(usage):
            try:
                usage = usage()
            except Exception:
                usage = None
        if usage is not None:
            def _pick(name: str, default: int = 0) -> int:
                if isinstance(usage, dict):
                    value = usage.get(name, default)
                else:
                    value = getattr(usage, name, default)
                try:
                    return int(value or 0)
                except Exception:
                    return default

            # Support both OpenAI-style and PydanticAI-style usage naming.
            prompt_tokens = _pick("prompt_tokens")
            if prompt_tokens == 0:
                prompt_tokens = _pick("input_tokens")
            if prompt_tokens == 0:
                prompt_tokens = _pick("request_tokens")

            completion_tokens = _pick("completion_tokens")
            if completion_tokens == 0:
                completion_tokens = _pick("output_tokens")
            if completion_tokens == 0:
                completion_tokens = _pick("response_tokens")

            if prompt_tokens == 0 and completion_tokens == 0:
                total = _pick("total_tokens")
                if total > 0:
                    # Keep a deterministic split when only total is present.
                    prompt_tokens = total // 2
                    completion_tokens = total - prompt_tokens

            return TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
        return TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    @staticmethod
    def _text_from_result(result: object) -> str:
        content = getattr(result, "output", None) or getattr(result, "data", None) or str(result)
        return str(content)

    @staticmethod
    def _extract_skip_reason(text: str) -> tuple[str, str | None]:
        # The prompt asks for a machine-readable skip reason tag when no tool is called.
        # Strip it from final assistant text but keep reason for telemetry/UI explanation.
        if not text:
            return text, None
        pattern = re.compile(r"<storage_skip_reason>\s*(.*?)\s*</storage_skip_reason>", re.DOTALL)
        matches = list(pattern.finditer(text))
        if not matches:
            return text, None
        match = matches[-1]
        reason = match.group(1).strip() or None
        cleaned = (text[: match.start()] + text[match.end() :]).strip()
        return cleaned, reason

    @staticmethod
    def _called_storage_tools(result: object) -> set[str]:
        names: set[str] = set()
        new_messages = getattr(result, "new_messages", None)
        if not callable(new_messages):
            return names
        try:
            messages = new_messages()
        except Exception:
            return names
        for message in messages:
            for part in getattr(message, "parts", []) or []:
                tool_name = getattr(part, "tool_name", None)
                if not isinstance(tool_name, str):
                    continue
                if tool_name == PRIMARY_CACHE_TOOL_NAME:
                    names.add(tool_name)
        return names

    @staticmethod
    def _tool_events(result: object) -> list[str]:
        # Convert provider-specific tool-call envelopes into human-readable activity lines.
        events: list[str] = []
        new_messages = getattr(result, "new_messages", None)
        if not callable(new_messages):
            return events
        try:
            messages = new_messages()
        except Exception:
            return events

        allowed = {PRIMARY_CACHE_TOOL_NAME}
        for message in messages:
            for part in getattr(message, "parts", []) or []:
                tool_name = getattr(part, "tool_name", None)
                if not isinstance(tool_name, str) or tool_name not in allowed:
                    continue

                args = getattr(part, "args", None)
                if args is not None:
                    rationale = None
                    try:
                        parsed = json.loads(args) if isinstance(args, str) else (args or {})
                    except Exception:
                        parsed = {}
                    if isinstance(parsed, dict):
                        raw_rationale = parsed.get("rationale")
                        if isinstance(raw_rationale, str):
                            rationale = raw_rationale.strip()
                    if rationale:
                        detail = rationale if len(rationale) <= 140 else rationale[:137] + "..."
                        events.append(f"Called `{tool_name}` ({detail})")
                    else:
                        events.append(f"Called `{tool_name}`")
                    continue

                content = getattr(part, "content", None)
                if content is not None:
                    detail = str(content).strip().replace("\n", " ")
                    if len(detail) > 140:
                        detail = detail[:137] + "..."
                    events.append(f"`{tool_name}` result: {detail}")
                    continue

                events.append(f"`{tool_name}` activity")
        return events

    @staticmethod
    def _storage_rationale_from_result(result: object, called_tools: set[str]) -> str | None:
        if not called_tools:
            return None
        new_messages = getattr(result, "new_messages", None)
        if not callable(new_messages):
            return None
        try:
            messages = new_messages()
        except Exception:
            return None
        for message in messages:
            for part in getattr(message, "parts", []) or []:
                tool_name = getattr(part, "tool_name", None)
                if not isinstance(tool_name, str) or tool_name not in called_tools:
                    continue
                args = getattr(part, "args", None)
                try:
                    parsed = json.loads(args) if isinstance(args, str) else (args or {})
                except Exception:
                    parsed = {}
                if isinstance(parsed, dict):
                    rationale = parsed.get("rationale")
                    if isinstance(rationale, str) and rationale.strip():
                        return rationale.strip()
        return None

    def _ensure_storage_decision(self, *, called_tools: set[str], query: str) -> str:
        # Map tool calls to a single storage decision consumed by the service layer.
        if PRIMARY_CACHE_TOOL_NAME in called_tools:
            logger.info("llm_storage_decision decision=primary query=%s", query[:120])
            return "primary"
        logger.info("llm_storage_decision decision=none query=%s", query[:120])
        return "none"

    async def agenerate(
        self,
        prompt: str,
        *,
        cache_query: str | None = None,
        profile_context: str | None = None,
    ) -> LLMResponse:
        self._ensure_agent()
        try:
            run_prompt = self._apply_profile_context(prompt, profile_context)
            result = await self._agent.run(run_prompt, deps=self._tool_deps)
            raw_text = self._text_from_result(result)
            text, skip_reason = self._extract_skip_reason(raw_text.strip())
            query = cache_query or prompt
            called_tools = self._called_storage_tools(result)
            storage_decision = self._ensure_storage_decision(called_tools=called_tools, query=query)
            storage_rationale = self._storage_rationale_from_result(result, called_tools)
            if not storage_rationale and storage_decision == "none":
                storage_rationale = skip_reason
            usage = self._usage_from_result(result)
            tool_events = self._tool_events(result)
            return LLMResponse(
                text=text,
                usage=usage,
                storage_decision=storage_decision,
                storage_rationale=storage_rationale,
                tool_events=tool_events,
            )
        except Exception as exc:
            logger.exception("pydantic_ai_generation_failed")
            raise RuntimeError(f"LLM generation failed: {exc}") from exc

    def generate(
        self,
        prompt: str,
        *,
        cache_query: str | None = None,
        profile_context: str | None = None,
    ) -> LLMResponse:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self._ensure_agent()
            try:
                run_prompt = self._apply_profile_context(prompt, profile_context)
                result = self._agent.run_sync(run_prompt, deps=self._tool_deps)
                raw_text = self._text_from_result(result)
                text, skip_reason = self._extract_skip_reason(raw_text.strip())
                query = cache_query or prompt
                called_tools = self._called_storage_tools(result)
                storage_decision = self._ensure_storage_decision(called_tools=called_tools, query=query)
                storage_rationale = self._storage_rationale_from_result(result, called_tools)
                if not storage_rationale and storage_decision == "none":
                    storage_rationale = skip_reason
                usage = self._usage_from_result(result)
                tool_events = self._tool_events(result)
                return LLMResponse(
                    text=text,
                    usage=usage,
                    storage_decision=storage_decision,
                    storage_rationale=storage_rationale,
                    tool_events=tool_events,
                )
            except Exception as exc:
                logger.exception("pydantic_ai_generation_failed")
                raise RuntimeError(f"LLM generation failed: {exc}") from exc
        raise RuntimeError("generate() called in async context; use agenerate() instead.")

    def generate_grounded(self, prompt: str, policy_context: str, profile_context: str) -> LLMResponse:
        grounded_prompt = (
            f"User question: {prompt}\n\n"
            f"User metadata: {profile_context}\n\n"
            f"HR policy context:\n{policy_context}\n\n"
            "Respond using only the HR policy context. "
            "Use a friendly, conversational style and avoid bullet points unless the user asks for them. "
            "Treat location metadata as authoritative when available and answer directly for that location without conditional hedge phrasing. "
            "If both location-specific and global fallback policy appear in context, use location-specific policy for the user's location and use fallback only when location-specific policy is missing. "
            "If context does not support additional claims, say so briefly."
        )
        return self.generate(grounded_prompt, cache_query=prompt)

    async def agenerate_grounded(self, prompt: str, policy_context: str, profile_context: str) -> LLMResponse:
        grounded_prompt = (
            f"User question: {prompt}\n\n"
            f"User metadata: {profile_context}\n\n"
            f"HR policy context:\n{policy_context}\n\n"
            "Respond using only the HR policy context. "
            "Use a friendly, conversational style and avoid bullet points unless the user asks for them. "
            "Treat location metadata as authoritative when available and answer directly for that location without conditional hedge phrasing. "
            "If both location-specific and global fallback policy appear in context, use location-specific policy for the user's location and use fallback only when location-specific policy is missing. "
            "If context does not support additional claims, say so briefly."
        )
        return await self.agenerate(grounded_prompt, cache_query=prompt)
