from __future__ import annotations

"""In-memory telemetry store for session/cumulative workshop metrics."""

import csv
import io
import logging
from dataclasses import dataclass, field
from statistics import mean

from .models import CumulativeMetrics, SessionMetrics, TelemetryEvent

logger = logging.getLogger(__name__)


@dataclass
class TelemetryStore:
    events: list[TelemetryEvent] = field(default_factory=list)

    def add(self, event: TelemetryEvent) -> None:
        self.events.append(event)
        logger.debug(
            "telemetry_event_added session_id=%s user_id=%s source=%s latency_ms=%.2f",
            event.session_id,
            event.user_id,
            event.source.value,
            event.latency_ms,
        )

    def by_session(self, session_id: str) -> list[TelemetryEvent]:
        return [e for e in self.events if e.session_id == session_id]

    def session_metrics(self, session_id: str) -> SessionMetrics:
        # Session metrics power the "active user" mode in the UI.
        rows = self.by_session(session_id)
        if not rows:
            return SessionMetrics(session_id=session_id)
        llm_calls = sum(1 for e in rows if e.source.value == "llm")
        cache_served = sum(1 for e in rows if e.source.value == "cache")
        return SessionMetrics(
            session_id=session_id,
            request_count=len(rows),
            llm_call_count=llm_calls,
            cache_served_count=cache_served,
            avg_latency_ms=round(mean(e.latency_ms for e in rows), 2),
            total_cost_usd=round(sum(e.estimated_cost_usd for e in rows), 8),
            actual_saved_usd=round(sum(e.actual_saved_usd for e in rows), 8),
            potential_saved_usd=round(sum(e.potential_saved_usd for e in rows), 8),
        )

    def cumulative_metrics(self) -> CumulativeMetrics:
        # Cumulative metrics power workshop-wide savings counters.
        if not self.events:
            return CumulativeMetrics()
        llm_calls = sum(1 for e in self.events if e.source.value == "llm")
        cache_served = sum(1 for e in self.events if e.source.value == "cache")
        return CumulativeMetrics(
            request_count=len(self.events),
            llm_call_count=llm_calls,
            cache_served_count=cache_served,
            avg_latency_ms=round(mean(e.latency_ms for e in self.events), 2),
            total_cost_usd=round(sum(e.estimated_cost_usd for e in self.events), 8),
            cache_hit_count=cache_served,
            cache_miss_count=llm_calls,
            actual_saved_usd=round(sum(e.actual_saved_usd for e in self.events), 8),
            potential_saved_usd=round(sum(e.potential_saved_usd for e in self.events), 8),
        )

    def export_json(self) -> list[dict]:
        return [row.model_dump(mode="json") for row in self.events]

    def export_csv_text(self) -> str:
        if not self.events:
            return ""
        output = io.StringIO()
        rows = self.export_json()
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue()
