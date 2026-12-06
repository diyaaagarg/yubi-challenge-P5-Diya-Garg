"""In-process typed MessageBus implementing EventSink (swappable for Kafka/Redpanda)."""

from __future__ import annotations

from collections.abc import Mapping

from portfolio_ms.domain.protocols import EventSink
from portfolio_ms.reporting.audit import InMemoryEventSink


class MessageBus:
    """EventSink-compatible message bus decoupling multi-agent communication and audit logging."""

    def __init__(self, sink: EventSink | None = None) -> None:
        self._sink: EventSink = InMemoryEventSink() if sink is None else sink
        self._message_count: int = 0

    def emit(self, event_type: str, step: int, payload: Mapping[str, object]) -> None:
        """Publish an event onto the bus and forward to the configured EventSink."""
        self._message_count += 1
        enriched = dict(payload)
        enriched.setdefault("seq", self._message_count)
        self._sink.emit(event_type, step, enriched)

    def close(self) -> None:
        """Close the underlying EventSink."""
        self._sink.close()

    @property
    def message_count(self) -> int:
        return self._message_count

    @property
    def sink(self) -> EventSink:
        return self._sink
