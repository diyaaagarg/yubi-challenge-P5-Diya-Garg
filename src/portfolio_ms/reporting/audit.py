"""Structured JSONL and in-memory EventSink implementations for audit logging."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from portfolio_ms.domain.protocols import EventSink


def _json_default(value: object) -> object:
    return str(value)


class InMemoryEventSink:
    """Thread-safe in-process EventSink storing structured audit records for inspection."""

    def __init__(self) -> None:
        self._events: list[dict[str, object]] = []
        self._closed: bool = False

    def emit(self, event_type: str, step: int, payload: Mapping[str, object]) -> None:
        if self._closed:
            raise RuntimeError("cannot emit to closed InMemoryEventSink")
        self._events.append(
            {
                "event_type": event_type,
                "step": step,
                "payload": dict(payload),
            }
        )

    def close(self) -> None:
        self._closed = True

    @property
    def events(self) -> tuple[dict[str, object], ...]:
        """Return immutable tuple of emitted event dictionaries."""
        return tuple(self._events)


class JsonlEventSink:
    """Append-only deterministic JSONL EventSink writing one JSON object per line."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._handle: IO[str] = path.open("w", encoding="utf-8", newline="\n")

    @property
    def path(self) -> Path:
        return self._path

    def emit(self, event_type: str, step: int, payload: Mapping[str, object]) -> None:
        record: dict[str, Any] = {
            "event_type": event_type,
            "step": step,
            "payload": dict(payload),
        }
        line = json.dumps(record, sort_keys=True, default=_json_default)
        self._handle.write(line + "\n")

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()


class CompositeEventSink:
    """Fan-out EventSink forwarding every event to multiple downstream sinks."""

    def __init__(self, sinks: Sequence[EventSink]) -> None:
        self._sinks = tuple(sinks)

    def emit(self, event_type: str, step: int, payload: Mapping[str, object]) -> None:
        for sink in self._sinks:
            sink.emit(event_type, step, payload)

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()
