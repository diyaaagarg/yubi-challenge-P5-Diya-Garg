"""Generic Open/Closed plugin registry for strategy, rule, source, and executor factories.

SOLID (O - Open/Closed): New optimizers, compliance rules, price sources, and scenarios
register themselves in a Registry without modifying core orchestration or simulation code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class DuplicateRegistrationError(ValueError):
    """Raised when registering a key that already exists in a Registry."""


class UnknownComponentError(KeyError):
    """Raised when requesting a component key that is not registered."""


class Registry(Generic[T]):
    """Typed registry mapping normalized string names to component factories."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Register a factory under ``name``; raises on blank or duplicate keys."""
        key = name.strip().lower()
        if not key:
            raise ValueError(f"{self._kind} registry key must not be blank")
        if key in self._items:
            raise DuplicateRegistrationError(f"{self._kind} {key!r} is already registered")
        self._items[key] = factory

    def get(self, name: str) -> Callable[..., T]:
        """Retrieve a registered factory by name or raise UnknownComponentError."""
        key = name.strip().lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise UnknownComponentError(f"unknown {self._kind} {name!r}; available: {available}")
        return self._items[key]

    def create(self, name: str, *args: object, **kwargs: object) -> T:
        """Instantiate a registered component using its stored factory."""
        factory = self.get(name)
        return factory(*args, **kwargs)

    def keys(self) -> tuple[str, ...]:
        """Return sorted tuple of registered component names."""
        return tuple(sorted(self._items))

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._items
