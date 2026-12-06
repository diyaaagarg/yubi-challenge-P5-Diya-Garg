"""Deterministic discrete-step simulation clock."""

from __future__ import annotations


class StepClock:
    """Discrete trading-day clock implementing the :class:`Clock` Protocol."""

    def __init__(self, initial_step: int = 0) -> None:
        if initial_step < 0:
            raise ValueError("initial_step must be non-negative")
        self._initial_step = initial_step
        self._step = initial_step

    def current_step(self) -> int:
        """Return the current discrete simulation step index."""
        return self._step

    def advance(self) -> int:
        """Advance the clock by one trading day and return the new step index."""
        self._step += 1
        return self._step

    def reset(self) -> None:
        """Reset the clock back to its initial step."""
        self._step = self._initial_step
