"""The common engine contract (specification §00).

Time-domain engines implement ``initialize / advance / observe / checkpoint``;
stateless frequency-domain engines implement ``solve``. Rendering and random
sampling stay outside the deterministic physics: an engine receives an
explicit ``numpy.random.Generator`` when it needs one.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TimeEngine(Protocol):
    name: str

    def initialize(self, config: dict) -> Any: ...
    def advance(self, state: Any, inputs: Any, dt: float) -> Any: ...
    def observe(self, state: Any) -> Any: ...
    def checkpoint(self, state: Any) -> dict: ...


@runtime_checkable
class SolveEngine(Protocol):
    name: str

    def solve(self, inputs: Any) -> Any: ...
