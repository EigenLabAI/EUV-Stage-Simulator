"""Shared numerical conventions (specification §00)."""

from __future__ import annotations

import numpy as np


def rel_l2(u, u_ref, eps: float = 1e-300) -> float:
    """``||u - u_ref||_2 / max(||u_ref||_2, eps)``."""
    u, r = np.asarray(u), np.asarray(u_ref)
    return float(np.linalg.norm(u - r) / max(np.linalg.norm(r), eps))


def observed_order(e_h: float, e_h2: float, ratio: float = 2.0) -> float:
    """``p = log(e_h / e_{h/2}) / log(2)`` for a refinement by ``ratio``."""
    return float(np.log(e_h / e_h2) / np.log(ratio))


def check(name: str, value: float, limit: float, kind: str = "<=") -> dict:
    """One validation record: passes when ``value <= limit`` (or ``>=``)."""
    ok = bool(value <= limit) if kind == "<=" else bool(value >= limit)
    return {"check": name, "value": float(value), "limit": float(limit), "kind": kind, "pass": ok}
