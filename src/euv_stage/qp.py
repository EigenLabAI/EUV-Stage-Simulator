"""A small quadratic-programme solver for model predictive control.

``minimise  1/2 x' P x + q' x    subject to    l <= A x <= u``

by the alternating direction method of multipliers in the operator-splitting form
of Stellato et al. (the algorithm behind OSQP), with fixed step ``rho`` and
over-relaxation ``alpha``. The matrix ``P + sigma I + rho A'A`` is factorised once
(:class:`QP`), so a controller that changes only ``q``, ``l`` and ``u`` between
samples pays two triangular solves per iteration and can warm-start from the
previous solution. The problem is scaled internally (unit mean curvature, unit
constraint rows) and the unconstrained minimiser is tried first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass
class Solution:
    x: np.ndarray
    y: np.ndarray  # multipliers of l <= A x <= u
    iterations: int
    primal_residual: float
    dual_residual: float
    converged: bool


class QP:
    def __init__(
        self,
        P: np.ndarray,
        A: np.ndarray,
        rho: float | None = None,
        sigma: float = 1e-9,
        alpha: float = 1.6,
    ):
        P0, A0 = np.asarray(P, float), np.asarray(A, float)
        n = P0.shape[0]
        # scale the cost to unit mean curvature and every constraint row to unit norm,
        # so that the tolerances mean the same whatever the units of the problem
        self.c = n / np.trace(P0)
        self.d = 1.0 / np.maximum(np.linalg.norm(A0, axis=1), 1e-300)
        self.P0, self.A0 = P0, A0
        self.P = P0 * self.c
        self.A = A0 * self.d[:, None]
        if rho is None:
            rho = float(np.sqrt(np.trace(self.P) / max(np.trace(self.A.T @ self.A), 1e-300)))
        self.rho, self.sigma, self.alpha = rho, sigma, alpha
        self._chol = cho_factor(self.P + self.sigma * np.eye(n) + rho * self.A.T @ self.A)
        self._free = cho_factor(self.P)
        self._x = np.zeros(n)
        self._z = np.zeros(self.A.shape[0])
        self._y = np.zeros(self.A.shape[0])

    def reset(self) -> None:
        self._x[:] = 0
        self._z[:] = 0
        self._y[:] = 0

    def solve(
        self,
        q,
        l,
        u,
        max_iter: int = 400,
        eps_abs: float = 1e-7,
        eps_rel: float = 1e-7,
        warm: bool = True,
        check_every: int = 5,
    ) -> Solution:
        P, A, rho, sig, al = self.P, self.A, self.rho, self.sigma, self.alpha
        q = np.asarray(q, float) * self.c
        l, u = np.asarray(l, float) * self.d, np.asarray(u, float) * self.d
        if np.any(l > u):
            raise ValueError("infeasible bounds: l > u")
        if not warm:
            self.reset()
        # the unconstrained minimiser, when feasible, is the answer
        x = cho_solve(self._free, -q)
        Ax = A @ x
        if np.all(Ax >= l) and np.all(Ax <= u):
            self._x, self._z, self._y = x, Ax, np.zeros(A.shape[0])
            return Solution(x.copy(), self._y.copy(), 0, 0.0, 0.0, True)
        x, z, y = self._x, np.clip(self._z, l, u), self._y
        it, rp, rd, ok = 0, np.inf, np.inf, False
        for it in range(1, max_iter + 1):
            xt = cho_solve(self._chol, sig * x - q + A.T @ (rho * z - y))
            zt = A @ xt
            x = al * xt + (1 - al) * x
            zr = al * zt + (1 - al) * z
            z_new = np.clip(zr + y / rho, l, u)
            y = y + rho * (zr - z_new)
            z = z_new
            if it % check_every == 0 or it == max_iter:
                Ax = A @ x
                rp = float(np.max(np.abs(Ax - z)))
                rd = float(np.max(np.abs(P @ x + q + A.T @ y)))
                ep = eps_abs + eps_rel * max(np.max(np.abs(Ax)), np.max(np.abs(z)))
                ed = eps_abs + eps_rel * max(
                    np.max(np.abs(P @ x)), np.max(np.abs(A.T @ y)), np.max(np.abs(q))
                )
                if rp <= ep and rd <= ed:
                    ok = True
                    break
        self._x, self._z, self._y = x, z, y
        return Solution(x.copy(), y * self.d / self.c, it, rp, rd, ok)


def kkt_residual(P, q, A, l, u, x, y) -> dict:
    """Violations of the optimality conditions: stationarity, feasibility and
    complementary slackness (multiplier sign against the active side)."""
    Ax = A @ x
    stat = float(np.max(np.abs(P @ x + q + A.T @ y)))
    feas = float(max(np.max(l - Ax), np.max(Ax - u), 0.0))
    comp = float(np.max(np.abs(np.minimum(y, 0) * (Ax - l)) + np.abs(np.maximum(y, 0) * (u - Ax))))
    return {"stationarity": stat, "feasibility": feas, "complementarity": comp}
