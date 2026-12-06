"""Controllers for one stage axis, all behind one interface.

``reset(traj)`` hands the controller the whole reference (it may look ahead);
``step(k, y)`` returns the force command for sample ``k`` from the newest available
measurement ``y``; ``applied(u)`` tells it what the actuator delivered after
saturation.

* :class:`PID`: parallel PID with a filtered derivative, back-calculation or clamping
  anti-windup, an optional notch, and model feedforward;
* :class:`LQG`: state feedback on a Kalman estimate with an estimated disturbance
  force (offset-free without an integrator). ``q_process``, white force noise assumed
  at the plant input, is the robustness knob: raising it recovers the margins of the
  state feedback (loop transfer recovery) at the cost of some noise;
* :class:`MPC`: the same estimator, with the feedback computed by a constrained
  finite-horizon quadratic programme.

Feedback acts on deviations from a reference state and force ``(x_ref, u_ff)`` built
from the trajectory, so all three share the same feedforward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from .plant import Axis, Discrete
from .qp import QP
from .trajectory import Trajectory


# ----------------------------------------------------------------- feedforward
@dataclass
class Feedforward:
    """``u_ff = m a + c v + k x`` from a model of the axis.

    Under a zero-order hold a mass obeys ``x[k+1] - 2 x[k] + x[k-1] =
    dt^2 (u[k] + u[k-1]) / (2 m)``. With ``discrete=True`` the mass term is therefore
    built from the second difference ``s`` of the sampled reference,
    ``u[k] = m (s[k] + s[k+1]) / 2``, which reproduces the samples of a
    constant-jerk reference exactly and leaves no net error after a jerk switch.
    Otherwise the continuous acceleration is evaluated ``advance`` samples ahead (half
    a sample compensates the hold to first order)."""

    axis: Axis
    advance: float = 0.5
    scale_mass: float = 1.0  # model error: feedforward mass / true nominal mass
    discrete: bool = True

    def reference(self, traj: Trajectory) -> tuple[np.ndarray, np.ndarray]:
        """``(x_ref (N, n), u_ff (N,))`` for the states of ``axis.model()``."""
        ax = self.axis
        N = traj.t.size
        w2 = [(2 * np.pi * m.freq) ** 2 for m in ax.modes]
        shift = sum(m.alpha / w for m, w in zip(ax.modes, w2, strict=True))
        # modes follow the force quasi-statically: eta = a / w^2; y = x + sum alpha eta
        x = traj.r - shift * traj.a
        v = traj.v - shift * traj.j
        xr = np.zeros((N, 2 + 2 * len(ax.modes)))
        xr[:, 0], xr[:, 1] = x, v
        for i, w in enumerate(w2):
            xr[:, 2 + 2 * i], xr[:, 3 + 2 * i] = traj.a / w, traj.j / w
        k = np.arange(N) + self.advance
        ahead = lambda q: np.interp(k, np.arange(N), q)  # noqa: E731
        if self.discrete and N > 3:
            dt = traj.dt
            s = np.empty(N)
            s[1:-1] = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt**2
            # ends: ghost samples that continue the motion at the end velocity
            s[0] = 2 * (x[1] - x[0] - v[0] * dt) / dt**2
            s[-1] = 2 * (x[-2] - x[-1] + v[-1] * dt) / dt**2
            acc = s.copy()
            acc[:-1] = 0.5 * (s[:-1] + s[1:])
        else:
            acc = ahead(traj.a)
        u = self.scale_mass * ax.mass * acc + ahead(ax.damping * v + ax.stiffness * x)
        if self.discrete and N > 3:
            # the feedback follows what the model does under this force, so it has
            # nothing to correct when the model is right (the sampled response lags
            # the reference by dt^2 a / 4 while accelerating, and not at all otherwise)
            md = ax.model().sampled(traj.dt)
            A, B = md.A, md.B[:, 0] / self.scale_mass
            xr[0, 0] += traj.dt**2 * s[0] / 4  # as if the motion had begun a sample earlier
            for i in range(N - 1):
                xr[i + 1] = A @ xr[i] + B * u[i]
        return xr, u


def no_feedforward(axis: Axis, traj: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    xr = np.zeros((traj.t.size, 2 + 2 * len(axis.modes)))
    xr[:, 0], xr[:, 1] = traj.r, traj.v
    return xr, np.zeros(traj.t.size)


# ------------------------------------------------------------------------ PID
def pid_gains(mass: float, bandwidth: float) -> dict:
    """Rule-of-thumb PID for a mass: crossover at ``bandwidth`` [Hz], lead from
    ``f/3`` to ``3 f``, integrator up to ``f/10`` (about 45 degrees of phase margin
    before delay)."""
    wc = 2 * np.pi * bandwidth
    kp = mass * wc**2 / 3
    return {"kp": kp, "ki": kp * wc / 10, "kd": kp * (3 / wc - 1 / (3 * wc)), "tf": 1 / (3 * wc)}


@dataclass
class Notch:
    """Biquad notch at ``freq`` [Hz] (Tustin with frequency pre-warping)."""

    freq: float
    depth: float = 0.05  # gain at the centre
    width: float = 0.3  # damping of the denominator

    def coefficients(self, dt: float):
        w = 2 / dt * np.tan(np.pi * self.freq * dt)
        zn, zd = self.depth * self.width, self.width
        c = 2 / dt
        b = np.array(
            [c * c + 2 * zn * w * c + w * w, 2 * w * w - 2 * c * c, c * c - 2 * zn * w * c + w * w]
        )
        a = np.array(
            [c * c + 2 * zd * w * c + w * w, 2 * w * w - 2 * c * c, c * c - 2 * zd * w * c + w * w]
        )
        return b / a[0], a / a[0]

    def response(self, f, dt: float) -> np.ndarray:
        b, a = self.coefficients(dt)
        zi = np.exp(-2j * np.pi * np.asarray(f, float) * dt)
        return (b[0] + b[1] * zi + b[2] * zi**2) / (a[0] + a[1] * zi + a[2] * zi**2)


class PID:
    name = "PID"

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        tf: float,
        dt: float,
        feedforward: Feedforward | None = None,
        antiwindup: str = "back",
        notch: Notch | None = None,
        axis: Axis | None = None,
        delay: int = 0,
    ):
        if antiwindup not in ("back", "clamp", "none"):
            raise ValueError("antiwindup must be 'back', 'clamp' or 'none'")
        self.kp, self.ki, self.kd, self.tf, self.dt = kp, ki, kd, tf, dt
        self.ff, self.aw, self.notch, self.axis = feedforward, antiwindup, notch, axis
        self.delay = delay  # the reference is delayed like the measurement
        self.tt = np.sqrt(kd / ki) if ki > 0 and kd > 0 else (kp / ki if ki > 0 else 1.0)
        self._nb = notch.coefficients(dt) if notch else None

    @classmethod
    def tuned(cls, axis: Axis, bandwidth: float, dt: float, feedforward: bool = True, **kw):
        g = pid_gains(axis.mass, bandwidth)
        return cls(
            g["kp"],
            g["ki"],
            g["kd"],
            g["tf"],
            dt,
            Feedforward(axis) if feedforward is True else (feedforward or None),
            axis=axis,
            **kw,
        )

    def reset(self, traj: Trajectory) -> None:
        self.r, self.uff = traj.r, np.zeros(traj.t.size)
        if self.ff:
            xr, self.uff = self.ff.reference(traj)
            self.r = xr @ self.ff.axis.model().C[0]
        self.start = float(self.r[0])  # where the feedback expects the stage at k = 0
        self.i = self.d = self.e_prev = 0.0
        self.first = True
        self.nx = np.zeros(2)  # notch state (transposed direct form II)
        self.u_cmd = 0.0

    def step(self, k: int, y: float) -> float:
        dt = self.dt
        e = self.r[max(k - self.delay, 0)] - y
        if self.first:
            self.e_prev, self.first = e, False
        self.d = (self.tf * self.d + self.kd * (e - self.e_prev)) / (self.tf + dt)
        self.e_prev = e
        u_fb = self.kp * e + self.i + self.d
        if self._nb is not None:
            b, a = self._nb
            out = b[0] * u_fb + self.nx[0]
            self.nx[0] = b[1] * u_fb - a[1] * out + self.nx[1]
            self.nx[1] = b[2] * u_fb - a[2] * out
            u_fb = out
        self._e = e
        self.u_cmd = u_fb + self.uff[k]
        return self.u_cmd

    def applied(self, u: float) -> None:
        sat = u != self.u_cmd
        if self.aw == "back":
            self.i += (self.ki * self._e + (u - self.u_cmd) / self.tt) * self.dt
        elif self.aw == "clamp":
            if not (sat and np.sign(self._e) == np.sign(self.u_cmd)):
                self.i += self.ki * self._e * self.dt
        else:
            self.i += self.ki * self._e * self.dt

    def response(self, f) -> np.ndarray:
        """Frequency response of the feedback part, error to force."""
        z = np.exp(2j * np.pi * np.asarray(f, float) * self.dt)
        C = (
            self.kp
            + self.ki * self.dt / (z - 1)
            + self.kd * (z - 1) / ((self.tf + self.dt) * z - self.tf)
        )
        return C * (self.notch.response(f, self.dt) if self.notch else 1.0)


# --------------------------------------------------------------------- Kalman
class Kalman:
    """Kalman filter for an axis model with an unknown force and a delayed sensor.

    Augmented state ``(x, d, s_1 .. s_D)``: ``d`` is a random-walk disturbance force
    entering like the actuator, and ``s_i`` holds the output ``i`` samples ago, so
    that the filter is consistent with a sensor delay of ``D`` samples."""

    def __init__(
        self,
        model: Discrete,
        sigma_meas: float,
        q_force: float,
        q_process: float = 0.0,
        delay: int = 0,
    ):
        n, D = model.n, delay
        na = n + 1 + D
        A = np.zeros((na, na))
        A[:n, :n] = model.A
        A[:n, n] = model.E[:, 0]
        A[n, n] = 1
        C = np.zeros((1, na))
        if D:
            A[n + 1, :n] = model.C[0]
            for i in range(1, D):
                A[n + 1 + i, n + i] = 1
            C[0, -1] = 1
        else:
            C[0, :n] = model.C[0]
        B = np.zeros(na)
        B[:n] = model.B[:, 0]
        Q = np.zeros((na, na))
        Q[:n, :n] = q_process * np.outer(model.E[:, 0], model.E[:, 0])
        Q[n, n] = q_force
        self.A, self.B, self.C, self.Q, self.R = A, B, C, Q, sigma_meas**2
        self.n, self.na, self.model = n, na, model
        self.Cx = np.zeros(na)
        self.Cx[:n] = model.C[0]
        self.reset()

    def reset(self, x0=None, p0: float = 1e-10) -> None:
        self.x = np.zeros(self.na)
        if x0 is not None:
            self.x[: self.n] = x0
            self.x[self.n + 1 :] = self.model.C[0] @ np.asarray(x0)
        self.P = np.eye(self.na) * p0
        self.P[self.n, self.n] = 1e-2

    def steady(self, iterations: int = 200000, tol: float = 1e-12) -> np.ndarray:
        """Iterate the Riccati recursion to its fixed point; returns the gain."""
        P = self.P
        K = np.zeros(self.na)
        for it in range(iterations):
            P = self.A @ P @ self.A.T + self.Q
            S = (self.C @ P @ self.C.T)[0, 0] + self.R
            K_new = (P @ self.C.T)[:, 0] / S
            P = P - np.outer(K_new, self.C @ P)
            # a delayed sensor tells the filter nothing for the first samples: the gain
            # stands still there, which is not convergence
            if it > 100 * self.na and np.max(np.abs(K_new - K) / (np.abs(K_new) + 1e-300)) < tol:
                K = K_new
                break
            K = K_new
        self.P = 0.5 * (P + P.T)
        return K

    def update(self, y: float) -> None:
        """Measurement update with the reading that has just arrived."""
        PC = self.P @ self.C[0]
        S = self.C[0] @ PC + self.R
        K = PC / S
        self.innovation, self.S = y - self.C[0] @ self.x, S
        self.x = self.x + K * self.innovation
        self.P = self.P - np.outer(K, PC)

    def predict(self, u: float) -> None:
        self.x = self.A @ self.x + self.B * u
        self.P = self.A @ self.P @ self.A.T + self.Q

    @property
    def state(self) -> np.ndarray:
        return self.x[: self.n]

    @property
    def force(self) -> float:
        return float(self.x[self.n])

    @property
    def output_variance(self) -> float:
        """Variance of the estimated present position."""
        return float(self.Cx @ self.P @ self.Cx)


def dlqr(A, B, Q, R, iterations: int = 100000, tol: float = 1e-13):
    """Discrete LQR gain ``K`` (``u = -K x``) and cost matrix ``P``.

    Started from scipy's Riccati solution and polished by the dynamic-programming
    recursion until the gain stops changing: with positions in metres and forces in
    newtons the entries of ``P`` span many decades and the direct solver alone is
    not always accurate."""
    try:
        P = solve_discrete_are(A, B, Q, R)
    except (np.linalg.LinAlgError, ValueError):
        P = np.array(Q, float)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    for _ in range(iterations):
        P = Q + A.T @ P @ (A - B @ K)
        P = 0.5 * (P + P.T)
        K_new = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        done = np.max(np.abs(K_new - K) / (np.abs(K_new) + 1e-300)) < tol
        K = K_new
        if done:
            break
    return K, P


def default_weights(model: Discrete, axis: Axis, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """LQR weights that put the position loop near ``bandwidth`` [Hz]: position error
    weighted 1, velocity by ``1/wc^2``, force by ``1/(m wc^2)^2``."""
    wc = 2 * np.pi * bandwidth
    Q = np.zeros((model.n, model.n))
    Q += np.outer(model.C[0], model.C[0])
    Q[1, 1] += 1 / wc**2
    return Q, np.array([[1 / (axis.mass * wc**2) ** 2]])


class LQG:
    name = "LQG"

    def __init__(
        self,
        axis: Axis,
        dt: float,
        bandwidth: float = 150.0,
        sigma_meas: float = 0.3e-9,
        q_force: float = 1e-6,
        q_process: float = 1e-2,
        delay: int = 0,
        feedforward: Feedforward | bool = True,
        Q=None,
        R=None,
    ):
        self.axis, self.dt = axis, dt
        self.model = axis.model().sampled(dt)
        Qd, Rd = default_weights(self.model, axis, bandwidth)
        self.Q, self.R = (Qd if Q is None else Q), (Rd if R is None else R)
        self.K, self.Pf = dlqr(self.model.A, self.model.B, self.Q, self.R)
        self.kf = Kalman(self.model, sigma_meas, q_force, q_process, delay)
        self.ff = Feedforward(axis) if feedforward is True else (feedforward or None)

    def reset(self, traj: Trajectory) -> None:
        self.xr, self.uff = self.ff.reference(traj) if self.ff else no_feedforward(self.axis, traj)
        self.kf.reset(self.xr[0])
        self.start = float(self.xr[0] @ self.model.C[0])
        self.u_cmd = 0.0
        self.var = np.zeros(traj.t.size)

    def feedback(self, k: int, dx: np.ndarray) -> float:
        return float(-(self.K @ dx)[0])

    def step(self, k: int, y: float) -> float:
        self.kf.update(y)
        self.var[k] = self.kf.output_variance
        self.u_cmd = self.uff[k] + self.feedback(k, self.kf.state - self.xr[k]) - self.kf.force
        return self.u_cmd

    def applied(self, u: float) -> None:
        self.kf.predict(u)

    def response(self, f) -> np.ndarray:
        """Frequency response of the feedback path, error to force, with the Kalman
        filter at its steady state (the feedforward is outside the loop)."""
        import copy

        kf = copy.deepcopy(self.kf)
        kf.reset()
        Kf = kf.steady()
        na = kf.na
        Lg = np.zeros(na)
        Lg[: kf.n], Lg[kf.n] = self.K[0], 1.0
        IKC = np.eye(na) - np.outer(Kf, kf.C[0])
        Acl = kf.A - np.outer(kf.B, Lg)
        Ac, Bc, Cc, Dc = Acl @ IKC, Acl @ Kf, -Lg @ IKC, -Lg @ Kf
        z = np.exp(2j * np.pi * np.atleast_1d(np.asarray(f, float)) * self.dt)
        sol = np.linalg.solve(z[:, None, None] * np.eye(na) - Ac, Bc.astype(complex)[:, None])
        return -(sol[:, :, 0] @ Cc + Dc)


class MPC(LQG):
    """Finite-horizon constrained feedback on the Kalman estimate.

    ``min sum_i dx_i' Q dx_i + R du_i^2 + S (du_i - du_{i-1})^2 + dx_N' P dx_N``
    over the force corrections ``du_0 .. du_{N-1}``, subject to the model, the force
    limit on the total command and optional travel limits on the predicted position.
    Without active constraints and with ``S = 0`` it reproduces :class:`LQG`."""

    name = "MPC"

    def __init__(
        self,
        axis: Axis,
        dt: float,
        horizon: int = 20,
        u_max: float = np.inf,
        s_rate: float = 0.0,
        y_min: float = -np.inf,
        y_max: float = np.inf,
        max_iter: int = 200,
        **kw,
    ):
        super().__init__(axis, dt, **kw)
        A, B, C = self.model.A, self.model.B, self.model.C
        n, N = self.model.n, horizon
        self.N, self.u_max, self.s, self.max_iter = N, u_max, s_rate * self.R[0, 0], max_iter
        Phi = np.zeros((N * n, n))
        Gam = np.zeros((N * n, N))
        Ak = np.eye(n)
        for i in range(N):
            Ak = A @ Ak
            Phi[i * n : (i + 1) * n] = Ak
            for j in range(i + 1):
                Gam[i * n : (i + 1) * n, j] = (np.linalg.matrix_power(A, i - j) @ B)[:, 0]
        Qb = np.kron(np.eye(N), self.Q)
        Qb[-n:, -n:] = self.Pf
        D = np.eye(N) - np.eye(N, k=-1)
        self.H = 2 * (Gam.T @ Qb @ Gam + self.R[0, 0] * np.eye(N) + self.s * D.T @ D)
        self.F = 2 * Gam.T @ Qb @ Phi
        self.travel = np.isfinite(y_min) or np.isfinite(y_max)
        self.y_min, self.y_max = y_min, y_max
        self.Cy = np.kron(np.eye(N), C) @ Gam  # predicted output per du
        self.Cphi = np.kron(np.eye(N), C) @ Phi
        Aineq = np.vstack([np.eye(N), self.Cy]) if self.travel else np.eye(N)
        self.qp = QP(self.H, Aineq)
        self.iterations: list[int] = []
        self.active = 0

    def step(self, k: int, y: float) -> float:
        u = super().step(k, y)
        self.u_cmd = float(min(max(u, -self.u_max), self.u_max))  # round-off of base + du
        return self.u_cmd

    def reset(self, traj: Trajectory) -> None:
        super().reset(traj)
        self.qp.reset()
        self.du_prev = 0.0
        self.iterations = []
        self.active = 0
        self._pad = traj.t.size - 1

    def feedback(self, k: int, dx: np.ndarray) -> float:
        N = self.N
        idx = np.minimum(k + np.arange(N), self._pad)
        base = self.uff[idx] - self.kf.force
        q = self.F @ dx
        q[0] -= 2 * self.s * self.du_prev
        lo, hi = -self.u_max - base, self.u_max - base
        if self.travel:
            yr = self.xr[np.minimum(idx + 1, self._pad)] @ self.model.C[0]
            off = self.Cphi @ dx + yr
            lo = np.concatenate([lo, self.y_min - off])
            hi = np.concatenate([hi, self.y_max - off])
            lo = np.minimum(lo, hi)
        sol = self.qp.solve(q, lo, hi, max_iter=self.max_iter)
        self.iterations.append(sol.iterations)
        # the solver stops at a tolerance: project the first move onto its box
        du = float(min(max(sol.x[0], lo[0]), hi[0]))
        if du <= lo[0] + 1e-9 * max(self.u_max, 1) or du >= hi[0] - 1e-9 * max(self.u_max, 1):
            self.active += 1
        self.du_prev = du
        return du
