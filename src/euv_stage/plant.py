"""Stage mechanics as linear state-space models, and their exact sampling.

Second-order form (specification §05)

``M q'' + C q' + K q = B u + B_d d,    y = H q``

becomes ``x' = A x + B u + E d``, ``y = C x`` with ``x = (q, q')``. Three builders:

* :func:`mck`: any ``M, C, K``;
* :class:`Axis`: one translational axis, a rigid mass on a weak suspension plus any
  number of flexible modes in modal form,

  ``y / u = 1 / (m s^2 + c s + k) + sum_i alpha_i / (m (s^2 + 2 zeta_i w_i s + w_i^2))``

  (``alpha > 0``: the sensor moves with the actuator, a collocated mode;
  ``alpha < 0``: a non-collocated mode, the phase drops by 180 degrees);
* :class:`RigidBody6`: a rigid body in six degrees of freedom about its point of
  control, with a centre of gravity offset, actuators and sensors at given positions
  and directions.

:func:`zoh` samples a model exactly for a piecewise-constant input (matrix
exponential of the augmented matrix).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class StateSpace:
    """Continuous model ``x' = A x + B u + E d``, ``y = C x``."""

    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    C: np.ndarray

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def response(self, f, which: str = "u") -> np.ndarray:
        """Frequency response ``C (j w - A)^-1 B`` (or ``E``), shape (n_f, n_y, n_in)."""
        Bm = self.B if which == "u" else self.E
        s = 2j * np.pi * np.atleast_1d(np.asarray(f, float))
        return self.C @ np.linalg.solve(
            s[:, None, None] * np.eye(self.n) - self.A, Bm.astype(complex)
        )

    def sampled(self, dt: float) -> Discrete:
        Ad, Bd = zoh(self.A, self.B, dt)
        _, Ed = zoh(self.A, self.E, dt)
        return Discrete(Ad, Bd, Ed, self.C, dt)


@dataclass(frozen=True)
class Discrete:
    """Sampled model ``x[k+1] = A x[k] + B u[k] + E d[k]``, ``y[k] = C x[k]``."""

    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    C: np.ndarray
    dt: float

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def response(self, f, which: str = "u") -> np.ndarray:
        Bm = self.B if which == "u" else self.E
        eye = np.eye(self.n)
        z = np.exp(2j * np.pi * np.atleast_1d(f) * self.dt)
        return self.C @ np.linalg.solve(z[:, None, None] * eye - self.A, Bm.astype(complex))


def zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold sampling: ``exp([[A, B], [0, 0]] dt)``."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    Phi = expm(M * dt)
    return Phi[:n, :n], Phi[:n, n:]


def mck(M, Cd, K, B, H, Bd=None) -> StateSpace:
    """State space of ``M q'' + Cd q' + K q = B u + Bd d``, ``y = H q``."""
    M, Cd, K = (np.atleast_2d(np.asarray(a, float)) for a in (M, Cd, K))
    B, H = np.atleast_2d(np.asarray(B, float)), np.atleast_2d(np.asarray(H, float))
    Bd = B if Bd is None else np.atleast_2d(np.asarray(Bd, float))
    n = M.shape[0]
    Mi = np.linalg.inv(M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ K, -Mi @ Cd]])
    lift = lambda X: np.vstack([np.zeros((n, X.shape[1])), Mi @ X])  # noqa: E731
    return StateSpace(A, lift(B), lift(Bd), np.hstack([H, np.zeros((H.shape[0], n))]))


@dataclass(frozen=True)
class Mode:
    """A flexible mode: frequency [Hz], damping ratio, modal gain ``alpha``."""

    freq: float
    zeta: float = 0.01
    alpha: float = -0.3


@dataclass(frozen=True)
class Axis:
    """One translational axis: force [N] in, position [m] out."""

    mass: float = 20.0  # [kg]
    stiffness: float = 0.0  # suspension [N/m]
    damping: float = 0.0  # [N s/m]
    modes: tuple[Mode, ...] = ()

    @property
    def natural_frequency(self) -> float:
        """Suspension frequency [Hz] (0 for a free mass)."""
        return float(np.sqrt(self.stiffness / self.mass) / (2 * np.pi))

    @property
    def damping_ratio(self) -> float:
        if self.stiffness <= 0:
            return float("nan")
        return float(self.damping / (2 * np.sqrt(self.stiffness * self.mass)))

    def model(self) -> StateSpace:
        """States ``(x, v, eta_1, eta_1', ...)``; disturbance = force at the actuator."""
        n = 2 + 2 * len(self.modes)
        A = np.zeros((n, n))
        B = np.zeros((n, 1))
        C = np.zeros((1, n))
        A[0, 1] = 1
        A[1, 0], A[1, 1] = -self.stiffness / self.mass, -self.damping / self.mass
        B[1, 0] = 1 / self.mass
        C[0, 0] = 1
        for i, md in enumerate(self.modes):
            w = 2 * np.pi * md.freq
            j = 2 + 2 * i
            A[j, j + 1] = 1
            A[j + 1, j], A[j + 1, j + 1] = -w * w, -2 * md.zeta * w
            B[j + 1, 0] = 1 / self.mass
            C[0, j] = md.alpha
        return StateSpace(A, B, B.copy(), C)

    def rigid(self) -> Axis:
        return Axis(self.mass, self.stiffness, self.damping)

    def transfer(self, f) -> np.ndarray:
        """Closed-form ``y / u`` at frequencies ``f`` [Hz]."""
        s = 2j * np.pi * np.atleast_1d(np.asarray(f, float))
        G = 1 / (self.mass * s**2 + self.damping * s + self.stiffness)
        for md in self.modes:
            w = 2 * np.pi * md.freq
            G = G + md.alpha / (self.mass * (s**2 + 2 * md.zeta * w * s + w * w))
        return G


def step_response_2nd(t, wn: float, zeta: float, gain: float = 1.0) -> np.ndarray:
    """Analytic unit-step response of ``gain wn^2 / (s^2 + 2 zeta wn s + wn^2)``."""
    t = np.asarray(t, float)
    if zeta < 1:
        wd = wn * np.sqrt(1 - zeta**2)
        y = 1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta * wn / wd * np.sin(wd * t))
    elif zeta == 1:
        y = 1 - np.exp(-wn * t) * (1 + wn * t)
    else:
        r = np.sqrt(zeta**2 - 1)
        s1, s2 = -wn * (zeta - r), -wn * (zeta + r)
        y = 1 + (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s1 - s2)
    return gain * y


def skew(r) -> np.ndarray:
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)


def _columns(points, directions) -> np.ndarray:
    """6 x n matrix of unit wrenches ``(d, p x d)`` of forces ``d`` applied at ``p``."""
    P, D = np.atleast_2d(points).astype(float), np.atleast_2d(directions).astype(float)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    return np.vstack([D.T, np.cross(P, D).T])


# default layout [m]: vertical actuators at the corners, horizontal ones on the sides
_A = 0.15
ACT_POINTS = (
    (_A, _A, 0),
    (-_A, _A, 0),
    (-_A, -_A, 0),
    (_A, -_A, 0),
    (0, _A, 0),
    (0, -_A, 0),
    (_A, 0, 0),
    (-_A, 0, 0),
)
ACT_DIRS = ((0, 0, 1),) * 4 + ((1, 0, 0),) * 2 + ((0, 1, 0),) * 2
_S = 0.17
SENS_POINTS = (
    (_S, 0, 0),
    (-_S / 2, _S, 0),
    (-_S / 2, -_S, 0),  # three heights
    (0, _S, 0),
    (0, -_S, 0),  # two x readings: x and Rz
    (_S, 0, 0),
)  # one y reading
SENS_DIRS = ((0, 0, 1),) * 3 + ((1, 0, 0),) * 2 + ((0, 1, 0),)


@dataclass(frozen=True)
class RigidBody6:
    """Rigid stage in six degrees of freedom about its point of control.

    ``q = (x, y, z, Rx, Ry, Rz)`` of the point of control (small angles).
    ``cog``: centre of gravity relative to that point [m]; ``inertia``: principal
    moments about the centre of gravity [kg m^2]; ``stiffness`` and ``damping``: the
    suspension per degree of freedom at the point of control.
    """

    mass: float = 20.0
    inertia: tuple[float, float, float] = (0.25, 0.25, 0.45)
    cog: tuple[float, float, float] = (0.0, 0.0, -0.03)
    stiffness: tuple[float, ...] = (0.0,) * 6
    damping: tuple[float, ...] = (0.0,) * 6
    act_points: tuple = ACT_POINTS
    act_dirs: tuple = ACT_DIRS
    sens_points: tuple = SENS_POINTS
    sens_dirs: tuple = SENS_DIRS
    modes: tuple = field(default_factory=tuple)  # (Mode, input 6-vector, output 6-vector)

    @property
    def mass_matrix(self) -> np.ndarray:
        """6 x 6 inertia at the point of control (parallel-axis theorem)."""
        S = skew(self.cog)
        m = self.mass
        return np.block([[m * np.eye(3), -m * S], [m * S, np.diag(self.inertia) - m * S @ S]])

    @property
    def actuator_matrix(self) -> np.ndarray:
        """Wrench at the point of control per unit actuator force, 6 x n_a."""
        return _columns(self.act_points, self.act_dirs)

    @property
    def sensor_matrix(self) -> np.ndarray:
        """Sensor readings per unit pose, n_s x 6 (``s . (t + theta x p)``)."""
        return _columns(self.sens_points, self.sens_dirs).T

    def model(self) -> StateSpace:
        """Actuator forces in, sensor readings out; disturbance = wrench at the point
        of control."""
        M = self.mass_matrix
        ss = mck(
            M,
            np.diag(self.damping),
            np.diag(self.stiffness),
            self.actuator_matrix,
            self.sensor_matrix,
            np.eye(6),
        )
        if not self.modes:
            return ss
        A, B, E, C = ss.A, ss.B, ss.E, ss.C
        for md, b_in, c_out in self.modes:
            w = 2 * np.pi * md.freq
            n = A.shape[0]
            A2 = np.zeros((n + 2, n + 2))
            A2[:n, :n] = A
            A2[n, n + 1] = 1
            A2[n + 1, n], A2[n + 1, n + 1] = -w * w, -2 * md.zeta * w
            wrench = np.asarray(b_in, float) / self.mass
            B = np.vstack([B, np.zeros((1, B.shape[1])), wrench @ self.actuator_matrix])
            E = np.vstack([E, np.zeros((1, 6)), wrench])
            C = np.hstack(
                [
                    C,
                    (self.sensor_matrix @ np.asarray(c_out, float))[:, None] * md.alpha,
                    np.zeros((C.shape[0], 1)),
                ]
            )
            A = A2
        return StateSpace(A, B, E, C)

    def pose_matrix(self, n_states: int | None = None) -> np.ndarray:
        """Selects the true pose of the point of control from the state."""
        n = n_states or 12 + 2 * len(self.modes)
        P = np.zeros((6, n))
        P[:, :6] = np.eye(6)
        return P

    def decoupling(self) -> tuple[np.ndarray, np.ndarray]:
        """``(T_u, T_y)``: actuator forces = ``T_u`` wrench, pose = ``T_y`` readings
        (pseudo-inverses of this body's geometry: use a *nominal* body here and a
        perturbed one as the plant to study calibration errors)."""
        return np.linalg.pinv(self.actuator_matrix), np.linalg.pinv(self.sensor_matrix)
