"""Closed-loop simulation of one axis at the sample rate of its controller.

Per sample ``k``:

1. the sensor reads ``y_k = C x_k + noise_k`` (rounded to its resolution);
2. the controller receives the reading taken ``delay`` samples ago and, when the
   sensor runs on a slower clock, only every ``sensor_every``-th one;
3. the force command is clipped to the actuator limit, and the controller is told
   what was applied;
4. the plant advances exactly (zero-order hold) under the applied force and the
   disturbance force of this sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .disturbance import quantize
from .plant import Discrete
from .trajectory import Trajectory


@dataclass
class Result:
    t: np.ndarray
    r: np.ndarray
    y: np.ndarray  # true position
    y_meas: np.ndarray  # what the controller saw
    u: np.ndarray  # applied force
    u_cmd: np.ndarray
    gate: np.ndarray
    variance: np.ndarray  # estimator variance of the position (0 without an estimator)
    saturated: int
    seconds: float = 0.0

    @property
    def e(self) -> np.ndarray:
        """Tracking error ``r - y``."""
        return self.r - self.y


def simulate(
    plant: Discrete,
    controller,
    traj: Trajectory,
    disturbance=None,
    noise=None,
    delay: int = 0,
    u_max: float = np.inf,
    resolution: float = 0.0,
    sensor_every: int = 1,
    x0=None,
) -> Result:
    import time

    N = traj.t.size
    if abs(plant.dt - traj.dt) > 1e-12 * plant.dt:
        raise ValueError("plant and trajectory use different sample times")
    d = np.zeros(N) if disturbance is None else np.asarray(disturbance, float)
    nu = np.zeros(N) if noise is None else np.asarray(noise, float)
    A, B, E, C = plant.A, plant.B[:, 0], plant.E[:, 0], plant.C[0]
    x = np.zeros(plant.n) if x0 is None else np.array(x0, float)
    if x0 is None:
        x[0], x[1] = traj.r[0], traj.v[0]
    y = np.empty(N)
    ym = np.empty(N)
    u = np.empty(N)
    uc = np.empty(N)
    readings = np.empty(N)
    controller.reset(traj)
    if x0 is None:
        x[0] = controller.start
    latest = C @ x
    nsat = 0
    t0 = time.perf_counter()
    for k in range(N):
        y[k] = C @ x
        readings[k] = quantize(y[k] + nu[k], resolution)
        if k % sensor_every == 0:
            latest = readings[k - delay] if k >= delay else readings[0]
        ym[k] = latest
        cmd = controller.step(k, latest)
        ap = min(max(cmd, -u_max), u_max)
        nsat += ap != cmd
        controller.applied(ap)
        uc[k], u[k] = cmd, ap
        x = A @ x + B * ap + E * d[k]
    var = getattr(controller, "var", np.zeros(N))
    return Result(traj.t, traj.r, y, ym, u, uc, traj.gate, var, int(nsat), time.perf_counter() - t0)


def metrics(res: Result, tolerance: float = 1e-9, window: np.ndarray | None = None) -> dict:
    """Peak and RMS error, control effort, and settling into ``tolerance``.

    ``window`` (bool mask) restricts the error statistics, by default to the exposure
    gate when the trajectory has one. Settling time: first time after which the error
    stays inside the band until the end of the record (``nan`` if it never does)."""
    e = res.e
    m = window if window is not None else (res.gate if res.gate.any() else np.ones(e.size, bool))
    outside = np.flatnonzero(np.abs(e) > tolerance)
    if outside.size == 0:
        settle = 0.0
    elif outside[-1] == e.size - 1:
        settle = float("nan")
    else:
        settle = float(res.t[outside[-1] + 1])
    return {
        "rms": float(np.sqrt(np.mean(e[m] ** 2))),
        "peak": float(np.max(np.abs(e[m]))),
        "mean": float(np.mean(e[m])),
        "settling": settle,
        "u_rms": float(np.sqrt(np.mean(res.u**2))),
        "u_peak": float(np.max(np.abs(res.u))),
        "saturated": res.saturated,
        "seconds": res.seconds,
    }


def step_metrics(t, y, final: float, band: float = 0.02) -> dict:
    """Overshoot and settling time of a step response towards ``final``."""
    y = np.asarray(y, float)
    over = (
        max(float((y.max() - final) / abs(final)), 0.0)
        if final > 0
        else max(float((final - y.min()) / abs(final)), 0.0)
    )
    out = np.flatnonzero(np.abs(y - final) > band * abs(final))
    settle = (
        0.0 if out.size == 0 else (float("nan") if out[-1] == y.size - 1 else float(t[out[-1] + 1]))
    )
    return {"overshoot": over, "settling": settle}
