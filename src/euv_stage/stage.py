"""One stage in six degrees of freedom under closed-loop control, steppable.

The plant is a :class:`~euv_stage.plant.RigidBody6` (the *true* body). The controller
knows a *nominal* body and uses it for

* sensor decoupling ``pose = T_y readings``;
* actuator and mass decoupling ``forces = pinv(B) M diag(1/m_i) f``, so that each of
  the six logical axes looks like a free mass ``m_i`` (mass or principal inertia);
* one single-axis controller per logical axis.

Any difference between the two bodies (mass, centre of gravity, sensor positions)
shows up as cross-talk between the axes. Each actuator saturates on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control import LQG, MPC, PID, Feedforward
from .disturbance import DEFAULT_FORCE, Spectrum, quantize, synthesize, white
from .plant import Axis, RigidBody6
from .trajectory import Trajectory

CONTROLLERS = ("pid", "pid_ff", "lqg", "mpc")


@dataclass
class StageSpec:
    body: RigidBody6 = field(default_factory=RigidBody6)
    nominal: RigidBody6 | None = None  # what the controller believes (default: body)
    controller: tuple[str, ...] = ("pid_ff",) * 6  # per logical axis
    bandwidth: float = 150.0  # [Hz]
    f_max: float = 500.0  # actuator limit [N]
    force_spectrum: Spectrum = DEFAULT_FORCE
    torque_arm: float = 0.1  # disturbance torque = force spectrum x this arm [m]
    sensor_noise: float = 0.1e-9  # per reading, per sample [m]
    resolution: float = 0.0  # sensor quantisation [m]
    delay: int = 1  # measurement delay [samples]
    horizon: int = 20  # MPC
    q_force: float = 1e-6  # Kalman: disturbance random walk [N^2 per sample]
    q_process: float = 1e-2  # Kalman: white force noise at the input [N^2]
    ff_mass_scale: float = 1.0  # feedforward mass / nominal mass

    def __post_init__(self):
        if self.nominal is None:
            self.nominal = self.body
        bad = set(self.controller) - set(CONTROLLERS)
        if bad or len(self.controller) != 6:
            raise ValueError(f"controller must be six of {CONTROLLERS}")


def axis_masses(body: RigidBody6) -> np.ndarray:
    return np.array([body.mass] * 3 + list(body.inertia), float)


def decoupling(nominal: RigidBody6) -> tuple[np.ndarray, np.ndarray]:
    """``(T_u, T_y)``: actuator forces per logical-axis force, pose per readings."""
    Bp, Sp = nominal.decoupling()
    return Bp @ nominal.mass_matrix @ np.diag(1 / axis_masses(nominal)), Sp


def axis_limits(nominal: RigidBody6, f_max: float) -> np.ndarray:
    """Largest logical-axis force that one axis alone can ask for without saturating."""
    Tu, _ = decoupling(nominal)
    return f_max / np.max(np.abs(Tu), axis=0)


def make_controller(
    kind: str,
    axis: Axis,
    dt: float,
    spec: StageSpec,
    sigma: float,
    u_max: float,
    q_scale: float = 1.0,
):
    ff = Feedforward(axis, scale_mass=spec.ff_mass_scale)
    if kind == "pid":
        return PID.tuned(axis, spec.bandwidth, dt, feedforward=False, delay=spec.delay)
    if kind == "pid_ff":
        return PID.tuned(axis, spec.bandwidth, dt, feedforward=ff, delay=spec.delay)
    kw = dict(
        bandwidth=spec.bandwidth,
        sigma_meas=sigma,
        q_force=spec.q_force * q_scale,
        q_process=spec.q_process * q_scale,
        delay=spec.delay,
        feedforward=ff,
    )
    if kind == "lqg":
        return LQG(axis, dt, **kw)
    return MPC(axis, dt, horizon=spec.horizon, u_max=u_max, **kw)


class Stage6:
    def __init__(
        self,
        spec: StageSpec,
        traj: Trajectory,
        rng: np.random.Generator,
        disturbance: np.ndarray | None = None,
    ):
        self.spec, self.traj = spec, traj
        dt = traj.dt
        N = traj.t.size
        self.N, self.dt = N, dt
        self.plant = spec.body.model().sampled(dt)
        self.Tu, self.Ty = decoupling(spec.nominal)
        self.Tu_inv = np.linalg.pinv(self.Tu)
        self.Bn = spec.nominal.actuator_matrix
        m = axis_masses(spec.nominal)
        sig = spec.sensor_noise * np.sqrt(np.sum(self.Ty**2, axis=1))  # pose noise
        self.pose_sigma = sig
        lim = axis_limits(spec.nominal, spec.f_max)
        self.axes = [Axis(mass=float(mi)) for mi in m]
        self.ctrl = []
        for i in range(6):
            tr = Trajectory(
                traj.t, traj.r[:, i], traj.v[:, i], traj.a[:, i], traj.j[:, i], traj.gate
            )
            # rotations: the assumed force noise acts through the torque arm; a predictive
            # controller plans with 99 % of the range and leaves the rest to the other
            # axes that share its actuators
            c = make_controller(
                spec.controller[i],
                self.axes[i],
                dt,
                spec,
                float(sig[i]),
                0.99 * float(lim[i]),
                1.0 if i < 3 else spec.torque_arm**2,
            )
            c.reset(tr)
            self.ctrl.append(c)
        # seeded disturbance wrench at the point of control and sensor noise
        if disturbance is None:
            d = np.zeros((N, 6))
            for i in range(6):
                d[:, i] = synthesize(spec.force_spectrum, N, dt, rng) * (
                    1.0 if i < 3 else spec.torque_arm
                )
        else:
            d = np.asarray(disturbance, float)
        self.d = d
        ns = self.plant.C.shape[0]
        self.noise = (
            white(spec.sensor_noise, N, rng, (ns,)) if spec.sensor_noise > 0 else np.zeros((N, ns))
        )
        self.P = spec.body.pose_matrix(self.plant.n)
        self.x = np.zeros(self.plant.n)
        self.x[:6], self.x[6:12] = [c.start for c in self.ctrl], traj.v[0]
        self.k = 0
        self.pose = np.zeros((N, 6))
        self.meas = np.zeros((N, 6))
        self.cmd = np.zeros((N, 6))
        self.force = np.zeros((N, self.Tu.shape[0]))
        self.var = np.zeros((N, 6))
        self.readings = np.zeros((N, ns))
        self.saturated = 0
        self.extra = np.zeros(6)  # external wrench added by the caller

    def step(self) -> None:
        k, sp = self.k, self.spec
        if k >= self.N:
            raise IndexError("trajectory exhausted")
        self.pose[k] = self.P @ self.x
        self.readings[k] = quantize(self.plant.C @ self.x + self.noise[k], sp.resolution)
        pm = self.Ty @ self.readings[max(k - sp.delay, 0)]
        self.meas[k] = pm
        cmd = np.array([c.step(k, pm[i]) for i, c in enumerate(self.ctrl)])
        f = self.Tu @ cmd
        fc = np.clip(f, -sp.f_max, sp.f_max)
        if np.all(np.abs(f) <= sp.f_max * (1 + 1e-9)):  # round-off of the decoupling
            ap = cmd
        else:
            self.saturated += 1
            ap = self.Tu_inv @ fc
        for i, c in enumerate(self.ctrl):
            c.applied(float(ap[i]))
            self.var[k, i] = c.var[k] if isinstance(c, LQG) else self.pose_sigma[i] ** 2
        self.cmd[k], self.force[k] = cmd, fc
        self.x = self.plant.A @ self.x + self.plant.B @ fc + self.plant.E @ (self.d[k] + self.extra)
        self.k = k + 1

    def run(self, n: int | None = None) -> None:
        for _ in range(self.N - self.k if n is None else n):
            self.step()

    @property
    def error(self) -> np.ndarray:
        return self.pose[: self.k] - self.traj.r[: self.k]
