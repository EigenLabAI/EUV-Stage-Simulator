"""Validation suite: closed forms, independent methods, limits and constraints.

``euv-stage validate`` runs every check; each returns a record
``{check, value, limit, kind, pass}``. Groups follow the specification (§05): the
step response of a mass-spring-damper against the analytic second-order response
(within 2 %), trajectories inside their velocity, acceleration and jerk limits,
disturbance spectra, controllers against independent solutions, no constraint
violation in the nominal run, and reproducibility from the logged seed.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
from scipy import signal
from scipy.optimize import LinearConstraint, brentq, minimize
from scipy.special import j0

from . import exposure as ex
from . import margins as mg
from . import trajectory as tj
from .common.contracts import ImageTransform, StagePose
from .common.engine import TimeEngine
from .common.numerics import check
from .control import LQG, MPC, PID, Feedforward, Kalman, Notch, dlqr
from .disturbance import DEFAULT_FORCE, Spectrum, Term, quantize, synthesize, white
from .engine import StageEngine
from .plant import Axis, Mode, RigidBody6, mck, step_response_2nd, zoh
from .qp import QP, kkt_residual
from .simulate import metrics, simulate, step_metrics
from .stage import StageSpec, axis_masses, decoupling

NM = 1e-9
DT = 1e-4


def _hold(n: int, dt: float = DT, value: float = 0.0) -> tj.Trajectory:
    z = np.zeros(n)
    return tj.Trajectory(np.arange(n) * dt, z + value, z, z, z, np.ones(n, bool))


# ---------------------------------------------------------------------- plant
def plant_checks() -> list[dict]:
    out = []
    m, wn = 20.0, 2 * np.pi * 25.0
    t = np.arange(4000) * DT
    worst = worst_os = worst_ts = 0.0
    for zeta in (0.1, 0.3, 0.7, 1.0, 2.0):
        ax = Axis(m, m * wn**2, 2 * zeta * wn * m)
        p = ax.model().sampled(DT)
        x = np.zeros(2)
        y = np.empty(t.size)
        for k in range(t.size):
            y[k] = x[0]
            x = p.A @ x + p.B[:, 0] * 1.0
        ref = step_response_2nd(t, wn, zeta, 1 / ax.stiffness)
        worst = max(worst, np.max(np.abs(y - ref)) * ax.stiffness)
        if zeta < 1:
            got = step_metrics(t, y, 1 / ax.stiffness)
            os_exact = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
            worst_os = max(worst_os, abs(got["overshoot"] - os_exact) / os_exact)
            # settling into 2 %: independent evaluation on a fine analytic grid
            tf = np.linspace(0, t[-1], 400001)
            rf = step_response_2nd(tf, wn, zeta)
            ts = tf[np.flatnonzero(np.abs(rf - 1) > 0.02)[-1]]
            worst_ts = max(worst_ts, abs(got["settling"] - ts) / ts)
    out.append(
        check(
            "plant: sampled step response of mass-spring-damper vs analytic, 5 damping ratios",
            worst,
            1e-9,
        )
    )
    out.append(
        check("plant: overshoot vs exp(-pi zeta / sqrt(1 - zeta^2)) (spec: 2 %)", worst_os, 0.02)
    )
    out.append(check("plant: 2 % settling time vs analytic response (spec: 2 %)", worst_ts, 0.02))

    ax = Axis(20.0, 4e4, 30.0, (Mode(700, 0.01, -0.3), Mode(1300, 0.02, 0.2)))
    f = np.geomspace(1, 4000, 400)
    G = ax.model().response(f)[:, 0, 0]
    out.append(
        check(
            "plant: state-space frequency response vs closed-form transfer, two flexible modes",
            np.max(np.abs(G - ax.transfer(f)) / np.abs(G)),
            1e-9,
        )
    )
    ss = ax.model()
    Ad, Bd = zoh(ss.A, ss.B, DT)
    ref = signal.cont2discrete((ss.A, ss.B, ss.C, np.zeros((1, 1))), DT, "zoh")
    out.append(
        check(
            "plant: zero-order-hold sampling vs scipy.signal.cont2discrete",
            max(np.max(np.abs(Ad - ref[0])), np.max(np.abs(Bd - ref[1]) / np.abs(Bd).max())),
            1e-10,
        )
    )
    # sampled response at low frequency approaches the continuous one with half a sample of delay
    fl = np.array([10.0, 50.0, 200.0])
    Gd = ax.model().sampled(DT).response(fl)[:, 0, 0]
    Gc = ax.transfer(fl) * np.exp(-1j * np.pi * fl * DT)
    out.append(
        check(
            "plant: sampled response = continuous x half-sample delay below 200 Hz",
            np.max(np.abs(Gd - Gc) / np.abs(Gc)),
            3e-3,
        )
    )
    # mck against the Axis builder
    a2 = Axis(20.0, 4e4, 30.0)
    s2 = mck([[20.0]], [[30.0]], [[4e4]], [[1.0]], [[1.0]])
    out.append(
        check(
            "plant: general M, C, K builder equals the single-axis model",
            np.max(np.abs(s2.A - a2.model().A)) + np.max(np.abs(s2.B - a2.model().B)),
            1e-12,
        )
    )

    body = RigidBody6()
    M = body.mass_matrix
    out.append(check("6-DOF: mass matrix symmetric", np.max(np.abs(M - M.T)), 1e-12))
    out.append(
        check(
            "6-DOF: mass matrix positive definite (smallest eigenvalue)",
            np.linalg.eigvalsh(M).min(),
            0.0,
            ">=",
        )
    )
    # a force through the centre of gravity must not rotate the body
    Fc = np.array([1.0, 0.0, 0.0])
    wrench = np.concatenate([Fc, np.cross(body.cog, Fc)])
    acc = np.linalg.solve(M, wrench)
    out.append(
        check(
            "6-DOF: force through the centre of gravity gives no angular acceleration",
            np.max(np.abs(acc[3:])),
            1e-12,
        )
    )
    out.append(
        check(
            "6-DOF: and the centre of gravity accelerates at F/m",
            abs((acc[:3] + np.cross(acc[3:], body.cog))[0] - 1 / body.mass) * body.mass,
            1e-12,
        )
    )
    Tu, Ty = decoupling(body)
    out.append(
        check(
            "6-DOF: sensor decoupling T_y S = I",
            np.max(np.abs(Ty @ body.sensor_matrix - np.eye(6))),
            1e-12,
        )
    )
    Mi = np.linalg.solve(M, body.actuator_matrix @ Tu)
    out.append(
        check(
            "6-DOF: decoupled plant is diag(1/m_i) (relative)",
            np.max(np.abs(Mi @ np.diag(axis_masses(body)) - np.eye(6))),
            1e-10,
        )
    )
    out.append(
        check(
            "6-DOF: actuator and sensor geometry full rank",
            min(
                np.linalg.matrix_rank(body.actuator_matrix),
                np.linalg.matrix_rank(body.sensor_matrix),
            ),
            6,
            ">=",
        )
    )
    return out


# ----------------------------------------------------------------- trajectory
def trajectory_checks() -> list[dict]:
    out = []
    worst_lim = worst_end = worst_int = worst_T = 0.0
    cases = [
        (0.026, 10.0, 30.0, 3000.0),
        (0.3, 0.5, 10.0, 500.0),
        (1e-4, 1.0, 30.0, 3000.0),
        (0.01, 0.2, 30.0, 800.0),
    ]
    for d, v, a, j in cases:
        tr = tj.scurve(d, v, a, j, 1e-5)
        lim = tr.limits()
        worst_lim = max(worst_lim, lim["v"] / v - 1, lim["a"] / a - 1, lim["j"] / j - 1)
        worst_end = max(worst_end, abs(tr.r[-1] - d) / d)
        worst_int = max(worst_int, np.max(np.abs(np.cumsum(tr.v) * tr.dt - tr.r)) / d)
        if v**2 / a + v * a / j <= d and a**2 / j <= v:  # all seven phases present
            worst_T = max(worst_T, abs(tj.move_time(d, v, a, j) - (d / v + v / a + a / j)))
    out.append(
        check(
            "trajectory: S-curve never exceeds its v, a, j limits (relative excess)",
            worst_lim,
            1e-9,
        )
    )
    out.append(check("trajectory: S-curve ends at the commanded distance", worst_end, 1e-9))
    out.append(
        check(
            "trajectory: position is the integral of velocity (rectangle rule, dt = 10 us)",
            worst_int,
            1e-3,
        )
    )
    out.append(check("trajectory: seven-phase move time = d/v + v/a + a/j [s]", worst_T, 1e-12))
    # time-optimality: any tighter limit lengthens the move
    T0 = tj.move_time(0.026, 10.0, 30.0, 3000.0)
    out.append(
        check(
            "trajectory: lower acceleration or jerk limit never shortens the move",
            min(tj.move_time(0.026, 10.0, 20.0, 3000.0), tj.move_time(0.026, 10.0, 30.0, 2000.0))
            - T0,
            0.0,
            ">=",
        )
    )
    sc = tj.scan(0.035, 0.15, 30.0, 3000.0, DT)
    g = sc.gate
    out.append(
        check(
            "scan: velocity constant while the gate is open",
            np.max(np.abs(sc.v[g] - 0.15)) / 0.15,
            1e-12,
        )
    )
    out.append(
        check(
            "scan: gate covers the exposed length",
            abs(np.ptp(sc.r[g]) - 0.035) / 0.035,
            2 * DT * 0.15 / 0.035,
        )
    )
    out.append(
        check(
            "scan: acceleration and jerk are zero in the gate",
            np.max(np.abs(sc.a[g])) + np.max(np.abs(sc.j[g])),
            1e-9,
        )
    )
    plan = tj.step_and_scan(fields=3, dt=DT)
    w, mk = plan.wafer, plan.mask
    out.append(
        check("plan: wafer x at rest while exposing", np.max(np.abs(w.v[plan.gate, 0])), 1e-12)
    )
    xs = [np.unique(np.round(w.r[plan.field == f, 0], 12)) for f in range(3)]
    out.append(
        check(
            "plan: fields one field width apart in x",
            max(abs(xs[f][0] - f * 26e-3) for f in range(3)) + max(x.size - 1 for x in xs),
            1e-12,
        )
    )
    out.append(
        check(
            "plan: reticle reference = -4 x wafer scan coordinate",
            np.max(np.abs(mk.r[:, 1] + 4 * w.r[:, 1])),
            1e-15,
        )
    )
    lim = w.limits()
    out.append(
        check(
            "plan: wafer reference inside a_max = 30 and j_max = 3000 (relative excess)",
            max(np.max(np.abs(w.a)) / 30 - 1, np.max(np.abs(w.j)) / 3000 - 1),
            1e-9,
        )
    )
    out.append(
        check(
            "plan: velocity consistent with position (central difference)",
            np.max(np.abs(np.gradient(w.r[:, 1], DT)[1:-1] - w.v[1:-1, 1])),
            2e-5,
        )
    )
    out.append(
        check(
            "plan: scans alternate direction",
            float(np.sign(w.v[plan.field == 0, 1][0]) * np.sign(w.v[plan.field == 1, 1][0])),
            -1.0,
        )
    )
    return out


# ---------------------------------------------------------------- disturbance
def disturbance_checks() -> list[dict]:
    out = []
    n = 1 << 18
    rng = np.random.default_rng(11)
    d = synthesize(DEFAULT_FORCE, n, DT, rng)
    out.append(
        check(
            "disturbance: variance of the synthesised force vs integral of its spectrum",
            abs(np.var(d) / DEFAULT_FORCE.rms(0.5 / DT) ** 2 - 1),
            0.02,
        )
    )
    f, P = signal.welch(d, 1 / DT, nperseg=8192)
    m = (f > 2) & (f < 4000)
    out.append(
        check(
            "disturbance: Welch estimate / target spectrum, median over 2 Hz to 4 kHz",
            abs(np.median(P[m] / DEFAULT_FORCE.psd(f[m])) - 1),
            0.05,
        )
    )
    pk = Spectrum((Term("peak", 1e-6, 120.0, 20.0),))
    dp = synthesize(pk, n, DT, np.random.default_rng(2))
    f, P = signal.welch(dp, 1 / DT, nperseg=16384)
    out.append(
        check(
            "disturbance: resonant term peaks at its centre frequency [Hz]",
            abs(f[np.argmax(P)] - 120.0),
            2.0,
        )
    )
    a = synthesize(DEFAULT_FORCE, 4096, DT, np.random.default_rng(5))
    b = synthesize(DEFAULT_FORCE, 4096, DT, np.random.default_rng(5))
    c = synthesize(DEFAULT_FORCE, 4096, DT, np.random.default_rng(6))
    out.append(check("disturbance: same seed, same sequence", np.max(np.abs(a - b)), 0.0))
    out.append(
        check("disturbance: different seed, different sequence", np.max(np.abs(a - c)), 1e-6, ">=")
    )
    out.append(
        check(
            "disturbance: amplitude scaling by 0.25 scales the rms by 0.25",
            abs(DEFAULT_FORCE.scaled(0.25).rms(5000) / DEFAULT_FORCE.rms(5000) - 0.25),
            1e-12,
        )
    )
    w = white(0.3e-9, n, np.random.default_rng(1))
    out.append(check("noise: white noise standard deviation", abs(np.std(w) / 0.3e-9 - 1), 0.01))
    y = np.linspace(-1e-9, 1e-9, 1001)
    out.append(
        check(
            "noise: quantisation error at most half a step",
            np.max(np.abs(quantize(y, 1e-10) - y)) / 1e-10,
            0.5 + 1e-9,
        )
    )
    return out


# -------------------------------------------------------------------- control
def control_checks() -> list[dict]:
    out = []
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    f = mg.frequencies(DT)

    # margins on loops with known answers (continuous, evaluated on the same code)
    w = 2 * np.pi * np.geomspace(1e-3, 1e2, 200001)
    L = 1 / (1j * w * (1j * w + 1) * (1j * w + 2))
    m = mg.margins(w / (2 * np.pi), L)
    wc = brentq(lambda x: 1 / (x * np.hypot(x, 1) * np.hypot(x, 2)) - 1, 0.1, 2)
    pm = 180 - 90 - np.degrees(np.arctan(wc) + np.arctan(wc / 2))
    out.append(
        check("margins: gain margin of 1/(s(s+1)(s+2)) = 6", abs(m["gain_margin"] / 6 - 1), 1e-4)
    )
    out.append(
        check("margins: its phase margin vs root finding [deg]", abs(m["phase_margin"] - pm), 1e-3)
    )
    wc, tau = 2 * np.pi * 100, 1e-3
    w = 2 * np.pi * np.geomspace(1, 2000, 200001)
    m = mg.margins(w / (2 * np.pi), wc / (1j * w) * np.exp(-1j * w * tau))
    out.append(
        check(
            "margins: integrator with delay, phase margin = 90 - wc tau [deg]",
            abs(m["phase_margin"] - (90 - np.degrees(wc * tau))),
            1e-3,
        )
    )
    out.append(
        check(
            "margins: integrator with delay, gain margin = pi / (2 wc tau)",
            abs(m["gain_margin"] / (np.pi / (2 * wc * tau)) - 1),
            1e-4,
        )
    )

    pid = PID.tuned(ax, 150.0, DT, delay=1)
    m = mg.margins(f, mg.loop_gain(p, pid, f, 1))
    out.append(
        check(
            "PID: crossover at the requested bandwidth (relative)",
            abs(m["crossover"] / 150 - 1),
            0.05,
        )
    )
    out.append(
        check("PID: phase margin with one sample of delay [deg]", m["phase_margin"], 35.0, ">=")
    )
    out.append(check("PID: gain margin [dB]", m["gain_margin_db"], 6.0, ">="))
    # the frequency response of the PID code against the response measured in time
    worst = 0.0
    for fi in (20.0, 150.0, 900.0):
        n = 20000
        tt = np.arange(n) * DT
        c = PID.tuned(ax, 150.0, DT, feedforward=False, antiwindup="none")
        c.reset(_hold(n))
        e = np.sin(2 * np.pi * fi * tt)
        u = np.empty(n)
        for k in range(n):
            u[k] = c.step(k, -e[k])
            c.applied(u[k])
        # at step k the integrator holds the sum up to k-1: one sample of delay on that path
        ref = np.exp(2j * np.pi * fi * tt)
        sel = slice(n // 2, n)
        amp = 2 * np.mean((u[sel] - np.mean(u[sel])) * np.conj(ref[sel])) * 1j
        worst = max(worst, abs(amp - c.response(fi)) / abs(c.response(fi)))
    out.append(
        check(
            "PID: frequency response formula vs the time-stepped controller, 3 frequencies",
            worst,
            0.01,
        )
    )
    nt = Notch(900.0, 0.05, 0.3)
    out.append(
        check("notch: gain at its centre = depth", abs(abs(nt.response(900.0, DT)) - 0.05), 1e-9)
    )
    out.append(
        check("notch: unity gain at low frequency", abs(abs(nt.response(1.0, DT)) - 1), 1e-4)
    )

    # offset-free: a constant force is rejected completely
    n = 8000
    d = np.ones(n)
    for c in (PID.tuned(ax, 150.0, DT), LQG(ax, DT)):
        r = simulate(p, c, _hold(n), d)
        out.append(
            check(f"{c.name}: constant 1 N force leaves no steady error [m]", abs(r.e[-1]), 1e-13)
        )
    # anti-windup
    r0 = np.full(n, 1e-5)
    z = np.zeros(n)
    tr = tj.Trajectory(np.arange(n) * DT, r0, z, z, z, np.ones(n, bool))
    os_ = {}
    for aw in ("none", "clamp", "back"):
        c = PID.tuned(ax, 150.0, DT, feedforward=False, antiwindup=aw)
        res = simulate(p, c, tr, u_max=20.0, x0=[0.0, 0.0])
        os_[aw] = step_metrics(tr.t, res.y, 1e-5)["overshoot"]
    out.append(
        check(
            "anti-windup: back-calculation overshoots less than no protection (saturated step)",
            os_["none"] - os_["back"],
            0.05,
            ">=",
        )
    )
    out.append(
        check(
            "anti-windup: clamping overshoots less than no protection",
            os_["none"] - os_["clamp"],
            0.05,
            ">=",
        )
    )

    # feedforward
    sc = tj.scan(0.035, 0.15, 30.0, 3000.0, DT)
    c = PID.tuned(ax, 150.0, DT)
    r = simulate(p, c, sc)
    out.append(
        check(
            "feedforward: perfect model, no disturbance: error in the gate [m]",
            metrics(r)["peak"],
            1e-12,
        )
    )
    lag = np.max(np.abs(r.e)) / (DT**2 * np.max(np.abs(sc.a)) / 4)
    out.append(
        check(
            "feedforward: sampled response lags by dt^2 a / 4 while accelerating (ratio)",
            abs(lag - 1),
            0.02,
        )
    )
    c2 = PID.tuned(ax, 150.0, DT, feedforward=Feedforward(ax, discrete=False))
    out.append(
        check(
            "feedforward: sample-exact form beats the half-sample advance (peak ratio)",
            metrics(simulate(p, c2, sc))["peak"] / max(metrics(r)["peak"], 1e-30),
            1e3,
            ">=",
        )
    )
    c3 = PID.tuned(ax, 150.0, DT, feedforward=False)
    out.append(
        check(
            "feedforward: without it the scan error is orders of magnitude larger",
            metrics(simulate(p, c3, sc))["rms"] / NM,
            100.0,
            ">=",
        )
    )

    # LQR
    Q, R = np.diag([1.0, 1e-6]), np.array([[1e-14]])
    K, P = dlqr(p.A, p.B, Q, R)
    res = p.A.T @ P @ p.A - P - p.A.T @ P @ p.B @ K + Q
    out.append(
        check(
            "LQR: Riccati equation residual (relative)",
            np.max(np.abs(res)) / np.max(np.abs(P)),
            1e-9,
        )
    )
    out.append(
        check(
            "LQR: closed-loop spectral radius below 1",
            np.max(np.abs(np.linalg.eigvals(p.A - p.B @ K))),
            1.0,
        )
    )
    Pk = Q.copy()
    for _ in range(20000):
        Kk = np.linalg.solve(R + p.B.T @ Pk @ p.B, p.B.T @ Pk @ p.A)
        Pk = Q + p.A.T @ Pk @ (p.A - p.B @ Kk)
    out.append(
        check(
            "LQR: gain vs backward dynamic-programming recursion",
            np.max(np.abs(Kk - K) / np.abs(K)),
            1e-6,
        )
    )

    # Kalman filter
    kf = Kalman(p, 1e-10, 1e-6, 1e-2)
    kf.steady()
    # the filter covariance must satisfy the Riccati equation, from any start
    Pr = kf.A @ kf.P @ kf.A.T + kf.Q
    Pn = Pr - np.outer(Pr @ kf.C[0], kf.C[0] @ Pr) / (kf.C[0] @ Pr @ kf.C[0] + kf.R)
    out.append(
        check(
            "Kalman: steady covariance satisfies the Riccati equation (element-wise)",
            np.max(np.abs(Pn - kf.P) / np.abs(kf.P)),
            1e-9,
        )
    )
    k2 = Kalman(p, 1e-10, 1e-6, 1e-2)
    k2.P = np.diag([1e-14, 1e-8, 1.0])
    k2.steady()
    out.append(
        check(
            "Kalman: the same covariance from a start 1e4 times larger",
            np.max(np.abs(k2.P - kf.P) / np.abs(kf.P)),
            1e-9,
        )
    )
    rng = np.random.default_rng(0)
    kf = Kalman(p, 1e-10, 1e-6, 1e-2)
    x, dd, nis, err, var = np.zeros(2), 0.0, [], [], []
    for k in range(60000):
        kf.update(p.C[0] @ x + rng.normal(0, 1e-10))
        if k > 2000:
            nis.append(kf.innovation**2 / kf.S)
            err.append(kf.state[0] - x[0])
            var.append(kf.output_variance)
        kf.predict(0.0)
        x = p.A @ x + p.E[:, 0] * (dd + rng.normal(0, 0.1))
        dd += rng.normal(0, 1e-3)
    out.append(
        check(
            "Kalman: normalised innovation squared = 1 on a matched model",
            abs(np.mean(nis) - 1),
            0.03,
        )
    )
    out.append(
        check(
            "Kalman: reported position variance vs actual estimation error",
            abs(np.var(err) / np.mean(var) - 1),
            0.05,
        )
    )
    kd = Kalman(p, 1e-10, 1e-6, 1e-2, delay=2)
    x, hist, errd = np.zeros(2), [0.0, 0.0], []
    for _ in range(20000):
        hist.append(p.C[0] @ x)
        kd.update(hist[-3] + rng.normal(0, 1e-10))
        errd.append(kd.state[0] - x[0])
        kd.predict(0.0)
        x = p.A @ x + p.E[:, 0] * rng.normal(0, 0.1)
    out.append(
        check(
            "Kalman: with a 2-sample sensor delay the present position is unbiased [m]",
            abs(np.mean(errd[2000:])),
            3e-12,
        )
    )

    # frequency-domain prediction of the tracking error against simulation
    n = 150000
    rng = np.random.default_rng(3)
    d = synthesize(DEFAULT_FORCE, n, DT, rng)
    nz = white(0.3e-9, n, rng)
    for c in (PID.tuned(ax, 150.0, DT, delay=1), LQG(ax, DT, sigma_meas=0.3e-9, delay=1)):
        r = simulate(p, c, _hold(n), d, nz, delay=1)
        pr = mg.predicted_rms(p, c, 1, DEFAULT_FORCE.psd, 0.3e-9)
        out.append(
            check(
                f"{c.name}: simulated rms error vs prediction from the spectra and |P S|, |T|",
                abs(np.std(r.e[10000:]) / pr["total"] - 1),
                0.04,
            )
        )
    c4 = LQG(ax, DT, sigma_meas=0.3e-9, delay=4)
    r4 = simulate(p, LQG(ax, DT, sigma_meas=0.3e-9, delay=4), _hold(n), d, nz, delay=4)
    out.append(
        check(
            "LQG, 4 samples of delay: simulated rms vs prediction (steady filter gain with delay states)",
            abs(
                np.std(r4.e[10000:])
                / mg.predicted_rms(p, c4, 4, DEFAULT_FORCE.psd, 0.3e-9)["total"]
                - 1
            ),
            0.04,
        )
    )
    lq = LQG(ax, DT, delay=1)
    m = mg.margins(f, mg.loop_gain(p, lq, f, 1))
    out.append(
        check(
            "LQG: phase margin with the default process noise [deg]", m["phase_margin"], 40.0, ">="
        )
    )
    m0 = mg.margins(f, mg.loop_gain(p, LQG(ax, DT, delay=1, q_process=1e-6), f, 1))
    out.append(
        check(
            "LQG: loop transfer recovery, margin gained by raising q_process [deg]",
            m["phase_margin"] - m0["phase_margin"],
            15.0,
            ">=",
        )
    )
    return out


# ------------------------------------------------------------------------ MPC
def mpc_checks() -> list[dict]:
    out = []
    rng = np.random.default_rng(0)
    worst = worst_k = 0.0
    for n in (6, 12, 20):
        M = rng.normal(size=(n, n))
        P = M @ M.T + np.eye(n)
        q = rng.normal(size=n) * 5
        A = np.vstack([np.eye(n), rng.normal(size=(3, n))])
        lo, hi = -0.3 * np.ones(n + 3), 0.3 * np.ones(n + 3)
        s = QP(P, A).solve(q, lo, hi, max_iter=20000, eps_abs=1e-10, eps_rel=1e-10)
        ref = minimize(
            lambda x, P=P, q=q: 0.5 * x @ P @ x + q @ x,
            np.zeros(n),
            jac=lambda x, P=P, q=q: P @ x + q,
            constraints=[LinearConstraint(A, lo, hi)],
            method="trust-constr",
            options={"gtol": 1e-12, "xtol": 1e-14, "maxiter": 5000},
        )
        worst = max(worst, np.max(np.abs(ref.x - s.x)))
        worst_k = max(worst_k, *kkt_residual(P, q, A, lo, hi, s.x, s.y).values())
    out.append(check("QP: ADMM solution vs scipy trust-constr, 3 random problems", worst, 1e-6))
    out.append(
        check(
            "QP: optimality conditions (stationarity, feasibility, complementarity)", worst_k, 1e-7
        )
    )
    # badly scaled problem (forces in N, cost weights 1e-15): same answer after scaling
    P = np.array([[3e-15, 1e-15], [1e-15, 2e-15]])
    q = np.array([-2e-12, 1e-12])
    A = np.eye(2)
    s = QP(P, A).solve(q, [-500, -500], [500, 500], max_iter=20000, eps_abs=1e-10, eps_rel=1e-10)
    xs = np.linalg.solve(P, -q)
    xs_c = np.clip(xs, -500, 500)
    ref = minimize(
        lambda x: (0.5 * x @ P @ x + q @ x) * 1e15,
        xs_c,
        bounds=[(-500, 500)] * 2,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12},
    )
    out.append(
        check(
            "QP: badly scaled problem (weights 1e-15) vs bounded L-BFGS-B [N]",
            np.max(np.abs(s.x - ref.x)),
            1e-3,
        )
    )
    try:
        QP(np.eye(2), np.eye(2)).solve([0, 0], [1, 1], [0, 0])
        bad = 1.0
    except ValueError:
        bad = 0.0
    out.append(check("QP: crossed bounds are rejected", bad, 0.0))

    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    sc = tj.scan(0.035, 0.15, 30.0, 3000.0, DT)
    n = sc.t.size
    rng = np.random.default_rng(1)
    d = synthesize(DEFAULT_FORCE, n, DT, rng)
    nz = white(0.1e-9, n, rng)
    kw = dict(sigma_meas=0.1e-9, delay=1)
    a = simulate(p, LQG(ax, DT, **kw), sc, d, nz, delay=1)
    b = simulate(p, MPC(ax, DT, horizon=20, u_max=1e9, **kw), sc, d, nz, delay=1)
    out.append(
        check(
            "MPC: without active constraints it reproduces LQG (force, relative)",
            np.max(np.abs(a.u - b.u)) / np.max(np.abs(a.u)),
            1e-8,
        )
    )
    # first move of the condensed QP against scipy on the same matrices
    mp = MPC(ax, DT, horizon=12, u_max=50.0, **kw)
    mp.reset(_hold(100))
    dx = np.array([2e-7, 1e-4])
    du = mp.feedback(0, dx)
    qv = mp.F @ dx
    ref = minimize(
        lambda x: (0.5 * x @ mp.H @ x + qv @ x) / mp.H[0, 0],
        np.zeros(12),
        jac=lambda x: (mp.H @ x + qv) / mp.H[0, 0],
        bounds=[(-50, 50)] * 12,
        method="L-BFGS-B",
        options={"ftol": 1e-16, "gtol": 1e-14, "maxiter": 5000},
    )
    out.append(
        check(
            "MPC: constrained first move vs bounded L-BFGS-B on the same QP [N]",
            abs(du - ref.x[0]),
            1e-3,
        )
    )
    # the plan needs 418 N; the actuator gives 300 N, so the reference cannot be followed
    u_max = 300.0
    dd = d
    rm = simulate(p, MPC(ax, DT, horizon=20, u_max=u_max, **kw), sc, dd, nz, delay=1, u_max=u_max)
    rl = simulate(p, LQG(ax, DT, **kw), sc, dd, nz, delay=1, u_max=u_max)
    out.append(
        check(
            "MPC: commanded force never beyond the actuator limit [N]",
            np.max(np.abs(rm.u_cmd)) - u_max,
            1e-6,
        )
    )
    out.append(check("MPC: clipped samples under a tight limit", rm.saturated, 0))
    out.append(
        check(
            "LQG under the same limit asks for more than the actuator has (clipped samples)",
            rl.saturated,
            1,
            ">=",
        )
    )
    out.append(
        check(
            "MPC: error in the gate after the infeasible ramp, relative to clipped LQG",
            metrics(rm)["rms"] / metrics(rl)["rms"],
            1.0,
        )
    )
    # travel limit
    y_max = 2e-6
    r0 = np.full(1500, 3e-6)
    z = np.zeros(1500)
    tr = tj.Trajectory(np.arange(1500) * DT, r0, z, z, z, np.ones(1500, bool))
    mt = MPC(ax, DT, horizon=30, u_max=200.0, y_max=y_max, feedforward=False, **kw)
    rt = simulate(p, mt, tr, u_max=200.0, x0=[0.0, 0.0], delay=1)
    out.append(
        check(
            "MPC: travel limit respected when the reference lies beyond it [m]",
            np.max(rt.y) - y_max,
            2e-9,
        )
    )
    out.append(check("MPC: and the stage does reach the limit", abs(rt.y[-1] / y_max - 1), 0.01))
    return out


# ------------------------------------------------------------------- exposure
def exposure_checks() -> list[dict]:
    out = []
    w = ex.slit_window(0.0133, DT)
    p, a = 44e-9, 5e-9
    T = w.size * DT
    t = np.arange(6000) * DT
    e = a * np.sin(2 * np.pi * (10 / T) * t)  # ten periods per window
    ma, msd, valid = ex.moving_stats(e, w)
    out.append(
        check(
            "exposure: MSD of a sine over whole periods = a / sqrt(2)",
            np.max(np.abs(msd[valid] / (a / np.sqrt(2)) - 1)),
            1e-3,
        )
    )
    out.append(check("exposure: its MA vanishes [m]", np.max(np.abs(ma[valid])), 1e-12))
    # a sampled sine over whole periods visits equally spaced phases: sum -> J0 up to aliasing
    out.append(
        check(
            "fading: sinusoidal vibration, factor = |J0(2 pi a / p)|",
            np.max(np.abs(ex.fading_exact(e, w, p)[valid] - abs(j0(2 * np.pi * a / p)))),
            1e-6,
        )
    )
    D = 12e-9
    e = D * (t / T)
    ma, msd, valid = ex.moving_stats(e, w)
    k = np.flatnonzero(valid)[100]
    out.append(
        check("exposure: MA of a drift = value at the window centre", abs(ma[k] - e[k]) / D, 1e-12)
    )
    out.append(
        check(
            "exposure: MSD of a drift D across the window = D / sqrt(12)",
            abs(msd[k] / (D / np.sqrt(12)) - 1),
            2 / w.size**2 + 1e-3,
        )
    )
    sinc = abs(np.sin(np.pi * D / p) / (w.size * np.sin(np.pi * D / p / w.size)))
    out.append(
        check(
            "fading: linear drift, factor = Dirichlet kernel (|sinc(D/p)| in the limit)",
            abs(ex.fading_exact(e, w, p)[k] - sinc),
            1e-12,
        )
    )
    out.append(
        check(
            "fading: and that is within 0.1 % of |sinc(D/p)|",
            abs(ex.fading_exact(e, w, p)[k] / abs(np.sinc(D / p)) - 1),
            1e-3,
        )
    )
    rng = np.random.default_rng(4)
    sg = 4e-9
    eg = rng.normal(0, sg, 400000)
    wl = np.ones(200001) / 200001
    fg = abs(np.sum(wl * np.exp(2j * np.pi * eg[:200001] / p)))
    out.append(
        check(
            "fading: Gaussian motion, factor = exp(-2 pi^2 sigma^2 / p^2)",
            abs(fg / ex.fading_gaussian(sg, p) - 1),
            0.01,
        )
    )
    # direct blur of an image against the factor
    x = np.arange(440) * 1e-10
    img = 0.5 + 0.4 * np.cos(2 * np.pi * x / p)
    ev = a * np.sin(2 * np.pi * np.arange(w.size) / w.size * 7) + 2e-9
    blurred = ex.blur_profile(img, 1e-10, ev, w)
    direct = sum(
        wi * (0.5 + 0.4 * np.cos(2 * np.pi * (x - ei) / p)) for wi, ei in zip(w, ev, strict=True)
    )
    out.append(
        check(
            "fading: Fourier-shift blur vs direct sum of shifted images",
            np.max(np.abs(blurred - direct)),
            1e-12,
        )
    )
    con = (blurred.max() - blurred.min()) / (blurred.max() + blurred.min())
    fac = abs(np.sum(w * np.exp(2j * np.pi * ev / p)))
    # the grid samples the cosine on 440 points: the peak is found to second order
    out.append(
        check(
            "fading: contrast of the blurred image = contrast x fading factor",
            abs(con / (0.8 * fac) - 1),
            1e-4,
        )
    )
    shift = np.angle(np.sum(blurred * np.exp(-2j * np.pi * x / p))) * -p / (2 * np.pi)
    out.append(
        check(
            "fading: the blurred image moves by the phase of the factor (about MA) [m]",
            abs(shift - np.angle(np.sum(w * np.exp(2j * np.pi * ev / p))) * p / (2 * np.pi)),
            1e-15,
        )
    )
    for shape in ("tophat", "trapezoid", "gaussian"):
        ws = ex.slit_window(0.0133, DT, shape)
        out.append(
            check(
                f"exposure: {shape} window has unit sum and odd length",
                abs(ws.sum() - 1) + (1 - ws.size % 2),
                1e-12,
            )
        )

    # image transform
    n = 400
    tt = np.arange(n) * DT
    z6 = np.zeros((n, 6))
    T4 = ImageTransform()

    def pose(ew, em):
        return StagePose(tt, z6, ew, z6, em, z6 + 1e-20, np.ones(n, bool), T4)

    em = z6.copy()
    em[:, 0], em[:, 1], em[:, 2] = 8e-9, -4e-9, 16e-9
    d = ex.image_displacement(pose(z6, em))
    out.append(
        check(
            "transform: reticle x, y displacement d appears as -d/4",
            np.max(np.abs(d[:, :2] - np.array([-2e-9, 1e-9]))),
            1e-18,
        )
    )
    out.append(
        check(
            "transform: reticle height d defocuses by d/16", np.max(np.abs(d[:, 2] - 1e-9)), 1e-18
        )
    )
    ew = z6.copy()
    ew[:, 1] = 3e-9
    em = z6.copy()
    em[:, 1] = -12e-9
    out.append(
        check(
            "transform: reticle following the wafer at -4x leaves no image motion [m]",
            np.max(np.abs(ex.image_displacement(pose(ew, em)))),
            1e-18,
        )
    )
    ew = z6.copy()
    ew[:, 5] = 1e-7
    out.append(
        check(
            "transform: wafer Rz moves the slit edge (x = 13 mm) by -Rz x in y",
            np.max(np.abs(ex.image_displacement(pose(ew, z6), x_field=13e-3)[:, 1] + 1.3e-9)),
            1e-18,
        )
    )
    em = z6.copy()
    em[:, 5] = 1e-7
    out.append(
        check(
            "transform: equal Rz of both stages cancels everywhere in the slit",
            np.max(np.abs(ex.image_displacement(pose(ew, em), 13e-3, 1e-3))),
            1e-18,
        )
    )
    ew = z6.copy()
    ew[:, 4] = 1e-7
    out.append(
        check(
            "transform: wafer Ry tilts the focus across the slit, z = -(-Ry x)",
            np.max(np.abs(ex.image_displacement(pose(ew, z6), x_field=13e-3)[:, 2] - 1.3e-9)),
            1e-18,
        )
    )
    return out


# --------------------------------------------------------------------- engine
def _cfg(**kw):
    c = {
        "plan": {"fields": 2, "field_length": 8e-3, "dt": DT},
        "wafer": StageSpec(),
        "mask": StageSpec(
            body=RigidBody6(mass=12.0, inertia=(0.12, 0.12, 0.22), cog=(0, 0, -0.02)),
            f_max=800.0,
            bandwidth=200.0,
        ),
        "seed": 7,
    }
    c.update(kw)
    return c


def engine_checks() -> list[dict]:
    out = []
    E = StageEngine()
    out.append(
        check(
            "contract: StageEngine implements the TimeEngine protocol",
            float(isinstance(E, TimeEngine)),
            1.0,
            ">=",
        )
    )
    t0 = time.perf_counter()
    s = E.run(E.initialize(_cfg()))
    sec = time.perf_counter() - t0
    pose = E.observe(s)
    out.append(
        check(
            "nominal run: no actuator saturation (samples)", s.wafer.saturated + s.mask.saturated, 0
        )
    )
    out.append(
        check(
            "nominal run: peak actuator force / limit",
            max(
                np.abs(s.wafer.force).max() / s.wafer.spec.f_max,
                np.abs(s.mask.force).max() / s.mask.spec.f_max,
            ),
            1.0,
        )
    )
    g = pose.gate
    out.append(
        check(
            "nominal run: wafer scan-axis error in the gate, rms [nm]",
            np.sqrt(np.mean(pose.wafer_error[g, 1] ** 2)) / NM,
            5.0,
        )
    )
    out.append(
        check(
            "nominal run: every pose finite and the contract validates",
            float(np.all(np.isfinite(pose.wafer)) and np.all(np.isfinite(pose.mask))),
            1.0,
            ">=",
        )
    )
    out.append(check("runtime: both stages, six axes each [us per sample]", sec / s.k * 1e6, 400.0))
    s2 = E.run(E.initialize(_cfg()))
    out.append(
        check(
            "reproducibility: same seed, identical poses",
            np.max(np.abs(E.observe(s2).wafer - pose.wafer)),
            0.0,
        )
    )
    s3 = E.run(E.initialize(_cfg(seed=8)))
    out.append(
        check(
            "reproducibility: another seed gives another realisation [m]",
            np.max(np.abs(E.observe(s3).wafer - pose.wafer)),
            1e-11,
            ">=",
        )
    )
    # chunks and checkpoint
    s4 = E.initialize(_cfg())
    E.advance(s4, None, 300 * DT)
    chk = E.checkpoint(s4)
    E.advance(s4, None, 517 * DT)
    E.run(s4)
    out.append(
        check(
            "engine: advancing in pieces equals one run",
            np.max(np.abs(E.observe(s4).wafer - pose.wafer)),
            0.0,
        )
    )
    s5 = E.run(E.restore(chk))
    out.append(
        check(
            "engine: restart from a checkpoint is bit-identical",
            np.max(np.abs(E.observe(s5).wafer - pose.wafer))
            + np.max(np.abs(E.observe(s5).mask - pose.mask)),
            0.0,
        )
    )
    out.append(
        check("engine: the checkpoint itself is not advanced by the restart", chk["state"].k, 300)
    )
    # external wrench
    s6 = E.initialize(_cfg())
    E.advance(s6, {"wafer_wrench": [0, 0, 0.5, 0, 0, 0]}, 2000 * DT)
    out.append(
        check(
            "engine: a held 0.5 N external force is rejected (z error at the end) [nm]",
            abs(np.mean(E.observe(s6).wafer_error[-300:, 2])) / NM,
            0.5,
        )
    )

    # no disturbance, no noise, exact model: nothing but round-off in the gate
    quiet = dict(force_spectrum=Spectrum(()), sensor_noise=0.0)
    sq = E.run(
        E.initialize(
            _cfg(wafer=StageSpec(**quiet), mask=dataclasses.replace(_cfg()["mask"], **quiet))
        )
    )
    pq = E.observe(sq)
    out.append(
        check(
            "6-DOF: exact model, no disturbance: error of every axis in the gate [m, rad]",
            np.max(np.abs(pq.wafer_error[pq.gate])),
            1e-11,
        )
    )
    # a centre-of-gravity error couples the scan force into a rotation about x
    true = dataclasses.replace(RigidBody6(), cog=(0.0, 0.0, -0.035))
    c1 = _cfg(wafer=StageSpec(body=true, nominal=RigidBody6(), **quiet))
    c1["plan"] = {**c1["plan"], "fields": 1}
    sm = E.run(E.initialize(c1))
    pm = E.observe(sm)
    # quasi-static estimate: torque m a dz against the proportional gain of the Rx loop
    kp = 0.25 * (2 * np.pi * 150.0) ** 2 / 3
    est = 20.0 * np.max(np.abs(sm.plan.wafer.a[:, 1])) * 0.005 / kp
    out.append(
        check(
            "6-DOF: 5 mm centre-of-gravity error leaks the scan into Rx: peak / (m a dz / kp)",
            abs(np.max(np.abs(pm.wafer_error[:, 3])) / est - 0.75),
            0.25,
        )
    )
    out.append(
        check(
            "6-DOF: and into no axis it cannot reach (x, z, Ry, Rz) [m, rad]",
            np.max(np.abs(pm.wafer_error[:, [0, 2, 4, 5]])),
            1e-11,
        )
    )
    # covariance
    out.append(
        check(
            "contract: covariance of a PID axis = sensor noise through the decoupling (relative)",
            abs(pose.covariance[5, 1] / s.wafer.pose_sigma[1] ** 2 - 1),
            1e-12,
        )
    )
    bad = dataclasses.replace(pose, wafer=pose.wafer[:, :5])
    try:
        bad.validate()
        r = 1.0
    except ValueError:
        r = 0.0
    out.append(check("contract: a pose with the wrong shape is rejected", r, 0.0))
    im = E.image(s)
    out.append(
        check(
            "contract: image motion validates; MSD non-negative", float(np.min(im.msd)), 0.0, ">="
        )
    )
    v = im.valid
    h = int(round(s.exposure_time / DT)) // 2
    idx = np.flatnonzero(v)
    out.append(
        check(
            "exposure: every valid sample has its whole window inside the gate",
            float(
                all(
                    pose.gate[max(i - h, 0) : i + h + 1].all()
                    for i in idx[:: max(idx.size // 200, 1)]
                )
            ),
            1.0,
            ">=",
        )
    )
    # synchronisation: common-mode following error cancels
    out.append(
        check(
            "exposure: image y error is not larger than the two stages added in quadrature x 1.5 [nm]",
            np.sqrt(np.mean(im.dy[g] ** 2))
            / np.sqrt(
                np.mean(pose.wafer_error[g, 1] ** 2) + np.mean(pose.mask_error[g, 1] ** 2) / 16
            ),
            1.5,
        )
    )
    return out


GROUPS = {
    "plant": plant_checks,
    "trajectory": trajectory_checks,
    "disturbance": disturbance_checks,
    "control": control_checks,
    "mpc": mpc_checks,
    "exposure": exposure_checks,
    "engine": engine_checks,
}


def run(groups: list[str] | None = None) -> list[dict]:
    rows = []
    for name in groups or GROUPS:
        if name not in GROUPS:
            raise ValueError(f"unknown group {name!r} (one of {list(GROUPS)})")
        rows += GROUPS[name]()
    return rows
