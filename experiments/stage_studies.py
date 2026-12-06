"""Every table and figure of the README.

    python experiments/stage_studies.py                        # all studies
    python experiments/stage_studies.py --only controllers mpc # a subset

Tables go to ``results/`` (CSV) with the headline numbers in ``results/summary.json``;
figures go to ``docs/images/``. Every random sequence comes from a seed written in
the table next to its result.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from euv_stage import exposure as ex
from euv_stage import margins as mg
from euv_stage import plotting as P
from euv_stage import trajectory as tj
from euv_stage import validation
from euv_stage.control import LQG, MPC, PID, Feedforward, Notch
from euv_stage.disturbance import DEFAULT_FORCE, synthesize, white
from euv_stage.plant import Axis, Mode, step_response_2nd
from euv_stage.run import build, run
from euv_stage.run import simulate as run_sim
from euv_stage.simulate import metrics, simulate, step_metrics

ROOT = Path(__file__).resolve().parents[1]
RES, IMG = ROOT / "results", ROOT / "docs" / "images"
NM = 1e-9
DT = 1e-4
SUMMARY: dict = {}
S = P.SERIES
COL = {"PID": S[3], "PID + FF": S[0], "LQG": S[1], "MPC": S[2]}

MASS = 20.0
BW = 150.0
DELAY = 1
SIGMA = 0.1 * NM  # sensor noise per sample
FORCE = DEFAULT_FORCE.scaled(0.25)  # about 7 mN rms
SCAN = dict(length=0.035, v_scan=0.15, a_max=30.0, j_max=3000.0, dt=DT)
AX = Axis(MASS)


def hold(n: int) -> tj.Trajectory:
    z = np.zeros(n)
    return tj.Trajectory(np.arange(n) * DT, z, z, z, z, np.ones(n, bool))


def controllers(u_max: float = np.inf, horizon: int = 20, model: Axis = AX, delay: int = DELAY):
    """The four controllers of the comparison, all designed on the same model."""
    kw = dict(sigma_meas=SIGMA, delay=delay)
    return {
        "PID": lambda: PID.tuned(model, BW, DT, feedforward=False, delay=delay),
        "PID + FF": lambda: PID.tuned(model, BW, DT, delay=delay),
        "LQG": lambda: LQG(model, DT, **kw),
        "MPC": lambda: MPC(model, DT, horizon=horizon, u_max=u_max, **kw),
    }


def noise(seed: int, n: int, scale: float = 1.0, sigma: float = SIGMA):
    rng = np.random.default_rng(seed)
    return synthesize(FORCE.scaled(scale), n, DT, rng), white(sigma, n, rng)


def settle_time(res, band: float) -> float:
    """Time after the gate opens until the error stays inside ``band`` to its end."""
    g = np.flatnonzero(res.gate)
    out = np.flatnonzero(np.abs(res.e[g]) > band)
    if out.size == 0:
        return 0.0
    if out[-1] == g.size - 1:
        return float("nan")
    return float((out[-1] + 1) * DT)


# ------------------------------------------------------- step response (spec 1)
def study_step() -> None:
    wn = 2 * np.pi * 25.0
    t = np.arange(1200) * DT
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rows = []
    for i, zeta in enumerate((0.1, 0.3, 0.7, 1.0, 2.0)):
        a = Axis(MASS, MASS * wn**2, 2 * zeta * wn * MASS)
        p = a.model().sampled(DT)
        x, y = np.zeros(2), np.empty(t.size)
        for k in range(t.size):
            y[k] = x[0]
            x = p.A @ x + p.B[:, 0]
        ref = step_response_2nd(t, wn, zeta)
        y *= a.stiffness
        ax.plot(t * 1e3, ref, color=S[i], lw=2, label=f"ζ = {zeta:g}")
        ax.plot(t[::40] * 1e3, y[::40], "o", color=S[i], ms=4, mec="white", mew=0.6)
        sm = step_metrics(t, y, 1.0)
        rows.append(
            {
                "zeta": zeta,
                "max_abs_error": float(np.max(np.abs(y - ref))),
                "overshoot": sm["overshoot"],
                "overshoot_analytic": float(np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)))
                if zeta < 1
                else 0.0,
                "settling_2pct_ms": sm["settling"] * 1e3,
            }
        )
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("position × k / F")
    ax.set_title(
        "Mass–spring–damper, 25 Hz: sampled model (dots) on the analytic response (lines)",
        fontsize=10,
    )
    ax.legend(ncol=5, loc="lower right", fontsize=8)
    P.save(fig, IMG / "step_response.png")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "step_response.csv", index=False)
    SUMMARY["step"] = {"max_abs_error": float(df.max_abs_error.max())}


# ------------------------------------------- controller comparison (spec question)
CONDITIONS = {
    "nominal": dict(),
    "plant mismatch": dict(true=Axis(MASS * 1.03, modes=(Mode(900.0, 0.01, -0.15),))),
    "strong disturbance": dict(scale=4.0),
    "tight actuator": dict(u_max=300.0),
}
SEEDS = range(10)
BAND = 5 * NM


def study_controllers() -> None:
    sc = tj.scan(**SCAN, settle=0.0)  # the gate opens when the acceleration ends
    n = sc.t.size
    rows, traces = [], {}
    for cond, o in CONDITIONS.items():
        true = o.get("true", AX)
        plant = true.model().sampled(DT)
        u_max = o.get("u_max", 1000.0)
        for name, make in controllers(
            u_max if cond == "tight actuator" else 1e9,
            horizon=60 if cond == "tight actuator" else 20,
        ).items():
            for seed in SEEDS:
                d, nz = noise(seed, n, o.get("scale", 1.0))
                c = make()
                r = simulate(plant, c, sc, d, nz, delay=DELAY, u_max=u_max)
                m = metrics(r)
                rows.append(
                    {
                        "condition": cond,
                        "controller": name,
                        "seed": seed,
                        "rms_nm": m["rms"] / NM,
                        "peak_nm": m["peak"] / NM,
                        "settling_ms": settle_time(r, BAND) * 1e3,
                        "effort_rms_N": m["u_rms"],
                        "effort_peak_N": m["u_peak"],
                        "clipped_samples": m["saturated"],
                        "us_per_sample": m["seconds"] / n * 1e6,
                    }
                )
                if seed == 0:
                    traces[(cond, name)] = r
    df = pd.DataFrame(rows)
    df.to_csv(RES / "controllers_runs.csv", index=False)
    g = df.groupby(["condition", "controller"], sort=False)
    tab = g.agg(
        rms_nm=("rms_nm", "mean"),
        rms_sd_nm=("rms_nm", "std"),
        peak_nm=("peak_nm", "mean"),
        settling_ms=("settling_ms", "median"),
        effort_rms_N=("effort_rms_N", "mean"),
        effort_peak_N=("effort_peak_N", "max"),
        clipped_samples=("clipped_samples", "mean"),
        us_per_sample=("us_per_sample", "median"),
    ).reset_index()
    # margins on the design model
    f = mg.frequencies(DT)
    p = AX.model().sampled(DT)
    marg = {}
    for name, make in controllers().items():
        m = mg.margins(f, mg.loop_gain(p, make(), f, DELAY))
        marg[name] = m
    for k in ("phase_margin", "gain_margin_db", "sensitivity_peak_db", "crossover"):
        tab[k] = [marg[c][k] for c in tab.controller]
    tab.to_csv(RES / "controllers.csv", index=False)

    # figure 1: bars of rms per condition (log axis)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    conds = list(CONDITIONS)
    w = 0.2
    for i, name in enumerate(COL):
        sub = tab[tab.controller == name].set_index("condition").loc[conds]
        x = np.arange(len(conds)) + (i - 1.5) * w
        ax.bar(x, sub.rms_nm, w * 0.9, color=COL[name], label=name)
        ax.errorbar(x, sub.rms_nm, sub.rms_sd_nm, fmt="none", ecolor="#444444", lw=1)
        for xi, v in zip(x, sub.rms_nm, strict=True):
            ax.text(
                xi,
                v * 1.12,
                f"{v:.2g}" if v < 100 else f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=P.TEXT2,
            )
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(conds)), conds)
    ax.set_ylabel("tracking error in the gate, rms [nm]")
    ax.set_title(
        "Same plant, limits, trajectory and ten seeds per bar (line: ± 1 s.d. over seeds)",
        fontsize=10,
    )
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="x", visible=False)
    P.save(fig, IMG / "controllers.png")

    # figure 2: error traces, seed 0
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for axx, cond in zip(axs.ravel(), conds, strict=True):
        t = sc.t * 1e3
        P.shade_gate(axx, t, sc.gate)
        for name in ("PID + FF", "LQG", "MPC"):
            axx.plot(t, traces[(cond, name)].e / NM, color=COL[name], lw=1.2, label=name)
        lim = {
            "nominal": 6,
            "plant mismatch": 400,
            "strong disturbance": 15,
            "tight actuator": 400,
        }[cond]
        axx.set_ylim(-lim, lim)
        axx.set_title(cond, loc="left", fontsize=10)
    axs[0, 0].legend(ncol=3, fontsize=8, loc="upper right")
    for a in axs[1]:
        a.set_xlabel("time [ms]")
    for a in axs[:, 0]:
        a.set_ylabel("tracking error [nm]")
    fig.suptitle(
        "One scan, seed 0 (grey: slit open; note the different vertical scales)",
        y=0.96,
        fontsize=10,
    )
    P.save(fig, IMG / "controllers_traces.png")

    def cell(cond, name, col="rms_nm"):
        return float(tab[(tab.condition == cond) & (tab.controller == name)][col].iloc[0])

    SUMMARY["controllers"] = {
        "seeds": len(SEEDS),
        "rms_nm": {c: {n_: cell(c, n_) for n_ in COL} for c in conds},
        "settling_ms": {c: {n_: cell(c, n_, "settling_ms") for n_ in COL} for c in conds},
        "us_per_sample": {n_: cell("nominal", n_, "us_per_sample") for n_ in COL},
        "us_per_sample_tight": {n_: cell("tight actuator", n_, "us_per_sample") for n_ in COL},
        "phase_margin": {n_: marg[n_]["phase_margin"] for n_ in COL},
        "sensitivity_peak_db": {n_: marg[n_]["sensitivity_peak_db"] for n_ in COL},
        "crossover": {n_: marg[n_]["crossover"] for n_ in COL},
        "mpc_over_lqg_nominal": cell("nominal", "MPC") / cell("nominal", "LQG"),
        "mpc_over_pidff_nominal": cell("nominal", "MPC") / cell("nominal", "PID + FF"),
        "mpc_over_lqg_tight": cell("tight actuator", "MPC") / cell("tight actuator", "LQG"),
        "mpc_over_pidff_tight": cell("tight actuator", "MPC") / cell("tight actuator", "PID + FF"),
    }
    # fair comparison: LQG retuned to the crossover of the PID
    lq = LQG(AX, DT, bandwidth=100.0, sigma_meas=SIGMA, delay=DELAY)
    m = mg.margins(f, mg.loop_gain(p, lq, f, DELAY))
    e = []
    for seed in SEEDS:
        d, nz = noise(seed, n)
        e.append(
            metrics(
                simulate(
                    p,
                    LQG(AX, DT, bandwidth=100.0, sigma_meas=SIGMA, delay=DELAY),
                    sc,
                    d,
                    nz,
                    delay=DELAY,
                )
            )["rms"]
            / NM
        )
    SUMMARY["controllers"]["lqg_matched"] = {
        "crossover": m["crossover"],
        "phase_margin": m["phase_margin"],
        "rms_nm": float(np.mean(e)),
    }


# ------------------------------------------------------------ MPC horizon
def study_mpc() -> None:
    sc = tj.scan(**SCAN, settle=0.0)
    n = sc.t.size
    p = AX.model().sampled(DT)
    rows = []
    for u_max in (300.0, 380.0):
        for N in (5, 10, 20, 40, 60, 80):
            for seed in range(4):
                d, nz = noise(seed, n)
                c = MPC(AX, DT, horizon=N, u_max=u_max, sigma_meas=SIGMA, delay=DELAY)
                r = simulate(p, c, sc, d, nz, delay=DELAY, u_max=u_max)
                m = metrics(r)
                rows.append(
                    {
                        "u_max_N": u_max,
                        "horizon": N,
                        "horizon_ms": N * DT * 1e3,
                        "seed": seed,
                        "rms_nm": m["rms"] / NM,
                        "peak_nm": m["peak"] / NM,
                        "settling_ms": settle_time(r, BAND) * 1e3,
                        "us_per_sample": m["seconds"] / n * 1e6,
                        "iterations_mean": float(np.mean(c.iterations)),
                        "iterations_max": int(np.max(c.iterations)),
                        "active_samples": c.active,
                        "clipped_samples": m["saturated"],
                    }
                )
        for seed in range(4):
            d, nz = noise(seed, n)
            r = simulate(
                p, LQG(AX, DT, sigma_meas=SIGMA, delay=DELAY), sc, d, nz, delay=DELAY, u_max=u_max
            )
            m = metrics(r)
            rows.append(
                {
                    "u_max_N": u_max,
                    "horizon": 0,
                    "horizon_ms": 0.0,
                    "seed": seed,
                    "rms_nm": m["rms"] / NM,
                    "peak_nm": m["peak"] / NM,
                    "settling_ms": settle_time(r, BAND) * 1e3,
                    "us_per_sample": m["seconds"] / n * 1e6,
                    "iterations_mean": 0.0,
                    "iterations_max": 0,
                    "active_samples": 0,
                    "clipped_samples": m["saturated"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "mpc_horizon_runs.csv", index=False)
    tab = (
        df.groupby(["u_max_N", "horizon"])
        .mean(numeric_only=True)
        .drop(columns="seed")
        .reset_index()
    )
    tab.to_csv(RES / "mpc_horizon.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for i, u_max in enumerate((300.0, 380.0)):
        sub = tab[(tab.u_max_N == u_max) & (tab.horizon > 0)]
        lq = tab[(tab.u_max_N == u_max) & (tab.horizon == 0)].iloc[0]
        axs[0].plot(
            sub.horizon_ms, sub.rms_nm, "o-", color=S[i], lw=2, label=f"MPC, limit {u_max:.0f} N"
        )
        axs[0].axhline(lq.rms_nm, color=S[i], lw=1.2, ls="--", label=f"clipped LQG, {u_max:.0f} N")
        axs[1].plot(
            sub.horizon_ms, sub.us_per_sample, "o-", color=S[i], lw=2, label=f"limit {u_max:.0f} N"
        )
    axs[0].set_yscale("log")
    axs[0].set_xlabel("prediction horizon [ms]")
    axs[0].set_ylabel("error in the gate, rms [nm]")
    axs[0].legend(fontsize=8)
    axs[1].axhline(DT * 1e6, color=P.TEXT2, lw=1, ls=":")
    axs[1].text(0.3, DT * 1e6 * 1.05, "one sample period", color=P.TEXT2, fontsize=8)
    axs[1].set_xlabel("prediction horizon [ms]")
    axs[1].set_ylabel("computing time per sample [µs]")
    axs[1].legend(fontsize=8)
    fig.suptitle(
        "The scan needs 418 N: what the horizon buys when the actuator has less", fontsize=10
    )
    P.save(fig, IMG / "mpc_horizon.png")
    t300 = tab[tab.u_max_N == 300.0].set_index("horizon")
    SUMMARY["mpc"] = {
        "rms_nm_300": {int(k): float(v) for k, v in t300.rms_nm.items()},
        "us_per_sample_300": {int(k): float(v) for k, v in t300.us_per_sample.items()},
        "iterations_max_300": {
            int(k): int(v)
            for k, v in df[df.u_max_N == 300.0].groupby("horizon").iterations_max.max().items()
        },
        "rms_nm_380": {
            int(k): float(v)
            for k, v in tab[tab.u_max_N == 380.0].set_index("horizon").rms_nm.items()
        },
    }


# ---------------------------------------------- bandwidth: disturbance rejection
def study_bandwidth() -> None:
    p = AX.model().sampled(DT)
    f = mg.frequencies(DT)
    rows = []
    n = 60000
    d, nz = noise(0, n)
    for bw in (40, 60, 80, 100, 125, 150, 175, 200, 250, 300, 350, 400):
        c = PID.tuned(AX, float(bw), DT, delay=DELAY)
        m = mg.margins(f, mg.loop_gain(p, c, f, DELAY))
        pr = mg.predicted_rms(p, c, DELAY, FORCE.psd, SIGMA)
        r = simulate(p, PID.tuned(AX, float(bw), DT, delay=DELAY), hold(n), d, nz, delay=DELAY)
        e = r.e[5000:]
        rows.append(
            {
                "bandwidth_hz": bw,
                "crossover_hz": m["crossover"],
                "phase_margin_deg": m["phase_margin"],
                "gain_margin_db": m["gain_margin_db"],
                "sensitivity_peak_db": m["sensitivity_peak_db"],
                "rms_disturbance_nm": pr["disturbance"] / NM,
                "rms_noise_nm": pr["noise"] / NM,
                "rms_predicted_nm": pr["total"] / NM,
                "rms_simulated_nm": float(np.std(e) / NM)
                if np.max(np.abs(e)) < 1e-3
                else float("nan"),
                "seed": 0,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "bandwidth.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    a = axs[0]
    a.loglog(
        df.bandwidth_hz, df.rms_disturbance_nm, color=S[0], lw=2, label="from the force disturbance"
    )
    a.loglog(df.bandwidth_hz, df.rms_noise_nm, color=S[1], lw=2, label="from sensor noise")
    a.loglog(df.bandwidth_hz, df.rms_predicted_nm, color="#222222", lw=2, label="total, predicted")
    a.loglog(
        df.bandwidth_hz,
        df.rms_simulated_nm,
        "o",
        color=S[2],
        ms=6,
        mec="white",
        label="simulated, 6 s",
    )
    a.set_xlabel("PID bandwidth [Hz]")
    a.set_ylabel("standstill error, rms [nm]")
    a.legend(fontsize=8)
    b = axs[1]
    b.plot(df.bandwidth_hz, df.phase_margin_deg, "o-", color=S[0], lw=2)
    b.axhline(30, color=P.TEXT2, lw=1, ls=":")
    b.text(42, 30.5, "a common lower bound, 30°", fontsize=8, color=P.TEXT2)
    b.set_xlabel("PID bandwidth [Hz]")
    b.set_ylabel("phase margin with one sample of delay [deg]")
    from matplotlib.ticker import ScalarFormatter

    a.set_xticks([40, 60, 100, 150, 200, 300, 400])
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    fig.suptitle("More bandwidth rejects more, until the delay eats the margins", fontsize=10)
    P.save(fig, IMG / "bandwidth.png")
    best = df.loc[df.rms_predicted_nm.idxmin()]
    lo, hi = df[df.bandwidth_hz == 60].iloc[0], df[df.bandwidth_hz == 150].iloc[0]
    SUMMARY["bandwidth"] = {
        "rms_at_150_nm": float(hi.rms_predicted_nm),
        "sim_at_150_nm": float(hi.rms_simulated_nm),
        "phase_margin_150": float(hi.phase_margin_deg),
        "phase_margin_300": float(df[df.bandwidth_hz == 300].phase_margin_deg.iloc[0]),
        "phase_margin_400": float(df[df.bandwidth_hz == 400].phase_margin_deg.iloc[0]),
        "slope_60_150": float(
            np.log(hi.rms_disturbance_nm / lo.rms_disturbance_nm) / np.log(150 / 60)
        ),
        "best_bandwidth": float(best.bandwidth_hz),
        "best_rms_nm": float(best.rms_predicted_nm),
        "max_pred_vs_sim": float(np.nanmax(np.abs(df.rms_simulated_nm / df.rms_predicted_nm - 1))),
    }


# ------------------------------------------------------ delay and sensor noise
def study_delay() -> None:
    p = AX.model().sampled(DT)
    f = mg.frequencies(DT)
    rows = []
    for delay in range(0, 9):
        for name, c in (
            ("PID + FF", PID.tuned(AX, BW, DT, delay=delay)),
            ("LQG", LQG(AX, DT, sigma_meas=SIGMA, delay=delay)),
        ):
            m = mg.margins(f, mg.loop_gain(p, c, f, delay))
            pr = mg.predicted_rms(p, c, delay, FORCE.psd, SIGMA)
            stable = m["phase_margin"] > 0 and m["gain_margin"] > 1
            rows.append(
                {
                    "delay_samples": delay,
                    "delay_us": delay * DT * 1e6,
                    "controller": name,
                    "phase_margin_deg": m["phase_margin"],
                    "gain_margin_db": m["gain_margin_db"],
                    "sensitivity_peak_db": m["sensitivity_peak_db"],
                    "rms_nm": pr["total"] / NM if stable else float("nan"),
                }
            )
    dd = pd.DataFrame(rows)
    dd.to_csv(RES / "delay.csv", index=False)
    rows = []
    for sig in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        for name, c in (
            ("PID + FF", PID.tuned(AX, BW, DT, delay=DELAY)),
            ("LQG", LQG(AX, DT, sigma_meas=sig * NM, delay=DELAY)),
        ):
            pr = mg.predicted_rms(p, c, DELAY, FORCE.psd, sig * NM)
            rows.append(
                {
                    "sensor_noise_nm": sig,
                    "controller": name,
                    "rms_nm": pr["total"] / NM,
                    "rms_noise_nm": pr["noise"] / NM,
                    "rms_disturbance_nm": pr["disturbance"] / NM,
                }
            )
    dn = pd.DataFrame(rows)
    dn.to_csv(RES / "sensor_noise.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for name in ("PID + FF", "LQG"):
        s1, s2 = dd[dd.controller == name], dn[dn.controller == name]
        axs[0].plot(s1.delay_us, s1.phase_margin_deg, "o-", color=COL[name], lw=2, label=name)
        axs[1].plot(s1.delay_us, s1.rms_nm, "o-", color=COL[name], lw=2, label=name)
        axs[2].loglog(s2.sensor_noise_nm, s2.rms_nm, "o-", color=COL[name], lw=2, label=name)
    axs[0].axhline(0, color=P.TEXT2, lw=1)
    axs[0].set_xlabel("measurement delay [µs]")
    axs[0].set_ylabel("phase margin [deg]")
    axs[1].set_xlabel("measurement delay [µs]")
    axs[1].set_ylabel("standstill error, rms [nm]")
    axs[2].set_xlabel("sensor noise per sample [nm]")
    axs[2].set_ylabel("standstill error, rms [nm]")
    axs[0].legend(fontsize=8)
    fig.suptitle(
        "Delay costs margin; the Kalman filter models the delay, the PID does not", fontsize=10
    )
    fig.tight_layout()
    P.save(fig, IMG / "delay_noise.png")
    pid = dd[dd.controller == "PID + FF"].set_index("delay_samples")
    lq = dd[dd.controller == "LQG"].set_index("delay_samples")
    SUMMARY["delay"] = {
        "pid_pm": {int(k): float(v) for k, v in pid.phase_margin_deg.items()},
        "lqg_pm": {int(k): float(v) for k, v in lq.phase_margin_deg.items()},
        "pid_pm_per_sample": float((pid.phase_margin_deg[0] - pid.phase_margin_deg[4]) / 4),
        "expected_per_sample": float(360 * 147 * DT),
        "pid_rms": {int(k): float(v) for k, v in pid.rms_nm.items()},
        "lqg_rms": {int(k): float(v) for k, v in lq.rms_nm.items()},
        "noise": {
            n_: {
                float(a): float(b)
                for a, b in zip(
                    dn[dn.controller == n_].sensor_noise_nm,
                    dn[dn.controller == n_].rms_nm,
                    strict=True,
                )
            }
            for n_ in ("PID + FF", "LQG")
        },
    }


# ----------------------------------------- LQG: robustness against performance
def study_ltr() -> None:
    p = AX.model().sampled(DT)
    f = mg.frequencies(DT)
    rows = []
    for qp in (1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        c = LQG(AX, DT, sigma_meas=SIGMA, q_process=qp, delay=DELAY)
        m = mg.margins(f, mg.loop_gain(p, c, f, DELAY))
        pr = mg.predicted_rms(p, c, DELAY, FORCE.psd, SIGMA)
        rows.append(
            {
                "q_process": qp,
                "phase_margin_deg": m["phase_margin"],
                "gain_margin_db": m["gain_margin_db"],
                "sensitivity_peak_db": m["sensitivity_peak_db"],
                "crossover_hz": m["crossover"],
                "rms_nm": pr["total"] / NM,
                "rms_noise_nm": pr["noise"] / NM,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "lqg_recovery.csv", index=False)
    pid = PID.tuned(AX, BW, DT, delay=DELAY)
    mp = mg.margins(f, mg.loop_gain(p, pid, f, DELAY))
    pp = mg.predicted_rms(p, pid, DELAY, FORCE.psd, SIGMA)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(
        df.phase_margin_deg,
        df.rms_nm,
        "o-",
        color=COL["LQG"],
        lw=2,
        label="LQG, process noise 1e-8 … 10 N²",
    )
    for _, r in df.iloc[[0, 3, 5, 8]].iterrows():
        ax.annotate(
            f"{r.q_process:g}",
            (r.phase_margin_deg, r.rms_nm),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            color=P.TEXT2,
        )
    ax.plot(
        [mp["phase_margin"]],
        [pp["total"] / NM],
        "s",
        color=COL["PID + FF"],
        ms=9,
        label="PID, 150 Hz",
    )
    ax.set_xlabel("phase margin [deg]")
    ax.set_ylabel("standstill error, rms [nm]")
    ax.set_title("LQG: the assumed process noise trades error for margin", fontsize=10)
    ax.legend(fontsize=8)
    P.save(fig, IMG / "lqg_recovery.png")
    d = df.set_index("q_process")
    SUMMARY["ltr"] = {
        "pm": {float(k): float(v) for k, v in d.phase_margin_deg.items()},
        "rms": {float(k): float(v) for k, v in d.rms_nm.items()},
        "pid_pm": mp["phase_margin"],
        "pid_rms": pp["total"] / NM,
    }


# ------------------------------------------------------------- flexible mode
def study_mode() -> None:
    f = mg.frequencies(DT)
    n = 20000
    d, nz = noise(0, n)
    rows = []
    for fm in (250, 350, 500, 700, 900, 1200, 1600, 2200, 3000):
        true = Axis(MASS, modes=(Mode(float(fm), 0.01, -0.3),))
        p = true.model().sampled(DT)
        for label, notch in (("PID", None), ("PID + notch", Notch(float(fm), 0.05, 0.3))):
            mk = lambda: PID.tuned(AX, BW, DT, delay=DELAY, notch=notch)  # noqa: E731, B023
            m = mg.margins(f, mg.loop_gain(p, mk(), f, DELAY))
            r = simulate(p, mk(), hold(n), d, nz, delay=DELAY, u_max=1e4)
            stable = bool(np.max(np.abs(r.e)) < 1e-6)
            rows.append(
                {
                    "mode_hz": fm,
                    "controller": label,
                    "stable": stable,
                    "sensitivity_peak_db": m["sensitivity_peak_db"] if stable else float("nan"),
                    "rms_nm": float(np.std(r.e[4000:]) / NM) if stable else float("nan"),
                    "seed": 0,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "flexible_mode.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for i, label in enumerate(("PID", "PID + notch")):
        s_ = df[df.controller == label]
        axs[0].semilogx(s_.mode_hz, s_.sensitivity_peak_db, "o-", color=S[i], lw=2, label=label)
        axs[1].semilogx(s_.mode_hz, s_.rms_nm, "o-", color=S[i], lw=2, label=label)
        un = s_[~s_.stable]
        axs[0].plot(
            un.mode_hz,
            np.full(len(un), 2.0),
            "x",
            color="#222222",
            ms=10,
            mew=2,
            label="unstable in simulation" if i == 0 and len(un) else None,
        )
    axs[0].set_xlabel("frequency of the flexible mode [Hz]")
    axs[0].set_ylabel("sensitivity peak [dB]")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("frequency of the flexible mode [Hz]")
    axs[1].set_ylabel("standstill error, rms [nm] (stable cases)")
    axs[1].set_ylim(0, None)
    from matplotlib.ticker import ScalarFormatter

    for a in axs:
        a.set_xticks([250, 500, 900, 1600, 3000])
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_formatter(plt.NullFormatter())
    fig.suptitle("A non-collocated mode (α = −0.3, ζ = 1 %) under a 150 Hz loop", fontsize=10)
    P.save(fig, IMG / "flexible_mode.png")
    piv = df.pivot(index="mode_hz", columns="controller")
    SUMMARY["mode"] = {
        "stable_pid": {int(k): bool(v) for k, v in piv["stable"]["PID"].items()},
        "stable_notch": {int(k): bool(v) for k, v in piv["stable"]["PID + notch"].items()},
        "rms_pid": {int(k): float(v) for k, v in piv["rms_nm"]["PID"].items()},
        "rms_notch": {int(k): float(v) for k, v in piv["rms_nm"]["PID + notch"].items()},
        "ms_pid": {int(k): float(v) for k, v in piv["sensitivity_peak_db"]["PID"].items()},
        "ms_notch": {
            int(k): float(v) for k, v in piv["sensitivity_peak_db"]["PID + notch"].items()
        },
    }


# ------------------------------------------------ six axes: calibration errors
def study_crosstalk() -> None:
    rows = []
    quiet = {"disturbance_scale": 0.0, "sensor_noise": "0 nm"}
    for dz in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
        cfg = {
            "scan": {"fields": 2},
            "wafer": {**quiet, "mismatch": {"cog": ["0 mm", "0 mm", f"{dz} mm"]}},
            "mask": quiet,
        }
        R = run(cfg)
        pose, mo = R["result"]["pose"], R["result"]["motion"]
        g = pose.gate
        edge = ex.image_motion(pose, mo.exposure_time, x_field=13e-3, y_field=1e-3)
        v = mo.valid
        rows.append(
            {
                "parameter": "cog_z_error_mm",
                "value": dz,
                "rx_peak_move_nrad": np.max(np.abs(pose.wafer_error[:, 3])) / 1e-9,
                "ry_peak_move_nrad": np.max(np.abs(pose.wafer_error[:, 4])) / 1e-9,
                "rx_peak_gate_nrad": np.max(np.abs(pose.wafer_error[g, 3])) / 1e-9,
                "ry_peak_gate_nrad": np.max(np.abs(pose.wafer_error[g, 4])) / 1e-9,
                "y_peak_gate_nm": np.max(np.abs(pose.wafer_error[g, 1])) / NM,
                "ma_y_peak_nm": np.max(np.abs(mo.ma[v, 1])) / NM,
                "focus_edge_peak_nm": np.max(np.abs(edge.ma[v, 2])) / NM,
            }
        )
    for dm in (-5, -2, -1, 0, 1, 2, 5):
        cfg = {
            "scan": {"fields": 2},
            "wafer": {**quiet, "mismatch": {"mass": 1 + dm / 100}},
            "mask": quiet,
        }
        R = run(cfg)
        pose, mo = R["result"]["pose"], R["result"]["motion"]
        g, v = pose.gate, mo.valid
        edge = ex.image_motion(pose, mo.exposure_time, x_field=13e-3, y_field=1e-3)
        rows.append(
            {
                "parameter": "mass_error_pct",
                "value": dm,
                "rx_peak_move_nrad": np.max(np.abs(pose.wafer_error[:, 3])) / 1e-9,
                "ry_peak_move_nrad": np.max(np.abs(pose.wafer_error[:, 4])) / 1e-9,
                "rx_peak_gate_nrad": np.max(np.abs(pose.wafer_error[g, 3])) / 1e-9,
                "ry_peak_gate_nrad": np.max(np.abs(pose.wafer_error[g, 4])) / 1e-9,
                "y_peak_gate_nm": np.max(np.abs(pose.wafer_error[g, 1])) / NM,
                "ma_y_peak_nm": np.max(np.abs(mo.ma[v, 1])) / NM,
                "focus_edge_peak_nm": np.max(np.abs(edge.ma[v, 2])) / NM,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "crosstalk.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    c = df[df.parameter == "cog_z_error_mm"]
    axs[0].plot(
        c.value, c.rx_peak_move_nrad / 1e3, "o-", color=S[0], lw=2, label="Rx (from the scan in y)"
    )
    axs[0].plot(
        c.value, c.ry_peak_move_nrad / 1e3, "o-", color=S[1], lw=2, label="Ry (from the step in x)"
    )
    axs[0].set_xlabel("error in the height of the centre of gravity [mm]")
    axs[0].set_ylabel("peak tilt during the moves [µrad]")
    axs[0].legend(fontsize=8)
    axs[1].plot(c.value, c.focus_edge_peak_nm, "o-", color=S[2], lw=2)
    axs[1].set_xlabel("error in the height of the centre of gravity [mm]")
    axs[1].set_ylabel("focus MA at the slit corner while exposing [nm]")
    m = df[df.parameter == "mass_error_pct"]
    axs[2].plot(
        m.value, m.y_peak_gate_nm, "o-", color=S[1], lw=2, label="scan-axis error, peak in the gate"
    )
    axs[2].plot(m.value, m.ma_y_peak_nm, "o-", color=S[0], lw=2, label="image MA y, peak")
    axs[2].set_xlabel("mass error of the wafer stage [%]")
    axs[2].set_ylabel("[nm]")
    axs[2].legend(fontsize=8)
    fig.suptitle(
        "Calibration errors (no disturbance, no noise, 5 ms settle): what a wrong model costs",
        fontsize=10,
    )
    fig.tight_layout()
    P.save(fig, IMG / "crosstalk.png")
    c5, m1 = c[c.value == 5].iloc[0], m[m.value == 1].iloc[0]
    SUMMARY["crosstalk"] = {
        "cog5_rx_move_urad": float(c5.rx_peak_move_nrad / 1e3),
        "cog5_ry_move_urad": float(c5.ry_peak_move_nrad / 1e3),
        "cog5_rx_gate_nrad": float(c5.rx_peak_gate_nrad),
        "cog5_ry_gate_nrad": float(c5.ry_peak_gate_nrad),
        "cog5_focus_edge_nm": float(c5.focus_edge_peak_nm),
        "cog5_y_gate_nm": float(c5.y_peak_gate_nm),
        "cog0_rx_move_nrad": float(c[c.value == 0].rx_peak_move_nrad.iloc[0]),
        "mass1_y_gate_nm": float(m1.y_peak_gate_nm),
        "mass1_ma_y_nm": float(m1.ma_y_peak_nm),
        "mass5_y_gate_nm": float(m[m.value == 5].y_peak_gate_nm.iloc[0]),
        "mass0_y_gate_nm": float(m[m.value == 0].y_peak_gate_nm.iloc[0]),
    }


# ----------------------------------------------- exposure: MA, MSD and fading
def study_exposure() -> None:
    rows = []
    for seed in range(8):
        R = run({"seed": seed})
        m = R["metrics"]
        rows.append(
            {
                "seed": seed,
                **{
                    k: m[k]
                    for k in (
                        "wafer_rms_x_nm",
                        "wafer_rms_y_nm",
                        "wafer_rms_z_nm",
                        "mask_rms_y_nm",
                        "ma_x_3s_nm",
                        "ma_y_3s_nm",
                        "msd_x_max_nm",
                        "msd_y_max_nm",
                        "focus_ma_peak_nm",
                        "focus_msd_max_nm",
                        "fading_contrast_min",
                        "in_tolerance_fraction",
                    )
                },
            }
        )
        if seed == 0:
            R0 = R
    df = pd.DataFrame(rows)
    df.to_csv(RES / "exposure_seeds.csv", index=False)
    mo, pose = R0["result"]["motion"], R0["result"]["pose"]
    v = mo.valid
    # how much of the image error comes from each stage
    T = pose.transform
    ey_w, ey_m = pose.wafer_error[pose.gate, 1], pose.mask_error[pose.gate, 1] / T.mag_y
    # fading against pitch from the measured motion, exact and Gaussian estimate
    w = ex.slit_window(mo.exposure_time, pose.time[1] - pose.time[0])
    rows = []
    for pitch in (16, 22, 28, 32, 44, 64, 88):
        fe = ex.fading_exact(mo.dy, w, pitch * NM)[v]
        fg = ex.fading_gaussian(mo.msd[v, 1], pitch * NM)
        rows.append(
            {
                "pitch_nm": pitch,
                "fading_min": fe.min(),
                "fading_mean": fe.mean(),
                "gaussian_min": fg.min(),
                "gaussian_mean": fg.mean(),
                "max_abs_difference": float(np.max(np.abs(fe - fg))),
            }
        )
    fp = pd.DataFrame(rows)
    fp.to_csv(RES / "fading_pitch.csv", index=False)
    # the split of one error record into MA and MSD against the exposure time
    n = 120000
    p = AX.model().sampled(DT)
    d, nz = noise(0, n)
    e = simulate(p, PID.tuned(AX, BW, DT, delay=DELAY), hold(n), d, nz, delay=DELAY).e[5000:]
    rows = []
    for Tms in (1, 2, 3.3, 5, 8, 13.3, 20, 40, 80):
        for shape in ("tophat", "gaussian"):
            ww = ex.slit_window(Tms * 1e-3, DT, shape)
            ma, msd, ok = ex.moving_stats(e, ww)
            rows.append(
                {
                    "exposure_time_ms": Tms,
                    "scan_speed_mm_s": 2.0 / Tms * 1e3 / 1e3 * 1e3 / 1e3 * 1e3,
                    "slit": shape,
                    "ma_rms_nm": float(np.std(ma[ok]) / NM),
                    "msd_mean_nm": float(np.mean(msd[ok]) / NM),
                    "msd_rms_nm": float(np.sqrt(np.mean(msd[ok] ** 2)) / NM),
                    "error_rms_nm": float(np.std(e) / NM),
                }
            )
    sp = pd.DataFrame(rows)
    sp["scan_speed_mm_s"] = 2.0 / sp.exposure_time_ms * 1e3
    sp.to_csv(RES / "ma_msd_split.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    t_ = sp[sp.slit == "tophat"]
    axs[0].semilogx(
        t_.exposure_time_ms, t_.ma_rms_nm, "o-", color=S[0], lw=2, label="MA, rms (overlay)"
    )
    axs[0].semilogx(
        t_.exposure_time_ms, t_.msd_rms_nm, "o-", color=S[1], lw=2, label="MSD, rms (fading)"
    )
    axs[0].axhline(t_.error_rms_nm.iloc[0], color=P.TEXT2, lw=1, ls=":")
    axs[0].text(
        1.05, t_.error_rms_nm.iloc[0] * 1.02, "rms of the error itself", fontsize=8, color=P.TEXT2
    )
    axs[0].axvline(13.3, color=P.TEXT2, lw=1, ls=":")
    axs[0].set_xlabel("exposure time = slit height / scan speed [ms]")
    axs[0].set_ylabel("[nm]")
    axs[0].legend(fontsize=8)
    axs[1].plot(fp.pitch_nm, fp.fading_min, "o-", color=S[0], lw=2, label="worst point, exact sum")
    axs[1].plot(
        fp.pitch_nm,
        fp.gaussian_min,
        "s--",
        color=S[1],
        lw=1.5,
        label="worst point, Gaussian formula",
    )
    axs[1].set_xlabel("pitch [nm]")
    axs[1].set_ylabel("modulation kept after fading")
    axs[1].legend(fontsize=8)
    fig.suptitle(
        "One error record, split by the exposure window; and what the smear costs in contrast",
        fontsize=10,
    )
    P.save(fig, IMG / "exposure.png")
    ms = df.mean(numeric_only=True)
    SUMMARY["exposure"] = {
        "seeds": len(df),
        "mean": {k: float(ms[k]) for k in df.columns if k != "seed"},
        "sd": {k: float(df[k].std()) for k in df.columns if k != "seed"},
        "wafer_share_of_image_y": float(np.var(ey_w) / (np.var(ey_w) + np.var(ey_m))),
        "fading_min": {int(a): float(b) for a, b in zip(fp.pitch_nm, fp.fading_min, strict=True)},
        "fading_gaussian_min": {
            int(a): float(b) for a, b in zip(fp.pitch_nm, fp.gaussian_min, strict=True)
        },
        "ma_rms": {
            float(a): float(b) for a, b in zip(t_.exposure_time_ms, t_.ma_rms_nm, strict=True)
        },
        "msd_rms": {
            float(a): float(b) for a, b in zip(t_.exposure_time_ms, t_.msd_rms_nm, strict=True)
        },
        "error_rms_nm": float(t_.error_rms_nm.iloc[0]),
        "quadrature_check": float(
            np.max(np.abs(np.sqrt(t_.ma_rms_nm**2 + t_.msd_rms_nm**2) / t_.error_rms_nm - 1))
        ),
    }
    # across the slit
    rows = []
    for xf in (-13, -6.5, 0, 6.5, 13):
        for yf in (-1, 0, 1):
            mm = ex.image_motion(pose, mo.exposure_time, x_field=xf * 1e-3, y_field=yf * 1e-3)
            s_ = ex.summary(mm)
            rows.append(
                {
                    "x_field_mm": xf,
                    "y_field_mm": yf,
                    **{
                        k: s_[k] / NM
                        for k in (
                            "ma_x_3s",
                            "ma_y_3s",
                            "msd_x_max",
                            "msd_y_max",
                            "ma_z_peak",
                            "msd_z_max",
                        )
                    },
                }
            )
    sl = pd.DataFrame(rows)
    sl.to_csv(RES / "slit_positions.csv", index=False)
    c0 = sl[(sl.x_field_mm == 0) & (sl.y_field_mm == 0)].iloc[0]
    SUMMARY["exposure"]["slit"] = {
        "centre_ma_y_3s": float(c0.ma_y_3s),
        "worst_ma_y_3s": float(sl.ma_y_3s.max()),
        "centre_focus_peak": float(c0.ma_z_peak),
        "worst_focus_peak": float(sl.ma_z_peak.max()),
        "centre_ma_x_3s": float(c0.ma_x_3s),
        "worst_ma_x_3s": float(sl.ma_x_3s.max()),
    }


# ---------------------------------------------------------------- settle time
def study_settle() -> None:
    p = AX.model().sampled(DT)
    rows = []
    for err in (0.0, 0.5, 1.0, 2.0):
        for settle in (0, 1, 2, 3, 5, 8, 12, 20, 30):
            sc = tj.scan(**SCAN, settle=settle * 1e-3)
            for name, c in (
                (
                    "PID + FF",
                    PID.tuned(
                        AX,
                        BW,
                        DT,
                        delay=DELAY,
                        feedforward=Feedforward(AX, scale_mass=1 + err / 100),
                    ),
                ),
                (
                    "LQG",
                    LQG(
                        AX,
                        DT,
                        sigma_meas=SIGMA,
                        delay=DELAY,
                        feedforward=Feedforward(AX, scale_mass=1 + err / 100),
                    ),
                ),
            ):
                r = simulate(p, c, sc, delay=DELAY)
                g = np.flatnonzero(sc.gate)
                rows.append(
                    {
                        "feedforward_mass_error_pct": err,
                        "settle_ms": settle,
                        "controller": name,
                        "error_at_gate_open_nm": abs(r.e[g[0]]) / NM,
                        "peak_in_gate_nm": np.max(np.abs(r.e[g])) / NM,
                        "scan_duration_ms": sc.t[-1] * 1e3,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "settle.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, err in enumerate((0.5, 1.0, 2.0)):
        for name, ls in (("PID + FF", "-"), ("LQG", "--")):
            s_ = df[(df.feedforward_mass_error_pct == err) & (df.controller == name)]
            ax.semilogy(
                s_.settle_ms,
                s_.peak_in_gate_nm,
                "o" + ls,
                color=S[i],
                lw=2,
                ms=4,
                label=f"{name}, mass error {err:g} %",
            )
    ax.axhline(1, color=P.TEXT2, lw=1, ls=":")
    ax.set_xlabel("settle time between the end of the ramp and the gate [ms]")
    ax.set_ylabel("peak error in the gate [nm]")
    ax.set_title("Waiting out a feedforward error (no disturbance)", fontsize=10)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    P.save(fig, IMG / "settle.png")

    def need(name, err):
        s_ = df[
            (df.feedforward_mass_error_pct == err)
            & (df.controller == name)
            & (df.peak_in_gate_nm <= 1.0)
        ]
        return float(s_.settle_ms.min()) if len(s_) else float("nan")

    def at(name, err, settle):
        return float(
            df[
                (df.feedforward_mass_error_pct == err)
                & (df.controller == name)
                & (df.settle_ms == settle)
            ].peak_in_gate_nm.iloc[0]
        )

    SUMMARY["settle"] = {
        "settle_for_1nm": {
            n_: {e_: need(n_, e_) for e_ in (0.5, 1.0, 2.0)} for n_ in ("PID + FF", "LQG")
        },
        "peak_at_0ms_1pct": {n_: at(n_, 1.0, 0) for n_ in ("PID + FF", "LQG")},
        "peak_at_5ms_1pct": {n_: at(n_, 1.0, 5) for n_ in ("PID + FF", "LQG")},
        "peak_exact_model": at("PID + FF", 0.0, 0),
    }


# -------------------------------------------------------------------- runtime
def study_runtime() -> None:
    rows = []
    for label, cfg in (
        ("PID + FF, all axes", {}),
        (
            "LQG on the scan axis",
            {"wafer": {"scan_controller": "lqg"}, "mask": {"scan_controller": "lqg"}},
        ),
        ("LQG, all axes", {"wafer": {"controller": "lqg"}, "mask": {"controller": "lqg"}}),
        (
            "MPC on the scan axis",
            {"wafer": {"scan_controller": "mpc"}, "mask": {"scan_controller": "mpc"}},
        ),
        ("MPC, all axes", {"wafer": {"controller": "mpc"}, "mask": {"controller": "mpc"}}),
    ):
        best = np.inf
        for _ in range(2):
            B = build(cfg)
            R = run_sim(B)
            best = min(best, R["seconds"])
        k = R["state"].k
        rows.append(
            {
                "configuration": label,
                "samples": k,
                "seconds": best,
                "us_per_sample": best / k * 1e6,
                "real_time_factor": best / (k * DT),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "runtime.csv", index=False)
    SUMMARY["runtime"] = {
        r.configuration: {
            "us_per_sample": float(r.us_per_sample),
            "real_time_factor": float(r.real_time_factor),
        }
        for r in df.itertuples()
    }


# ------------------------------------------------------------ default figures
def study_figures() -> None:
    R = run({}, ROOT / "runs" / "default")
    st, pose, mo = R["result"]["state"], R["result"]["pose"], R["result"]["motion"]
    P.save(P.trajectory_plot(st.plan), IMG / "trajectory.png")
    P.save(P.tracking_plot(pose), IMG / "tracking.png")
    P.save(P.image_plot(mo, R["build"]["tolerances"]), IMG / "image_motion.png")
    P.save(P.loop_plot(st), IMG / "loop.png")
    P.save(P.view3d(st, pose, k=int(0.52 * pose.time.size)), IMG / "view3d.png")
    R["axes"].to_csv(RES / "default_axes.csv", index=False)
    R["margins"].to_csv(RES / "default_margins.csv", index=False)
    R["fields"].to_csv(RES / "default_fields.csv", index=False)
    SUMMARY["default"] = R["metrics"]
    import yaml

    Rm = run(yaml.safe_load((ROOT / "configs" / "mpc.yaml").read_text()))
    SUMMARY["mpc_config"] = Rm["metrics"]
    SUMMARY["mpc_config"]["mpc_active_samples_wafer"] = int(
        Rm["result"]["state"].wafer.ctrl[1].active
    )


def study_validation() -> None:
    rows = validation.run()
    pd.DataFrame(rows).to_csv(RES / "validation.csv", index=False)
    SUMMARY["validation"] = {"passed": int(sum(r["pass"] for r in rows)), "total": len(rows)}


STUDIES = {
    "step": study_step,
    "controllers": study_controllers,
    "mpc": study_mpc,
    "bandwidth": study_bandwidth,
    "delay": study_delay,
    "ltr": study_ltr,
    "mode": study_mode,
    "crosstalk": study_crosstalk,
    "exposure": study_exposure,
    "settle": study_settle,
    "runtime": study_runtime,
    "figures": study_figures,
    "validation": study_validation,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", choices=list(STUDIES))
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    path = RES / "summary.json"
    if path.exists():
        SUMMARY.update(json.loads(path.read_text()))
    for name in args.only or STUDIES:
        t = time.perf_counter()
        STUDIES[name]()
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
    path.write_text(json.dumps(SUMMARY, indent=1, default=float))


if __name__ == "__main__":
    main()
