"""Configuration -> one step-and-scan run of both stages.

Configuration (YAML; numbers are SI, strings carry units)::

    scan:       {fields: 3, field_length: 33 mm, field_width: 26 mm, slit_height: 2 mm,
                 slit_shape: tophat, speed: 0.15, acceleration: 30, jerk: 3000,
                 settle: 5 ms, sample_time: 100 us, step_acceleration: null,
                 step_jerk: null}
    optics:     {mag_x: 4, mag_y: 4, sign_x: -1, sign_y: -1}
    wafer:      {mass: 20, inertia: [0.25, 0.25, 0.45], cog: [0 mm, 0 mm, -30 mm],
                 controller: pid_ff, scan_controller: null, bandwidth: 150,
                 actuator_limit: 500, sensor_noise: 0.1 nm, resolution: 0 nm, delay: 1,
                 disturbance_scale: 0.25, torque_arm: 100 mm, horizon: 20,
                 q_force: 1.0e-6, q_process: 1.0e-2, feedforward_mass: 1.0,
                 mismatch: {mass: 1.0, cog: [0 mm, 0 mm, 0 mm]}}
    mask:       {...same keys...}
    tolerances: {ma: 1 nm, msd: 3 nm, focus: 20 nm, pitch: 44 nm}
    seed: 0

``controller`` is one of ``pid``, ``pid_ff``, ``lqg``, ``mpc`` and applies to all six
axes; ``scan_controller`` overrides it on the scan axis (y). ``mismatch`` makes the
true body differ from the one the controller knows. Tolerances are parameters of the
experiment, not properties of any machine.

Outputs in ``out``: ``manifest.json`` (with the seed), ``pose.h5`` (time, reference
and true pose of both stages, covariance, gate, field index), ``image.h5`` (image
motion, MA, MSD, exposure flags), ``axes.csv``, ``fields.csv``, ``margins.csv``,
``summary.csv`` and figures.
"""

from __future__ import annotations

import copy
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import exposure as ex
from . import margins as mg
from .common.contracts import DOF, ImageTransform
from .common.provenance import Run, save_h5
from .common.units import to_si
from .disturbance import DEFAULT_FORCE
from .engine import StageEngine
from .plant import RigidBody6
from .stage import StageSpec, axis_limits

_STAGE = {
    "mass": 20.0,
    "inertia": [0.25, 0.25, 0.45],
    "cog": ["0 mm", "0 mm", "-30 mm"],
    "controller": "pid_ff",
    "scan_controller": None,
    "bandwidth": 150.0,
    "actuator_limit": 500.0,
    "sensor_noise": "0.1 nm",
    "resolution": "0 nm",
    "delay": 1,
    "disturbance_scale": 0.25,
    "torque_arm": "100 mm",
    "horizon": 20,
    "q_force": 1.0e-6,
    "q_process": 1.0e-2,
    "feedforward_mass": 1.0,
    "mismatch": {"mass": 1.0, "cog": ["0 mm", "0 mm", "0 mm"]},
}

DEFAULT = {
    "scan": {
        "fields": 3,
        "field_length": "33 mm",
        "field_width": "26 mm",
        "slit_height": "2 mm",
        "slit_shape": "tophat",
        "speed": 0.15,
        "acceleration": 30.0,
        "jerk": 3000.0,
        "settle": "5 ms",
        "step_acceleration": None,
        "step_jerk": None,
        "sample_time": "100 us",
    },
    "optics": {"mag_x": 4.0, "mag_y": 4.0, "sign_x": -1, "sign_y": -1},
    "wafer": copy.deepcopy(_STAGE),
    "mask": {
        **copy.deepcopy(_STAGE),
        "mass": 12.0,
        "inertia": [0.12, 0.12, 0.22],
        "cog": ["0 mm", "0 mm", "-20 mm"],
        "bandwidth": 200.0,
        "actuator_limit": 800.0,
    },
    "tolerances": {"ma": "1 nm", "msd": "3 nm", "focus": "20 nm", "pitch": "44 nm"},
    "seed": 0,
}


def merged(cfg: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            for k2, v2 in v.items():
                if isinstance(v2, dict) and isinstance(out[k].get(k2), dict):
                    out[k][k2].update(v2)
                else:
                    out[k][k2] = v2
        else:
            out[k] = v
    return out


def _len(v) -> float:
    return float(to_si(v, "length"))


def _time(v) -> float:
    return float(to_si(v, "time"))


def stage_spec(c: dict) -> StageSpec:
    cog = tuple(_len(x) for x in c["cog"])
    nominal = RigidBody6(
        mass=float(c["mass"]), inertia=tuple(float(x) for x in c["inertia"]), cog=cog
    )
    mm = c.get("mismatch") or {}
    dc = [_len(x) for x in mm.get("cog", [0, 0, 0])]
    body = dataclasses.replace(
        nominal,
        mass=nominal.mass * float(mm.get("mass", 1.0)),
        cog=tuple(a + b for a, b in zip(cog, dc, strict=True)),
    )
    ctl = [c["controller"]] * 6
    if c.get("scan_controller"):
        ctl[1] = c["scan_controller"]
    return StageSpec(
        body=body,
        nominal=nominal,
        controller=tuple(ctl),
        bandwidth=float(c["bandwidth"]),
        f_max=float(c["actuator_limit"]),
        force_spectrum=DEFAULT_FORCE.scaled(float(c["disturbance_scale"])),
        torque_arm=_len(c["torque_arm"]),
        sensor_noise=_len(c["sensor_noise"]),
        resolution=_len(c["resolution"]),
        delay=int(c["delay"]),
        horizon=int(c["horizon"]),
        q_force=float(c["q_force"]),
        q_process=float(c["q_process"]),
        ff_mass_scale=float(c["feedforward_mass"]),
    )


def build(cfg: dict | None = None) -> dict:
    c = merged(cfg)
    s, o = c["scan"], c["optics"]
    T = ImageTransform(float(o["mag_x"]), float(o["mag_y"]), float(o["sign_x"]), float(o["sign_y"]))
    plan = {
        "fields": int(s["fields"]),
        "field_length": _len(s["field_length"]),
        "field_width": _len(s["field_width"]),
        "v_scan": float(s["speed"]),
        "a_max": float(s["acceleration"]),
        "j_max": float(s["jerk"]),
        "dt": _time(s["sample_time"]),
        "settle": _time(s["settle"]),
        "step_a": float(s["step_acceleration"]) if s.get("step_acceleration") else None,
        "step_j": float(s["step_jerk"]) if s.get("step_jerk") else None,
    }
    tol = {k: _len(v) for k, v in c["tolerances"].items()}
    engine_cfg = {
        "plan": plan,
        "wafer": stage_spec(c["wafer"]),
        "mask": stage_spec(c["mask"]),
        "seed": int(c["seed"]),
        "slit_height": _len(s["slit_height"]),
        "slit_shape": s["slit_shape"],
        "transform": T,
    }
    return {"cfg": c, "engine_cfg": engine_cfg, "tolerances": tol, "transform": T}


def axis_table(pose, state) -> pd.DataFrame:
    g = pose.gate
    rows = []
    for name, err, st in (
        ("wafer", pose.wafer_error, state.wafer),
        ("mask", pose.mask_error, state.mask),
    ):
        for i, ax in enumerate(DOF):
            e = err[g, i]
            rows.append(
                {
                    "stage": name,
                    "axis": ax,
                    "unit": "m" if i < 3 else "rad",
                    "controller": st.spec.controller[i],
                    "rms": float(np.sqrt(np.mean(e**2))),
                    "peak": float(np.max(np.abs(e))),
                    "mean": float(np.mean(e)),
                    "effort_rms": float(np.sqrt(np.mean(st.cmd[: state.k, i] ** 2))),
                    "effort_peak": float(np.max(np.abs(st.cmd[: state.k, i]))),
                }
            )
    return pd.DataFrame(rows)


def field_table(motion, plan, pitch: float) -> pd.DataFrame:
    rows = []
    w = ex.slit_window(motion.exposure_time, plan.dt)
    fade = ex.fading_exact(motion.dy, w, pitch)
    for f in range(int(plan.field.max()) + 1):
        m = (plan.field[: motion.time.size] == f) & motion.valid
        if not m.any():
            continue
        r = {"field": f}
        for i, a in enumerate("xyz"):
            r[f"ma_{a}_mean"] = float(motion.ma[m, i].mean())
            r[f"ma_{a}_peak"] = float(np.abs(motion.ma[m, i]).max())
            r[f"msd_{a}_mean"] = float(motion.msd[m, i].mean())
            r[f"msd_{a}_max"] = float(motion.msd[m, i].max())
        r["fading_min"] = float(fade[m].min())
        rows.append(r)
    return pd.DataFrame(rows)


def margin_table(state) -> pd.DataFrame:
    """Loop margins of every logical axis (nominal decoupled model)."""
    rows = []
    for name, st in (("wafer", state.wafer), ("mask", state.mask)):
        f = mg.frequencies(st.dt)
        for i, ax in enumerate(DOF):
            p = st.axes[i].model().sampled(st.dt)
            m = mg.margins(f, mg.loop_gain(p, st.ctrl[i], f, st.spec.delay))
            rows.append(
                {
                    "stage": name,
                    "axis": ax,
                    "controller": st.spec.controller[i],
                    "crossover_hz": m["crossover"],
                    "gain_margin_db": m["gain_margin_db"],
                    "phase_margin_deg": m["phase_margin"],
                    "modulus_margin": m["modulus_margin"],
                    "sensitivity_peak_db": m["sensitivity_peak_db"],
                }
            )
    return pd.DataFrame(rows)


def simulate(B: dict) -> dict:
    eng = StageEngine()
    state = eng.initialize(B["engine_cfg"])
    t0 = time.perf_counter()
    eng.run(state)
    seconds = time.perf_counter() - t0
    pose = eng.observe(state)
    motion = eng.image(state)
    tol = B["tolerances"]
    ok = ex.flags(motion, tol["ma"], tol["msd"], tol["focus"])
    return {
        "engine": eng,
        "state": state,
        "pose": pose,
        "motion": motion,
        "flag": ok,
        "seconds": seconds,
    }


def metrics_of(B: dict, R: dict) -> dict:
    state, pose, motion = R["state"], R["pose"], R["motion"]
    plan, tol = state.plan, B["tolerances"]
    g = pose.gate
    ew, em = pose.wafer_error[g], pose.mask_error[g]
    s = ex.summary(motion)
    w = ex.slit_window(motion.exposure_time, plan.dt)
    v = motion.valid
    fade = ex.fading_exact(motion.dy, w, tol["pitch"])[v]
    lw, lm = plan.wafer.limits(), plan.mask.limits()
    sc = B["cfg"]["scan"]
    out = {
        "samples": int(state.k),
        "duration_s": float(plan.t[-1]),
        "exposure_time_ms": motion.exposure_time * 1e3,
        "wafer_peak_acceleration": lw["a"],
        "mask_peak_acceleration": lm["a"],
        "reference_limit_violations": int(
            np.sum(np.abs(plan.wafer.a) > float(sc["acceleration"]) * (1 + 1e-9))
            + np.sum(np.abs(plan.wafer.j) > float(sc["jerk"]) * (1 + 1e-9))
        ),
        "wafer_rms_x_nm": float(np.sqrt(np.mean(ew[:, 0] ** 2)) * 1e9),
        "wafer_rms_y_nm": float(np.sqrt(np.mean(ew[:, 1] ** 2)) * 1e9),
        "wafer_rms_z_nm": float(np.sqrt(np.mean(ew[:, 2] ** 2)) * 1e9),
        "mask_rms_y_nm": float(np.sqrt(np.mean(em[:, 1] ** 2)) * 1e9),
        "ma_x_3s_nm": s["ma_x_3s"] * 1e9,
        "ma_y_3s_nm": s["ma_y_3s"] * 1e9,
        "msd_x_max_nm": s["msd_x_max"] * 1e9,
        "msd_y_max_nm": s["msd_y_max"] * 1e9,
        "focus_ma_peak_nm": s["ma_z_peak"] * 1e9,
        "focus_msd_max_nm": s["msd_z_max"] * 1e9,
        "fading_contrast_min": float(fade.min()),
        "in_tolerance_fraction": float(R["flag"][v].mean()),
        "wafer_saturated_samples": int(state.wafer.saturated),
        "mask_saturated_samples": int(state.mask.saturated),
        "wafer_force_peak_fraction": float(
            np.abs(state.wafer.force).max() / state.wafer.spec.f_max
        ),
        "mask_force_peak_fraction": float(np.abs(state.mask.force).max() / state.mask.spec.f_max),
        "pose_sigma_y_nm": float(np.sqrt(pose.covariance[g, 1].mean()) * 1e9),
        "microseconds_per_sample": R["seconds"] / state.k * 1e6,
    }
    return out


def run(cfg: dict | None = None, out: Path | str | None = None, plots: bool = True) -> dict:
    B = build(cfg)
    outp = Path(out) if out else None
    with Run(outp, "euv_stage", B["cfg"], seed=int(B["cfg"]["seed"]), source=__file__) as rn:
        R = simulate(B)
        state, pose, motion = R["state"], R["pose"], R["motion"]
        rn.metrics = metrics_of(B, R)
        axes = axis_table(pose, state)
        fields = field_table(motion, state.plan, B["tolerances"]["pitch"])
        marg = margin_table(state)
        sy = marg[(marg.stage == "wafer") & (marg.axis == "y")].iloc[0]
        rn.metrics.update(
            {
                "scan_phase_margin_deg": float(sy.phase_margin_deg),
                "scan_gain_margin_db": float(sy.gain_margin_db),
                "scan_sensitivity_peak_db": float(sy.sensitivity_peak_db),
                "axis_force_limit_y": float(
                    axis_limits(state.wafer.spec.nominal, state.wafer.spec.f_max)[1]
                ),
            }
        )
        if outp:
            axes.to_csv(outp / "axes.csv", index=False)
            fields.to_csv(outp / "fields.csv", index=False)
            marg.to_csv(outp / "margins.csv", index=False)
            pd.DataFrame([rn.metrics]).to_csv(outp / "summary.csv", index=False)
            T = pose.transform
            save_h5(
                outp / "pose.h5",
                {
                    "time": (pose.time, "s", "t"),
                    "wafer_ref": (pose.wafer_ref, "m, rad", "t,dof"),
                    "wafer": (pose.wafer, "m, rad", "t,dof"),
                    "mask_ref": (pose.mask_ref, "m, rad", "t,dof"),
                    "mask": (pose.mask, "m, rad", "t,dof"),
                    "covariance": (pose.covariance, "m^2, rad^2", "t,dof"),
                    "gate": (pose.gate.astype(np.uint8), "1", "t"),
                    "field": (state.plan.field, "1", "t"),
                },
                {
                    "frame": "wafer",
                    "dof": ",".join(DOF),
                    "seed": state.seed,
                    "mag_x": T.mag_x,
                    "mag_y": T.mag_y,
                    "sign_x": T.sign_x,
                    "sign_y": T.sign_y,
                    "fidelity": pose.meta.fidelity,
                    "flags": ",".join(pose.meta.flags),
                },
            )
            save_h5(
                outp / "image.h5",
                {
                    "time": (motion.time, "s", "t"),
                    "displacement": (
                        np.stack([motion.dx, motion.dy, motion.dz], 1),
                        "m",
                        "t,(x,y,focus)",
                    ),
                    "ma": (motion.ma, "m", "t,(x,y,focus)"),
                    "msd": (motion.msd, "m", "t,(x,y,focus)"),
                    "valid": (motion.valid.astype(np.uint8), "1", "t"),
                    "in_tolerance": (R["flag"].astype(np.uint8), "1", "t"),
                },
                {
                    "exposure_time_s": motion.exposure_time,
                    **{f"tolerance_{k}_m": v for k, v in B["tolerances"].items()},
                },
            )
            rn.files += [
                "axes.csv",
                "fields.csv",
                "margins.csv",
                "summary.csv",
                "pose.h5",
                "image.h5",
            ]
            if plots:
                from . import plotting as P

                figs = {
                    "trajectory.png": P.trajectory_plot(state.plan),
                    "tracking.png": P.tracking_plot(pose),
                    "image.png": P.image_plot(motion, B["tolerances"]),
                    "loop.png": P.loop_plot(state),
                    "view3d.png": P.view3d(state, pose),
                }
                for name, fig in figs.items():
                    P.save(fig, outp / name)
                    rn.files.append(name)
    return {
        "metrics": rn.metrics,
        "elapsed_s": rn.elapsed,
        "build": B,
        "result": R,
        "axes": axes,
        "fields": fields,
        "margins": marg,
    }
