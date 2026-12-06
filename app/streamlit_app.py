"""EUV Stage Simulator: interactive front end.

Run with ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from euv_stage import exposure as ex
from euv_stage import margins as mg
from euv_stage import plotting as pl
from euv_stage import trajectory as tj
from euv_stage import validation
from euv_stage.common.contracts import DOF
from euv_stage.control import LQG, MPC, PID
from euv_stage.disturbance import DEFAULT_FORCE, synthesize, white
from euv_stage.plant import Axis
from euv_stage.run import run
from euv_stage.simulate import metrics, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "images"
NM = 1e-9
LABELS = {"pid": "PID", "pid_ff": "PID + feedforward", "lqg": "LQG", "mpc": "MPC"}

st.set_page_config(page_title="EUV Stage Simulator", page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def summary() -> dict:
    p = RESULTS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fig_show(fig) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    pl.plt.close(fig)
    st.image(buf.getvalue())


# ---------------------------------------------------------------- model inputs
def sidebar() -> dict:
    sb = st.sidebar
    sb.header("Stage model")
    sb.caption("Illustrative inputs, not the parameters of any machine.")
    sb.subheader("Scan")
    p = {
        "fields": sb.slider("Fields", 1, 4, 3, 1, key="fields"),
        "speed": sb.slider("Scan speed [mm/s]", 50, 300, 150, 10, key="speed"),
        "acc": sb.slider("Acceleration limit [m/s²]", 10, 50, 30, 5, key="acc"),
        "jerk": sb.slider("Jerk limit [m/s³]", 500, 6000, 3000, 500, key="jerk"),
        "settle": sb.slider("Settle time before the gate [ms]", 0, 20, 5, 1, key="settle"),
        "slit": sb.slider("Slit height [mm]", 1.0, 4.0, 2.0, 0.5, key="slit"),
    }
    sb.subheader("Control")
    p |= {
        "controller": sb.selectbox(
            "Scan-axis controller", list(LABELS), 1, format_func=LABELS.get, key="controller"
        ),
        "bandwidth": sb.slider("Bandwidth [Hz]", 50, 300, 150, 10, key="bandwidth"),
        "delay": sb.slider("Measurement delay [samples of 100 µs]", 0, 4, 1, 1, key="delay"),
        "f_max": sb.slider("Actuator limit [N]", 150, 800, 500, 10, key="f_max"),
    }
    sb.subheader("Disturbance and metrology")
    p |= {
        "dist": sb.slider("Force disturbance [× reference]", 0.0, 2.0, 0.25, 0.05, key="dist"),
        "noise": sb.slider("Sensor noise [nm per sample]", 0.0, 1.0, 0.1, 0.05, key="noise"),
        "seed": int(sb.number_input("Seed", 0, 9999, 0, 1, key="seed")),
    }
    sb.subheader("Model error of the wafer stage")
    p |= {
        "mass_err": sb.slider("Mass error [%]", -5.0, 5.0, 0.0, 0.5, key="mass_err"),
        "cog_err": sb.slider("Centre-of-gravity height error [mm]", -10, 10, 0, 1, key="cog_err"),
    }
    sb.subheader("Exposure tolerances")
    p |= {
        "pitch": sb.slider("Pitch for the fading estimate [nm]", 16, 88, 44, 2, key="pitch"),
        "tol_ma": sb.slider("MA tolerance [nm]", 0.2, 5.0, 1.0, 0.1, key="tol_ma"),
        "tol_msd": sb.slider("MSD tolerance [nm]", 0.5, 10.0, 3.0, 0.5, key="tol_msd"),
    }
    return p


def config(p: dict) -> dict:
    stage = {
        "controller": "pid_ff",
        "scan_controller": None if p["controller"] == "pid_ff" else p["controller"],
        "delay": p["delay"],
        "disturbance_scale": p["dist"],
        "sensor_noise": f"{p['noise']} nm",
    }
    return {
        "scan": {
            "fields": p["fields"],
            "speed": p["speed"] / 1e3,
            "acceleration": float(p["acc"]),
            "jerk": float(p["jerk"]),
            "settle": f"{p['settle']} ms",
            "slit_height": f"{p['slit']} mm",
        },
        "wafer": {
            **stage,
            "bandwidth": float(p["bandwidth"]),
            "actuator_limit": float(p["f_max"]),
            "mismatch": {
                "mass": 1 + p["mass_err"] / 100,
                "cog": ["0 mm", "0 mm", f"{p['cog_err']} mm"],
            },
        },
        "mask": {**stage, "bandwidth": float(p["bandwidth"]) + 50.0},
        "tolerances": {
            "ma": f"{p['tol_ma']} nm",
            "msd": f"{p['tol_msd']} nm",
            "focus": "20 nm",
            "pitch": f"{p['pitch']} nm",
        },
        "seed": p["seed"],
    }


@st.cache_resource(show_spinner="Scanning…", max_entries=16)
def solve(cfg_json: str):
    return run(json.loads(cfg_json))


@st.cache_data(show_spinner="Comparing controllers…", max_entries=16)
def compare(speed, acc, jerk, settle, bandwidth, delay, f_max, dist, noise, seed, mass_err):
    """The four controllers on the scan axis alone: same plant, limit, scan and seed."""
    dt = 1e-4
    model = Axis(20.0)
    plant = Axis(20.0 * (1 + mass_err / 100)).model().sampled(dt)
    sc = tj.scan(0.035, speed / 1e3, float(acc), float(jerk), dt, settle * 1e-3)
    rng = np.random.default_rng(seed)
    d = synthesize(DEFAULT_FORCE.scaled(dist), sc.t.size, dt, rng)
    nz = white(noise * NM, sc.t.size, rng)
    u_max = 2.0 * f_max  # two actuators push along y
    kw = dict(bandwidth=float(bandwidth), sigma_meas=max(noise, 0.01) * NM, delay=delay)
    make = {
        "PID": lambda: PID.tuned(model, float(bandwidth), dt, feedforward=False, delay=delay),
        "PID + feedforward": lambda: PID.tuned(model, float(bandwidth), dt, delay=delay),
        "LQG": lambda: LQG(model, dt, **kw),
        "MPC": lambda: MPC(model, dt, horizon=40, u_max=u_max, **kw),
    }
    f = mg.frequencies(dt)
    pm = model.model().sampled(dt)
    rows, traces = [], {}
    for name, mk in make.items():
        r = simulate(plant, mk(), sc, d, nz, delay=delay, u_max=u_max)
        m = metrics(r)
        mar = mg.margins(f, mg.loop_gain(pm, mk(), f, delay))
        rows.append(
            {
                "controller": name,
                "rms in the gate [nm]": m["rms"] / NM,
                "peak in the gate [nm]": m["peak"] / NM,
                "effort rms [N]": m["u_rms"],
                "clipped samples": m["saturated"],
                "phase margin [deg]": mar["phase_margin"],
                "time per sample [µs]": m["seconds"] / sc.t.size * 1e6,
            }
        )
        traces[name] = r.e
    return pd.DataFrame(rows), sc.t, sc.gate, traces


p = sidebar()
try:
    R = solve(json.dumps(config(p), sort_keys=True))
except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
    st.error(f"This loop does not hold together (unstable or out of range): {err}")
    st.stop()
B, res = R["build"], R["result"]
state, pose, motion = res["state"], res["pose"], res["motion"]
m = R["metrics"]
marg = R["margins"]
plan = state.plan

st.title("EUV Stage Simulator")
st.caption(
    "Wafer and reticle stage of an EUV scanner as a control problem: jerk-limited "
    "step-and-scan references, six-degree-of-freedom rigid bodies with actuator and sensor "
    "geometry, PID with feedforward, LQG and model predictive control under identical "
    "limits, and the image motion (MA, MSD) the resist sees. Verified against closed "
    "forms and independent methods; not validated against a measured stage, and no "
    "nanometre figure here is a claim about any product."
)
if m["wafer_saturated_samples"] or m["mask_saturated_samples"]:
    st.warning(
        f"Actuators saturated on {m['wafer_saturated_samples']} (wafer) and "
        f"{m['mask_saturated_samples']} (reticle) samples: the reference asks for more "
        "force than the limit allows."
    )
sy = marg[(marg.stage == "wafer") & (marg.axis == "y")].iloc[0]
if not (sy.phase_margin_deg > 0 and sy.gain_margin_db > 0):
    st.warning("The scan-axis loop has no stability margin with these settings.")

tabs = st.tabs(
    [
        "Overview",
        "Trajectory",
        "Tracking",
        "Image motion",
        "Loop & margins",
        "Controllers",
        "3-D view",
        "Validation",
        "Studies",
        "Theory",
    ]
)

with tabs[0]:
    st.subheader("This run")
    c = st.columns(4)
    c[0].metric("Scan-axis error in the gate (rms)", f"{m['wafer_rms_y_nm']:.2f} nm")
    c[1].metric("Overlay part: MA y, |mean| + 3σ", f"{m['ma_y_3s_nm']:.2f} nm")
    c[2].metric("Fading part: MSD y, worst", f"{m['msd_y_max_nm']:.2f} nm")
    c[3].metric("Exposed points inside tolerance", f"{m['in_tolerance_fraction']:.1%}")
    sm = summary()
    st.subheader("From the committed studies")
    if sm:
        c = st.columns(4)
        cs = sm["controllers"]["rms_nm"]
        c[0].metric(
            "PID + FF → LQG, nominal scan",
            f"{cs['nominal']['PID + FF']:.2f} → {cs['nominal']['LQG']:.2f} nm",
        )
        c[1].metric(
            "Starved actuator: LQG → MPC",
            f"{cs['tight actuator']['LQG']:.0f} → {cs['tight actuator']['MPC']:.0f} nm",
        )
        c[2].metric(
            "MPC time per sample, constrained",
            f"{sm['controllers']['us_per_sample_tight']['MPC']:.0f} µs",
        )
        v = sm.get("validation", {})
        c[3].metric("Validation checks", f"{v.get('passed', '–')}/{v.get('total', '–')}")
    else:
        st.info("Run `make studies` to produce the committed results.")
    if (IMAGES / "controllers.png").exists():
        st.image(
            str(IMAGES / "controllers.png"),
            caption="Four controllers, four conditions, ten seeds each: error while exposing",
        )
    st.markdown(
        """
**Pipeline.** Field layout → jerk-limited meander for the wafer stage and the reticle
reference at −4× the scan coordinate → two rigid bodies in six degrees of freedom, each
with eight actuators, six sensors, seeded force disturbance, sensor noise and delay →
per-axis controllers after sensor, actuator and mass decoupling → synchronised poses →
image displacement `δ = −d_reticle / M − d_wafer` → moving average (overlay) and moving
standard deviation (fading) over the exposure window → `StagePose` and `ImageMotion`
with covariance and exposure flags for the exposure engine.
"""
    )

with tabs[1]:
    st.subheader("Jerk-limited step-and-scan reference")
    lw, lm = plan.wafer.limits(), plan.mask.limits()
    c = st.columns(4)
    c[0].metric("Sequence duration", f"{plan.t[-1] * 1e3:.0f} ms")
    c[1].metric("Exposure time of a point", f"{m['exposure_time_ms']:.1f} ms")
    c[2].metric("Reticle peak acceleration", f"{lm['a']:.0f} m/s²")
    c[3].metric("Share of time exposing", f"{plan.gate.mean():.0%}")
    fig_show(pl.trajectory_plot(plan))
    st.caption(
        f"Wafer stage peaks: {lw['v']:.3f} m/s, {lw['a']:.1f} m/s², {lw['j']:.0f} m/s³. The x "
        "step overlaps the turn-around of the scan. Limit violations in the reference: "
        f"{m['reference_limit_violations']}."
    )

with tabs[2]:
    st.subheader("Tracking error of both stages")
    c = st.columns(4)
    c[0].metric(
        "Wafer x / y / z (rms)",
        f"{m['wafer_rms_x_nm']:.2f} / {m['wafer_rms_y_nm']:.2f} / {m['wafer_rms_z_nm']:.2f} nm",
    )
    c[1].metric("Reticle y (rms)", f"{m['mask_rms_y_nm']:.2f} nm")
    c[2].metric("Peak force / limit (wafer)", f"{m['wafer_force_peak_fraction']:.0%}")
    c[3].metric("Reported pose σ (y)", f"{m['pose_sigma_y_nm']:.3f} nm")
    fig_show(pl.tracking_plot(pose))
    ax_tab = R["axes"].copy()
    ax_tab["rms"] = ax_tab["rms"] / NM
    ax_tab["peak"] = ax_tab["peak"] / NM
    ax_tab["mean"] = ax_tab["mean"] / NM
    st.caption("Per axis while the slit is open (nm for x, y, z; nrad for Rx, Ry, Rz).")
    st.dataframe(
        ax_tab[["stage", "axis", "controller", "rms", "peak", "mean", "effort_rms", "effort_peak"]],
        hide_index=True,
        key="axes_table",
    )
    out = pd.DataFrame({"time_s": pose.time, "gate": pose.gate.astype(int)})
    for i, a in enumerate(DOF):
        out[f"wafer_error_{a}"] = pose.wafer_error[:, i]
        out[f"reticle_error_{a}"] = pose.mask_error[:, i]
    st.download_button(
        "Download pose errors (CSV)", out.to_csv(index=False), "pose_errors.csv", key="dl_pose"
    )

with tabs[3]:
    st.subheader("What one point of the resist sees")
    c = st.columns(2)
    xf = c[0].slider("Position along the slit [mm]", -13.0, 13.0, 0.0, 6.5, key="x_field")
    shape = c[1].selectbox("Slit profile", ["tophat", "trapezoid", "gaussian"], key="slit_shape")
    mo = ex.image_motion(pose, state.exposure_time, shape, x_field=xf * 1e-3)
    s = ex.summary(mo)
    w = ex.slit_window(mo.exposure_time, plan.dt, shape)
    v = mo.valid
    tol = B["tolerances"]
    fade = ex.fading_exact(mo.dy, w, tol["pitch"])[v]
    c = st.columns(4)
    c[0].metric("MA x / y, |mean| + 3σ", f"{s['ma_x_3s'] / NM:.2f} / {s['ma_y_3s'] / NM:.2f} nm")
    c[1].metric("MSD x / y, worst", f"{s['msd_x_max'] / NM:.2f} / {s['msd_y_max'] / NM:.2f} nm")
    c[2].metric(
        "Focus: MA peak / MSD worst", f"{s['ma_z_peak'] / NM:.2f} / {s['msd_z_max'] / NM:.2f} nm"
    )
    c[3].metric(f"Modulation kept at {p['pitch']} nm pitch", f"{fade.min():.3f}")
    fig_show(pl.image_plot(mo, tol))
    st.caption(
        "MA displaces the printed pattern (overlay); MSD smears it (fading). The dotted "
        "lines are the MA tolerance of this experiment. Away from the slit centre the "
        "rotation errors of both stages add to the in-plane error and their tilts to focus."
    )
    ft = R["fields"].copy()
    for col in ft.columns:
        if col.startswith(("ma_", "msd_")):
            ft[col] = ft[col] / NM
    st.dataframe(ft, hide_index=True, key="field_table")

with tabs[4]:
    st.subheader("Loop gain and stability margins")
    c = st.columns(4)
    c[0].metric("Crossover (scan axis)", f"{sy.crossover_hz:.0f} Hz")
    c[1].metric("Phase margin", f"{sy.phase_margin_deg:.1f}°")
    c[2].metric("Gain margin", f"{sy.gain_margin_db:.1f} dB")
    c[3].metric("Sensitivity peak", f"{sy.sensitivity_peak_db:.1f} dB")
    fig_show(pl.loop_plot(state))
    st.dataframe(marg, hide_index=True, key="margin_table")
    st.caption("Margins of each logical axis on the model the controller was designed with.")

with tabs[5]:
    st.subheader("PID, feedforward, LQG and MPC on the same scan")
    st.caption(
        "One axis, the sidebar's scan, limit, disturbance, noise, delay, seed and mass error. "
        "The model each controller is designed on is the nominal 20 kg mass."
    )
    if st.button("Compare controllers", key="run_compare"):
        st.session_state["cmp"] = compare(
            p["speed"],
            p["acc"],
            p["jerk"],
            p["settle"],
            p["bandwidth"],
            p["delay"],
            p["f_max"],
            p["dist"],
            p["noise"],
            p["seed"],
            p["mass_err"],
        )
    if "cmp" in st.session_state:
        tab, t, gate, traces = st.session_state["cmp"]
        best = tab.loc[tab["rms in the gate [nm]"].idxmin()]
        c = st.columns(4)
        c[0].metric("Lowest error", str(best.controller))
        c[1].metric("Its rms in the gate", f"{best['rms in the gate [nm]']:.2f} nm")
        ff = tab[tab.controller == "PID + feedforward"].iloc[0]
        mp = tab[tab.controller == "MPC"].iloc[0]
        c[2].metric(
            "MPC error / PID + FF error",
            f"{mp['rms in the gate [nm]'] / ff['rms in the gate [nm]']:.2f}",
        )
        c[3].metric(
            "MPC time / PID + FF time",
            f"{mp['time per sample [µs]'] / ff['time per sample [µs]']:.0f}×",
        )
        st.dataframe(tab, hide_index=True, key="cmp_table")
        fig, ax = pl.plt.subplots(figsize=(9, 3.6))
        pl.shade_gate(ax, t * 1e3, gate)
        for i, name in enumerate(("PID + feedforward", "LQG", "MPC")):
            ax.plot(t * 1e3, traces[name] / NM, color=pl.SERIES[i], lw=1.2, label=name)
        lim = 4 * max(float(tab["peak in the gate [nm]"].iloc[1:].min()), 0.5)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("time [ms]")
        ax.set_ylabel("tracking error [nm]")
        ax.legend(ncol=3, fontsize=8)
        fig_show(fig)
    else:
        st.info("Press the button to run the four controllers.")

with tabs[6]:
    st.subheader("The machine at one instant")
    pct = st.slider("Time [% of the sequence]", 0, 100, 52, 1, key="view_time")
    k = int(round(pct / 100 * (pose.time.size - 1)))
    c = st.columns(4)
    c[0].metric("Time", f"{pose.time[k] * 1e3:.1f} ms")
    c[1].metric("State", f"exposing field {plan.field[k] + 1}" if plan.gate[k] else "moving")
    c[2].metric(
        "Wafer stage x, y", f"{pose.wafer[k, 0] * 1e3:.2f}, {pose.wafer[k, 1] * 1e3:.2f} mm"
    )
    c[3].metric("Reticle stage y", f"{pose.mask[k, 1] * 1e3:.2f} mm")
    fig_show(pl.view3d(state, pose, k=k))
    st.caption(
        "The slit is fixed; the wafer stage carries the fields under it and the reticle "
        "stage moves the opposite way, four times as far. Height and tilt errors of both "
        "plates are drawn three million times too large."
    )

with tabs[7]:
    st.subheader("Validation")
    path = RESULTS / "validation.csv"
    if st.button("Run the trajectory and exposure checks now", key="run_val"):
        rows = validation.run(["trajectory", "exposure"])
        st.session_state["val"] = pd.DataFrame(rows)
    df = st.session_state.get("val")
    if df is None and path.exists():
        df = pd.read_csv(path)
    if df is not None:
        ok = int(df["pass"].sum())
        c = st.columns(4)
        c[0].metric("Checks passed", f"{ok}/{len(df)}")
        c[1].metric("Failed", f"{len(df) - ok}")
        st.dataframe(
            df[["check", "value", "kind", "limit", "pass"]], hide_index=True, key="val_table"
        )
    else:
        st.info("Run `make studies` or press the button.")
    st.caption(
        "Verified: against closed forms and independent methods. Not validated: there is no "
        "measured stage behind these numbers."
    )

with tabs[8]:
    st.subheader("Studies (from `make studies`)")
    figs = [
        ("step_response.png", "Mass–spring–damper against the analytic second-order response"),
        ("controllers.png", "Controller comparison: four conditions, ten seeds"),
        ("controllers_traces.png", "The same comparison as error traces of one scan"),
        ("mpc_horizon.png", "What the prediction horizon buys under a starved actuator, and costs"),
        ("bandwidth.png", "Disturbance rejection and margins against bandwidth"),
        ("delay_noise.png", "Measurement delay and sensor noise"),
        ("lqg_recovery.png", "LQG: error against phase margin (loop transfer recovery)"),
        ("flexible_mode.png", "A non-collocated flexible mode, with and without a notch"),
        ("crosstalk.png", "Calibration errors: centre of gravity and mass"),
        ("exposure.png", "MA and MSD against exposure time; fading against pitch"),
        ("settle.png", "Settle time needed to wait out a feedforward error"),
    ]
    for f_, cap in figs:
        if (IMAGES / f_).exists():
            st.image(str(IMAGES / f_), caption=cap)
    csvs = sorted(RESULTS.glob("*.csv"))
    if csvs:
        pick = st.selectbox("Result table", [c.name for c in csvs], key="csv_pick")
        tbl = pd.read_csv(RESULTS / pick)
        st.dataframe(tbl, hide_index=True, key="csv_table")
        st.download_button(f"Download {pick}", tbl.to_csv(index=False), pick, key="dl_csv")

with tabs[9]:
    st.markdown((ROOT / "app" / "theory.md").read_text())
