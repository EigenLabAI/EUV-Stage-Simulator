"""Figures for the stage engine.

Colour use: a fixed colour per series within a figure (x, y, z keep theirs
everywhere), a neutral band for the exposure gate, text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import margins as mg  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
AXIS_COLOUR = {"x": SERIES[0], "y": SERIES[1], "z": SERIES[2]}
TEXT2 = "#666666"
GATE = "#efefef"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "font.size": 10,
        "legend.frameon": False,
    }
)
NM = 1e-9


def save(fig, path: Path | str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def shade_gate(ax, t, gate, label: bool = False) -> None:
    """Grey bands where the slit is open."""
    g = np.asarray(gate, bool).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], g, [0]])))
    for i, (a, b) in enumerate(zip(edges[::2], edges[1::2], strict=True)):
        ax.axvspan(
            t[a],
            t[min(b, t.size - 1)],
            color=GATE,
            lw=0,
            zorder=0,
            label="exposing" if (label and i == 0) else None,
        )


def trajectory_plot(plan):
    t = plan.t * 1e3
    w = plan.wafer
    fig, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    rows = (
        ("r", 1e3, "position [mm]"),
        ("v", 1, "velocity [m/s]"),
        ("a", 1, "acceleration [m/s²]"),
        ("j", 1, "jerk [m/s³]"),
    )
    for ax, (k, s, lab) in zip(axs, rows, strict=True):
        shade_gate(ax, t, plan.gate, label=k == "r")
        ax.plot(t, getattr(w, k)[:, 1] * s, color=AXIS_COLOUR["y"], lw=2, label="wafer y (scan)")
        ax.plot(t, getattr(w, k)[:, 0] * s, color=AXIS_COLOUR["x"], lw=2, label="wafer x (step)")
        ax.set_ylabel(lab)
    axs[0].plot(t, plan.mask.r[:, 1] * 1e3, color=SERIES[6], lw=1.5, ls="--", label="reticle y")
    axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    axs[-1].set_xlabel("time [ms]")
    fig.suptitle("Step-and-scan reference, jerk-limited", y=1.0)
    return fig


def tracking_plot(pose):
    t = pose.time * 1e3
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, err, title in (
        (axs[0], pose.wafer_error, "Wafer stage"),
        (axs[1], pose.mask_error, "Reticle stage"),
    ):
        shade_gate(ax, t, pose.gate)
        for i, a in enumerate("xyz"):
            ax.plot(t, err[:, i] / NM, color=AXIS_COLOUR[a], lw=1, label=a)
        lim = 4 * max(np.abs(err[pose.gate, :3]).max() / NM, 0.1)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("tracking error [nm]")
        ax.set_title(title, loc="left", fontsize=10)
    axs[0].legend(ncol=3, loc="upper right")
    axs[1].set_xlabel("time [ms]  (grey: slit open; the axis is clipped during the moves)")
    return fig


def image_plot(motion, tol: dict | None = None):
    t = motion.time * 1e3
    fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    names = ("image x − wafer x", "image y − wafer y (scan)", "focus")
    v = motion.valid
    for i, (ax, a) in enumerate(zip(axs, "xyz", strict=True)):
        shade_gate(ax, t, v)
        raw = (motion.dx, motion.dy, motion.dz)[i]
        ma = np.where(v, motion.ma[:, i], np.nan)
        sd = np.where(v, motion.msd[:, i], np.nan)
        ax.plot(t, np.where(v, raw, np.nan) / NM, color="#c8c8c8", lw=0.6, label="instantaneous")
        ax.fill_between(
            t,
            (ma - sd) / NM,
            (ma + sd) / NM,
            color=AXIS_COLOUR[a],
            alpha=0.25,
            lw=0,
            label="MA ± MSD",
        )
        ax.plot(t, ma / NM, color=AXIS_COLOUR[a], lw=2, label="moving average (MA)")
        if tol and i < 2:
            for s in (-1, 1):
                ax.axhline(s * tol["ma"] / NM, color=TEXT2, lw=0.8, ls=":")
        ax.set_ylabel(f"{names[i]} [nm]")
        ax.legend(ncol=3, loc="upper right", fontsize=8)
    axs[-1].set_xlabel("time [ms]  (grey: exposure window fully inside the gate)")
    fig.suptitle("Image motion seen by the resist during its exposure", y=0.95)
    return fig


def loop_plot(state, axis: int = 1):
    """Open loop and sensitivity of one logical axis of both stages."""
    fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for st, name, col in ((state.wafer, "wafer", SERIES[0]), (state.mask, "reticle", SERIES[1])):
        f = mg.frequencies(st.dt)
        p = st.axes[axis].model().sampled(st.dt)
        cl = mg.closed_loop(p, st.ctrl[axis], f, st.spec.delay)
        lab = f"{name} ({st.spec.controller[axis]})"
        axs[0].loglog(f, np.abs(cl["L"]), color=col, lw=2, label=lab)
        axs[1].semilogx(f, np.degrees(np.unwrap(np.angle(cl["L"]))), color=col, lw=2)
        axs[2].loglog(f, np.abs(cl["S"]), color=col, lw=2)
    axs[0].axhline(1, color=TEXT2, lw=0.8)
    axs[1].axhline(-180, color=TEXT2, lw=0.8)
    axs[2].axhline(1, color=TEXT2, lw=0.8)
    axs[0].set_ylabel("|L|")
    axs[1].set_ylabel("phase of L [deg]")
    axs[1].set_ylim(-540, 0)
    axs[2].set_ylabel("|S| = |1/(1+L)|")
    axs[2].set_xlabel("frequency [Hz]")
    axs[0].legend()
    fig.suptitle("Scan-axis loop gain and sensitivity", y=0.93)
    return fig


def _plate(ax, centre, half, err, gain, colour, alpha=0.3):
    """A square plate at ``centre`` [mm] of half-width ``half`` [mm]; its height and
    tilt errors ``err`` (SI pose error) are drawn ``gain`` times too large."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    cx, cy, cz = centre
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    dz = err[2] + err[3] * c[:, 1] * 1e-3 - err[4] * c[:, 0] * 1e-3  # [m]
    verts = [list(zip(cx + c[:, 0], cy + c[:, 1], cz + gain * dz * 1e3, strict=True))]
    ax.add_collection3d(Poly3DCollection(verts, facecolor=colour, edgecolor=colour, alpha=alpha))


def view3d(state, pose, k: int | None = None, gain: float = 3e6, fig=None):
    """State-driven view at sample ``k`` in the frame of the machine: the slit is
    fixed, the wafer stage carries the fields underneath it, and the reticle stage
    above moves the other way four times as far (drawn at a quarter of its travel).
    Height and tilt errors of both plates are exaggerated by ``gain``."""
    plan = state.plan
    k = pose.time.size - 1 if k is None else int(np.clip(k, 0, pose.time.size - 1))
    fig = fig or plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    mm = 1e3
    nf = int(plan.field.max()) + 1
    W = plan.wafer.r[:, 0].max() / (nf - 1) if nf > 1 else 26e-3
    yg = plan.wafer.r[plan.gate, 1]
    L, ymid = np.ptp(yg), 0.5 * (yg.max() + yg.min())
    xw, yw = pose.wafer[k, 0], pose.wafer[k, 1]
    ew, em = pose.wafer_error[k], pose.mask_error[k]
    # chuck (exaggerated height and tilt) centred on the block of fields
    cx, cy = (xw - W * (nf - 1) / 2) * mm, (yw - ymid) * mm
    half = max(W * nf, L) / 2 * mm + 12
    _plate(ax, (cx, cy, 0), half, ew, gain, SERIES[0], 0.15)
    for f in range(nf):
        x0, y0 = (xw - f * W) * mm, (yw - ymid) * mm
        hx, hy = W / 2 * mm, L / 2 * mm
        seen = plan.field[: k + 1].max() >= f
        ax.plot(
            [x0 - hx, x0 + hx, x0 + hx, x0 - hx, x0 - hx],
            [y0 - hy, y0 - hy, y0 + hy, y0 + hy, y0 - hy],
            0,
            color=SERIES[0] if seen else "#bdbdbd",
            lw=1.5,
        )
    # where the slit centre has been on the wafer while exposing
    g = plan.gate[: k + 1]
    px, py = xw - plan.wafer.r[: k + 1, 0], yw - plan.wafer.r[: k + 1, 1]
    ax.plot(
        np.where(g, px, np.nan) * mm,
        np.where(g, py, np.nan) * mm,
        0,
        color=SERIES[1],
        lw=2,
        label="exposed so far",
    )
    hw = W / 2 * mm
    ax.plot([-hw, hw], [0, 0], [0, 0], color="#222222", lw=3.5, label="slit (fixed)")
    ax.plot([0, 0], [0, 0], [0, 45], color="#9a9a9a", lw=1, ls=":")
    ym = (pose.mask[k, 1] - plan.mask.r[plan.gate, 1].mean()) * mm / state.transform.mag_y
    _plate(ax, (0, ym, 45), max(W, L) / 2 * mm, em, gain, SERIES[6], 0.3)
    ax.text(hw, ym, 50, "reticle stage (travel ÷ 4)", color=TEXT2, fontsize=8)
    ax.text(cx + half, cy - half, 1, "wafer stage", color=TEXT2, fontsize=8)
    lim = half + W * (nf - 1) / 2 * mm + 5
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-15, 60)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y, scan [mm]")
    ax.set_zlabel("z (not to scale)")
    ax.set_zticks([])
    ax.set_box_aspect((1, 1, 0.5))
    ax.view_init(27, -60)
    what = f"exposing field {plan.field[k] + 1}" if plan.gate[k] else "moving"
    ax.set_title(
        f"t = {pose.time[k] * 1e3:.1f} ms, {what}; wafer error "
        f"({ew[0] / NM:+.2f}, {ew[1] / NM:+.2f}, {ew[2] / NM:+.2f}) nm; "
        f"height and tilt ×{gain:.0e}",
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=8)
    return fig
