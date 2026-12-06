"""From stage motion to what one point of the resist sees.

A point of the wafer is exposed while it crosses the slit, for
``T = slit height / scan speed``. During that time the image moves relative to the
wafer by ``delta(t)`` (declared in :class:`~euv_stage.common.contracts.ImageTransform`).
With the slit intensity profile ``w`` (unit sum over the window):

* moving average ``MA = sum w delta``: the pattern lands displaced, an overlay error;
* moving standard deviation ``MSD = sqrt(sum w delta^2 - MA^2)``: the image is
  smeared, contrast is lost ("fading").

For a line/space image of pitch ``p`` the modulation is multiplied by
``|sum w exp(2 pi i delta / p)|``; for Gaussian motion that is
``exp(-2 pi^2 MSD^2 / p^2)``, for a sinusoidal vibration of amplitude ``a`` it is
``|J0(2 pi a / p)|``, for a linear drift ``D`` across the window ``|sinc(D / p)|``.
"""

from __future__ import annotations

import numpy as np

from .common.contracts import ImageMotion, ImageTransform, Meta, StagePose


def slit_window(exposure_time: float, dt: float, shape: str = "tophat") -> np.ndarray:
    """Weights of the exposure window, unit sum, odd length. ``tophat``: uniform slit;
    ``trapezoid``: 20 % ramps at both edges; ``gaussian``: ``exposure_time`` is the
    full width at half maximum."""
    n = max(int(round(exposure_time / dt)), 1)
    if shape == "tophat":
        w = np.ones(n | 1)
    elif shape == "trapezoid":
        x = np.linspace(-0.5, 0.5, n | 1)
        w = np.clip((0.5 - np.abs(x)) / 0.2, 0, 1) + 1e-12
    elif shape == "gaussian":
        s = n / 2.3548
        m = int(np.ceil(3 * s))
        w = np.exp(-0.5 * (np.arange(-m, m + 1) / s) ** 2)
    else:
        raise ValueError("shape must be tophat, trapezoid or gaussian")
    return w / w.sum()


def moving_stats(e: np.ndarray, w: np.ndarray, gate: np.ndarray | None = None):
    """``(MA, MSD, valid)`` of ``e`` (N,) or (N, m) over the window ``w`` centred at
    each sample; ``valid`` where the whole window lies inside the record and gate."""
    e = np.asarray(e, float)
    e2 = e[:, None] if e.ndim == 1 else e
    h = w.size // 2
    ma = np.stack([np.convolve(c, w[::-1], "same") for c in e2.T], axis=1)
    ms = np.stack([np.convolve(c * c, w[::-1], "same") for c in e2.T], axis=1)
    msd = np.sqrt(np.maximum(ms - ma**2, 0.0))
    n = e2.shape[0]
    g = np.ones(n, bool) if gate is None else np.asarray(gate, bool)
    inside = np.convolve(g.astype(float), np.ones(w.size), "same") > w.size - 0.5
    inside[:h] = False
    inside[n - h :] = False
    if e.ndim == 1:
        return ma[:, 0], msd[:, 0], inside
    return ma, msd, inside


def image_displacement(pose: StagePose, x_field: float = 0.0, y_field: float = 0.0) -> np.ndarray:
    """Image displacement relative to the wafer, (N, 3) = (dx, dy, focus), at the
    field point ``(x_field, y_field)`` [m, wafer scale] measured from the optical
    axis.

    A stage rotation ``Rz`` moves a point at ``(x, y)`` by ``(-Rz y, Rz x)``; the
    image of the rotated reticle is rotated by the same angle, so the in-plane error
    there is that of the centre plus ``(Rz_mask - Rz_wafer) x (x, y)``. Tilts change
    the height: ``z + Rx y - Ry x`` (reticle tilts scaled by the lateral over the
    longitudinal magnification)."""
    T: ImageTransform = pose.transform
    ew, em = pose.wafer_error, pose.mask_error
    mx, my = T.mag_x, T.mag_y
    rz = em[:, 5] - ew[:, 5]
    dx = T.sign_x * em[:, 0] / mx - ew[:, 0] - rz * y_field
    dy = T.sign_y * em[:, 1] / my - ew[:, 1] + rz * x_field
    ml = mx * my
    # reticle point imaged at (x, y) sits at (sign M x, sign M y) on the reticle
    zm = em[:, 2] + em[:, 3] * T.sign_y * my * y_field - em[:, 4] * T.sign_x * mx * x_field
    zw = ew[:, 2] + ew[:, 3] * y_field - ew[:, 4] * x_field
    return np.stack([dx, dy, zm / ml - zw], axis=1)


def image_motion(
    pose: StagePose,
    exposure_time: float,
    shape: str = "tophat",
    x_field: float = 0.0,
    y_field: float = 0.0,
) -> ImageMotion:
    t = np.asarray(pose.time)
    dt = float(t[1] - t[0])
    d = image_displacement(pose, x_field, y_field)
    w = slit_window(exposure_time, dt, shape)
    ma, msd, valid = moving_stats(d, w, pose.gate)
    meta = Meta(
        frame="wafer",
        time=float(t[-1]),
        fidelity=pose.meta.fidelity,
        flags=list(pose.meta.flags),
        seed=pose.meta.seed,
    )
    out = ImageMotion(t, d[:, 0], d[:, 1], d[:, 2], ma, msd, valid, exposure_time, meta)
    out.validate()
    return out


def fading_gaussian(msd, pitch: float):
    """Modulation factor for Gaussian image motion of standard deviation ``msd``."""
    return np.exp(-2 * np.pi**2 * np.asarray(msd, float) ** 2 / pitch**2)


def fading_exact(e: np.ndarray, w: np.ndarray, pitch: float) -> np.ndarray:
    """``|sum w exp(2 pi i e / p)|`` over the window centred at each sample."""
    z = np.exp(2j * np.pi * np.asarray(e, float) / pitch)
    return np.abs(np.convolve(z, w[::-1], "same"))


def blur_profile(profile: np.ndarray, pixel: float, e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Time-averaged periodic image: ``sum_k w_k I(x - e_k)`` by Fourier shifts
    (the direct computation that the fading factors summarise)."""
    n = profile.size
    k = 2 * np.pi * np.fft.fftfreq(n, pixel)
    F = np.fft.fft(profile)
    kernel = (w[:, None] * np.exp(-1j * k[None, :] * np.asarray(e, float)[:, None])).sum(0)
    return np.fft.ifft(F * kernel).real


def summary(motion: ImageMotion, field: np.ndarray | None = None) -> dict:
    """Overlay and fading numbers over the valid (fully exposed) samples."""
    v = np.asarray(motion.valid)
    if not v.any():
        return {"valid_fraction": 0.0}
    ma, msd = motion.ma[v], motion.msd[v]
    out = {"valid_fraction": float(v.mean())}
    for i, name in enumerate(("x", "y", "z")):
        out[f"ma_{name}_mean"] = float(ma[:, i].mean())
        out[f"ma_{name}_3s"] = float(abs(ma[:, i].mean()) + 3 * ma[:, i].std())
        out[f"ma_{name}_peak"] = float(np.abs(ma[:, i]).max())
        out[f"msd_{name}_mean"] = float(msd[:, i].mean())
        out[f"msd_{name}_max"] = float(msd[:, i].max())
    return out


def flags(motion: ImageMotion, tol_ma: float, tol_msd: float, tol_focus: float) -> np.ndarray:
    """Exposure-window flag per sample: the window is inside the gate and the image
    motion is inside the declared tolerances."""
    ok = np.asarray(motion.valid).copy()
    ok &= np.all(np.abs(motion.ma[:, :2]) <= tol_ma, axis=1)
    ok &= np.all(motion.msd[:, :2] <= tol_msd, axis=1)
    ok &= (np.abs(motion.ma[:, 2]) + motion.msd[:, 2]) <= tol_focus
    return ok
