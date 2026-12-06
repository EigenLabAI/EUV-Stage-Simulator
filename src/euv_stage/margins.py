"""Loop shaping in the frequency domain: margins, sensitivities, predicted errors.

With the sampled plant ``P(z)``, the feedback controller ``C(z)`` (error to force) and
a measurement delay of ``D`` samples, the loop gain is ``L = P C z^-D`` and

``S = 1 / (1 + L)``      error per unit reference (sensitivity),
``T = L / (1 + L)``      position per unit sensor noise, sign reversed,
``P_d S``                position per unit disturbance force (process sensitivity).

For stationary disturbance and noise with one-sided spectra ``S_d``, ``S_n`` the
tracking error has the variance ``int |P_d S|^2 S_d + |T|^2 S_n df``.
"""

from __future__ import annotations

import numpy as np

from .plant import Discrete


def frequencies(dt: float, f_min: float = 1.0, n: int = 4000) -> np.ndarray:
    """Logarithmic grid from ``f_min`` to just below the Nyquist frequency."""
    return np.geomspace(f_min, 0.499 / dt, n)


def loop_gain(plant: Discrete, controller, f, delay: int = 0) -> np.ndarray:
    f = np.asarray(f, float)
    P = plant.response(f)[:, 0, 0]
    return P * controller.response(f) * np.exp(-2j * np.pi * f * plant.dt * delay)


def _crossings(x, y, level):
    """Interpolated abscissae where ``y`` crosses ``level``."""
    s = y - level
    i = np.flatnonzero(s[:-1] * s[1:] < 0)
    return x[i] + (x[i + 1] - x[i]) * s[i] / (s[i] - s[i + 1]), i


def margins(f, L) -> dict:
    """Gain margin (smallest gain increase that makes the loop unstable), gain
    reduction margin, phase margin [deg], modulus margin ``min |1 + L|``, peak
    sensitivity and the first crossover frequency. The loop is assumed stable."""
    f, L = np.asarray(f, float), np.asarray(L)
    mag = np.abs(L)
    ph = np.unwrap(np.angle(L))
    out = {
        "gain_margin": np.inf,
        "gain_reduction_margin": 0.0,
        "phase_margin": np.inf,
        "crossover": float("nan"),
        "f_180": float("nan"),
    }
    # phase crossings of -180 deg (mod 360)
    k = np.round((ph + np.pi) / (2 * np.pi))
    for kk in np.unique(k):
        fx, i = _crossings(f, ph, -np.pi + 2 * np.pi * kk)
        for fi, ii in zip(fx, i, strict=True):
            g = np.interp(fi, f[ii : ii + 2], mag[ii : ii + 2])
            if g < 1 and 1 / g < out["gain_margin"]:
                out["gain_margin"], out["f_180"] = float(1 / g), float(fi)
            if g > 1:
                out["gain_reduction_margin"] = max(out["gain_reduction_margin"], float(1 / g))
    fx, i = _crossings(f, mag, 1.0)
    if fx.size:
        out["crossover"] = float(fx[0])
        pms = [
            np.degrees(np.interp(fi, f[ii : ii + 2], ph[ii : ii + 2]))
            for fi, ii in zip(fx, i, strict=True)
        ]
        pm = [((p + 180) + 180) % 360 - 180 for p in pms]
        out["phase_margin"] = float(min(pm, key=abs))
    S = 1 / (1 + L)
    out["modulus_margin"] = float(np.min(np.abs(1 + L)))
    out["sensitivity_peak"] = float(np.max(np.abs(S)))
    out["sensitivity_peak_db"] = float(20 * np.log10(out["sensitivity_peak"]))
    out["gain_margin_db"] = float(20 * np.log10(out["gain_margin"]))
    return out


def closed_loop(plant: Discrete, controller, f, delay: int = 0) -> dict:
    f = np.asarray(f, float)
    L = loop_gain(plant, controller, f, delay)
    S = 1 / (1 + L)
    return {"f": f, "L": L, "S": S, "T": L * S, "PS": plant.response(f, "d")[:, 0, 0] * S}


def predicted_rms(
    plant: Discrete, controller, delay: int, force_psd, sigma_noise: float, n: int = 200001
) -> dict:
    """RMS tracking error from the spectra: linear grid up to the Nyquist frequency.
    ``force_psd(f)`` one-sided [N^2/Hz]; white sensor noise of standard deviation
    ``sigma_noise`` per sample."""
    fn = 0.5 / plant.dt
    f = np.linspace(fn / n, fn, n)
    cl = closed_loop(plant, controller, f, delay)
    vd = np.trapezoid(np.abs(cl["PS"]) ** 2 * force_psd(f), f)
    vn = np.trapezoid(np.abs(cl["T"]) ** 2, f) * sigma_noise**2 / fn
    return {
        "disturbance": float(np.sqrt(vd)),
        "noise": float(np.sqrt(vn)),
        "total": float(np.sqrt(vd + vn)),
    }
