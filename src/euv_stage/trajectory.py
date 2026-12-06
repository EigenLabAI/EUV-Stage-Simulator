"""Reference trajectories with bounded velocity, acceleration and jerk.

* :func:`scurve`: rest-to-rest move over a distance (third-order S-curve, up to seven
  segments of constant jerk);
* :func:`velocity_ramp`: rest to a constant speed;
* :func:`scan`: one exposure scan: ramp up, settle, constant velocity across the field
  with the exposure gate open, ramp down;
* :func:`step_and_scan`: several fields in a meander, with the slit-direction step
  made during the turnaround, for the wafer stage and the synchronised reticle stage.

All profiles are piecewise-polynomial and sampled exactly, so position, velocity,
acceleration and jerk are consistent to rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    """Sampled reference: ``t`` (N,), position ``r``, velocity ``v``, acceleration
    ``a``, jerk ``j`` (each (N,) or (N, n_dof)), exposure ``gate`` (N,) bool."""

    t: np.ndarray
    r: np.ndarray
    v: np.ndarray
    a: np.ndarray
    j: np.ndarray
    gate: np.ndarray

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    def limits(self) -> dict:
        return {
            "v": float(np.max(np.abs(self.v))),
            "a": float(np.max(np.abs(self.a))),
            "j": float(np.max(np.abs(self.j))),
        }


def _integrate(jerk_segments, t):
    """Sample a piecewise-constant-jerk profile ``[(duration, jerk), ...]`` starting
    from rest at 0: returns r, v, a, j at times ``t`` (held after the last segment)."""
    t = np.asarray(t, float)
    r, v, a, j = (np.zeros_like(t) for _ in range(4))
    t0 = r0 = v0 = a0 = 0.0
    for dur, jk in jerk_segments:
        if dur <= 0:
            continue
        m = (t >= t0) & (t < t0 + dur)
        tau = t[m] - t0
        j[m] = jk
        a[m] = a0 + jk * tau
        v[m] = v0 + a0 * tau + jk * tau**2 / 2
        r[m] = r0 + v0 * tau + a0 * tau**2 / 2 + jk * tau**3 / 6
        r0 += v0 * dur + a0 * dur**2 / 2 + jk * dur**3 / 6
        v0 += a0 * dur + jk * dur**2 / 2
        a0 += jk * dur
        t0 += dur
    m = t >= t0
    tau = t[m] - t0
    a[m] = a0
    v[m] = v0 + a0 * tau
    r[m] = r0 + v0 * tau + a0 * tau**2 / 2
    return r, v, a, j


def ramp_segments(dv: float, a_max: float, j_max: float):
    """Jerk segments that change the velocity by ``dv`` (> 0) from zero acceleration
    back to zero acceleration: ``(t_j, t_a)`` with ``t_a`` the constant-acceleration
    time (0 when the acceleration limit is not reached)."""
    if dv <= 0:
        return 0.0, 0.0
    if dv >= a_max**2 / j_max:
        tj = a_max / j_max
        return tj, dv / a_max - tj
    return float(np.sqrt(dv / j_max)), 0.0


def scurve_times(distance: float, v_max: float, a_max: float, j_max: float):
    """``(t_j, t_a, t_v, v_peak)`` of a rest-to-rest move over ``distance`` (> 0)."""
    d = abs(distance)

    # distance covered by a ramp to speed v and back: v * (t_j + t_a + t_j) each way
    def dist_for(v):
        tj, ta = ramp_segments(v, a_max, j_max)
        return v * (2 * tj + ta)

    if dist_for(v_max) <= d:
        tj, ta = ramp_segments(v_max, a_max, j_max)
        return tj, ta, (d - dist_for(v_max)) / v_max, v_max
    lo, hi = 0.0, v_max
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dist_for(mid) > d:
            hi = mid
        else:
            lo = mid
    tj, ta = ramp_segments(lo, a_max, j_max)
    return tj, ta, 0.0, lo


def scurve(
    distance: float,
    v_max: float,
    a_max: float,
    j_max: float,
    dt: float,
    hold: float = 0.0,
    t_end: float | None = None,
) -> Trajectory:
    """Rest-to-rest move; ``hold`` seconds at rest are appended."""
    sgn = 1.0 if distance >= 0 else -1.0
    tj, ta, tv, _ = scurve_times(distance, v_max, a_max, j_max)
    J = j_max
    segs = [(tj, J), (ta, 0), (tj, -J), (tv, 0), (tj, -J), (ta, 0), (tj, J)]
    T = sum(s[0] for s in segs) + hold
    n = int(np.ceil((t_end if t_end is not None else T) / dt - 1e-9)) + 1
    t = np.arange(n) * dt
    r, v, a, j = _integrate(segs, t)
    done = t >= T - hold
    r[done], v[done], a[done], j[done] = abs(distance), 0, 0, 0
    return Trajectory(t, sgn * r, sgn * v, sgn * a, sgn * j, np.zeros(n, bool))


def move_time(distance: float, v_max: float, a_max: float, j_max: float) -> float:
    tj, ta, tv, _ = scurve_times(distance, v_max, a_max, j_max)
    return 4 * tj + 2 * ta + tv


def velocity_ramp(v: float, a_max: float, j_max: float):
    """``(duration, distance)`` of a jerk-limited ramp from rest to speed ``v``."""
    tj, ta = ramp_segments(abs(v), a_max, j_max)
    T = 2 * tj + ta
    return T, abs(v) * T / 2


def scan(
    length: float,
    v_scan: float,
    a_max: float,
    j_max: float,
    dt: float,
    settle: float = 0.005,
    direction: float = 1.0,
) -> Trajectory:
    """One scan, in a coordinate ``s`` centred on the exposed length.

    The stage ramps to ``v_scan``, runs ``settle`` seconds at constant velocity, then
    crosses ``[-length/2, length/2]`` with the gate open, runs out for another
    ``settle`` seconds and ramps down, so the profile is symmetric about ``s = 0``."""
    tj, ta = ramp_segments(v_scan, a_max, j_max)
    t_exp = length / v_scan
    segs = [
        (tj, j_max),
        (ta, 0),
        (tj, -j_max),
        (2 * settle + t_exp, 0),
        (tj, -j_max),
        (ta, 0),
        (tj, j_max),
    ]
    T = sum(s[0] for s in segs)
    n = int(np.ceil(T / dt - 1e-9)) + 1
    t = np.arange(n) * dt
    r, v, a, j = _integrate(segs, t)
    t_ramp, d_ramp = velocity_ramp(v_scan, a_max, j_max)
    start = d_ramp + v_scan * settle  # distance at which the gate opens
    gate = (t >= t_ramp + settle - 1e-12) & (t <= t_ramp + settle + t_exp + 1e-12)
    total = 2 * d_ramp + v_scan * (2 * settle + t_exp)
    done = t >= T
    r[done], v[done], a[done], j[done] = total, 0, 0, 0
    s = r - start - length / 2
    return Trajectory(t, direction * s, direction * v, direction * a, direction * j, gate)


@dataclass
class ScanPlan:
    """Synchronised references of both stages for a sequence of fields."""

    t: np.ndarray
    wafer: Trajectory  # (N, 6) arrays
    mask: Trajectory
    gate: np.ndarray
    field: np.ndarray  # field index per sample, -1 between fields
    scan_speed: float

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])


def step_and_scan(
    fields: int = 3,
    field_length: float = 33e-3,
    field_width: float = 26e-3,
    slit_height: float = 2e-3,
    v_scan: float = 0.15,
    a_max: float = 30.0,
    j_max: float = 3000.0,
    dt: float = 1e-4,
    settle: float = 0.005,
    mag: tuple[float, float] = (4.0, 4.0),
    sign_y: float = -1.0,
    step_a: float | None = None,
    step_j: float | None = None,
) -> ScanPlan:
    """Meander over ``fields`` fields along x: scan in y, step in x during turnaround.

    The exposed length of a scan is ``field_length + slit_height`` (the slit has to
    clear the field at both ends). The reticle stage follows the scan coordinate
    multiplied by ``sign_y * mag_y`` and does not step in x."""
    L = field_length + slit_height
    one = scan(L, v_scan, a_max, j_max, dt, settle)
    n1 = one.t.size
    step_T = move_time(field_width, 10.0, step_a or a_max, step_j or j_max) if fields > 1 else 0.0
    # the x step overlaps the deceleration of one scan and the acceleration of the next
    t_ramp, _ = velocity_ramp(v_scan, a_max, j_max)
    gap = max(step_T - 2 * t_ramp, 0.0)
    n_gap = int(np.ceil(gap / dt - 1e-9))
    N = fields * n1 + (fields - 1) * n_gap
    t = np.arange(N) * dt
    W = {k: np.zeros((N, 6)) for k in "rvaj"}
    Mk = {k: np.zeros((N, 6)) for k in "rvaj"}
    gate = np.zeros(N, bool)
    fidx = np.full(N, -1)
    st = scurve(field_width, 10.0, step_a or a_max, step_j or j_max, dt) if fields > 1 else None
    i0 = 0
    for f in range(fields):
        d = 1.0 if f % 2 == 0 else -1.0
        sl = slice(i0, i0 + n1)
        for k in "rvaj":
            W[k][sl, 1] = d * getattr(one, k)
            Mk[k][sl, 1] = sign_y * mag[1] * d * getattr(one, k)
        gate[sl] = one.gate
        fidx[sl][one.gate] = f
        i0 += n1
        if f < fields - 1:
            # y rests at the end of this scan through the gap (the next scan starts there)
            W["r"][i0 : i0 + n_gap, 1] = W["r"][i0 - 1, 1]
            Mk["r"][i0 : i0 + n_gap, 1] = Mk["r"][i0 - 1, 1]
            # x step, starting when this scan begins to decelerate
            i_start = i0 - int(round(t_ramp / dt))
            m = min(st.t.size, N - i_start)
            for k in "rvaj":
                W[k][i_start : i_start + m, 0] += getattr(st, k)[:m]
            W["r"][i_start + m :, 0] += field_width
            i0 += n_gap
    wafer = Trajectory(t, W["r"], W["v"], W["a"], W["j"], gate)
    mask = Trajectory(t, Mk["r"], Mk["v"], Mk["a"], Mk["j"], gate)
    return ScanPlan(t, wafer, mask, gate, fidx, v_scan)
