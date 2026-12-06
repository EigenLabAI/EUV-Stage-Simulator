"""Stage engine: wafer and reticle stage on one clock, behind the TimeEngine contract.

``state = engine.initialize(config)`` builds the scan plan, both stages and their
seeded disturbances; ``advance(state, inputs, dt)`` steps both by ``dt``;
``observe(state)`` returns the :class:`~euv_stage.common.contracts.StagePose` so far;
``checkpoint(state)`` returns a snapshot from which :meth:`StageEngine.restore`
continues bit for bit.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .common.contracts import ImageMotion, ImageTransform, Meta, StagePose
from .exposure import image_motion
from .stage import Stage6, StageSpec
from .trajectory import ScanPlan, step_and_scan


@dataclass
class State:
    plan: ScanPlan
    wafer: Stage6
    mask: Stage6
    transform: ImageTransform
    seed: int
    exposure_time: float
    slit_shape: str = "tophat"

    @property
    def k(self) -> int:
        return self.wafer.k

    @property
    def time(self) -> float:
        return self.k * self.plan.dt

    @property
    def done(self) -> bool:
        return self.k >= self.plan.t.size


class StageEngine:
    name = "euv_stage"

    def initialize(self, config: dict) -> State:
        """``config``: ``plan`` (keyword arguments of
        :func:`~euv_stage.trajectory.step_and_scan` or a ready
        :class:`~euv_stage.trajectory.ScanPlan`), ``wafer`` and ``mask``
        (:class:`~euv_stage.stage.StageSpec`), ``seed``, ``slit_height``,
        ``slit_shape``, ``transform``."""
        plan = config.get("plan") or {}
        slit = float(config.get("slit_height", 2e-3))
        T = config.get("transform") or ImageTransform()
        if not isinstance(plan, ScanPlan):
            plan = step_and_scan(
                **{"slit_height": slit, "mag": (T.mag_x, T.mag_y), "sign_y": T.sign_y, **plan}
            )
        seed = int(config.get("seed", 0))
        # independent, reproducible streams: one per stage
        ss = np.random.SeedSequence(seed).spawn(2)
        wafer = Stage6(
            config.get("wafer") or StageSpec(),
            plan.wafer,
            np.random.default_rng(ss[0]),
            config.get("wafer_disturbance"),
        )
        mask = Stage6(
            config.get("mask") or StageSpec(),
            plan.mask,
            np.random.default_rng(ss[1]),
            config.get("mask_disturbance"),
        )
        return State(
            plan, wafer, mask, T, seed, slit / plan.scan_speed, config.get("slit_shape", "tophat")
        )

    def advance(self, state: State, inputs: dict | None, dt: float) -> State:
        """Step both stages by ``dt`` (a whole number of samples). ``inputs`` may give
        ``wafer_wrench`` and ``mask_wrench`` (6,), an external wrench at the point of
        control held over the interval."""
        n = int(round(dt / state.plan.dt))
        if n < 0 or abs(n * state.plan.dt - dt) > 1e-9 * max(dt, state.plan.dt):
            raise ValueError("dt must be a whole number of samples")
        n = min(n, state.plan.t.size - state.k)
        inputs = inputs or {}
        state.wafer.extra = np.asarray(inputs.get("wafer_wrench", np.zeros(6)), float)
        state.mask.extra = np.asarray(inputs.get("mask_wrench", np.zeros(6)), float)
        state.wafer.run(n)
        state.mask.run(n)
        return state

    def run(self, state: State) -> State:
        return self.advance(state, None, (state.plan.t.size - state.k) * state.plan.dt)

    def observe(self, state: State) -> StagePose:
        k = state.k
        if k < 2:
            raise ValueError("advance at least two samples before observing")
        w, m, p = state.wafer, state.mask, state.plan
        flags = []
        if w.saturated or m.saturated:
            flags.append("actuator_saturation")
        pose = StagePose(
            p.t[:k].copy(),
            p.wafer.r[:k].copy(),
            w.pose[:k].copy(),
            p.mask.r[:k].copy(),
            m.pose[:k].copy(),
            w.var[:k].copy(),
            p.gate[:k].copy(),
            state.transform,
            Meta(
                frame="wafer",
                time=float(p.t[k - 1]),
                fidelity="reduced",
                flags=flags,
                seed=state.seed,
            ),
        )
        pose.validate()
        return pose

    def image(self, state: State, x_field: float = 0.0, y_field: float = 0.0) -> ImageMotion:
        return image_motion(
            self.observe(state), state.exposure_time, state.slit_shape, x_field, y_field
        )

    def checkpoint(self, state: State) -> dict:
        return {
            "engine": self.name,
            "k": state.k,
            "time": state.time,
            "state": copy.deepcopy(state),
        }

    def restore(self, checkpoint: dict) -> State:
        return copy.deepcopy(checkpoint["state"])
