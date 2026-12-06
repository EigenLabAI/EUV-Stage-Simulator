"""Typed data contracts at this engine's boundaries.

Every payload carries its coordinate frame, units (SI, declared per field), fidelity
level and validity flags.

Frame ``wafer``: x across the exposure slit, y along the scan, z along the optical
axis (positive away from the lens); rotations ``Rx, Ry, Rz`` about those axes
[rad], small angles. A pose is the six numbers ``(x, y, z, Rx, Ry, Rz)`` of the
stage's point of control, which is the point under the centre of the slit.

Frame ``mask``: the same axes at the reticle. The projector images the reticle onto
the wafer with reduction ``(M_x, M_y)`` and an image inversion declared in
:class:`ImageTransform`.

Outputs

* :class:`StagePose`: Stage -> exposure. Synchronised wafer and reticle pose errors
  on one time base, the estimator covariance of the wafer pose, and the exposure
  gate.
* :class:`ImageMotion`: the same motion mapped to the image plane: in-plane
  displacement and focus error at the slit centre, plus their moving average and
  moving standard deviation over the exposure of each point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIDELITY = ("analytic", "reduced", "medium", "high")
DOF = ("x", "y", "z", "Rx", "Ry", "Rz")


@dataclass
class Meta:
    frame: str = "wafer"
    time: float = 0.0  # [s]
    fidelity: str = "reduced"
    valid: bool = True
    flags: list[str] = field(default_factory=list)
    producer: str = "euv_stage"
    seed: int | None = None

    def validate(self) -> None:
        if self.fidelity not in FIDELITY:
            raise ValueError(f"fidelity must be one of {FIDELITY}")


@dataclass
class ImageTransform:
    """Declared map from stage motion to image-plane displacement at the wafer.

    A reticle displacement ``d`` appears at the wafer as ``sign * d / M``. The image
    displacement relative to the wafer is then

    ``delta = sign * d_mask / M - d_wafer``

    per in-plane axis. A reticle height error ``d`` moves the image along the axis
    by ``d / (M_x M_y)`` (longitudinal magnification), so the focus error is
    ``d_mask_z / (M_x M_y) - d_wafer_z``.
    """

    mag_x: float = 4.0
    mag_y: float = 4.0
    sign_x: float = -1.0  # image inversion
    sign_y: float = -1.0

    def validate(self) -> None:
        if not (self.mag_x > 0 and self.mag_y > 0):
            raise ValueError("magnification must be positive")
        if abs(self.sign_x) != 1 or abs(self.sign_y) != 1:
            raise ValueError("signs must be +1 or -1")


@dataclass
class StagePose:
    """Stage -> exposure: synchronised pose errors of wafer and reticle stage.

    ``time`` (N,) [s]; ``wafer_ref``, ``wafer`` (N, 6) reference and true pose
    [m, rad]; ``mask_ref``, ``mask`` the same for the reticle stage; ``covariance``
    (N, 6) variance of the estimated wafer pose [m^2, rad^2] (diagonal);
    ``gate`` (N,) True while the slit is open on a field.
    """

    time: np.ndarray
    wafer_ref: np.ndarray
    wafer: np.ndarray
    mask_ref: np.ndarray
    mask: np.ndarray
    covariance: np.ndarray
    gate: np.ndarray
    transform: ImageTransform = field(default_factory=ImageTransform)
    meta: Meta = field(default_factory=Meta)
    units = {"time": "s", "pose": "m, rad", "covariance": "m^2, rad^2"}

    def validate(self) -> None:
        self.meta.validate()
        self.transform.validate()
        n = np.asarray(self.time).size
        if n < 2 or np.any(np.diff(self.time) <= 0):
            raise ValueError("time must be strictly increasing")
        for name in ("wafer_ref", "wafer", "mask_ref", "mask", "covariance"):
            a = np.asarray(getattr(self, name))
            if a.shape != (n, 6):
                raise ValueError(f"{name} must have shape (N, 6), got {a.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{name} has non-finite values")
        if np.any(np.asarray(self.covariance) < 0):
            raise ValueError("covariance must be non-negative")
        if np.asarray(self.gate).shape != (n,):
            raise ValueError("gate must have shape (N,)")

    @property
    def wafer_error(self) -> np.ndarray:
        return np.asarray(self.wafer) - np.asarray(self.wafer_ref)

    @property
    def mask_error(self) -> np.ndarray:
        return np.asarray(self.mask) - np.asarray(self.mask_ref)


@dataclass
class ImageMotion:
    """Image-plane motion at the wafer seen by one point during its exposure.

    ``dx, dy`` in-plane image displacement relative to the wafer and ``dz`` focus
    error at the slit centre, (N,) [m]; ``ma`` and ``msd`` (N, 3) moving average and
    moving standard deviation of (dx, dy, dz) over the exposure window centred at
    each sample; ``valid`` (N,) True where the whole window lies inside the gate.
    """

    time: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray
    ma: np.ndarray
    msd: np.ndarray
    valid: np.ndarray
    exposure_time: float
    meta: Meta = field(default_factory=Meta)
    units = {"time": "s", "dx": "m", "dy": "m", "dz": "m", "ma": "m", "msd": "m"}

    def validate(self) -> None:
        self.meta.validate()
        n = np.asarray(self.time).size
        for name in ("dx", "dy", "dz", "valid"):
            if np.asarray(getattr(self, name)).shape != (n,):
                raise ValueError(f"{name} must have shape (N,)")
        for name in ("ma", "msd"):
            if np.asarray(getattr(self, name)).shape != (n, 3):
                raise ValueError(f"{name} must have shape (N, 3)")
        if np.any(np.asarray(self.msd)[np.asarray(self.valid)] < 0):
            raise ValueError("msd must be non-negative")
        if self.exposure_time <= 0:
            raise ValueError("exposure_time must be positive")
