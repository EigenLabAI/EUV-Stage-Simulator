"""Run manifests and array files.

Every engine run writes ``manifest.json`` (config and its hash, seed, package
versions, git commit, hardware, elapsed time, scalar metrics) and an HDF5 file
whose datasets carry ``units`` and ``axes`` attributes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def git_commit(path: Path | str = ".") -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for pkg in ("scipy", "euv-stage", "h5py", "pint"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def _json(o):
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class Run:
    """Context manager that times a run and writes its manifest."""

    def __init__(
        self,
        out: Path | str | None,
        engine: str,
        cfg: dict,
        seed: int | None = None,
        source: Path | str | None = None,
    ):
        """``source``: a file inside the engine's repository, so the manifest records that
        repository's commit (each LithoSim engine lives in its own repository)."""
        self.out = Path(out) if out else None
        self.source = Path(source).resolve().parent if source else Path(__file__).resolve().parent
        self.engine, self.cfg, self.seed = engine, cfg, seed
        self.metrics: dict = {}
        self.files: list[str] = []

    def __enter__(self) -> Run:
        self.t0 = time.perf_counter()
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self.t0
        if self.out and exc[0] is None:
            self.write_manifest()

    def manifest(self) -> dict:
        return {
            "engine": self.engine,
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": self.cfg,
            "config_hash": config_hash(self.cfg),
            "seed": self.seed,
            "git_commit": git_commit(self.source),
            "versions": versions(),
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
            },
            "elapsed_s": getattr(self, "elapsed", None),
            "metrics": self.metrics,
            "files": self.files,
        }

    def write_manifest(self) -> Path:
        p = self.out / "manifest.json"
        p.write_text(json.dumps(self.manifest(), indent=1, default=_json))
        return p


def save_h5(path: Path | str, datasets: dict, attrs: dict | None = None) -> None:
    """``datasets``: name -> array or (array, units, axes)."""
    import h5py

    with h5py.File(path, "w") as f:
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if not isinstance(v, dict) else json.dumps(v, default=_json)
        for name, val in datasets.items():
            arr, units, axes = (val, "", "") if not isinstance(val, tuple) else (*val, "")[:3]
            d = f.create_dataset(name, data=np.asarray(arr), compression="gzip")
            d.attrs["units"] = units
            d.attrs["axes"] = axes


def load_h5(path: Path | str) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f}
