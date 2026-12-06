"""Physics and CLI tests."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import yaml

from euv_stage import exposure as ex
from euv_stage import margins as mg
from euv_stage import trajectory as tj
from euv_stage import validation
from euv_stage.__main__ import main
from euv_stage.common.contracts import DOF, ImageTransform, StagePose
from euv_stage.common.provenance import load_h5
from euv_stage.control import LQG, MPC, PID, Feedforward, pid_gains
from euv_stage.disturbance import DEFAULT_FORCE, Spectrum, Term, synthesize
from euv_stage.engine import StageEngine
from euv_stage.plant import Axis, Mode, RigidBody6, step_response_2nd
from euv_stage.qp import QP
from euv_stage.run import build, merged, run, stage_spec
from euv_stage.simulate import metrics, simulate, step_metrics
from euv_stage.stage import Stage6, StageSpec, axis_limits

NM = 1e-9
DT = 1e-4
SMALL = {"scan": {"fields": 2, "field_length": "6 mm"}}


@pytest.mark.parametrize("group", list(validation.GROUPS))
def test_validation_group(group):
    rows = validation.GROUPS[group]()
    assert rows
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad


def test_validation_rejects_unknown_group():
    with pytest.raises(ValueError):
        validation.run(["nonsense"])


# ------------------------------------------------------------------- plant
def test_step_response_limits():
    t = np.linspace(0, 2, 2001)
    for zeta in (0.2, 1.0, 3.0):
        y = step_response_2nd(t, 2 * np.pi * 5, zeta)
        assert y[0] == pytest.approx(0, abs=1e-12)
        assert y[-1] == pytest.approx(1, abs=1e-3)
    assert step_response_2nd(t, 30.0, 0.2).max() > 1 > step_response_2nd(t, 30.0, 1.0).max() - 1e-12


def test_axis_properties():
    ax = Axis(20.0, 20.0 * (2 * np.pi * 3) ** 2, 2 * 0.05 * 2 * np.pi * 3 * 20.0)
    assert ax.natural_frequency == pytest.approx(3.0)
    assert ax.damping_ratio == pytest.approx(0.05)
    assert np.isnan(Axis(20.0).damping_ratio)
    assert Axis(20.0, modes=(Mode(900),)).rigid().modes == ()


def test_noncollocated_mode_drops_the_phase():
    # pole at 800 Hz, zero at 800 / sqrt(0.7) = 956 Hz: in between the phase is -360 deg
    ax = Axis(20.0, modes=(Mode(800.0, 0.01, -0.3),))
    ph = np.degrees(np.angle(ax.transfer(np.array([100.0, 880.0, 3000.0]))))
    assert abs(abs(ph[0]) - 180) < 1 and abs(ph[1]) < 20 and abs(abs(ph[2]) - 180) < 5


def test_rigid_body_geometry():
    b = RigidBody6()
    assert b.actuator_matrix.shape == (6, 8)
    assert b.sensor_matrix.shape == (6, 6)
    # a vertical force at a corner makes a torque of arm x force
    col = b.actuator_matrix[:, 0]
    assert col[2] == 1 and col[3] == pytest.approx(0.15) and col[4] == pytest.approx(-0.15)
    lim = axis_limits(b, 500.0)
    assert lim[1] == pytest.approx(1000.0)  # two y actuators
    assert lim[2] == pytest.approx(2000.0)  # four vertical actuators


# -------------------------------------------------------------- trajectory
def test_short_move_never_reaches_cruise():
    tr = tj.scurve(1e-4, 1.0, 30.0, 3000.0, 1e-5)
    assert tr.limits()["v"] < 1.0
    assert tr.r[-1] == pytest.approx(1e-4, rel=1e-9)


def test_scan_direction_and_gate():
    up = tj.scan(0.01, 0.1, 20.0, 2000.0, DT)
    down = tj.scan(0.01, 0.1, 20.0, 2000.0, DT, direction=-1)
    assert np.allclose(up.v[up.gate], 0.1)
    assert np.allclose(down.v[down.gate], -0.1)
    assert not up.gate[0] and not up.gate[-1]


def test_plan_shapes_and_single_field():
    plan = tj.step_and_scan(fields=1, field_length=5e-3, dt=DT)
    assert plan.wafer.r.shape == (plan.t.size, 6)
    assert np.all(plan.wafer.r[:, 0] == 0)
    assert set(np.unique(plan.field)) == {-1, 0}
    assert plan.dt == pytest.approx(DT)


# ------------------------------------------------------------- disturbance
def test_spectrum_terms():
    f = np.array([1.0, 60.0, 1000.0])
    assert np.all(Term("white", 2.0).psd(f) == 2.0)
    assert Term("lowpass", 1.0, 5.0).psd(np.array([5.0]))[0] == pytest.approx(0.5)
    pk = Term("peak", 1.0, 60.0, 8.0).psd(f)
    # a resonance: level at low frequency, level x Q^2 at the centre, falling above
    assert pk[1] == pytest.approx(64.0) and pk[0] == pytest.approx(1.0, rel=1e-3) and pk[2] < 1e-4
    with pytest.raises(ValueError):
        Term("pink", 1.0).psd(f)
    assert Spectrum(()).rms(1000.0) == 0.0


def test_synthesis_is_seeded():
    a = synthesize(DEFAULT_FORCE, 2000, DT, np.random.default_rng(3))
    b = synthesize(DEFAULT_FORCE, 2000, DT, np.random.default_rng(3))
    assert np.array_equal(a, b)
    assert a.std() > 0


# ----------------------------------------------------------------- control
def test_pid_gains_rule():
    g = pid_gains(20.0, 100.0)
    wc = 2 * np.pi * 100
    assert g["kp"] == pytest.approx(20 * wc**2 / 3)
    assert g["ki"] / g["kp"] == pytest.approx(wc / 10)
    with pytest.raises(ValueError):
        PID(1, 1, 1, 1e-3, DT, antiwindup="magic")


def test_higher_bandwidth_rejects_more():
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    lo = mg.predicted_rms(p, PID.tuned(ax, 80.0, DT, delay=1), 1, DEFAULT_FORCE.psd, 0.0)
    hi = mg.predicted_rms(p, PID.tuned(ax, 200.0, DT, delay=1), 1, DEFAULT_FORCE.psd, 0.0)
    assert hi["disturbance"] < 0.3 * lo["disturbance"]


def test_feedforward_mass_error_shows_in_the_scan():
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    sc = tj.scan(0.02, 0.15, 30.0, 3000.0, DT)
    good = metrics(simulate(p, PID.tuned(ax, 150.0, DT), sc))["peak"]
    bad = metrics(
        simulate(p, PID.tuned(ax, 150.0, DT, feedforward=Feedforward(ax, scale_mass=1.02)), sc)
    )["peak"]
    assert good < 1e-12 < 1e-10 < bad


def test_flexible_mode_feedforward_reference():
    ax = Axis(20.0, modes=(Mode(900.0, 0.01, -0.15),))
    sc = tj.scan(0.02, 0.15, 30.0, 3000.0, DT)
    xr, u = Feedforward(ax).reference(sc)
    assert xr.shape == (sc.t.size, 4) and u.shape == (sc.t.size,)
    r = simulate(ax.model().sampled(DT), PID.tuned(ax, 150.0, DT), sc)
    assert metrics(r)["peak"] < 20 * NM  # the mode rings, the loop holds


def test_lqg_beats_pid_on_the_same_disturbance():
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    n = 30000
    z = np.zeros(n)
    tr = tj.Trajectory(np.arange(n) * DT, z, z, z, z, np.ones(n, bool))
    rng = np.random.default_rng(2)
    d = synthesize(DEFAULT_FORCE, n, DT, rng)
    e_pid = simulate(p, PID.tuned(ax, 150.0, DT, delay=1), tr, d, delay=1).e[3000:].std()
    e_lqg = simulate(p, LQG(ax, DT, delay=1), tr, d, delay=1).e[3000:].std()
    assert e_lqg < 0.8 * e_pid


def test_mpc_plans_inside_the_limit():
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    sc = tj.scan(0.02, 0.15, 30.0, 3000.0, DT)
    c = MPC(ax, DT, horizon=15, u_max=350.0, delay=0)
    r = simulate(p, c, sc, u_max=350.0)
    assert r.saturated == 0
    assert np.max(np.abs(r.u_cmd)) <= 350.0
    assert c.active > 0 and len(c.iterations) == sc.t.size


def test_qp_warm_start_and_free_minimum():
    P = np.diag([2.0, 1.0])
    qp = QP(P, np.eye(2))
    free = qp.solve([-2.0, -1.0], [-5, -5], [5, 5])
    assert free.iterations == 0 and np.allclose(free.x, [1, 1])
    cold = qp.solve([-2.0, -1.0], [-0.5, -0.5], [0.5, 0.5], warm=False)
    warm = qp.solve([-2.0, -1.0], [-0.5, -0.5], [0.5, 0.5])
    assert np.allclose(cold.x, [0.5, 0.5], atol=1e-6)
    assert warm.iterations <= cold.iterations and cold.converged


def test_simulate_checks_sample_time():
    ax = Axis(20.0)
    with pytest.raises(ValueError):
        simulate(
            ax.model().sampled(2 * DT), PID.tuned(ax, 100.0, DT), tj.scan(0.01, 0.1, 20, 2000, DT)
        )


def test_step_metrics_never_settles():
    t = np.arange(100) * DT
    assert np.isnan(step_metrics(t, np.linspace(0, 0.5, 100), 1.0)["settling"])


def test_slower_sensor_clock_costs_accuracy():
    ax = Axis(20.0)
    p = ax.model().sampled(DT)
    sc = tj.scan(0.02, 0.15, 30.0, 3000.0, DT)
    d = synthesize(DEFAULT_FORCE, sc.t.size, DT, np.random.default_rng(1))
    fast = metrics(simulate(p, PID.tuned(ax, 100.0, DT), sc, d))["rms"]
    slow = metrics(simulate(p, PID.tuned(ax, 100.0, DT), sc, d, sensor_every=4))["rms"]
    assert slow > fast


# ---------------------------------------------------------------- exposure
def test_window_shapes():
    assert ex.slit_window(0.0133, DT).size == 133
    assert ex.slit_window(0.0133, DT, "gaussian").size > 133
    with pytest.raises(ValueError):
        ex.slit_window(0.01, DT, "square")


def test_fading_small_motion_limit():
    assert ex.fading_gaussian(0.0, 44e-9) == 1.0
    assert ex.fading_gaussian(3e-9, 44e-9) == pytest.approx(
        1 - 2 * np.pi**2 * (3 / 44) ** 2, abs=5e-3
    )
    assert ex.fading_gaussian(3e-9, 20e-9) < ex.fading_gaussian(3e-9, 44e-9)


def test_transform_validation():
    with pytest.raises(ValueError):
        ImageTransform(mag_x=0).validate()
    with pytest.raises(ValueError):
        ImageTransform(sign_x=0.5).validate()


# ------------------------------------------------------------------ engine
@pytest.fixture(scope="module")
def result():
    return run(SMALL)


def test_run_metrics(result):
    m = result["metrics"]
    assert m["wafer_saturated_samples"] == 0 and m["reference_limit_violations"] == 0
    assert 0 < m["wafer_rms_y_nm"] < 5
    assert m["exposure_time_ms"] == pytest.approx(2 / 0.15)
    assert 0.9 < m["fading_contrast_min"] <= 1
    assert m["scan_phase_margin_deg"] > 35
    assert len(result["axes"]) == 12 and set(result["axes"].axis) == set(DOF)
    assert len(result["fields"]) == 2


def test_pose_contract(result):
    pose = result["result"]["pose"]
    assert isinstance(pose, StagePose)
    pose.validate()
    assert pose.wafer.shape[1] == 6 and pose.gate.dtype == bool
    assert np.all(pose.covariance > 0)
    bad = dataclasses.replace(pose, covariance=-pose.covariance)
    with pytest.raises(ValueError):
        bad.validate()


def test_flags_respect_the_tolerances(result):
    B, R = result["build"], result["result"]
    tight = ex.flags(R["motion"], 1e-12, 1e-12, 1e-12)
    loose = ex.flags(R["motion"], 1e-6, 1e-6, 1e-6)
    assert not tight.any()
    assert np.array_equal(loose, R["motion"].valid)
    assert B["tolerances"]["ma"] == pytest.approx(1e-9)


def test_merged_config_and_units():
    c = merged({"wafer": {"mass": 25, "mismatch": {"mass": 1.1}}, "seed": 3})
    assert c["wafer"]["mass"] == 25 and c["wafer"]["bandwidth"] == 150.0
    assert c["wafer"]["mismatch"]["cog"] == ["0 mm", "0 mm", "0 mm"]
    sp = stage_spec(c["wafer"])
    assert sp.body.mass == pytest.approx(27.5) and sp.nominal.mass == 25
    assert sp.nominal.cog[2] == pytest.approx(-0.03)
    B = build({"scan": {"slit_height": "4 mm", "sample_time": "200 us"}})
    assert B["engine_cfg"]["slit_height"] == pytest.approx(4e-3)
    assert B["engine_cfg"]["plan"]["dt"] == pytest.approx(2e-4)


def test_scan_controller_override():
    c = merged({"wafer": {"scan_controller": "lqg"}})
    sp = stage_spec(c["wafer"])
    assert sp.controller == ("pid_ff", "lqg", "pid_ff", "pid_ff", "pid_ff", "pid_ff")
    with pytest.raises(ValueError):
        StageSpec(controller=("fuzzy",) * 6)


def test_mass_mismatch_degrades_tracking():
    base = run(SMALL)["metrics"]["wafer_rms_y_nm"]
    off = run({**SMALL, "wafer": {"mismatch": {"mass": 1.03}}})["metrics"]["wafer_rms_y_nm"]
    assert off > 1.5 * base


def test_stage_runs_out_of_trajectory():
    plan = tj.step_and_scan(fields=1, field_length=2e-3, dt=DT)
    st = Stage6(StageSpec(), plan.wafer, np.random.default_rng(0))
    st.run()
    assert st.k == st.N
    with pytest.raises(IndexError):
        st.step()


def test_engine_rejects_fractional_steps():
    E = StageEngine()
    s = E.initialize({"plan": {"fields": 1, "field_length": 2e-3}})
    with pytest.raises(ValueError):
        E.advance(s, None, 1.5e-4)
    with pytest.raises(ValueError):
        E.observe(s)
    E.advance(s, None, 10.0)  # clipped at the end of the plan
    assert s.done and s.time == pytest.approx(s.plan.t.size * DT)


# --------------------------------------------------------------------- CLI
def test_cli_run_and_outputs(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({**SMALL, "seed": 5}))
    assert main(["run", "--config", str(cfg), "--out", str(tmp_path / "o")]) == 0
    out = tmp_path / "o"
    man = json.loads((out / "manifest.json").read_text())
    assert man["engine"] == "euv_stage" and man["seed"] == 5
    for name in (
        "pose.h5",
        "image.h5",
        "axes.csv",
        "fields.csv",
        "margins.csv",
        "summary.csv",
        "trajectory.png",
        "tracking.png",
        "image.png",
        "loop.png",
        "view3d.png",
    ):
        assert (out / name).exists(), name
    pose = load_h5(out / "pose.h5")
    assert pose["wafer"].shape == pose["mask_ref"].shape and pose["wafer"].shape[1] == 6
    img = load_h5(out / "image.h5")
    assert img["ma"].shape == (pose["time"].size, 3)
    assert "wrote" in capsys.readouterr().out


def test_cli_validate_and_info(capsys):
    assert main(["validate", "--group", "trajectory"]) == 0
    assert "checks passed" in capsys.readouterr().out
    assert main(["info"]) == 0
    assert "numpy" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["default", "mpc"])
def test_shipped_configs(name, tmp_path):
    from pathlib import Path

    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / f"{name}.yaml").read_text())
    cfg["scan"] = {**cfg.get("scan", {}), "fields": 1, "field_length": "4 mm"}
    m = run(cfg, tmp_path / name, plots=False)["metrics"]
    assert m["wafer_saturated_samples"] == 0
    assert m["wafer_rms_y_nm"] < 5
