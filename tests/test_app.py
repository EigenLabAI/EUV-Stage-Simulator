"""Front-end tests with Streamlit's AppTest (runs the script headlessly)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=300)
    a.run()
    assert not a.exception, a.exception
    return a


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    raise AssertionError(f"metric {label!r} not found; have {[m.label for m in at.metric]}")


def _num(s, i=0):
    s = str(s).replace(",", "").replace("%", "").replace("°", "").replace("×", "")
    return float(s.replace("/", " ").split()[i])


def _table(at, column):
    """The first table on the page that has ``column``."""
    for d in at.dataframe:
        if column in d.value.columns:
            return d.value
    raise AssertionError(f"no table with column {column!r}")


def _set(at, kind, key, value):
    getattr(at, kind)(key=key).set_value(value).run()
    assert not at.exception, at.exception
    return at


def test_default_page(at):
    assert not at.error
    assert [t.label for t in at.tabs] == [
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
    assert 0.3 < _num(_metric(at, "Scan-axis error in the gate (rms)")) < 2.0
    assert _num(_metric(at, "Exposure time of a point")) == pytest.approx(13.3, abs=0.05)
    assert _num(_metric(at, "Reticle peak acceleration")) == pytest.approx(85, abs=1)
    assert 35 < _num(_metric(at, "Phase margin")) < 50
    assert _num(_metric(at, "Crossover (scan axis)")) == pytest.approx(147, abs=3)
    assert any("Pipeline." in m.value for m in at.markdown)
    assert not at.warning


def test_faster_scan_shortens_the_exposure(at):
    _set(at, "slider", "speed", 300)
    assert _num(_metric(at, "Exposure time of a point")) == pytest.approx(6.7, abs=0.05)
    _set(at, "slider", "slit", 4.0)
    assert _num(_metric(at, "Exposure time of a point")) == pytest.approx(13.3, abs=0.05)


def test_feedback_only_cannot_follow_the_scan(at):
    e0 = _num(_metric(at, "Scan-axis error in the gate (rms)"))
    _set(at, "selectbox", "controller", "pid")
    assert _num(_metric(at, "Scan-axis error in the gate (rms)")) > 100 * e0


def test_lqg_and_mpc_reduce_the_error(at):
    e0 = _num(_metric(at, "Scan-axis error in the gate (rms)"))
    _set(at, "selectbox", "controller", "lqg")
    e1 = _num(_metric(at, "Scan-axis error in the gate (rms)"))
    assert e1 < 0.8 * e0
    assert _num(_metric(at, "Phase margin")) > 40
    _set(at, "selectbox", "controller", "mpc")
    assert _num(_metric(at, "Scan-axis error in the gate (rms)")) == pytest.approx(e1, rel=0.02)


def test_no_disturbance_no_noise_is_exact(at):
    _set(at, "slider", "dist", 0.0)
    _set(at, "slider", "noise", 0.0)
    assert _num(_metric(at, "Scan-axis error in the gate (rms)")) == pytest.approx(0, abs=0.005)
    assert _num(_metric(at, "Exposed points inside tolerance")) == pytest.approx(100)


def test_model_errors_show_up(at):
    _set(at, "slider", "dist", 0.0)
    _set(at, "slider", "noise", 0.0)
    _set(at, "slider", "mass_err", 2.0)
    assert _num(_metric(at, "Scan-axis error in the gate (rms)")) > 0.5
    _set(at, "slider", "mass_err", 0.0)
    _set(at, "slider", "cog_err", 5)
    tab = _table(at, "effort_rms")
    rx = [r for r in tab.itertuples() if r.stage == "wafer" and r.axis == "Rx"]
    assert rx[0].peak > 1.0  # nrad


def test_delay_eats_phase_margin(at):
    pm = _num(_metric(at, "Phase margin"))
    _set(at, "slider", "delay", 4)
    assert _num(_metric(at, "Phase margin")) < pm - 12


def test_starved_actuator_warns(at):
    _set(at, "slider", "f_max", 150)
    assert any("saturated" in w.value for w in at.warning)
    assert _num(_metric(at, "Peak force / limit (wafer)")) == pytest.approx(100)


def test_image_motion_controls(at):
    f0 = _num(_metric(at, "Modulation kept at 44 nm pitch"))
    _set(at, "slider", "pitch", 16)
    assert _num(_metric(at, "Modulation kept at 16 nm pitch")) < f0
    _set(at, "slider", "x_field", 13.0)
    _set(at, "selectbox", "slit_shape", "gaussian")
    assert _num(_metric(at, "MSD x / y, worst"), 1) > 0
    _set(at, "slider", "tol_ma", 0.2)
    assert _num(_metric(at, "Exposed points inside tolerance")) < 60


def test_controller_comparison_button(at):
    assert any("Press the button" in i.value for i in at.info)
    at.button(key="run_compare").click().run()
    assert not at.exception, at.exception
    tab = _table(at, "clipped samples")
    assert list(tab.controller) == ["PID", "PID + feedforward", "LQG", "MPC"]
    assert _metric(at, "Lowest error") in ("LQG", "MPC")
    assert _num(_metric(at, "MPC error / PID + FF error")) < 0.8


def test_view_and_fields(at):
    _set(at, "slider", "fields", 1)
    _set(at, "slider", "view_time", 50)
    assert _metric(at, "State") == "exposing field 1"
    assert len(_table(at, "fading_min")) == 1


def test_validation_tab(at):
    v = _metric(at, "Checks passed")
    a, b = v.split("/")
    assert a == b and int(b) > 100
    at.button(key="run_val").click().run()
    assert not at.exception, at.exception
    a, b = _metric(at, "Checks passed").split("/")
    assert a == b and int(b) < 60
