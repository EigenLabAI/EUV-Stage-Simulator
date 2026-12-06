"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, press buttons, switch tabs.

Run:  pytest -m e2e                            (Chromium from `playwright install`)
      pytest -m e2e --browser-channel chrome   (a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=120_000)


def _tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    _wait_idle(page)


def _metric(page: Page, label: str):
    return (
        page.get_by_test_id("stMetric")
        .filter(has=page.get_by_text(label, exact=True))
        .get_by_test_id("stMetricValue")
    )


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_role("heading", name="EUV Stage Simulator")).to_be_visible(timeout=60_000)
    _wait_idle(page)
    return page


def _select(page: Page, label: str, option: str) -> None:
    """Pick ``option`` in the selectbox labelled ``label`` (an ARIA combobox)."""
    box = page.get_by_role("combobox", name=label)
    box.scroll_into_view_if_needed()
    box.click()
    page.keyboard.type(option)
    page.get_by_role("option", name=option, exact=True).click()
    _wait_idle(page)


def test_overview(app: Page):
    expect(app.get_by_role("tab", name="Image motion")).to_be_visible()
    expect(app.get_by_text("Pipeline.")).to_be_visible()
    expect(_metric(app, "Validation checks")).to_have_text(re.compile(r"(\d+)/\1"))
    expect(_metric(app, "Scan-axis error in the gate (rms)")).to_contain_text("nm")
    _shot(app, "overview")


def test_trajectory_and_tracking(app: Page):
    _tab(app, "Trajectory")
    panel = app.get_by_role("tabpanel", name="Trajectory")
    expect(_metric(app, "Exposure time of a point")).to_have_text("13.3 ms")
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    _shot(app, "trajectory")
    _tab(app, "Tracking")
    expect(_metric(app, "Reticle y (rms)")).to_contain_text("nm")
    expect(app.get_by_role("button", name="Download pose errors (CSV)")).to_be_visible()
    _shot(app, "tracking")


def test_image_motion(app: Page):
    _tab(app, "Image motion")
    panel = app.get_by_role("tabpanel", name="Image motion")
    expect(_metric(app, "Modulation kept at 44 nm pitch")).to_have_text(re.compile(r"0\.9\d+"))
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    _select(app, "Slit profile", "gaussian")
    expect(_metric(app, "MSD x / y, worst")).to_contain_text("nm")
    _shot(app, "image_motion")


def test_loop_and_controller_choice(app: Page):
    _tab(app, "Loop & margins")
    expect(_metric(app, "Phase margin")).to_have_text(re.compile(r"4\d\.\d°"))
    _select(app, "Scan-axis controller", "LQG")
    expect(app.get_by_role("tabpanel", name="Loop & margins").locator("img").first).to_be_visible()
    expect(_metric(app, "Crossover (scan axis)")).to_have_text(re.compile(r"2\d\d Hz"))
    _shot(app, "loop")


def test_controller_comparison(app: Page):
    _tab(app, "Controllers")
    app.get_by_role("button", name="Compare controllers").click()
    _wait_idle(app)
    expect(_metric(app, "Lowest error")).to_have_text(re.compile("LQG|MPC"), timeout=120_000)
    expect(app.get_by_role("tabpanel", name="Controllers").locator("img").first).to_be_visible()
    _shot(app, "controllers")


def test_3d_view(app: Page):
    _tab(app, "3-D view")
    panel = app.get_by_role("tabpanel", name="3-D view")
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    expect(_metric(app, "State")).to_have_text("exposing field 2")
    _shot(app, "view3d")


def test_validation_studies_and_theory(app: Page):
    _tab(app, "Validation")
    expect(_metric(app, "Checks passed")).to_have_text(re.compile(r"(\d+)/\1"), timeout=60_000)
    _shot(app, "validation")
    _tab(app, "Studies")
    expect(app.get_by_text("Controller comparison: four conditions, ten seeds")).to_be_visible()
    _tab(app, "Theory")
    expect(app.get_by_text("What this model is not")).to_be_visible()
