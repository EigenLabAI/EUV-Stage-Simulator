# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

### Added
- Plant models: second-order mechanical systems `M q'' + C q' + K q = B u + d` with
  flexible modes, exact zero-order-hold sampling, a rigid body in six degrees of
  freedom with a centre-of-gravity offset, eight actuators and six sensors, and
  static decoupling into six axes.
- References: jerk-limited seven-phase moves, constant-velocity scans and a
  step-and-scan meander over several fields; the reticle stage follows the wafer
  stage at minus four times the scan position.
- Disturbances: force and noise spectra from white, low-pass and resonant terms,
  synthesised with a logged seed; sensor noise, quantisation and measurement delay.
- Controllers: PID with lead, integrator, anti-windup and notch; sample-exact
  acceleration feedforward with a model-following reference; LQG with a Kalman
  filter that estimates the disturbance force and models the measurement delay;
  constrained MPC on a condensed quadratic programme with force and travel limits,
  solved by an ADMM solver written for this package.
- Loop analysis: open loop, gain, phase and modulus margins, sensitivity, and the
  error predicted from the disturbance and noise spectra.
- Exposure: image motion from both stage errors through the reduction ratio, moving
  average and moving standard deviation over the slit, focus error, across-slit
  rotation and tilt terms, contrast loss (exact, Gaussian, Bessel and sinc forms)
  and tolerance flags.
- `StageEngine` behind the common time-stepping contract (initialize, advance,
  observe, checkpoint, restore), producing `StagePose` and `ImageMotion`; HDF5 and
  CSV exports with provenance.
- Validation suite (`euv-stage validate`, 119 checks) and CLI (`euv-stage run`), with
  configurations for PID with feedforward and for MPC with a tight actuator.
- Studies in `experiments/`: step response, controller comparison under four
  conditions, MPC horizon, bandwidth, delay and noise, loop transfer recovery,
  flexible mode and notch, cross-talk from a mass or centre-of-gravity error,
  exposure statistics over seeds, settling before exposure, runtime.
- Streamlit app with overview, trajectory, tracking, image motion, loop and margins,
  controllers, 3-D view, validation, studies and theory tabs.
- Tests (pytest, Streamlit AppTest, Playwright end-to-end) and CI on Ubuntu and macOS
  with Python 3.11 and 3.12.
