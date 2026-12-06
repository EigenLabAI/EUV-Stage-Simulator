## The model in one page

**Mechanics.** Each stage is a rigid body with pose $q = (x, y, z, R_x, R_y, R_z)$ of
its point of control,

$$M \ddot q + C \dot q + K q = B u + d, \qquad y = H q + \nu ,$$

where $M$ contains the mass, the inertia and the offset of the centre of gravity
(parallel-axis theorem), $B$ maps eight actuator forces to a wrench, $H$ maps the pose to
six sensor readings, $d$ is a disturbance wrench and $\nu$ sensor noise. With
$x = (q, \dot q)$ this is $\dot x = A x + B u + E d$. A single axis may carry flexible
modes in modal form,

$$\frac{y}{u} = \frac{1}{m s^2 + c s + k} + \sum_i \frac{\alpha_i}{m (s^2 + 2 \zeta_i \omega_i s + \omega_i^2)} .$$

**Sampling.** Forces are held over a sample, so the model is sampled exactly:

$$\exp\left( \begin{bmatrix} A & B \\ 0 & 0 \end{bmatrix} \Delta t \right) = \begin{bmatrix} A_d & B_d \\ 0 & I \end{bmatrix} .$$

**Reference.** A seven-phase jerk-limited profile. A move of length $d$ that reaches all
its limits takes $T = d/v + v/a + a/j$. A scan ramps to $v$, settles, exposes
$L = $ field length + slit height at constant speed, and ramps down; the step in $x$
overlaps the turn-around. The reticle reference is $-M_y$ times the scan coordinate.

**Decoupling.** The controller uses its own (nominal) $\hat M, \hat B, \hat H$:

$$\text{pose} = \hat H^{+} y, \qquad u = \hat B^{+} \hat M\, \mathrm{diag}(1/m_i)\, f ,$$

so each logical axis looks like a free mass $m_i$ driven by $f_i$. Any difference between
the true and the nominal body appears as cross-talk.

**Feedforward.** For a mass under a zero-order hold,
$x_{k+1} - 2 x_k + x_{k-1} = \Delta t^2 (u_k + u_{k-1}) / 2m$. With the second difference
$s_k$ of the sampled reference the feedforward is

$$u_k = m\, \frac{s_k + s_{k+1}}{2} ,$$

and the feedback follows the response of the model to that force. The sampled response
lags the reference by $\Delta t^2 a / 4$ while accelerating and by nothing at constant
speed.

**PID.** $u = K_p e + K_i \int e + K_d \dot e$ with a first-order filter on the derivative
and back-calculation anti-windup. Tuned for a crossover $\omega_c$:
$K_p = m \omega_c^2 / 3$, lead from $\omega_c/3$ to $3 \omega_c$, integrator up to
$\omega_c / 10$.

**LQG.** A Kalman filter estimates the state, a random-walk disturbance force $\hat d$ and,
for a delayed sensor, the past outputs. The force is

$$u = u_\mathrm{ff} - K (\hat x - x_\mathrm{ref}) - \hat d ,$$

with $K$ from the discrete Riccati equation. The assumed process noise is the robustness
knob (loop transfer recovery).

**MPC.** The same estimator; the feedback $\Delta u_0 .. \Delta u_{N-1}$ minimises

$$\sum_{i=1}^{N-1} \tilde x_i^\top Q \tilde x_i + \tilde x_N^\top P \tilde x_N + \sum_{i=0}^{N-1} R\, \Delta u_i^2 + S (\Delta u_i - \Delta u_{i-1})^2$$

subject to the model, $|u_\mathrm{ff} - \hat d + \Delta u| \le u_\mathrm{max}$ and
optional travel limits. The quadratic programme is solved by ADMM (operator splitting)
with one factorisation; without active constraints it returns the LQG force.

**Margins.** With $L = P C z^{-D}$: $S = 1/(1+L)$, $T = L/(1+L)$. The error variance at
standstill is

$$\sigma_e^2 = \int |P_d S|^2 S_d \, df + \int |T|^2 S_\nu \, df .$$

**Exposure.** The image moves relative to the wafer by

$$\delta = \frac{\sigma\, d_\mathrm{reticle}}{M} - d_\mathrm{wafer}, \qquad \delta_z = \frac{d_{z,\mathrm{reticle}}}{M_x M_y} - d_{z,\mathrm{wafer}},$$

with $\sigma = -1$ for the image inversion. A point is exposed for
$T = h_\mathrm{slit} / v$. With the slit profile $w$ (unit sum):

$$\mathrm{MA} = \sum w\, \delta, \qquad \mathrm{MSD} = \sqrt{\sum w\, \delta^2 - \mathrm{MA}^2} .$$

MA is an overlay error; MSD smears the image. For lines of pitch $p$ the modulation is
multiplied by $\left| \sum w\, e^{2 \pi i \delta / p} \right| \approx \exp(-2 \pi^2 \mathrm{MSD}^2 / p^2)$.

### What this model is not

* No flexible body in six degrees of freedom by default, no motor dynamics, amplifier
  noise, cable forces or magnetic non-linearity.
* The disturbance spectrum is an illustrative shape, not a measured one.
* Metrology is six ideal readings with white noise and a delay: no interferometer or
  encoder model, no grid plate errors, no air turbulence.
* The reticle stage has no long-stroke/short-stroke split; neither has the wafer stage.
* Tolerances are parameters of the experiment. No nanometre figure here is a claim about
  any product.
