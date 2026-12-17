# Project Plan — Mini-JEPA World Model

A step-by-step educational roadmap for building a **Joint-Embedding Predictive Architecture (JEPA)** world model from scratch in pure PyTorch.

Each lesson is one small, self-contained script (~35-70 lines) introducing a single core idea, paired with a live interactive visualization on [GitHub Pages](https://takzen.github.io/mini-jepa-world-model/).

---

## Part 1: Core JEPA & Representation Collapse

| Lesson | File | New Concept | What We Verify | Status |
| :---: | :--- | :--- | :--- | :---: |
| **01** | `01_pendulum.py` | 2D nonlinear pendulum + 16 random noise channels (`x_t` = 19D) | Raw observation structure: 3 physics channels buried in 16 noise channels | Done |
| **02** | `02_naive_jepa.py` | Encoder `E(x_t) -> z_t` + Predictor `P(z_t) -> z_hat_{t+1}` trained with plain MSE | **Representation collapse**: MSE drops to `0.0000` while `std(z) -> 0` | Done |
| **03** | `03_vicreg.py` | **VICReg** regularization (variance + covariance terms) | Collapse disappears, `std(z) ~ 1.0`, encoder starts ignoring noise | Done |
| **04** | `04_probe_and_noise.py` | Linear probe (`z -> [sin θ, cos θ, ω]`) + noise resampling test | Proof that 4D/6D `z` encodes true physics (`R² > 0.95`) and suppresses noise | Done |

## Part 2: Actions, Planning & Adaptation

| Lesson | File | New Concept | What We Verify | Status |
| :---: | :--- | :--- | :--- | :---: |
| **05** | `05_action_model.py` | Action-conditioned predictor `P(z_t, u_t)` + multi-step rollout loss (`K=5`) | Stable 15-20 step open-loop latent rollouts without sensor feedback | Done |
| **06** | `06_planner_cem.py` | Latent-space **CEM** planner (receding-horizon MPC) | Underactuated swing-up and upright stabilization purely in latent space | Done |
| **07** | `07_physics_shift.py` | Sudden physical shift (load torque + friction) + online latent disturbance observer | Frozen model falls; low-dimensional online adaptation holds upright | Done |
| **08** | `08_benchmark.py` | Head-to-head comparison: **PID** vs. **Input-Space MSE Decoder** vs. **Mini-JEPA** | Robustness to distractor noise, rollout consistency, control error | Done |

## Part 3: Hardware-in-the-Loop (Real Desk Plant)

| Lesson | File | New Concept | What We Verify | Status |
| :---: | :--- | :--- | :--- | :---: |
| **09** | `09_xmega_link.py` | Real-time USB/COM bridge to `ATxmega256A3BU Xplained` (PWM LED actuator + 12-bit ADC light sensor) | Stable 20 Hz closed-loop telemetry and real sensor noise capture | Next |
| **10** | `10_real_jepa.py` | Train Mini-JEPA + latent CEM planner on real captured hardware trajectories | Closed-loop control on the physical desk loop + live hand/lamp disturbance rejection | Planned |
