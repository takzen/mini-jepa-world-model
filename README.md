# mini-jepa-world-model

A minimal, from-scratch implementation of a **Joint-Embedding Predictive Architecture (JEPA)** world model in pure PyTorch, with live visual diagnostics.

![Stage 2 Live Demo: Frozen vs Adaptive JEPA](assets/stage2_demo.gif)

> **What you are seeing above:** An underactuated pendulum (`u_max = 6.0 < g/l = 9.81`) controlled purely from 6D latent predictions while receiving **16 channels of random sensor noise**.
> - **Cyan dotted trail:** what the world model imagines will happen over the next 0.75 s during CEM planning.
> - **Yellow arrow:** applied motor torque `u(t)`.
> - **At `t = 5.5 s`:** a sudden external load torque (`+2.5 N*m`), `+22%` gravity, and `7x` friction hit the plant. The **Frozen JEPA** (left) loses balance and falls, while the **Adaptive JEPA** (right) detects the unseen load in latent space (`+2.14 N*m`) and holds upright within `0.9 deg`.

## Interactive Live Page

Open [`docs/index.html`](docs/index.html) directly in any browser (no server required) to scrub through both stages with Play/Pause and a time slider:
- **Stage 2 view:** side-by-side animated pendulums (Frozen vs. Adaptive), real-time imagined CEM trajectories, applied torque, and detected load.
- **Stage 1 view:** live 19-channel noisy input bars (3 physical + 16 random noise) vs. collapsed Naive JEPA latent vector vs. noise-invariant VICReg JEPA latent vector.

*(GitHub Pages ready: point Settings -> Pages to `main` branch `/docs` folder if you want to host the interactive page online.)*

---

## Stage 1: Representation Collapse vs. VICReg

Training a JEPA with latent MSE alone causes **representation collapse** (`z_std -> 0`, linear probe `R² -> 0.02`), even though prediction MSE looks deceptively close to `0.000000`. Adding VICReg variance and covariance regularization prevents collapse (`R² = 0.99`) and automatically filters out the 16 unpredictable noise channels (50x lower noise sensitivity).

![Stage 1: Representation Collapse vs VICReg](assets/stage1_collapse_vs_vicreg.png)

## Stage 2: Action-Conditioned Planning & Physics Shift Adaptation

Training the action-conditioned predictor `P(z_t, u_t)` with 5-step latent rollouts yields accurate 20-step open-loop predictions (`mse@20 = 0.008`, `probe R² = 0.999`). Pairing it with a receding-horizon CEM planner solves underactuated swing-up (`0.7 deg` error), and adding a 7-parameter latent disturbance observer enables online adaptation to sudden physical shifts (`0.9 deg` vs. `38.2 deg` frozen).

![Stage 2: Planning and Adaptation](assets/stage2_planning_adaptation.png)

---

## Setup & Usage

Requires Python 3.13+ and `uv`. Runs on CUDA if available (falls back to CPU).

```bash
uv sync

# Stage 1: Naive JEPA vs VICReg
uv run python stage1_jepa.py

# Stage 2: Action-conditioned JEPA + CEM planner + physics shift
uv run python stage2_world_model.py

# Regenerate all plots, GIF, and docs/index.html
uv run python generate_visuals.py
```

## Roadmap

- [x] **Stage 1 (`stage1_jepa.py`)**: Minimal JEPA (`Encoder` + `Predictor`), collapse demonstration, VICReg regularization.
- [x] **Stage 2 (`stage2_world_model.py`)**: Action-conditioned predictor `P(z_t, u_t)`, latent CEM planning, online disturbance observer under physics shift.
- [ ] **Stage 3**: Benchmark against PID and an input-space MSE decoder model + rollout consistency and linear probing.

## License

MIT
