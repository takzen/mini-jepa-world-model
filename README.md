# mini-jepa-world-model

A minimal, from-scratch implementation of a **Joint-Embedding Predictive Architecture (JEPA)** world model in pure PyTorch.

The goal is clarity over abstraction: small, self-contained scripts built step by step to understand representation collapse, latent dynamics, model-based planning, and world-model diagnostics.

## Roadmap

1. **Stage 1 (`stage1_jepa.py`)**: Minimal JEPA (`Encoder` + `Predictor`) on a 2D nonlinear pendulum with heavy distractor noise channels. Demonstrates representation collapse in naive JEPA and how VICReg regularization prevents it.
2. **Stage 2 (`stage2_world_model.py`)**: Action-conditioned latent predictor `P(z_t, u_t)` trained with multi-step rollouts, receding-horizon CEM planning purely in latent space (underactuated swing-up + upright balance), and online latent disturbance observer under a sudden physical parameter shift.
3. **Stage 3**: Benchmark against PID and a pixel/input-space decoder model, plus rollout consistency and linear probing metrics.

## Setup

Requires Python 3.13+, `uv`, and a CUDA-capable GPU (falls back to CPU automatically).

```bash
uv sync
```

## Usage

### Stage 1: Representation Collapse vs. VICReg

```bash
uv run python stage1_jepa.py
```

Generates training metrics in the terminal and saves a comparison figure to `outputs/stage1_collapse_vs_vicreg.png`.

### Stage 2: Action-Conditioned World Model & Latent Planning

```bash
uv run python stage2_world_model.py
```

Trains a multi-step action-conditioned JEPA, runs closed-loop CEM swing-up + upright stabilization under a sudden physics shift (load torque, gravity, damping), and saves `outputs/stage2_planning_adaptation.png`.

## License

MIT
