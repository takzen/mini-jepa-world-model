# mini-jepa-world-model

A step-by-step educational lab for building a **Joint-Embedding Predictive Architecture (JEPA)** world model from scratch in pure PyTorch.

- **Interactive Live Page:** https://takzen.github.io/mini-jepa-world-model/

## Lessons

| # | Script | Concept | Status |
| :-: | :--- | :--- | :---: |
| 1 | `01_pendulum.py` | 2D pendulum + 16 noisy distractor channels (raw 19D observation) | Done |
| 2 | `02_naive_jepa.py` | Minimal Encoder + Predictor with plain MSE (representation collapse) | Done |
| 3 | `03_vicreg.py` | Adding VICReg variance & covariance regularization | Done |
| 4 | `04_probe_and_noise.py` | Linear probing + distractor noise sensitivity test | Done |
| 5 | `05_action_model.py` | Action-conditioned predictor `P(z_t, u_t)` + multi-step rollouts | Done |
| 6 | `06_planner_cem.py` | Latent-space CEM planner (underactuated swing-up MPC) | Done |
| 7 | `07_physics_shift.py` | Sudden physical shift + online latent disturbance observer | Done |
| 8 | `08_benchmark.py` | Benchmark: PID vs. input-space MSE decoder vs. Mini-JEPA | Done |
| 9 | `09_xmega_link.py` | Hardware-in-the-Loop link to ATxmega256A3BU Xplained (USB/COM: PWM + 12-bit ADC) | Next |
| 10 | `10_real_jepa.py` | Mini-JEPA world model & latent MPC running on the real physical LED/light loop | Planned |

## Setup

```bash
uv sync
uv run python 01_pendulum.py
```

## License

MIT
