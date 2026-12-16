"""Stage 1: Minimal JEPA from scratch in pure PyTorch.

Demonstrates:
1. Representation collapse in a naive JEPA trained only with latent MSE.
2. Stable, noise-invariant latent dynamics when regularized with VICReg.

Environment:
    2D nonlinear damped pendulum integrated with RK4.
    Observation x_t has 19 dimensions:
      - 3 physical channels: [sin(theta), cos(theta), omega / 5] + tiny sensor noise
      - 16 distractor channels: pure i.i.d. Gaussian noise N(0, 1)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Nonlinear pendulum simulator + distractor noise channels
# ---------------------------------------------------------------------------
def pendulum_step_rk4(
    theta: np.ndarray,
    omega: np.ndarray,
    dt: float = 0.05,
    g_over_l: float = 9.81,
    damping: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance pendulum state (theta, omega) by one RK4 step."""

    def deriv(th: np.ndarray, om: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return om, -g_over_l * np.sin(th) - damping * om

    k1_th, k1_om = deriv(theta, omega)
    k2_th, k2_om = deriv(theta + 0.5 * dt * k1_th, omega + 0.5 * dt * k1_om)
    k3_th, k3_om = deriv(theta + 0.5 * dt * k2_th, omega + 0.5 * dt * k2_om)
    k4_th, k4_om = deriv(theta + dt * k3_th, omega + dt * k3_om)

    next_theta = theta + (dt / 6.0) * (k1_th + 2 * k2_th + 2 * k3_th + k4_th)
    next_omega = omega + (dt / 6.0) * (k1_om + 2 * k2_om + 2 * k3_om + k4_om)
    return next_theta, next_omega


def make_observations(
    theta: np.ndarray,
    omega: np.ndarray,
    rng: np.random.Generator,
    n_distractors: int = 16,
    sensor_noise: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Build noisy observation x_t and clean physical state s_t (for probing only)."""
    state = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1)
    noisy_signal = state + rng.normal(0.0, sensor_noise, size=state.shape)
    distractors = rng.normal(0.0, 1.0, size=(len(theta), n_distractors))
    obs = np.concatenate([noisy_signal, distractors], axis=-1)
    return obs.astype(np.float32), state.astype(np.float32)


def generate_dataset(
    n_episodes: int,
    steps_per_ep: int,
    seed: int,
    n_distractors: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate transition pairs (x_t, x_{t+1}) and true physical states (s_t, theta_t)."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, size=n_episodes)
    omega = rng.uniform(-4.0, 4.0, size=n_episodes)

    x_t_list, x_next_list, s_t_list, theta_list = [], [], [], []
    obs_t, state_t = make_observations(theta, omega, rng, n_distractors=n_distractors)

    for _ in range(steps_per_ep):
        next_theta, next_omega = pendulum_step_rk4(theta, omega)
        obs_next, state_next = make_observations(
            next_theta, next_omega, rng, n_distractors=n_distractors
        )

        x_t_list.append(obs_t)
        x_next_list.append(obs_next)
        s_t_list.append(state_t)
        theta_list.append(np.arctan2(np.sin(theta), np.cos(theta)).astype(np.float32))

        theta, omega = next_theta, next_omega
        obs_t, state_t = obs_next, state_next

    return (
        torch.from_numpy(np.concatenate(x_t_list, axis=0)),
        torch.from_numpy(np.concatenate(x_next_list, axis=0)),
        torch.from_numpy(np.concatenate(s_t_list, axis=0)),
        torch.from_numpy(np.concatenate(theta_list, axis=0)),
    )


# ---------------------------------------------------------------------------
# 2. Minimal JEPA architecture: Encoder E(x_t) -> z_t and Predictor P(z_t) -> z_hat_{t+1}
# ---------------------------------------------------------------------------
class MiniJEPA(nn.Module):
    def __init__(self, obs_dim: int, latent_dim: int = 6, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Residual predictor mirrors discrete-time dynamics: z_{t+1} = z_t + f(z_t)
        self.predictor_delta = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.predictor_delta(z)


# ---------------------------------------------------------------------------
# 3. VICReg regularization (Variance + Covariance)
# ---------------------------------------------------------------------------
def vicreg_variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Keep per-dimension std >= gamma to prevent collapse to a constant vector."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).mean()


def vicreg_covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Decorrelate latent dimensions to prevent dimensional collapse."""
    z_centered = z - z.mean(dim=0, keepdim=True)
    n, d = z_centered.shape
    cov = (z_centered.T @ z_centered) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag.pow(2).sum()) / d


# ---------------------------------------------------------------------------
# 4. Diagnostics: linear probe R^2 and distractor noise sensitivity
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_representation(
    model: MiniJEPA,
    x_train: torch.Tensor,
    s_train: torch.Tensor,
    x_val: torch.Tensor,
    x_val_next: torch.Tensor,
    s_val: torch.Tensor,
    n_distractors: int = 16,
) -> dict[str, float]:
    """Measure latent prediction error, std(z), linear probe R^2, and noise sensitivity."""
    model.eval()
    z_train = model.encode(x_train)
    z_val = model.encode(x_val)
    z_val_next = model.encode(x_val_next)
    z_hat_next = model.predict(z_val)

    pred_mse = F.mse_loss(z_hat_next, z_val_next).item()
    z_std = z_val.std(dim=0, unbiased=False).mean().item()

    # Closed-form Ridge linear probe: z -> true physical state [sin(th), cos(th), omega/5]
    ones_tr = torch.ones(len(z_train), 1, device=z_train.device)
    ones_va = torch.ones(len(z_val), 1, device=z_val.device)
    a_tr = torch.cat([z_train, ones_tr], dim=1)
    a_va = torch.cat([z_val, ones_va], dim=1)

    ridge = 1e-3 * torch.eye(a_tr.shape[1], device=z_train.device)
    ridge[-1, -1] = 0.0  # do not regularize bias
    w = torch.linalg.solve(a_tr.T @ a_tr + ridge, a_tr.T @ s_train)
    s_pred = a_va @ w

    ss_res = (s_val - s_pred).pow(2).sum(dim=0)
    ss_tot = (s_val - s_val.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    r2 = (1.0 - ss_res / (ss_tot + 1e-8)).mean().item()

    # Sensitivity to resampling the 16 distractor channels (same physical state)
    x_val_resamp = x_val.clone()
    x_val_resamp[:, -n_distractors:] = torch.randn_like(x_val_resamp[:, -n_distractors:])
    z_val_resamp = model.encode(x_val_resamp)
    noise_drift = (z_val - z_val_resamp).norm(dim=1).mean().item()
    signal_scale = z_val.std(dim=0, unbiased=False).norm().item()
    noise_ratio = noise_drift / (signal_scale + 1e-8)

    return {
        "pred_mse": pred_mse,
        "z_std": z_std,
        "probe_r2": r2,
        "noise_ratio": noise_ratio,
    }


# ---------------------------------------------------------------------------
# 5. Training loop
# ---------------------------------------------------------------------------
def train_jepa(
    mode: str,
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[MiniJEPA, dict[str, list[float]]]:
    torch.manual_seed(seed)
    x_tr, x_tr_next, s_tr = [t.to(device) for t in train_data]
    x_va, x_va_next, s_va = [t.to(device) for t in val_data]

    n_samples = len(x_tr)
    model = MiniJEPA(obs_dim=x_tr.shape[1], latent_dim=6, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {
        "pred_mse": [],
        "z_std": [],
        "probe_r2": [],
        "noise_ratio": [],
    }

    print(f"\n=== Training mode: {mode.upper()} ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, xb_next = x_tr[idx], x_tr_next[idx]
            z_t = model.encode(xb)
            z_next = model.encode(xb_next)
            z_hat_next = model.predict(z_t)

            inv_loss = F.mse_loss(z_hat_next, z_next)
            if mode == "naive":
                loss = inv_loss
            elif mode == "vicreg":
                var_loss = vicreg_variance_loss(z_t) + vicreg_variance_loss(z_next)
                cov_loss = vicreg_covariance_loss(z_t) + vicreg_covariance_loss(z_next)
                loss = 25.0 * inv_loss + 25.0 * var_loss + 1.0 * cov_loss
            else:
                raise ValueError(f"Unknown mode: {mode}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        metrics = evaluate_representation(model, x_tr, s_tr, x_va, x_va_next, s_va)
        for k, v in metrics.items():
            history[k].append(v)

        if epoch in (1, 10, 20, 40, 80):
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"pred_mse={metrics['pred_mse']:.6f} | "
                f"z_std={metrics['z_std']:.4f} | "
                f"probe_R2={metrics['probe_r2']:.4f} | "
                f"noise_ratio={metrics['noise_ratio']:.4f}"
            )

    return model, history


# ---------------------------------------------------------------------------
# 6. Visualization
# ---------------------------------------------------------------------------
@torch.no_grad()
def project_pca_2d(z: torch.Tensor) -> np.ndarray:
    z_centered = z - z.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(z_centered, full_matrices=False)
    return (z_centered @ vh[:2].T).cpu().numpy()


def save_comparison_plot(
    hist_naive: dict[str, list[float]],
    hist_vicreg: dict[str, list[float]],
    model_naive: MiniJEPA,
    model_vicreg: MiniJEPA,
    x_val: torch.Tensor,
    theta_val: torch.Tensor,
    device: torch.device,
    out_path: Path,
) -> None:
    epochs = np.arange(1, len(hist_naive["pred_mse"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # 1. Latent prediction MSE (log scale)
    ax = axes[0, 0]
    ax.semilogy(epochs, hist_naive["pred_mse"], label="Naive JEPA", color="#d62728", lw=2)
    ax.semilogy(epochs, hist_vicreg["pred_mse"], label="VICReg JEPA", color="#1f77b4", lw=2)
    ax.set_title("Latent Prediction MSE (lower is deceptive when collapsed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (log scale)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Mean std(z)
    ax = axes[0, 1]
    ax.plot(epochs, hist_naive["z_std"], label="Naive JEPA (collapses -> 0)", color="#d62728", lw=2)
    ax.plot(epochs, hist_vicreg["z_std"], label="VICReg JEPA (stays ~ 1.0)", color="#1f77b4", lw=2)
    ax.axhline(1.0, color="gray", ls="--", alpha=0.6, label="Target gamma = 1.0")
    ax.set_title("Mean Latent Std(z) Across Dimensions")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean std(z)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Linear probe R^2 on true physical state
    ax = axes[1, 0]
    ax.plot(epochs, hist_naive["probe_r2"], label="Naive JEPA", color="#d62728", lw=2)
    ax.plot(epochs, hist_vicreg["probe_r2"], label="VICReg JEPA", color="#1f77b4", lw=2)
    ax.set_title("Linear Probe R^2 on True State [sin(th), cos(th), w]")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation R^2")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. 2D PCA of VICReg latent space colored by pendulum angle theta
    ax = axes[1, 1]
    z_vic = model_vicreg.encode(x_val.to(device))
    z_2d = project_pca_2d(z_vic)
    sc = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=theta_val.numpy(), cmap="twilight", s=8, alpha=0.75)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("True angle theta [rad]")
    ax.set_title("VICReg Latent Space (2D PCA)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Stage 1: Mini-JEPA Representation Collapse vs. VICReg", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison figure to: {out_path}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    x_tr, x_tr_next, s_tr, _ = generate_dataset(n_episodes=200, steps_per_ep=50, seed=0)
    x_va, x_va_next, s_va, theta_va = generate_dataset(n_episodes=40, steps_per_ep=50, seed=1)
    print(f"Dataset: train={len(x_tr)} transitions, val={len(x_va)} transitions, obs_dim={x_tr.shape[1]}")

    model_naive, hist_naive = train_jepa("naive", (x_tr, x_tr_next, s_tr), (x_va, x_va_next, s_va), device)
    model_vicreg, hist_vicreg = train_jepa("vicreg", (x_tr, x_tr_next, s_tr), (x_va, x_va_next, s_va), device)

    save_comparison_plot(
        hist_naive,
        hist_vicreg,
        model_naive,
        model_vicreg,
        x_va,
        theta_va,
        device,
        Path("outputs/stage1_collapse_vs_vicreg.png"),
    )


if __name__ == "__main__":
    main()
