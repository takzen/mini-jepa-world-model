"""Lesson 3: Fixing representation collapse with VICReg (Variance + Covariance).

Goal: add just two small regularization terms (10 lines of PyTorch) to Lesson 2
so std(z) stays near 1.0 and the encoder cannot cheat with a constant vector.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_pairs(n_episodes: int = 160, steps: int = 40, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate pairs (x_t, x_{t+1}) from random pendulum swings + 16 noise channels."""
    rng = np.random.default_rng(seed)
    x_t_all, x_next_all = [], []
    dt = 0.05

    for _ in range(n_episodes):
        th = rng.uniform(-np.pi, np.pi)
        om = rng.uniform(-4.0, 4.0)
        for _ in range(steps):
            obs_t = np.concatenate([[np.sin(th), np.cos(th), om / 5.0], rng.normal(0, 1, 16)])
            om = om + (-9.81 * np.sin(th) - 0.05 * om) * dt
            th = th + om * dt
            obs_next = np.concatenate([[np.sin(th), np.cos(th), om / 5.0], rng.normal(0, 1, 16)])
            x_t_all.append(obs_t)
            x_next_all.append(obs_next)

    return (
        torch.tensor(np.array(x_t_all), dtype=torch.float32),
        torch.tensor(np.array(x_next_all), dtype=torch.float32),
    )


class MiniJEPA(nn.Module):
    def __init__(self, obs_dim: int = 19, latent_dim: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, latent_dim)
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.SiLU(), nn.Linear(64, latent_dim)
        )

    def forward(self, x_t: torch.Tensor, x_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_t = self.encoder(x_t)
        z_next = self.encoder(x_next)
        z_hat_next = z_t + self.predictor(z_t)
        return z_t, z_next, z_hat_next


def variance_loss(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """Keep std >= target_std on every latent dimension (blocks collapse to a point)."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Push off-diagonal covariance toward 0 (blocks duplicate latent channels)."""
    z_c = z - z.mean(dim=0, keepdim=True)
    cov = (z_c.T @ z_c) / max(len(z_c) - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / z.shape[1]


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t, x_next = make_pairs()
    x_t, x_next = x_t.to(device), x_next.to(device)

    model = MiniJEPA().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    print("epoch | pred_mse | std(z) (target ~1.0) | off-diag cov")
    for epoch in range(1, 61):
        perm = torch.randperm(len(x_t), device=device)
        for i in range(0, len(x_t), 256):
            idx = perm[i : i + 256]
            z_t, z_n, z_hat = model(x_t[idx], x_next[idx])

            inv = F.mse_loss(z_hat, z_n)
            var = variance_loss(z_t) + variance_loss(z_n)
            cov = covariance_loss(z_t) + covariance_loss(z_n)
            loss = 25.0 * inv + 25.0 * var + 1.0 * cov

            opt.zero_grad()
            loss.backward()
            opt.step()

        if epoch in (1, 5, 10, 20, 40, 60):
            with torch.no_grad():
                z_all, z_n_all, z_hat_all = model(x_t, x_next)
                mse = F.mse_loss(z_hat_all, z_n_all).item()
                z_std = z_all.std(dim=0, unbiased=False).mean().item()
                z_cov = covariance_loss(z_all).item()
                print(f"  {epoch:02d}  | {mse:.6f} |        {z_std:.4f}        |   {z_cov:.5f}")
