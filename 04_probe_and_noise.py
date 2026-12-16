"""Lesson 4: Linear probing & noise immunity test (Naive JEPA vs. VICReg JEPA).

Goal: prove what actually lives inside the 4D latent vector z_t:
1. Linear probe R^2: can a simple linear map recover true [sin(theta), cos(theta), omega/5]?
2. Noise resampling test: if we replace all 16 noise channels while keeping the pendulum
   still, how much does z_t move?
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_dataset(n_episodes: int, steps: int = 40, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return noisy pairs (x_t, x_{t+1}) and clean physical states s_t (used ONLY for probing)."""
    rng = np.random.default_rng(seed)
    x_t_all, x_next_all, s_t_all = [], [], []
    dt = 0.05

    for _ in range(n_episodes):
        th = rng.uniform(-np.pi, np.pi)
        om = rng.uniform(-4.0, 4.0)
        for _ in range(steps):
            s_t = np.array([np.sin(th), np.cos(th), om / 5.0])
            obs_t = np.concatenate([s_t, rng.normal(0, 1, 16)])
            om = om + (-9.81 * np.sin(th) - 0.05 * om) * dt
            th = th + om * dt
            obs_next = np.concatenate([[np.sin(th), np.cos(th), om / 5.0], rng.normal(0, 1, 16)])
            x_t_all.append(obs_t)
            x_next_all.append(obs_next)
            s_t_all.append(s_t)

    return (
        torch.tensor(np.array(x_t_all), dtype=torch.float32),
        torch.tensor(np.array(x_next_all), dtype=torch.float32),
        torch.tensor(np.array(s_t_all), dtype=torch.float32),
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
        return z_t, z_next, z_t + self.predictor(z_t)


def train_model(use_vicreg: bool, x_t: torch.Tensor, x_next: torch.Tensor, epochs: int = 60) -> MiniJEPA:
    torch.manual_seed(0)
    model = MiniJEPA().to(x_t.device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for _ in range(epochs):
        perm = torch.randperm(len(x_t), device=x_t.device)
        for i in range(0, len(x_t), 256):
            idx = perm[i : i + 256]
            z_t, z_n, z_hat = model(x_t[idx], x_next[idx])
            loss = F.mse_loss(z_hat, z_n)
            if use_vicreg:
                std_t = torch.sqrt(z_t.var(dim=0, unbiased=False) + 1e-4)
                std_n = torch.sqrt(z_n.var(dim=0, unbiased=False) + 1e-4)
                var_loss = F.relu(1.0 - std_t).mean() + F.relu(1.0 - std_n).mean()

                def cov_loss(z: torch.Tensor) -> torch.Tensor:
                    zc = z - z.mean(dim=0, keepdim=True)
                    c = (zc.T @ zc) / max(len(zc) - 1, 1)
                    return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]

                loss = 25.0 * loss + 25.0 * var_loss + (cov_loss(z_t) + cov_loss(z_n))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate_probe_and_noise(
    model: MiniJEPA,
    x_tr: torch.Tensor,
    s_tr: torch.Tensor,
    x_va: torch.Tensor,
    s_va: torch.Tensor,
) -> tuple[float, float, float]:
    """Fit a linear probe z -> s on train set; return (val R^2, z_std, noise_sensitivity)."""
    z_tr = model.encoder(x_tr)
    z_va = model.encoder(x_va)

    # Closed-form Ridge regression: [z, 1] * W = s
    a_tr = torch.cat([z_tr, torch.ones(len(z_tr), 1, device=z_tr.device)], dim=1)
    a_va = torch.cat([z_va, torch.ones(len(z_va), 1, device=z_va.device)], dim=1)
    reg = 1e-3 * torch.eye(a_tr.shape[1], device=z_tr.device)
    reg[-1, -1] = 0.0
    w = torch.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ s_tr)
    s_pred = a_va @ w

    ss_res = (s_va - s_pred).pow(2).sum(dim=0)
    ss_tot = (s_va - s_va.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    r2 = (1.0 - ss_res / (ss_tot + 1e-8)).mean().item()

    # Replace ONLY the 16 noise channels (same physical pendulum state!)
    x_va_noisy = x_va.clone()
    x_va_noisy[:, 3:] = torch.randn_like(x_va_noisy[:, 3:])
    z_va_noisy = model.encoder(x_va_noisy)

    drift = (z_va - z_va_noisy).norm(dim=1).mean().item()
    scale = z_va.std(dim=0, unbiased=False).norm().item()
    return r2, z_va.std(dim=0, unbiased=False).mean().item(), drift / (scale + 1e-8)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr, x_tr_next, s_tr = [t.to(device) for t in make_dataset(160, seed=0)]
    x_va, _, s_va = [t.to(device) for t in make_dataset(40, seed=1)]

    naive = train_model(False, x_tr, x_tr_next)
    vicreg = train_model(True, x_tr, x_tr_next)

    print("model       | std(z) | linear probe R^2 | noise sensitivity (lower = cleaner)")
    for name, m in [("Naive JEPA ", naive), ("VICReg JEPA", vicreg)]:
        r2, z_std, noise_ratio = evaluate_probe_and_noise(m, x_tr, s_tr, x_va, s_va)
        print(f"{name} | {z_std:.4f} |      {r2:6.4f}      |        {noise_ratio:.4f}")
