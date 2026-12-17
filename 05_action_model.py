"""Lesson 5: Action-conditioned JEPA P(z_t, u_t) & multi-step rollout training (K=1 vs K=5).

Goal: teach the world model how motor torque u_t changes the latent state, and see
why multi-step rollout loss (K=5) keeps 20-step open-loop predictions accurate for planning.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 0.05
U_MAX = 6.0  # underactuated: weaker than gravity (g/l = 9.81)


def pendulum_rk4(
    theta: np.ndarray,
    omega: np.ndarray,
    u: np.ndarray,
    g_over_l: float = 9.81,
    damping: float = 0.05,
    load_torque: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One RK4 integration step of the controlled nonlinear pendulum."""
    u = np.clip(u, -U_MAX, U_MAX)

    def deriv(th: np.ndarray, om: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return om, -g_over_l * np.sin(th) - damping * om + u + load_torque

    k1t, k1o = deriv(theta, omega)
    k2t, k2o = deriv(theta + 0.5 * DT * k1t, omega + 0.5 * DT * k1o)
    k3t, k3o = deriv(theta + 0.5 * DT * k2t, omega + 0.5 * DT * k2o)
    k4t, k4o = deriv(theta + DT * k3t, omega + DT * k3o)
    return (
        theta + (DT / 6.0) * (k1t + 2 * k2t + 2 * k3t + k4t),
        omega + (DT / 6.0) * (k1o + 2 * k2o + 2 * k3o + k4o),
    )


def make_obs(theta: np.ndarray, omega: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build 19D observation (3 physical channels + 16 noise channels) and clean 3D state."""
    state = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1)
    sig = state + rng.normal(0.0, 0.01, size=state.shape)
    noise = rng.normal(0.0, 1.0, size=(len(theta), 16))
    return np.concatenate([sig, noise], axis=-1).astype(np.float32), state.astype(np.float32)


def make_trajectories(n_episodes: int, steps: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate controlled episodes: obs (E, T+1, 19), actions (E, T, 1), states (E, T+1, 3)."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(-np.pi, np.pi, size=n_episodes)
    om = rng.uniform(-6.0, 6.0, size=n_episodes)

    actions = np.zeros((n_episodes, steps), dtype=np.float32)
    t_grid = np.arange(steps) * DT
    for ep in range(n_episodes):
        if ep % 2 == 0:
            t = 0
            while t < steps:
                hold = int(rng.integers(3, 11))
                actions[ep, t : min(t + hold, steps)] = rng.uniform(-U_MAX, U_MAX)
                t += hold
        else:
            a1, a2 = rng.uniform(0.0, U_MAX * 0.7, size=2)
            f1, f2 = rng.uniform(0.3, 2.5, size=2)
            p1, p2 = rng.uniform(0.0, 2 * np.pi, size=2)
            u_seq = a1 * np.sin(2 * np.pi * f1 * t_grid + p1) + a2 * np.sin(2 * np.pi * f2 * t_grid + p2)
            actions[ep] = np.clip(u_seq + rng.normal(0.0, 0.5, size=steps), -U_MAX, U_MAX)

    obs = np.zeros((n_episodes, steps + 1, 19), dtype=np.float32)
    states = np.zeros((n_episodes, steps + 1, 3), dtype=np.float32)
    obs[:, 0], states[:, 0] = make_obs(th, om, rng)
    for t in range(steps):
        th, om = pendulum_rk4(th, om, actions[:, t])
        obs[:, t + 1], states[:, t + 1] = make_obs(th, om, rng)

    return torch.from_numpy(obs), torch.from_numpy(actions[:, :, None]), torch.from_numpy(states)


class ActionJEPA(nn.Module):
    def __init__(self, obs_dim: int = 19, latent_dim: int = 6, hidden: int = 96) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim)
        )
        self.predictor_delta = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        u_dist: torch.Tensor | None = None,
        d_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u_eff = u if u_dist is None else (u + u_dist)
        z_next = z + self.predictor_delta(torch.cat([z, u_eff / U_MAX], dim=-1))
        return z_next if d_z is None else (z_next + d_z)


def vicreg_loss(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var = F.relu(1.0 - std).mean()
    zc = z - z.mean(dim=0, keepdim=True)
    cov_m = (zc.T @ zc) / max(len(zc) - 1, 1)
    cov = (cov_m - torch.diag(torch.diag(cov_m))).pow(2).sum() / z.shape[1]
    return var, cov


def train_action_jepa(
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    rollout_k: int,
    device: torch.device,
    epochs: int = 80,
) -> ActionJEPA:
    torch.manual_seed(42)
    model = ActionJEPA().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)

    n_ep, t_len, _ = obs_tr.shape
    max_t = t_len - rollout_k - 1
    off_x = torch.arange(rollout_k + 1, device=device)
    off_u = torch.arange(rollout_k, device=device)

    for _ in range(epochs):
        for _ in range(55):
            ep = torch.randint(0, n_ep, (256,), device=device)
            t0 = torch.randint(0, max_t + 1, (256,), device=device)
            x_win = obs_tr[ep[:, None], t0[:, None] + off_x[None, :]]
            u_win = act_tr[ep[:, None], t0[:, None] + off_u[None, :]]

            z_true = model.encode(x_win)
            inv = torch.zeros((), device=device)
            z_cur = z_true[:, 0]
            for k in range(rollout_k):
                z_cur = model.predict(z_cur, u_win[:, k])
                inv = inv + F.mse_loss(z_cur, z_true[:, k + 1])
            inv = inv / rollout_k

            var, cov = vicreg_loss(z_true.reshape(-1, z_true.shape[-1]))
            loss = 25.0 * inv + 25.0 * var + 1.0 * cov
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def rollout_mse_curve(model: ActionJEPA, obs_va: torch.Tensor, act_va: torch.Tensor, horizon: int = 25) -> np.ndarray:
    model.eval()
    z_va = model.encode(obs_va)
    z_cur = z_va[:, 0]
    errs = []
    for k in range(horizon):
        z_cur = model.predict(z_cur, act_va[:, k])
        errs.append(F.mse_loss(z_cur, z_va[:, k + 1]).item())
    return np.array(errs, dtype=np.float32)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs_tr, act_tr, _ = [t.to(device) for t in make_trajectories(400, 60, seed=0)]
    obs_va, act_va, _ = [t.to(device) for t in make_trajectories(80, 40, seed=1)]

    m1 = train_action_jepa(obs_tr, act_tr, rollout_k=1, device=device)
    m5 = train_action_jepa(obs_tr, act_tr, rollout_k=5, device=device)

    c1 = rollout_mse_curve(m1, obs_va, act_va, horizon=25)
    c5 = rollout_mse_curve(m5, obs_va, act_va, horizon=25)

    print("model      | mse@1   | mse@5   | mse@10  | mse@20  | mse@25")
    for name, c in [("K=1 (1-st)", c1), ("K=5 (5-st)", c5)]:
        print(f"{name} | {c[0]:.5f} | {c[4]:.5f} | {c[9]:.5f} | {c[19]:.5f} | {c[24]:.5f}")

    # Cache K=5 model locally for fast reuse in Lessons 6 & 7
    out = Path("outputs/l5_action_jepa.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"k1": m1.state_dict(), "k5": m5.state_dict(), "c1": c1, "c5": c5}, out)
    print(f"Saved trained models to {out}")
