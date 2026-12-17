"""Lesson 8: Honest Benchmark — PID vs. Input-Space MSE Decoder vs. Mini-JEPA.

Environment:
    Underactuated 2D pendulum (u_max = 6.0 < g/l = 9.81) observed through a high-noise
    67D vector: 3 physical channels + 64 heavy noise channels (std = 2.0).

Comparison (same capacity 6D latent space, same training budget, same CEM planner):
    1. Classical PID controller (given direct noisy angle/velocity, tuned for upright balance).
    2. Decoder-MSE World Model (Encoder + Predictor + Decoder trained to reconstruct next x_{t+1}).
    3. Mini-JEPA World Model (Encoder + Predictor + VICReg, no decoder).

Metrics:
    - Linear probe R^2 on true physical state [sin(theta), cos(theta), omega/5]
    - Noise sensitivity (resampling the 64 distractor channels)
    - Open-loop rollout consistency (angle error in deg at 10, 20, 30 steps without sensors)
    - Closed-loop control (swing-up from bottom + sudden +3.2 N*m load shift at t=5.5s,
      plus a fair near-upright start test for PID)
"""

import copy
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 0.05
U_MAX = 6.0
N_NOISE = 64
NOISE_STD = 2.0
OBS_DIM = 3 + N_NOISE


def pendulum_rk4(
    theta: np.ndarray,
    omega: np.ndarray,
    u: np.ndarray,
    g_over_l: float = 9.81,
    damping: float = 0.05,
    load_torque: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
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
    state = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1)
    sig = state + rng.normal(0.0, 0.015, size=state.shape)
    noise = rng.normal(0.0, NOISE_STD, size=(len(theta), N_NOISE))
    return np.concatenate([sig, noise], axis=-1).astype(np.float32), state.astype(np.float32)


def make_trajectories(n_episodes: int, steps: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    obs = np.zeros((n_episodes, steps + 1, OBS_DIM), dtype=np.float32)
    states = np.zeros((n_episodes, steps + 1, 3), dtype=np.float32)
    obs[:, 0], states[:, 0] = make_obs(th, om, rng)
    for t in range(steps):
        th, om = pendulum_rk4(th, om, actions[:, t])
        obs[:, t + 1], states[:, t + 1] = make_obs(th, om, rng)

    return torch.from_numpy(obs), torch.from_numpy(actions[:, :, None]), torch.from_numpy(states)


# ---------------------------------------------------------------------------
# Models: identical 6D latent capacity (Decoder-MSE vs. Mini-JEPA)
# ---------------------------------------------------------------------------
class WorldModelBase(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, latent_dim: int = 6, hidden: int = 96, with_decoder: bool = False) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim)
        )
        self.predictor_delta = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim)
        )
        self.decoder = (
            nn.Sequential(
                nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, obs_dim)
            )
            if with_decoder
            else None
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


def train_world_model(
    mode: str,
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    device: torch.device,
    rollout_k: int = 5,
    epochs: int = 90,
) -> WorldModelBase:
    torch.manual_seed(42)
    model = WorldModelBase(with_decoder=(mode == "decoder_mse")).to(device)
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

            if mode == "jepa":
                z_true = model.encode(x_win)
                inv = torch.zeros((), device=device)
                z_cur = z_true[:, 0]
                for k in range(rollout_k):
                    z_cur = model.predict(z_cur, u_win[:, k])
                    inv = inv + F.mse_loss(z_cur, z_true[:, k + 1])
                inv = inv / rollout_k
                var, cov = vicreg_loss(z_true.reshape(-1, z_true.shape[-1]))
                loss = 25.0 * inv + 25.0 * var + 1.0 * cov
            elif mode == "decoder_mse":
                assert model.decoder is not None
                z_cur = model.encode(x_win[:, 0])
                # Reconstruct current input x_0 + predict future raw inputs x_1..x_K
                loss = F.mse_loss(model.decoder(z_cur), x_win[:, 0])
                for k in range(rollout_k):
                    z_cur = model.predict(z_cur, u_win[:, k])
                    loss = loss + F.mse_loss(model.decoder(z_cur), x_win[:, k + 1])
                loss = loss / (rollout_k + 1)
            else:
                raise ValueError(mode)

            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Diagnostics: linear probe R^2, noise sensitivity, rollout consistency (10/20/30 steps)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_probe(z_tr: torch.Tensor, s_tr: torch.Tensor) -> torch.Tensor:
    a = torch.cat([z_tr, torch.ones(len(z_tr), 1, device=z_tr.device)], dim=1)
    reg = 1e-3 * torch.eye(a.shape[1], device=z_tr.device)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(a.T @ a + reg, a.T @ s_tr)


@torch.no_grad()
def evaluate_diagnostics(
    model: WorldModelBase,
    obs_tr: torch.Tensor,
    state_tr: torch.Tensor,
    obs_va: torch.Tensor,
    act_va: torch.Tensor,
    state_va: torch.Tensor,
    horizon: int = 30,
) -> dict:
    model.eval()
    z_tr_flat = model.encode(obs_tr[:, ::4].reshape(-1, OBS_DIM))
    s_tr_flat = state_tr[:, ::4].reshape(-1, 3)
    w_probe = fit_probe(z_tr_flat, s_tr_flat)

    z_va = model.encode(obs_va)
    z_va_flat = z_va.reshape(-1, z_va.shape[-1])
    s_va_flat = state_va.reshape(-1, 3)

    a_va = torch.cat([z_va_flat, torch.ones(len(z_va_flat), 1, device=z_va.device)], dim=1)
    s_pred = a_va @ w_probe
    ss_res = (s_va_flat - s_pred).pow(2).sum(dim=0)
    ss_tot = (s_va_flat - s_va_flat.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    probe_r2 = float((1.0 - ss_res / (ss_tot + 1e-8)).mean().item())

    # Noise sensitivity when resampling all 64 noise channels
    obs_resamp = obs_va[:, 0].clone()
    obs_resamp[:, 3:] = torch.randn_like(obs_resamp[:, 3:]) * NOISE_STD
    z0 = z_va[:, 0]
    z0_resamp = model.encode(obs_resamp)
    noise_sens = float((z0 - z0_resamp).norm(dim=1).mean().item() / (z_va_flat.std(dim=0).norm().item() + 1e-8))

    # Open-loop rollout consistency in physical angle error [deg] (via frozen linear probe)
    z_cur = z_va[:, 0]
    rollout_deg = []
    for k in range(horizon):
        z_cur = model.predict(z_cur, act_va[:, k])
        a_k = torch.cat([z_cur, torch.ones(len(z_cur), 1, device=z_cur.device)], dim=1)
        s_hat = a_k @ w_probe
        th_hat = torch.atan2(s_hat[:, 0], s_hat[:, 1])
        th_true = torch.atan2(state_va[:, k + 1, 0], state_va[:, k + 1, 1])
        ang_diff = torch.atan2(torch.sin(th_hat - th_true), torch.cos(th_hat - th_true)).abs()
        rollout_deg.append(float(torch.rad2deg(ang_diff).mean().item()))

    return {
        "w_probe": w_probe,
        "probe_r2": probe_r2,
        "noise_sens": noise_sens,
        "rollout_deg": np.array(rollout_deg, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Controllers: Classical PID vs. Latent CEM MPC
# ---------------------------------------------------------------------------
def upright_error_deg(theta: float) -> float:
    return float(np.degrees(np.abs(np.arctan2(np.sin(theta - np.pi), np.cos(theta - np.pi)))))


def run_pid_episode(
    init_theta: float = 0.05,
    total_steps: int = 220,
    shift_step: int = 110,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Classical PID with direct access to the 3 noisy physical channels (oracle channel selection)."""
    rng = np.random.default_rng(seed)
    th, om = np.array([init_theta]), np.array([0.0])
    integral = 0.0
    kp, ki, kd = 18.0, 6.0, 5.5

    thetas, errs, us = [], [], []
    for step in range(total_steps):
        shifted = step >= shift_step
        obs_np, _ = make_obs(th, om, rng)
        # PID reads noisy [sin(th), cos(th), omega/5] directly (unlike neural models which get all 67D)
        th_meas = float(np.arctan2(obs_np[0, 0], obs_np[0, 1]))
        om_meas = float(obs_np[0, 2] * 5.0)
        err_rad = float(np.arctan2(np.sin(np.pi - th_meas), np.cos(np.pi - th_meas)))

        # Anti-windup integral
        if abs(err_rad) < 0.7:
            integral = float(np.clip(integral + err_rad * DT, -1.5, 1.5))
        u_t = float(np.clip(kp * err_rad + ki * integral - kd * om_meas, -U_MAX, U_MAX))

        thetas.append(float(th[0]))
        errs.append(upright_error_deg(th[0]))
        us.append(u_t)

        th, om = pendulum_rk4(
            th,
            om,
            np.array([u_t]),
            g_over_l=12.0 if shifted else 9.81,
            damping=0.35 if shifted else 0.05,
            load_torque=3.2 if shifted else 0.0,
        )
    return {
        "theta": np.array(thetas, dtype=np.float32),
        "err_deg": np.array(errs, dtype=np.float32),
        "u": np.array(us, dtype=np.float32),
    }


class CEMPlanner:
    def __init__(self, horizon: int = 20, n_samples: int = 384, n_elites: int = 32, n_iters: int = 5, device=None) -> None:
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.device = device
        self.mean = torch.zeros(horizon, 1, device=device)

    @torch.no_grad()
    def plan(self, model: WorldModelBase, z_init: torch.Tensor, z_goal: torch.Tensor, u_dist=None, d_z=None) -> float:
        mean = self.mean.clone()
        std = torch.full((self.horizon, 1), U_MAX * 0.65, device=self.device)
        weights = torch.linspace(0.5, 2.0, self.horizon, device=self.device)
        weights[-1] = 6.0

        for _ in range(self.n_iters):
            noise = torch.randn(self.n_samples, self.horizon, 1, device=self.device)
            u_seq = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -U_MAX, U_MAX)
            u_seq[0] = torch.clamp(mean, -U_MAX, U_MAX)

            z = z_init.unsqueeze(0).expand(self.n_samples, -1)
            cost = torch.zeros(self.n_samples, device=self.device)
            for k in range(self.horizon):
                z = model.predict(z, u_seq[:, k], u_dist=u_dist, d_z=d_z)
                dist_sq = (z - z_goal.unsqueeze(0)).pow(2).sum(dim=-1)
                cost = cost + weights[k] * dist_sq + 0.004 * (u_seq[:, k, 0] / U_MAX).pow(2)

            elites = u_seq[torch.topk(cost, k=self.n_elites, largest=False).indices]
            mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
            std = torch.clamp(elites.std(dim=0, unbiased=False), min=0.15)

        u0 = float(torch.clamp(mean[0, 0], -U_MAX, U_MAX).item())
        self.mean[:-1] = mean[1:]
        self.mean[-1] = 0.0
        return u0


def run_cem_episode(
    base_model: WorldModelBase,
    device: torch.device,
    adapt_online: bool = True,
    init_theta: float = 0.05,
    total_steps: int = 220,
    shift_step: int = 110,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = copy.deepcopy(base_model).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rng_g = np.random.default_rng(999)
    goal_obs, _ = make_obs(np.full(64, np.pi), np.zeros(64), rng_g)
    with torch.no_grad():
        z_goal = model.encode(torch.from_numpy(goal_obs).to(device)).mean(dim=0)

    u_dist = nn.Parameter(torch.zeros(1, device=device))
    d_z = nn.Parameter(torch.zeros(z_goal.shape[0], device=device))
    opt = torch.optim.Adam([{"params": [u_dist], "lr": 0.35}, {"params": [d_z], "lr": 0.005}])
    buf: deque[tuple[torch.Tensor, float, torch.Tensor]] = deque(maxlen=16)

    planner = CEMPlanner(horizon=20, device=device)
    th, om = np.array([init_theta]), np.array([0.0])
    obs_np, _ = make_obs(th, om, rng)
    with torch.no_grad():
        z_t = model.encode(torch.from_numpy(obs_np).to(device))[0]

    thetas, errs, us = [], [], []
    for step in range(total_steps):
        shifted = step >= shift_step
        thetas.append(float(th[0]))
        errs.append(upright_error_deg(th[0]))

        ud_use = u_dist.detach() if adapt_online else None
        dz_use = d_z.detach() if adapt_online else None
        u_t = planner.plan(model, z_t, z_goal, u_dist=ud_use, d_z=dz_use)
        us.append(u_t)

        th, om = pendulum_rk4(
            th,
            om,
            np.array([u_t]),
            g_over_l=12.0 if shifted else 9.81,
            damping=0.35 if shifted else 0.05,
            load_torque=3.2 if shifted else 0.0,
        )
        obs_next, _ = make_obs(th, om, rng)
        with torch.no_grad():
            z_next = model.encode(torch.from_numpy(obs_next).to(device))[0]

        buf.append((z_t.detach(), u_t, z_next.detach()))
        if adapt_online and len(buf) >= 4:
            z_b = torch.stack([b[0] for b in buf])
            u_b = torch.tensor([[b[1]] for b in buf], dtype=torch.float32, device=device)
            zn_b = torch.stack([b[2] for b in buf])
            for _ in range(6):
                z_hat = model.predict(z_b, u_b, u_dist=u_dist, d_z=d_z)
                loss = F.mse_loss(z_hat, zn_b) + 0.5 * d_z.pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        z_t = z_next

    return {
        "theta": np.array(thetas, dtype=np.float32),
        "err_deg": np.array(errs, dtype=np.float32),
        "u": np.array(us, dtype=np.float32),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmark on {device} | obs_dim={OBS_DIM} (3 physics + {N_NOISE} noise channels, std={NOISE_STD})", flush=True)

    obs_tr, act_tr, state_tr = [t.to(device) for t in make_trajectories(400, 60, seed=0)]
    obs_va, act_va, state_va = [t.to(device) for t in make_trajectories(80, 40, seed=1)]

    m_dec = train_world_model("decoder_mse", obs_tr, act_tr, device)
    m_jepa = train_world_model("jepa", obs_tr, act_tr, device)

    d_dec = evaluate_diagnostics(m_dec, obs_tr, state_tr, obs_va, act_va, state_va, horizon=30)
    d_jepa = evaluate_diagnostics(m_jepa, obs_tr, state_tr, obs_va, act_va, state_va, horizon=30)

    print("\n--- Representation & Open-Loop Rollout Diagnostics ---")
    print("model       | probe R^2 | noise sens | err@10 [deg] | err@20 [deg] | err@30 [deg]")
    for name, d in [("Decoder-MSE", d_dec), ("Mini-JEPA  ", d_jepa)]:
        rc = d["rollout_deg"]
        print(
            f"{name} |  {d['probe_r2']:7.4f}  |   {d['noise_sens']:6.4f}   | "
            f"   {rc[9]:6.1f}    |    {rc[19]:6.1f}    |    {rc[29]:6.1f}"
        )

    # Control test 1: Full swing-up from bottom (180 deg) + +3.2 N*m shift at t=5.5s
    pid_full = run_pid_episode(init_theta=0.05)
    dec_full = run_cem_episode(m_dec, device, adapt_online=True, init_theta=0.05)
    jepa_full = run_cem_episode(m_jepa, device, adapt_online=True, init_theta=0.05)

    # Control test 2 (fair local test for PID): start near upright (15 deg off) + shift
    pid_near = run_pid_episode(init_theta=np.pi - np.radians(15.0))

    print("\n--- Closed-Loop Control (Swing-Up from 180 deg + +3.2 N*m Physics Shift) ---")
    print("controller        | pre-shift err | post-shift err")
    for name, r in [
        ("PID (from bottom) ", pid_full),
        ("PID (from 15 deg) ", pid_near),
        ("Decoder-MSE + CEM ", dec_full),
        ("Mini-JEPA + CEM   ", jepa_full),
    ]:
        print(f"{name} |   {r['err_deg'][70:110].mean():6.1f} deg  |   {r['err_deg'][150:].mean():6.1f} deg")

    out = Path("outputs/l8_benchmark.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dec_state": m_dec.state_dict(),
            "jepa_state": m_jepa.state_dict(),
            "d_dec": {k: v for k, v in d_dec.items() if k != "w_probe"},
            "d_jepa": {k: v for k, v in d_jepa.items() if k != "w_probe"},
            "pid_full": pid_full,
            "pid_near": pid_near,
            "dec_full": dec_full,
            "jepa_full": jepa_full,
        },
        out,
    )
    print(f"\nSaved benchmark results to {out}", flush=True)
