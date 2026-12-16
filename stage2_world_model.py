"""Stage 2: Action-conditioned Mini-JEPA world model + CEM latent planning.

Demonstrates:
1. Action-conditioned latent dynamics P(z_t, u_t) -> z_hat_{t+1} trained with
   multi-step latent rollouts + VICReg on noisy observations (16 distractor channels).
2. Model Predictive Control via Cross-Entropy Method (CEM) purely in latent space:
   underactuated swing-up and upright stabilization of a nonlinear pendulum.
3. Closed-loop test under a sudden physical parameter shift (external load torque,
   higher gravity, higher damping): frozen world model vs. online predictor adaptation.
"""

import copy
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Controlled nonlinear pendulum environment with 16 distractor channels
# ---------------------------------------------------------------------------
@dataclass
class PendulumParams:
    dt: float = 0.05
    g_over_l: float = 9.81
    damping: float = 0.05
    load_torque: float = 0.0
    u_max: float = 6.0  # underactuated: u_max < g_over_l -> requires swing-up
    n_distractors: int = 16
    sensor_noise: float = 0.01


def pendulum_step_rk4(
    theta: np.ndarray,
    omega: np.ndarray,
    u: np.ndarray,
    p: PendulumParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance controlled pendulum (theta=0 down, theta=+-pi upright) by one RK4 step."""
    u_clipped = np.clip(u, -p.u_max, p.u_max)

    def deriv(th: np.ndarray, om: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return om, -p.g_over_l * np.sin(th) - p.damping * om + u_clipped + p.load_torque

    k1_th, k1_om = deriv(theta, omega)
    k2_th, k2_om = deriv(theta + 0.5 * p.dt * k1_th, omega + 0.5 * p.dt * k1_om)
    k3_th, k3_om = deriv(theta + 0.5 * p.dt * k2_th, omega + 0.5 * p.dt * k2_om)
    k4_th, k4_om = deriv(theta + p.dt * k3_th, omega + p.dt * k3_om)

    next_theta = theta + (p.dt / 6.0) * (k1_th + 2 * k2_th + 2 * k3_th + k4_th)
    next_omega = omega + (p.dt / 6.0) * (k1_om + 2 * k2_om + 2 * k3_om + k4_om)
    return next_theta, next_omega


def make_obs(
    theta: np.ndarray,
    omega: np.ndarray,
    rng: np.random.Generator,
    p: PendulumParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 19D noisy observation x_t and clean 3D state s_t (for diagnostics only)."""
    state = np.stack([np.sin(theta), np.cos(theta), omega / 5.0], axis=-1)
    signal = state + rng.normal(0.0, p.sensor_noise, size=state.shape)
    distractors = rng.normal(0.0, 1.0, size=(len(theta), p.n_distractors))
    obs = np.concatenate([signal, distractors], axis=-1)
    return obs.astype(np.float32), state.astype(np.float32)


def generate_trajectories(
    n_episodes: int,
    steps: int,
    p: PendulumParams,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate controlled trajectories: obs (E, T+1, D), actions (E, T, 1), states (E, T+1, 3)."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, size=n_episodes)
    omega = rng.uniform(-6.0, 6.0, size=n_episodes)

    # Mix piecewise-constant (PRBS-like) and smooth sinusoidal controls for rich excitation
    actions = np.zeros((n_episodes, steps), dtype=np.float32)
    t_grid = np.arange(steps) * p.dt
    for ep in range(n_episodes):
        if ep % 2 == 0:
            # Piecewise constant random holds (3..10 steps)
            t = 0
            while t < steps:
                hold = int(rng.integers(3, 11))
                val = rng.uniform(-p.u_max, p.u_max)
                actions[ep, t : min(t + hold, steps)] = val
                t += hold
        else:
            # Multi-sine excitation + small noise
            amp1, amp2 = rng.uniform(0.0, p.u_max * 0.7, size=2)
            freq1, freq2 = rng.uniform(0.3, 2.5, size=2)
            ph1, ph2 = rng.uniform(0.0, 2 * np.pi, size=2)
            u_seq = amp1 * np.sin(2 * np.pi * freq1 * t_grid + ph1) + amp2 * np.sin(
                2 * np.pi * freq2 * t_grid + ph2
            )
            u_seq += rng.normal(0.0, 0.5, size=steps)
            actions[ep] = np.clip(u_seq, -p.u_max, p.u_max)

    obs_seq = np.zeros((n_episodes, steps + 1, 3 + p.n_distractors), dtype=np.float32)
    state_seq = np.zeros((n_episodes, steps + 1, 3), dtype=np.float32)
    obs_seq[:, 0], state_seq[:, 0] = make_obs(theta, omega, rng, p)

    for t in range(steps):
        theta, omega = pendulum_step_rk4(theta, omega, actions[:, t], p)
        obs_seq[:, t + 1], state_seq[:, t + 1] = make_obs(theta, omega, rng, p)

    return (
        torch.from_numpy(obs_seq),
        torch.from_numpy(actions[:, :, None]),
        torch.from_numpy(state_seq),
    )


# ---------------------------------------------------------------------------
# 2. Action-conditioned Mini-JEPA + VICReg
# ---------------------------------------------------------------------------
class ActionJEPA(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 1,
        latent_dim: int = 6,
        hidden_dim: int = 96,
        u_max: float = 6.0,
    ) -> None:
        super().__init__()
        self.u_max = u_max
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.predictor_delta = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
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
        u_norm = u_eff / self.u_max
        z_next = z + self.predictor_delta(torch.cat([z, u_norm], dim=-1))
        return z_next if d_z is None else (z_next + d_z)


def vicreg_variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).mean()


def vicreg_covariance_loss(z: torch.Tensor) -> torch.Tensor:
    z_c = z - z.mean(dim=0, keepdim=True)
    n, d = z_c.shape
    cov = (z_c.T @ z_c) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / d


def train_world_model(
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    obs_va: torch.Tensor,
    act_va: torch.Tensor,
    state_tr: torch.Tensor,
    state_va: torch.Tensor,
    p: PendulumParams,
    device: torch.device,
    rollout_k: int = 5,
    epochs: int = 90,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[ActionJEPA, np.ndarray]:
    """Train ActionJEPA with K-step latent rollout consistency + VICReg."""
    torch.manual_seed(seed)
    obs_tr, act_tr = obs_tr.to(device), act_tr.to(device)
    obs_va, act_va = obs_va.to(device), act_va.to(device)
    state_tr, state_va = state_tr.to(device), state_va.to(device)

    n_ep, t_plus_1, obs_dim = obs_tr.shape
    max_start = t_plus_1 - rollout_k - 1

    model = ActionJEPA(obs_dim=obs_dim, latent_dim=6, hidden_dim=96, u_max=p.u_max).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-4)

    steps_per_epoch = 60
    print("=== Training Action-Conditioned Mini-JEPA (K=5 multi-step rollout) ===", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            ep_idx = torch.randint(0, n_ep, (batch_size,), device=device)
            t_idx = torch.randint(0, max_start + 1, (batch_size,), device=device)

            # Gather windows of length K+1 for observations and K for actions
            offsets_x = torch.arange(rollout_k + 1, device=device)
            offsets_u = torch.arange(rollout_k, device=device)
            x_win = obs_tr[ep_idx[:, None], t_idx[:, None] + offsets_x[None, :]]  # (B, K+1, D)
            u_win = act_tr[ep_idx[:, None], t_idx[:, None] + offsets_u[None, :]]  # (B, K, 1)

            z_true = model.encode(x_win)  # (B, K+1, latent_dim)

            # Open-loop K-step rollout inside latent space
            inv_loss = torch.zeros((), device=device)
            z_curr = z_true[:, 0]
            for k in range(rollout_k):
                z_curr = model.predict(z_curr, u_win[:, k])
                inv_loss = inv_loss + F.mse_loss(z_curr, z_true[:, k + 1])
            inv_loss = inv_loss / rollout_k

            z_flat = z_true.reshape(-1, z_true.shape[-1])
            var_loss = vicreg_variance_loss(z_flat)
            cov_loss = vicreg_covariance_loss(z_flat)

            loss = 25.0 * inv_loss + 25.0 * var_loss + 1.0 * cov_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        if epoch in (1, 30, 60, epochs):
            metrics = evaluate_world_model(model, obs_tr, state_tr, obs_va, act_va, state_va, horizon=20)
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"mse@1={metrics['mse_1']:.5f} | "
                f"mse@10={metrics['mse_10']:.5f} | "
                f"mse@20={metrics['mse_20']:.5f} | "
                f"z_std={metrics['z_std']:.3f} | "
                f"probe_R2={metrics['probe_r2']:.4f}",
                flush=True,
            )

    final_metrics = evaluate_world_model(model, obs_tr, state_tr, obs_va, act_va, state_va, horizon=25)
    return model, final_metrics["rollout_curve"]


@torch.no_grad()
def evaluate_world_model(
    model: ActionJEPA,
    obs_tr: torch.Tensor,
    state_tr: torch.Tensor,
    obs_va: torch.Tensor,
    act_va: torch.Tensor,
    state_va: torch.Tensor,
    horizon: int = 25,
) -> dict:
    model.eval()
    z_va = model.encode(obs_va)  # (E, T+1, d)

    # Open-loop rollout from t=0 over horizon steps
    z_curr = z_va[:, 0]
    curve = []
    for k in range(horizon):
        z_curr = model.predict(z_curr, act_va[:, k])
        curve.append(F.mse_loss(z_curr, z_va[:, k + 1]).item())

    # Linear probe R^2 on physical state
    z_tr_flat = model.encode(obs_tr[:, ::4].reshape(-1, obs_tr.shape[-1]))
    s_tr_flat = state_tr[:, ::4].reshape(-1, 3)
    z_va_flat = z_va.reshape(-1, z_va.shape[-1])
    s_va_flat = state_va.reshape(-1, 3)

    a_tr = torch.cat([z_tr_flat, torch.ones(len(z_tr_flat), 1, device=z_tr_flat.device)], dim=1)
    a_va = torch.cat([z_va_flat, torch.ones(len(z_va_flat), 1, device=z_va_flat.device)], dim=1)
    ridge = 1e-3 * torch.eye(a_tr.shape[1], device=a_tr.device)
    ridge[-1, -1] = 0.0
    w = torch.linalg.solve(a_tr.T @ a_tr + ridge, a_tr.T @ s_tr_flat)
    s_pred = a_va @ w
    ss_res = (s_va_flat - s_pred).pow(2).sum(dim=0)
    ss_tot = (s_va_flat - s_va_flat.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    r2 = (1.0 - ss_res / (ss_tot + 1e-8)).mean().item()

    return {
        "mse_1": curve[0],
        "mse_10": curve[min(9, horizon - 1)],
        "mse_20": curve[min(19, horizon - 1)],
        "z_std": z_va_flat.std(dim=0, unbiased=False).mean().item(),
        "probe_r2": r2,
        "rollout_curve": np.array(curve, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# 3. Latent-space CEM Planner (Receding-Horizon MPC)
# ---------------------------------------------------------------------------
class CEMPlanner:
    def __init__(
        self,
        u_max: float = 6.0,
        horizon: int = 20,
        n_samples: int = 384,
        n_elites: int = 32,
        n_iters: int = 5,
        action_cost: float = 0.004,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.u_max = u_max
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.action_cost = action_cost
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.mean = torch.zeros(self.horizon, 1, device=self.device)

    @torch.no_grad()
    def plan(
        self,
        model: ActionJEPA,
        z_init: torch.Tensor,
        z_goal: torch.Tensor,
        u_dist: torch.Tensor | None = None,
        d_z: torch.Tensor | None = None,
    ) -> float:
        """Optimize an action sequence purely in latent space and return u_0."""
        model.eval()
        mean = self.mean.clone()
        std = torch.full((self.horizon, 1), self.u_max * 0.65, device=self.device)

        # Emphasize later steps and terminal state so CEM discovers multi-step swing-up
        step_weights = torch.linspace(0.5, 2.0, self.horizon, device=self.device)
        step_weights[-1] = 6.0

        for _ in range(self.n_iters):
            noise = torch.randn(self.n_samples, self.horizon, 1, device=self.device)
            u_seq = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -self.u_max, self.u_max)
            # Always include the current mean sequence as one candidate
            u_seq[0] = torch.clamp(mean, -self.u_max, self.u_max)

            z = z_init.unsqueeze(0).expand(self.n_samples, -1)
            cost = torch.zeros(self.n_samples, device=self.device)
            for k in range(self.horizon):
                z = model.predict(z, u_seq[:, k], u_dist=u_dist, d_z=d_z)
                dist_sq = (z - z_goal.unsqueeze(0)).pow(2).sum(dim=-1)
                ctrl_sq = (u_seq[:, k, 0] / self.u_max).pow(2)
                cost = cost + step_weights[k] * dist_sq + self.action_cost * ctrl_sq

            elite_idx = torch.topk(cost, k=self.n_elites, largest=False).indices
            elites = u_seq[elite_idx]
            mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
            std = torch.clamp(elites.std(dim=0, unbiased=False), min=0.15)

        u_best = float(torch.clamp(mean[0, 0], -self.u_max, self.u_max).item())
        # Warm-start next MPC step by shifting the planned sequence left by 1
        self.mean[:-1] = mean[1:]
        self.mean[-1] = 0.0
        return u_best


# ---------------------------------------------------------------------------
# 4. Closed-loop control + sudden physics shift + online predictor adaptation
# ---------------------------------------------------------------------------
def upright_error_deg(theta: float) -> float:
    """Angular distance from upright (theta = +-pi) in degrees, range [0, 180]."""
    diff = np.arctan2(np.sin(theta - np.pi), np.cos(theta - np.pi))
    return float(np.degrees(np.abs(diff)))


def run_closed_loop_episode(
    base_model: ActionJEPA,
    z_goal: torch.Tensor,
    nominal_p: PendulumParams,
    shifted_p: PendulumParams,
    device: torch.device,
    adapt_online: bool,
    total_steps: int = 220,
    shift_step: int = 110,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Run closed-loop CEM control with a physical parameter shift at shift_step."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = copy.deepcopy(base_model).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # Low-dimensional online disturbance observer (7 scalars vs. 10k network weights):
    # - u_dist: equivalent input disturbance torque (identifies external load / bias)
    # - d_z: small latent residual offset (offset-free MPC in latent space)
    u_dist = nn.Parameter(torch.zeros(1, device=device))
    d_z = nn.Parameter(torch.zeros(z_goal.shape[0], device=device))
    adapt_opt = torch.optim.Adam([{"params": [u_dist], "lr": 0.35}, {"params": [d_z], "lr": 0.005}])
    replay_buffer: deque[tuple[torch.Tensor, float, torch.Tensor]] = deque(maxlen=16)

    planner = CEMPlanner(u_max=nominal_p.u_max, horizon=20, device=device)

    theta = np.array([0.05], dtype=np.float64)  # start at bottom (near theta = 0)
    omega = np.array([0.0], dtype=np.float64)

    err_hist = np.zeros(total_steps, dtype=np.float32)
    u_hist = np.zeros(total_steps, dtype=np.float32)
    pred_err_hist = np.zeros(total_steps, dtype=np.float32)
    u_dist_hist = np.zeros(total_steps, dtype=np.float32)

    obs_np, _ = make_obs(theta, omega, rng, nominal_p)
    with torch.no_grad():
        z_t = model.encode(torch.from_numpy(obs_np).to(device))[0]

    for step in range(total_steps):
        p_curr = nominal_p if step < shift_step else shifted_p
        err_hist[step] = upright_error_deg(theta[0])
        u_dist_hist[step] = float(u_dist.item()) if adapt_online else 0.0

        # Plan action u_t in latent space using adapted disturbance estimates
        u_dist_use = u_dist.detach() if adapt_online else None
        d_z_use = d_z.detach() if adapt_online else None
        u_t = planner.plan(model, z_t, z_goal, u_dist=u_dist_use, d_z=d_z_use)
        u_hist[step] = u_t

        # Predict next latent state before applying u_t (surprise / prediction error)
        with torch.no_grad():
            u_tensor = torch.tensor([u_t], dtype=torch.float32, device=device)
            z_pred = model.predict(z_t, u_tensor, u_dist=u_dist_use, d_z=d_z_use)

        # Step true physical plant
        theta, omega = pendulum_step_rk4(theta, omega, np.array([u_t]), p_curr)
        obs_next_np, _ = make_obs(theta, omega, rng, p_curr)
        with torch.no_grad():
            z_next = model.encode(torch.from_numpy(obs_next_np).to(device))[0]
            pred_err_hist[step] = (z_next - z_pred).norm().item()

        replay_buffer.append((z_t.detach(), u_t, z_next.detach()))

        # Online adaptation: identify (u_dist, d_z) on the sliding window of recent transitions
        if adapt_online and len(replay_buffer) >= 4:
            z_b = torch.stack([item[0] for item in replay_buffer])
            u_b = torch.tensor([[item[1]] for item in replay_buffer], dtype=torch.float32, device=device)
            z_next_b = torch.stack([item[2] for item in replay_buffer])

            for _ in range(6):
                z_hat_b = model.predict(z_b, u_b, u_dist=u_dist, d_z=d_z)
                # Explain mismatch primarily via input disturbance u_dist; keep d_z as tiny residual
                loss = F.mse_loss(z_hat_b, z_next_b) + 0.5 * d_z.pow(2).mean()
                adapt_opt.zero_grad()
                loss.backward()
                adapt_opt.step()

        z_t = z_next

    return {
        "upright_err_deg": err_hist,
        "u": u_hist,
        "pred_err": pred_err_hist,
        "u_dist": u_dist_hist,
    }


# ---------------------------------------------------------------------------
# 5. Plotting
# ---------------------------------------------------------------------------
def save_stage2_plot(
    res_frozen: dict[str, np.ndarray],
    res_adapt: dict[str, np.ndarray],
    rollout_curve: np.ndarray,
    dt: float,
    shift_step: int,
    out_path: Path,
) -> None:
    t = np.arange(len(res_frozen["u"])) * dt
    t_shift = shift_step * dt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Upright angular error
    ax = axes[0, 0]
    ax.plot(t, res_frozen["upright_err_deg"], label="Frozen JEPA + CEM", color="#d62728", lw=2)
    ax.plot(t, res_adapt["upright_err_deg"], label="Adaptive JEPA + CEM", color="#1f77b4", lw=2)
    ax.axvline(t_shift, color="black", ls="--", alpha=0.7, label="Physics shift")
    ax.set_title("Swing-Up & Upright Error (0 deg = upright)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Angle error from upright [deg]")
    ax.set_ylim(-5, 185)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Control torque u(t)
    ax = axes[0, 1]
    ax.plot(t, res_frozen["u"], label="Frozen JEPA + CEM", color="#d62728", lw=1.6, alpha=0.85)
    ax.plot(t, res_adapt["u"], label="Adaptive JEPA + CEM", color="#1f77b4", lw=1.6)
    ax.axvline(t_shift, color="black", ls="--", alpha=0.7, label="Physics shift")
    ax.axhline(-2.5, color="green", ls=":", alpha=0.7, label="Torque needed to cancel load")
    ax.set_title("Applied Control Torque u(t)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Torque u [N*m]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Identified disturbance torque + latent prediction error
    ax = axes[1, 0]
    true_load = np.where(t < t_shift, 0.0, 2.5)
    ax.plot(t, true_load, color="black", ls="--", lw=1.8, label="True external load torque")
    ax.plot(t, res_adapt["u_dist"], color="#1f77b4", lw=2, label="JEPA-estimated u_dist")
    ax.set_title("Online Disturbance Identification in Latent Space")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Disturbance torque [N*m]")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Open-loop rollout consistency on validation set
    ax = axes[1, 1]
    horizons = np.arange(1, len(rollout_curve) + 1)
    ax.plot(horizons, rollout_curve, color="#2ca02c", lw=2, marker="o", ms=3)
    ax.set_title("Open-Loop Latent Rollout Consistency (Validation)")
    ax.set_xlabel("Rollout horizon k [steps]")
    ax.set_ylabel("Latent MSE")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Stage 2: Action-Conditioned Mini-JEPA + CEM Planning & Physics Shift Adaptation",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Stage 2 figure to: {out_path}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    nominal_p = PendulumParams()
    shifted_p = PendulumParams(
        g_over_l=12.0,     # +22% gravity / heavier load
        damping=0.35,      # 7x higher friction
        load_torque=2.5,   # sudden constant external disturbance torque
    )

    obs_tr, act_tr, state_tr = generate_trajectories(n_episodes=400, steps=60, p=nominal_p, seed=0)
    obs_va, act_va, state_va = generate_trajectories(n_episodes=80, steps=40, p=nominal_p, seed=1)
    print(
        f"Dataset: train={obs_tr.shape[0]} eps x {act_tr.shape[1]} steps, "
        f"obs_dim={obs_tr.shape[-1]} (3 signal + {nominal_p.n_distractors} noise)",
        flush=True,
    )

    model, rollout_curve = train_world_model(
        obs_tr, act_tr, obs_va, act_va, state_tr, state_va, nominal_p, device
    )

    # Encode upright goal (theta=pi, omega=0) directly from noisy observations
    rng_goal = np.random.default_rng(999)
    goal_obs_np, _ = make_obs(
        np.full(64, np.pi), np.zeros(64), rng_goal, nominal_p
    )
    with torch.no_grad():
        z_goal = model.encode(torch.from_numpy(goal_obs_np).to(device)).mean(dim=0)

    print("\n=== Running Closed-Loop Swing-Up + Sudden Physics Shift (t=5.5s) ===", flush=True)
    shift_step = 110
    res_frozen = run_closed_loop_episode(
        model, z_goal, nominal_p, shifted_p, device, adapt_online=False, shift_step=shift_step
    )
    res_adapt = run_closed_loop_episode(
        model, z_goal, nominal_p, shifted_p, device, adapt_online=True, shift_step=shift_step
    )

    # Summarize steady-state performance before (steps 70..110) and after shift (steps 150..220)
    for name, res in [("Frozen JEPA + CEM", res_frozen), ("Adaptive JEPA + CEM", res_adapt)]:
        pre_err = res["upright_err_deg"][70:shift_step].mean()
        post_err = res["upright_err_deg"][150:].mean()
        post_pred = res["pred_err"][150:].mean()
        est_load = res["u_dist"][150:].mean()
        print(
            f"{name:22s} | pre-shift err={pre_err:5.1f} deg | "
            f"post-shift err={post_err:5.1f} deg | latent err={post_pred:.4f} | "
            f"est_load={est_load:+.2f} N*m (true=+2.50)",
            flush=True,
        )

    save_stage2_plot(
        res_frozen,
        res_adapt,
        rollout_curve,
        nominal_p.dt,
        shift_step,
        Path("outputs/stage2_planning_adaptation.png"),
    )


if __name__ == "__main__":
    main()
