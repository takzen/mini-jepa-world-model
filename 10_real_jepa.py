"""Lesson 10: Mini-JEPA World Model running live on real ATxmega256A3BU hardware (HIL).

Pipeline on the real desk plant (COM7, 20 Hz, zero external parts):
  1. Collect 300 real transitions (15 s) by exciting the onboard LCD backlight PWM (PE4)
     and reading 6 real 12-bit ADC channels (PA0 light via 16x PGA, PA1 NTC, PA2 RC, PA4..6)
     plus 12 distractor noise channels (18D total observation).
  2. Train ActionJEPA (VICReg + 3-step latent rollout) on the captured real data (~5 s on GPU).
  3. Evaluate linear probe R^2 (did JEPA discover PA0 light without labels?) and rollout error.
  4. Run live closed-loop CEM MPC + online latent disturbance observer on the physical board,
     tracking changing brightness setpoints purely in latent space z!
"""

import importlib.util
from collections import deque
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_lesson9():
    spec = importlib.util.spec_from_file_location("l9", "09_xmega_link.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class RealActionJEPA(nn.Module):
    def __init__(self, obs_dim: int = 18, latent_dim: int = 4, hidden: int = 64) -> None:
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
        u_norm: torch.Tensor,
        u_dist: torch.Tensor | None = None,
        d_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u_eff = u_norm if u_dist is None else (u_norm + u_dist)
        z_next = z + self.predictor_delta(torch.cat([z, u_eff], dim=-1))
        return z_next if d_z is None else (z_next + d_z)


def build_obs_18d(adc_raw: np.ndarray, mean6: np.ndarray, std6: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normalize 6 real ADC channels and append 12 unpredictable distractor noise channels."""
    real6 = (adc_raw - mean6) / (std6 + 1e-6)
    noise12 = rng.normal(0.0, 1.0, size=12).astype(np.float32)
    return np.concatenate([real6, noise12]).astype(np.float32)


def collect_real_data(plant, n_steps: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Excite real LCD backlight with steps + ramps + sines and capture 6D raw ADC trajectory."""
    rng = np.random.default_rng(seed)
    pwms = np.zeros(n_steps, dtype=np.float32)

    # First 50 steps: explicit min/max calibration holds (0 and 255)
    pwms[0:25] = 0.0
    pwms[25:50] = 255.0
    # Remaining steps: random holds + smooth sine sweeps for rich excitation
    t = 50
    while t < n_steps:
        if rng.random() < 0.65:
            hold = int(rng.integers(5, 16))
            pwms[t : min(t + hold, n_steps)] = rng.uniform(0.0, 255.0)
            t += hold
        else:
            seg = min(30, n_steps - t)
            ph = rng.uniform(0, 2 * np.pi)
            pwms[t : t + seg] = 127.5 + 127.5 * np.sin(np.linspace(0, 2 * np.pi, seg) + ph)
            t += seg

    adc_seq = np.zeros((n_steps + 1, 6), dtype=np.float32)
    adc_seq[0] = plant.step(0)

    print(f"=== Phase 1: Collecting {n_steps} real transitions from {plant.port} (~{n_steps * plant.dt:.0f} s) ===", flush=True)
    for k in range(n_steps):
        adc_seq[k + 1] = plant.step(int(round(pwms[k])))
        if (k + 1) % 75 == 0:
            print(f"  captured {k + 1:3d}/{n_steps} | pwm={pwms[k]:5.1f} | PA0_light={adc_seq[k + 1, 0]:6.1f}", flush=True)

    return adc_seq, pwms


def train_real_jepa(
    obs_seq: np.ndarray,
    u_norm_seq: np.ndarray,
    device: torch.device,
    rollout_k: int = 3,
    epochs: int = 160,
) -> tuple[RealActionJEPA, float, float]:
    """Train RealActionJEPA on captured hardware trajectory with VICReg + K-step rollout."""
    torch.manual_seed(42)
    obs_t = torch.from_numpy(obs_seq).to(device)      # (T+1, 18)
    u_t = torch.from_numpy(u_norm_seq[:, None]).to(device)  # (T, 1)

    split = int(len(u_t) * 0.8)
    obs_tr, u_tr = obs_t[: split + 1], u_t[:split]
    obs_va, u_va = obs_t[split:], u_t[split:]

    model = RealActionJEPA(obs_dim=obs_seq.shape[1], latent_dim=4, hidden=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)

    max_start = len(u_tr) - rollout_k
    off_x = torch.arange(rollout_k + 1, device=device)
    off_u = torch.arange(rollout_k, device=device)

    print(f"\n=== Phase 2: Training Mini-JEPA on real ATxmega data ({device}) ===", flush=True)
    t0 = time.perf_counter()
    for _ in range(epochs):
        starts = torch.randint(0, max_start + 1, (128,), device=device)
        x_win = obs_tr[starts[:, None] + off_x[None, :]]  # (B, K+1, 18)
        u_win = u_tr[starts[:, None] + off_u[None, :]]    # (B, K, 1)

        z_true = model.encode(x_win)
        inv = torch.zeros((), device=device)
        z_cur = z_true[:, 0]
        for k in range(rollout_k):
            z_cur = model.predict(z_cur, u_win[:, k])
            inv = inv + F.mse_loss(z_cur, z_true[:, k + 1])
        inv = inv / rollout_k

        z_flat = z_true.reshape(-1, z_true.shape[-1])
        std = torch.sqrt(z_flat.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        zc = z_flat - z_flat.mean(dim=0, keepdim=True)
        cov_m = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_loss = (cov_m - torch.diag(torch.diag(cov_m))).pow(2).sum() / z_flat.shape[1]

        loss = 25.0 * inv + 25.0 * var_loss + 1.0 * cov_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    # Evaluate linear probe R^2 on PA0 (column 0 of obs) & 1-step val MSE
    with torch.no_grad():
        z_tr = model.encode(obs_tr)
        z_va = model.encode(obs_va)
        a_tr = torch.cat([z_tr, torch.ones(len(z_tr), 1, device=device)], dim=1)
        a_va = torch.cat([z_va, torch.ones(len(z_va), 1, device=device)], dim=1)
        reg = 1e-2 * torch.eye(a_tr.shape[1], device=device)
        reg[-1, -1] = 0.0
        w = torch.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ obs_tr[:, :1])
        y_pred = a_va @ w
        y_true = obs_va[:, :1]
        ss_res = (y_true - y_pred).pow(2).sum()
        ss_tot = (y_true - y_true.mean()).pow(2).sum()
        probe_r2 = float((1.0 - ss_res / (ss_tot + 1e-8)).item())

        z_hat_va = model.predict(z_va[:-1], u_va)
        val_mse = float(F.mse_loss(z_hat_va, z_va[1:]).item())

    elapsed = time.perf_counter() - t0
    print(f"Trained in {elapsed:.1f}s | Val 1-step latent MSE = {val_mse:.4f} | Linear Probe R^2 on PA0 light = {probe_r2:.4f}", flush=True)
    return model, probe_r2, val_mse


@torch.no_grad()
def plan_cem_real(
    model: RealActionJEPA,
    z_init: torch.Tensor,
    z_goal: torch.Tensor,
    u_dist: torch.Tensor,
    d_z: torch.Tensor,
    prev_u: float,
    horizon: int = 6,
    n_samples: int = 192,
    n_elites: int = 24,
    n_iters: int = 4,
) -> float:
    """Fast receding-horizon CEM in 4D latent space (runs in ~1.5 ms on RTX 4060)."""
    device = z_init.device
    mean = torch.full((horizon, 1), prev_u, device=device)
    std = torch.full((horizon, 1), 0.45, device=device)

    for _ in range(n_iters):
        noise = torch.randn(n_samples, horizon, 1, device=device)
        u_seq = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -1.0, 1.0)
        u_seq[0] = torch.clamp(mean, -1.0, 1.0)

        z = z_init.unsqueeze(0).expand(n_samples, -1)
        cost = torch.zeros(n_samples, device=device)
        u_prev_vec = torch.full((n_samples,), prev_u, device=device)
        for k in range(horizon):
            z = model.predict(z, u_seq[:, k], u_dist=u_dist, d_z=d_z)
            dist_sq = (z - z_goal.unsqueeze(0)).pow(2).sum(dim=-1)
            smooth = (u_seq[:, k, 0] - u_prev_vec).pow(2)
            cost = cost + dist_sq + 0.03 * smooth
            u_prev_vec = u_seq[:, k, 0]

        elites = u_seq[torch.topk(cost, k=n_elites, largest=False).indices]
        mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
        std = torch.clamp(elites.std(dim=0, unbiased=False), min=0.05)

    return float(torch.clamp(mean[0, 0], -1.0, 1.0).item())


def encode_goal_light(
    model: RealActionJEPA,
    target_light_raw: float,
    mean6: np.ndarray,
    std6: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Build latent goal z_goal corresponding to a desired PA0 light level."""
    rng = np.random.default_rng(777)
    adc_template = mean6.copy()
    adc_template[0] = target_light_raw
    samples = np.stack([build_obs_18d(adc_template, mean6, std6, rng) for _ in range(64)])
    with torch.no_grad():
        return model.encode(torch.from_numpy(samples).to(device)).mean(dim=0)


def main() -> None:
    l9 = load_lesson9()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plant = l9.XmegaPlant(dt=0.05)

    try:
        # Phase 1: Real hardware data collection
        adc_seq, pwms = collect_real_data(plant, n_steps=300, seed=0)
        mean6 = adc_seq.mean(axis=0)
        std6 = np.maximum(adc_seq.std(axis=0), 1.0)
        light_min = float(np.median(adc_seq[5:25, 0]))
        light_max = float(np.median(adc_seq[30:50, 0]))
        print(f"Real PA0 range -> dark(PWM=0): {light_min:.1f} | bright(PWM=255): {light_max:.1f} | span: {light_max - light_min:+.1f}", flush=True)

        rng_obs = np.random.default_rng(42)
        obs_seq = np.stack([build_obs_18d(row, mean6, std6, rng_obs) for row in adc_seq])
        u_norm_seq = (pwms / 127.5) - 1.0  # [-1, +1]

        # Phase 2: Train Mini-JEPA on real hardware transitions
        model, probe_r2, val_mse = train_real_jepa(obs_seq, u_norm_seq, device)
        for p in model.parameters():
            p.requires_grad_(False)

        # Quick 1s baseline check right before closed-loop (adapts to current room ambient light)
        dark_now = float(np.median([plant.step(0)[0] for _ in range(8)]))
        bright_now = float(np.median([plant.step(255)[0] for _ in range(8)]))
        span_now = max(bright_now - dark_now, 20.0)
        print(f"Pre-control ambient check -> dark={dark_now:.1f} | bright={bright_now:.1f} | span={span_now:+.1f}", flush=True)

        # Phase 3: Live closed-loop control on ATxmega (240 steps = 12 s)
        # Setpoint jumps: 20% -> 85% -> 35% -> 75% of current achievable optical span
        setpoints_frac = [0.20] * 60 + [0.85] * 60 + [0.35] * 60 + [0.75] * 60
        setpoints_raw = [dark_now + f * span_now for f in setpoints_frac]
        goal_cache = {
            f: encode_goal_light(model, dark_now + f * span_now, mean6, std6, device)
            for f in sorted(set(setpoints_frac))
        }

        # Online low-dimensional disturbance observer (bounded, handles ambient light drift / hand shadow)
        u_dist = nn.Parameter(torch.zeros(1, device=device))
        d_z = nn.Parameter(torch.zeros(4, device=device))
        adapt_opt = torch.optim.Adam([{"params": [u_dist], "lr": 0.03}, {"params": [d_z], "lr": 0.005}])
        buf: deque[tuple[torch.Tensor, float, torch.Tensor]] = deque(maxlen=12)

        print("\n=== Phase 3: LIVE Closed-Loop Mini-JEPA Control on ATxmega (12 s) ===", flush=True)
        print(" time | target PA0 | actual PA0 | PWM | u_dist")

        adc_cur = plant.step(0)
        obs_cur = build_obs_18d(adc_cur, mean6, std6, rng_obs)
        with torch.no_grad():
            z_t = model.encode(torch.from_numpy(obs_cur).to(device))

        u_prev = -1.0
        log_t, log_sp, log_y, log_pwm, log_ud = [], [], [], [], []

        for step, (sp_f, sp_raw) in enumerate(zip(setpoints_frac, setpoints_raw)):
            z_goal = goal_cache[sp_f]
            u_norm = plan_cem_real(model, z_t, z_goal, u_dist.detach(), d_z.detach(), u_prev)
            pwm = int(np.clip(round((u_norm + 1.0) * 127.5), 0, 255))

            adc_next = plant.step(pwm)
            obs_next = build_obs_18d(adc_next, mean6, std6, rng_obs)
            with torch.no_grad():
                z_next = model.encode(torch.from_numpy(obs_next).to(device))

            buf.append((z_t.detach(), u_norm, z_next.detach()))
            if len(buf) >= 4:
                z_b = torch.stack([b[0] for b in buf])
                u_b = torch.tensor([[b[1]] for b in buf], dtype=torch.float32, device=device)
                zn_b = torch.stack([b[2] for b in buf])
                for _ in range(3):
                    z_hat = model.predict(z_b, u_b, u_dist=u_dist, d_z=d_z)
                    loss = F.mse_loss(z_hat, zn_b) + 0.5 * d_z.pow(2).mean() + 0.05 * u_dist.pow(2).mean()
                    adapt_opt.zero_grad()
                    loss.backward()
                    adapt_opt.step()
                    with torch.no_grad():
                        u_dist.clamp_(-1.2, 1.2)

            t_sec = step * plant.dt
            log_t.append(t_sec)
            log_sp.append(sp_raw)
            log_y.append(float(adc_next[0]))
            log_pwm.append(pwm)
            log_ud.append(float(u_dist.item()))

            if step % 20 == 0:
                print(
                    f" {t_sec:4.1f}s |   {sp_raw:6.1f}   |   {adc_next[0]:6.1f}   | {pwm:3d} | {u_dist.item():+.3f}",
                    flush=True,
                )

            z_t = z_next
            u_prev = u_norm

        mae = float(np.mean(np.abs(np.array(log_y) - np.array(log_sp))))
        mae_pct = 100.0 * mae / span_now
        print(f"\nLIVE HIL tracking MAE = {mae:.1f} ADC counts ({mae_pct:.1f}% of full optical span)", flush=True)

        out = Path("outputs/l10_real_hil.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "adc_collect": adc_seq,
                "pwm_collect": pwms,
                "light_min": dark_now,
                "light_max": bright_now,
                "probe_r2": probe_r2,
                "val_mse": val_mse,
                "t": np.array(log_t, dtype=np.float32),
                "sp": np.array(log_sp, dtype=np.float32),
                "y": np.array(log_y, dtype=np.float32),
                "pwm": np.array(log_pwm, dtype=np.int32),
                "u_dist": np.array(log_ud, dtype=np.float32),
                "mae": mae,
                "mae_pct": mae_pct,
            },
            out,
        )
        print(f"Saved real hardware session to {out}", flush=True)
    finally:
        plant.close()


if __name__ == "__main__":
    main()
