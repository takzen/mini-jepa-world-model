"""Generate visual assets (GIF, PNG plots) and an interactive HTML visualization page.

Outputs:
    - assets/stage1_collapse_vs_vicreg.png
    - assets/stage2_planning_adaptation.png
    - assets/stage2_demo.gif
    - docs/index.html (self-contained interactive canvas dashboard)
"""

import copy
import json
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import stage1_jepa as s1
import stage2_world_model as s2


# ---------------------------------------------------------------------------
# Helpers: linear probe for visualizing what latent vectors z represent
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_linear_probe(z_train: torch.Tensor, s_train: torch.Tensor) -> torch.Tensor:
    """Fit Ridge linear map [z, 1] -> [sin(theta), cos(theta), omega/5]."""
    ones = torch.ones(len(z_train), 1, device=z_train.device)
    a = torch.cat([z_train, ones], dim=1)
    ridge = 1e-3 * torch.eye(a.shape[1], device=z_train.device)
    ridge[-1, -1] = 0.0
    return torch.linalg.solve(a.T @ a + ridge, a.T @ s_train)


@torch.no_grad()
def decode_theta_with_probe(z: torch.Tensor, w_probe: torch.Tensor) -> np.ndarray:
    """Project latent vector(s) z -> estimated pendulum angle theta via linear probe."""
    orig_1d = z.ndim == 1
    if orig_1d:
        z = z.unsqueeze(0)
    ones = torch.ones(len(z), 1, device=z.device)
    s_hat = torch.cat([z, ones], dim=1) @ w_probe
    theta_hat = torch.atan2(s_hat[:, 0], s_hat[:, 1]).cpu().numpy()
    return float(theta_hat[0]) if orig_1d else theta_hat


# ---------------------------------------------------------------------------
# 1. Stage 1 data export (live noise filter comparison)
# ---------------------------------------------------------------------------
def collect_stage1_visual_data(
    device: torch.device,
    cache_path: Path,
) -> dict:
    x_tr, x_tr_next, s_tr, _ = s1.generate_dataset(n_episodes=200, steps_per_ep=50, seed=0)
    x_va, x_va_next, s_va, theta_va = s1.generate_dataset(n_episodes=40, steps_per_ep=50, seed=1)

    if cache_path.exists():
        ckpt = torch.load(cache_path, map_location=device, weights_only=False)
        model_naive = s1.MiniJEPA(obs_dim=x_tr.shape[1], latent_dim=6, hidden_dim=64).to(device)
        model_vicreg = s1.MiniJEPA(obs_dim=x_tr.shape[1], latent_dim=6, hidden_dim=64).to(device)
        model_naive.load_state_dict(ckpt["naive"])
        model_vicreg.load_state_dict(ckpt["vicreg"])
        hist_naive = ckpt["hist_naive"]
        hist_vicreg = ckpt["hist_vicreg"]
        print(f"Loaded cached Stage 1 models from {cache_path}", flush=True)
    else:
        model_naive, hist_naive = s1.train_jepa(
            "naive", (x_tr, x_tr_next, s_tr), (x_va, x_va_next, s_va), device, epochs=80
        )
        model_vicreg, hist_vicreg = s1.train_jepa(
            "vicreg", (x_tr, x_tr_next, s_tr), (x_va, x_va_next, s_va), device, epochs=80
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "naive": model_naive.state_dict(),
                "vicreg": model_vicreg.state_dict(),
                "hist_naive": hist_naive,
                "hist_vicreg": hist_vicreg,
            },
            cache_path,
        )

    s1.save_comparison_plot(
        hist_naive,
        hist_vicreg,
        model_naive,
        model_vicreg,
        x_va,
        theta_va,
        device,
        Path("assets/stage1_collapse_vs_vicreg.png"),
    )

    # Fit linear probes on training set (for visualizing what each encoder actually knows)
    with torch.no_grad():
        w_naive = fit_linear_probe(model_naive.encode(x_tr.to(device)), s_tr.to(device))
        w_vicreg = fit_linear_probe(model_vicreg.encode(x_tr.to(device)), s_tr.to(device))

    # Roll out a single 120-step free pendulum trajectory with 16 noise channels
    rng = np.random.default_rng(7)
    theta = np.array([2.2], dtype=np.float64)
    omega = np.array([0.0], dtype=np.float64)
    frames = []
    for _ in range(120):
        obs_np, _ = s1.make_observations(theta, omega, rng, n_distractors=16)
        obs_t = torch.from_numpy(obs_np).to(device)
        with torch.no_grad():
            zn = model_naive.encode(obs_t)[0]
            zv = model_vicreg.encode(obs_t)[0]
            th_n = decode_theta_with_probe(zn, w_naive)
            th_v = decode_theta_with_probe(zv, w_vicreg)
        frames.append(
            {
                "theta": round(float(theta[0]), 4),
                "obs": [round(float(v), 3) for v in obs_np[0]],
                "z_naive": [round(float(v), 4) for v in zn.cpu().tolist()],
                "z_vicreg": [round(float(v), 3) for v in zv.cpu().tolist()],
                "theta_naive": round(float(th_n), 4),
                "theta_vicreg": round(float(th_v), 4),
            }
        )
        theta, omega = s1.pendulum_step_rk4(theta, omega)

    return {
        "dt": 0.05,
        "frames": frames,
        "metrics": {
            "naive_r2": round(float(hist_naive["probe_r2"][-1]), 3),
            "vicreg_r2": round(float(hist_vicreg["probe_r2"][-1]), 3),
            "naive_std": round(float(hist_naive["z_std"][-1]), 4),
            "vicreg_std": round(float(hist_vicreg["z_std"][-1]), 3),
            "naive_noise": round(float(hist_naive["noise_ratio"][-1]), 2),
            "vicreg_noise": round(float(hist_vicreg["noise_ratio"][-1]), 3),
        },
    }


# ---------------------------------------------------------------------------
# 2. Stage 2 data export (closed-loop swing-up + planned imagination rollout)
# ---------------------------------------------------------------------------
def run_visual_episode(
    base_model: s2.ActionJEPA,
    z_goal: torch.Tensor,
    w_probe: torch.Tensor,
    nominal_p: s2.PendulumParams,
    shifted_p: s2.PendulumParams,
    device: torch.device,
    adapt_online: bool,
    total_steps: int = 220,
    shift_step: int = 110,
    seed: int = 123,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Run closed-loop CEM episode and record full physical + imagined trajectory."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = copy.deepcopy(base_model).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    u_dist = nn.Parameter(torch.zeros(1, device=device))
    d_z = nn.Parameter(torch.zeros(z_goal.shape[0], device=device))
    adapt_opt = torch.optim.Adam([{"params": [u_dist], "lr": 0.35}, {"params": [d_z], "lr": 0.005}])
    replay_buffer: deque[tuple[torch.Tensor, float, torch.Tensor]] = deque(maxlen=16)

    planner = s2.CEMPlanner(u_max=nominal_p.u_max, horizon=20, device=device)

    theta = np.array([0.05], dtype=np.float64)
    omega = np.array([0.0], dtype=np.float64)

    err_hist = np.zeros(total_steps, dtype=np.float32)
    u_hist = np.zeros(total_steps, dtype=np.float32)
    pred_err_hist = np.zeros(total_steps, dtype=np.float32)
    u_dist_hist = np.zeros(total_steps, dtype=np.float32)
    frames: list[dict] = []

    obs_np, _ = s2.make_obs(theta, omega, rng, nominal_p)
    with torch.no_grad():
        z_t = model.encode(torch.from_numpy(obs_np).to(device))[0]

    for step in range(total_steps):
        p_curr = nominal_p if step < shift_step else shifted_p
        err_deg = s2.upright_error_deg(theta[0])
        err_hist[step] = err_deg
        u_dist_val = float(u_dist.item()) if adapt_online else 0.0
        u_dist_hist[step] = u_dist_val

        u_dist_use = u_dist.detach() if adapt_online else None
        d_z_use = d_z.detach() if adapt_online else None
        u_t = planner.plan(model, z_t, z_goal, u_dist=u_dist_use, d_z=d_z_use)
        u_hist[step] = u_t

        # Record the planner's imagined 15-step future trajectory in latent space -> decoded angle
        with torch.no_grad():
            z_imag = z_t
            imagined_thetas = []
            # planner.mean was shifted left by 1, so reconstruct [u_t, mean[0], ..., mean[13]]
            u_plan = [u_t] + [float(v) for v in planner.mean[:14, 0].cpu().tolist()]
            for u_k in u_plan:
                u_ten = torch.tensor([u_k], dtype=torch.float32, device=device)
                z_imag = model.predict(z_imag, u_ten, u_dist=u_dist_use, d_z=d_z_use)
                imagined_thetas.append(round(float(decode_theta_with_probe(z_imag, w_probe)), 3))

            u_tensor = torch.tensor([u_t], dtype=torch.float32, device=device)
            z_pred = model.predict(z_t, u_tensor, u_dist=u_dist_use, d_z=d_z_use)

        frames.append(
            {
                "theta": round(float(theta[0]), 4),
                "u": round(float(u_t), 3),
                "err_deg": round(float(err_deg), 2),
                "u_dist": round(float(u_dist_val), 3),
                "true_load": round(float(p_curr.load_torque), 2),
                "imagined": imagined_thetas,
            }
        )

        theta, omega = s2.pendulum_step_rk4(theta, omega, np.array([u_t]), p_curr)
        obs_next_np, _ = s2.make_obs(theta, omega, rng, p_curr)
        with torch.no_grad():
            z_next = model.encode(torch.from_numpy(obs_next_np).to(device))[0]
            pred_err_hist[step] = (z_next - z_pred).norm().item()

        replay_buffer.append((z_t.detach(), u_t, z_next.detach()))

        if adapt_online and len(replay_buffer) >= 4:
            z_b = torch.stack([item[0] for item in replay_buffer])
            u_b = torch.tensor([[item[1]] for item in replay_buffer], dtype=torch.float32, device=device)
            z_next_b = torch.stack([item[2] for item in replay_buffer])
            for _ in range(6):
                z_hat_b = model.predict(z_b, u_b, u_dist=u_dist, d_z=d_z)
                loss = F.mse_loss(z_hat_b, z_next_b) + 0.5 * d_z.pow(2).mean()
                adapt_opt.zero_grad()
                loss.backward()
                adapt_opt.step()

        z_t = z_next

    summary = {
        "upright_err_deg": err_hist,
        "u": u_hist,
        "pred_err": pred_err_hist,
        "u_dist": u_dist_hist,
    }
    return summary, frames


def collect_stage2_visual_data(
    device: torch.device,
    cache_path: Path,
) -> tuple[dict, dict, dict, np.ndarray]:
    nominal_p = s2.PendulumParams()
    shifted_p = s2.PendulumParams(g_over_l=12.0, damping=0.35, load_torque=2.5)

    obs_tr, act_tr, state_tr = s2.generate_trajectories(n_episodes=400, steps=60, p=nominal_p, seed=0)
    obs_va, act_va, state_va = s2.generate_trajectories(n_episodes=80, steps=40, p=nominal_p, seed=1)

    if cache_path.exists():
        ckpt = torch.load(cache_path, map_location=device, weights_only=False)
        model = s2.ActionJEPA(
            obs_dim=obs_tr.shape[-1], latent_dim=6, hidden_dim=96, u_max=nominal_p.u_max
        ).to(device)
        model.load_state_dict(ckpt["model"])
        rollout_curve = ckpt["rollout_curve"]
        print(f"Loaded cached Stage 2 model from {cache_path}", flush=True)
    else:
        model, rollout_curve = s2.train_world_model(
            obs_tr, act_tr, obs_va, act_va, state_tr, state_va, nominal_p, device
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "rollout_curve": rollout_curve}, cache_path)

    with torch.no_grad():
        z_tr_flat = model.encode(obs_tr[:, ::4].reshape(-1, obs_tr.shape[-1]).to(device))
        s_tr_flat = state_tr[:, ::4].reshape(-1, 3).to(device)
        w_probe = fit_linear_probe(z_tr_flat, s_tr_flat)

        rng_goal = np.random.default_rng(999)
        goal_obs_np, _ = s2.make_obs(np.full(64, np.pi), np.zeros(64), rng_goal, nominal_p)
        z_goal = model.encode(torch.from_numpy(goal_obs_np).to(device)).mean(dim=0)

    shift_step = 110
    res_frozen, frames_frozen = run_visual_episode(
        model, z_goal, w_probe, nominal_p, shifted_p, device, adapt_online=False, shift_step=shift_step
    )
    res_adapt, frames_adapt = run_visual_episode(
        model, z_goal, w_probe, nominal_p, shifted_p, device, adapt_online=True, shift_step=shift_step
    )

    s2.save_stage2_plot(
        res_frozen,
        res_adapt,
        rollout_curve,
        nominal_p.dt,
        shift_step,
        Path("assets/stage2_planning_adaptation.png"),
    )

    stage2_json = {
        "dt": nominal_p.dt,
        "shift_step": shift_step,
        "u_max": nominal_p.u_max,
        "true_load_after_shift": shifted_p.load_torque,
        "frozen": frames_frozen,
        "adaptive": frames_adapt,
        "summary": {
            "frozen_pre_deg": round(float(res_frozen["upright_err_deg"][70:shift_step].mean()), 1),
            "frozen_post_deg": round(float(res_frozen["upright_err_deg"][150:].mean()), 1),
            "adapt_pre_deg": round(float(res_adapt["upright_err_deg"][70:shift_step].mean()), 1),
            "adapt_post_deg": round(float(res_adapt["upright_err_deg"][150:].mean()), 1),
            "adapt_est_load": round(float(res_adapt["u_dist"][150:].mean()), 2),
        },
    }
    return stage2_json, res_frozen, res_adapt, rollout_curve


# ---------------------------------------------------------------------------
# 3. Render smooth GIF for GitHub README (Frozen vs Adaptive side-by-side)
# ---------------------------------------------------------------------------
def render_stage2_gif(stage2_data: dict, out_path: Path) -> None:
    """Render an intuitive side-by-side animated GIF of the pendulum swing-up & shift."""
    frozen = stage2_data["frozen"]
    adapt = stage2_data["adaptive"]
    dt = stage2_data["dt"]
    shift_step = stage2_data["shift_step"]
    n_steps = len(frozen)

    pil_frames: list[Image.Image] = []
    fig = plt.figure(figsize=(9.2, 4.8), dpi=95, facecolor="#0f172a")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.0], hspace=0.35, wspace=0.18)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, :])

    def draw_pendulum(ax, frame: dict, title: str, accent: str, shifted: bool) -> None:
        ax.clear()
        ax.set_facecolor("#1e293b")
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.35, 1.45)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#334155")

        # Target upright marker (theta = pi -> x=0, y=+1)
        ax.plot([0, 0], [0, 1.0], ls="--", color="#22c55e", alpha=0.35, lw=1.5)
        ax.scatter([0], [1.0], s=110, facecolors="none", edgecolors="#22c55e", lw=2, zorder=2)

        # Imagined future trajectory from JEPA + CEM (ghost trail)
        imag_x = [np.sin(th) for th in frame["imagined"]]
        imag_y = [-np.cos(th) for th in frame["imagined"]]
        ax.plot(imag_x, imag_y, color="#38bdf8", lw=2.0, alpha=0.55, ls=":", zorder=3)
        ax.scatter(imag_x[::3], imag_y[::3], s=18, color="#38bdf8", alpha=0.55, zorder=3)

        # Actual pendulum rod and bob (theta=0 is down: x=sin(th), y=-cos(th))
        th = frame["theta"]
        bx, by = np.sin(th), -np.cos(th)
        ax.plot([0, bx], [0, by], color="#e2e8f0", lw=4.5, solid_capstyle="round", zorder=4)
        ax.scatter([0], [0], s=60, color="#94a3b8", zorder=5)
        ax.scatter([bx], [by], s=210, color=accent, edgecolors="white", lw=1.5, zorder=6)

        # Motor torque arc / arrow near bob (tangent direction: cos(th), sin(th))
        u_scale = frame["u"] / 6.0 * 0.45
        if abs(u_scale) > 0.03:
            tx, ty = np.cos(th) * u_scale, np.sin(th) * u_scale
            ax.annotate(
                "",
                xy=(bx + tx, by + ty),
                xytext=(bx, by),
                arrowprops=dict(arrowstyle="->", color="#facc15", lw=2.2),
                zorder=7,
            )

        # External load disturbance badge after shift
        if shifted:
            ax.text(
                -1.35,
                1.22,
                "LOAD +2.5 N*m\nGRAVITY +22%",
                color="#fb7185",
                fontsize=7.5,
                fontweight="bold",
                va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="#4c0519", ec="#fb7185", lw=0.8),
            )
            if frame["u_dist"] > 0.2:
                ax.text(
                    1.35,
                    1.22,
                    f"Detected:\n+{frame['u_dist']:.2f} N*m",
                    color="#4ade80",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="right",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#052e16", ec="#4ade80", lw=0.8),
                )

        ax.set_title(
            f"{title}  |  err: {frame['err_deg']:5.1f} deg",
            color="#f8fafc",
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )

    times = np.arange(n_steps) * dt
    err_f = np.array([f["err_deg"] for f in frozen])
    err_a = np.array([f["err_deg"] for f in adapt])

    # Render every 2nd step (110 frames at 10 fps -> 11s real-time playback)
    for i in range(0, n_steps, 2):
        shifted = i >= shift_step
        draw_pendulum(ax_l, frozen[i], "Frozen JEPA + CEM", "#ef4444", shifted)
        draw_pendulum(ax_r, adapt[i], "Adaptive JEPA + CEM", "#3b82f6", shifted)

        ax_b.clear()
        ax_b.set_facecolor("#1e293b")
        ax_b.plot(times[: i + 1], err_f[: i + 1], color="#ef4444", lw=2, label="Frozen JEPA")
        ax_b.plot(times[: i + 1], err_a[: i + 1], color="#3b82f6", lw=2, label="Adaptive JEPA")
        ax_b.axvline(shift_step * dt, color="#fb7185", ls="--", lw=1.2, alpha=0.8)
        ax_b.set_xlim(0, times[-1])
        ax_b.set_ylim(-5, 185)
        ax_b.set_xlabel("Time [s]", color="#cbd5e1", fontsize=8.5)
        ax_b.set_ylabel("Error [deg]", color="#cbd5e1", fontsize=8.5)
        ax_b.tick_params(colors="#94a3b8", labelsize=8)
        ax_b.grid(True, color="#334155", alpha=0.5)
        for sp in ax_b.spines.values():
            sp.set_color("#334155")
        ax_b.legend(
            loc="upper right",
            fontsize=8,
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
        )
        phase = "PHASE 2: Sudden Load + Heavy Gravity" if shifted else "PHASE 1: Swing-Up & Balance"
        fig.suptitle(
            f"Mini-JEPA World Model Live Demo  |  t = {i * dt:4.1f}s  |  {phase}",
            color="#f8fafc",
            fontsize=10.5,
            fontweight="bold",
            y=0.97,
        )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba[:, :, :3]).convert("P", palette=Image.ADAPTIVE))

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=100,  # 10 fps = real-time (2 steps * 0.05s)
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF to: {out_path} ({len(pil_frames)} frames)", flush=True)


# ---------------------------------------------------------------------------
# 4. Self-contained interactive HTML page (docs/index.html)
# ---------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mini-JEPA World Model — Live Interactive Visualization</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --panel: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --red: #ef4444;
      --blue: #3b82f6;
      --green: #22c55e;
      --cyan: #38bdf8;
      --yellow: #facc15;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 18px 60px; }
    header { margin-bottom: 24px; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin: 0; font-size: 0.98rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 24px;
    }
    .card h2 { margin: 0 0 6px; font-size: 1.25rem; }
    .explain { color: var(--muted); margin: 0 0 14px; font-size: 0.92rem; }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-bottom: 14px;
      background: var(--panel);
      padding: 10px 14px;
      border-radius: 8px;
    }
    button {
      background: var(--blue);
      color: white;
      border: none;
      padding: 7px 14px;
      border-radius: 6px;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary { background: #334155; }
    button:hover { filter: brightness(1.1); }
    input[type="range"] { flex: 1; min-width: 180px; accent-color: var(--blue); }
    .pill {
      font-size: 0.82rem;
      padding: 4px 9px;
      border-radius: 999px;
      background: #0f172a;
      border: 1px solid var(--border);
      color: var(--text);
      font-variant-numeric: tabular-nums;
    }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
    canvas {
      width: 100%;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      display: block;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.84rem;
      color: var(--muted);
      margin-top: 10px;
    }
    .dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 5px;
      vertical-align: middle;
    }
    .kpi-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
    .kpi {
      flex: 1;
      min-width: 170px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .kpi .label { font-size: 0.78rem; color: var(--muted); }
    .kpi .val { font-size: 1.25rem; font-weight: 700; margin-top: 2px; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Mini-JEPA World Model — Live Visualization</h1>
    <p class="subtitle">
      Real trajectories exported directly from our PyTorch models. Watch how JEPA ignores 16 channels of sensor noise,
      imagines future trajectories in latent space, swings up an underactuated pendulum, and adapts to a sudden physical load.
    </p>
  </header>

  <!-- STAGE 2: LIVE CONTROL & ADAPTATION -->
  <section class="card">
    <h2>Stage 2: Swing-Up Control &amp; Sudden Physics Shift (Frozen vs. Adaptive JEPA)</h2>
    <p class="explain">
      The motor is weaker than gravity (<code>u_max = 6.0 &lt; g/l = 9.81</code>), so the controller must build momentum to swing up from the bottom.
      All planning runs purely inside the 6D latent space using CEM (cyan dotted trail = what the world model imagines will happen over the next 0.75s).
      At <strong>t = 5.5 s</strong>, a sudden constant load torque (<code>+2.5 N*m</code>), heavier gravity (<code>+22%</code>), and <code>7x</code> friction hit the pendulum.
    </p>

    <div class="controls">
      <button id="s2Play">Pause</button>
      <button id="s2Reset" class="secondary">Restart</button>
      <button id="s2Jump" class="secondary">Jump to Shift (5.0s)</button>
      <input id="s2Slider" type="range" min="0" max="219" value="0" />
      <span id="s2Time" class="pill">t = 0.00 s</span>
      <span id="s2Phase" class="pill">Phase 1: Nominal</span>
    </div>

    <div class="grid-2">
      <canvas id="cFrozen" width="520" height="360"></canvas>
      <canvas id="cAdapt" width="520" height="360"></canvas>
    </div>
    <div style="margin-top: 12px;">
      <canvas id="cChart" width="1060" height="190"></canvas>
    </div>

    <div class="legend">
      <span><span class="dot" style="background:var(--green)"></span>Goal (upright)</span>
      <span><span class="dot" style="background:var(--cyan)"></span>Model's imagined future rollout (15 steps)</span>
      <span><span class="dot" style="background:var(--yellow)"></span>Applied motor torque u(t)</span>
      <span><span class="dot" style="background:var(--red)"></span>Frozen JEPA (falls after shift)</span>
      <span><span class="dot" style="background:var(--blue)"></span>Adaptive JEPA (detects load &amp; holds upright)</span>
    </div>

    <div class="kpi-row" id="s2Kpis"></div>
  </section>

  <!-- STAGE 1: NOISE FILTERING & COLLAPSE -->
  <section class="card">
    <h2>Stage 1: Why VICReg Matters — Representation Collapse vs. Automatic Noise Filtering</h2>
    <p class="explain">
      The encoder receives <strong>19 numbers</strong> at every step: 3 pendulum signals + 16 channels of wild random noise.
      <strong>Naive JEPA</strong> collapses all 6 latent outputs to a flat constant (0 knowledge).
      <strong>VICReg JEPA</strong> filters out all 16 noise channels automatically and tracks the true pendulum angle smoothly (green ghost rod).
    </p>

    <div class="controls">
      <button id="s1Play">Pause</button>
      <input id="s1Slider" type="range" min="0" max="119" value="0" />
      <span id="s1Time" class="pill">t = 0.00 s</span>
    </div>

    <div class="grid-3">
      <canvas id="cS1Obs" width="350" height="270"></canvas>
      <canvas id="cS1Naive" width="350" height="270"></canvas>
      <canvas id="cS1Vicreg" width="350" height="270"></canvas>
    </div>

    <div class="kpi-row" id="s1Kpis"></div>
  </section>
</div>

<script>
const DATA = __DATA_JSON__;

// ---------- Helper: draw pendulum + imagined rollout ----------
function drawStage2Pendulum(ctx, frame, title, accent, shifted) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(0, 0, W, H);

  const cx = W * 0.5, cy = H * 0.53, R = Math.min(W, H) * 0.34;

  // Title bar
  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 15px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(title, 14, 24);
  ctx.textAlign = "right";
  ctx.fillStyle = frame.err_deg < 10 ? "#4ade80" : "#fb7185";
  ctx.fillText(`Error: ${frame.err_deg.toFixed(1)}°`, W - 14, 24);

  // Subtle orbit ring
  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();

  // Upright goal target (theta = pi -> top)
  ctx.strokeStyle = "rgba(34,197,94,0.35)";
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx, cy - R);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy - R, 11, 0, Math.PI * 2);
  ctx.stroke();

  // Imagined future trajectory from CEM latent rollout
  const imag = frame.imagined;
  if (imag && imag.length > 0) {
    ctx.strokeStyle = "rgba(56,189,248,0.65)";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    imag.forEach((th, idx) => {
      const ix = cx + R * Math.sin(th);
      const iy = cy + R * Math.cos(th);
      if (idx === 0) ctx.moveTo(ix, iy);
      else ctx.lineTo(ix, iy);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    imag.forEach((th, idx) => {
      if (idx % 3 === 0) {
        const ix = cx + R * Math.sin(th);
        const iy = cy + R * Math.cos(th);
        ctx.fillStyle = `rgba(56,189,248,${0.8 - idx * 0.04})`;
        ctx.beginPath();
        ctx.arc(ix, iy, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  // Real pendulum (theta = 0 is bottom -> x = sin(th), y = +cos(th) in screen coords)
  const th = frame.theta;
  const bx = cx + R * Math.sin(th);
  const by = cy + R * Math.cos(th);

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(bx, by);
  ctx.stroke();

  // Pivot
  ctx.fillStyle = "#94a3b8";
  ctx.beginPath();
  ctx.arc(cx, cy, 6, 0, Math.PI * 2);
  ctx.fill();

  // Bob
  ctx.fillStyle = accent;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(bx, by, 13, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Applied torque arrow (tangent to circle: d/dth(sin, cos) = (cos, -sin))
  const uNorm = frame.u / DATA.stage2.u_max;
  if (Math.abs(uNorm) > 0.05) {
    const len = uNorm * 58;
    const tx = bx + Math.cos(th) * len;
    const ty = by - Math.sin(th) * len;
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(tx, ty, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Bottom bar: torque + disturbance status
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(12, H - 42, W - 24, 30);
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  ctx.strokeRect(12, H - 42, W - 24, 30);

  ctx.font = "12px system-ui";
  ctx.textAlign = "left";
  ctx.fillStyle = "#facc15";
  ctx.fillText(`Motor u: ${frame.u >= 0 ? "+" : ""}${frame.u.toFixed(2)} N*m`, 22, H - 23);

  ctx.textAlign = "right";
  if (shifted) {
    if (Math.abs(frame.u_dist) > 0.05) {
      ctx.fillStyle = "#4ade80";
      ctx.fillText(`Detected load: +${frame.u_dist.toFixed(2)} / +${frame.true_load.toFixed(1)} N*m`, W - 22, H - 23);
    } else {
      ctx.fillStyle = "#fb7185";
      ctx.fillText(`Unseen load: +${frame.true_load.toFixed(1)} N*m`, W - 22, H - 23);
    }
  } else {
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Nominal physics (no external load)", W - 22, H - 23);
  }
}

function drawStage2Chart(ctx, step) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(0, 0, W, H);

  const padL = 52, padR = 20, padT = 24, padB = 28;
  const cw = W - padL - padR, ch = H - padT - padB;
  const N = DATA.stage2.frozen.length;
  const shiftStep = DATA.stage2.shift_step;

  // Grid
  ctx.strokeStyle = "rgba(148,163,184,0.15)";
  ctx.lineWidth = 1;
  [0, 60, 120, 180].forEach(deg => {
    const y = padT + ch * (1 - deg / 180);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px system-ui";
    ctx.textAlign = "right";
    ctx.fillText(`${deg}°`, padL - 8, y + 4);
  });

  // Shift line
  const sx = padL + (shiftStep / (N - 1)) * cw;
  ctx.strokeStyle = "rgba(251,113,133,0.75)";
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(sx, padT);
  ctx.lineTo(sx, H - padB);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#fb7185";
  ctx.font = "bold 11px system-ui";
  ctx.textAlign = "left";
  ctx.fillText("Physics shift (t=5.5s)", sx + 6, padT + 12);

  function plotSeries(arr, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i <= step; i++) {
      const x = padL + (i / (N - 1)) * cw;
      const y = padT + ch * (1 - arr[i].err_deg / 180);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  plotSeries(DATA.stage2.frozen, "#ef4444");
  plotSeries(DATA.stage2.adaptive, "#3b82f6");

  // Current time cursor
  const cx = padL + (step / (N - 1)) * cw;
  ctx.strokeStyle = "rgba(255,255,255,0.4)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, padT);
  ctx.lineTo(cx, H - padB);
  ctx.stroke();

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "bold 12px system-ui";
  ctx.textAlign = "left";
  ctx.fillText("Upright Angle Error Over Time (0° = upright, 180° = hanging down)", padL, 16);
}

// ---------- Stage 1 canvases ----------
function drawStage1Obs(ctx, frame) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 13px system-ui";
  ctx.textAlign = "left";
  ctx.fillText("Raw Input x_t (3 signal + 16 noise)", 12, 22);

  const obs = frame.obs;
  const barW = (W - 28) / obs.length;
  const midY = H * 0.56;
  const scale = H * 0.14;

  ctx.strokeStyle = "rgba(148,163,184,0.3)";
  ctx.beginPath();
  ctx.moveTo(12, midY);
  ctx.lineTo(W - 12, midY);
  ctx.stroke();

  obs.forEach((v, i) => {
    const h = Math.max(-midY + 38, Math.min(H - midY - 26, v * scale));
    ctx.fillStyle = i < 3 ? "#22c55e" : "#fb7185";
    ctx.fillRect(14 + i * barW + 2, h >= 0 ? midY - h : midY, barW - 4, Math.abs(h));
  });

  ctx.font = "11px system-ui";
  ctx.fillStyle = "#4ade80";
  ctx.fillText("Green = true physics (3ch)", 12, H - 10);
  ctx.fillStyle = "#fb7185";
  ctx.textAlign = "right";
  ctx.fillText("Red = random noise (16ch)", W - 12, H - 10);
}

function drawStage1Latent(ctx, frame, mode) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(0, 0, W, H);

  const isVic = mode === "vicreg";
  const z = isVic ? frame.z_vicreg : frame.z_naive;
  const thHat = isVic ? frame.theta_vicreg : frame.theta_naive;

  ctx.fillStyle = "#f8fafc";
  ctx.font = "bold 13px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(isVic ? "VICReg JEPA: 6D Latent z + Decoded State" : "Naive JEPA: Collapsed Latent z", 12, 22);

  // Left half: 6 latent bars
  const midY = H * 0.54;
  const barAreaW = W * 0.44;
  const barW = barAreaW / z.length;
  ctx.strokeStyle = "rgba(148,163,184,0.3)";
  ctx.beginPath();
  ctx.moveTo(14, midY);
  ctx.lineTo(14 + barAreaW, midY);
  ctx.stroke();

  z.forEach((v, i) => {
    const clamped = Math.max(-2.5, Math.min(2.5, v));
    const h = clamped * 32;
    ctx.fillStyle = isVic ? "#38bdf8" : "#ef4444";
    ctx.fillRect(16 + i * barW + 2, h >= 0 ? midY - h : midY, barW - 5, Math.max(2, Math.abs(h)));
  });

  // Right half: true pendulum (gray) vs what linear probe sees in z (green/red)
  const cx = W * 0.76, cy = H * 0.54, R = 66;
  ctx.strokeStyle = "rgba(148,163,184,0.2)";
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();

  // True rod
  const tx = cx + R * Math.sin(frame.theta), ty = cy + R * Math.cos(frame.theta);
  ctx.strokeStyle = "rgba(226,232,240,0.45)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(tx, ty);
  ctx.stroke();

  // Decoded rod from z
  const dx = cx + R * Math.sin(thHat), dy = cy + R * Math.cos(thHat);
  ctx.strokeStyle = isVic ? "#22c55e" : "#ef4444";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(dx, dy);
  ctx.stroke();
  ctx.fillStyle = isVic ? "#22c55e" : "#ef4444";
  ctx.beginPath();
  ctx.arc(dx, dy, 8, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = "11px system-ui";
  ctx.textAlign = "left";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Gray = true | Color = decoded from z", 12, H - 10);
}

// ---------- Wire up KPIs & playback ----------
const s2Sum = DATA.stage2.summary;
document.getElementById("s2Kpis").innerHTML = `
  <div class="kpi"><div class="label">Pre-shift Upright Error</div><div class="val" style="color:var(--green)">${s2Sum.adapt_pre_deg}°</div></div>
  <div class="kpi"><div class="label">Post-shift Error (Frozen)</div><div class="val" style="color:var(--red)">${s2Sum.frozen_post_deg}° (falls)</div></div>
  <div class="kpi"><div class="label">Post-shift Error (Adaptive)</div><div class="val" style="color:var(--blue)">${s2Sum.adapt_post_deg}° (stable)</div></div>
  <div class="kpi"><div class="label">JEPA-Detected Load Torque</div><div class="val" style="color:var(--cyan)">+${s2Sum.adapt_est_load} / +${DATA.stage2.true_load_after_shift} N*m</div></div>
`;

const s1M = DATA.stage1.metrics;
document.getElementById("s1Kpis").innerHTML = `
  <div class="kpi"><div class="label">Naive JEPA State Probe R²</div><div class="val" style="color:var(--red)">${s1M.naive_r2} (collapsed)</div></div>
  <div class="kpi"><div class="label">VICReg JEPA State Probe R²</div><div class="val" style="color:var(--green)">${s1M.vicreg_r2}</div></div>
  <div class="kpi"><div class="label">Noise Sensitivity (Naive vs VICReg)</div><div class="val" style="color:var(--cyan)">${s1M.naive_noise} → ${s1M.vicreg_noise}</div></div>
`;

const cFrozen = document.getElementById("cFrozen").getContext("2d");
const cAdapt = document.getElementById("cAdapt").getContext("2d");
const cChart = document.getElementById("cChart").getContext("2d");
const s2Slider = document.getElementById("s2Slider");
const s2Time = document.getElementById("s2Time");
const s2Phase = document.getElementById("s2Phase");
let s2Idx = 0, s2Playing = true;

function renderS2() {
  const shifted = s2Idx >= DATA.stage2.shift_step;
  drawStage2Pendulum(cFrozen, DATA.stage2.frozen[s2Idx], "Frozen JEPA + CEM", "#ef4444", shifted);
  drawStage2Pendulum(cAdapt, DATA.stage2.adaptive[s2Idx], "Adaptive JEPA + CEM", "#3b82f6", shifted);
  drawStage2Chart(cChart, s2Idx);
  s2Slider.value = s2Idx;
  s2Time.textContent = `t = ${(s2Idx * DATA.stage2.dt).toFixed(2)} s`;
  s2Phase.textContent = shifted ? "Phase 2: Load +2.5 N*m" : "Phase 1: Swing-Up";
  s2Phase.style.borderColor = shifted ? "#fb7185" : "#334155";
}

document.getElementById("s2Play").onclick = (e) => {
  s2Playing = !s2Playing;
  e.target.textContent = s2Playing ? "Pause" : "Play";
};
document.getElementById("s2Reset").onclick = () => { s2Idx = 0; renderS2(); };
document.getElementById("s2Jump").onclick = () => { s2Idx = Math.max(0, DATA.stage2.shift_step - 10); renderS2(); };
s2Slider.oninput = (e) => { s2Idx = parseInt(e.target.value, 10); renderS2(); };

const cS1Obs = document.getElementById("cS1Obs").getContext("2d");
const cS1Naive = document.getElementById("cS1Naive").getContext("2d");
const cS1Vicreg = document.getElementById("cS1Vicreg").getContext("2d");
const s1Slider = document.getElementById("s1Slider");
const s1Time = document.getElementById("s1Time");
let s1Idx = 0, s1Playing = true;

function renderS1() {
  const f = DATA.stage1.frames[s1Idx];
  drawStage1Obs(cS1Obs, f);
  drawStage1Latent(cS1Naive, f, "naive");
  drawStage1Latent(cS1Vicreg, f, "vicreg");
  s1Slider.value = s1Idx;
  s1Time.textContent = `t = ${(s1Idx * DATA.stage1.dt).toFixed(2)} s`;
}
document.getElementById("s1Play").onclick = (e) => {
  s1Playing = !s1Playing;
  e.target.textContent = s1Playing ? "Pause" : "Play";
};
s1Slider.oninput = (e) => { s1Idx = parseInt(e.target.value, 10); renderS1(); };

renderS2();
renderS1();

// 20 fps real-time tick (dt = 0.05s)
setInterval(() => {
  if (s2Playing) {
    s2Idx = (s2Idx + 1) % DATA.stage2.frozen.length;
    renderS2();
  }
  if (s1Playing) {
    s1Idx = (s1Idx + 1) % DATA.stage1.frames.length;
    renderS1();
  }
}, 50);
</script>
</body>
</html>
"""


def write_interactive_html(stage1_data: dict, stage2_data: dict, out_path: Path) -> None:
    payload = {"stage1": stage1_data, "stage2": stage2_data}
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive visualization page to: {out_path}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating visual assets on {device}...", flush=True)

    stage1_data = collect_stage1_visual_data(device, Path("outputs/stage1_cache.pt"))
    stage2_data, _, _, _ = collect_stage2_visual_data(device, Path("outputs/stage2_cache.pt"))

    render_stage2_gif(stage2_data, Path("assets/stage2_demo.gif"))
    write_interactive_html(stage1_data, stage2_data, Path("docs/index.html"))
    print("Done! Open docs/index.html in a browser or view README.md on GitHub.", flush=True)


if __name__ == "__main__":
    main()
