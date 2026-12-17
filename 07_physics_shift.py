"""Lesson 7: Sudden physical parameter shift & online latent disturbance observer.

Goal: halfway through balancing (t = 5.5 s), hit the pendulum with an unseen external load
torque (+3.2 N*m), +22% gravity, and 7x friction.
Compare:
  1. Frozen JEPA + CEM (loses balance and falls)
  2. Adaptive JEPA + CEM (7-parameter online disturbance observer identifies the load and holds upright)
"""

import copy
import importlib.util
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_mod(name: str, filepath: str):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_shift_episode(
    l5,
    l6,
    base_model,
    z_goal: torch.Tensor,
    device: torch.device,
    adapt_online: bool,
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

    # Only 7 online adaptation scalars (keeps global physics weights frozen!):
    # u_dist (1): equivalent external input torque; d_z (6): tiny residual latent bias
    u_dist = nn.Parameter(torch.zeros(1, device=device))
    d_z = nn.Parameter(torch.zeros(z_goal.shape[0], device=device))
    opt = torch.optim.Adam([{"params": [u_dist], "lr": 0.35}, {"params": [d_z], "lr": 0.005}])
    buf: deque[tuple[torch.Tensor, float, torch.Tensor]] = deque(maxlen=16)

    planner = l6.CEMPlanner(u_max=l5.U_MAX, horizon=20, device=device)
    th, om = np.array([0.05]), np.array([0.0])

    thetas, errs, us, u_dists = [], [], [], []
    obs_np, _ = l5.make_obs(th, om, rng)
    with torch.no_grad():
        z_t = model.encode(torch.from_numpy(obs_np).to(device))[0]

    for step in range(total_steps):
        shifted = step >= shift_step
        g_l = 12.0 if shifted else 9.81
        damp = 0.35 if shifted else 0.05
        load = 3.2 if shifted else 0.0

        thetas.append(float(th[0]))
        errs.append(l6.upright_error_deg(th[0]))
        u_dists.append(float(u_dist.item()) if adapt_online else 0.0)

        ud_use = u_dist.detach() if adapt_online else None
        dz_use = d_z.detach() if adapt_online else None
        u_t, _ = planner.plan(model, z_t, z_goal, u_dist=ud_use, d_z=dz_use)
        us.append(u_t)

        th, om = l5.pendulum_rk4(th, om, np.array([u_t]), g_over_l=g_l, damping=damp, load_torque=load)
        obs_next, _ = l5.make_obs(th, om, rng)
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
        "u_dist": np.array(u_dists, dtype=np.float32),
    }


if __name__ == "__main__":
    l5 = load_mod("l5", "05_action_model.py")
    l6 = load_mod("l6", "06_planner_cem.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = l6.get_trained_model(l5, device)

    rng_g = np.random.default_rng(999)
    goal_obs, _ = l5.make_obs(np.full(64, np.pi), np.zeros(64), rng_g)
    with torch.no_grad():
        z_goal = model.encode(torch.from_numpy(goal_obs).to(device)).mean(dim=0)

    res_f = run_shift_episode(l5, l6, model, z_goal, device, adapt_online=False)
    res_a = run_shift_episode(l5, l6, model, z_goal, device, adapt_online=True)

    print("controller          | pre-shift err | post-shift err | detected load (true=+3.20)")
    for name, r in [("Frozen JEPA + CEM  ", res_f), ("Adaptive JEPA + CEM", res_a)]:
        print(
            f"{name} |    {r['err_deg'][70:110].mean():5.1f} deg  |    {r['err_deg'][150:].mean():5.1f} deg   |"
            f"     {r['u_dist'][150:].mean():+5.2f} N*m"
        )
