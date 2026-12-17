"""Lesson 6: Latent-space CEM planner (Receding-Horizon MPC) for underactuated swing-up.

Goal: control the pendulum from hanging down (180 deg error) to standing upright (0 deg)
purely by rolling out 384 imagined action sequences inside the 6D latent space of ActionJEPA.
"""

import importlib.util
from pathlib import Path
import numpy as np
import torch


def load_lesson5():
    spec = importlib.util.spec_from_file_location("l5", "05_action_model.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class CEMPlanner:
    """Cross-Entropy Method planner operating purely in JEPA latent space."""

    def __init__(
        self,
        u_max: float = 6.0,
        horizon: int = 20,
        n_samples: int = 384,
        n_elites: int = 32,
        n_iters: int = 5,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.u_max = u_max
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.device = device
        self.mean = torch.zeros(horizon, 1, device=device)

    @torch.no_grad()
    def plan(
        self,
        model,
        z_init: torch.Tensor,
        z_goal: torch.Tensor,
        u_dist: torch.Tensor | None = None,
        d_z: torch.Tensor | None = None,
    ) -> tuple[float, list[float]]:
        """Return optimal first action u_0 and the full planned sequence u_0..u_{H-1}."""
        model.eval()
        mean = self.mean.clone()
        std = torch.full((self.horizon, 1), self.u_max * 0.65, device=self.device)
        weights = torch.linspace(0.5, 2.0, self.horizon, device=self.device)
        weights[-1] = 6.0

        for _ in range(self.n_iters):
            noise = torch.randn(self.n_samples, self.horizon, 1, device=self.device)
            u_seq = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -self.u_max, self.u_max)
            u_seq[0] = torch.clamp(mean, -self.u_max, self.u_max)

            z = z_init.unsqueeze(0).expand(self.n_samples, -1)
            cost = torch.zeros(self.n_samples, device=self.device)
            for k in range(self.horizon):
                z = model.predict(z, u_seq[:, k], u_dist=u_dist, d_z=d_z)
                dist_sq = (z - z_goal.unsqueeze(0)).pow(2).sum(dim=-1)
                cost = cost + weights[k] * dist_sq + 0.004 * (u_seq[:, k, 0] / self.u_max).pow(2)

            elites = u_seq[torch.topk(cost, k=self.n_elites, largest=False).indices]
            mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
            std = torch.clamp(elites.std(dim=0, unbiased=False), min=0.15)

        plan_seq = [float(v) for v in torch.clamp(mean[:, 0], -self.u_max, self.u_max).cpu().tolist()]
        # Warm-start next MPC step by shifting left by 1
        self.mean[:-1] = mean[1:]
        self.mean[-1] = 0.0
        return plan_seq[0], plan_seq


def upright_error_deg(theta: float) -> float:
    return float(np.degrees(np.abs(np.arctan2(np.sin(theta - np.pi), np.cos(theta - np.pi)))))


def get_trained_model(l5, device: torch.device):
    ckpt_path = Path("outputs/l5_action_jepa.pt")
    model = l5.ActionJEPA().to(device)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["k5"])
    else:
        obs_tr, act_tr, _ = [t.to(device) for t in l5.make_trajectories(400, 60, seed=0)]
        model = l5.train_action_jepa(obs_tr, act_tr, rollout_k=5, device=device)
    model.eval()
    return model


if __name__ == "__main__":
    l5 = load_lesson5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_trained_model(l5, device)

    # Encode upright goal (theta=pi, omega=0) directly from noisy observations
    rng_g = np.random.default_rng(999)
    goal_obs, _ = l5.make_obs(np.full(64, np.pi), np.zeros(64), rng_g)
    with torch.no_grad():
        z_goal = model.encode(torch.from_numpy(goal_obs).to(device)).mean(dim=0)

    # Closed-loop swing-up from hanging down (theta ~ 0)
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    planner = CEMPlanner(u_max=l5.U_MAX, horizon=20, device=device)
    th, om = np.array([0.05]), np.array([0.0])

    print("time [s] | upright error [deg] | applied torque u [N*m]")
    errs = []
    for step in range(120):
        err = upright_error_deg(th[0])
        errs.append(err)
        obs_np, _ = l5.make_obs(th, om, rng)
        with torch.no_grad():
            z_t = model.encode(torch.from_numpy(obs_np).to(device))[0]
        u_t, _ = planner.plan(model, z_t, z_goal)

        if step in (0, 20, 40, 60, 80, 100, 119):
            print(f"  {step * l5.DT:5.2f}  |       {err:6.1f}        |        {u_t:+6.2f}")
        th, om = l5.pendulum_rk4(th, om, np.array([u_t]))

    print(f"Steady-state upright error (t=3.5..6.0s): {np.mean(errs[70:]):.2f} deg")
