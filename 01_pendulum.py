"""Lesson 1: Simple 2D pendulum with 16 channels of random sensor noise.

Goal: understand the raw input x_t before adding any neural network.
"""

import numpy as np


def step_pendulum(theta: float, omega: float, dt: float = 0.05) -> tuple[float, float]:
    """Euler step of a damped pendulum (theta=0 is bottom, theta=pi is top)."""
    g_over_l = 9.81
    damping = 0.05
    alpha = -g_over_l * np.sin(theta) - damping * omega
    omega = omega + alpha * dt
    theta = theta + omega * dt
    return theta, omega


def observe(theta: float, omega: float, rng: np.random.Generator) -> np.ndarray:
    """Build 19D observation: 3 useful physical values + 16 random noise channels."""
    signal = np.array([np.sin(theta), np.cos(theta), omega / 5.0])
    noise = rng.normal(0.0, 1.0, size=16)
    return np.concatenate([signal, noise]).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    theta, omega = 1.5, 0.0  # start from the side (1.5 rad ~ 86 deg)

    print("step | theta [rad] |  omega | first 3 (signal)          | first 3 of 16 (noise)")
    for t in range(6):
        x = observe(theta, omega, rng)
        sig = np.round(x[:3], 2)
        noi = np.round(x[3:6], 2)
        print(f"  {t}  |    {theta:6.2f}   | {omega:6.2f} | {sig} | {noi}")
        theta, omega = step_pendulum(theta, omega)
