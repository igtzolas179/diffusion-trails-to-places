"""3D Earth coastal DDPM/DDIM denoiser, forward dive chain, and score/Tweedie helpers."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from models.cities import CHECKPOINTS_DIR


def make_schedule(timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
    betas = torch.linspace(beta_start, beta_end, timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
    }


SCHEDULE = make_schedule(1000)


def timestep_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.sin(), args.cos()], dim=-1)


class NoiseMLP(nn.Module):
    def __init__(self, hidden: int = 256, t_dim: int = 64):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(3 + t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = timestep_embedding(t, self.t_dim)
        return self.net(torch.cat([x, te], dim=-1))


def load_earth_ddpm() -> NoiseMLP:
    model = NoiseMLP()
    model.load_state_dict(
        torch.load(CHECKPOINTS_DIR / "earth_ddpm.pth", map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.no_grad()
def forward_dive(coastal_points: torch.Tensor, generator: torch.Generator):
    """Genuine forward Markov chain: coastal cities dive into a unit Gaussian cloud at Earth's core."""
    x = coastal_points.clone()
    path = [x.numpy().copy()]
    for beta in SCHEDULE["betas"]:
        x = (1.0 - beta).sqrt() * x + beta.sqrt() * torch.randn(x.shape, generator=generator)
        path.append(x.numpy().copy())
    return np.array(path), np.arange(len(path))


@torch.no_grad()
def reverse_surface(
    model: NoiseMLP,
    n: int,
    method: str,
    eta: float,
    generator: torch.Generator,
):
    """Surface from Earth's core N(0,I) toward coastal cities via DDPM or DDIM."""
    x = torch.randn(n, 3, generator=generator)
    path = [x.numpy().copy()]
    tweedie = []
    levels = [1000]
    ab = SCHEDULE["alphas_cumprod"]

    for t in range(999, -1, -1):
        eps = model(x, torch.full((n,), t, dtype=torch.long))
        clean = (x - (1.0 - ab[t]).sqrt() * eps) / ab[t].sqrt()
        tweedie.append(clean.numpy().copy())

        if method == "ddpm":
            beta, alpha = SCHEDULE["betas"][t], SCHEDULE["alphas"][t]
            x = (x - beta / (1.0 - ab[t]).sqrt() * eps) / alpha.sqrt()
            if t > 0:
                x = x + beta.sqrt() * torch.randn(x.shape, generator=generator)
        else:
            prev = ab[t - 1] if t > 0 else torch.tensor(1.0)
            sig = (
                eta * ((1.0 - prev) / (1.0 - ab[t])).sqrt() * (1.0 - ab[t] / prev).sqrt()
                if t > 0
                else 0.0
            )
            x = prev.sqrt() * clean + (1.0 - prev - sig**2).clamp(min=0.0).sqrt() * eps
            if t > 0 and eta > 0:
                x = x + sig * torch.randn(x.shape, generator=generator)
        path.append(x.numpy().copy())
        levels.append(t)

    tweedie.append(path[-1].copy())
    return np.array(path), np.array(tweedie), np.array(levels)
