"""2D variance-preserving diffusion (v-prediction), DDPM/DDIM samplers, score field, and Tweedie."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.cities import (
    CHECKPOINTS_DIR,
    COUNTRY_CODES,
    NO_LABEL,
    data_fingerprint,
    load_cities,
    to_model,
)

T = 1000
FORMAT_VERSION = 2


def _cosine_schedule(steps: int, s: float = 0.008):
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
    f = torch.cos((t / steps + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    ab[-1] = 0.0
    b = (1 - ab / torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])).clamp(0, 1)
    return b.float(), (1 - b).float(), ab.float()


BETAS, ALPHAS, ABAR = _cosine_schedule(T)


class ScoreNet(nn.Module):
    """4-layer MLP with noise-gated Fourier features predicting v = sqrt(abar)*eps - sqrt(1-abar)*x0."""

    def __init__(self, hidden=256, depth=4, t_dim=64, n_freq=64, seed=0, n_classes=None):
        super().__init__()
        self.t_dim = t_dim
        self.config = dict(
            hidden=hidden, depth=depth, t_dim=t_dim, n_freq=n_freq, seed=seed, n_classes=n_classes
        )
        self.label_emb = nn.Embedding(n_classes + 1, t_dim) if n_classes else None
        g = torch.Generator().manual_seed(seed)
        scales = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]).repeat_interleave(n_freq // 5 + 1)[:n_freq]
        self.register_buffer("B", torch.randn(2, n_freq, generator=g) * scales)
        df, deg, norm = load_cities()
        coords = torch.tensor(to_model(deg, norm))
        means = [coords[df.country.to_numpy() == c].mean(0) for c in COUNTRY_CODES]
        self.register_buffer("clean_means", torch.stack(means + [coords.mean(0)]))

        layers, width = [], 2 + 2 * n_freq + t_dim
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(torch.linspace(0, math.log(100.0), self.t_dim // 2, device=t.device))
        ang = (t.float() / T).unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([ang.sin(), ang.cos()], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        h = self._time_embedding(t)
        if self.label_emb is not None:
            h = h + self.label_emb(
                y if y is not None else torch.full_like(t, self.label_emb.num_embeddings - 1)
            )
        proj = 2 * math.pi * (x @ self.B)
        variance = (1 - ABAR[t]).unsqueeze(1)
        gate = torch.exp(-2 * math.pi**2 * variance * self.B.square().sum(0))
        v = self.net(torch.cat([x, gate * proj.sin(), gate * proj.cos(), h], dim=1))
        classes = y if y is not None and self.label_emb is not None else torch.full_like(t, NO_LABEL)
        return torch.where((t == T - 1).unsqueeze(1), -self.clean_means[classes], v)


def load_city_score(conditional: bool = False):
    path = CHECKPOINTS_DIR / ("cities_score_cond.pt" if conditional else "cities_score.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format_version") != FORMAT_VERSION or ck.get("prediction_type") != "v":
        raise ValueError(f"{path}: incompatible score checkpoint")
    if ck["data_sha256"] != data_fingerprint():
        raise ValueError(f"{path}: city dataset fingerprint mismatch")
    model = ScoreNet(**ck["config"])
    model.load_state_dict(ck["model"])
    model.norm = ck["norm"]
    model.bounds = ck["bounds"]
    return model.eval()


def origin_path(path: np.ndarray) -> np.ndarray:
    """Rescaled coordinate z_t = sqrt(abar_t) * x_t: starts at Null Island (0, 0) and ends at x_0."""
    signal = np.r_[ABAR.flip(0).sqrt().numpy(), 1.0].astype(np.float32)
    return path * signal[:, None, None]


def forward_origin_path(path: np.ndarray) -> np.ndarray:
    """Rescaled forward coordinate z_t = sqrt(abar_t) * x_t: starts at cities and contracts to (0, 0)."""
    signal = np.r_[1.0, ABAR.sqrt().numpy()].astype(np.float32)
    return path * signal[:, None, None]


@torch.no_grad()
def forward_chain(destinations: torch.Tensor, generator: torch.Generator):
    x = destinations.clone()
    path = [x.numpy().copy()]
    for beta in BETAS:
        x = (1 - beta).sqrt() * x + beta.sqrt() * torch.randn(x.shape, generator=generator)
        path.append(x.numpy().copy())
    return np.array(path), np.arange(len(path))


@torch.no_grad()
def reverse(
    model: ScoreNet,
    n: int,
    eta: float = 0.0,
    y: int | None = None,
    guidance: float = 1.0,
    clip: bool = True,
    generator: torch.Generator | None = None,
):
    """Run reverse DDPM (eta=1) or DDIM (eta=0) and return (x_path, tweedie_path, levels)."""
    lo, hi = model.bounds
    x = torch.randn(n, 2, generator=generator)
    path = [x.numpy().copy()]
    guesses = []

    want = None if y is None else torch.full((n,), y, dtype=torch.long)
    none_ = torch.full((n,), NO_LABEL, dtype=torch.long)

    for t in range(T - 1, -1, -1):
        tt = torch.full((n,), t, dtype=torch.long)
        if want is None:
            v = model(x, tt)
        else:
            v_cond = model(x, tt, want)
            if guidance == 1.0:
                v = v_cond
            else:
                v_free = model(x, tt, none_)
                v = v_free + guidance * (v_cond - v_free)
        a = ABAR[t]
        a_prev = ABAR[t - 1] if t > 0 else torch.tensor(1.0)

        x0 = a.sqrt() * x - (1 - a).sqrt() * v
        eps = (1 - a).sqrt() * x + a.sqrt() * v
        if clip:
            x0 = torch.max(torch.min(x0, hi), lo)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
        guesses.append(x0.numpy().copy())

        sig = eta * ((1 - a_prev) / (1 - a)).sqrt() * (1 - a / a_prev).sqrt() if t > 0 else 0.0
        x = a_prev.sqrt() * x0 + (1 - a_prev - sig**2).clamp(min=0).sqrt() * eps
        if t > 0 and eta > 0:
            x = x + sig * torch.randn(x.shape, generator=generator)
        path.append(x.numpy().copy())

    guesses.append(path[-1].copy())
    return np.array(path), np.array(guesses), np.arange(T, -1, -1)


@torch.no_grad()
def score_at(
    model: ScoreNet,
    x_model: torch.Tensor,
    level: int,
    y: int | None = None,
    guidance: float = 1.0,
) -> torch.Tensor:
    """Return learned score nabla_x log p_t(x) in model coordinates at noise level t in [0, T-1]."""
    level = max(0, min(T - 1, int(level)))
    tt = torch.full((len(x_model),), level, dtype=torch.long)
    if y is None:
        v = model(x_model, tt)
    else:
        want = torch.full((len(x_model),), y, dtype=torch.long)
        if guidance == 1.0:
            v = model(x_model, tt, want)
        else:
            none_ = torch.full((len(x_model),), NO_LABEL, dtype=torch.long)
            v_free = model(x_model, tt, none_)
            v = v_free + guidance * (model(x_model, tt, want) - v_free)
    a = ABAR[level]
    eps = (1 - a).sqrt() * x_model + a.sqrt() * v
    return -eps / (1 - a).sqrt().clamp(min=1e-4)
