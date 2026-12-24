"""2D City FlowNet and 3D Coastal SphereFlowNet, plus exact empirical reference velocity."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.cities import (
    CHECKPOINTS_DIR,
    COUNTRY_CODES,
    NO_LABEL,
    data_fingerprint,
    load_cities,
    load_sphere,
    sphere_fingerprint,
    to_model,
)

FORMAT_VERSION = 1
PATH_TYPE = "independent_linear_gaussian_to_cities"


def interpolate(source: torch.Tensor, destination: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (1 - t[:, None]) * source + t[:, None] * destination


class FlowNet(nn.Module):
    """2D independent-coupling flow matching MLP with noise-gated Fourier features."""

    def __init__(self, hidden=256, depth=4, t_dim=64, n_freq=64, seed=0, n_classes=None):
        super().__init__()
        self.config = dict(
            hidden=hidden, depth=depth, t_dim=t_dim, n_freq=n_freq, seed=seed, n_classes=n_classes
        )
        self.label_emb = nn.Embedding(n_classes + 1, t_dim) if n_classes is not None else None
        g = torch.Generator().manual_seed(seed)
        scales = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]).repeat_interleave(n_freq // 5 + 1)[:n_freq]
        self.register_buffer("B", torch.randn(2, n_freq, generator=g) * scales)
        self.register_buffer("time_freqs", torch.exp(torch.linspace(0, math.log(64.0), t_dim // 2)))
        df, degrees, norm = load_cities()
        cities = torch.tensor(to_model(degrees, norm))
        self.register_buffer(
            "city_means",
            torch.stack(
                [cities[df.country.to_numpy() == code].mean(0) for code in COUNTRY_CODES]
                + [cities.mean(0)]
            ),
        )
        layers, width = [], 2 + 2 * n_freq + t_dim
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.SiLU()])
            width = hidden
        layers.append(nn.Linear(width, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        angle = t[:, None] * self.time_freqs
        time = torch.cat([angle.sin(), angle.cos()], dim=1)
        if self.label_emb is not None:
            y = torch.full_like(t, NO_LABEL, dtype=torch.long) if y is None else y
            time = time + self.label_emb(y)
        projection = 2 * math.pi * (x @ self.B)
        gate = torch.exp(-2 * math.pi**2 * (1 - t[:, None]) ** 2 * self.B.square().sum(0))
        velocity = self.net(torch.cat([x, gate * projection.sin(), gate * projection.cos(), time], dim=1))
        classes = (
            y if self.label_emb is not None and y is not None else torch.full_like(t, NO_LABEL, dtype=torch.long)
        )
        return torch.where((t == 0)[:, None], self.city_means[classes] - x, velocity)


class SphereFlowNet(nn.Module):
    """3D independent-coupling flow matching MLP for the 1,293 coastal Earth coordinates."""

    def __init__(self, hidden=256, depth=4, t_dim=64, n_freq=64, seed=0):
        super().__init__()
        self.config = dict(hidden=hidden, depth=depth, t_dim=t_dim, n_freq=n_freq, seed=seed)
        g = torch.Generator().manual_seed(seed)
        # Coastal points live on radius 8, so rescale frequencies by 1/8 relative to unit coordinates.
        scales = (
            torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0]).repeat_interleave(n_freq // 5 + 1)[:n_freq]
            / 8.0
        )
        self.register_buffer("B", torch.randn(3, n_freq, generator=g) * scales)
        self.register_buffer("time_freqs", torch.exp(torch.linspace(0, math.log(64.0), t_dim // 2)))
        xyz, _, _ = load_sphere()
        self.register_buffer("data_mean", torch.tensor(xyz.mean(0), dtype=torch.float32))
        layers, width = [], 3 + 2 * n_freq + t_dim
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.SiLU()])
            width = hidden
        layers.append(nn.Linear(width, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        angle = t[:, None] * self.time_freqs
        time = torch.cat([angle.sin(), angle.cos()], dim=1)
        projection = 2 * math.pi * (x @ self.B)
        gate = torch.exp(-2 * math.pi**2 * (1 - t[:, None]) ** 2 * self.B.square().sum(0))
        velocity = self.net(torch.cat([x, gate * projection.sin(), gate * projection.cos(), time], dim=1))
        return torch.where((t == 0)[:, None], self.data_mean[None, :] - x, velocity)


def load_city_flow(conditional: bool = False) -> FlowNet:
    path = CHECKPOINTS_DIR / ("cities_flow_cond.pt" if conditional else "cities_flow.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format_version") != FORMAT_VERSION or ck.get("method") != "flow_matching":
        raise ValueError(f"{path}: incompatible flow checkpoint")
    if ck["data_sha256"] != data_fingerprint():
        raise ValueError(f"{path}: city dataset fingerprint mismatch")
    model = FlowNet(**ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval()


def save_sphere_flow(path: Path, model: SphereFlowNet, validation: dict | None = None, training: dict | None = None):
    checkpoint = dict(
        format_version=1,
        method="sphere_flow_matching",
        config=model.config,
        model=model.state_dict(),
        data_sha256=sphere_fingerprint(),
        source="N(0,I)",
        validation=validation,
        training=training,
    )
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=path.name + ".") as folder:
        tmp = Path(folder) / "checkpoint.pt"
        torch.save(checkpoint, tmp)
        tmp.replace(path)


def load_sphere_flow() -> SphereFlowNet:
    path = CHECKPOINTS_DIR / "earth_flow.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("method") != "sphere_flow_matching" or ck.get("data_sha256") != sphere_fingerprint():
        raise ValueError(f"{path}: incompatible sphere flow checkpoint")
    model = SphereFlowNet(**ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval()


@torch.no_grad()
def city_velocity(
    model: FlowNet, x: torch.Tensor, t: torch.Tensor, country: int | None = None, guidance: float = 1.0
) -> torch.Tensor:
    if country is None:
        return model(x, t)
    wanted = torch.full((len(x),), country, dtype=torch.long)
    if guidance == 1.0:
        return model(x, t, wanted)
    free = model(x, t)
    if guidance == 0.0:
        return free
    return free + guidance * (model(x, t, wanted) - free)


@torch.no_grad()
def exact_velocity(x: torch.Tensor, t: float, targets: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """Exact conditional-average bridge velocity u*(x,t) = (E[c|x_t=x] - x)/(1-t) for t < 1."""
    if not 0.0 <= t < 1.0:
        raise ValueError("The discrete empirical field is singular at t=1")
    sigma = 1.0 - t
    out = []
    for chunk in x.split(chunk_size):
        logits = (
            -torch.cdist(chunk, t * targets, compute_mode="donot_use_mm_for_euclid_dist").square()
            / (2.0 * sigma**2)
        )
        mean = logits.softmax(1) @ targets
        out.append((mean - chunk) / sigma)
    return torch.cat(out)


@torch.no_grad()
def integrate_field(
    velocity_fn,
    initial: torch.Tensor,
    steps: int = 128,
    solver: str = "midpoint",
    t_start: float = 0.0,
    t_end: float = 1.0,
):
    """Integrate dx/dt = velocity_fn(x, t) from t_start to t_end using Euler or Midpoint."""
    x = initial.clone()
    path = [x.numpy().copy()]
    dt = (t_end - t_start) / steps
    for i in range(steps):
        t = t_start + i * dt
        u = velocity_fn(x, t)
        if solver == "midpoint":
            u = velocity_fn(x + 0.5 * dt * u, t + 0.5 * dt)
        x = x + dt * u
        if not torch.isfinite(x).all():
            raise RuntimeError("Non-finite ODE state encountered")
        path.append(x.numpy().copy())
    return np.asarray(path), np.linspace(t_start, t_end, steps + 1)
