"""Train & export Part 2 Residual NudgeNet models (nudge_tc & nudge_xtc_micro) to Float16 web assets.

Also writes a trimmed 2D world-map metadata.json, copies frozen cities_flow & cities_flow_cond
Float16 assets, and saves exact PyTorch reference metrics + parity check vectors.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.cities import (
    COUNTRY_CODES,
    COUNTRY_NAMES,
    labels as make_labels,
    load_cities,
    nearest_cities,
    to_degrees,
    to_model,
    world_rings,
)
from models.flow_net import city_velocity, integrate_field, interpolate, load_city_flow

PART2_DIR = Path("/Users/itzolas/Documents/AI/cuda_tutorial/tutorials/diffusion-guidance-nudge")
ASSETS_DIR = PART2_DIR / "assets"
PART1_ASSETS = ROOT / "web" / "assets"
CKPT_DIR = ROOT / "checkpoints"


class TimeOnlyNudgeNet(nn.Module):
    """Uniform-wind nudge network seeing ONLY (t, class) — no position x_t."""

    def __init__(self, n_classes: int = 9, hidden: int = 64, t_dim: int = 32):
        super().__init__()
        self.config = dict(n_classes=n_classes, hidden=hidden, t_dim=t_dim)
        self.label_emb = nn.Embedding(n_classes, t_dim)
        self.register_buffer("time_freqs", torch.exp(torch.linspace(0, math.log(32.0), t_dim // 2)))
        self.net = nn.Sequential(
            nn.Linear(t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        angle = t[:, None] * self.time_freqs
        h = torch.cat([angle.sin(), angle.cos()], dim=1) + self.label_emb(y)
        return self.net(h)


class ResidualNudgeNet(nn.Module):
    """1%-parameter position-aware residual nudge network Δ_φ(x_t, t, c)."""

    def __init__(
        self,
        n_classes: int = 9,
        hidden: int = 32,
        depth: int = 2,
        t_dim: int = 16,
        n_freq: int = 8,
        seed: int = 0,
    ):
        super().__init__()
        self.config = dict(n_classes=n_classes, hidden=hidden, depth=depth, t_dim=t_dim, n_freq=n_freq, seed=seed)
        self.label_emb = nn.Embedding(n_classes, t_dim)
        g = torch.Generator().manual_seed(seed)
        scales = torch.tensor([0.5, 1.0, 2.0, 4.0]).repeat_interleave(n_freq // 4 + 1)[:n_freq]
        self.register_buffer("B", torch.randn(2, n_freq, generator=g) * scales)
        self.register_buffer("time_freqs", torch.exp(torch.linspace(0, math.log(32.0), t_dim // 2)))
        layers = []
        width = 2 + 2 * n_freq + t_dim
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.SiLU()])
            width = hidden
        layers.append(nn.Linear(width, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        angle = t[:, None] * self.time_freqs
        time_h = torch.cat([angle.sin(), angle.cos()], dim=1) + self.label_emb(y)
        proj = 2 * math.pi * (x @ self.B)
        gate = torch.exp(-2 * math.pi**2 * (1 - t[:, None]) ** 2 * self.B.square().sum(0))
        return self.net(torch.cat([x, gate * proj.sin(), gate * proj.cos(), time_h], dim=1))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def train_residual(
    nudge: nn.Module,
    base: nn.Module,
    cities_t: torch.Tensor,
    y_all: torch.Tensor,
    steps: int = 6000,
    batch: int = 512,
    lr: float = 2.5e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    nudge.train()
    base.eval()
    opt = torch.optim.AdamW(nudge.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    n = len(cities_t)
    t0 = time.time()
    last_loss = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,))
        x1 = cities_t[idx]
        y = y_all[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand(batch) * 0.999 + 1e-4
        xt = interpolate(x0, x1, t)
        with torch.no_grad():
            v_base = base(xt, t)
        target = (x1 - x0) - v_base
        pred = nudge(xt, t, y)
        loss = (pred - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last_loss = float(loss.item())
    nudge.eval()
    return last_loss, time.time() - t0


def export_mlp_f16(out_dir: Path, name: str, model: nn.Module, extra: dict) -> None:
    chunks = []
    offset = 0

    def add_tensor(t: torch.Tensor) -> dict:
        nonlocal offset
        arr = t.detach().cpu().numpy().astype("<f2")
        info = {"offset": offset, "shape": list(arr.shape), "count": int(arr.size)}
        chunks.append(arr.tobytes())
        offset += arr.nbytes
        return info

    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append({"w": add_tensor(mod.weight), "b": add_tensor(mod.bias)})

    manifest = {"name": name, "dtype": "float16", "layers": layers, **extra}
    if getattr(model, "label_emb", None) is not None:
        manifest["label_emb"] = add_tensor(model.label_emb.weight)

    (out_dir / f"{name}.bin").write_bytes(b"".join(chunks))
    (out_dir / f"{name}.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"  exported {name:18s}: {offset / 1024:6.2f} KB (.bin)")


@torch.no_grad()
def evaluate_all(base, cond, nudge_tc, nudge_xtc, deg, y_np, norm):
    def eval_fn(vfn_factory, t_jump=0.0, w_jump=0.0, rest_steps=32, n_per=128):
        hits, kms, spreads = [], [], []
        for c_idx in range(len(COUNTRY_CODES)):
            g = torch.Generator().manual_seed(100 + c_idx)
            x0 = torch.randn(n_per, 2, generator=g)
            if t_jump > 0.0:
                t0 = torch.full((n_per,), 0.001)
                yv = torch.full((n_per,), c_idx, dtype=torch.long)
                v0 = base(x0, t0) + w_jump * nudge_xtc(x0, t0, yv)
                x_start = x0 + t_jump * v0
            else:
                x_start = x0
            path, _ = integrate_field(
                vfn_factory(c_idx), x_start, steps=rest_steps, solver="midpoint", t_start=t_jump, t_end=1.0
            )
            final_deg = to_degrees(path[-1], norm)
            _, idx_all = nearest_cities(final_deg, deg)
            hits.append(float((y_np[idx_all] == c_idx).mean()))
            dist_c, _ = nearest_cities(final_deg, deg[y_np == c_idx])
            kms.append(float(np.median(dist_c)))
            true_std = np.linalg.norm(deg[y_np == c_idx].std(axis=0))
            gen_std = np.linalg.norm(final_deg.std(axis=0))
            spreads.append(float(gen_std / max(true_std, 1e-6)))
        return {
            "hit_pct": round(100 * float(np.mean(hits)), 1),
            "min_hit_pct": round(100 * float(np.min(hits)), 1),
            "median_km": round(float(np.mean(kms)), 1),
            "spread": round(float(np.mean(spreads)), 2),
        }

    stats = {
        "params": {
            "base": count_params(base),
            "cond": count_params(cond),
            "nudge_tc": count_params(nudge_tc),
            "nudge_xtc": count_params(nudge_xtc),
        },
        "methods": {
            "uncond": eval_fn(lambda c: (lambda x, t: base(x, torch.full((len(x),), t)))),
            "cond_w1": eval_fn(lambda c: (lambda x, t: city_velocity(cond, x, torch.full((len(x),), t), c, 1.0))),
            "cfg_w2": eval_fn(lambda c: (lambda x, t: city_velocity(cond, x, torch.full((len(x),), t), c, 2.0))),
            "nudge_tc_w1": eval_fn(
                lambda c: (
                    lambda x, t: base(x, torch.full((len(x),), t))
                    + nudge_tc(x, torch.full((len(x),), t), torch.full((len(x),), c, dtype=torch.long))
                )
            ),
            "nudge_tc_w2": eval_fn(
                lambda c: (
                    lambda x, t: base(x, torch.full((len(x),), t))
                    + 2.0 * nudge_tc(x, torch.full((len(x),), t), torch.full((len(x),), c, dtype=torch.long))
                )
            ),
            "nudge_xtc_w1": eval_fn(
                lambda c: (
                    lambda x, t: base(x, torch.full((len(x),), t))
                    + nudge_xtc(x, torch.full((len(x),), t), torch.full((len(x),), c, dtype=torch.long))
                )
            ),
            "nudge_xtc_w2": eval_fn(
                lambda c: (
                    lambda x, t: base(x, torch.full((len(x),), t))
                    + 2.0 * nudge_xtc(x, torch.full((len(x),), t), torch.full((len(x),), c, dtype=torch.long))
                )
            ),
            "jump_065_w1": eval_fn(
                lambda c: (lambda x, t: base(x, torch.full((len(x),), t))), t_jump=0.65, w_jump=1.0, rest_steps=11
            ),
            "jump_080_w1": eval_fn(
                lambda c: (lambda x, t: base(x, torch.full((len(x),), t))), t_jump=0.80, w_jump=1.0, rest_steps=6
            ),
            "jump_050_w2": eval_fn(
                lambda c: (lambda x, t: base(x, torch.full((len(x),), t))), t_jump=0.50, w_jump=2.0, rest_steps=16
            ),
            "jump_010_w6": eval_fn(
                lambda c: (lambda x, t: base(x, torch.full((len(x),), t))), t_jump=0.10, w_jump=6.0, rest_steps=28
            ),
        },
    }

    # Nudge decay profile for Japan
    jp = COUNTRY_CODES.index("JP")
    g = torch.Generator().manual_seed(42)
    x0 = torch.randn(256, 2, generator=g)
    path, ts = integrate_field(
        lambda x, t: base(x, torch.full((len(x),), t))
        + nudge_xtc(x, torch.full((len(x),), t), torch.full((len(x),), jp, dtype=torch.long)),
        x0,
        steps=32,
        solver="midpoint",
    )
    decay = []
    for idx in [1, 4, 8, 12, 16, 20, 24, 28, 30]:
        t_val = float(ts[idx])
        xt = torch.tensor(path[idx], dtype=torch.float32)
        tv = torch.full((len(xt),), t_val)
        yv = torch.full((len(xt),), jp, dtype=torch.long)
        dn = nudge_xtc(xt, tv, yv)
        dc = cond(xt, tv, yv) - cond(xt, tv)
        vb = base(xt, tv)
        decay.append({
            "t": round(t_val, 3),
            "nudge": round(float(dn.norm(dim=1).mean()), 3),
            "cfg": round(float(dc.norm(dim=1).mean()), 3),
            "base": round(float(vb.norm(dim=1).mean()), 3),
            "cos": round(float(nn.functional.cosine_similarity(dn, dc, dim=1).mean()), 3),
        })
    stats["jp_decay"] = decay

    # Parity test reference inputs/outputs for JS verification
    test_x = torch.tensor([[-1.2, 0.8], [0.0, 0.0], [2.4, -1.5], [4.1, 2.2]], dtype=torch.float32)
    test_t = torch.tensor([0.05, 0.25, 0.60, 0.90], dtype=torch.float32)
    test_y = torch.tensor([7, 5, 2, 8], dtype=torch.long)  # JP, GR, BR, US
    stats["parity"] = {
        "x": test_x.tolist(),
        "t": test_t.tolist(),
        "y": test_y.tolist(),
        "nudge_tc": nudge_tc(test_x, test_t, test_y).tolist(),
        "nudge_xtc": nudge_xtc(test_x, test_t, test_y).tolist(),
        "base": base(test_x, test_t).tolist(),
    }
    return stats


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df, deg, norm = load_cities()
    y_np = make_labels(df)
    cities_t = torch.tensor(to_model(deg, norm), dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.long)

    base = load_city_flow(conditional=False)
    cond = load_city_flow(conditional=True)

    nudge_tc = TimeOnlyNudgeNet(len(COUNTRY_CODES), hidden=64, t_dim=32)
    nudge_xtc = ResidualNudgeNet(len(COUNTRY_CODES), hidden=32, depth=2, t_dim=16, n_freq=8, seed=0)

    print("Training Part 2 NudgeNet models on frozen cities_flow.pt...")
    l_tc, dt_tc = train_residual(nudge_tc, base, cities_t, y_t, steps=6000, seed=42)
    print(f"  nudge_tc ({count_params(nudge_tc):,} params): loss={l_tc:.3f} in {dt_tc:.1f}s")
    l_xtc, dt_xtc = train_residual(nudge_xtc, base, cities_t, y_t, steps=6000, seed=42)
    print(f"  nudge_xtc_micro ({count_params(nudge_xtc):,} params): loss={l_xtc:.3f} in {dt_xtc:.1f}s")

    # Save checkpoints inside diffusion_v3/checkpoints
    torch.save({"config": nudge_tc.config, "model": nudge_tc.state_dict()}, CKPT_DIR / "nudge_tc.pt")
    torch.save({"config": nudge_xtc.config, "model": nudge_xtc.state_dict()}, CKPT_DIR / "nudge_xtc_micro.pt")

    # Export Float16 web assets to Part 2 tutorial folder
    print("\nExporting Float16 web assets to", ASSETS_DIR)
    export_mlp_f16(
        ASSETS_DIR,
        "nudge_tc",
        nudge_tc,
        {"kind": "nudge_tc", "time_freqs": nudge_tc.time_freqs.detach().cpu().tolist()},
    )
    export_mlp_f16(
        ASSETS_DIR,
        "nudge_xtc_micro",
        nudge_xtc,
        {
            "kind": "nudge_xtc",
            "B": nudge_xtc.B.detach().cpu().tolist(),
            "time_freqs": nudge_xtc.time_freqs.detach().cpu().tolist(),
        },
    )

    # Copy frozen Part 1 flow assets for self-contained Part 2 deployment
    for fname in ["cities_flow.bin", "cities_flow.json", "cities_flow_cond.bin", "cities_flow_cond.json"]:
        shutil.copy2(PART1_ASSETS / fname, ASSETS_DIR / fname)
        print(f"  copied   {fname}")

    # Export compact 2D-only metadata (cities subsampled evenly for fast browser map + full means & world rings)
    rings_compact = [
        {
            "home": p["home"],
            "code": p["code"],
            "rings": [[[round(float(x), 2), round(float(y), 2)] for x, y in ring] for ring in p["rings"]],
        }
        for p in world_rings()
    ]
    # Keep all 12,948 cities for exact nearest-city hit-rate & km metrics in browser!
    country_means_model = [cities_t[y_np == i].mean(0).tolist() for i in range(len(COUNTRY_CODES))]
    world_mean_model = cities_t.mean(0).tolist()
    country_true_std_deg = [float(np.linalg.norm(deg[y_np == i].std(axis=0))) for i in range(len(COUNTRY_CODES))]
    meta = {
        "cities": [[round(float(x), 3), round(float(y), 3)] for x, y in deg],
        "city_countries": y_np.tolist(),
        "rings": rings_compact,
        "countries": [{"code": c, "name": COUNTRY_NAMES[c]} for c in COUNTRY_CODES],
        "prior_scale": [float(norm[1][0]), float(norm[1][1])],
        "country_means": country_means_model,
        "world_mean": world_mean_model,
        "country_std_deg": country_true_std_deg,
    }
    meta_raw = json.dumps(meta, separators=(",", ":"))
    (ASSETS_DIR / "metadata_2d.json").write_text(meta_raw)
    print(f"  exported metadata_2d.json  : {len(meta_raw) / 1024:6.1f} KB")

    # Compute exact verified stats & parity vectors
    stats = evaluate_all(base, cond, nudge_tc, nudge_xtc, deg, y_np, norm)
    (ASSETS_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
    print("\nVerified Part 2 Metrics:")
    for k, v in stats["methods"].items():
        print(f"  {k:16s}: {v}")
    print("\nJapan Nudge Decay:")
    for row in stats["jp_decay"]:
        print(f"  t={row['t']:.2f} | nudge={row['nudge']:5.2f} | cfg={row['cfg']:5.2f} | base={row['base']:5.2f} | cos={row['cos']:+.3f}")


if __name__ == "__main__":
    main()
