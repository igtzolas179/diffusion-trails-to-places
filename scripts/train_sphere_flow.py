"""Train the 3D coastal SphereFlowNet so 3D DDPM, Score, and Flow are apples-to-apples neural models."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.cities import CHECKPOINTS_DIR, SPHERE_RADIUS, load_sphere, nearest_cities, sphere_to_degrees
from models.flow_net import SphereFlowNet, exact_velocity, integrate_field, interpolate, save_sphere_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=CHECKPOINTS_DIR / "earth_flow.pt")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    xyz_np, deg_np, _ = load_sphere()
    targets = torch.tensor(xyz_np, dtype=torch.float32, device=device)

    model = SphereFlowNet(seed=args.seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    print(f"Training SphereFlowNet on {len(targets)} coastal 3D points ({device}) for {args.steps} steps...", flush=True)
    for step in range(args.steps):
        idx = torch.randint(len(targets), (args.batch,), device=device)
        dest = targets[idx]
        src = torch.randn_like(dest)
        t = torch.rand(args.batch, device=device)
        xt = interpolate(src, dest, t)
        target_v = dest - src
        loss = (model(xt, t) - target_v).square().mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            for k, val in model.state_dict().items():
                if k in {"B", "time_freqs", "data_mean"}:
                    ema[k].copy_(val)
                else:
                    ema[k].mul_(0.999).add_(val, alpha=0.001)

        if step % 4000 == 0 or step == args.steps - 1:
            print(f"  step {step:6d}  loss {loss.item():.4f}  ({time.time() - t0:.1f}s)", flush=True)

    model.load_state_dict(ema)
    model = model.to("cpu").eval()

    # Validate against exact field and sample quality (256 samples, seed 42, matching earth_ddpm audit)
    targets_cpu = torch.tensor(xyz_np, dtype=torch.float32)
    gen = torch.Generator().manual_seed(42)
    init = torch.randn(256, 3, generator=gen)
    path, _ = integrate_field(
        lambda x, t: model(x, torch.full((len(x),), float(t))),
        init,
        steps=128,
        solver="midpoint",
    )
    finals = path[-1]
    radii = np.linalg.norm(finals, axis=1)
    km, _ = nearest_cities(sphere_to_degrees(finals), deg_np)

    field_errors = {}
    val_gen = torch.Generator().manual_seed(123)
    for t_val in (0.1, 0.3, 0.5, 0.7, 0.9):
        src = torch.randn(256, 3, generator=val_gen)
        dst = targets_cpu[torch.randint(len(targets_cpu), (256,), generator=val_gen)]
        xt = (1.0 - t_val) * src + t_val * dst
        with torch.no_grad():
            pred = model(xt, torch.full((256,), t_val))
            ref = exact_velocity(xt, t_val, targets_cpu)
            rel_err = float((pred - ref).norm() / ref.norm().clamp(min=1e-6))
        field_errors[f"t={t_val:.1f}"] = round(rel_err, 4)

    validation = {
        "samples": 256,
        "seed": 42,
        "steps": 128,
        "solver": "midpoint",
        "median_radius": round(float(np.median(radii)), 4),
        "median_radius_error": round(float(np.median(np.abs(radii - SPHERE_RADIUS))), 4),
        "median_km": round(float(np.median(km)), 2),
        "p95_km": round(float(np.percentile(km, 95)), 2),
        "relative_field_error": field_errors,
    }
    save_sphere_flow(args.output, model, validation=validation, training=vars(args) | {"output": str(args.output)})
    print(f"Saved {args.output} in {time.time() - t0:.1f}s")
    print("Validation:", validation)


if __name__ == "__main__":
    main()
