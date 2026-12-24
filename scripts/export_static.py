"""Export all 6 checkpoints and geographic metadata to compact Float16 static web assets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.cities import (
    COUNTRY_CODES,
    COUNTRY_NAMES,
    SPHERE_RADIUS,
    labels,
    load_cities,
    load_sphere,
    world_rings,
)
from models import earth_ddpm, flow_net, score_net

ASSETS_DIR = ROOT / "web" / "assets"


def export_mlp(name: str, model: torch.nn.Module, extra: dict) -> None:
    """Export all Linear layers (plus optional label_emb) into a single Float16 binary + JSON manifest."""
    chunks = []
    offset = 0

    def add_tensor(t: torch.Tensor) -> dict:
        nonlocal offset
        arr = t.detach().cpu().numpy().astype("<f2")  # little-endian IEEE 754 float16
        nbytes = arr.nbytes
        info = {"offset": offset, "shape": list(arr.shape), "count": int(arr.size)}
        chunks.append(arr.tobytes())
        offset += nbytes
        return info

    layers = []
    for mod in model.net:
        if isinstance(mod, torch.nn.Linear):
            layers.append({"w": add_tensor(mod.weight), "b": add_tensor(mod.bias)})

    manifest = {"name": name, "dtype": "float16", "layers": layers, **extra}
    if getattr(model, "label_emb", None) is not None:
        manifest["label_emb"] = add_tensor(model.label_emb.weight)

    (ASSETS_DIR / f"{name}.bin").write_bytes(b"".join(chunks))
    (ASSETS_DIR / f"{name}.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"  exported {name:18s}: {offset / 1024:6.1f} KB (.bin) + {len(json.dumps(manifest)) / 1024:4.1f} KB (.json)")


def export_metadata() -> None:
    df, deg, norm = load_cities()
    city_labels = labels(df).tolist()
    xyz, _, coastal_info = load_sphere()

    rings_compact = []
    for poly in world_rings():
        rings_compact.append({
            "home": poly["home"],
            "code": poly["code"],
            "rings": [[[round(float(x), 2), round(float(y), 2)] for x, y in ring] for ring in poly["rings"]],
        })

    meta = {
        "cities": [[round(float(x), 3), round(float(y), 3)] for x, y in deg],
        "city_countries": city_labels,
        "sphere": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in xyz],
        "coastal_names": [[c["name"], c["country"]] for c in coastal_info],
        "rings": rings_compact,
        "countries": [{"code": c, "name": COUNTRY_NAMES[c]} for c in COUNTRY_CODES],
        "prior_scale": [float(norm[1][0]), float(norm[1][1])],
        "radius": float(SPHERE_RADIUS),
    }
    raw = json.dumps(meta, separators=(",", ":"))
    (ASSETS_DIR / "metadata.json").write_text(raw)
    print(f"  exported metadata.json     : {len(raw) / 1024:6.1f} KB")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    print("Exporting static web assets to", ASSETS_DIR)
    export_metadata()

    for cond, name in [(False, "cities_score"), (True, "cities_score_cond")]:
        m = score_net.load_city_score(conditional=cond)
        export_mlp(
            name,
            m,
            {
                "kind": "score_2d",
                "t_dim": m.t_dim,
                "B": m.B.detach().cpu().tolist(),
                "clean_means": m.clean_means.detach().cpu().tolist(),
                "bounds": [m.bounds[0].detach().cpu().tolist(), m.bounds[1].detach().cpu().tolist()],
            },
        )

    for cond, name in [(False, "cities_flow"), (True, "cities_flow_cond")]:
        m = flow_net.load_city_flow(conditional=cond)
        export_mlp(
            name,
            m,
            {
                "kind": "flow_2d",
                "B": m.B.detach().cpu().tolist(),
                "time_freqs": m.time_freqs.detach().cpu().tolist(),
                "city_means": m.city_means.detach().cpu().tolist(),
            },
        )

    earth_m = earth_ddpm.load_earth_ddpm()
    export_mlp("earth_ddpm", earth_m, {"kind": "earth_ddpm", "t_dim": earth_m.t_dim})

    sf_m = flow_net.load_sphere_flow()
    export_mlp(
        "earth_flow",
        sf_m,
        {
            "kind": "flow_3d",
            "B": sf_m.B.detach().cpu().tolist(),
            "time_freqs": sf_m.time_freqs.detach().cpu().tolist(),
            "data_mean": sf_m.data_mean.detach().cpu().tolist(),
        },
    )


if __name__ == "__main__":
    main()
