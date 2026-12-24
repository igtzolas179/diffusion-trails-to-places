"""Unified sampling and vector-field engine for Trails to Places (v3).

Supports DDPM, Score Diffusion (DDIM), and Flow Matching across both:
  - 2D Cities (12,948 cities in 9 countries, Null Island (0,0) coordinate convention)
  - 3D Earth (1,293 coastal locations on a radius-8 sphere, core-to-coasts geometry)
"""
from __future__ import annotations

import threading
import numpy as np
import torch

from models.cities import (
    COUNTRY_CODES,
    COUNTRY_NAMES,
    SPHERE_RADIUS,
    country_paths,
    load_cities,
    load_sphere,
    nearest_cities,
    sphere_to_degrees,
    to_degrees,
    to_model,
    world_rings,
)
from models import earth_ddpm, flow_net, score_net

torch.set_num_threads(2)
LOCK = threading.Lock()
MODELS: dict[tuple, torch.nn.Module] = {}

CITY_DF, CITY_DEGREES, NORM = load_cities()
CITY_MODEL = torch.tensor(to_model(CITY_DEGREES, NORM), dtype=torch.float32)
SPHERE_XYZ, SPHERE_DEGREES, COASTAL_INFO = load_sphere()
SPHERE_POINTS = torch.tensor(SPHERE_XYZ, dtype=torch.float32)


def get_model(dataset: str, method: str, conditional: bool = False):
    family = "flow" if method == "flow" else "diffusion"
    key = (dataset, family, bool(conditional and dataset == "cities"))
    if key not in MODELS:
        if dataset == "sphere":
            MODELS[key] = flow_net.load_sphere_flow() if family == "flow" else earth_ddpm.load_earth_ddpm()
        elif family == "flow":
            MODELS[key] = flow_net.load_city_flow(conditional=conditional)
        else:
            MODELS[key] = score_net.load_city_score(conditional=conditional)
    return MODELS[key]


def metadata() -> dict:
    return {
        "cities": CITY_DEGREES.tolist(),
        "sphere": SPHERE_XYZ.tolist(),
        "coastal_cities": COASTAL_INFO[:40],
        "rings": world_rings(),
        "countries": [{"code": c, "name": COUNTRY_NAMES[c]} for c in COUNTRY_CODES],
        "prior_scale": NORM[1].tolist(),
        "radius": SPHERE_RADIUS,
    }


def validate_sample(options: dict):
    if not isinstance(options, dict):
        raise ValueError("Expected an object of sampling settings")
    method = options.get("method", "score")
    dataset = options.get("dataset", "cities")
    action = options.get("action", "generate")
    mode = options.get("mode", "field")
    corrupt_mode = options.get("corrupt_mode", "ode_reverse")
    solver = options.get("solver", "midpoint")
    n = options.get("n", 64)
    seed = options.get("seed", 0)
    steps = options.get("steps", 128)
    eta = float(options.get("eta", 1.0 if method == "ddpm" else 0.0))
    guidance = float(options.get("guidance", 1.0))
    country = options.get("country", "")

    if method not in {"ddpm", "score", "flow"}:
        raise ValueError("Unknown method")
    if dataset not in {"cities", "sphere"}:
        raise ValueError("Unknown dataset")
    if action not in {"generate", "corrupt"}:
        raise ValueError("Unknown direction")
    if mode not in {"field", "bridges", "exact_field"}:
        raise ValueError("Unknown flow route mode")
    if corrupt_mode not in {"ode_reverse", "bridges"}:
        raise ValueError("Unknown flow corrupt mode")
    if solver not in {"midpoint", "euler"}:
        raise ValueError("Solver must be midpoint or euler")
    if type(n) is not int or not 1 <= n <= 250:
        raise ValueError("Samples must be an integer between 1 and 250")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a 32-bit nonnegative integer")
    if type(steps) is not int or not 4 <= steps <= 256:
        raise ValueError("ODE steps must be between 4 and 256")
    if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be between 0 and 1")
    if not np.isfinite(guidance) or not 0.0 <= guidance <= 4.0:
        raise ValueError("Guidance must be between 0 and 4")
    if not isinstance(country, str) or (country and country not in COUNTRY_CODES):
        raise ValueError("Unsupported country code")
    if dataset == "sphere" and country:
        country = ""
    return method, dataset, action, mode, corrupt_mode, solver, n, seed, steps, eta, guidance, country


def _path_straightness(path: np.ndarray) -> dict:
    """Compute median path length, straight chord length, and tortuosity (length / chord)."""
    if len(path) < 2:
        return {"median_length": 0.0, "median_chord": 0.0, "straightness": 1.0}
    diffs = np.diff(path, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    total_len = seg_lens.sum(axis=0)
    chord = np.linalg.norm(path[-1] - path[0], axis=-1)
    ratio = total_len / np.maximum(chord, 1e-6)
    return {
        "median_length": round(float(np.median(total_len)), 2),
        "median_chord": round(float(np.median(chord)), 2),
        "straightness": round(float(np.median(ratio)), 2),
    }


def _summarize(endpoints: np.ndarray, dataset: str, country: str, full_path: np.ndarray | None = None):
    degrees = to_degrees(endpoints, NORM) if dataset == "cities" else sphere_to_degrees(endpoints)
    if dataset == "cities":
        ref_mask = CITY_DF.country.eq(country).to_numpy() if country else np.ones(len(CITY_DF), dtype=bool)
        reference = CITY_DEGREES[ref_mask]
    else:
        reference = SPHERE_DEGREES

    valid = np.isfinite(degrees).all(1) & (np.abs(degrees) <= [180.0, 90.0]).all(1)
    distances = np.full(len(degrees), np.nan)
    indices = np.full(len(degrees), -1, dtype=np.int64)
    if valid.any():
        d, idx = nearest_cities(degrees[valid], reference)
        distances[valid] = d
        indices[valid] = idx

    stats = {
        "median_km": float(np.nanmedian(distances)) if valid.any() else None,
        "p95_km": float(np.nanpercentile(distances, 95)) if valid.any() else None,
        "invalid": int((~valid).sum()),
    }
    if full_path is not None:
        stats.update(_path_straightness(full_path))

    inside = np.zeros(len(degrees), dtype=bool)
    landings = []
    if dataset == "cities":
        codes = (country,) if country else tuple(COUNTRY_CODES)
        for poly in country_paths(codes):
            inside |= poly.contains_points(degrees)
        inside &= valid
        stats.update(inside=int(inside.sum()), outside=int((~inside).sum()))
    else:
        radii = np.linalg.norm(endpoints, axis=1)
        stats.update(
            median_radius=float(np.median(radii)),
            radius_error=float(np.median(np.abs(radii - SPHERE_RADIUS))),
        )
        for i in range(min(10, len(endpoints))):
            idx_i = int(indices[i])
            info = COASTAL_INFO[idx_i] if idx_i >= 0 else {"name": "Unknown", "country": ""}
            landings.append(
                {
                    "city": info["name"],
                    "country": info["country"],
                    "km": round(float(distances[i]), 1) if np.isfinite(distances[i]) else None,
                    "radius": round(float(radii[i]), 3),
                }
            )
    return degrees, stats, inside, landings


def _downsample_indices(length: int, max_frames: int = 161) -> np.ndarray:
    return np.unique(np.r_[np.linspace(0, length - 1, min(max_frames, length), dtype=int), length - 1])


def sample(options: dict) -> dict:
    (
        method,
        dataset,
        action,
        mode,
        corrupt_mode,
        solver,
        n,
        seed,
        steps,
        eta,
        guidance,
        country,
    ) = validate_sample(options)

    with LOCK, torch.inference_mode():
        gen = torch.Generator().manual_seed(seed)
        dim = 2 if dataset == "cities" else 3
        ref = CITY_MODEL if dataset == "cities" else SPHERE_POINTS
        if dataset == "cities" and country:
            ref = ref[torch.tensor(CITY_DF.country.eq(country).to_numpy().copy())]

        source = torch.randn(n, dim, generator=gen)
        origin_track = None
        tweedie_track = None
        dive_origins = []
        description = ""

        if method == "flow" and (mode == "bridges" or (action == "corrupt" and corrupt_mode == "bridges")):
            dest_idx = torch.randint(len(ref), (n,), generator=gen)
            destinations = ref[dest_idx]
            times = torch.linspace(0.0, 1.0, 129)
            path = ((1.0 - times[:, None, None]) * source + times[:, None, None] * destinations).numpy()
            levels = times.numpy()
            if action == "corrupt":
                path, levels = path[::-1].copy(), levels[::-1].copy()
                description = "Straight training bridges played in reverse (data → Gaussian source)."
                if dataset == "sphere":
                    dive_origins = [COASTAL_INFO[int(i)] for i in dest_idx[:10]]
            else:
                description = "Independent straight training bridges: each source is paired with a random training target."

        elif method == "flow" and action == "corrupt":
            # Genuine backward ODE integration from training places (t=0.995) back to Gaussian cloud (t=0).
            dest_idx = torch.randint(len(ref), (n,), generator=gen)
            destinations = ref[dest_idx]
            if dataset == "sphere":
                dive_origins = [COASTAL_INFO[int(i)] for i in dest_idx[:10]]
                model = get_model("sphere", "flow")
                v_fn = lambda x, t: model(x, torch.full((len(x),), float(t)))
            else:
                model = get_model("cities", "flow", bool(country))
                c_idx = COUNTRY_CODES.index(country) if country else None
                v_fn = lambda x, t: flow_net.city_velocity(model, x, torch.full((len(x),), float(t)), c_idx, guidance)
            path, levels = flow_net.integrate_field(
                v_fn, destinations, steps=steps, solver=solver, t_start=0.995, t_end=0.0
            )
            description = (
                f"Reverse ODE integration ({solver}, {steps} steps): learned transport field run backward from t=0.995 → 0."
            )

        elif action == "corrupt":
            dest_idx = torch.randint(len(ref), (n,), generator=gen)
            destinations = ref[dest_idx]
            if dataset == "cities":
                path, levels = score_net.forward_chain(destinations, gen)
                origin_track = score_net.forward_origin_path(path)
                description = "Forward VP Markov chain: each step shrinks signal and injects fresh unit Gaussian noise."
            else:
                dive_origins = [COASTAL_INFO[int(i)] for i in dest_idx[:10]]
                path, levels = earth_ddpm.forward_dive(destinations, gen)
                description = "Forward 3D Markov dive: coastal cities contract toward Earth's core into a unit Gaussian cloud."

        elif method == "flow":
            if mode == "exact_field":
                v_fn = lambda x, t: flow_net.exact_velocity(x, float(t), ref)
                path, levels = flow_net.integrate_field(
                    v_fn, source, steps=steps, solver=solver, t_start=0.0, t_end=0.995
                )
                description = (
                    f"Exact empirical conditional-average flow field ({solver}, {steps} steps, stopping at t=0.995 before the discrete singularity)."
                )
            elif dataset == "cities":
                model = get_model("cities", "flow", bool(country))
                c_idx = COUNTRY_CODES.index(country) if country else None
                v_fn = lambda x, t: flow_net.city_velocity(model, x, torch.full((len(x),), float(t)), c_idx, guidance)
                path, levels = flow_net.integrate_field(v_fn, source, steps=steps, solver=solver)
                g_note = f", guidance w={guidance:.1f}" if country else ""
                description = f"Learned city FlowNet integrated with {solver} ({steps} steps{g_note})."
            else:
                model = get_model("sphere", "flow")
                v_fn = lambda x, t: model(x, torch.full((len(x),), float(t)))
                path, levels = flow_net.integrate_field(v_fn, source, steps=steps, solver=solver)
                description = f"Learned 3D SphereFlowNet integrated with {solver} ({steps} steps) from core N(0,I) to coastal shell."

        elif dataset == "cities":
            model = get_model("cities", method, bool(country))
            c_idx = COUNTRY_CODES.index(country) if country else None
            actual_eta = 1.0 if method == "ddpm" else eta
            path, tweedie_track, levels = score_net.reverse(
                model,
                n,
                eta=actual_eta,
                y=c_idx,
                guidance=guidance,
                generator=torch.Generator().manual_seed(seed),
            )
            origin_track = score_net.origin_path(path)
            g_note = f", guidance w={guidance:.1f}" if country else ""
            if method == "ddpm":
                description = f"DDPM stochastic reverse chain (eta=1.0{g_note}) on the trained city v-predictor."
            else:
                label = "Deterministic DDIM (eta=0)" if actual_eta == 0 else f"Stochastic DDIM (eta={actual_eta:.2f})"
                description = f"{label}{g_note} on the trained city v-predictor."

        else:
            model = get_model("sphere", method)
            actual_eta = 1.0 if method == "ddpm" else eta
            path, tweedie_track, levels = earth_ddpm.reverse_surface(
                model, n, method=method, eta=actual_eta, generator=gen
            )
            if method == "ddpm":
                description = "Earth DDPM stochastic reverse surfacing (fixed beta variance) from core N(0,I) to radius-8 coasts."
            else:
                label = "Deterministic DDIM (eta=0)" if actual_eta == 0 else f"Stochastic DDIM (eta={actual_eta:.2f})"
                description = f"Earth denoiser interpreted as a score field, sampled with {label}."

        if not np.isfinite(path).all():
            raise RuntimeError("Sampler produced non-finite states")

        keep = _downsample_indices(len(path), 161)
        if dataset == "cities":
            display = to_degrees(path[keep], NORM)
            origin_display = to_degrees(origin_track[keep], NORM).tolist() if origin_track is not None else None
            tweedie_display = (
                to_degrees(tweedie_track[keep, : min(n, 64)], NORM).tolist()
                if tweedie_track is not None
                else None
            )
        else:
            display = path[keep]
            origin_display = None
            tweedie_display = (
                tweedie_track[keep, : min(n, 48)].tolist() if tweedie_track is not None else None
            )

        result = {
            "method": method,
            "dataset": dataset,
            "action": action,
            "mode": mode,
            "n": n,
            "seed": seed,
            "dimensions": dim,
            "path": display.tolist(),
            "origin_path": origin_display,
            "tweedie_path": tweedie_display,
            "levels": levels[keep].tolist(),
            "description": description,
            "stats": None,
            "inside": None,
            "finals": None,
            "landings": [],
            "dive_origins": [
                {"city": o["name"], "country": o["country"]} for o in dive_origins
            ],
        }

        if action == "generate":
            degrees, stats, inside, landings = _summarize(path[-1], dataset, country, full_path=path)
            result.update(
                stats=stats,
                inside=inside.tolist() if dataset == "cities" else None,
                finals=degrees.tolist(),
                landings=landings,
            )
        else:
            result["stats"] = _path_straightness(path)
        return result


def field(options: dict) -> dict:
    """Evaluate learned (or exact) score / velocity vector fields on a map grid or at 3D particles."""
    if not isinstance(options, dict):
        raise ValueError("Expected field query object")
    method = options.get("method", "score")
    dataset = options.get("dataset", "cities")
    field_kind = options.get("field_kind", "learned")
    country = options.get("country", "")
    guidance = float(options.get("guidance", 1.0))
    level = float(options.get("level", 0.5))
    grid = bool(options.get("grid", dataset == "cities"))

    if method not in {"score", "flow"}:
        raise ValueError("Field inspection supports score or flow")
    if dataset not in {"cities", "sphere"}:
        raise ValueError("Unknown dataset")
    if country and country not in COUNTRY_CODES:
        raise ValueError("Unsupported country")

    with LOCK, torch.inference_mode():
        if dataset == "cities" and grid:
            lons = np.linspace(-150.0, 165.0, 22, dtype=np.float32)
            lats = np.linspace(-52.0, 68.0, 11, dtype=np.float32)
            gx, gy = np.meshgrid(lons, lats)
            pts_deg = np.stack([gx.ravel(), gy.ravel()], axis=-1)
            x = torch.tensor(to_model(pts_deg, NORM), dtype=torch.float32)

            if method == "score":
                model = get_model("cities", "score", bool(country))
                c_idx = COUNTRY_CODES.index(country) if country else None
                lvl = max(1, min(score_net.T - 1, int(round(level))))
                if field_kind == "classifier" and c_idx is not None:
                    # Implicit classifier gradient: nabla_x log p(country | x_t) = s_cond - s_free.
                    s_cond = score_net.score_at(model, x, lvl, y=c_idx, guidance=1.0).numpy()
                    s_free = score_net.score_at(model, x, lvl, y=None, guidance=1.0).numpy()
                    s_model = s_cond - s_free
                else:
                    s_model = score_net.score_at(model, x, lvl, y=c_idx, guidance=guidance).numpy()
                # Gradients transform inversely to coordinate scaling: d/d(deg) = (1/scale) d/dx.
                vecs = s_model / NORM[1]
            else:
                t_val = min(0.99, max(0.0, level))
                if field_kind == "exact":
                    ref = CITY_MODEL
                    if country:
                        ref = ref[torch.tensor(CITY_DF.country.eq(country).to_numpy().copy())]
                    v_model = flow_net.exact_velocity(x, t_val, ref).numpy()
                else:
                    model = get_model("cities", "flow", bool(country))
                    c_idx = COUNTRY_CODES.index(country) if country else None
                    v_model = flow_net.city_velocity(
                        model, x, torch.full((len(x),), t_val), c_idx, guidance
                    ).numpy()
                # Velocities transform directly with coordinate scaling: d(deg)/dt = scale * dx/dt.
                vecs = v_model * NORM[1]

            return {
                "positions": pts_deg.tolist(),
                "vectors": vecs.tolist(),
                "level": level,
                "method": method,
                "field_kind": field_kind,
            }

        # Particle-local query (used for 3D sphere or explicit positions)
        pts = np.asarray(options.get("positions", []), dtype=np.float32)
        dim = 2 if dataset == "cities" else 3
        if pts.ndim != 2 or pts.shape[1] != dim or not 1 <= len(pts) <= 64:
            raise ValueError("Field positions must be 1..64 finite coordinates")
        x = torch.tensor(to_model(pts, NORM) if dataset == "cities" else pts, dtype=torch.float32)

        if method == "score":
            if dataset == "cities":
                model = get_model("cities", "score", bool(country))
                c_idx = COUNTRY_CODES.index(country) if country else None
                lvl = max(1, min(score_net.T - 1, int(round(level))))
                vecs = score_net.score_at(model, x, lvl, y=c_idx, guidance=guidance).numpy() / NORM[1]
            else:
                model = get_model("sphere", "score")
                lvl = max(1, min(999, int(round(level))))
                eps = model(x, torch.full((len(x),), lvl, dtype=torch.long))
                ab = earth_ddpm.SCHEDULE["alphas_cumprod"][lvl]
                vecs = (-eps / (1.0 - ab).sqrt().clamp(min=1e-4)).numpy()
        else:
            t_val = min(0.99, max(0.0, level))
            if field_kind == "exact":
                ref = SPHERE_POINTS if dataset == "sphere" else CITY_MODEL
                if dataset == "cities" and country:
                    ref = ref[torch.tensor(CITY_DF.country.eq(country).to_numpy().copy())]
                v_model = flow_net.exact_velocity(x, t_val, ref).numpy()
            elif dataset == "sphere":
                model = get_model("sphere", "flow")
                v_model = model(x, torch.full((len(x),), t_val)).numpy()
            else:
                model = get_model("cities", "flow", bool(country))
                c_idx = COUNTRY_CODES.index(country) if country else None
                v_model = flow_net.city_velocity(
                    model, x, torch.full((len(x),), t_val), c_idx, guidance
                ).numpy()
            vecs = v_model * NORM[1] if dataset == "cities" else v_model

        return {
            "positions": pts.tolist(),
            "vectors": vecs.tolist(),
            "level": level,
            "method": method,
            "field_kind": field_kind,
        }
