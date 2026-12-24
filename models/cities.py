"""Single source of truth for city coordinates, coastal sphere data, GeoJSON outlines, and metrics."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHECKPOINTS_DIR = ROOT / "checkpoints"

PRIOR_SCALE = 3.0
SPHERE_RADIUS = 8.0

COUNTRY_CODES = ["AR", "AU", "BR", "CI", "DE", "GR", "IN", "JP", "US"]
COUNTRY_NAMES = {
    "AR": "Argentina",
    "AU": "Australia",
    "BR": "Brazil",
    "CI": "Cote d'Ivoire",
    "DE": "Germany",
    "GR": "Greece",
    "IN": "India",
    "JP": "Japan",
    "US": "United States",
}
NO_LABEL = len(COUNTRY_CODES)


@lru_cache(maxsize=1)
def load_cities():
    """Return (df, degrees[N,2], norm=(centre, scale)) for the 12,948 nine-country cities.

    Model-space zero is deliberately Null Island (0 deg lon, 0 deg lat), not the data centroid.
    One data standard deviation spans PRIOR_SCALE = 3.0 model units, so a unit Gaussian prior
    sits over Null Island with spread ~27.88 deg lon by ~8.23 deg lat.
    """
    df = pd.read_csv(DATA_DIR / "cities.csv")
    deg = df[["lon", "lat"]].to_numpy(dtype=np.float32)
    norm = (np.zeros(2, dtype=np.float32), deg.std(axis=0) / PRIOR_SCALE)
    return df, deg, norm


@lru_cache(maxsize=1)
def load_sphere():
    """Return (xyz[M,3], degrees[M,2], metadata_rows) for the 1,293 coastal Earth locations."""
    xyz = np.load(DATA_DIR / "coastal_xyz.npy").astype(np.float32)
    deg = sphere_to_degrees(xyz).astype(np.float32)
    df = pd.read_csv(DATA_DIR / "coastal_cities.csv")
    names = [
        {"name": str(r.name), "country": str(r.country), "lon": float(r.lon), "lat": float(r.lat)}
        for r in df.itertuples(index=False)
    ]
    return xyz, deg, names


def labels(df: pd.DataFrame) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(COUNTRY_CODES)}
    return np.array([lookup[c] for c in df["country"]], dtype=np.int64)


def to_model(deg: np.ndarray, norm) -> np.ndarray:
    centre, scale = norm
    return (deg - centre) / scale


def to_degrees(x: np.ndarray, norm) -> np.ndarray:
    centre, scale = norm
    return x * scale + centre


def sphere_to_degrees(points: np.ndarray) -> np.ndarray:
    radius = np.linalg.norm(points, axis=-1)
    lat = np.degrees(np.arcsin(np.clip(points[..., 2] / np.maximum(radius, 1e-12), -1.0, 1.0)))
    lon = np.degrees(np.arctan2(points[..., 1], points[..., 0]))
    return np.stack([lon, lat], axis=-1)


def data_fingerprint() -> str:
    return hashlib.sha256((DATA_DIR / "cities.csv").read_bytes()).hexdigest()


def sphere_fingerprint() -> str:
    return hashlib.sha256((DATA_DIR / "coastal_xyz.npy").read_bytes()).hexdigest()


def nearest_cities(points: np.ndarray, reference: np.ndarray, chunk_size: int = 128):
    """Great-circle kilometres and indices to nearest reference point."""
    points = np.asarray(points, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    distances = np.empty(len(points))
    indices = np.empty(len(points), dtype=np.int64)
    lon2, lat2 = np.radians(reference).T
    for start in range(0, len(points), chunk_size):
        chunk = points[start : start + chunk_size]
        lon1, lat1 = np.radians(chunk).T
        h = (
            np.sin((lat2 - lat1[:, None]) / 2) ** 2
            + np.cos(lat1[:, None]) * np.cos(lat2) * np.sin((lon2 - lon1[:, None]) / 2) ** 2
        )
        km = 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
        indices[start : start + len(chunk)] = km.argmin(1)
        distances[start : start + len(chunk)] = km.min(1)
    return distances, indices


@lru_cache(maxsize=1)
def load_world_geojson() -> dict:
    return json.loads((DATA_DIR / "world.geojson").read_text())


class CountryPolygon:
    def __init__(self, rings):
        self.exterior = MplPath(rings[0])
        self.holes = [MplPath(ring) for ring in rings[1:]]

    def contains_points(self, points: np.ndarray) -> np.ndarray:
        inside = self.exterior.contains_points(points)
        for hole in self.holes:
            inside &= ~hole.contains_points(points)
        return inside


@lru_cache(maxsize=16)
def country_paths(codes: tuple[str, ...]):
    target = set(codes)
    out = []
    for feat in load_world_geojson()["features"]:
        if feat["properties"].get("ISO_A2") in target:
            geom = feat["geometry"]
            polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
            for poly in polys:
                out.append(CountryPolygon([np.asarray(ring) for ring in poly]))
    return out


@lru_cache(maxsize=1)
def world_rings():
    rings = []
    targets = set(COUNTRY_CODES)
    for feat in load_world_geojson()["features"]:
        geom = feat["geometry"]
        home = feat["properties"].get("ISO_A2") in targets
        code = feat["properties"].get("ISO_A2", "")
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            rings.append({"rings": poly, "home": home, "code": code})
    return rings
