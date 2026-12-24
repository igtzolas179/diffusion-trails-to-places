# Trails to Places — Diffusion & Flow Matching

**Live interactive tutorial (runs 100% in your browser, zero backend):**
👉 **https://igtzolas179.github.io/tutorials/diffusion-trails-to-places/**

An interactive, intuition-first visual tutorial uniting **DDPM**, **Score-Based Diffusion (DDIM)**, and **Flow Matching** through two concrete geographic worlds:

1. **3D Earth · Core ↔ Cities by the Sea** — 1,293 coastal locations on a radius-8 sphere around a unit-Gaussian core cloud (radius ≈ 1.7), with trained neural models for DDPM, Score/DDIM, and 3D Flow Matching (`SphereFlowNet`).
2. **2D Map · Null Island `(0, 0)` → 9 Countries** — 12,948 real cities across nine countries, uncentred so model origin is `(0°, 0°)`, with live toggles between Null Island rescaled routes (`z_t = √ā_t · x_t`), raw Gaussian states (`x_t`), Tweedie clean estimates (`E[x₀ | x_t]`), live score & velocity vector fields, and CFG guidance.

## Quick start

```bash
./run.sh                # starts PyTorch server + app at http://localhost:9000/
./run.sh serve-static   # tests the 100% static in-browser Float16 site at http://localhost:9001/
./run.sh build-static   # re-exports Float16 models and rebuilds docs/ for GitHub Pages
./run.sh test           # runs Python + JS-vs-PyTorch parity verification suite
```

### Deploy to GitHub Pages / VISxAI (zero backend!)
The `docs/` folder is a **100% self-contained static web bundle** (offline KaTeX, all 6 neural networks exported to Float16 `.bin` files ~290–485 KB each, pure-JS inference engine, and `.nojekyll`). To publish:
1. Push `diffusion_v3` to a GitHub repo.
2. Enable **Settings → Pages → Deploy from a branch → `main` / `/docs`**.
3. The live app automatically detects there is no Python server and runs all models directly in the visitor's browser (`In-browser Float16` badge). You can also test client mode on the local server via `http://localhost:9000/?client=1`.

All six trained checkpoints are included in `checkpoints/`:
- `cities_score.pt`, `cities_score_cond.pt` (2D `v`-prediction ScoreNet)
- `cities_flow.pt`, `cities_flow_cond.pt` (2D FlowNet)
- `earth_ddpm.pth` (3D coastal NoiseMLP)
- `earth_flow.pt` (3D coastal `SphereFlowNet`, retrainable via `./run.sh train-sphere-flow`)

## Structure

```text
diffusion_v3/
├── server.py                 # Single unified HTTP+JSON server (localhost:9000)
├── engine.py                 # Sampling + live score/velocity vector-field engine
├── models/
│   ├── cities.py             # Deduplicated data loader, GeoJSON polygons, geodesic metrics
│   ├── score_net.py          # 2D ScoreNet, DDPM/DDIM, Null Island rescaling, score/Tweedie
│   ├── flow_net.py           # 2D FlowNet, 3D SphereFlowNet, Euler/Midpoint ODE, exact field
│   └── earth_ddpm.py         # 3D Earth NoiseMLP, genuine forward dive, DDPM/DDIM surfacing
├── scripts/
│   └── train_sphere_flow.py  # Reproducible trainer for checkpoints/earth_flow.pt
├── data/                     # Single clean copy of cities.csv, world.geojson, coastal data
├── checkpoints/              # All 6 trained model checkpoints
├── web/                      # Zero-iframe SPA (index.html, styles.css, app.js, chapters.js, figures/)
└── tests/
    └── test_v3.py            # Automated math, checkpoint, and HTTP API tests
```
