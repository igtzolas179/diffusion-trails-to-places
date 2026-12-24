"""Verification suite for Trails to Places (v3): math, checkpoints, engine, and HTTP server."""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

import engine
import server


class TestV3Engine(unittest.TestCase):
    def test_metadata_complete(self):
        meta = engine.metadata()
        self.assertEqual(len(meta["cities"]), 12948)
        self.assertEqual(len(meta["sphere"]), 1293)
        self.assertEqual(len(meta["countries"]), 9)
        self.assertEqual(meta["radius"], 8.0)

    def test_cities_null_island_and_tweedie(self):
        res = engine.sample({"method": "score", "dataset": "cities", "action": "generate", "n": 24, "seed": 7, "eta": 0.0})
        origin = np.asarray(res["origin_path"])
        latent = np.asarray(res["path"])
        tweedie = np.asarray(res["tweedie_path"])

        # Null Island rescaled path starts at exact (0, 0) and ends at the exact generated cities.
        self.assertTrue(np.allclose(origin[0], 0.0, atol=1e-5))
        self.assertTrue(np.allclose(origin[-1], latent[-1], atol=1e-4))
        self.assertTrue(np.isfinite(tweedie).all())
        self.assertGreater(res["stats"]["inside"], 16)

    def test_cities_conditional_cfg_japan(self):
        res = engine.sample({
            "method": "score", "dataset": "cities", "action": "generate",
            "country": "JP", "guidance": 2.0, "n": 32, "seed": 42, "eta": 0.0,
        })
        self.assertGreaterEqual(res["stats"]["inside"] / 32, 0.80)

    def test_cities_flow_modes_and_reverse_ode(self):
        bridges = engine.sample({"method": "flow", "dataset": "cities", "action": "generate", "mode": "bridges", "n": 16, "seed": 5})
        ode = engine.sample({"method": "flow", "dataset": "cities", "action": "generate", "mode": "field", "n": 16, "seed": 5, "steps": 64})
        rev = engine.sample({"method": "flow", "dataset": "cities", "action": "corrupt", "corrupt_mode": "ode_reverse", "n": 16, "seed": 5, "steps": 32})

        # Same seed gives identical Gaussian starting points between straight bridges and learned ODE.
        self.assertTrue(np.allclose(bridges["path"][0], ode["path"][0], atol=1e-4))
        self.assertGreater(ode["stats"]["inside"], 8)
        self.assertAlmostEqual(rev["levels"][0], 0.995, places=3)
        self.assertAlmostEqual(rev["levels"][-1], 0.0, places=3)

    def test_earth_dive_and_neural_surfacing(self):
        # Forward Markov dive: coastal radius 8 -> inner Gaussian core
        dive = engine.sample({"method": "ddpm", "dataset": "sphere", "action": "corrupt", "n": 32, "seed": 3})
        start_r = np.median(np.linalg.norm(np.asarray(dive["path"][0]), axis=1))
        end_r = np.median(np.linalg.norm(np.asarray(dive["path"][-1]), axis=1))
        self.assertAlmostEqual(start_r, 8.0, delta=0.05)
        self.assertLess(end_r, 2.5)
        self.assertTrue(len(dive["dive_origins"]) > 0)

        # All three neural models surface cleanly to radius 8, with expected straightness contrast
        ddpm_res = engine.sample({"method": "ddpm", "dataset": "sphere", "action": "generate", "n": 24, "seed": 42})
        score_res = engine.sample({"method": "score", "dataset": "sphere", "action": "generate", "n": 24, "seed": 42})
        flow4_res = engine.sample({"method": "flow", "dataset": "sphere", "action": "generate", "n": 24, "seed": 42, "steps": 4, "solver": "midpoint"})
        for res in (ddpm_res, score_res, flow4_res):
            self.assertAlmostEqual(res["stats"]["median_radius"], 8.0, delta=0.25)
            self.assertTrue(len(res["landings"]) > 0)
            self.assertIn("straightness", res["stats"])
        self.assertGreater(ddpm_res["stats"]["straightness"], 10.0)
        self.assertLess(flow4_res["stats"]["straightness"], 1.15)

    def test_vector_fields_score_classifier_and_flow(self):
        sf = engine.field({"method": "score", "dataset": "cities", "level": 500, "grid": True})
        cf = engine.field({"method": "score", "dataset": "cities", "country": "GR", "field_kind": "classifier", "level": 500, "grid": True})
        ff = engine.field({"method": "flow", "dataset": "cities", "field_kind": "learned", "level": 0.5, "grid": True})
        ef = engine.field({"method": "flow", "dataset": "cities", "field_kind": "exact", "level": 0.5, "grid": True})
        self.assertEqual(len(sf["positions"]), len(sf["vectors"]))
        self.assertTrue(np.isfinite(sf["vectors"]).all())
        self.assertTrue(np.isfinite(cf["vectors"]).all())
        self.assertFalse(np.allclose(sf["vectors"], cf["vectors"]))
        self.assertTrue(np.isfinite(ff["vectors"]).all())
        self.assertTrue(np.isfinite(ef["vectors"]).all())


class TestV3Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_routes_and_api(self):
        base = f"http://127.0.0.1:{self.port}"
        for path in ("/", "/styles.css", "/app.js", "/chapters.js", "/client_engine.js",
                     "/vendor/katex/katex.min.js", "/vendor/katex/katex.min.css",
                     "/assets/metadata.json", "/assets/earth_flow.bin", "/figures/05_score_field.png"):
            with urlopen(base + path) as r:
                self.assertEqual(r.status, 200)
                self.assertGreater(len(r.read()), 100)

        with urlopen(base + "/api/metadata") as r:
            meta = json.loads(r.read())
            self.assertEqual(len(meta["countries"]), 9)

        req = Request(
            base + "/api/sample",
            data=json.dumps({"method": "flow", "dataset": "sphere", "action": "generate", "n": 8, "seed": 1, "steps": 32}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            data = json.loads(r.read())
            self.assertEqual(data["n"], 8)
            self.assertAlmostEqual(data["stats"]["median_radius"], 8.0, delta=0.4)


if __name__ == "__main__":
    unittest.main()
