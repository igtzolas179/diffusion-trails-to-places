/**
 * End-to-end verification of pure-JS client_engine.js:
 *  1) Numerical parity against PyTorch across all 6 Float16-exported neural networks.
 *  2) End-to-end client-side sampling & vector-field checks (Null Island, CFG Greece, 4-step Earth Flow, DDPM dive).
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const ASSETS = path.join(ROOT, 'docs', 'assets');
const {
  ClientEngine,
  scoreNetForward,
  flow2DForward,
  flow3DForward,
  earthDDPMForward,
} = require(path.join(ROOT, 'docs', 'client_engine.js'));

// Shim fetch() to read from local docs/assets for offline Node verification.
global.fetch = async url => {
  const rel = url.replace(/^assets\//, '');
  const full = path.join(ASSETS, rel);
  const buf = fs.readFileSync(full);
  return {
    ok: true,
    json: async () => JSON.parse(buf.toString('utf8')),
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
};

function getPyTorchReferences() {
  const py = fs.existsSync(path.join(ROOT, '.venv/bin/python'))
    ? path.join(ROOT, '.venv/bin/python')
    : path.join(ROOT, '../.venv/bin/python');
  const script = `
import json, sys, torch
sys.path.insert(0, ${JSON.stringify(ROOT)})
from models import score_net, flow_net, earth_ddpm
x2 = torch.tensor([[0.25, -0.4], [-1.1, 0.85], [0.0, 0.0]], dtype=torch.float32)
x3 = torch.tensor([[1.5, -2.0, 3.2], [-4.0, 1.2, -1.8], [0.2, 0.3, -0.5]], dtype=torch.float32)
out = {}
with torch.no_grad():
    m = score_net.load_city_score(False)
    out['cities_score'] = m(x2, torch.full((3,), 400, dtype=torch.long)).tolist()
    mc = score_net.load_city_score(True)
    out['cities_score_cond'] = mc(x2, torch.full((3,), 400, dtype=torch.long), torch.full((3,), 5, dtype=torch.long)).tolist()
    f = flow_net.load_city_flow(False)
    out['cities_flow'] = f(x2, torch.full((3,), 0.45)).tolist()
    fc = flow_net.load_city_flow(True)
    out['cities_flow_cond'] = fc(x2, torch.full((3,), 0.45), torch.full((3,), 7, dtype=torch.long)).tolist()
    ed = earth_ddpm.load_earth_ddpm()
    out['earth_ddpm'] = ed(x3, torch.full((3,), 350, dtype=torch.long)).tolist()
    ef = flow_net.load_sphere_flow()
    out['earth_flow'] = ef(x3, torch.full((3,), 0.55)).tolist()
print(json.dumps(out))
`;
  return JSON.parse(execFileSync(py, ['-c', script], { encoding: 'utf8' }));
}

async function main() {
  const refs = getPyTorchReferences();
  const eng = new ClientEngine('assets');
  await eng.loadMetadata();

  const x2 = new Float32Array([0.25, -0.4, -1.1, 0.85, 0.0, 0.0]);
  const x3 = new Float32Array([1.5, -2.0, 3.2, -4.0, 1.2, -1.8, 0.2, 0.3, -0.5]);

  const cases = [
    ['cities_score', async () => scoreNetForward(await eng.loadModel('cities_score'), x2, 3, 400, null)],
    ['cities_score_cond', async () => scoreNetForward(await eng.loadModel('cities_score_cond'), x2, 3, 400, 5)],
    ['cities_flow', async () => flow2DForward(await eng.loadModel('cities_flow'), x2, 3, 0.45, null)],
    ['cities_flow_cond', async () => flow2DForward(await eng.loadModel('cities_flow_cond'), x2, 3, 0.45, 7)],
    ['earth_ddpm', async () => earthDDPMForward(await eng.loadModel('earth_ddpm'), x3, 3, 350)],
    ['earth_flow', async () => flow3DForward(await eng.loadModel('earth_flow'), x3, 3, 0.55)],
  ];

  console.log('=== PyTorch Float32 vs. Client JS Float16 Parity ===');
  for (const [name, fn] of cases) {
    const jsOut = await fn();
    const pyOut = refs[name].flat();
    let maxErr = 0;
    for (let i = 0; i < pyOut.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(jsOut[i] - pyOut[i]));
    }
    console.log(`  ${name.padEnd(20)} max |JS - PyTorch| = ${maxErr.toExponential(2)}`);
    assert(maxErr < 0.02, `${name} exceeded parity tolerance: ${maxErr}`);
  }

  console.log('=== Client-Side End-to-End Sampling & Fields ===');
  const nullIsland = await eng.sample({ method: 'score', dataset: 'cities', action: 'generate', n: 16, seed: 42, eta: 0 });
  assert(Math.hypot(...nullIsland.origin_path[0][0]) < 1e-6, 'Null Island start must be (0,0)');
  assert(nullIsland.stats.inside >= 12, `Expected >=12/16 inside cities, got ${nullIsland.stats.inside}`);
  console.log(`  2D Score DDIM: ${nullIsland.stats.inside}/16 inside, path/chord=${nullIsland.stats.straightness}x`);

  const flowEarth4 = await eng.sample({ method: 'flow', dataset: 'sphere', action: 'generate', n: 32, seed: 42, steps: 4, solver: 'midpoint' });
  assert(Math.abs(flowEarth4.stats.median_radius - 8.0) < 0.15, `4-step Flow radius off: ${flowEarth4.stats.median_radius}`);
  assert(flowEarth4.stats.straightness < 1.15, `4-step Flow tortuosity too high: ${flowEarth4.stats.straightness}`);
  console.log(`  3D Flow 4-step: median r=${flowEarth4.stats.median_radius.toFixed(3)}, med_km=${flowEarth4.stats.median_km.toFixed(1)}, path/chord=${flowEarth4.stats.straightness}x`);

  const earthDive = await eng.sample({ method: 'ddpm', dataset: 'sphere', action: 'corrupt', n: 24, seed: 7 });
  assert(earthDive.dive_origins.length > 0 && earthDive.stats.straightness > 10, 'Earth dive check failed');
  console.log(`  3D Earth Dive: ${earthDive.dive_origins[0].city} -> core, path/chord=${earthDive.stats.straightness}x`);

  const clsField = await eng.field({ method: 'score', dataset: 'cities', country: 'GR', field_kind: 'classifier', level: 500, grid: true });
  assert(clsField.vectors.length === 242 && clsField.vectors.every(v => Number.isFinite(v[0]) && Number.isFinite(v[1])));
  console.log(`  Implicit Classifier (Greece): ${clsField.vectors.length} finite grid arrows`);

  console.log('ALL CLIENT PARITY & END-TO-END CHECKS PASSED.');
}

main().catch(err => { console.error(err); process.exit(1); });
