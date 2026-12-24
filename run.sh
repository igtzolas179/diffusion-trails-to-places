#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

# Prefer local .venv, then parent AI/.venv, then system python3.
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/../.venv/bin/python" ]]; then
  PYTHON="$ROOT/../.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

cmd="${1:-serve}"
case "$cmd" in
  serve|app)
    exec "$PYTHON" "$ROOT/server.py" "${2:-9000}"
    ;;
  serve-static)
    echo "Serving 100% static client-side bundle at http://localhost:${2:-9001}/ (zero Python API)"
    exec "$PYTHON" -m http.server "${2:-9001}" --bind 127.0.0.1 --directory "$ROOT/docs"
    ;;
  build-static)
    "$PYTHON" "$ROOT/scripts/export_static.py"
    rm -rf "$ROOT/docs"
    cp -R "$ROOT/web" "$ROOT/docs"
    touch "$ROOT/docs/.nojekyll"
    echo "Built self-contained static GitHub Pages / VISxAI site in $ROOT/docs"
    ;;
  train-sphere-flow)
    exec "$PYTHON" "$ROOT/scripts/train_sphere_flow.py" "${@:2}"
    ;;
  test)
    "$PYTHON" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v
    if command -v node >/dev/null 2>&1; then
      node "$ROOT/tests/test_client_parity.js"
    fi
    ;;
  setup)
    if command -v uv >/dev/null 2>&1; then
      uv venv "$ROOT/.venv"
      uv pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/requirements.txt"
    else
      python3 -m venv "$ROOT/.venv"
      "$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
    fi
    echo "Environment ready at $ROOT/.venv"
    ;;
  *)
    cat <<EOF
Usage: ./run.sh [command]
  serve [port]         Start the unified v3 tutorial app (default: http://localhost:9000/)
  train-sphere-flow    Retrain the 3D coastal SphereFlowNet checkpoint
  test                 Run the math, model, and API test suite
  setup                Create a local .venv with required dependencies
EOF
    ;;
esac
