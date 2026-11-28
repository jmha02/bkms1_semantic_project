#!/usr/bin/env bash
# Bootstrap script for running `semop` on a Linux GPU server.
# Usage: bash scripts/setup_server.sh [small_model] [large_model]
set -euo pipefail

SMALL_MODEL="${1:-gemma4:e2b}"
LARGE_MODEL="${2:-gemma4:e4b}"

echo "==> 1. Installing Python package with experiment & dev dependencies"
pip install -e ".[experiments,dev]"

echo "==> 2. Checking Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "==> Starting Ollama server with GPU parallelism enabled"
  OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=30m \
    nohup ollama serve > ollama.log 2>&1 &
  for _ in $(seq 1 15); do
    curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break || sleep 1
  done
fi

echo "==> 3. Pulling models: ${SMALL_MODEL}, ${LARGE_MODEL}"
ollama pull "${SMALL_MODEL}"
if [ "${LARGE_MODEL}" != "${SMALL_MODEL}" ]; then
  ollama pull "${LARGE_MODEL}"
fi

echo "==> 4. Running unit test suite"
pytest -v

echo "==> Ready! Run experiments with:"
echo "python scripts/run_experiments.py --data-dir data/seoul --ground-truth data/seoul/park_ground_truth.csv --small-model ${SMALL_MODEL} --large-model ${LARGE_MODEL} --workers 4 --out-dir results/server_run"
