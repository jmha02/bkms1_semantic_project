# BKMS1 Project 3: Semantic Operators

## Installation

```bash
# Python environment
conda create -n semop --override-channels -c conda-forge python=3.11 -y
conda activate semop
pip install -r requirements.txt

# Ollama (local LLM server)
# macOS:
brew install ollama
# Linux:
# curl -fsSL https://ollama.com/install.sh | sh

nohup ollama serve > ollama.log 2>&1 &

ollama pull qwen3.5:9b

# Check
curl http://127.0.0.1:11434/api/version
```

Set `OLLAMA_URL` to use a server on another host (default `http://127.0.0.1:11434`).

## Editable Install, Benchmark & Tests

```bash
pip install -e ".[dev]"
pytest -v

# Offline dry-run benchmark (Baseline 1 vs Baseline 2 vs Optimized)
python examples/run_benchmark.py --mock

# Live Ollama benchmark
python examples/run_benchmark.py --model gemma4:e2b --cascade-model gemma4:e4b

# Public data preparation & ground-truth labeling helper
python scripts/prepare_data.py --export-sample --out-dir data/sample
python scripts/prepare_data.py --parks raw/seoul_parks.csv --apartments raw/molit_apts.xlsx --hospitals raw/hospitals.csv --out-dir data/seoul
python scripts/create_label_template.py --parks data/seoul/parks.csv --out data/seoul/park_ground_truth_draft.csv --n 150 --judge-model gemma4:e4b

# Full R4/R5 experiment suite (CSV tables + summary.md + slide PNG charts)
python scripts/run_experiments.py --small-model gemma4:e2b --large-model gemma4:e4b --out-dir results/live
```

## Modules

- `semop/llm.py`: `LLMClient` (Ollama `/api/chat`, retries/backoff, `rpm` limit, SQLite `DiskCache`, `CostTracker`, `parallel_map`)
- `semop/ops_semantic.py`: `SemExtract` (`dedup`, `batch_size`), `SemFilter` (logprobs cascade, `prefix`, failure tracking), `SemAgg`, `check_columns`
- `semop/ops_relational.py`: `SQLFilter`, `SpatialJoin`, `GroupAgg`, `ScoreRank`, `KeywordExtract`, `KeywordFilter`
- `semop/domain.py`: `QueryParser`, `SemParkFeatureExtract`, `SemSuitabilityFilter`, `build_baseline1_keyword`, `build_baseline2_unoptimized`, `build_optimized`
- `semop/sample_data.py`: `load_tables`, `make_sample_dataset` (Seoul Gwanak-gu sample dataset + ground truth)
- `semop/pipeline.py`: `Pipeline`, `PipelineResult`, `StepResult`
- `semop/eval.py`: `precision_recall_f1`, `field_accuracy`, `precision_at_k`, `recall_at_k`, `ranking_metrics`
