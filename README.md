# BKMS1 Project 3: Semantic Operators (`semop`)

Urban-engineering apartment recommendation system combining deterministic relational/spatial operators (`DuckDB`, `Pandas`) with LLM-based semantic operators (`Ollama`).

## Installation

```bash
# Python environment
conda create -n semop --override-channels -c conda-forge python=3.11 -y
conda activate semop
pip install -e ".[experiments,dev]"

# Ollama (local LLM server)
# macOS:
brew install ollama
# Linux:
# curl -fsSL https://ollama.com/install.sh | sh

OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 nohup ollama serve > ollama.log 2>&1 &
ollama pull gemma4:e2b
ollama pull gemma4:e4b

# Verify Ollama
curl http://127.0.0.1:11434/api/version
```

## Quickstart & Experiments

```bash
# 1. Unit & integration tests (offline, no Ollama needed)
pytest -v

# 2. Offline dry-run benchmark (Baseline 1 vs Baseline 2 vs Optimized)
python examples/run_benchmark.py --mock

# 3. Fetch real Seoul Open Data Plaza datasets (parks, apartments, hospitals)
SEOUL_API_KEY="your-key" python scripts/prepare_data.py --fetch-seoul-all --out-dir data/seoul

# 4. Generate ground-truth draft labels using a judge model
python scripts/create_label_template.py \
  --parks data/seoul/parks.csv \
  --out data/seoul/park_ground_truth.csv \
  --n 150 --judge-model gemma4:e4b --cache data/seoul/judge_cache.sqlite

# 5. Run full R4/R5 evaluation suite (CSV tables, error_cases.csv, summary.md, PNG charts)
python scripts/run_experiments.py \
  --data-dir data/seoul \
  --ground-truth data/seoul/park_ground_truth.csv \
  --query "서울시 관악구에서 10억 원 이하의 아파트 중 1.5km 이내에 수변 산책이 가능한 공원이 있고, 10km 이내에 대형병원이 있는 아파트를 추천해줘." \
  --small-model gemma4:e2b --large-model gemma4:e4b --batch-sizes 1,4 --workers 2 \
  --out-dir results/seoul_live
```

## Running on a GPU Server

- **Direct server run**: clone the repo, copy `data/seoul/` via `scp`, then run `bash scripts/setup_server.sh gemma4:e2b gemma4:e4b`.
- **Remote Ollama via SSH tunnel**: keep code/data locally and offload LLM calls to a GPU server:
  ```bash
  ssh -N -L 11435:127.0.0.1:11434 <user>@<gpu-server>
  OLLAMA_URL="http://127.0.0.1:11435" python scripts/run_experiments.py --data-dir data/seoul ...
  ```

## Project Structure

- `semop/llm.py`: `LLMClient` (Ollama `/api/chat`, retries/backoff, `rpm` limit, SQLite `DiskCache`, `CostTracker`, `parallel_map`)
- `semop/ops_semantic.py`: `SemExtract` (`dedup`, `batch_size`), `SemFilter` (logprobs cascade, `prefix`, failure tracking), `SemAgg`, `check_columns`
- `semop/ops_relational.py`: `SQLFilter`, `SpatialJoin`, `GroupAgg`, `ScoreRank`, `KeywordExtract`, `KeywordFilter`
- `semop/domain.py`: `QueryParser`, `SemParkFeatureExtract`, `SemSuitabilityFilter`, `build_baseline1_keyword`, `build_baseline2_unoptimized`, `build_optimized`
- `semop/sample_data.py`: `load_tables`, `make_sample_dataset`
- `semop/pipeline.py`: `Pipeline`, `PipelineResult`, `StepResult`
- `semop/eval.py`: `precision_recall_f1`, `field_accuracy`, `precision_at_k`, `recall_at_k`, `ranking_metrics`
- `scripts/`: `prepare_data.py`, `create_label_template.py`, `run_experiments.py`, `setup_server.sh`
- `examples/`: `run_benchmark.py`
- `tests/`: unit & integration tests (`pytest -v`)
