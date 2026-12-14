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

OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 nohup ollama serve > logs/ollama.log 2>&1 &
ollama pull qwen3.5:2b
ollama pull qwen3.5:9b
ollama pull bge-m3   # dense Korean embeddings for RAG baseline comparison

# Verify Ollama
curl http://127.0.0.1:11434/api/version
```

## Quickstart & Experiments

### 자연어 질의로 추천 받기 (`scripts/run_query.py`)

벤치마크 비교 없이 Optimized 파이프라인 하나로 질의에 답합니다. 실데이터(`data/seoul`)를 기본으로 쓰고, 질의 해석, 추천 아파트 표, 아파트별 적합 공원(이름과 거리), 추천 요약을 출력합니다.

```bash
python scripts/run_query.py \
  --query "마포구 15억 원 이하 아파트 중 횡단보도 없이 걸어갈 수 있는 공원이 있고, 그 공원에서 수변 산책을 즐길 수 있는 곳을 추천해줘."
```

- `--model`(기본 `qwen3.5:2b`), `--cascade-model`(기본 `qwen3.5:9b`, `none`이면 미사용), `--parse-model`(기본 cascade 모델, `none`이면 규칙 결과만 사용), `--top-k`(기본 10), `--data-dir`(기본 `data/seoul`), `--no-cache`, `--verbose`
- LLM 응답은 `data/seoul/query_cache.sqlite`에 캐시되어 같은 질의·공원은 다시 묻지 않습니다.
- 공원 성격을 아래 정해진 단어로 읽지 못한 질의(자유 문장, 거리만 있는 공원)는 `--parse-model`이 질의에서 공원 조건 한 문장만 뽑습니다(질의당 1회, 캐시됨). 뽑을 게 없으면 거리 안의 공원을 모두 통과시킵니다.

### 질의 해석 규칙 (`QueryParser.parse_rule`)

- 거리는 숫자가 앞에 오든(`800m 이내에 공원`, `10km 이내에 대형병원`) 뒤에 오든(`공원은 1km 이내`, `병원까지 도보 500m`) 해당 시설에 붙습니다.
- 질의에 `병원`이 없으면 병원 조건을 아예 넣지 않습니다(병원 단계 생략, 결과 표·요약에도 병원 없음). `대형병원/종합병원/대학병원`이면 대형병원만 봅니다. 병원을 언급했지만 거리가 없으면 10km를 씁니다.
- 병원 거리는 항상 직선거리입니다(`병원까지 도보 500m`도 직선 500m로 적용).
- 질의에 공원 관련 표현(`공원`, `산책`, `수변`, `녹지`)이 없거나 `공원은 상관없어`처럼 말하면 병원처럼 공원 조건을 아예 넣지 않습니다(공원 조인·LLM 판정 생략, 결과 표·요약에도 공원 없음). 이때 랭킹은 가격(낮을수록)과, 병원 조건이 있으면 병원 거리(가까울수록)로 매깁니다. `고령/노인`만 있고 공원 표현이 없으면 공원 조건으로 보지 않습니다.
- 공원 조건이 있는데 거리가 없으면 직선 500m(보행 질의면 도보 1km)입니다.
- 공원 성격(LLM 판정 문장, `ParsedQuery.park_condition_kind`)은 이렇게 정합니다.
  - `tags`: `수변`, `보행환경/상권`, `고령/노인`이 있으면 정해진 문장을 조합합니다.
  - `default`: 위 단어는 없고 `산책/휴식/쉬기`가 있으면 기본 문장("수변 또는 산책로와 휴식공간이 있고 경사가 완만하여 고령자도 쾌적하게 산책하기 적합한 공원이다.")을 씁니다.
  - `free`: 그 밖의 표현(`놀이터가 있는`, `물가를 따라 걸을 수 있는`)은 질의의 말을 그대로 판정 문장으로 씁니다(예: "놀이터가 있는 공원이다."). 규칙으로 뽑은 문장은 `run_query.py`에서 LLM이 다듬습니다.
  - `any`: 공원과 거리만 있으면(`500m 이내에 공원이 있는`) LLM 판정 없이 거리 안의 공원을 모두 통과시킵니다.
- `수변`이 있으면 "하천·호수·연못 등 실제 물가"를 요구하며, 분수·바닥분수·약수터만 있는 공원은 수변으로 보지 않습니다.
- 복합 조사도 처리합니다(`병원까지는 3km`, `공원까지도 800m`, `병원에서는 2km`).
- 규칙 파서의 정성 조건은 표준 도메인 키워드(`수변`, `보행환경`/`상권`, `고령`/`노인`)를 기준으로 `build_semantic_condition`에서 생성합니다. 평가셋 `R_synonym` 20개(전부 test split)의 동의어 문구는 데이터 누수를 막기 위해 규칙 사전에 하드코딩하지 않으며, 규칙 파서의 자연어 이해 한계로 분리 분석합니다.

### 모델 캐스케이드 기준

공원 적합성 판정(`SemSuitabilityFilter`)은 작은 모델이 먼저 판정하고 `P(true)`가 `0.2 < P(true) < 0.9`인 불확실한 경우만 큰 모델로 다시 판정합니다(`build_optimized(lo=0.2, hi=0.9)` 기본값). 최종 통과 여부는 마지막 판정 모델의 `answer`입니다. `run_experiments.py`의 비교 실험은 (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)를 별도로 비교합니다.

### 보행망·횡단보도 조건이 있는 자연어 질의

질의에 `도보`, `걸어서`, `걸어갈`, `횡단보도`, `보행망` 같은 표현이 있으면 기존 파이프라인(Baseline1 / Baseline2 / Optimized)에서 공원 공간조인(`join_parks`) 바로 뒤에 `walk_filter_parks` 단계가 추가됩니다. 이 단계는 직선거리 후보 쌍만 서울시 보행 링크(OA-21208, `data/seoul/walking/walk_edges.csv`, `walk_nodes.csv`)로 도보 거리를 계산해 다시 거릅니다. 나머지 단계(의미 필터, 랭킹, 요약)는 그대로입니다.

```bash
python examples/run_benchmark.py --data-dir data/seoul \
  --query "마포구 15억 원 이하 아파트 중 횡단보도 없이 걸어갈 수 있는 공원이 있고, 그 공원에서 수변 산책을 즐길 수 있는 곳을 추천해줘." \
  --model qwen3.5:2b --cascade-model qwen3.5:9b
```

- 도보 거리 상한: `공원까지 도보 700m`, `걸어서 1.2km 이내 공원`처럼 쓰면 그 값을, 없으면 1km를 씁니다. 랭킹의 공원 거리(`min_park_dist_m`)도 도보 거리로 바뀝니다.
- `횡단보도 없이 / 건너지 않고 / 피해서` 등은 횡단보도 링크(`is_crossing=1`)를 제외하고 경로를 찾습니다.
- 아파트와 공원은 각 CSV의 대표 좌표를 가장 가까운 보행 링크(최대 150m 직선 연결)에 붙여 계산합니다. 출입구 정보는 사용하지 않습니다. 링크 방향은 양방향으로 가정합니다.
- 보행 질의에서 `--data-dir`을 생략하면 `data/seoul`을 자동으로 사용합니다(샘플 데이터에는 보행망이 없습니다).
- `run_benchmark.py --skip-baseline2`: 공원 전체에 LLM을 호출하는 느린 Baseline2 비교를 건너뛰고 Optimized 추천 표를 함께 출력합니다.

### 공원 중복 제거

`parks.csv`는 서울 주요공원(숫자 id), 추가 주요공원(`MP…`), 전국도시공원 표준데이터(`NP…`)를 합친 것이라 같은 공원이 두 번 들어간 경우가 있습니다(예: `천호근린공원`(18)과 `천호공원`(MP0001)). `load_tables`는 기본으로 `semop/park_dedup.py`의 규칙으로 중복을 제거합니다(현재 1093곳 → 1051곳, 42곳 제거). 원본 CSV는 바꾸지 않습니다.

- 같은 구 안에서만 비교합니다.
- `name`: 출처가 다르고 핵심 이름(`근린공원`·`공원` 등 접미사와 비 NP 이름의 괄호 제거)이 같으며 350m 이내.
- `same_point`: 출처가 다르고 좌표가 5m 이내(이름이 달라도 같은 공원, 예: 자매근린공원 = 앙카라근린공원).
- `np_twin`: NP끼리 이름과 설명이 완전히 같고 350m 이내.
- 남기는 쪽: 정답 라벨이 있는 id > 숫자 id > MP > NP.
- 중복 목록 확인: `python -m semop.park_dedup data/seoul [--out dup.csv]`
- `run_experiments.py`, `run_rag_benchmark.py`는 라벨된 공원을 모두 평가하도록 `load_tables(..., dedupe_parks=False)`로 중복 제거를 끕니다.

### 알려진 한계

- **횡단보도 회피는 근사입니다.** 대표 좌표와 보행 링크를 잇는 최대 150m 직선 연결은 검증되지 않아 도로를 가로지를 수 있습니다. 반대로 좌표에서 가장 가까운 링크가 횡단보도이면 그 아파트–공원 쌍은 제외됩니다.
- **도보 계산은 공원에만 적용됩니다.** 병원까지는 직선거리입니다.
- **질의 해석은 규칙 기반입니다.** 공원과 무관한 보행 표현(예: `걸어갈 수 있는 상권`)도 질의에 `공원`이 있으면 공원 도보 조건이 됩니다. 거리와 시설 사이에 다른 숫자가 끼면(`500m 이내에 2개 이상 공원`) 거리를 읽지 못합니다. `1억 5천` 같은 가격 표현도 지원하지 않습니다.
- **실험 스크립트는 보행 조건을 반영하지 않습니다.** `run_experiments.py`의 정답 아파트(P@k) 계산은 직선거리만 쓰고, `run_rag_benchmark.py`의 RAG 파이프라인에는 보행 필터가 없습니다. 보행 질의로 실험 지표를 낼 때 주의하세요.
- **LLM 판정·요약 오류 가능성.** 공원 속성과 적합성은 공원 설명문만으로 판단하며, 요약 문장(SemAgg)이 표의 수치를 잘못 비교할 수 있습니다. 순위의 근거는 표의 `score`입니다.
- **실행 환경.** `semop` import 시 shapely, scipy, pyproj가 필요합니다(`pip install -e .`). Ollama는 요청을 하나씩 처리하므로 다른 실행이 돌고 있으면 대기하다 300초 후 시간 초과로 실패할 수 있습니다. `run_query.py`의 캐시는 `--data-dir`과 관계없이 기본적으로 `data/seoul/query_cache.sqlite`에 저장됩니다(`--cache`로 변경).

### 벤치마크 실행

```bash
# 1. Unit & integration tests (offline, no Ollama needed)
pytest -v

# 2. Offline dry-run benchmark (Baseline 1 vs Baseline 2 vs Optimized)
python examples/run_benchmark.py --mock

# 3. Fetch real Seoul Open Data Plaza datasets + merge National Urban Park Standard CSV
SEOUL_API_KEY="your-key" python scripts/prepare_data.py \
  --fetch-seoul-all \
  --national-parks data/raw/national_parks_seoul.csv \
  --national-with-facilities-only \
  --out-dir data/seoul

# 4. Generate ground-truth draft labels (review and verify before evaluation)
python scripts/create_label_template.py \
  --parks data/seoul/parks.csv \
  --out data/seoul/park_ground_truth.csv \
  --n 200 --judge-model qwen3.5:9b --cache data/seoul/judge_cache.sqlite

# 5. Run full R4/R5 evaluation suite (Gwanak-gu: Extraction, Cascade, End-to-End Pipelines)
python scripts/run_experiments.py \
  --data-dir data/seoul \
  --ground-truth data/seoul/park_ground_truth.csv \
  --query "서울시 관악구에서 10억 원 이하의 아파트 중 800m 이내에 공원이 있고, 10km 이내에 대형병원이 있는 아파트를 추천해줘." \
  --small-model qwen3.5:2b --large-model qwen3.5:9b \
  --batch-sizes 1,2,4 --workers 4 --extrapolate-parks 2000 \
  --out-dir results/seoul_qwen35_cascade

# 6. Run RAG (bge-m3) comparison & multi-query benchmark (e.g. Seocho-gu)
python scripts/run_rag_benchmark.py \
  --data-dir data/seoul \
  --ground-truth data/seoul/park_ground_truth.csv \
  --query "서울시 서초구에서 25억 원 이하의 아파트 중 1.2km 이내에 산책과 휴식에 적합한 공원이 있고, 10km 이내에 대형병원이 있는 아파트를 추천해줘." \
  --small-model qwen3.5:2b --large-model qwen3.5:9b --embed-model bge-m3 \
  --workers 4 --out-dir results/rag_benchmark
```

## Running on a GPU Server

- **Direct server run**: clone the repo, copy `data/seoul/` via `scp`, then run `bash scripts/setup_server.sh qwen3.5:2b qwen3.5:9b`.
- **Remote Ollama via SSH tunnel**: keep code/data locally and offload LLM calls to a GPU server:
  ```bash
  ssh -N -L 11435:127.0.0.1:11434 <user>@<gpu-server>
  OLLAMA_URL="http://127.0.0.1:11435" python scripts/run_experiments.py --data-dir data/seoul ...
  ```

## Project Structure

- `semop/llm.py`: `LLMClient` (Ollama `/api/chat` & `/api/embed`, retries/backoff, `rpm` limit, SQLite `DiskCache`, `CostTracker`, `parallel_map`)
- `semop/ops_semantic.py`: `SemExtract` (`dedup`, `batch_size`), `SemFilter` (logprobs cascade, `prefix`, failure tracking), `SemAgg`, `RAGFilter` (dense/TF-IDF top-k baseline), `check_columns`
- `semop/ops_relational.py`: `SQLFilter`, `SpatialJoin`, `GroupAgg`, `ScoreRank`, `KeywordExtract`, `KeywordFilter`
- `semop/domain.py`: `QueryParser`, `SemParkFeatureExtract`, `SemSuitabilityFilter`, `build_baseline1_keyword`, `build_baseline2_unoptimized`, `build_baseline_rag`, `build_optimized`
- `semop/sample_data.py`: `load_tables`, `make_sample_dataset`
- `semop/park_dedup.py`: 여러 출처를 합친 공원 데이터의 중복 제거
- `semop/walking_query.py`, `semop/walking_routes.py`, `semop/walking_filter.py`: 보행 질의 감지, 서울시 보행 링크 최단경로(`WalkingRouter`), 파이프라인용 `WalkingParkFilter`
- `semop/pipeline.py`: `Pipeline`, `PipelineResult`, `StepResult`
- `semop/eval.py`: `precision_recall_f1`, `field_accuracy`, `precision_at_k`, `recall_at_k`, `ranking_metrics`
- `scripts/`: `run_query.py`, `prepare_data.py`, `create_label_template.py`, `run_experiments.py`, `run_rag_benchmark.py`, `setup_server.sh`
- `examples/`: `run_benchmark.py`
- `tests/`: unit & integration tests (`pytest -v`)

### Hybrid / LLM 질의 파서 (`--parser llm --parser-strategy hybrid`)

`run_query.py`와 `run_benchmark.py`의 기본 오프라인 파서는 `rule`이며, 로컬 Ollama가 켜져 있을 때는 **`--parser llm --parser-strategy hybrid`**(기본 LLM 전략)를 권장합니다. `hybrid` 전략은 정량 조건(자치구·가격·거리·도보·횡단보도·공원 유무)을 결정적 규칙으로 정확히 추출하고, 공원이 요청된 경우에만 경량 LLM 호출 1회(`qwen3.5:9b`)로 정성 의도(`water`/`walkenv`/`senior`/`extra_condition`)를 해석합니다.

- 200개 질의 블라인드 검증 결과: **195/200 (97.5%)**, `test` **151/156 (96.8%)**, `R_synonym` **16/20 (80.0%)**, `C5_no_park` **28/28 (100%, LLM 0회)**, 미공개 신규 동의어 15개 **15/15 (100%)** ([Hybrid 파서 검증 보고서](eval/reports/hybrid_parser_validation.md)).
- 전체 슬롯을 LLM으로 추출하는 기존 실험 전략(`--parser-strategy grounded`, `100/200`)과의 비교 기록은 [수정본 검증 보고서](eval/reports/revised_validation.md)를 참고하세요.

```bash
python scripts/run_query.py --parser llm --parser-strategy hybrid --parser-model qwen3.5:9b \
  --query "관악구 10억 이하, 물가를 따라 걸을 수 있는 공원까지 800m, 병원까지는 3km인 아파트"
```

`semop/query_plan.py`의 `QueryIntent`는 원문 조건을 보관하고, `ParsedQuery`는 실행에 사용할 조건을 보관합니다. LLM은 원문 근거, 시설별 거리 표현과 방식, 공원 정성 조건을 추출합니다. 코드는 JSON 필드·타입·원문 근거·단위를 검증하고 미터/만원으로 변환합니다. LLM이 누락하거나 잘못 해석한 의미까지 원문 일치 검사로 보장할 수는 없으므로 실제 모델 평가는 별도로 필요합니다.

- 조건이 없는 시설은 `null`이며 조인하지 않습니다. 공원 없는 질의는 Semantic Operator도 실행하지 않습니다.
- 요청한 시설의 거리만 생략됐을 때 공원 직선 500m / 도보 1km / 병원 직선 10km를 적용하고 `defaults_applied`에 기록합니다. 정성 요구가 없으면 고령자·수변 조건을 추가하지 않습니다.
- 정성 요구는 원문을 유지합니다. 부정 조건은 부정 표현 그대로 전달하고, water/walkenv/senior 분류는 평가용으로만 사용합니다.
- 지원 범위는 자치구 1개, 가격 상한, 시설별 거리 상한, AND로 연결된 공원 필수·제외 조건입니다. 병원 도보거리, 시설 부재 요구, OR/범위/하한, 선호 조건의 랭킹 반영은 지원하지 않습니다. 모델은 해당 요구를 `unsupported`로 보고하도록 지시받습니다. 지원 범위 밖의 의미를 모델이 빠뜨리는 위험은 남아 있습니다.
- 검증 실패는 오류 정보를 포함해 한 번 더 추출합니다. 다시 실패하면 `QueryParseError`로 중단하며 규칙 파서나 기본값으로 숨기지 않습니다. 연결 실패도 규칙 파서로 대체하지 않습니다.
- `parse_rule`은 기존 실험 재현용입니다. 암묵적 조건·동의어·부정 처리 등의 기존 한계가 남아 있으며 경고를 표시합니다. 고정 조건으로 수행하는 `run_experiments.py`와 `run_rag_benchmark.py`는 기존 규칙 경로를 유지합니다.

평가에서는 `--parser llm`(전체 처리), `--parser rule`(규칙 비교), `--parser gold`(정답 슬롯으로 연산자만 평가)를 선택합니다. 정답 슬롯 평가는 자연어 이해 성능을 의미하지 않습니다. 파싱 실패·시간·호출 수·토큰을 기록하며 총비용에는 파싱도 포함합니다. 실제 모델 평가 전 모의 응답 테스트의 통과율을 자연어 파싱 정확도로 해석하지 마세요.

실제 Ollama로 2B/9B 파서를 비교한 진단과 남은 실패 사례는 [파서 진단 기록](eval/parser/README.md)을 참고하세요. 질의 해석 기본 모델은 `qwen3.5:9b`이며 `--parser-model`로 변경합니다. 행별 의미 판정 모델과 독립적으로 설정됩니다. 소규모 실제 모델 검사에서도 무관·부정·도보 범위·OR 해석 오류가 남아 있어 자유로운 자연어 입력의 정확성을 보증하지 않습니다.


기본 LLM 파서는 `--parser-strategy grounded`입니다. 질의에 등장하는 수량·자치구·원문 구절을 출력 후보로 제한하여 새 값 생성과 문구 재작성을 줄입니다. `ignored`에는 무관 조건을 따로 저장합니다. 이전 자유 추출 방식은 `--parser-strategy extract`로 비교할 수 있습니다. 입력은 80어절·4000자 이하이며, 원문 후보 제한이 의미 해석의 정확성까지 보장하지는 않습니다. [실제 비교 결과](eval/parser/README.md)에 개선 수치와 남은 오류를 함께 기록했습니다.
