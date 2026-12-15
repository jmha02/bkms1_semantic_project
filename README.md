# 팀 15 · 서울 아파트 추천 시스템

구·가격·병원 거리와 공원 도보 경로를 먼저 계산한 뒤, 남은 공원의 설명과 시설 목록에서 속성을 추출하고 질의에 맞는 공원을 판정합니다. 아파트별로 집계해 순위를 계산하고 선택적으로 요약을 생성합니다.

## 제출 코드 실행

압축을 푼 폴더 최상위에서 실행합니다. Linux x86-64, CPython 3.10.12에서 검증했습니다. Ubuntu에서 venv 생성이 실패하면 python3.10-venv 패키지를 설치하세요. 의존성 설치에는 인터넷이 필요합니다. 서울 CSV와 보행망, 질의 및 정답이 포함되어 있어 별도의 API 키는 필요 없습니다.

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux-py310.txt
python -m pytest -q
python examples/run_benchmark.py --mock
python eval/reproduce.py offline
~~~

마지막 명령은 6개 유형에서 A/B 그룹 단위로 추출한 22개 질의를 9개 설정으로 실행합니다. 모의 응답과 TF-IDF를 사용하므로 실행 경로 점검에만 사용하세요. 결과는 results/offline/rule/mock/summary.md에 기록합니다.

## 실제 모델 평가

Ollama를 설치하고 서버가 없는 경우 별도 터미널에서 실행합니다.

~~~bash
OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 ollama serve
~~~

가상환경을 활성화한 터미널에서 아래 명령을 실행합니다. 기본 주소는 http://127.0.0.1:11434 입니다. 다른 포트에서는 Ollama의 OLLAMA_HOST와 Python의 OLLAMA_URL을 같은 서버로 지정합니다.

~~~bash
ollama pull qwen3.5:2b
ollama pull qwen3.5:9b
ollama pull bge-m3
ollama list
python eval/reproduce.py smoke
python eval/check_parser_bank.py --strategy hybrid
~~~

- smoke는 test의 q022A/B(빈 정답), q033A(공원 조건 없음), q052A(병원·보행망·횡단보도)를 6개 설정으로 비교합니다. 파서 단독 검증은 dev 44개와 test 156개를 모두 사용하고 results/bank_validation/summary.csv를 만듭니다.
- 다음 두 명령은 수 시간이 걸릴 수 있습니다. main은 test 156개에 Keyword, RAG Global, RAG Pushdown, Optimized Pushdown, Cascade(0.3~0.7), Cascade Wide(0.2~0.9)를 적용합니다. cost는 동일한 22개 질의에서 Unoptimized와 Pushdown의 F1, 호출, 토큰, 시간을 비교합니다. 모두 하이브리드 파서와 라벨 공원 226개를 사용합니다.

~~~bash
python eval/reproduce.py main
python eval/reproduce.py cost
~~~

각 모드의 `results/<모드>/llm_hybrid/`에 설정별 JSONL, summary.md, table_overall.csv, table_paired.csv, 오류 사례와 그림이 생성됩니다. 재실행할 때는 새 경로를 지정하세요. 예를 들어 `python eval/reproduce.py smoke --out-dir results/smoke2`를 사용합니다. 재개와 지표 정의는 [평가 안내](eval/README.md), 실제 결과와 한계는 [검증 기록](VERIFICATION.md)을 참고하세요.

## 평가 입력 검증

제출한 eval/queries.csv와 eval/gold.jsonl을 그대로 사용하세요. 현재 라벨로 질의를 다시 샘플링하면 같은 seed에서도 다른 질의가 나옵니다. 고정 질의로 정답만 재계산하는 방법은 다음과 같습니다.

~~~bash
mkdir -p results
python eval/build_gold.py --out results/rebuilt.jsonl
cmp eval/gold.jsonl results/rebuilt.jsonl
~~~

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

실험용 grounded 및 extract 전략의 진단은 [파서 기록](eval/parser/README.md)에 있습니다. 평가용 --parser refine은 규칙으로 판별하지 못한 문구를 다듬는 별도 방식입니다. --parser gold는 정답 슬롯을 입력해 연산자만 평가합니다.
