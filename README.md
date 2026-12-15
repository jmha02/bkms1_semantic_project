# 서울 아파트 추천 시스템
> **BKMS1 HW3: Semantic Operator 기반 데이터 처리 시스템의 구축, 평가 및 최적화**

자연어로 입력한 지역, 가격, 병원 거리, 공원 조건에 맞춰 아파트를 추천합니다. 거리와 가격으로 후보를 먼저 좁히고, 공원 설명과 시설 목록을 읽어 산책로·수변·경사 등 정성 조건을 판단합니다.

## 설치

Linux, Python 3.10 기준입니다. 실행에 필요한 서울시 데이터와 보행망은 `data/seoul/`에 있습니다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[Ollama](https://ollama.com/)를 설치하고 서버가 꺼져 있으면 별도 터미널에서 `ollama serve`를 실행합니다.

```bash
ollama pull qwen3.5:2b
ollama pull qwen3.5:9b
ollama pull bge-m3  # RAG 비교 실험용
```

## 추천 예시

```bash
python scripts/run_query.py --parser llm --parser-strategy hybrid --verbose \
  --query "영등포구 17억 이하 아파트 중 횡단보도 없이 도보 800m 이내에 산책과 휴식에 적합한 공원이 있고, 3km 이내에 병원이 있는 곳을 추천해줘."
```

`--verbose`를 붙이면 단계별 처리 건수와 LLM 호출 수가 표시됩니다. 이 예시에서 공원까지는 보행망을 따라 거리를 계산하고, 병원까지는 직선거리를 사용합니다. 순위와 거리는 결과 표에서 확인할 수 있습니다.

## 상세 발표자료 실험 1–3

```bash
python scripts/run_experiments.py --data-dir data/seoul
python scripts/run_rag_benchmark.py
```

첫 명령은 속성 추출, 캐스케이드 임계값, 관악구 추천 결과를 비교합니다. 두 번째는 검색 개수별 RAG 성능과 서초구 추천 결과를 비교합니다. 결과는 각각 `results/latest/`와 `results/rag_benchmark/`에 저장됩니다.

## 질의별 평가

```bash
python eval/check_parser_bank.py    # 질의 파싱 정확도 (200개)
python eval/reproduce.py smoke      # 실제 모델로 4개 질의 실행
python eval/reproduce.py main       # 테스트 질의 156개로 추천 성능 비교
python eval/reproduce.py cost       # 질의 22개로 필터 적용 전후 비용 비교
```

`main`은 Keyword, RAG 2종, Pushdown, Cascade 2종을 비교합니다. 질의별 평가는 하이브리드 파서와 정답 라벨이 있는 공원 226곳을 대상으로 합니다. 전체 실험은 수 시간이 걸릴 수 있습니다.

파서 결과는 `results/bank_validation/summary.csv`, 추천 결과는 `results/<모드>/llm_hybrid/summary.md`에 저장됩니다. 같은 실험을 다시 실행할 때는 `--out-dir results/main2`처럼 새 경로를 지정합니다.

모델 없이 실행 흐름만 확인하려면 `python eval/reproduce.py offline`을 실행합니다. 단위 테스트는 `python -m pytest -q`로 실행합니다.
