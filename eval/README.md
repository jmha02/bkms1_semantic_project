# 질의 단위 평가 (R5)

자연어 질의 200개로 서비스 전체(파서 → SQL/공간 조인 → SemExtract → SemFilter → 랭킹)를 평가하고,
베이스라인 및 최적화 설정과 **정확도·비용을 같은 질의 집합에서 비교**합니다.

## 구성

| 파일 | 역할 |
|---|---|
| `common.py` | 정답 규칙(`CONDITION_RULES`), 라벨 범위 데이터 로딩 |
| `make_queries.py` | 슬롯(구·가격·공원거리/도보·정성조건·병원)으로 질의 생성 → `queries.csv` |
| `build_gold.py` | 슬롯 + 공원 정답 라벨로 질의별 정답 아파트 집합 계산 → `gold.jsonl` |
| `run_eval.py` | 설정별로 질의를 실행하고 결과를 질의 단위로 기록 → `results/eval/<config>.jsonl` |
| `analyze_eval.py` | 표, 95% CI, 쌍대 비교, 오류 분류, 그림 → `results/eval/summary.md` |
| `label_agreement.py` | 공원 라벨의 2인 교차검수 (Cohen's κ) |

## 평가 설계 요약

**정답 생성.** 공원 라벨(`park_ground_truth.csv`)을 한 번만 만들고, 질의 정답은 슬롯과 라벨로 자동 계산합니다.
- 정답 아파트 = 구/가격 조건 ∧ (병원 조건) ∧ 거리 내 공원 중 **라벨이 정성 조건을 만족하는 공원이 1개 이상**
- 정성 조건 → 라벨 규칙 (`common.py`에서 수정 가능)
  - 조건 없음(기본): `suitable`
  - 수변: 기본(산책로 ∨ 쉼터) ∧ `has_water`
  - 보행환경: 기본 ∧ `has_walking_trail`
  - 고령: 기본 ∧ `senior_friendly` ∧ 경사≠급경사
- 구/가격/병원/직선거리 필터는 파이프라인 연산자와 **독립적으로 numpy로 재구현**했어요. 그래서 결정적 연산자의 오류도 잡힙니다. 도보 경로만 `WalkingParkFilter`를 재사용해요.
- 기본값 `--scope labeled`는 공원 테이블을 라벨이 있는 공원으로 제한해요. 그래야 모든 질의의 정답이 확정됩니다.

**질의 200개 구성** (`make_queries.py` 기본값)

| 유형 | 내용 | 개수 |
|---|---|---|
| C1_default | 정량 + 기본 정성 조건 | 36 |
| C2_single_tag | 정량 + 정성 조건 1개 | 44 |
| C3_multi_tag | 정량 + 정성 조건 2개 | 28 |
| C4_walking | 보행망 도보거리(+횡단보도 회피) | 44 |
| C5_no_park | 정량 전용(공원 조건 없음). 시스템이 LLM을 불필요하게 쓰는지 보는 대조군 | 28 |
| R_synonym | 파서 키워드가 없는 동의어 표현. 강건성 확인 | 20 |

- 기본 질의 90개를 **표현 A/B 두 가지**로 써요. 같은 정답이 나오는지로 패러프레이즈 일관성을 측정합니다.
- 정답이 있는 지역을 중심으로 표본을 뽑고, **정답이 빈 질의는 약 10%만** 의도적으로 포함해요.
- dev(25%)는 프롬프트·임계값 튜닝용, test는 최종 보고용이에요. **최종 수치는 test로만 보고**하세요.

**지표**
- 정확도: 아파트 집합 Precision/Recall/F1, 정확히 일치한 비율(exact match), P@k
- 파서: 슬롯별 정확도
- 의미 연산자: 파싱이 맞은 질의만 대상으로 공원 단위 P/R/F1(micro). 파서 오류와 분리해서 볼 수 있어요.
- 비용: LLM 호출 수, 입력·출력 토큰, 실행시간, 캐시 히트, 실패 수, 모델별 호출 수(cascade 승급률)
- 통계: 질의 부트스트랩 95% CI, 기준 설정 대비 쌍대 ΔF1(승/패/무)

## 실행 순서

```bash
conda activate semop
python eval/make_queries.py          # queries.csv (200개, seed 고정)
python eval/build_gold.py            # gold.jsonl

# 1) 저렴한 설정은 test 전체(150개)
python eval/run_eval.py --configs keyword,rag_pushdown,optimized_small,optimized_cascade --split test
# 2) 비싼 설정은 유형별로 고르게 뽑은 부분집합
python eval/run_eval.py --configs unoptimized,optimized_large,rag_global --split test --sample 30
# 3) 캐시 효과(질의 간 재사용)
python eval/run_eval.py --configs optimized_cascade_cached --split test

python eval/analyze_eval.py --ref optimized_cascade
# 부분집합 설정끼리만 비교하려면:
python eval/analyze_eval.py --configs unoptimized,optimized_large,optimized_cascade,keyword --ref optimized_cascade
```

- 중간에 멈춰도 다시 실행하면 이어서 돌아가요. 이미 끝난 질의는 건너뛰어서 첫 실행(cold)의 비용이 보존됩니다.
- `--mock`: LLM 없이 전체 흐름만 점검하는 옵션이에요. 결과는 `results/eval/mock/`에 저장돼요.
- **예상 소요 시간** (로컬 qwen3.5 기준, 질의 3개로 측정):
  - keyword: 0초
  - optimized_small: 약 30초/질의
  - optimized_cascade: 약 45초/질의
  - 그래서 test 150개를 cascade로 돌리면 약 2시간이에요.
  - unoptimized는 공원 전체에 대해 LLM을 호출하므로 질의당 약 400회 호출이에요. 반드시 `--sample`로 줄여서 돌리세요.

## 해석할 때 주의할 점 (발표 '한계'에 포함 권장)

1. **정답 라벨의 신뢰도.** `park_ground_truth.csv` 226행은 모두 `verified` 상태예요. 다만 초안은 qwen3.5:9b가 만들었기 때문에(시스템과 같은 모델 계열) 검수 방식을 함께 적어 주세요. `label_agreement.py`로 50행을 2인이 독립 라벨링해 κ를 보고하면 정답 신뢰도를 수치로 보여줄 수 있어요.
2. **양성 공원 수** (226개 중): 기본 조건 120, 수변 77, 보행환경 134, 고령 138이에요. 라벨 범위(`--scope labeled`) 밖의 공원은 평가에 포함되지 않아요.
3. **RAG 베이스라인은 도보(보행망) 조건을 적용하지 않아요.** `build_baseline_rag`에 walking 처리가 없어요. C4에서 RAG가 지는 건 RAG 자체의 약점이 아니라 구현 범위 차이예요. RAG와 비교할 때는 C4를 빼고 보세요.
4. **C5(정량 전용)는 서비스가 지원하지 않는 유형이에요.** 파서가 항상 기본 공원 조건을 붙이기 때문에 F1이 낮게 나오는 게 정상이에요. 라우팅 한계로 분석하면 됩니다.
5. **이미 발견된 파서 버그:** "대형병원**까지는** 3km"처럼 '까지는'이 붙으면 병원 거리를 읽지 못하고 기본값 10km를 써요. 그래서 B 표현의 병원 슬롯 정확도가 50~64%로 떨어져요.
