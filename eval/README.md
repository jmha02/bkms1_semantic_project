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

## 평가 설정

설정 이름은 팀 코드(`semop/domain.py`)의 파이프라인 이름과 같아요. 팀 설정의 세부값은 `scripts/run_rag_benchmark.py`와 같아요.

| 구분 | 설정 | 내용 |
|---|---|---|
| 팀 설정 (`--configs team`) | `Baseline1_Keyword` | 키워드 규칙으로 공원 판정, LLM 없음 |
| | `Baseline_RAG_Global` | 공원 전체에서 검색해 상위 20개를 9b로 판정 |
| | `Baseline_RAG_Pushdown` | 관계형 조건을 먼저 적용한 뒤 상위 5개를 9b로 판정 |
| | `Optimized_Pushdown` | 최적화 파이프라인, 2b로 판정 |
| | `Optimized_Cascade` | 2b로 판정하고 불확실 구간(0.3~0.7)만 9b로 넘김, 요약 포함. 질의마다 빈 캐시로 첫 실행(cold)한 뒤 재실행(warm)해서 `warm_*` 필드에 기록 (팀 표의 `Optimized_Cached`) |
| 추가 분석 | `Baseline2_Unoptimized` | 공원 전체를 LLM으로 판정 (pushdown 효과 비교) |
| | `Optimized_Large` | 9b 단독 (모델 크기 비교) |
| | `Optimized_Cascade_Wide` | 불확실 구간 0.2~0.9 (임계값 비교) |
| | `Optimized_Cascade_Wide_Cached` | 질의 간 캐시 재사용 |

## 실행 순서

```bash
conda activate semop
python eval/make_queries.py          # queries.csv (200개, seed 고정)
python eval/build_gold.py            # gold.jsonl

# 1) 팀 설정 5개, test 전체(156개)
python eval/run_eval.py --split test
# 2) 비싼 설정은 유형별로 고르게 뽑은 부분집합(22개)
python eval/run_eval.py --configs Baseline2_Unoptimized,Optimized_Large --split test --sample 30
# 3) 임계값 비교와 질의 간 캐시 재사용
python eval/run_eval.py --configs Optimized_Cascade_Wide,Optimized_Cascade_Wide_Cached --split test

# 메인 표 (results/eval/)
python eval/analyze_eval.py --configs Baseline1_Keyword,Baseline_RAG_Global,Baseline_RAG_Pushdown,Optimized_Pushdown,Optimized_Cascade
# 부분집합(22개) 비교
python eval/analyze_eval.py --configs Baseline1_Keyword,Baseline_RAG_Global,Baseline_RAG_Pushdown,Baseline2_Unoptimized,Optimized_Pushdown,Optimized_Large,Optimized_Cascade --out-dir results/eval/subset
# cascade 임계값·캐시 비교
python eval/analyze_eval.py --configs Optimized_Pushdown,Optimized_Cascade,Optimized_Cascade_Wide,Optimized_Cascade_Wide_Cached --out-dir results/eval/cascade
```

- 중간에 멈춰도 다시 실행하면 이어서 돌아가요. 이미 끝난 질의는 건너뛰어서 첫 실행(cold)의 비용이 보존됩니다.
- `--mock`: LLM 없이 전체 흐름만 점검하는 옵션이에요. 결과는 `results/eval/<parser>/mock/`에 저장돼요.
- **실제 소요 시간** (로컬 qwen3.5, 질의당 평균):
  - Baseline1_Keyword 0.2초, Baseline_RAG_Pushdown 3.6초, Baseline_RAG_Global 16초
  - Optimized_Pushdown 17초, Optimized_Cascade 21초, Optimized_Large 78초
  - Baseline2_Unoptimized 약 8분 (질의당 LLM 452회). 반드시 `--sample`로 줄여서 돌리세요.

## 해석할 때 주의할 점 (발표 '한계'에 포함 권장)

1. **정답 라벨의 신뢰도.** `park_ground_truth.csv` 226행은 모두 `verified` 상태예요. 다만 초안은 qwen3.5:9b가 만들었기 때문에(시스템과 같은 모델 계열) 검수 방식을 함께 적어 주세요. `label_agreement.py`로 50행을 2인이 독립 라벨링해 κ를 보고하면 정답 신뢰도를 수치로 보여줄 수 있어요.
2. **양성 공원 수** (226개 중): 기본 조건 120, 수변 77, 보행환경 134, 고령 138이에요. 라벨 범위(`--scope labeled`) 밖의 공원은 평가에 포함되지 않아요.
3. **RAG 베이스라인은 도보(보행망) 조건을 적용하지 않아요.** `build_baseline_rag`에 walking 처리가 없어요. C4에서 RAG가 지는 건 RAG 자체의 약점이 아니라 구현 범위 차이예요. RAG와 비교할 때는 C4를 빼고 보세요.
4. **C5(정량 전용)는 공원 조건 없이 처리돼요.** 질의에 공원 표현이 없으면 파서가 공원 조건을 넣지 않고, 모든 파이프라인이 공원 조인과 LLM 판정을 건너뛰어요(LLM 호출 0회, 요약 제외). 예전 결과(`no_park_unsupported` 오류 유형)와 비교할 때는 C5를 다시 돌려야 해요.
5. **규칙 파서(`--parser rule`)는 R(동의어) 질의의 말을 그대로 판정 문장으로 써요.** `물가를 따라 걸을 수 있는`처럼 정해진 단어가 아닌 표현은 태그로 바꾸지 않고 "물가를 따라 걸을 수 있는 공원이다."로 판정해요. 그래서 파서 표의 태그 슬롯은 R에서 채점하지 않고(빈 칸), 의미가 맞는지는 공원 단위 P/R/F1로 봐요. `--parser refine`을 주면 `run_query.py`처럼 이 문장을 LLM(large 모델)이 다듬어요(질의당 1회 호출이 비용에 포함됨). `--parser llm --parser-strategy hybrid`는 이 표현을 LLM이 태그로 분류하고, 태그가 하나도 안 나오면 질의의 말을 그대로 써요.
6. **조사 파싱 버그 수정 및 Hybrid 파서 도입.** `병원까지는 3km`를 10km로 읽던 정규식 누락(`_PLACE_PARTICLE`)을 수정해 B 표현 병원 조건이 100% 정상화됐습니다. 동의어(`R_synonym`)는 test 누수를 막기 위해 규칙 사전에 하드코딩하지 않고, **정량은 규칙 + 정성 의도만 경량 LLM 1회 호출하는 `--parser llm --parser-strategy hybrid`**로 해결했습니다 (`195/200 = 97.5%`, `R_synonym 16/20 = 80.0%`, `C5_no_park 28/28 = 100%`, 미공개 신규 동의어 `15/15 = 100%`, 상세: [Hybrid 검증 보고서](reports/hybrid_parser_validation.md)).
7. **최적화 전후(R4) 공정 비교 통제.** `SemExtract(..., output_prefix="park_")`를 도입해 `Baseline2_Unoptimized`와 `Optimized`가 LLM에 완전히 동일한 프롬프트·JSON 스키마를 전달하도록 통일했습니다. 또한 `--parser gold`, `--parser rule`, `--parser llm --parser-strategy hybrid`가 공통 `build_semantic_condition`을 사용해 조건 문구 차이에 의한 교란을 제거했습니다.


### 파서 분리 평가

`--parser`는 `rule`(결정적 베이스라인, 기본), `refine`(규칙 + 모르는 공원 표현만 LLM이 문장으로 정리), `llm`(기본 전략 `hybrid`, 비교 전략 `grounded`/`extract`), `gold`(정답 슬롯 직접 입력)를 지원합니다.
결과는 `results/eval/<parser>/` 아래에 저장하므로 서로 다른 파서 실행이 재개 처리에서 섞이지 않습니다.
`--mock`에는 `--parser rule`(기본) 또는 `--parser gold`를 사용하세요.

```bash
python eval/run_eval.py --parser llm --parser-strategy hybrid --parser-model qwen3.5:9b --split test  # 권장 E2E 평가
python eval/run_eval.py --parser gold --split test                                                    # Semantic Operator 분리 평가
python eval/run_eval.py --parser rule --split test                                                    # 규칙 파서 베이스라인 비교
python eval/run_eval.py --mock --parser gold --limit 2
```

슬롯 비교는 `semantic_tags`와 `park_required`를 직접 사용합니다. 생성 문장 속 키워드는 검사하지 않습니다.
`parser_error`, `parser_wall_s`, `parser_calls`, `parser_tokens`, `defaults_applied`,
`parse_warnings`를 기록하고, 파싱 실패도 누락하지 않고 실패 결과로 남깁니다.
총 호출·토큰·wall time에는 파싱 비용이 포함되며 `pipeline_wall_s`로 연산 시간도 구분합니다.
기존 동의어 20개는 회귀 집합으로 사용하고, 실제 LLM 파서의 성능은 새 표현 및 부정·조건 생략·복합 단위가 포함된 별도 집합에서 검증해야 합니다.


LLM 파서 전략은 `--parser-strategy grounded`(기본, 원문 후보 제한) 또는 `extract`(기존 추출)로 비교합니다. LLM 결과는 `results/eval/llm_grounded/`, `results/eval/llm_extract/`에 분리 저장하며 규칙/정답 슬롯 결과 경로는 유지합니다. 원문 후보 제한은 `ignored`와 함께 기록되며 [전략 비교 기록](parser/README.md)에 실제 모델 진단이 있습니다.

## 현재 수정본의 기존 평가셋 검증

실제 Ollama로 200개 파서 검사와 유형별 22개 파이프라인 비교를 수행했습니다. [검증 보고서](reports/revised_validation.md)에 Git 업로드 상태, 전체 결과, 라벨 정의 문제와 최적화 비교의 한계를 정리했습니다. 새 검사 도구는 `check_parser_bank.py`, 집계 도구는 `summarize_bank_validation.py`입니다. 원본 정답·라벨은 유지했고, 실행 실패를 빈 정답의 정답 처리로 세지 않도록 평가기를 수정했습니다. 현재 C5는 무조건 미지원 유형이 아닙니다.


설정 표의 'LLM 없음'은 키워드 공원 처리 단계에 해당합니다. `--parser llm`이면 키워드 설정에도 공통 파싱 호출이 들어가며 총비용에 포함됩니다. 실행 실패는 정답이 빈 집합이어도 0점이고, A/B 양쪽 실패를 표현 일관성 성공으로 세지 않습니다.
