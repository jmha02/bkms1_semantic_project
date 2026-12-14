# Hybrid QueryParser 검증 보고서 — 2026-12-12

## 설계 요약 (`QueryParser.parse_hybrid`, `--parser llm --parser-strategy hybrid`)

`semop` 전체 시스템의 핵심 원칙(**정량 조건은 결정적 연산으로, 정성 의미 해석만 LLM으로**)을 앞단 Query Parser에도 동일하게 적용했습니다.

- **정량 슬롯 (결정적 규칙)**: 자치구, 매매가 상한, 공원·병원 거리(복합 조사 `까지는`/`까지도`/`에서는` 포함), 도보·횡단보도 회피, 공원 요구 유무(`park_required`)를 규칙으로 추출 → 수치·지역 할루시네이션 0%, 공원 없는 질의(`C5_no_park`)는 LLM 호출 0회.
- **정성 슬롯 (경량 LLM 분류기, `qwen3.5:9b`)**: `park_required=True`일 때만 1회 호출하여 `water`, `walkenv`, `senior`, `extra_condition`을 구조화 추출 → `test` 셋 동의어 문구를 사전에 하드코딩하지 않고 임의의 한국어 의역을 해석.
- **프롬프트 통제**: `dev` 44개에서만 1회 보정(`40/44 → 44/44`) 후 프롬프트를 고정하고, `test` 156개(및 `R_synonym` 20개)와 별도 신규 미공개 동의어 15개에 대해 완전 블라인드 평가를 수행했습니다.

## 파서 4종 비교 (`eval/queries.csv` 200개)

| 파서 | 전체 (200) | dev (44) | test (156) | C1~C4 (152) | C5_no_park (28) | R_synonym (20) | 파싱 실패 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 원본 규칙 파서 (`HEAD`, 12/8) | 114/200 (57.0%) | 28/44 | 86/156 | 114/152 | 0/28 | 0/20 (0.0%) | 0 |
| 조사 수정 규칙 파서 (`parse_rule`) | 152/200 (76.0%) | 38/44 | 114/156 | 152/152 | 0/28 | 0/20 (0.0%) | 0 |
| 전체 LLM 파서 (`grounded`, `9b`) | 100/200 (50.0%) | 17/44 | 83/156 | 77/152 | 15/28 | 8/20 (40.0%) | 73 |
| **Hybrid 파서 (`hybrid`, `9b`)** | **195/200 (97.5%)** | **44/44 (100%)** | **151/156 (96.8%)** | **151/152 (99.3%)** | **28/28 (100%)** | **16/20 (80.0%)** | **0** |

- 세부 집계: [hybrid_parser_summary.csv](hybrid_parser_summary.csv)
- 정량 4개 슬롯(`district`, `max_price_manwon`, `park`, `hospital`)은 200개 전량 **200/200 (100.0%)** 일치.
- Form A **90/90 (100.0%)**, Form B **89/90 (98.9%)**, `C5_no_park` **28/28 (100.0%, LLM 0회)**.
- 남은 오답 5건(`q046B`, `r006`, `r007`, `r009`, `r011`): 모두 `"~ 공원까지 걸어서 800m/1km"` 도보 구문이 앞의 `"물가를 따라 걸을 수 있는"`/`"주변 보행환경과 상권이 괜찮은"`과 결합했을 때 `qwen3.5:9b`가 `water` 또는 `walkenv`를 놓친 사례(블라인드 유지를 위해 `test` 결과에 맞춘 추가 튜닝은 하지 않음).

## 미공개 신규 동의어 15개 일반화 검증 (Anti-Leakage)

`eval/queries.csv`와 프롬프트 예시에 등장하지 않은 15개 새로운 표현(`강가에서 조깅`, `할머니가 편하게 산책`, `마트와 카페가 가까운`, `호숫가 풍경 + 부모님`, `하천 + 생활인프라`, `연세 드신 분 + 동네 상가`, `한강변`, `그늘이 넉넉하고 조용한` 추가 요구, `공원은 필요 없고` 등)으로 검증한 결과 **15/15 (100.0%)** 일치했습니다.

## 재현 명령

```bash
python eval/check_parser_bank.py --strategy hybrid --model qwen3.5:9b --out-dir results/bank_validation_hybrid_9b
python eval/run_eval.py --parser llm --parser-strategy hybrid --parser-model qwen3.5:9b --configs team --split test
```
