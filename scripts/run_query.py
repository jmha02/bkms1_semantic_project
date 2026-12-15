"""
Answer one natural-language apartment query with the Optimized pipeline (no benchmarking).

SQL filter -> hospital/park spatial joins (+ walking-network check for 도보/횡단보도 queries)
-> LLM park feature extraction -> LLM suitability filter (small model, uncertain rows
escalated to the cascade model) -> ranking -> LLM recommendation summary.

Park and hospital steps run only when the query asks for them. A park with a distance but
no wording about the kind of park keeps every park in range (no park LLM calls).

Usage:
    python scripts/run_query.py --query "마포구 15억 원 이하 아파트 중 횡단보도 없이 걸어갈 수 있는 공원이 있고, 그 공원에서 수변 산책을 즐길 수 있는 곳을 추천해줘."
    python scripts/run_query.py --query "..." --model qwen3.5:2b --cascade-model qwen3.5:9b --top-k 5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semop import CostTracker, LLMClient, QueryParser, build_optimized, load_tables  # noqa: E402


def _describe(pq) -> list[str]:
    lines = []
    if pq.district:
        lines.append(f"지역: {pq.district}")
    if pq.max_price_manwon is not None:
        lines.append(f"가격: {pq.max_price_manwon / 10_000:g}억 원 이하")
    if not pq.has_park:
        lines.append("공원: 조건 없음 (질의에 공원 언급이 없어 공원 조인·판정 생략)")
    elif pq.park_max_walk_m is not None:
        cross = ", 횡단보도 없이" if pq.avoid_crossings else ""
        lines.append(f"공원: 도보 {pq.park_max_walk_m:g}m 이내{cross} (서울시 보행망 기준)")
    elif pq.park_required:
        lines.append(f"공원: 직선 {pq.park_max_dist_m:g}m 이내")
    if pq.hospital_max_dist_m is not None:
        kind = "대형병원" if pq.require_large_hospital else "병원"
        lines.append(f"{kind}: 직선 {pq.hospital_max_dist_m:g}m 이내")
    if pq.has_park:
        if pq.semantic_condition is None:
            lines.append("공원 조건: 없음 (거리 안에 공원이 있으면 통과, LLM 판정 생략)")
        else:
            source = " (질의 문장 그대로)" if pq.park_condition_kind == "free" else ""
            lines.append(f"공원 조건(LLM 판단){source}: {pq.semantic_condition}")
    for key, value in pq.defaults_applied.items():
        lines.append(f"기본 정책 적용: {key} = {value:g}m")
    lines.extend(pq.parse_warnings)
    return lines


def _parks_by_apartment(parks: pd.DataFrame) -> dict[str, str]:
    out = {}
    for apt_id, g in parks.sort_values("dist_m").groupby("apt_id", sort=False):
        out[apt_id] = ", ".join(f"{r.park_name}({r.dist_m:.0f}m)" for r in g.itertuples())
    return out


def main():
    ap = argparse.ArgumentParser(description="자연어 질의로 아파트 추천 받기 (Optimized 파이프라인)")
    ap.add_argument("--parser", choices=["rule", "llm"], default="rule")
    ap.add_argument("--parser-strategy", choices=["hybrid", "grounded", "extract"], default="hybrid")
    ap.add_argument("--parser-model", default="qwen3.5:9b", help="질의 해석 모델")
    ap.add_argument("--query", required=True, help="자연어 아파트 추천 질의")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "seoul"),
                    help="apartments/parks/hospitals CSV와 walking/ 폴더가 있는 디렉터리 (기본: data/seoul)")
    ap.add_argument("--model", default="qwen3.5:2b", help="1차 판정 모델")
    ap.add_argument("--cascade-model", default="qwen3.5:9b",
                    help="불확실한 판정(0.2 < P(true) < 0.9)을 다시 보는 모델, 'none'이면 사용 안 함")
    ap.add_argument("--parse-model", default="auto",
                    help="공원 성격을 정해진 단어로 못 읽은 질의에서 공원 조건 문장을 뽑는 모델 "
                         "(기본: cascade 모델, 없으면 --model), 'none'이면 규칙 결과만 사용")
    ap.add_argument("--top-k", type=int, default=10, help="출력할 추천 아파트 수")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default=str(ROOT / "data" / "seoul" / "query_cache.sqlite"),
                    help="LLM 응답 캐시 파일 (같은 질의를 다시 하면 즉시 응답)")
    ap.add_argument("--no-cache", action="store_true", help="LLM 캐시를 쓰지 않음")
    ap.add_argument("--verbose", action="store_true", help="파이프라인 단계별 로그 출력")
    args = ap.parse_args()

    cascade = None if args.cascade_model.lower() == "none" else args.cascade_model
    data_dir = Path(args.data_dir)
    if not (data_dir / "apartments.csv").is_file():
        ap.error(f"데이터를 찾을 수 없습니다: {data_dir}/apartments.csv")

    tracker = CostTracker()
    client = LLMClient(tracker=tracker, cache_path=None if args.no_cache else args.cache,
                       use_cache=not args.no_cache)
    from semop.query_plan import QueryParseError
    parse_start = time.perf_counter()
    try:
        if args.parser == "llm":
            pq = QueryParser().parse(args.query, client=client, model=args.parser_model or args.model,
                                     strategy=args.parser_strategy)
        else:
            pq = QueryParser.parse_rule(args.query)
            parse_model = (cascade or args.model) if args.parse_model == "auto" else args.parse_model
            if parse_model.lower() != "none":
                # Only for queries whose park wording is not one of the known words (1 LLM call, cached).
                pq = QueryParser.refine_park_condition(pq, client, parse_model)
    except QueryParseError as exc:
        ap.error(str(exc))
    parse_wall = time.perf_counter() - parse_start
    print("=== 질의 해석 ===")
    print("\n".join(f"- {line}" for line in _describe(pq)))

    pipe = build_optimized(pq, client, model=args.model, cascade_model=cascade,
                           max_workers=args.workers, top_k=args.top_k, with_summary=True,
                           tracker=tracker, walking_data_dir=str(data_dir))
    t0 = time.perf_counter()
    res = pipe.run(load_tables(data_dir), verbose=args.verbose)
    wall = time.perf_counter() - t0

    rank = res.get("score_rank")
    print("\n=== 추천 아파트 ===")
    if rank is None or rank.empty:
        print("조건을 만족하는 아파트가 없습니다.")
        if "walk_filter_parks" in res:
            stats = res["walk_filter_parks"].attrs.get("walk_stats", {})
            print(f"(보행망 확인: {stats})")
        return

    table = pd.DataFrame({
        "순위": range(1, len(rank) + 1),
        "아파트": rank["apt_name"].to_numpy(),
        "구": rank["district"].to_numpy(),
        "가격(억)": (rank["price_manwon"] / 10_000).round(2).to_numpy(),
    })
    if "suitable_parks" in rank.columns:
        judged = "water_parks" in rank.columns
        table["적합 공원 수" if judged else "주변 공원 수"] = rank["suitable_parks"].to_numpy()
        if judged:
            table["수변 공원 수"] = rank["water_parks"].to_numpy()
        dist_label = "공원 도보거리(m)" if pq.park_max_walk_m is not None else "공원 직선거리(m)"
        table[dist_label] = rank["min_park_dist_m"].round(0).astype(int).to_numpy()
    if "min_hosp_dist_m" in rank.columns:
        table["병원 거리(m)"] = rank["min_hosp_dist_m"].round(0).astype(int).to_numpy()
    table["점수"] = rank["score"].to_numpy()
    print(table.to_string(index=False))

    park_step = next((s for s in ("sem_filter_matched_parks", "walk_filter_parks", "join_parks") if s in res), None)
    if park_step is not None:
        parks = _parks_by_apartment(res[park_step])
        print("\n=== 아파트별 적합 공원 ===" if park_step == "sem_filter_matched_parks" else "\n=== 아파트별 주변 공원 ===")
        for r in rank.itertuples():
            print(f"- {r.apt_name}: {parks.get(r.apt_id, '')}")

    if res.output is not None and "answer" in res.output.columns:
        print("\n=== AI 추천 요약 (비교 오류 가능, 순위와 거리는 위 표 기준) ===")
        print(res.output.iloc[0]["answer"])

    totals = tracker.summary()[0] if tracker.records else {}
    print(f"\n(LLM 호출 {totals.get('llm_calls', 0)}회, 캐시 {totals.get('cache_hits', 0)}회, "
          f"파싱 {parse_wall:.1f}초 + 실행 {wall:.1f}초)")


if __name__ == "__main__":
    main()
