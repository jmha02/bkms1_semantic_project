"""
End-to-end benchmark comparing Baseline 1 (Keyword), Baseline 2 (Unoptimized SemOp-first),
and Optimized (Filter Pushdown + Dedup + Batch + Cascade + Cache) pipelines.

Usage:
    # Live Ollama run
    python examples/run_benchmark.py --model gemma4:e2b --cascade-model gemma4:e4b

    # Offline dry-run (no Ollama needed)
    python examples/run_benchmark.py --mock
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semop import (
    CostTracker,
    LLMClient,
    LLMResponse,
    QueryParser,
    build_baseline1_keyword,
    build_baseline2_unoptimized,
    build_optimized,
    load_tables,
    make_sample_dataset,
    ranking_metrics,
)


class _MockClient:
    """Deterministic mock LLM client for offline dry-runs without Ollama."""

    def __init__(self, tracker: CostTracker):
        self.tracker = tracker
        self.use_cache = False
        self._cache: dict[tuple, LLMResponse] = {}

    def chat(self, prompt, model, system=None, schema=None, temperature=0.0,
             logprobs=False, top_logprobs=5, num_predict=512, think=False):
        from semop.llm import CallRecord

        key = (model, prompt, str(schema))
        if self.use_cache and key in self._cache:
            self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0, cached=True))
            cached = self._cache[key]
            return LLMResponse(**{**cached.__dict__, "cached": True})

        if schema and "answer" in (schema.get("properties") or {}):
            is_bad = any(k in prompt for k in ("부적합", "적합하지 않", "불가능", "폐쇄", "별도로 없다"))
            ans = not is_bad
            data = {"answer": ans}
            lp = [{"token": "true" if ans else "false", "logprob": -0.05,
                   "top_logprobs": [{"token": "true" if ans else "false", "logprob": -0.05},
                                    {"token": "false" if ans else "true", "logprob": -3.0}]}]
            resp = LLMResponse(str(data), data, 90, 8, 0.01, False, logprobs=lp)
        elif schema and "has_water" in str(schema):
            is_closed = "폐쇄" in prompt or "불가능" in prompt
            is_steep = "급경사" in prompt
            has_water = (not is_closed) and any(k in prompt for k in ("도림천", "연못", "양재천", "중랑천", "호수", "한강"))
            has_trail = (not is_closed) and any(k in prompt for k in ("산책로", "보행로", "둘레길", "데크길"))
            has_rest = (not is_closed) and ("쉼터 없음" not in prompt) and any(k in prompt for k in ("벤치", "정자", "쉼터"))
            slope = "급경사" if is_steep else ("완만" if "완만" in prompt else ("평지" if "평지" in prompt or "평탄" in prompt else "정보없음"))
            senior = (not is_closed) and (not is_steep) and has_trail
            data = {
                "has_water": has_water,
                "has_walking_trail": has_trail,
                "has_rest_area": has_rest,
                "slope_level": slope,
                "senior_friendly": senior,
            }
            if "park_has_water" in str(schema):
                data = {f"park_{k}": v for k, v in data.items()}
            resp = LLMResponse(str(data), data, 140, 35, 0.02, False)
        else:
            resp = LLMResponse("상위 추천 아파트 요약입니다.", None, 120, 40, 0.02, False)

        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, resp.latency_s, cached=False))
        if self.use_cache:
            self._cache[key] = resp
        return resp


def summarize_run(name: str, res, relevant_ids: set[str] | None) -> dict:
    rep = res.report()
    rank_df = res.get("score_rank", res.output)
    ranked_ids = list(rank_df["apt_id"]) if rank_df is not None and "apt_id" in rank_df.columns and len(rank_df) else []
    row = {
        "pipeline": name,
        "top_apts": ", ".join(ranked_ids[:3]),
        "llm_calls": int(rep["llm_calls"].sum()),
        "cache_hits": int(rep["cache_hits"].sum()),
        "failures": int(rep["failures"].sum()),
        "total_tokens": int(rep["total_tokens"].sum()),
        "wall_s": res.wall_s,
    }
    if relevant_ids:
        row.update(ranking_metrics(ranked_ids, relevant_ids, ks=(3, 5)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser-strategy", choices=["hybrid", "grounded", "extract"], default="hybrid")
    ap.add_argument("--parser-model", default="qwen3.5:9b")
    ap.add_argument("--parser", choices=["rule", "llm"], default="rule")
    ap.add_argument("--query", default="서울시 관악구에서 10억 원 이하의 아파트 중 100m 이내에 공원이 있고, 10km 이내에 대형병원이 있는 환경과 근방에 보행환경이 좋은 상권이 있는 아파트를 추천해줘.")
    ap.add_argument("--data-dir", default=None, help="Directory with apartments.csv, parks.csv, hospitals.csv")
    ap.add_argument("--model", default="qwen3.5:2b")
    ap.add_argument("--cascade-model", default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mock", action="store_true", help="Run offline with mock LLM responses")
    ap.add_argument("--skip-baseline2", action="store_true",
                    help="Real-query use: skip the slow Baseline2 (LLM on every park) comparison run "
                         "and print the recommended apartments")
    args = ap.parse_args()

    if args.mock and args.parser == "llm":
        ap.error("--mock 실행은 --parser rule을 명시하세요.")
    pq = (QueryParser.parse_rule(args.query) if args.parser == "rule" else
          QueryParser().parse(args.query, client=LLMClient(), model=args.parser_model, strategy=args.parser_strategy))
    default_real = Path(__file__).resolve().parents[1] / "data" / "seoul"
    if pq.park_max_walk_m is not None and not args.data_dir:
        # Walking-network constraints need the real Seoul data (sample data has no walking/ folder).
        if not (default_real / "walking").is_dir():
            ap.error("보행망 조건이 있는 질의는 --data-dir(walking/ 폴더 포함)가 필요합니다.")
        args.data_dir = str(default_real)
        print(f"[info] 보행망 질의이므로 실데이터를 사용합니다: --data-dir {args.data_dir}")

    if args.data_dir:
        tables = load_tables(args.data_dir)
        relevant_ids = None
    else:
        ds = make_sample_dataset()
        tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
        relevant_ids = ds.relevant_apt_ids

    print(f"Parsed query: {pq}\n")

    rows = []

    # 1) Baseline 1: Keyword
    t1 = CostTracker()
    r1 = build_baseline1_keyword(pq, tracker=t1).run(tables, verbose=True)
    rows.append(summarize_run("Baseline1_Keyword", r1, relevant_ids))

    # 2) Baseline 2: Unoptimized (SemOp first, no pushdown, no cache)
    if args.skip_baseline2:
        print("[info] --skip-baseline2: Baseline2_Unoptimized 비교 실행을 건너뜁니다.\n")
    else:
        t2 = CostTracker()
        c2 = _MockClient(t2) if args.mock else LLMClient(tracker=t2, use_cache=False)
        r2 = build_baseline2_unoptimized(
            pq, c2, model=args.model, max_workers=args.workers, tracker=t2
        ).run(tables, verbose=True)
        rows.append(summarize_run("Baseline2_Unoptimized", r2, relevant_ids))

    # 3) Optimized (Pushdown + Dedup + optional Batch/Cascade + Cache cold & warm)
    with tempfile.TemporaryDirectory() as tmp:
        cache_path = os.path.join(tmp, "semop_cache.sqlite")
        t3 = CostTracker()
        if args.mock:
            c3 = _MockClient(t3)
            c3.use_cache = True
        else:
            c3 = LLMClient(tracker=t3, cache_path=cache_path, use_cache=True)

        p_opt = build_optimized(
            pq, c3, model=args.model, cascade_model=args.cascade_model,
            batch_size=args.batch_size, max_workers=args.workers,
            with_summary=True, tracker=t3,
        )
        r3_cold = p_opt.run(tables, verbose=True)
        rows.append(summarize_run("Optimized_Cold", r3_cold, relevant_ids))

        r3_warm = p_opt.run(tables, verbose=True)
        rows.append(summarize_run("Optimized_Cached", r3_warm, relevant_ids))

    print("\n=== Benchmark Summary ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if "walk_filter_parks" in r3_cold:
        stats = r3_cold["walk_filter_parks"].attrs.get("walk_stats", {})
        cross = ", 횡단보도 제외" if pq.avoid_crossings else ""
        print(f"\n=== Walking-network check (도보 <= {pq.park_max_walk_m:g}m{cross}) ===")
        print(", ".join(f"{k}={v}" for k, v in sorted(stats.items())) or "후보 쌍 없음")

    if args.skip_baseline2:
        rank = r3_cold.get("score_rank")
        print("\n=== Recommended Apartments (Optimized) ===")
        if rank is None or rank.empty:
            print("조건을 만족하는 아파트가 없습니다.")
        else:
            cols = [c for c in ["apt_id", "apt_name", "district", "price_manwon", "suitable_parks",
                                "water_parks", "min_park_dist_m", "min_hosp_dist_m", "score"] if c in rank.columns]
            print(rank[cols].reset_index(drop=True).to_string())

    if r3_cold.output is not None and "answer" in r3_cold.output.columns:
        print("\n=== Final Recommendation Summary (SemAgg) ===")
        print(r3_cold.output.iloc[0]["answer"])


if __name__ == "__main__":
    main()
