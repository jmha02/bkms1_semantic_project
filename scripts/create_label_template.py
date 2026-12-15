"""
Create a ground-truth labeling sheet (100~200 parks) for Assignment R5 evaluation.

Optionally pre-fills draft labels using a strong LLM (`--judge-model`, LLM-as-a-judge)
so team members can review and finalize `park_ground_truth.csv` quickly.

Usage:
    python scripts/create_label_template.py \
        --parks data/seoul/parks.csv \
        --out data/seoul/park_ground_truth_draft.csv \
        --n 150 --priority-district 관악구 --judge-model gemma4:e4b
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semop import LLMClient, SemParkFeatureExtract, SemSuitabilityFilter


def sample_parks(parks: pd.DataFrame, n: int, priority_district: str | None = None,
                 seed: int = 42) -> pd.DataFrame:
    if len(parks) <= n:
        return parks.reset_index(drop=True).copy()

    selected = []
    remaining = parks.copy()
    if priority_district and "district" in remaining.columns:
        pri = remaining[remaining["district"] == priority_district]
        selected.append(pri.head(n))
        remaining = remaining[remaining["district"] != priority_district]

    need = n - sum(len(s) for s in selected)
    if need > 0 and len(remaining) > 0:
        selected.append(remaining.sample(n=min(need, len(remaining)), random_state=seed))

    return pd.concat(selected, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parks", required=True, help="Path to standardized parks.csv")
    ap.add_argument("--out", default="data/park_ground_truth_draft.csv")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--priority-district", default="관악구")
    ap.add_argument("--judge-model", default=None, help="Optional Ollama model to pre-fill draft labels")
    ap.add_argument("--cache", default=None, help="Optional SQLite cache path for LLM judge calls")
    ap.add_argument("--condition", default="산악·등산 위주의 급경사 공원이 아니며, 수변 환경이나 산책로·광장·휴식공간이 갖춰져 고령자도 무리 없이 일상적으로 산책하고 휴식하기 적합한 공원이다.")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    parks = pd.read_csv(args.parks)
    sample = sample_parks(parks, n=args.n, priority_district=args.priority_district)

    if args.judge_model:
        client = LLMClient(cache_path=args.cache, use_cache=bool(args.cache))
        ext = SemParkFeatureExtract(client, model=args.judge_model, dedup=False, max_workers=args.workers)
        labeled = ext.run(sample)
        flt = SemSuitabilityFilter(
            client, model=args.judge_model, condition=args.condition,
            dedup=False, max_workers=args.workers, keep_all=True,
        )
        labeled = flt.run(labeled)
        labeled["suitable"] = labeled["sem_pass"]
        labeled["review_status"] = "llm_draft_needs_review"
    else:
        labeled = sample.copy()
        for col in ("has_water", "has_walking_trail", "has_rest_area", "slope_level", "senior_friendly", "suitable"):
            labeled[col] = ""
        labeled["review_status"] = "todo"

    cols = [
        "park_id", "name", "district", "description", "facilities",
        "has_water", "has_walking_trail", "has_rest_area", "slope_level", "senior_friendly",
        "suitable", "review_status",
    ]
    cols = [c for c in cols if c in labeled.columns]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    labeled[cols].to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(labeled)} rows to {args.out}")


if __name__ == "__main__":
    main()
