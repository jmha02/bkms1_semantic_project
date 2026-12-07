"""
Compute the gold answer of every query in eval/queries.csv from its gold slots.

Gold apartments = apartments that
  (1) match district / price,
  (2) have a (large) hospital within the hospital distance, if the query asks for one,
  (3) have at least one park within the park distance (straight line, or walking
      network for walking queries) whose ground-truth labels satisfy the query's
      qualitative condition (see `CONDITION_RULES` in common.py).

Apartment/hospital/park distance filters are re-implemented here with numpy, independent
of the pipeline's SQLFilter/SpatialJoin, so deterministic operators are checked too.
The walking-network check reuses `WalkingParkFilter` (no independent router exists).

In `--scope all`, parks without a label make a query's gold uncertain; those queries are
flagged (`coverage` < 1) and the missing parks are written to a labeling queue.

Usage:
    python eval/build_gold.py                     # labeled scope (default)
    python eval/build_gold.py --scope all --label-queue eval/label_queue.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import (DEFAULT_DATA_DIR, EVAL_DIR, haversine_matrix, load_eval_tables,
                    load_ground_truth, park_satisfies, write_jsonl)
from semop.walking_filter import WalkingParkFilter


def gold_for_query(slots: dict, t: dict, gt: pd.DataFrame, data_dir: str) -> dict:
    apts = t["apartments"]
    a = apts[apts["district"] == slots["district"]] if slots["district"] else apts
    if slots["max_price_manwon"] is not None:
        a = a[a["price_manwon"] <= slots["max_price_manwon"]]

    h = slots["hospital"]
    if h:
        hosp = t["hospitals"]
        if h["large"]:
            hosp = hosp[hosp["is_large"].astype(str).str.lower() == "true"]
        if len(a) and len(hosp):
            d = haversine_matrix(a["lat"], a["lon"], hosp["lat"], hosp["lon"])
            a = a[(d <= h["dist_m"]).any(axis=1)]
        else:
            a = a.iloc[0:0]

    out = {"n_apts_quant": int(len(a)), "candidate_parks": [], "positive_parks": [],
           "unlabeled_parks": [], "coverage": 1.0}
    park = slots["park"]
    if park is None:
        out["gold_apts"] = sorted(a["apt_id"].astype(str))
        return out

    parks = t["parks"]
    if len(a) == 0 or len(parks) == 0:
        out["gold_apts"] = []
        return out
    d = haversine_matrix(a["lat"], a["lon"], parks["lat"], parks["lon"])
    ai, pi = np.nonzero(d <= park["dist_m"])
    pairs = pd.DataFrame({
        "apt_id": a["apt_id"].to_numpy()[ai], "lat": a["lat"].to_numpy()[ai], "lon": a["lon"].to_numpy()[ai],
        "park_park_id": parks["park_id"].to_numpy()[pi].astype(str),
        "park_lat": parks["lat"].to_numpy()[pi], "park_lon": parks["lon"].to_numpy()[pi],
        "dist_m": d[ai, pi],
    })
    if park["mode"] == "walk" and len(pairs):
        pairs = WalkingParkFilter(data_dir, park["dist_m"], park["avoid_crossings"]).run(pairs)

    cand = sorted(set(pairs["park_park_id"]))
    labeled = [p for p in cand if p in gt.index]
    pos = {p for p in labeled if park_satisfies(gt.loc[p], slots["tags"])}
    out["candidate_parks"] = cand
    out["positive_parks"] = sorted(pos)
    out["unlabeled_parks"] = sorted(set(cand) - set(labeled))
    out["coverage"] = round(len(labeled) / len(cand), 4) if cand else 1.0
    out["gold_apts"] = sorted(set(pairs.loc[pairs["park_park_id"].isin(pos), "apt_id"].astype(str)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--queries", default=str(EVAL_DIR / "queries.csv"))
    ap.add_argument("--scope", choices=["labeled", "all"], default="labeled")
    ap.add_argument("--out", default=str(EVAL_DIR / "gold.jsonl"))
    ap.add_argument("--label-queue", default=str(EVAL_DIR / "label_queue.csv"))
    args = ap.parse_args()

    t = load_eval_tables(args.data_dir, scope=args.scope)
    gt = load_ground_truth(args.data_dir)
    qs = pd.read_csv(args.queries)

    rows = []
    for q in qs.itertuples(index=False):
        slots = json.loads(q.slots)
        rows.append({"qid": q.qid, "scope": args.scope, **gold_for_query(slots, t, gt, args.data_dir)})
    write_jsonl(rows, args.out)

    g = pd.DataFrame(rows).merge(qs[["qid", "category"]], on="qid")
    g["n_gold"] = g["gold_apts"].map(len)
    g["n_cand_parks"] = g["candidate_parks"].map(len)
    print(f"Wrote gold for {len(g)} queries to {args.out}")
    print(g.groupby("category").agg(queries=("qid", "size"), mean_gold=("n_gold", "mean"),
                                    empty_gold=("n_gold", lambda s: int((s == 0).sum())),
                                    mean_cand_parks=("n_cand_parks", "mean"),
                                    min_coverage=("coverage", "min")).round(2))

    missing = sorted({p for r in rows for p in r["unlabeled_parks"]})
    if missing:
        parks = t["parks"].set_index(t["parks"]["park_id"].astype(str))
        need = g[g["coverage"] < 1]
        parks.loc[missing].reset_index(drop=True).to_csv(args.label_queue, index=False, encoding="utf-8-sig")
        print(f"\n{len(need)} queries reach unlabeled parks; {len(missing)} parks to label -> {args.label_queue}")


if __name__ == "__main__":
    main()
