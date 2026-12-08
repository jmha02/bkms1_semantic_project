"""
Inter-annotator agreement for the park ground-truth labels (Cohen's kappa per field).

1) Export a blank sheet for a second annotator (same parks, labels removed):
    python eval/label_agreement.py make-sheet --n 50 --out eval/label_sheet_annotator2.csv
2) After both annotators filled their sheets (or annotator 1 = park_ground_truth.csv):
    python eval/label_agreement.py score --a data/seoul/park_ground_truth.csv --b eval/label_sheet_annotator2.xlsx  (.csv also works)

Report kappa per field; disagreements are written next to --b for adjudication.
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import DEFAULT_DATA_DIR

FIELDS = ["has_water", "has_walking_trail", "has_rest_area", "slope_level", "senior_friendly", "suitable"]


def norm(v):
    s = str(v).strip().lower()
    return {"true": "T", "t": "T", "1": "T", "o": "T", "y": "T",
            "false": "F", "f": "F", "0": "F", "x": "F", "n": "F"}.get(s, s)


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-sheet")
    m.add_argument("--gt", default=str(DEFAULT_DATA_DIR / "park_ground_truth.csv"))
    m.add_argument("--n", type=int, default=50)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    args = ap.parse_args()

    if args.cmd == "make-sheet":
        gt = pd.read_csv(args.gt, dtype={"park_id": str})
        sheet = gt.sample(min(args.n, len(gt)), random_state=args.seed)[["park_id", "name", "district",
                                                                        "description", "facilities"]]
        for f in FIELDS:
            sheet[f] = ""
        sheet.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"Wrote {len(sheet)} parks to {args.out} (fill T/F; slope_level = 평지/완만/급경사/정보없음)")
        return

    read = lambda p: pd.read_excel(p, dtype={"park_id": str}) if p.endswith(".xlsx") \
        else pd.read_csv(p, dtype={"park_id": str})
    a, b = read(args.a), read(args.b)
    mg = a.merge(b, on="park_id", suffixes=("_a", "_b"))
    rows, dis = [], []
    for f in FIELDS:
        both = mg[[f"{f}_a", f"{f}_b"]].dropna()
        x, y = [norm(v) for v in both[f"{f}_a"]], [norm(v) for v in both[f"{f}_b"]]
        rows.append({"field": f, "n": len(x), "agreement": sum(i == j for i, j in zip(x, y)) / max(len(x), 1),
                     "kappa": cohen_kappa(x, y)})
        for pid, i, j in zip(mg.loc[both.index, "park_id"], x, y):
            if i != j:
                dis.append({"park_id": pid, "field": f, "annotator_a": i, "annotator_b": j})
    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))
    print("kappa: <0.4 낮음, 0.4-0.6 보통, 0.6-0.8 상당, >0.8 거의 완전 일치 (Landis & Koch)")
    out = args.b.rsplit(".", 1)[0] + "_disagreements.csv"
    pd.DataFrame(dis).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(dis)} disagreements -> {out}")


if __name__ == "__main__":
    main()
