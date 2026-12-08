"""
Generate the natural-language evaluation query bank with gold slots.

Every query is built from explicit slots (district, price, park distance / walking,
qualitative tags, hospital), so its gold answer can be computed exactly by
`build_gold.py` instead of being labeled by hand.

Each base query is written in two surface forms that keep the parser keywords
(A: canonical, B: reordered/other units) -> paraphrase consistency.
Category R uses synonyms the rule parser does not know -> robustness.

Usage:
    python eval/make_queries.py --n-base 90 --n-robust 20 --out eval/queries.csv
"""
from __future__ import annotations

import argparse
import json
import random

import pandas as pd

from build_gold import gold_for_query
from common import DEFAULT_DATA_DIR, EVAL_DIR, load_eval_tables, load_ground_truth, park_satisfies

CATEGORIES = {
    # name: (share of base queries, description)
    "C1_default": (0.20, "정량 + 기본 정성 조건(산책·휴식 적합), 직선거리"),
    "C2_single_tag": (0.25, "정량 + 특정 정성 조건 1개(수변/보행환경/고령)"),
    "C3_multi_tag": (0.15, "정량 + 정성 조건 2개 결합"),
    "C4_walking": (0.25, "보행망 도보거리(+횡단보도 회피) + 정성 조건"),
    "C5_no_park": (0.15, "정량 전용(공원 조건 없음, 아파트·병원만)"),
}

TAG_PHRASE = {
    "A": {"water": "수변 산책이 가능한", "walkenv": "보행환경이 좋은", "senior": "고령자가 이용하기 편한"},
    "B": {"water": "수변 산책로가 있는", "walkenv": "주변 보행환경과 상권이 괜찮은", "senior": "노인분들도 산책하기 좋은"},
    "R": {"water": "물가를 따라 걸을 수 있는", "walkenv": "걷기 편한 길과 가게가 가까운", "senior": "어르신이 다니기 편한"},
}
DEFAULT_PHRASE = {"A": "산책과 휴식에 적합한", "B": "쉬기 좋은", "R": "쉬기 좋은"}


def _price_text(manwon: int, form: str) -> str:
    eok = manwon / 10_000
    s = f"{eok:g}"
    return f"{s}억 원 이하의" if form == "A" else f"{s}억 이하"


def _dist_text(m: float, form: str) -> str:
    return f"{m / 1000:g}km" if form == "B" and m >= 1000 else f"{m:g}m"


def _connective(adj: str) -> str:
    """'가능한' -> '가능하고', '좋은' -> '좋고', '있는' -> '있고', '가까운' -> '가깝고'."""
    if adj.endswith("가까운"):
        return adj[:-3] + "가깝고"
    if adj.endswith("한"):
        return adj[:-1] + "하고"
    return adj[:-1] + "고"


def _cond_phrase(tags: list[str], form: str) -> str:
    if not tags:
        return DEFAULT_PHRASE[form]
    parts = [TAG_PHRASE[form][t] for t in tags]
    return " ".join([_connective(p) for p in parts[:-1]] + [parts[-1]])


def _hosp_text(h: dict | None, form: str) -> str:
    if not h:
        return ""
    kind = "대형병원" if h["large"] else "병원"
    km = f"{h['dist_m'] / 1000:g}km"
    if form == "A":
        return f", {km} 이내에 {kind}이 있는"
    return f" {kind}까지는 {km} 이내면 좋겠어."


def render(s: dict, form: str) -> str:
    gu, price = s["district"], s["max_price_manwon"]
    park, tags, hosp = s["park"], s["tags"], s["hospital"]
    if form == "A":
        head = f"서울시 {gu}에서 {_price_text(price, 'A')} 아파트 중"
        if park is None:
            body = f"{_hosp_text(hosp, 'A').lstrip(', ')}" if hosp else ""
            return f"{head} {body} 아파트를 추천해줘.".replace("  ", " ")
        cond = _cond_phrase(tags, "A")
        if park["mode"] == "walk":
            cross = "횡단보도 없이 " if park["avoid_crossings"] else ""
            ptxt = f"{cross}도보 {_dist_text(park['dist_m'], 'A')} 이내에 {cond} 공원이 있고"
        else:
            ptxt = f"{_dist_text(park['dist_m'], 'A')} 이내에 {cond} 공원이 있고"
        tail = _hosp_text(hosp, "A")
        return f"{head} {ptxt}{tail} 아파트를 추천해줘." if tail else f"{head} {ptxt.removesuffix('있고')}있는 아파트를 추천해줘."
    # form B / R: different word order, units and phrasing
    f = "B" if form == "B" else "R"
    head = f"{gu} {_price_text(price, 'B')} 아파트 찾아줘."
    if park is None:
        return head + _hosp_text(hosp, "B")
    cond = _cond_phrase(tags, f)
    if park["mode"] == "walk":
        dist = _dist_text(park["dist_m"], "B")
        if park["avoid_crossings"]:
            ptxt = f" {cond} 공원까지 걸어서 {dist} 안쪽이어야 하고 횡단보도는 건너지 않았으면 해."
        elif hosp:
            ptxt = f" {cond} 공원까지 걸어서 {dist} 안쪽이어야 하고"
        else:
            ptxt = f" {cond} 공원까지 걸어서 {dist} 안쪽이면 돼."
    else:
        ptxt = f" 공원은 {_dist_text(park['dist_m'], 'B')} 이내에 {cond} 곳이면 돼."
    return head + ptxt + _hosp_text(hosp, "B")


def _tags_for(rng: random.Random, cat: str) -> list[str]:
    if cat == "C2_single_tag":
        return [rng.choice(["water", "walkenv", "senior"])]
    if cat == "C3_multi_tag":
        return rng.sample(["water", "walkenv", "senior"], 2)
    if cat == "C4_walking":
        return rng.choice([[], ["water"], ["senior"], ["walkenv"]])
    if cat == "R_synonym":
        return [rng.choice(["water", "walkenv", "senior"])]
    return []


def sample_slots(rng: random.Random, cat: str, apts: pd.DataFrame, district: str, tags: list[str],
                 walk: bool) -> dict:
    prices = apts.loc[apts["district"] == district, "price_manwon"]
    q = rng.choice([0.25, 0.5, 0.75])
    price = max(10_000, int(round(prices.quantile(q) / 10_000)) * 10_000)
    park = {"mode": "straight", "dist_m": float(rng.choice([300, 500, 800, 1000, 1500])), "avoid_crossings": False}
    if walk:
        park = {"mode": "walk", "dist_m": float(rng.choice([500, 800, 1000])),
                "avoid_crossings": rng.random() < 0.4}
    if cat == "C5_no_park":
        park, tags = None, []
    hosp = None
    if cat == "C5_no_park" or rng.random() < 0.5:
        large = rng.random() < 0.6
        hosp = {"dist_m": float(rng.choice([3000, 5000, 10000] if large else [1000, 2000, 3000])), "large": large}
    return {"district": district, "max_price_manwon": price, "park": park, "tags": tags, "hospital": hosp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--n-base", type=int, default=90, help="base queries (each rendered in forms A and B)")
    ap.add_argument("--n-robust", type=int, default=20, help="synonym-paraphrase queries (category R)")
    ap.add_argument("--empty-frac", type=float, default=0.1,
                    help="share of queries whose gold answer is intentionally empty (no-answer cases)")
    ap.add_argument("--dev-frac", type=float, default=0.25, help="share of base groups used for tuning")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(EVAL_DIR / "queries.csv"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t = load_eval_tables(args.data_dir, scope="labeled")
    gt = load_ground_truth(args.data_dir)
    apts = t["apartments"]
    all_districts = sorted(set(t["parks"]["district"]) & set(apts["district"]))

    def positive_districts(tags: list[str]) -> list[str]:
        pos = [d for pid, d in gt["district"].items() if park_satisfies(gt.loc[pid], tags)]
        return [d for d in sorted(set(pos)) if d in all_districts] or all_districts

    def draw(cat: str, want_empty: bool, tries: int = 300) -> dict:
        """Rejection-sample slots until the gold answer is (non-)empty as requested.

        Non-empty queries are drawn around districts that contain a gold-positive park,
        and preferably reach at least one negative park too, so the semantic filter matters.
        """
        fallback = None
        for k in range(tries):
            tags = _tags_for(rng, cat)
            pool = all_districts if want_empty or cat == "C5_no_park" else positive_districts(tags)
            s = sample_slots(rng, cat, apts, rng.choice(pool), tags, walk=(cat == "C4_walking"
                             or (cat == "R_synonym" and rng.random() < 0.3)))
            g = gold_for_query(s, t, gt, args.data_dir)
            n_gold, n_cand, n_pos = len(g["gold_apts"]), len(g["candidate_parks"]), len(g["positive_parks"])
            if want_empty:
                # "No answer" because the qualitative condition fails, not because nothing is nearby.
                if n_gold == 0 and (n_cand > 0 or cat == "C5_no_park" and g["n_apts_quant"] == 0):
                    return s
            elif n_gold > 0:
                if cat == "C5_no_park" or n_cand > n_pos or k > tries // 2:
                    return s
                fallback = fallback or s
        return fallback or s

    cats = []
    for c, (share, _) in CATEGORIES.items():
        cats += [c] * round(share * args.n_base)
    cats = (cats + list(CATEGORIES))[: args.n_base]
    rng.shuffle(cats)
    n_total = args.n_base + args.n_robust
    empty_idx = set(rng.sample(range(n_total), round(args.empty_frac * n_total)))

    rows = []
    n_dev = round(args.dev_frac * args.n_base)
    for i, cat in enumerate(cats):
        s = draw(cat, want_empty=i in empty_idx)
        split = "dev" if i < n_dev else "test"
        for form in ("A", "B"):
            rows.append({"qid": f"q{i:03d}{form}", "group": f"g{i:03d}", "form": form, "category": cat,
                         "split": split, "query": render(s, form), "slots": json.dumps(s, ensure_ascii=False)})
    for j in range(args.n_robust):
        s = draw("R_synonym", want_empty=(args.n_base + j) in empty_idx)
        rows.append({"qid": f"r{j:03d}", "group": f"r{j:03d}", "form": "R", "category": "R_synonym",
                     "split": "test", "query": render(s, "R"), "slots": json.dumps(s, ensure_ascii=False)})

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} queries to {args.out}")
    print(df.groupby(["category", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
