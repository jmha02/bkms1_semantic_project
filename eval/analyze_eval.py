"""
Aggregate eval/run_eval.py outputs into tables, confidence intervals and figures.

Outputs (in --out-dir, default --results-dir):
  summary.md              all tables below, ready to paste into the slide deck
  table_overall.csv       per config: accuracy (95% bootstrap CI) + cost
  table_category.csv      per config x category: mean apartment F1
  table_paired.csv        paired bootstrap difference vs the reference config
  table_parser.csv        slot accuracy of the query parser per category/form
  table_errors.csv        error taxonomy per config
  error_cases.csv         failed queries with gold vs predicted, for manual error analysis
  fig_cost_accuracy.png   mean LLM calls per query vs mean F1 (with 95% CI)
  fig_category_f1.png     config x category F1 heatmap

All config comparisons use only the queries every compared config has finished
(the common set), so differences are paired and not caused by different subsets.

Usage:
    python eval/analyze_eval.py --results-dir results/eval --ref Optimized_Cascade
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from common import EVAL_DIR, ROOT

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ACCENT, MUTED = "#2a78d6", "#a3a29c"


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def micro_prf(df: pd.DataFrame) -> dict:
    tp, fp, fn = df["park_tp"].sum(), df["park_fp"].sum(), df["park_fn"].sum()
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return {"park_P": p, "park_R": r, "park_F1": 2 * p * r / (p + r) if p + r else np.nan}


def error_type(r) -> str:
    if isinstance(r.get("parser_error"), str) and r["parser_error"]:
        return "parse_error"
    if isinstance(r["error"], str) and r["error"]:
        return "pipeline_error"
    if r["exact_match"]:
        return "correct"
    if not r["parse_ok"]:
        return "parse_error"
    fp, fn = r["park_fp"] > 0, r["park_fn"] > 0
    return "park_fp+fn" if fp and fn else "park_fp(오탐)" if fp else "park_fn(누락)" if fn else "other"


def successful_pair_agrees(records) -> bool:
    if len(records) != 2 or any(isinstance(r.get("error"), str) and r["error"] for r in records):
        return False
    return set(records[0]["pred_apts"]) == set(records[1]["pred_apts"])


def md(df: pd.DataFrame, floatfmt: int = 3) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    df = df.reset_index() if (df.index.name or isinstance(df.index, pd.MultiIndex)) else df

    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{floatfmt}f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "eval"))
    ap.add_argument("--out-dir", default=None, help="where tables/figures go (default: --results-dir)")
    ap.add_argument("--ref", default="Optimized_Cascade", help="reference config for paired comparisons")
    ap.add_argument("--configs", default=None, help="comma list to restrict the comparison")
    ap.add_argument("--queries", default=str(EVAL_DIR / "queries.csv"))
    a = ap.parse_args()
    out = Path(a.out_dir or a.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(Path(a.results_dir) / "*.jsonl")))
    if not files:
        raise SystemExit(f"no *.jsonl results in {a.results_dir}")
    d = pd.concat([pd.read_json(f, lines=True, dtype={"qid": str}) for f in files], ignore_index=True)
    d["error"] = d["error"].where(d["error"].notna(), None)
    failed = d["error"].map(lambda value: isinstance(value, str) and bool(value))
    score_columns = [key for key in ["precision", "recall", "f1", "P@1", "P@3", "P@5"] if key in d]
    d.loc[failed, score_columns] = 0.0
    d.loc[failed, "exact_match"] = False
    if a.configs:
        requested = a.configs.split(",")
        missing = set(requested) - set(d["config"])
        if missing:
            ap.error(f"missing configurations: {sorted(missing)}")
        d = d[d["config"].isin(requested)]
    if d.duplicated(["config", "qid"]).any():
        ap.error("duplicate (config, qid) results")
    cfgs = list(dict.fromkeys(d["config"]))

    # Common query set across configs -> paired comparison.
    common = set.intersection(*(set(g["qid"]) for _, g in d.groupby("config")))
    if not common:
        ap.error("no shared queries across configurations")
    dc = d[d["qid"].isin(common)].copy()
    dc["error_type"] = dc.apply(error_type, axis=1)
    n_common = len(common)

    # ---- overall table ---------------------------------------------------------------
    rows = []
    for c in cfgs:
        g = dc[dc["config"] == c]
        lo, hi = boot_ci(g["f1"].to_numpy())
        ok = g[g["parse_ok"]]
        rows.append({
            "config": c, "n": len(g),
            "F1": g["f1"].mean(), "F1_CI95": f"[{lo:.3f}, {hi:.3f}]",
            "precision": g["precision"].mean(), "recall": g["recall"].mean(),
            "exact_match": g["exact_match"].mean(), "P@3": g["P@3"].mean(),
            "F1_parse_ok": ok["f1"].mean(), **{k: v for k, v in micro_prf(ok).items()},
            "llm_calls/q": g["llm_calls"].mean(), "tokens/q": g["total_tokens"].mean(),
            "wall_s/q": g["wall_s"].mean(), "cache_hits/q": g["cache_hits"].mean(),
            "failures": int(g["failures"].sum()), "errors": int(g["error"].notna().sum()),
        })
    overall = pd.DataFrame(rows).set_index("config")
    overall.to_csv(out / "table_overall.csv", encoding="utf-8-sig")

    # ---- per category ----------------------------------------------------------------
    cat = dc.pivot_table(index="config", columns="category", values="f1", aggfunc="mean").reindex(cfgs)
    cat.to_csv(out / "table_category.csv", encoding="utf-8-sig")

    # ---- paired bootstrap vs reference -------------------------------------------------
    paired = []
    if a.ref in cfgs:
        ref = dc[dc["config"] == a.ref].set_index("qid")
        for c in cfgs:
            if c == a.ref:
                continue
            g = dc[dc["config"] == c].set_index("qid").loc[ref.index]
            diff = (g["f1"] - ref["f1"]).to_numpy()
            lo, hi = boot_ci(diff)
            calls_ratio = g["llm_calls"].sum() / max(ref["llm_calls"].sum(), 1)
            paired.append({"config": c, f"ΔF1 vs {a.ref}": diff.mean(), "CI95": f"[{lo:.3f}, {hi:.3f}]",
                           "significant": not (lo <= 0 <= hi), "wins": int((diff > 0).sum()),
                           "losses": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                           "llm_calls_ratio": calls_ratio,
                           "tokens_ratio": g["total_tokens"].sum() / max(ref["total_tokens"].sum(), 1),
                           "wall_ratio": g["wall_s"].sum() / max(ref["wall_s"].sum(), 1e-9)})
    paired = pd.DataFrame(paired).set_index("config") if paired else pd.DataFrame()
    paired.to_csv(out / "table_paired.csv", encoding="utf-8-sig")

    # ---- parser accuracy (config-independent; use one config's rows) -------------------
    one = dc[dc["config"] == cfgs[0]].copy()
    sm = pd.json_normalize(one["slot_match"]).set_index(one.index).astype(float)
    parser = pd.concat([one[["category", "form"]], sm, one["parse_ok"]], axis=1) \
        .groupby(["category", "form"]).mean(numeric_only=True)
    parser.to_csv(out / "table_parser.csv", encoding="utf-8-sig")

    # ---- paraphrase consistency (A vs B of the same group) -------------------------------
    cons = []
    for c in cfgs:
        g = dc[(dc["config"] == c) & dc["form"].isin(["A", "B"])]
        pairs = g.groupby("group").filter(lambda x: len(x) == 2).groupby("group")
        pair_rows = [x.to_dict("records") for _, x in pairs]
        same = [successful_pair_agrees(records) for records in pair_rows]
        cons.append({"config": c, "groups": len(same), "same_answer_A_vs_B": np.mean(same) if same else np.nan})
    cons = pd.DataFrame(cons).set_index("config")

    # ---- error taxonomy ------------------------------------------------------------------
    errs = pd.crosstab(dc["config"], dc["error_type"]).reindex(cfgs)
    errs.to_csv(out / "table_errors.csv", encoding="utf-8-sig")
    qtext = pd.read_csv(a.queries)[["qid", "query", "slots"]]
    cases = dc[dc["error_type"] != "correct"].merge(qtext, on="qid")[
        ["config", "qid", "category", "error_type", "query", "slots", "parsed_slots",
         "n_gold", "n_pred", "f1", "park_fp", "park_fn", "error"]]
    cases.to_csv(out / "error_cases.csv", index=False, encoding="utf-8-sig")

    # ---- figures ---------------------------------------------------------------------------
    try:
        _figures(overall, dc, cat, a.ref, out)
    except ImportError:
        print("matplotlib not installed; skipping figures")

    # ---- summary.md ------------------------------------------------------------------------
    cats_n = dc[dc["config"] == cfgs[0]]["category"].value_counts().sort_index()
    parts = [
        "# Query-level evaluation summary\n",
        f"- Common query set: **{n_common} queries** (every config below ran exactly these)",
        "- Queries per category: " + ", ".join(f"{k} {v}" for k, v in cats_n.items()),
        "- F1 = apartment-set F1 vs gold (empty gold & empty prediction = 1.0); "
        "CI95 = bootstrap over queries",
        "- F1_parse_ok / park_* = only queries whose slots were parsed correctly "
        "(isolates the semantic operators from parser errors)\n",
        "## 1. Accuracy and cost per config\n", md(overall),
        f"\n## 2. Paired comparison vs `{a.ref}`\n", md(paired) if len(paired) else "_reference not run_",
        "\n## 3. Apartment F1 by query category\n", md(cat),
        "\n## 4. Query parser slot accuracy\n", md(parser),
        "\n## 5. Paraphrase consistency (form A vs B, same slots)\n", md(cons),
        "\n## 6. Error taxonomy (count of queries)\n", md(errs, 0),
        "\nSee `error_cases.csv` for each failing query with gold vs parsed slots.",
    ]
    (out / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


def _figures(overall: pd.DataFrame, dc: pd.DataFrame, cat: pd.DataFrame, ref: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    for fam in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
        if any(fam in f.name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})

    # Cost vs accuracy: one point per config, identity by direct label (no color legend).
    from matplotlib.ticker import FuncFormatter, NullFormatter

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    pts = []
    for c, r in overall.iterrows():
        f1 = dc.loc[dc["config"] == c, "f1"].to_numpy()
        lo, hi = boot_ci(f1)
        x = max(r["llm_calls/q"], 0.1)   # log axis: keyword (0 calls) drawn at 0.1
        col = ACCENT if c == ref else MUTED
        ax.errorbar(x, r["F1"], yerr=[[r["F1"] - lo], [hi - r["F1"]]], fmt="o", ms=8, color=col,
                    ecolor=col, elinewidth=2, capsize=0, mec=SURFACE, mew=2, zorder=3)
        pts.append((np.log10(x), r["F1"], x, c))
    # Nearby points share one stacked label (sorted by F1, with values) instead of overprinting.
    clusters: list[list] = []
    for p in pts:
        near = [g for g in clusters if any(abs(p[0] - q[0]) < 0.2 and abs(p[1] - q[1]) < 0.06 for q in g)]
        merged = [p] + [q for g in near for q in g]
        clusters = [g for g in clusters if g not in near] + [merged]
    for g in clusters:
        g.sort(key=lambda q: -q[1])
        text = g[0][3] if len(g) == 1 else "\n".join(f"{q[3]} ({q[1]:.2f})" for q in g)
        lx, ly = max(q[0] for q in g), np.mean([q[1] for q in g])
        # Label on the left when another point sits within a label's width to the right.
        # (only if there is room on the left).
        left = any(0 < q[0] - lx < 1.3 and abs(q[1] - ly) < 0.06 for q in pts if q not in g) \
            and min(q[0] for q in g) - min(q[0] for q in pts) >= 1.3
        anchor = min(q[2] for q in g) if left else max(q[2] for q in g)
        ax.annotate(text, (anchor, ly), xytext=(-10 if left else 10, 0), textcoords="offset points",
                    fontsize=9, color=INK, va="center", ha="right" if left else "left")
    ax.set_xscale("log")
    lo_x, hi_x = min(q[2] for q in pts), max(q[2] for q in pts)
    ax.set_xticks([v for v in (0.1, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
                   if lo_x / 1.5 <= v <= hi_x * 1.5])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v <= 0.1 else f"{v:g}"))
    ax.set_xlabel("평균 LLM 호출 수 / 질의 (log, 0회는 0.1에 표시)")
    ax.set_ylabel("아파트 F1 (95% CI)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("정확도-비용 트레이드오프", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_cost_accuracy.png", dpi=200)
    plt.close(fig)

    # Category heatmap: sequential single hue, value printed in every cell.
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc", ACCENT, "#0d3a73"])
    fig, ax = plt.subplots(figsize=(1.3 * cat.shape[1] + 2.5, 0.5 * cat.shape[0] + 1.5))
    v = cat.to_numpy(dtype=float)
    ax.imshow(v, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if not np.isnan(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if v[i, j] > 0.55 else INK)
    ax.set_xticks(range(cat.shape[1]), cat.columns, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(cat.shape[0]), cat.index, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("질의 유형별 아파트 F1", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_category_f1.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
