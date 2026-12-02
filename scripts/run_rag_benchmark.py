"""
RAG vs Semantic Operator comparison benchmark (Assignment Section 2.2).

Compares KeywordFilter, Dense/TF-IDF Top-K RAGFilter, SemFilter, and Model Cascade
on park-level ground truth, plus end-to-end apartment recommendation pipelines for
any target natural-language query (`--query`).

Outputs saved to `--out-dir` (default: results/rag_benchmark):
  - rag_vs_semfilter.csv   : Park-level filtering (Keyword vs RAG(k=10/20/40/80) vs SemFilter/Cascade)
  - rag_negation_top20.csv : Top-20 parks retrieved by embeddings (negation/steep-slope analysis)
  - query_pipelines.csv    : End-to-end pipeline comparison for `--query`
  - query_recommendations.csv : Top recommended apartments for `--query`
  - summary.md + 2 PNG charts
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_experiments import (
    DEFAULT_CONDITION,
    _compute_relevant_apts,
    _df_to_markdown,
    _merge_parks_and_gt,
    collect_filter_errors,
    run_exp2_cascade,
    save_plots,
)
from semop import (
    CostTracker,
    LLMClient,
    QueryParser,
    RAGFilter,
    build_baseline1_keyword,
    build_baseline_rag,
    build_optimized,
    load_tables,
    precision_recall_f1,
    ranking_metrics,
)

DEFAULT_BENCHMARK_QUERY = (
    "서울시 서초구에서 25억 원 이하의 아파트 중 1.2km 이내에 산책과 휴식에 적합한 공원이 있고, "
    "10km 이내에 대형병원이 있는 아파트를 추천해줘."
)


def run_rag_filter_sweep(parks: pd.DataFrame, gt: pd.DataFrame, condition: str,
                         small_model: str, large_model: str, embed_model: str | None,
                         ks: list[int], workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run leak-free Keyword + RAG + SemFilter + Model Cascade on the exact same GT set."""
    eval_df = _merge_parks_and_gt(parks, gt)
    truth_mask = eval_df["suitable"].astype(bool).tolist()
    slope_map = (
        gt.assign(park_id=gt["park_id"].astype(str)).set_index("park_id")["slope_level"].to_dict()
        if "slope_level" in gt.columns else {}
    )

    thresholds = [(0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]
    exp2_df = run_exp2_cascade(
        parks, gt, condition, small_model, large_model,
        thresholds=thresholds, workers=workers, mock=False,
    )

    rows = []
    kw_row = exp2_df[exp2_df["method"] == "KeywordFilter"].iloc[0]
    rows.append({
        "method": "KeywordFilter",
        "k": None,
        "precision": kw_row["precision"],
        "recall": kw_row["recall"],
        "f1": kw_row["f1"],
        "accuracy": kw_row["accuracy"],
        "llm_calls": 0,
        "total_tokens": 0,
        "wall_s": kw_row["wall_s"],
    })

    top20_df = pd.DataFrame()
    for k in ks:
        tracker = CostTracker()
        client = LLMClient(tracker=tracker, use_cache=False)
        op = RAGFilter(
            client, model=large_model, condition=condition,
            template="공원명: {name}\n설명: {description}\n주요시설: {facilities}",
            top_k=k, embed_model=embed_model, keep_all=True,
        )
        t0 = time.perf_counter()
        with tracker.scope(f"RAG_k{k}"):
            out = op.run(eval_df)
        wall = round(time.perf_counter() - t0, 2)
        m = precision_recall_f1(out["rag_pass"].tolist(), truth_mask)
        s = tracker.summary()[0] if tracker.summary() else {"llm_calls": 0, "total_tokens": 0}
        rows.append({
            "method": f"RAG({embed_model or 'tfidf'}, k={k})",
            "k": k,
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "llm_calls": s["llm_calls"],
            "total_tokens": s["total_tokens"],
            "wall_s": wall,
        })
        if k == 20:
            out["slope_level"] = out["park_id"].astype(str).map(slope_map)
            top20_df = out[out["rag_retrieved"]].sort_values("rag_sim", ascending=False)[
                ["park_id", "name", "district", "slope_level", "suitable", "rag_sim", "rag_pass"]
            ].reset_index(drop=True)

    for _, r in exp2_df[exp2_df["method"] != "KeywordFilter"].iterrows():
        rows.append({
            "method": r["method"],
            "k": None,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "accuracy": r["accuracy"],
            "llm_calls": int(r["llm_calls"]),
            "total_tokens": int(r["total_tokens"]),
            "wall_s": r["wall_s"],
        })

    return pd.DataFrame(rows), top20_df, exp2_df


def run_query_pipelines(tables: dict[str, pd.DataFrame], gt: pd.DataFrame,
                        query: str, condition: str, small_model: str, large_model: str,
                        embed_model: str | None, workers: int,
                        rag_only: bool = False) -> tuple[pd.DataFrame, dict]:
    pq = QueryParser().parse_rule(query)
    pq.semantic_condition = condition
    relevant_ids = _compute_relevant_apts(tables, gt, query)
    rows = []
    outputs = {}

    def _record(label: str, res):
        rep = res.report()
        rank_df = res.get("score_rank", res.output)
        ranked_ids = list(rank_df["apt_id"]) if rank_df is not None and "apt_id" in rank_df.columns else []
        row = {
            "pipeline": label,
            "matched_apts": len(ranked_ids),
            "top_apts": ", ".join(ranked_ids[:3]),
            "llm_calls": int(rep["llm_calls"].sum()),
            "cache_hits": int(rep["cache_hits"].sum()),
            "failures": int(rep["failures"].sum()),
            "total_tokens": int(rep["total_tokens"].sum()),
            "wall_s": res.wall_s,
        }
        if relevant_ids:
            row.update(ranking_metrics(ranked_ids, relevant_ids, ks=(3, 5)))
        rows.append(row)
        outputs[label] = res

    if not rag_only:
        r1 = build_baseline1_keyword(pq, tracker=CostTracker()).run(tables, verbose=True)
        _record("Baseline1_Keyword", r1)

    tr_rg = CostTracker()
    c_rg = LLMClient(tracker=tr_rg, use_cache=False)
    r_rg = build_baseline_rag(
        pq, c_rg, model=large_model, embed_model=embed_model,
        top_k_retrieve=20, pushdown=False, tracker=tr_rg,
    ).run(tables, verbose=True)
    _record("Baseline_RAG_Global(k=20)", r_rg)

    tr_rp = CostTracker()
    c_rp = LLMClient(tracker=tr_rp, use_cache=False)
    r_rp = build_baseline_rag(
        pq, c_rp, model=large_model, embed_model=embed_model,
        top_k_retrieve=5, pushdown=True, tracker=tr_rp,
    ).run(tables, verbose=True)
    _record("Baseline_RAG_Pushdown(k=5)", r_rp)

    if not rag_only:
        tr_opt = CostTracker()
        c_opt = LLMClient(tracker=tr_opt, use_cache=False)
        r_opt = build_optimized(
            pq, c_opt, model=small_model, max_workers=workers, with_summary=False, tracker=tr_opt,
        ).run(tables, verbose=True)
        _record("Optimized_Pushdown", r_opt)

        with tempfile.TemporaryDirectory() as tmp:
            tr_c = CostTracker()
            c_c = LLMClient(tracker=tr_c, cache_path=os.path.join(tmp, "cache.sqlite"), use_cache=True)
            p_c = build_optimized(
                pq, c_c, model=small_model, cascade_model=large_model,
                lo=0.30, hi=0.70, max_workers=workers, with_summary=True, tracker=tr_c,
            )
            r_cold = p_c.run(tables, verbose=True)
            _record("Optimized_Cascade_Cold", r_cold)
            r_warm = p_c.run(tables, verbose=True)
            _record("Optimized_Cached", r_warm)

    return pd.DataFrame(rows), outputs


def save_comparison_plots(rag_df: pd.DataFrame, query_df: pd.DataFrame, out_dir: str) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = range(len(rag_df))
    ax1.bar(x, rag_df["recall"], color="#3182ce")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rag_df["method"], rotation=28, ha="right", fontsize=7.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Recall")
    ax1.set_title("Park Filtering Recall: RAG Top-K Collapse vs SemFilter")
    for i, v in enumerate(rag_df["recall"]):
        ax1.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)

    ax2.bar(x, rag_df["f1"], color="#2f855a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(rag_df["method"], rotation=28, ha="right", fontsize=7.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("F1-Score")
    ax2.set_title("Park Filtering F1: Keyword vs RAG vs SemFilter/Cascade")
    for i, v in enumerate(rag_df["f1"]):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    p1 = os.path.join(out_dir, "fig_rag_vs_semfilter.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    xs = range(len(query_df))
    ax1.bar(xs, query_df["llm_calls"], color="#4c51bf")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(query_df["pipeline"], rotation=24, ha="right", fontsize=8)
    ax1.set_ylabel("LLM Calls")
    ax1.set_title("End-to-End Query: LLM Calls")
    for i, v in enumerate(query_df["llm_calls"]):
        ax1.text(i, v + max(query_df["llm_calls"].max() * 0.02, 1), f"{int(v)}", ha="center", fontsize=8)

    if "P@5" in query_df.columns and "R@5" in query_df.columns:
        w = 0.36
        ax2.bar([i - w / 2 for i in xs], query_df["P@5"], width=w, label="P@5", color="#38a169")
        ax2.bar([i + w / 2 for i in xs], query_df["R@5"], width=w, label="R@5", color="#dd6b20")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(query_df["pipeline"], rotation=24, ha="right", fontsize=8)
        ax2.set_ylim(0, 1.15)
        ax2.set_ylabel("Score")
        ax2.set_title("Recommendation Quality (P@5 & R@5)")
        ax2.legend()
        for i, (p5, r5) in enumerate(zip(query_df["P@5"], query_df["R@5"])):
            ax2.text(i - w / 2, p5 + 0.02, f"{p5:.2f}", ha="center", fontsize=7.5)
            ax2.text(i + w / 2, r5 + 0.02, f"{r5:.2f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    p2 = os.path.join(out_dir, "fig_query_pipelines.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    return saved


def main():
    ap = argparse.ArgumentParser(description="Compare RAG vs Semantic Operator pipelines.")
    ap.add_argument("--data-dir", default="data/seoul")
    ap.add_argument("--ground-truth", default="data/seoul/park_ground_truth.csv")
    ap.add_argument("--query", default=DEFAULT_BENCHMARK_QUERY, help="Target apartment query")
    ap.add_argument("--condition", default=DEFAULT_CONDITION, help="Qualitative park suitability condition")
    ap.add_argument("--sync-cascade-dir", default=None,
                    help="Optional directory to refresh exp2_cascade.csv, error_cases.csv, and plots")
    ap.add_argument("--small-model", default="qwen3.5:2b")
    ap.add_argument("--large-model", default="qwen3.5:9b")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="results/rag_benchmark")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tables = load_tables(args.data_dir, dedupe_parks=False)
    gt = pd.read_csv(args.ground_truth)

    print(f"=== 1) Running Leak-Free Exp2 + RAG Sweep on {len(gt)} GT parks ===", flush=True)
    rag_df, top20_df, exp2_df = run_rag_filter_sweep(
        tables["parks"], gt, args.condition,
        small_model=args.small_model, large_model=args.large_model, embed_model=args.embed_model,
        ks=[10, 20, 40, 80], workers=args.workers,
    )
    rag_df.to_csv(os.path.join(args.out_dir, "rag_vs_semfilter.csv"), index=False)
    exp2_df.to_csv(os.path.join(args.out_dir, "exp2_cascade_leakfree.csv"), index=False)
    if len(top20_df):
        top20_df.to_csv(os.path.join(args.out_dir, "rag_negation_top20.csv"), index=False, encoding="utf-8-sig")

    if args.sync_cascade_dir and os.path.isdir(args.sync_cascade_dir):
        exp2_df.to_csv(os.path.join(args.sync_cascade_dir, "exp2_cascade.csv"), index=False)
        err_df = collect_filter_errors(
            tables["parks"], gt, args.condition, args.small_model, workers=args.workers, mock=False
        )
        err_df.to_csv(os.path.join(args.sync_cascade_dir, "error_cases.csv"), index=False, encoding="utf-8-sig")
        exp1_path = os.path.join(args.sync_cascade_dir, "exp1_extraction.csv")
        exp3_path = os.path.join(args.sync_cascade_dir, "exp3_pipelines.csv")
        if os.path.exists(exp1_path) and os.path.exists(exp3_path):
            e1, e3 = pd.read_csv(exp1_path), pd.read_csv(exp3_path)
            save_plots(e1, exp2_df, e3, args.sync_cascade_dir)
            md_sync = [
                f"# BKMS1 Assignment 3 Experiment Summary (`small={args.small_model}`, `large={args.large_model}`)\n",
                "## Exp 1: Feature Extraction (Keyword vs SemExtract & Batch Size)\n" + _df_to_markdown(e1),
                f"## Exp 2: Semantic Filter & Model Cascade Sweep (Leak-Free Raw Text, {len(gt)} GT)\n" + _df_to_markdown(exp2_df),
                "## Exp 3: End-to-End Pipelines & Cost Extrapolation\n" + _df_to_markdown(e3),
            ]
            with open(os.path.join(args.sync_cascade_dir, "summary.md"), "w", encoding="utf-8") as f:
                f.write("\n\n".join(md_sync) + "\n")

    print("\n=== 2) Running End-to-End Pipelines for Target Query ===", flush=True)
    query_df, query_outs = run_query_pipelines(
        tables, gt, args.query, args.condition,
        small_model=args.small_model, large_model=args.large_model,
        embed_model=args.embed_model, workers=args.workers, rag_only=False,
    )
    query_df.to_csv(os.path.join(args.out_dir, "query_pipelines.csv"), index=False)

    opt_res = query_outs.get("Optimized_Cascade_Cold") or query_outs.get("Optimized_Pushdown")
    if opt_res is not None and "score_rank" in opt_res:
        opt_res["score_rank"].to_csv(
            os.path.join(args.out_dir, "query_recommendations.csv"), index=False, encoding="utf-8-sig"
        )

    plots = save_comparison_plots(rag_df, query_df, args.out_dir)

    md_parts = [
        f"# RAG vs Semantic Operator Benchmark (`embed={args.embed_model}`, `small={args.small_model}`, `large={args.large_model}`)",
        "## 1. Park Filtering: Keyword vs RAG (Top-K) vs SemFilter / Cascade\n" + _df_to_markdown(rag_df),
        f"## 2. End-to-End Pipelines\nQuery: `{args.query}`\n\n" + _df_to_markdown(query_df),
    ]
    if opt_res is not None and opt_res.output is not None and "answer" in opt_res.output.columns:
        md_parts.append("## 3. Final Recommendation Summary (`SemAgg`)\n" + str(opt_res.output.iloc[0]["answer"]))

    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(md_parts) + "\n")

    print("\n" + "\n\n".join(md_parts))
    print(f"\nSaved {len(plots)} plots + summary.md to {args.out_dir}")


if __name__ == "__main__":
    main()
