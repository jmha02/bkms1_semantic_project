"""
Full Assignment R4/R5 evaluation & visualization suite for BKMS1 Assignment 3.

Runs three experiments and exports CSV tables, a Markdown summary, and slide-ready PNG charts:
  1. Extraction Accuracy vs Batch Size:
       KeywordExtract vs SemParkFeatureExtract (batch_size=1, 2, 4)
  2. Semantic Filter & Model Cascade Sweep:
       KeywordFilter vs small model vs large model vs cascade (lo, hi) thresholds
  3. End-to-End Pipeline Optimization & Scale Extrapolation:
       Baseline1_Keyword vs Baseline2_Unoptimized vs Optimized_Pushdown vs
       Optimized_Cascade vs Optimized_Cached (+ extrapolated cost for 500 parks)

Usage:
    # Live Ollama run (uses gemma4:e2b + gemma4:e4b by default)
    python scripts/run_experiments.py \
        --small-model gemma4:e2b --large-model gemma4:e4b \
        --out-dir results/live

    # Run on your own prepared dataset + ground truth
    python scripts/run_experiments.py \
        --data-dir data/seoul --ground-truth data/seoul/park_ground_truth.csv \
        --small-model gemma4:e2b --large-model gemma4:e4b --out-dir results/seoul

    # Offline dry-run (no Ollama needed)
    python scripts/run_experiments.py --mock --out-dir results/mock
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semop import (
    CostTracker,
    Field,
    KeywordExtract,
    KeywordFilter,
    LLMClient,
    LLMResponse,
    QueryParser,
    SemParkFeatureExtract,
    SemSuitabilityFilter,
    SpatialJoin,
    SQLFilter,
    build_baseline1_keyword,
    build_baseline2_unoptimized,
    build_optimized,
    field_accuracy,
    load_tables,
    make_sample_dataset,
    precision_recall_f1,
    ranking_metrics,
)

from semop.domain import DEFAULT_PARK_TEMPLATE

EXTRACT_FIELDS = ["has_water", "has_walking_trail", "has_rest_area", "slope_level", "senior_friendly"]
V1_BASIC_FIELDS = [
    Field("has_water", "boolean", "수변 환경 존재 여부"),
    Field("has_walking_trail", "boolean", "산책로 존재 여부"),
    Field("has_rest_area", "boolean", "휴식공간 존재 여부"),
    Field("slope_level", "string", "경사 수준", enum=["평지", "완만", "급경사", "정보없음"]),
    Field("senior_friendly", "boolean", "고령자 친화 여부"),
]
DEFAULT_QUERY = (
    "서울시 관악구에서 10억 원 이하의 아파트 중 100m 이내에 공원이 있고, "
    "10km 이내에 대형병원이 있는 환경과 근방에 보행환경이 좋은 상권이 있는 아파트를 추천해줘."
)
DEFAULT_CONDITION = (
    "산악·등산 위주의 급경사 공원이 아니며, 수변 환경이나 산책로·광장·휴식공간이 갖춰져 "
    "고령자도 무리 없이 일상적으로 산책하고 휴식하기 적합한 공원이다."
)


# ---------------------------------------------------------------------------
# Offline Mock Client (models realistic small vs large accuracy & token cost)
# ---------------------------------------------------------------------------
class _ExperimentMockClient:
    def __init__(self, tracker: CostTracker, small_model: str, use_cache: bool = False):
        self.tracker = tracker
        self.small_model = small_model
        self.use_cache = use_cache
        self._cache: dict[tuple, LLMResponse] = {}

    def _extract_dict(self, prompt: str, small: bool, prefixed: bool) -> dict:
        is_closed = "폐쇄" in prompt or "불가능" in prompt
        is_steep = "급경사" in prompt
        has_water = (not is_closed) and any(k in prompt for k in ("도림천", "연못", "양재천", "중랑천", "호수", "한강"))
        has_trail = (not is_closed) and any(k in prompt for k in ("산책로", "보행로", "둘레길", "데크길"))
        has_rest = (not is_closed) and ("쉼터 없음" not in prompt) and any(k in prompt for k in ("벤치", "정자", "쉼터"))
        slope = "급경사" if is_steep else ("완만" if "완만" in prompt else ("평지" if "평지" in prompt or "평탄" in prompt else "정보없음"))
        senior = (not is_closed) and (not is_steep) and has_trail
        if small and "자전거" in prompt:
            senior = False  # simulate minor small-model error
        d = {
            "has_water": has_water,
            "has_walking_trail": has_trail,
            "has_rest_area": has_rest,
            "slope_level": slope,
            "senior_friendly": senior,
        }
        return {f"park_{k}": v for k, v in d.items()} if prefixed else d

    def chat(self, prompt, model, system=None, schema=None, temperature=0.0,
             logprobs=False, top_logprobs=5, num_predict=512, think=False):
        from semop.llm import CallRecord

        key = (model, prompt, str(schema))
        if self.use_cache and key in self._cache:
            self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0, cached=True))
            return LLMResponse(**{**self._cache[key].__dict__, "cached": True})

        is_small = model == self.small_model
        if schema and "answer" in (schema.get("properties") or {}):
            is_bad = any(k in prompt for k in ("부적합", "적합하지 않", "불가능", "폐쇄", "별도로 없다"))
            is_ambiguous = "자전거" in prompt or "완만" in prompt
            if is_small and is_ambiguous:
                ans = False if "자전거" in prompt else True
                # Uncertain confidence (P(true) ~ 0.55 or 0.45) to exercise cascade escalation
                lp = [{"token": "true" if ans else "false", "logprob": -0.60,
                       "top_logprobs": [{"token": "true", "logprob": -0.60 if ans else -0.80},
                                        {"token": "false", "logprob": -0.80 if ans else -0.60}]}]
            else:
                ans = not is_bad
                lp = [{"token": "true" if ans else "false", "logprob": -0.05,
                       "top_logprobs": [{"token": "true" if ans else "false", "logprob": -0.05},
                                        {"token": "false" if ans else "true", "logprob": -3.2}]}]
            pt, ot, lat = (90, 6, 0.01) if is_small else (110, 8, 0.03)
            resp = LLMResponse(str({"answer": ans}), {"answer": ans}, pt, ot, lat, False, logprobs=lp)
        elif schema and "items" in (schema.get("properties") or {}):
            blocks = prompt.split("[텍스트 ")[1:]
            prefixed = "park_has_water" in str(schema)
            items = []
            for idx, blk in enumerate(blocks):
                items.append({"idx": idx, **self._extract_dict(blk, is_small, prefixed)})
            resp = LLMResponse("{}", {"items": items}, 90 * len(blocks), 30 * len(blocks), 0.02, False)
        elif schema and "has_water" in str(schema):
            prefixed = "park_has_water" in str(schema)
            d = self._extract_dict(prompt, is_small, prefixed)
            pt, ot, lat = (140, 35, 0.015) if is_small else (150, 38, 0.04)
            resp = LLMResponse(str(d), d, pt, ot, lat, False)
        else:
            resp = LLMResponse("상위 추천 아파트 비교 요약입니다.", None, 120, 40, 0.02, False)

        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, resp.latency_s, cached=False))
        if self.use_cache:
            self._cache[key] = resp
        return resp


def _make_client(tracker: CostTracker, mock: bool, small_model: str,
                 cache_path: str | None = None, use_cache: bool = False):
    if mock:
        return _ExperimentMockClient(tracker, small_model=small_model, use_cache=use_cache)
    return LLMClient(tracker=tracker, cache_path=cache_path, use_cache=use_cache)


# ---------------------------------------------------------------------------
# Experiment 1: Extraction Accuracy vs Batch Size
# ---------------------------------------------------------------------------
def run_exp1_extraction(parks: pd.DataFrame, gt: pd.DataFrame,
                        small_model: str, large_model: str,
                        batch_sizes: list[int], workers: int, mock: bool) -> pd.DataFrame:
    parks_str = parks.copy()
    gt_str = gt.copy()
    parks_str["park_id"] = parks_str["park_id"].astype(str)
    gt_str["park_id"] = gt_str["park_id"].astype(str)
    eval_parks = parks_str[parks_str["park_id"].isin(set(gt_str["park_id"]))].reset_index(drop=True)
    rows = []

    # Keyword baseline
    t0 = time.perf_counter()
    kw_out = KeywordExtract(
        columns=["name", "description", "facilities"],
        bool_rules={
            "has_water": ["하천", "수변", "연못", "호수", "분수", "도림천"],
            "has_walking_trail": ["산책로", "보행로", "둘레길", "데크길", "트랙"],
            "has_rest_area": ["벤치", "정자", "쉼터", "휴게"],
            "senior_friendly": ["무장애", "평지", "완만", "고령자", "유모차"],
        },
        enum_rules={
            "slope_level": ("정보없음", [
                ("급경사", ["급경사", "가파른", "계단"]),
                ("평지", ["평지", "평탄"]),
                ("완만", ["완만", "무장애"]),
            ])
        },
    ).run(eval_parks)
    kw_acc = field_accuracy(kw_out, gt_str, EXTRACT_FIELDS, id_col="park_id")
    rows.append({
        "method": "KeywordExtract",
        "model": "rule",
        "batch_size": 0,
        **{f: round(kw_acc[f], 4) for f in EXTRACT_FIELDS},
        "macro_avg": round(kw_acc["macro_avg"], 4),
        "llm_calls": 0,
        "total_tokens": 0,
        "failures": 0,
        "wall_s": round(time.perf_counter() - t0, 2),
    })

    # Prompt ablation (v1 naive fields & instruction vs v2 domain-calibrated fields & instruction) + batch sizes
    configs: list[tuple[str, str, int, list[Field] | None, str | None]] = [
        (f"SemExtract_v1_basic({small_model})", small_model, 1, V1_BASIC_FIELDS, "다음 텍스트에서 속성을 추출하라."),
    ]
    for bs in batch_sizes:
        configs.append((f"SemExtract_v2({small_model}, bs={bs})", small_model, bs, None, None))
    if large_model and large_model != small_model:
        configs.append((f"SemExtract_v2({large_model}, bs=1)", large_model, 1, None, None))

    for label, model, bs, custom_fields, custom_instr in configs:
        tracker = CostTracker()
        client = _make_client(tracker, mock=mock, small_model=small_model)
        op = SemParkFeatureExtract(
            client, model=model, fields=custom_fields, dedup=False, batch_size=bs, max_workers=workers
        )
        if custom_instr is not None:
            op.instruction = custom_instr
        t0 = time.perf_counter()
        with tracker.scope(label):
            out = op.run(eval_parks)
        wall = round(time.perf_counter() - t0, 2)
        acc = field_accuracy(out, gt_str, EXTRACT_FIELDS, id_col="park_id")
        s = tracker.summary()[0] if tracker.summary() else {"llm_calls": 0, "total_tokens": 0, "failures": 0}
        rows.append({
            "method": label,
            "model": model,
            "batch_size": bs,
            **{f: round(acc[f], 4) for f in EXTRACT_FIELDS},
            "macro_avg": round(acc["macro_avg"], 4),
            "llm_calls": s["llm_calls"],
            "total_tokens": s["total_tokens"],
            "failures": max(s["failures"], op.n_failed),
            "wall_s": wall,
        })

    return pd.DataFrame(rows)


def _merge_parks_and_gt(parks: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Merge `parks` with only the target `suitable` label (no extracted GT columns to prevent leakage)."""
    gt_cols = ["park_id"] + (["suitable"] if "suitable" in gt.columns else [])
    gt_sub = gt[gt_cols].copy()
    p = parks.copy()
    p["park_id"] = p["park_id"].astype(str)
    gt_sub["park_id"] = gt_sub["park_id"].astype(str)
    return p.merge(gt_sub, on="park_id", how="inner")


def collect_filter_errors(parks: pd.DataFrame, gt: pd.DataFrame, condition: str,
                          small_model: str, workers: int, mock: bool) -> pd.DataFrame:
    """Export concrete FP/FN examples comparing KeywordFilter vs SemSuitabilityFilter (raw text only)."""
    eval_df = _merge_parks_and_gt(parks, gt)
    kw = KeywordFilter(
        columns=["name", "description", "facilities"],
        keywords=["산책로", "수변", "보행로", "쉼터", "데크길"],
        mode="any", keep_all=True,
    ).run(eval_df)
    tracker = CostTracker()
    client = _make_client(tracker, mock=mock, small_model=small_model)
    sem = SemSuitabilityFilter(
        client, model=small_model, condition=condition,
        template=DEFAULT_PARK_TEMPLATE,
        dedup=False, max_workers=workers, keep_all=True,
    ).run(eval_df)

    merged = eval_df[["park_id", "name", "district", "description", "suitable"]].copy()
    merged["kw_pass"] = kw["kw_pass"].to_numpy()
    merged["sem_pass"] = sem["sem_pass"].to_numpy()
    merged["sem_p_true"] = sem["sem_p_true"].to_numpy()
    merged["kw_error"] = merged["kw_pass"] != merged["suitable"]
    merged["sem_error"] = merged["sem_pass"] != merged["suitable"]
    return merged[merged["kw_error"] | merged["sem_error"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Experiment 2: Filter Accuracy & Model Cascade Sweep
# ---------------------------------------------------------------------------
def run_exp2_cascade(parks: pd.DataFrame, gt: pd.DataFrame, condition: str,
                     small_model: str, large_model: str,
                     thresholds: list[tuple[float, float]], workers: int, mock: bool) -> pd.DataFrame:
    eval_df = _merge_parks_and_gt(parks, gt)
    truth_mask = eval_df["suitable"].astype(bool).tolist()
    rows = []

    # Keyword filter baseline
    t0 = time.perf_counter()
    kw_out = KeywordFilter(
        columns=["name", "description", "facilities"],
        keywords=["산책로", "수변", "보행로", "쉼터", "데크길"],
        mode="any",
        keep_all=True,
    ).run(eval_df)
    m = precision_recall_f1(kw_out["kw_pass"].tolist(), truth_mask)
    rows.append({
        "method": "KeywordFilter",
        "lo": None, "hi": None,
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
        "f1": round(m["f1"], 4),
        "accuracy": round(m["accuracy"], 4),
        "escalation_rate": 0.0,
        "llm_calls": 0,
        "total_tokens": 0,
        "wall_s": round(time.perf_counter() - t0, 2),
    })

    # Small only, Cascade sweeps, Large only
    runs: list[tuple[str, str, str | None, float, float]] = [
        (f"Small({small_model})", small_model, None, 0.0, 1.0),
    ]
    if large_model and large_model != small_model:
        for lo, hi in thresholds:
            runs.append((f"Cascade({lo:.2f},{hi:.2f})", small_model, large_model, lo, hi))
        runs.append((f"Large({large_model})", large_model, None, 0.0, 1.0))

    for label, model, cascade, lo, hi in runs:
        tracker = CostTracker()
        client = _make_client(tracker, mock=mock, small_model=small_model)
        op = SemSuitabilityFilter(
            client, model=model, condition=condition,
            template=DEFAULT_PARK_TEMPLATE,
            cascade_model=cascade, lo=lo, hi=hi,
            dedup=False, max_workers=workers, keep_all=True,
        )
        t0 = time.perf_counter()
        with tracker.scope(label):
            out = op.run(eval_df)
        wall = round(time.perf_counter() - t0, 2)
        m = precision_recall_f1(out["sem_pass"].tolist(), truth_mask)
        s = tracker.summary()[0] if tracker.summary() else {"llm_calls": 0, "total_tokens": 0}
        rows.append({
            "method": label,
            "lo": lo if cascade else None,
            "hi": hi if cascade else None,
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "escalation_rate": op.stats.get("escalation_rate", 0.0) if cascade else (1.0 if model == large_model else 0.0),
            "llm_calls": s["llm_calls"],
            "total_tokens": s["total_tokens"],
            "wall_s": wall,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiment 3: End-to-End Pipelines + Full-Scale Cost Extrapolation
# ---------------------------------------------------------------------------
def run_exp3_pipelines(tables: dict[str, pd.DataFrame], relevant_ids: set[str] | None,
                       query: str, condition: str, small_model: str, large_model: str,
                       workers: int, mock: bool, extrapolate_parks: int = 500) -> pd.DataFrame:
    pq = QueryParser().parse_rule(query)
    pq.semantic_condition = condition
    n_parks = max(len(tables["parks"]), 1)
    scale = extrapolate_parks / n_parks
    rows = []

    def _record(label: str, res, scale_factor: float):
        rep = res.report()
        rank_df = res.get("score_rank", res.output)
        ranked_ids = list(rank_df["apt_id"]) if rank_df is not None and "apt_id" in rank_df.columns else []
        calls = int(rep["llm_calls"].sum())
        tokens = int(rep["total_tokens"].sum())
        row = {
            "pipeline": label,
            "top_apts": ", ".join(ranked_ids[:3]),
            "llm_calls": calls,
            "cache_hits": int(rep["cache_hits"].sum()),
            "failures": int(rep["failures"].sum()),
            "total_tokens": tokens,
            "wall_s": res.wall_s,
            f"est_calls_{extrapolate_parks}p": int(round(calls * scale_factor)),
            f"est_tokens_{extrapolate_parks}p": int(round(tokens * scale_factor)),
        }
        if relevant_ids:
            row.update(ranking_metrics(ranked_ids, relevant_ids, ks=(3, 5)))
        rows.append(row)

    # 1) Baseline 1 (Keyword)
    r1 = build_baseline1_keyword(pq, tracker=CostTracker()).run(tables, verbose=False)
    _record("Baseline1_Keyword", r1, 0.0)

    # 2) Baseline 2 (Unoptimized: SemOp on all parks)
    t2 = CostTracker()
    c2 = _make_client(t2, mock=mock, small_model=small_model)
    r2 = build_baseline2_unoptimized(pq, c2, model=small_model, max_workers=workers, tracker=t2).run(
        tables, verbose=False
    )
    _record("Baseline2_Unoptimized", r2, scale)

    # 3) Optimized (Pushdown + Dedup)
    t3 = CostTracker()
    c3 = _make_client(t3, mock=mock, small_model=small_model)
    r3 = build_optimized(pq, c3, model=small_model, max_workers=workers, tracker=t3).run(
        tables, verbose=False
    )
    _record("Optimized_Pushdown", r3, scale)

    # 4) Optimized + Cascade + Cache (Cold & Warm)
    with tempfile.TemporaryDirectory() as tmp:
        cache_path = os.path.join(tmp, "exp3_cache.sqlite")
        t4 = CostTracker()
        c4 = _make_client(t4, mock=mock, small_model=small_model, cache_path=cache_path, use_cache=True)
        p4 = build_optimized(
            pq, c4, model=small_model,
            cascade_model=large_model if large_model != small_model else None,
            max_workers=workers, with_summary=False, tracker=t4,
        )
        r4_cold = p4.run(tables, verbose=False)
        _record("Optimized_Cascade_Cold", r4_cold, scale)

        r4_warm = p4.run(tables, verbose=False)
        _record("Optimized_Cached", r4_warm, 0.0)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Slide-Ready Plots
# ---------------------------------------------------------------------------
def save_plots(exp1: pd.DataFrame, exp2: pd.DataFrame, exp3: pd.DataFrame, out_dir: str) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved = []

    # Fig 1: Extraction Field Accuracy & Token Cost
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(range(len(exp1)), exp1["macro_avg"], color="#2b6cb0")
    ax1.set_xticks(range(len(exp1)))
    ax1.set_xticklabels(exp1["method"], rotation=20, ha="right", fontsize=8)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("Macro Field Accuracy")
    ax1.set_title("Exp 1: Extraction Accuracy")
    for i, v in enumerate(exp1["macro_avg"]):
        ax1.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    ax2.bar(range(len(exp1)), exp1["total_tokens"], color="#dd6b20")
    ax2.set_xticks(range(len(exp1)))
    ax2.set_xticklabels(exp1["method"], rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Total Tokens")
    ax2.set_title("Exp 1: Extraction Token Cost")
    for i, v in enumerate(exp1["total_tokens"]):
        ax2.text(i, v + max(exp1["total_tokens"].max() * 0.02, 5), f"{int(v)}", ha="center", fontsize=8)

    fig.tight_layout()
    p1 = os.path.join(out_dir, "fig1_extraction_accuracy.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Fig 2: Filter / Cascade Pareto (Wall Time & Tokens vs F1)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.scatter(exp2["total_tokens"], exp2["f1"], s=85, color="#2f855a", zorder=3)
    offsets = [(8, 6), (8, 10), (-15, 12), (-15, -18), (-85, -18), (8, -16)]
    for idx, (_, row) in enumerate(exp2.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{row['method']} ({row['f1']:.3f})",
            (row["total_tokens"], row["f1"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
        )
    max_tok = max(float(exp2["total_tokens"].max()), 1.0)
    ax.set_xlim(-max_tok * 0.06, max_tok * 1.18)
    ax.set_xlabel("Total Tokens")
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0.5, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title("Exp 2: SemFilter & Model Cascade (Tokens vs F1)")
    fig.tight_layout()
    p2 = os.path.join(out_dir, "fig2_cascade_pareto.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # Fig 3: End-to-End Pipeline Comparison (Calls & P@3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(range(len(exp3)), exp3["llm_calls"], color="#4c51bf")
    ax1.set_xticks(range(len(exp3)))
    ax1.set_xticklabels(exp3["pipeline"], rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("LLM Calls")
    ax1.set_title("Exp 3: End-to-End LLM Calls")
    for i, v in enumerate(exp3["llm_calls"]):
        ax1.text(i, v + max(exp3["llm_calls"].max() * 0.02, 0.3), f"{int(v)}", ha="center", fontsize=8)

    if "P@3" in exp3.columns:
        ax2.bar(range(len(exp3)), exp3["P@3"], color="#38a169")
        ax2.set_xticks(range(len(exp3)))
        ax2.set_xticklabels(exp3["pipeline"], rotation=20, ha="right", fontsize=8)
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel("Precision@3")
        ax2.set_title("Exp 3: Recommendation Quality (P@3)")
        for i, v in enumerate(exp3["P@3"]):
            ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    else:
        ax2.bar(range(len(exp3)), exp3["total_tokens"], color="#d69e2e")
        ax2.set_xticks(range(len(exp3)))
        ax2.set_xticklabels(exp3["pipeline"], rotation=20, ha="right", fontsize=8)
        ax2.set_ylabel("Total Tokens")
        ax2.set_title("Exp 3: End-to-End Token Cost")

    fig.tight_layout()
    p3 = os.path.join(out_dir, "fig3_pipeline_cost_quality.png")
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _compute_relevant_apts(tables: dict[str, pd.DataFrame], gt: pd.DataFrame, query: str) -> set[str]:
    """Derive exact ground-truth relevant apartment IDs using SQL/Spatial filters + ground-truth park labels."""
    pq = QueryParser().parse_rule(query)
    clauses = []
    if pq.district:
        clauses.append(f"district = '{pq.district.replace(chr(39), chr(39) * 2)}'")
    if pq.max_price_manwon is not None:
        clauses.append(f"price_manwon <= {int(pq.max_price_manwon)}")
    apts = SQLFilter(" AND ".join(clauses) if clauses else "1 = 1").run(tables["apartments"])
    if pq.hospital_max_dist_m is not None:
        hosps = SQLFilter("is_large = true").run(tables["hospitals"]) if pq.require_large_hospital else tables["hospitals"]
        jh = SpatialJoin(pq.hospital_max_dist_m, right_prefix="hosp_").run(apts, hosps)
        apts = apts[apts["apt_id"].isin(set(jh["apt_id"]))].reset_index(drop=True)
    if pq.park_max_dist_m is None:   # no park in the query -> every apartment that passed is relevant
        return set(apts["apt_id"])
    good_park_ids = set(gt[gt["suitable"].astype(bool)]["park_id"].astype(str))
    good_parks = tables["parks"][tables["parks"]["park_id"].astype(str).isin(good_park_ids)]
    jp = SpatialJoin(pq.park_max_dist_m, right_prefix="park_").run(apts, good_parks)
    return set(jp["apt_id"])


def main():
    ap = argparse.ArgumentParser(description="Run BKMS1 Assignment 3 R4/R5 experiments.")
    ap.add_argument("--data-dir", default=None, help="Directory containing apartments/parks/hospitals CSVs")
    ap.add_argument("--ground-truth", default=None, help="Path to park_ground_truth.csv")
    ap.add_argument("--query", default=DEFAULT_QUERY, help="Target natural-language apartment query")
    ap.add_argument("--condition", default=DEFAULT_CONDITION, help="Qualitative park suitability condition")
    ap.add_argument("--out-dir", default="results/latest")
    ap.add_argument("--small-model", default="qwen3.5:2b")
    ap.add_argument("--large-model", default="qwen3.5:9b")
    ap.add_argument("--batch-sizes", default="1,2,4", help="Comma-separated batch sizes for Exp 1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--extrapolate-parks", type=int, default=500)
    ap.add_argument("--mock", action="store_true", help="Run offline with mock LLM responses")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    if args.data_dir:
        tables = load_tables(args.data_dir, dedupe_parks=False)
        gt_path = args.ground_truth or os.path.join(args.data_dir, "park_ground_truth.csv")
        gt = pd.read_csv(gt_path) if os.path.exists(gt_path) else None
        relevant_ids = _compute_relevant_apts(tables, gt, args.query) if gt is not None else None
    else:
        ds = make_sample_dataset()
        tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
        gt = ds.park_ground_truth
        relevant_ids = ds.relevant_apt_ids

    exp1 = run_exp1_extraction(
        tables["parks"], gt, args.small_model, args.large_model,
        batch_sizes=batch_sizes, workers=args.workers, mock=args.mock,
    ) if gt is not None else pd.DataFrame()
    if len(exp1):
        exp1.to_csv(os.path.join(args.out_dir, "exp1_extraction.csv"), index=False)
        print("Saved exp1_extraction.csv", flush=True)

    thresholds = [(0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]
    exp2 = run_exp2_cascade(
        tables["parks"], gt, args.condition, args.small_model, args.large_model,
        thresholds=thresholds, workers=args.workers, mock=args.mock,
    ) if gt is not None else pd.DataFrame()
    if len(exp2):
        exp2.to_csv(os.path.join(args.out_dir, "exp2_cascade.csv"), index=False)
        print("Saved exp2_cascade.csv", flush=True)

    exp3 = run_exp3_pipelines(
        tables, relevant_ids, args.query, args.condition, args.small_model, args.large_model,
        workers=args.workers, mock=args.mock, extrapolate_parks=args.extrapolate_parks,
    )
    exp3.to_csv(os.path.join(args.out_dir, "exp3_pipelines.csv"), index=False)
    print("Saved exp3_pipelines.csv", flush=True)

    err_df = collect_filter_errors(
        tables["parks"], gt, args.condition, args.small_model, workers=args.workers, mock=args.mock
    ) if gt is not None else pd.DataFrame()
    if len(err_df):
        err_df.to_csv(os.path.join(args.out_dir, "error_cases.csv"), index=False, encoding="utf-8-sig")

    plots = save_plots(exp1, exp2, exp3, args.out_dir) if (len(exp1) and len(exp2)) else []

    md_parts = [f"# BKMS1 Assignment 3 Experiment Summary (`small={args.small_model}`, `large={args.large_model}`)\n"]
    if len(exp1):
        md_parts.append("## Exp 1: Feature Extraction (Keyword vs SemExtract & Batch Size)\n" + _df_to_markdown(exp1))
    if len(exp2):
        md_parts.append("## Exp 2: Semantic Filter & Model Cascade Sweep\n" + _df_to_markdown(exp2))
    md_parts.append("## Exp 3: End-to-End Pipelines & Cost Extrapolation\n" + _df_to_markdown(exp3))
    summary_path = os.path.join(args.out_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(md_parts) + "\n")

    print("\n".join(md_parts))
    print(f"\nSaved artifacts to {args.out_dir}: summary.md + {len(plots)} PNG figures")


if __name__ == "__main__":
    main()
