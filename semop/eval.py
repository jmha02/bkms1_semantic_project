"""Evaluation metrics for semantic filtering and extraction."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def precision_recall_f1(predicted, truth) -> dict[str, float]:
    """
    Compute precision, recall, and F1.

    Supports either:
      - sets (or collections of hashable IDs), matching `snusemo.eval.precision_recall_f1`, or
      - boolean sequences / `pd.Series` of equal length (also includes `accuracy`).
    """
    if isinstance(predicted, set) and isinstance(truth, set):
        hit = len(predicted & truth)
        p = hit / len(predicted) if predicted else 0.0
        r = hit / len(truth) if truth else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": p, "recall": r, "f1": f1}

    pred_list = [bool(x) for x in predicted]
    truth_list = [bool(x) for x in truth]
    if len(pred_list) != len(truth_list):
        raise ValueError(f"Length mismatch: predicted={len(pred_list)}, truth={len(truth_list)}")

    tp = sum(p and t for p, t in zip(pred_list, truth_list))
    fp = sum(p and not t for p, t in zip(pred_list, truth_list))
    fn = sum((not p) and t for p, t in zip(pred_list, truth_list))
    tn = sum((not p) and (not t) for p, t in zip(pred_list, truth_list))

    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    acc = (tp + tn) / len(pred_list) if pred_list else 0.0
    return {"precision": p, "recall": r, "f1": f1, "accuracy": acc}


def field_accuracy(pred_df: pd.DataFrame, truth_df: pd.DataFrame,
                   fields: Iterable[str], id_col: str | None = None) -> dict[str, float]:
    """
    Compare extracted columns in `pred_df` against `truth_df`.

    Returns `{field_name: accuracy, ..., "macro_avg": mean_accuracy}`.
    If `id_col` is given, rows are aligned on `id_col`; otherwise aligned by position.
    """
    fields_list = list(fields)
    if not fields_list:
        return {"macro_avg": 0.0}

    if id_col is not None:
        merged = pred_df.merge(truth_df, on=id_col, suffixes=("_pred", "_truth"))
        n = len(merged)
        scores = {}
        for f in fields_list:
            if n == 0:
                scores[f] = 0.0
            else:
                a = merged[f"{f}_pred"]
                b = merged[f"{f}_truth"]
                eq = (a == b) | (a.isna() & b.isna())
                scores[f] = float(eq.mean())
    else:
        if len(pred_df) != len(truth_df):
            raise ValueError(f"Length mismatch: pred_df={len(pred_df)}, truth_df={len(truth_df)}")
        n = len(pred_df)
        p_reset = pred_df.reset_index(drop=True)
        t_reset = truth_df.reset_index(drop=True)
        scores = {}
        for f in fields_list:
            if n == 0:
                scores[f] = 0.0
            else:
                a = p_reset[f]
                b = t_reset[f]
                eq = (a == b) | (a.isna() & b.isna())
                scores[f] = float(eq.mean())

    scores["macro_avg"] = sum(scores.values()) / len(fields_list)
    return scores


def precision_at_k(ranked_ids: Iterable, relevant_ids: set, k: int) -> float:
    """Standard IR Precision@K: hits among the top-k unique ranked items divided by k."""
    if k <= 0:
        return 0.0
    top_k = list(dict.fromkeys(ranked_ids))[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: Iterable, relevant_ids: set, k: int) -> float:
    """Fraction of `relevant_ids` recovered in the top-k unique ranked items."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = list(dict.fromkeys(ranked_ids))[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / len(relevant_ids)


def ranking_metrics(ranked_ids: Iterable, relevant_ids: set,
                    ks: Iterable[int] = (3, 5, 10)) -> dict[str, float]:
    """Compute Precision@K and Recall@K across multiple K values."""
    ids = list(dict.fromkeys(ranked_ids))
    out: dict[str, float] = {}
    for k in ks:
        out[f"P@{k}"] = round(precision_at_k(ids, relevant_ids, k), 4)
        out[f"R@{k}"] = round(recall_at_k(ids, relevant_ids, k), 4)
    return out
