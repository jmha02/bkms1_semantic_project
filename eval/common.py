"""
Shared helpers for the query-level evaluation suite (eval/).

- Gold rules: how a park's ground-truth labels decide whether it satisfies a query's
  qualitative condition. Edit `CONDITION_RULES` if the team agrees on different rules.
- Data loading for the "labeled" scope: the park table is restricted to the parks in
  `park_ground_truth.csv`, so every park a query can reach has a gold label.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semop import load_tables  # noqa: E402

EVAL_DIR = ROOT / "eval"
DEFAULT_DATA_DIR = ROOT / "data" / "seoul"

# Qualitative-condition tags, matching the keywords QueryParser.parse_rule reacts to.
TAG_KEYWORDS = {"water": "수변", "walkenv": "보행환경", "senior": "고령"}

# Gold rule per tag, evaluated on one ground-truth park row (`g`).
# Tagged conditions end with "산책 및 휴식에 적합한 공원 환경이다", hence BASE.
BASE = lambda g: bool(g["has_walking_trail"] or g["has_rest_area"])  # noqa: E731
CONDITION_RULES = {
    "water": lambda g: bool(g["has_water"]),
    "walkenv": lambda g: bool(g["has_walking_trail"]),
    "senior": lambda g: bool(g["senior_friendly"]) and g["slope_level"] != "급경사",
}


def park_satisfies(g: pd.Series, tags: list[str]) -> bool:
    """Gold decision for one park. No tags -> the default condition, labeled as `suitable`."""
    if not tags:
        return bool(g["suitable"])
    return BASE(g) and all(CONDITION_RULES[t](g) for t in tags)


def _to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "yes", "y", "o"))


def load_ground_truth(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    gt = pd.read_csv(Path(data_dir) / "park_ground_truth.csv", dtype={"park_id": str})
    for c in ("has_water", "has_walking_trail", "has_rest_area", "senior_friendly", "suitable"):
        gt[c] = _to_bool(gt[c])
    gt["slope_level"] = gt["slope_level"].fillna("정보없음")
    return gt.set_index("park_id")


def load_eval_tables(data_dir: str | Path = DEFAULT_DATA_DIR, scope: str = "labeled") -> dict:
    """scope='labeled' keeps only ground-truth parks; scope='all' keeps every park."""
    tables = load_tables(str(data_dir), dedupe_parks=False)
    if scope == "labeled":
        gt_ids = set(load_ground_truth(data_dir).index)
        parks = tables["parks"]
        tables["parks"] = parks[parks["park_id"].isin(gt_ids)].reset_index(drop=True)
    tables["apartments"].attrs["semop_data_dir"] = os.path.abspath(data_dir)
    return tables


def haversine_matrix(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Pairwise great-circle distance (m), shape (len(lat1), len(lat2))."""
    r = 6_371_000.0
    p1, p2 = np.radians(np.asarray(lat1))[:, None], np.radians(np.asarray(lat2))[None, :]
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2))[None, :] - np.radians(np.asarray(lon1))[:, None]
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
