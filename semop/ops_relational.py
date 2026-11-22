"""
Deterministic (non-semantic) operators. No LLM involved (assignment R2-2).

- SQLFilter   : WHERE clause executed by DuckDB (price, district, ... quantitative conditions)
- SpatialJoin : join two tables on "distance <= d meters" (apartment <-> park / hospital)
- GroupAgg    : GROUP BY + aggregation (e.g. number of suitable parks per apartment)
- ScoreRank   : weighted sum of several scores, then top-K
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .pipeline import Operator


class SQLFilter(Operator):
    name = "SQLFilter"

    def __init__(self, where: str):
        self.where = where

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        con = duckdb.connect()
        con.register("t", df)
        out = con.execute(f"SELECT * FROM t WHERE {self.where}").df()
        con.close()
        return out

    def describe(self):
        return f"SQLFilter(WHERE {self.where})"


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters. Broadcasts over numpy arrays."""
    R = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


class SpatialJoin(Operator):
    """
    Pairs every left row with every right row within `max_dist_m` meters.
    Output = left columns + right columns (prefixed) + dist_m.
    """
    name = "SpatialJoin"

    def __init__(self, max_dist_m: float, right_prefix: str = "r_",
                 lat="lat", lon="lon", how: str = "inner"):
        self.max_dist_m = max_dist_m
        self.right_prefix = right_prefix
        self.lat, self.lon = lat, lon
        self.how = how   # "inner", or "left" (keep left rows without a match)

    def run(self, left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        L = left.reset_index(drop=True)
        R = right.dropna(subset=[self.lat, self.lon]).reset_index(drop=True).add_prefix(self.right_prefix)
        if len(L) == 0 or len(R) == 0:
            return L.iloc[0:0].assign(dist_m=[])
        d = haversine_m(L[self.lat].to_numpy()[:, None], L[self.lon].to_numpy()[:, None],
                        R[self.right_prefix + self.lat].to_numpy()[None, :],
                        R[self.right_prefix + self.lon].to_numpy()[None, :])
        li, ri = np.nonzero(d <= self.max_dist_m)
        out = pd.concat([L.iloc[li].reset_index(drop=True), R.iloc[ri].reset_index(drop=True)], axis=1)
        out["dist_m"] = d[li, ri].round(1)
        if self.how == "left":
            missing = L.drop(index=np.unique(li))
            out = pd.concat([out, missing], ignore_index=True)
        return out

    def describe(self):
        return f"SpatialJoin(dist <= {self.max_dist_m}m)"


class GroupAgg(Operator):
    name = "GroupAgg"

    def __init__(self, by: list[str], aggs: dict[str, tuple[str, str]]):
        """aggs = {"new_col": ("source_col", "count"|"sum"|"min"|"max"|"mean"|"first")}"""
        self.by, self.aggs = by, aggs

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby(self.by, as_index=False, dropna=False).agg(**self.aggs)


class ScoreRank(Operator):
    """
    score = sum_i weight_i * minmax_normalize(col_i), sorted descending, top-k kept.
    A negative weight means "smaller is better" (e.g. distance, price).
    """
    name = "ScoreRank"

    def __init__(self, weights: dict[str, float], k: int | None = 10, score_col: str = "score"):
        self.weights, self.k, self.score_col = weights, k, score_col

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        s = np.zeros(len(df))
        for col, w in self.weights.items():
            x = df[col].astype(float)
            rng = x.max() - x.min()
            norm = (x - x.min()) / rng if rng > 0 else x * 0
            s += w * norm.fillna(0).to_numpy()
        df[self.score_col] = s.round(4)
        df = df.sort_values(self.score_col, ascending=False)
        return df.head(self.k) if self.k else df
