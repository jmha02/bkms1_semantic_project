"""
Deterministic (non-semantic) operators. No LLM involved (assignment R2-2 / Baseline 1).

- SQLFilter      : WHERE clause executed by DuckDB (price, district, ... quantitative conditions)
- SpatialJoin    : join two tables on "distance <= d meters" (apartment <-> park / hospital)
- GroupAgg       : GROUP BY + aggregation (e.g. number of suitable parks per apartment)
- ScoreRank      : weighted sum of several scores, then top-K
- KeywordExtract : rule/keyword-based attribute extraction (Baseline 1 comparison for SemExtract)
- KeywordFilter  : rule/keyword-based text filtering (Baseline 1 comparison for SemFilter)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pipeline import Operator


class SQLFilter(Operator):
    name = "SQLFilter"

    def __init__(self, where: str):
        self.where = where

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            import duckdb
        except ImportError as e:
            raise ImportError(
                "duckdb is required for SQLFilter. Install it with `pip install duckdb`."
            ) from e

        with duckdb.connect() as con:
            con.register("t", df)
            return con.execute(f"SELECT * FROM t WHERE {self.where}").df()

    def describe(self):
        return f"SQLFilter(WHERE {self.where})"


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters. Broadcasts over numpy arrays."""
    R = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class SpatialJoin(Operator):
    """
    Pairs every left row with every right row within `max_dist_m` meters.
    Output = left columns + right columns (prefixed) + dist_m.
    """
    name = "SpatialJoin"

    def __init__(self, max_dist_m: float, right_prefix: str = "r_",
                 lat="lat", lon="lon", how: str = "inner"):
        if how not in ("inner", "left"):
            raise ValueError(f"how must be 'inner' or 'left', got {how!r}")
        self.max_dist_m = max_dist_m
        self.right_prefix = right_prefix
        self.lat, self.lon = lat, lon
        self.how = how   # "inner", or "left" (keep left rows without a match)

    def run(self, left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        for side, frame in (("left", left), ("right", right)):
            missing = [c for c in (self.lat, self.lon) if c not in frame.columns]
            if missing:
                raise KeyError(f"{side} table is missing coordinate columns {missing}")

        L = left.reset_index(drop=True)
        R = right.dropna(subset=[self.lat, self.lon]).reset_index(drop=True).add_prefix(self.right_prefix)
        empty_right_cols = {c: pd.Series(dtype=R[c].dtype) for c in R.columns}

        if len(L) == 0 or len(R) == 0:
            if self.how == "left" and len(L) > 0:
                return L.assign(**empty_right_cols, dist_m=np.nan)
            return L.iloc[0:0].assign(**empty_right_cols, dist_m=pd.Series(dtype="float64"))

        d = haversine_m(L[self.lat].to_numpy()[:, None], L[self.lon].to_numpy()[:, None],
                        R[self.right_prefix + self.lat].to_numpy()[None, :],
                        R[self.right_prefix + self.lon].to_numpy()[None, :])
        li, ri = np.nonzero(d <= self.max_dist_m)
        out = pd.concat([L.iloc[li].reset_index(drop=True), R.iloc[ri].reset_index(drop=True)], axis=1)
        out["dist_m"] = d[li, ri].round(1)
        if self.how == "left":
            missing = L.drop(index=np.unique(li))
            if len(missing) > 0:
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
        missing = [c for c in self.by if c not in df.columns]
        missing += [col for col, _ in self.aggs.values() if col not in df.columns]
        if missing:
            raise KeyError(f"GroupAgg missing columns {list(dict.fromkeys(missing))}")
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
        missing = [c for c in self.weights if c not in df.columns]
        if missing:
            raise KeyError(f"ScoreRank missing columns {missing}")

        df = df.copy()
        if len(df) == 0:
            df[self.score_col] = pd.Series(dtype="float64")
            return df

        s = np.zeros(len(df))
        for col, w in self.weights.items():
            x = df[col].astype(float)
            rng = x.max() - x.min()
            norm = (x - x.min()) / rng if (pd.notna(rng) and rng > 0) else x * 0
            s += w * norm.fillna(0).to_numpy()
        df[self.score_col] = s.round(4)
        df = df.sort_values(self.score_col, ascending=False)
        return df.head(self.k) if (self.k is not None and self.k > 0) else df


def _concat_text(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Keyword operator missing columns {missing}")
    if len(df) == 0:
        return pd.Series(dtype=str)
    parts = [df[c].fillna("").astype(str) for c in columns]
    joined = parts[0]
    for p in parts[1:]:
        joined = joined + " " + p
    return joined.str.lower()


class KeywordExtract(Operator):
    """
    Deterministic keyword baseline for SemExtract (Baseline 1).

    `bool_rules`: `{out_col: [kw1, kw2, ...]}` -> True if any keyword appears.
    `enum_rules`: `{out_col: (default_val, [(label, [kw1, ...]), ...])}` -> first matching label.
    """
    name = "KeywordExtract"

    def __init__(self, columns: list[str],
                 bool_rules: dict[str, list[str]] | None = None,
                 enum_rules: dict[str, tuple[str, list[tuple[str, list[str]]]]] | None = None):
        self.columns = columns
        self.bool_rules = bool_rules or {}
        self.enum_rules = enum_rules or {}

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reset_index(drop=True).copy()
        text = _concat_text(out, self.columns)
        if len(out) == 0:
            for col in self.bool_rules:
                out[col] = pd.Series(dtype=bool)
            for col in self.enum_rules:
                out[col] = pd.Series(dtype=object)
            return out

        for col, kws in self.bool_rules.items():
            lowered = [k.lower() for k in kws]
            out[col] = text.apply(lambda t: any(k in t for k in lowered))

        for col, (default_val, branches) in self.enum_rules.items():
            lowered_branches = [(label, [k.lower() for k in kws]) for label, kws in branches]

            def _pick(t: str, default=default_val, brs=lowered_branches):
                for label, kws in brs:
                    if any(k in t for k in kws):
                        return label
                return default

            out[col] = text.apply(_pick)

        return out

    def describe(self):
        cols = list(self.bool_rules) + list(self.enum_rules)
        return f"KeywordExtract({', '.join(cols)})"


class KeywordFilter(Operator):
    """
    Deterministic keyword baseline for SemFilter (Baseline 1).

    Keeps rows whose text in `columns` matches `keywords` (`mode='any'|'all'`)
    and contains none of `exclude_keywords`.
    """
    name = "KeywordFilter"

    def __init__(self, columns: list[str], keywords: list[str],
                 exclude_keywords: list[str] | None = None,
                 mode: str = "any", keep_all: bool = False,
                 out_col: str = "kw_pass"):
        if mode not in ("any", "all"):
            raise ValueError(f"mode must be 'any' or 'all', got {mode!r}")
        self.columns = columns
        self.keywords = [k.lower() for k in keywords]
        self.exclude_keywords = [k.lower() for k in (exclude_keywords or [])]
        self.mode = mode
        self.keep_all = keep_all
        self.out_col = out_col

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reset_index(drop=True).copy()
        text = _concat_text(out, self.columns)
        if len(out) == 0:
            out[self.out_col] = pd.Series(dtype=bool)
            return out

        def _match(t: str) -> bool:
            if self.exclude_keywords and any(k in t for k in self.exclude_keywords):
                return False
            if not self.keywords:
                return True
            if self.mode == "all":
                return all(k in t for k in self.keywords)
            return any(k in t for k in self.keywords)

        out[self.out_col] = text.apply(_match)
        return out if self.keep_all else out[out[self.out_col]].reset_index(drop=True)

    def describe(self):
        return f"KeywordFilter({self.mode}: {self.keywords})"
