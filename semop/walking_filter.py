"""Relational operator that re-checks apartment–park pairs on the Seoul pedestrian network.

It plugs into the regular recommendation pipelines right after the straight-line
`SpatialJoin`: straight-line distance is a lower bound of walking distance, so the
join is a safe pre-filter and only its candidate pairs are routed. Apartments and
parks are represented by their coordinates in apartments.csv / parks.csv.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from .pipeline import Operator
from .walking_routes import WalkingRouter

WALK_COLUMNS = ["straight_dist_m", "walk_dist_m", "walk_crossings"]

_ROUTERS: dict[str, WalkingRouter] = {}
_ROUTES: dict[tuple, dict] = {}   # (data_dir, avoid_crossings, apt_id, park_id) -> route


def _router(data_dir) -> WalkingRouter:
    key = str(Path(data_dir).resolve())
    if key not in _ROUTERS:
        walking = Path(key) / "walking"
        if not (walking / "walk_edges.csv").is_file():
            raise FileNotFoundError(f"보행망 데이터(walk_edges.csv, walk_nodes.csv)를 찾을 수 없습니다: {walking}")
        _ROUTERS[key] = WalkingRouter(walking)
    return _ROUTERS[key]


class WalkingParkFilter(Operator):
    """Keep pairs whose walking route is within `max_walk_m` (optionally avoiding crosswalks).

    Replaces `dist_m` with the walking distance so the downstream ranking uses it;
    the original straight-line value is kept in `straight_dist_m`.
    """
    name = "WalkingParkFilter"

    def __init__(self, data_dir, max_walk_m: float, avoid_crossings: bool = False,
                 park_prefix: str = "park_"):
        if data_dir is None:
            raise ValueError(
                "보행망 조건이 있는 질의는 실데이터가 필요합니다. "
                "--data-dir로 walking/ 폴더가 있는 데이터 디렉터리를 지정해 주세요."
            )
        self.data_dir = data_dir
        self.max_walk_m = float(max_walk_m)
        self.avoid_crossings = bool(avoid_crossings)
        self.park_prefix = park_prefix
        self.stats: Counter = Counter()

    def describe(self):
        cross = ", 횡단보도 제외" if self.avoid_crossings else ""
        return f"WalkingParkFilter(도보 <= {self.max_walk_m:g}m{cross})"

    def run(self, df: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        self.stats = Counter()
        pid, plat, plon = (self.park_prefix + c for c in ("park_id", "lat", "lon"))
        empty = df.iloc[0:0].assign(**{c: pd.Series(dtype="float64") for c in WALK_COLUMNS})
        empty.attrs["walk_stats"] = {}
        if df.empty:
            return empty

        router = _router(self.data_dir)
        root = str(Path(self.data_dir).resolve())
        key = lambda a, p: (root, self.avoid_crossings, a, p)  # noqa: E731
        for park_id, group in df.groupby(pid, sort=False):
            park_id = str(park_id)
            apts = group.drop_duplicates("apt_id")
            todo = apts[[key(str(a), park_id) not in _ROUTES for a in apts.apt_id]]
            if todo.empty:
                continue
            first = group.iloc[0]
            dest = {park_id: [{"point_id": f"park:{park_id}", "lon": first[plon], "lat": first[plat]}]}
            origins = {str(r.apt_id): [{"point_id": f"apt:{r.apt_id}", "lon": r.lon, "lat": r.lat}]
                       for r in todo.itertuples(index=False)}
            for a, route in router.routes_to(origins, dest, avoid_crossings=self.avoid_crossings).items():
                _ROUTES[key(a, park_id)] = route

        keep, extra = [], {c: [] for c in WALK_COLUMNS}
        for idx, row in df.iterrows():
            r = _ROUTES[key(str(row.apt_id), str(row[pid]))]
            if r["status"] != "provisional_path":
                self.stats["no_path:" + str(r["reason"])] += 1
                continue
            if r["approx_total_m"] > self.max_walk_m:
                self.stats["over_distance"] += 1
                continue
            self.stats["kept"] += 1
            keep.append(idx)
            extra["straight_dist_m"].append(float(row.dist_m))
            extra["walk_dist_m"].append(round(float(r["approx_total_m"]), 1))
            extra["walk_crossings"].append(int(r["mapped_crossing_count"]))
        if not keep:
            empty.attrs["walk_stats"] = dict(self.stats)
            return empty
        out = df.loc[keep].reset_index(drop=True).assign(**extra)
        out["dist_m"] = out["walk_dist_m"]
        out.attrs["walk_stats"] = dict(self.stats)
        return out
