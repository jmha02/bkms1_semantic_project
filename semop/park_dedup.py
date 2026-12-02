"""Remove duplicate parks that come from merging several park sources.

`parks.csv` combines three sources, distinguished by their id:

* plain numbers (``1`` … ``133``): Seoul major parks with rich descriptions, and the
  parks labelled in ``park_ground_truth.csv``
* ``MP0001`` …: additional Seoul major parks
* ``NP0001`` …: the national standard park table (short, templated descriptions)

The original merge only matched exact names, so the same park often appears twice,
e.g. ``천호근린공원`` (id 18) and ``천호공원`` (MP0001) at identical coordinates.
`find_duplicate_parks` detects such pairs with three conservative rules (always
within the same district):

1. ``name``: different sources, same core name (suffixes such as 근린공원/공원 and the
   parenthesised part of a non-NP name removed), within `max_name_dist_m`.
2. ``same_point``: different sources, practically identical coordinates
   (within `same_point_m`), whatever the names (e.g. 자매근린공원 = 앙카라근린공원).
3. ``np_twin``: two NP rows with the same name and the same description text
   within `max_name_dist_m` (the same row listed twice).

Two NP rows at the same point but with different names are *not* merged: in the
national table that happens for distinct small parks that share a geocode.

The kept record is chosen by source priority (numbered > MP > NP), preferring a
record that has a ground-truth label, so labelled park ids are never dropped in
favour of unlabelled ones.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

MAX_NAME_DIST_M = 350.0
SAME_POINT_M = 5.0

_SUFFIX = re.compile(r"(도시자연공원|근린공원|어린이공원|생태공원|체육공원|역사공원|소공원|공원)$")


def park_source(park_id) -> str:
    pid = str(park_id)
    if pid.startswith("MP"):
        return "MP"
    if pid.startswith("NP"):
        return "NP"
    return "major"


_PRIORITY = {"major": 0, "MP": 1, "NP": 2}


def _core_name(name, source: str) -> str:
    n = re.sub(r"\s+", "", str(name))
    n = re.sub(r"<[^>]*>", "", n)
    if source != "NP":
        # e.g. "감로천생태공원(관악산)" -> "감로천생태공원"; NP names like "온수(잣절지구)"
        # name a distinct section, so they keep their parentheses.
        n = re.sub(r"\([^)]*\)", "", n)
    return _SUFFIX.sub("", n) or n


def _haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(a))


def find_duplicate_parks(parks: pd.DataFrame, labelled_ids=None,
                         max_name_dist_m: float = MAX_NAME_DIST_M,
                         same_point_m: float = SAME_POINT_M) -> pd.DataFrame:
    """Return one row per dropped park: drop_id, keep_id, names, distance and rule."""
    labelled = set() if labelled_ids is None else {str(i) for i in labelled_ids}
    df = parks.reset_index(drop=True)
    ids = df["park_id"].astype(str).tolist()
    src = [park_source(i) for i in ids]
    core = [_core_name(n, s) for n, s in zip(df["name"], src)]
    lat = df["lat"].to_numpy(dtype=float)
    lon = df["lon"].to_numpy(dtype=float)
    gu = df["district"].astype(str).tolist()
    desc = df["description"].astype(str).tolist() if "description" in df else [""] * len(df)
    names = df["name"].astype(str).tolist()

    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def rank(i):
        return (ids[i] not in labelled, _PRIORITY[src[i]], i)

    pairs = []
    for i in range(len(df)):
        if np.isnan(lat[i]) or np.isnan(lon[i]):
            continue
        d = _haversine_m(lat[i], lon[i], lat[i + 1:], lon[i + 1:])
        for off in np.flatnonzero(d <= max_name_dist_m):
            j = i + 1 + int(off)
            if gu[i] != gu[j]:
                continue
            both_np = src[i] == "NP" and src[j] == "NP"
            rule = None
            if both_np:
                if names[i].strip() == names[j].strip() and desc[i] == desc[j]:
                    rule = "np_twin"
            elif core[i] and core[i] == core[j]:
                rule = "name"
            elif d[off] <= same_point_m:
                rule = "same_point"
            if rule:
                pairs.append((i, j, float(d[off]), rule))
                ri, rj = find(i), find(j)
                if ri != rj:
                    a, b = sorted((ri, rj), key=rank)
                    parent[b] = a

    info = {}
    for i, j, dist, rule in pairs:
        info[frozenset((i, j))] = rule
        info.setdefault(i, rule)
        info.setdefault(j, rule)
    rows = []
    for i in range(len(df)):
        root = find(i)
        if root == i:
            continue
        rule = info.get(frozenset((i, root)), info[i])
        rows.append({
            "drop_id": ids[i], "drop_name": names[i],
            "keep_id": ids[root], "keep_name": names[root],
            "district": gu[i],
            "dist_m": round(float(_haversine_m(lat[i], lon[i], lat[root], lon[root])), 1),
            "rule": rule,
            "drop_labelled": ids[i] in labelled,
        })
    return pd.DataFrame(rows, columns=["drop_id", "drop_name", "keep_id", "keep_name", "district",
                                       "dist_m", "rule", "drop_labelled"])


def dedupe_parks(parks: pd.DataFrame, labelled_ids=None, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop duplicate park rows; returns (deduplicated parks, report of dropped rows)."""
    report = find_duplicate_parks(parks, labelled_ids=labelled_ids, **kw)
    drop = set(report["drop_id"])
    out = parks[~parks["park_id"].astype(str).isin(drop)].reset_index(drop=True)
    out.attrs.update(parks.attrs)
    out.attrs["park_dedup_dropped"] = len(drop)
    return out, report


def main(argv=None) -> None:
    """Print the duplicate report: `python -m semop.park_dedup data/seoul [--out dup.csv]`."""
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Report duplicate parks in parks.csv")
    ap.add_argument("data_dir", nargs="?", default="data/seoul")
    ap.add_argument("--out", default=None, help="Optional CSV path for the report")
    args = ap.parse_args(argv)
    parks = pd.read_csv(os.path.join(args.data_dir, "parks.csv"), dtype={"park_id": str})
    gt_path = os.path.join(args.data_dir, "park_ground_truth.csv")
    labelled = pd.read_csv(gt_path, dtype={"park_id": str})["park_id"] if os.path.exists(gt_path) else None
    out, report = dedupe_parks(parks, labelled_ids=labelled)
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(report.to_string(index=False))
    print(f"\n{len(parks)} parks -> {len(out)} after removing {len(report)} duplicates "
          f"({report['rule'].value_counts().to_dict()})")
    if args.out:
        report.to_csv(args.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
