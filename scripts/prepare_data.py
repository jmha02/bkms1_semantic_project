"""
Public dataset ingestion & standardization script for BKMS1 Assignment 3.

Converts raw Korean public datasets (CSV / CP949 / Excel / JSON / Seoul Open Data API)
into the canonical `semop` tables:
  - apartments.csv : apt_id, apt_name, district, price_manwon, area_m2, lat, lon
  - parks.csv      : park_id, name, district, lat, lon, description, facilities
  - hospitals.csv  : hosp_id, name, district, is_large, lat, lon

Examples:
    # Export built-in sample dataset as reference CSVs
    python scripts/prepare_data.py --export-sample --out-dir data/sample

    # Standardize raw downloaded files (CSV/CP949/XLSX)
    python scripts/prepare_data.py \
        --parks raw/seoul_parks.csv \
        --apartments raw/molit_apt_trades.xlsx \
        --hospitals raw/hira_hospitals.csv \
        --out-dir data/seoul

    # Fetch Seoul park info directly from Seoul Open Data Plaza API
    python scripts/prepare_data.py --seoul-api-key "$SEOUL_API_KEY" --out-dir data/seoul
"""
from __future__ import annotations

import argparse
import os
import re
from typing import Iterable

import pandas as pd
import requests

from semop.sample_data import make_sample_dataset


# ---------------------------------------------------------------------------
# Flexible file reader (handles UTF-8, CP949/EUC-KR, Excel, JSON/JSONL)
# ---------------------------------------------------------------------------
def read_any_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)

    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} with utf-8 / cp949 / euc-kr")


def _find_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    norm_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        low = cand.strip().lower()
        if low in norm_map:
            return norm_map[low]
    return None


def _extract_gu(series: pd.Series) -> pd.Series:
    def _one(val):
        if pd.isna(val):
            return ""
        m = re.search(r"([가-힣]{2,4}구)", str(val))
        return m.group(1) if m else str(val).strip()

    return series.apply(_one)


def _parse_price_manwon(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


# ---------------------------------------------------------------------------
# Standardizers per table
# ---------------------------------------------------------------------------
def standardize_parks(df: pd.DataFrame) -> pd.DataFrame:
    id_c = _find_col(df, ["park_id", "P_IDX", "공원번호", "연번", "id"])
    name_c = _find_col(df, ["name", "P_PARK", "공원명", "시설명"])
    gu_c = _find_col(df, ["district", "P_ZONE", "지역", "자치구", "시군구", "P_ADDR", "공원주소"])
    lat_c = _find_col(df, ["lat", "LATITUDE", "Y좌표(WGS84)", "위도", "Y좌표"])
    lon_c = _find_col(df, ["lon", "LONGITUDE", "X좌표(WGS84)", "경도", "X좌표"])
    desc_c = _find_col(df, ["description", "P_LIST_CONTENT", "공원개요", "설명", "소개"])
    fac_c = _find_col(df, ["facilities", "MAIN_EQUIP", "주요시설", "시설"])
    plant_c = _find_col(df, ["MAIN_PLANTS", "주요식물"])

    if not name_c or not lat_c or not lon_c:
        raise KeyError(
            f"Parks table requires name/lat/lon columns. Found: {list(df.columns)}"
        )

    out = pd.DataFrame()
    out["park_id"] = (
        df[id_c].astype(str) if id_c else [f"P{i + 1:04d}" for i in range(len(df))]
    )
    out["name"] = df[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(df[gu_c]) if gu_c else ""
    out["lat"] = pd.to_numeric(df[lat_c], errors="coerce")
    out["lon"] = pd.to_numeric(df[lon_c], errors="coerce")
    out["description"] = df[desc_c].fillna("").astype(str).str.strip() if desc_c else ""

    fac = df[fac_c].fillna("").astype(str).str.strip() if fac_c else pd.Series([""] * len(df))
    if plant_c:
        plants = df[plant_c].fillna("").astype(str).str.strip()
        fac = fac.where(plants == "", fac + " / 주요식물: " + plants).str.strip(" /")
    out["facilities"] = fac

    out = out.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    return out


def standardize_apartments(df: pd.DataFrame, coords_df: pd.DataFrame | None = None,
                           agg_by_complex: bool = True) -> pd.DataFrame:
    id_c = _find_col(df, ["apt_id", "단지코드", "id"])
    name_c = _find_col(df, ["apt_name", "단지명", "아파트", "아파트명", "name"])
    gu_c = _find_col(df, ["district", "시군구", "자치구", "법정동", "주소"])
    price_c = _find_col(df, ["price_manwon", "거래금액(만원)", "거래금액", "매매가", "price"])
    area_c = _find_col(df, ["area_m2", "전용면적(㎡)", "전용면적", "면적", "area"])
    lat_c = _find_col(df, ["lat", "위도", "Y좌표", "LATITUDE"])
    lon_c = _find_col(df, ["lon", "경도", "X좌표", "LONGITUDE"])

    if not name_c or not price_c:
        raise KeyError(f"Apartments table requires name and price columns. Found: {list(df.columns)}")

    out = pd.DataFrame()
    out["apt_name"] = df[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(df[gu_c]) if gu_c else ""
    out["price_manwon"] = _parse_price_manwon(df[price_c])
    out["area_m2"] = pd.to_numeric(df[area_c], errors="coerce") if area_c else 84.0
    out["lat"] = pd.to_numeric(df[lat_c], errors="coerce") if lat_c else pd.NA
    out["lon"] = pd.to_numeric(df[lon_c], errors="coerce") if lon_c else pd.NA
    if id_c:
        out["apt_id"] = df[id_c].astype(str)

    if coords_df is not None and (out["lat"].isna().all() or out["lon"].isna().all()):
        c_name = _find_col(coords_df, ["apt_name", "단지명", "아파트", "name"])
        c_lat = _find_col(coords_df, ["lat", "위도", "Y좌표"])
        c_lon = _find_col(coords_df, ["lon", "경도", "X좌표"])
        if c_name and c_lat and c_lon:
            c_sub = coords_df[[c_name, c_lat, c_lon]].drop_duplicates(subset=[c_name]).rename(
                columns={c_name: "apt_name", c_lat: "lat_c", c_lon: "lon_c"}
            )
            out = out.merge(c_sub, on="apt_name", how="left")
            out["lat"] = out["lat"].fillna(pd.to_numeric(out["lat_c"], errors="coerce"))
            out["lon"] = out["lon"].fillna(pd.to_numeric(out["lon_c"], errors="coerce"))
            out = out.drop(columns=["lat_c", "lon_c"])

    out = out.dropna(subset=["price_manwon", "lat", "lon"]).reset_index(drop=True)
    if agg_by_complex and "apt_id" not in out.columns:
        out = (
            out.groupby(["apt_name", "district"], as_index=False)
            .agg(
                price_manwon=("price_manwon", "median"),
                area_m2=("area_m2", "median"),
                lat=("lat", "first"),
                lon=("lon", "first"),
            )
        )
        out["price_manwon"] = out["price_manwon"].round().astype(int)
        out["area_m2"] = out["area_m2"].round(1)

    if "apt_id" not in out.columns:
        out.insert(0, "apt_id", [f"A{i + 1:05d}" for i in range(len(out))])
    return out[["apt_id", "apt_name", "district", "price_manwon", "area_m2", "lat", "lon"]]


def standardize_hospitals(df: pd.DataFrame) -> pd.DataFrame:
    id_c = _find_col(df, ["hosp_id", "암호화요양기호", "기관ID", "id"])
    name_c = _find_col(df, ["name", "요양기관명", "병원명", "기관명"])
    gu_c = _find_col(df, ["district", "시군구코드명", "자치구", "주소"])
    type_c = _find_col(df, ["is_large", "종별코드명", "병원분류명", "종별"])
    lat_c = _find_col(df, ["lat", "좌표(Y)", "위도", "Y좌표", "WGS84위도"])
    lon_c = _find_col(df, ["lon", "좌표(X)", "경도", "X좌표", "WGS84경도"])

    if not name_c or not lat_c or not lon_c:
        raise KeyError(f"Hospitals table requires name/lat/lon columns. Found: {list(df.columns)}")

    out = pd.DataFrame()
    out["hosp_id"] = df[id_c].astype(str) if id_c else [f"H{i + 1:04d}" for i in range(len(df))]
    out["name"] = df[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(df[gu_c]) if gu_c else ""

    if type_c == "is_large":
        out["is_large"] = df[type_c].astype(bool)
    elif type_c:
        out["is_large"] = df[type_c].fillna("").astype(str).apply(
            lambda s: any(k in s for k in ("상급종합", "종합병원", "대학병원"))
        )
    else:
        out["is_large"] = True

    out["lat"] = pd.to_numeric(df[lat_c], errors="coerce")
    out["lon"] = pd.to_numeric(df[lon_c], errors="coerce")
    out = out.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    return out[["hosp_id", "name", "district", "is_large", "lat", "lon"]]


def fetch_seoul_parks_api(api_key: str, max_rows: int = 1000) -> pd.DataFrame:
    """Fetch Seoul park data from Seoul Open Data Plaza (`SearchParkInfoService`)."""
    rows = []
    step = 200
    for start in range(1, max_rows + 1, step):
        end = min(start + step - 1, max_rows)
        url = f"http://openAPI.seoul.go.kr:8088/{api_key}/json/SearchParkInfoService/{start}/{end}/"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        payload = r.json().get("SearchParkInfoService")
        if not payload or "row" not in payload:
            break
        batch = payload["row"]
        rows.extend(batch)
        if len(batch) < step:
            break
    if not rows:
        raise RuntimeError("No park rows returned from Seoul Open Data Plaza API.")
    return standardize_parks(pd.DataFrame(rows))


def print_quality_report(name: str, df: pd.DataFrame) -> None:
    print(f"\n[{name}] rows={len(df)} cols={list(df.columns)}")
    if "district" in df.columns and len(df):
        top_gu = df["district"].value_counts().head(5).to_dict()
        print(f"  top districts: {top_gu}")
    if "description" in df.columns and len(df):
        lengths = df["description"].fillna("").astype(str).str.len()
        print(f"  description len: mean={lengths.mean():.1f}, median={lengths.median():.1f}, max={lengths.max()}")


def main():
    ap = argparse.ArgumentParser(description="Prepare standardized datasets for semop.")
    ap.add_argument("--out-dir", default="data/prepared", help="Output directory for standardized CSVs")
    ap.add_argument("--export-sample", action="store_true", help="Export built-in sample dataset")
    ap.add_argument("--parks", default=None, help="Raw parks file (CSV/XLSX/JSON)")
    ap.add_argument("--seoul-api-key", default=None, help="Seoul Open Data Plaza API key for parks")
    ap.add_argument("--apartments", default=None, help="Raw apartments file (CSV/XLSX/JSON)")
    ap.add_argument("--apartment-coords", default=None, help="Optional apartment coordinates CSV/XLSX")
    ap.add_argument("--hospitals", default=None, help="Raw hospitals file (CSV/XLSX/JSON)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.export_sample:
        ds = make_sample_dataset()
        for fname, frame in (
            ("apartments.csv", ds.apartments),
            ("parks.csv", ds.parks),
            ("hospitals.csv", ds.hospitals),
            ("park_ground_truth.csv", ds.park_ground_truth),
        ):
            out_path = os.path.join(args.out_dir, fname)
            frame.to_csv(out_path, index=False, encoding="utf-8-sig")
            print_quality_report(fname, frame)
        print(f"\nSaved sample dataset to {args.out_dir}")
        return

    if args.seoul_api_key:
        parks = fetch_seoul_parks_api(args.seoul_api_key)
        parks.to_csv(os.path.join(args.out_dir, "parks.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("parks.csv", parks)
    elif args.parks:
        parks = standardize_parks(read_any_table(args.parks))
        parks.to_csv(os.path.join(args.out_dir, "parks.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("parks.csv", parks)

    if args.apartments:
        coords = read_any_table(args.apartment_coords) if args.apartment_coords else None
        apts = standardize_apartments(read_any_table(args.apartments), coords_df=coords)
        apts.to_csv(os.path.join(args.out_dir, "apartments.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("apartments.csv", apts)

    if args.hospitals:
        hosps = standardize_hospitals(read_any_table(args.hospitals))
        hosps.to_csv(os.path.join(args.out_dir, "hospitals.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("hospitals.csv", hosps)


if __name__ == "__main__":
    main()
