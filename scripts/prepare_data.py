"""
Public dataset ingestion & standardization script for BKMS1 Assignment 3.

Supports:
  1) Direct one-shot fetching from official Seoul Open Data Plaza APIs (`--fetch-seoul-all`):
       - SearchParkInfoService : 서울시 주요 공원현황 (133 parks, rich Korean descriptions + WGS84)
       - OpenAptInfo           : 서울시 공동주택 아파트 정보 (2,900 complexes + WGS84)
       - tbLnOpendataRtmsV     : 서울시 부동산 실거래가 정보 (2026 trades, joined with OpenAptInfo)
       - LOCALDATA_010101      : 서울시 병원 인허가 정보 (931 hospitals, EPSG:5174 -> WGS84)
  2) Merging optional National Urban Park Standard CSV (`--national-parks`, data.go.kr)
     to scale Seoul parks from 133 -> 1,500+ records.
  3) Local CSV / CP949 / Excel / JSON files (`--parks`, `--apartments`, `--hospitals`).

Examples:
    # Fetch all 4 real Seoul datasets in one command (requires free Seoul Open Data API key)
    export SEOUL_API_KEY="your-key"
    python scripts/prepare_data.py --fetch-seoul-all --out-dir data/seoul

    # Same + merge National Urban Park Standard CSV (data.go.kr)
    python scripts/prepare_data.py --fetch-seoul-all \
        --national-parks raw/전국도시공원정보표준데이터.csv --out-dir data/seoul

    # Standardize locally downloaded CSV/XLSX files
    python scripts/prepare_data.py \
        --parks raw/seoul_parks.csv \
        --apartments raw/seoul_rtms.csv --apartment-coords raw/seoul_apt_info.csv \
        --hospitals raw/seoul_hospitals.csv --out-dir data/seoul
"""
from __future__ import annotations

import argparse
import os
import sys
import re
from typing import Iterable

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semop.sample_data import make_sample_dataset


# ---------------------------------------------------------------------------
# Flexible file reader & helpers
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
            return pd.read_csv(path, encoding=enc, low_memory=False)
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


_SEOUL_GU_RE = re.compile(
    r"(강남구|강동구|강북구|강서구|관악구|광진구|구로구|금천구|노원구|도봉구|동대문구|"
    r"동작구|마포구|서대문구|서초구|성동구|성북구|송파구|양천구|영등포구|용산구|은평구|"
    r"종로구|중랑구|중구)"
)


def _extract_gu(series: pd.Series) -> pd.Series:
    def _one(val):
        if pd.isna(val):
            return ""
        s = str(val).strip()
        m = _SEOUL_GU_RE.search(s) or re.search(r"(?:^|\s)([가-힣]{1,4}구)(?=\s|$)", s)
        return m.group(1) if m else s

    return series.apply(_one)


def _norm_apt_name(s: str) -> str:
    s = re.sub(r"\([^)]*\)", "", str(s))
    s = re.sub(r"아파트$", "", s.strip())
    return re.sub(r"\s+", "", s).lower()


def _parse_price_manwon(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _convert_projected_xy_to_wgs84(x_series: pd.Series, y_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Convert Korean projected TM coordinates (LOCALDATA EPSG:5174) to WGS84 (lat, lon).
    If values already look like WGS84 degrees (lon ~127, lat ~37), return them unchanged.
    """
    x = pd.to_numeric(x_series.astype(str).str.strip(), errors="coerce")
    y = pd.to_numeric(y_series.astype(str).str.strip(), errors="coerce")
    valid = x.dropna()
    if len(valid) == 0:
        return y, x
    if valid.between(124, 132).mean() > 0.8:
        return y, x

    try:
        from pyproj import Transformer
    except ImportError as e:
        raise ImportError(
            "pyproj is required to convert LOCALDATA TM coordinates (EPSG:5174) to WGS84. "
            "Install it with `pip install pyproj`."
        ) from e

    # Seoul LOCALDATA_010101 uses Korean Bessel Mid-Belt TM (EPSG:5174 / EPSG:2097)
    transformer = Transformer.from_crs("EPSG:5174", "EPSG:4326", always_xy=True)
    lons = pd.Series(index=x.index, dtype="float64")
    lats = pd.Series(index=y.index, dtype="float64")
    mask = x.notna() & y.notna()
    if mask.any():
        lon_arr, lat_arr = transformer.transform(x[mask].to_numpy(), y[mask].to_numpy())
        lons.loc[mask] = lon_arr
        lats.loc[mask] = lat_arr
    return lats, lons


# ---------------------------------------------------------------------------
# Seoul Open Data Plaza paginated fetcher
# ---------------------------------------------------------------------------
def fetch_seoul_api(api_key: str, service: str, max_rows: int = 5000,
                    page_size: int = 1000, extra_path: str = "") -> pd.DataFrame:
    """Fetch paginated JSON rows from `http://openapi.seoul.go.kr:8088/{key}/json/{service}/...`."""
    rows: list[dict] = []
    suffix = f"/{extra_path.strip('/')}" if extra_path else ""
    for start in range(1, max_rows + 1, page_size):
        end = min(start + page_size - 1, max_rows)
        url = f"http://openapi.seoul.go.kr:8088/{api_key}/json/{service}/{start}/{end}{suffix}/"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        j = r.json()
        payload = j.get(service)
        if not payload:
            res = j.get("RESULT", {})
            code = res.get("CODE", "")
            if code == "INFO-200":  # no more rows
                break
            raise RuntimeError(f"Seoul API error for {service}: {res or j}")
        batch = payload.get("row", [])
        if not batch:
            break
        rows.extend(batch)
        total = int(payload.get("list_total_count", len(rows)))
        if len(rows) >= total or len(batch) < page_size:
            break
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Standardizers per table
# ---------------------------------------------------------------------------
def _coalesce_cols(df: pd.DataFrame, candidates: Iterable[str]) -> pd.Series | None:
    """Return the first non-empty string value across matching candidate columns."""
    found = []
    for cand in candidates:
        col = _find_col(df, [cand])
        if col and col not in found:
            found.append(col)
    if not found:
        return None
    out = pd.Series([""] * len(df), index=df.index, dtype=object)
    for col in found:
        vals = df[col].fillna("").astype(str).str.strip()
        out = out.where(out != "", vals)
    return out


def standardize_parks(df: pd.DataFrame, seoul_only: bool = True) -> pd.DataFrame:
    id_c = _find_col(df, ["park_id", "SN", "P_IDX", "관리번호", "공원번호", "연번", "id"])
    name_c = _find_col(df, ["name", "PARK_NM", "P_PARK", "공원명", "시설명"])
    gu_candidates = [
        "district", "RGN", "P_ZONE", "지역", "자치구", "시군구",
        "소재지도로명주소", "소재지지번주소", "PARK_ADDR", "P_ADDR", "공원주소", "관리기관명",
    ]
    lat_c = _find_col(df, ["lat", "YCRD", "LATITUDE", "Y좌표(WGS84)", "위도", "Y좌표"])
    lon_c = _find_col(df, ["lon", "XCRD", "LONGITUDE", "X좌표(WGS84)", "경도", "X좌표"])
    desc_c = _find_col(df, ["description", "PARK_OTLN", "P_LIST_CONTENT", "공원개요", "설명", "소개"])
    fac_c = _find_col(df, ["facilities", "MAIN_FCLT", "MAIN_EQUIP", "주요시설", "시설"])
    plant_c = _find_col(df, ["MAIN_PLNT", "MAIN_PLANTS", "주요식물"])
    ref_c = _find_col(df, ["UTZTN_REF", "이용시참고사항", "VST_ROAD", "오시는길"])
    type_c = _find_col(df, ["공원구분", "park_type"])
    area_c = _find_col(df, ["공원면적", "AREA"])

    # National Urban Park Standard CSV facility columns
    std_fac_cols = [c for c in ("공원보유시설(운동시설)", "공원보유시설(유희시설)",
                                "공원보유시설(편익시설)", "공원보유시설(교양시설)",
                                "공원보유시설(기타시설)") if c in df.columns]

    if not name_c or not lat_c or not lon_c:
        raise KeyError(f"Parks table requires name/lat/lon columns. Found: {list(df.columns)}")

    work = df.copy()
    addr_s = _coalesce_cols(work, gu_candidates)
    if seoul_only and addr_s is not None:
        # Keep rows whose address/region is in Seoul (either starts with 서울 or is a Seoul gu)
        seoul_gus = (
            "강남구|강동구|강북구|강서구|관악구|광진구|구로구|금천구|노원구|도봉구|동대문구|"
            "동작구|마포구|서대문구|서초구|성동구|성북구|송파구|양천구|영등포구|용산구|은평구|"
            "종로구|중구|중랑구"
        )
        is_seoul = addr_s.str.contains("서울", na=False) | addr_s.str.fullmatch(seoul_gus, na=False)
        if is_seoul.any():
            work = work[is_seoul].reset_index(drop=True)
            addr_s = addr_s[is_seoul].reset_index(drop=True)

    out = pd.DataFrame()
    out["park_id"] = (
        work[id_c].astype(str) if id_c else [f"P{i + 1:04d}" for i in range(len(work))]
    )
    out["name"] = work[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(addr_s) if addr_s is not None else ""
    out["lat"] = pd.to_numeric(work[lat_c], errors="coerce")
    out["lon"] = pd.to_numeric(work[lon_c], errors="coerce")

    # Build rich description
    if desc_c:
        desc = work[desc_c].fillna("").astype(str).str.strip()
    else:
        # Synthesize informative description from National Urban Park Standard attributes
        parts = []
        if type_c:
            parts.append("공원구분: " + work[type_c].fillna("").astype(str).str.strip())
        if area_c:
            parts.append("면적: " + work[area_c].fillna("").astype(str).str.strip() + "㎡")
        desc = parts[0] if parts else pd.Series([""] * len(work))
        for p in parts[1:]:
            desc = desc + ", " + p

    if ref_c:
        ref = work[ref_c].fillna("").astype(str).str.strip()
        desc = desc.where(ref == "", desc + " / 참고: " + ref).str.strip(" /")
    out["description"] = desc

    # Build rich facilities text
    if fac_c:
        fac = work[fac_c].fillna("").astype(str).str.strip()
    elif std_fac_cols:
        fac_parts = []
        for col in std_fac_cols:
            label = col.split("(")[-1].rstrip(")")
            val = work[col].fillna("").astype(str).str.strip()
            fac_parts.append(val.where(val == "", f"{label}: " + val))
        fac = pd.Series([
            " / ".join(v for v in row if v) for row in zip(*fac_parts)
        ])
    else:
        fac = pd.Series([""] * len(work))

    if plant_c:
        plants = work[plant_c].fillna("").astype(str).str.strip()
        fac = fac.where(plants == "", fac + " / 주요식물: " + plants).str.strip(" /")
    out["facilities"] = fac

    out = out.dropna(subset=["lat", "lon"])
    out = out[out["lat"].between(37.35, 37.75) & out["lon"].between(126.70, 127.25)]
    return out.reset_index(drop=True)


def merge_parks(primary: pd.DataFrame, secondary: pd.DataFrame, id_prefix: str = "NP") -> pd.DataFrame:
    """Combine SearchParkInfoService (rich descriptions) with additional park rows."""
    p = primary.copy()
    s = secondary.copy()
    seen = set(zip(p["district"], p["name"].str.replace(r"\s+", "", regex=True)))
    keep_mask = [
        (gu, re.sub(r"\s+", "", str(nm))) not in seen
        for gu, nm in zip(s["district"], s["name"])
    ]
    s_extra = s[keep_mask].copy().reset_index(drop=True)
    existing_ids = set(p["park_id"].astype(str))
    new_ids = []
    seq = 1
    for _ in range(len(s_extra)):
        while f"{id_prefix}{seq:04d}" in existing_ids:
            seq += 1
        cid = f"{id_prefix}{seq:04d}"
        new_ids.append(cid)
        existing_ids.add(cid)
        seq += 1
    s_extra["park_id"] = new_ids
    return pd.concat([p, s_extra], ignore_index=True)


def standardize_apartments(df: pd.DataFrame, coords_df: pd.DataFrame | None = None,
                           agg_by_complex: bool = True) -> pd.DataFrame:
    work = df.copy()
    usg_c = _find_col(work, ["BLDG_USG", "건물용도", "주택유형"])
    if usg_c:
        work = work[work[usg_c].fillna("").astype(str).str.contains("아파트", na=False)].reset_index(drop=True)

    id_c = _find_col(work, ["apt_id", "APT_CD", "단지코드", "id"])
    name_c = _find_col(work, ["apt_name", "BLDG_NM", "APT_NM", "단지명", "아파트", "아파트명", "name"])
    gu_c = _find_col(work, ["district", "CGG_NM", "SGG_ADDR", "시군구", "자치구", "법정동", "주소"])
    price_c = _find_col(work, ["price_manwon", "THING_AMT", "거래금액(만원)", "거래금액", "매매가", "price"])
    area_c = _find_col(work, ["area_m2", "ARCH_AREA", "전용면적(㎡)", "전용면적", "면적", "area"])
    lat_c = _find_col(work, ["lat", "YCRD", "위도", "Y좌표", "LATITUDE"])
    lon_c = _find_col(work, ["lon", "XCRD", "경도", "X좌표", "LONGITUDE"])

    if not name_c or not price_c:
        raise KeyError(f"Apartments table requires name and price columns. Found: {list(work.columns)}")

    out = pd.DataFrame()
    out["apt_name"] = work[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(work[gu_c]) if gu_c else ""
    out["price_manwon"] = _parse_price_manwon(work[price_c])
    out["area_m2"] = pd.to_numeric(work[area_c], errors="coerce") if area_c else 84.0
    out["lat"] = pd.to_numeric(work[lat_c], errors="coerce") if lat_c else float("nan")
    out["lon"] = pd.to_numeric(work[lon_c], errors="coerce") if lon_c else float("nan")
    if id_c:
        out["apt_id"] = work[id_c].astype(str)

    if coords_df is not None and (out["lat"].isna().all() or out["lon"].isna().all()):
        c_name = _find_col(coords_df, ["apt_name", "APT_NM", "단지명", "아파트", "name"])
        c_gu = _find_col(coords_df, ["district", "SGG_ADDR", "자치구", "시군구"])
        c_lat = _find_col(coords_df, ["lat", "YCRD", "위도", "Y좌표"])
        c_lon = _find_col(coords_df, ["lon", "XCRD", "경도", "X좌표"])
        if c_name and c_lat and c_lon:
            cdf = pd.DataFrame({
                "_norm_name": coords_df[c_name].fillna("").map(_norm_apt_name),
                "_gu": _extract_gu(coords_df[c_gu]) if c_gu else "",
                "lat_c": pd.to_numeric(coords_df[c_lat], errors="coerce"),
                "lon_c": pd.to_numeric(coords_df[c_lon], errors="coerce"),
            }).dropna(subset=["lat_c", "lon_c"])
            out["_norm_name"] = out["apt_name"].map(_norm_apt_name)
            if c_gu:
                cdf_gu = cdf.drop_duplicates(subset=["_gu", "_norm_name"])
                out = out.merge(
                    cdf_gu, left_on=["district", "_norm_name"], right_on=["_gu", "_norm_name"], how="left"
                )
                out["lat"] = out["lat"].fillna(out["lat_c"])
                out["lon"] = out["lon"].fillna(out["lon_c"])
                out = out.drop(columns=["_gu", "lat_c", "lon_c"])
            else:
                cdf_nm = cdf.drop_duplicates(subset=["_norm_name"])[["_norm_name", "lat_c", "lon_c"]]
                out = out.merge(cdf_nm, on="_norm_name", how="left")
                out["lat"] = out["lat"].fillna(out["lat_c"])
                out["lon"] = out["lon"].fillna(out["lon_c"])
                out = out.drop(columns=["lat_c", "lon_c"])
            out = out.drop(columns=["_norm_name"])

    out = out.dropna(subset=["price_manwon", "lat", "lon"])
    out = out[out["lat"].between(37.35, 37.75) & out["lon"].between(126.70, 127.25)].reset_index(drop=True)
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
    work = df.copy()
    status_c = _find_col(work, ["TRDSTATENM", "영업상태명"])
    if status_c:
        work = work[work[status_c].fillna("").astype(str).str.contains("영업", na=False)].reset_index(drop=True)

    id_c = _find_col(work, ["hosp_id", "MGTNO", "암호화요양기호", "기관ID", "id"])
    name_c = _find_col(work, ["name", "BPLCNM", "요양기관명", "병원명", "기관명"])
    gu_c = _find_col(work, ["district", "RDNWHLADDR", "SITEWHLADDR", "시군구코드명", "자치구", "주소"])
    type_c = _find_col(work, ["is_large", "UPTAENM", "종별코드명", "병원분류명", "종별"])
    lat_c = _find_col(work, ["lat", "좌표(Y)", "위도", "Y좌표", "WGS84위도", "Y"])
    lon_c = _find_col(work, ["lon", "좌표(X)", "경도", "X좌표", "WGS84경도", "X"])

    if not name_c or not lat_c or not lon_c:
        raise KeyError(f"Hospitals table requires name/lat/lon columns. Found: {list(work.columns)}")

    lats, lons = _convert_projected_xy_to_wgs84(work[lon_c], work[lat_c])

    out = pd.DataFrame()
    out["hosp_id"] = work[id_c].astype(str) if id_c else [f"H{i + 1:04d}" for i in range(len(work))]
    out["name"] = work[name_c].fillna("").astype(str).str.strip()
    out["district"] = _extract_gu(work[gu_c]) if gu_c else ""

    if type_c == "is_large":
        out["is_large"] = work[type_c].astype(bool)
    elif type_c:
        out["is_large"] = work[type_c].fillna("").astype(str).apply(
            lambda s: any(k in s for k in ("상급종합", "종합병원", "대학병원"))
        )
    else:
        out["is_large"] = True

    out["lat"] = lats
    out["lon"] = lons
    out = out.dropna(subset=["lat", "lon"])
    out = out[out["lat"].between(37.35, 37.75) & out["lon"].between(126.70, 127.25)].reset_index(drop=True)
    return out[["hosp_id", "name", "district", "is_large", "lat", "lon"]]


def fetch_seoul_parks_api(api_key: str, max_rows: int = 1000) -> pd.DataFrame:
    return standardize_parks(fetch_seoul_api(api_key, "SearchParkInfoService", max_rows=max_rows))


def print_quality_report(name: str, df: pd.DataFrame) -> None:
    print(f"\n[{name}] rows={len(df)} cols={list(df.columns)}")
    if "district" in df.columns and len(df):
        top_gu = df["district"].value_counts().head(5).to_dict()
        print(f"  top districts: {top_gu}")
    if "is_large" in df.columns and len(df):
        print(f"  is_large=True: {int(df['is_large'].sum())} / {len(df)}")
    if "description" in df.columns and len(df):
        lengths = df["description"].fillna("").astype(str).str.len()
        print(f"  description len: mean={lengths.mean():.1f}, median={lengths.median():.1f}, max={lengths.max()}")


def main():
    ap = argparse.ArgumentParser(description="Prepare standardized datasets for semop.")
    ap.add_argument("--out-dir", default="data/prepared", help="Output directory for standardized CSVs")
    ap.add_argument("--export-sample", action="store_true", help="Export built-in sample dataset")
    ap.add_argument("--fetch-seoul-all", action="store_true",
                    help="Fetch parks, apartments (trades+coords), and hospitals from Seoul Open Data API")
    ap.add_argument("--seoul-api-key", default=os.environ.get("SEOUL_API_KEY"),
                    help="Seoul Open Data Plaza API key (or set SEOUL_API_KEY env var)")
    ap.add_argument("--rtms-max-rows", type=int, default=30000,
                    help="Max transaction rows to fetch from tbLnOpendataRtmsV")
    ap.add_argument("--parks", default=None, help="Raw parks file (CSV/XLSX/JSON)")
    ap.add_argument("--national-parks", default=None,
                    help="Optional National Urban Park Standard CSV (data.go.kr) to merge with Seoul parks")
    ap.add_argument("--national-with-facilities-only", action="store_true",
                    help="When merging --national-parks, keep only rows with non-empty facilities text")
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

    def _load_national_parks(path: str) -> pd.DataFrame:
        nat = standardize_parks(read_any_table(path), seoul_only=True)
        if args.national_with_facilities_only:
            nat = nat[nat["facilities"].fillna("").str.strip() != ""].reset_index(drop=True)
        return nat

    if args.fetch_seoul_all:
        if not args.seoul_api_key:
            raise SystemExit("ERROR: --fetch-seoul-all requires --seoul-api-key or SEOUL_API_KEY env var.")
        print("Fetching SearchParkInfoService...")
        parks = fetch_seoul_parks_api(args.seoul_api_key)
        if args.national_parks:
            parks = merge_parks(parks, _load_national_parks(args.national_parks))
        parks.to_csv(os.path.join(args.out_dir, "parks.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("parks.csv", parks)

        print("Fetching OpenAptInfo + tbLnOpendataRtmsV...")
        apt_coords = fetch_seoul_api(args.seoul_api_key, "OpenAptInfo", max_rows=5000)
        rtms = fetch_seoul_api(args.seoul_api_key, "tbLnOpendataRtmsV", max_rows=args.rtms_max_rows)
        apts = standardize_apartments(rtms, coords_df=apt_coords)
        apts.to_csv(os.path.join(args.out_dir, "apartments.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("apartments.csv", apts)

        print("Fetching LOCALDATA_010101...")
        hosps_raw = fetch_seoul_api(args.seoul_api_key, "LOCALDATA_010101", max_rows=2000)
        hosps = standardize_hospitals(hosps_raw)
        hosps.to_csv(os.path.join(args.out_dir, "hospitals.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("hospitals.csv", hosps)
        return

    if args.seoul_api_key and not args.parks:
        parks = fetch_seoul_parks_api(args.seoul_api_key)
        if args.national_parks:
            parks = merge_parks(parks, _load_national_parks(args.national_parks))
        parks.to_csv(os.path.join(args.out_dir, "parks.csv"), index=False, encoding="utf-8-sig")
        print_quality_report("parks.csv", parks)
    elif args.parks:
        parks = standardize_parks(read_any_table(args.parks))
        if args.national_parks:
            parks = merge_parks(parks, _load_national_parks(args.national_parks))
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
