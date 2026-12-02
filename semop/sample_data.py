"""
Data loading utilities and a realistic Seoul Gwanak-gu sample dataset with
ground-truth annotations for end-to-end testing and baseline benchmarking.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import pandas as pd


SEOUL_DISTRICTS: tuple[str, ...] = (
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구",
    "노원구", "도봉구", "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구",
    "성북구", "송파구", "양천구", "영등포구", "용산구", "은평구", "종로구", "중구", "중랑구",
)

class BenchmarkDataset(NamedTuple):
    apartments: pd.DataFrame
    parks: pd.DataFrame
    hospitals: pd.DataFrame
    park_ground_truth: pd.DataFrame
    relevant_apt_ids: set[str]


def load_tables(data_dir: str, dedupe_parks: bool = True) -> dict[str, pd.DataFrame]:
    """Load `apartments.csv`, `parks.csv`, `hospitals.csv` from `data_dir`.

    With `dedupe_parks` (default) duplicate parks from the merged park sources are
    dropped (see `semop.park_dedup`); the dropped rows (as dicts) are in
    `tables["parks"].attrs["park_dedup_report"]`. Park-level evaluation against
    `park_ground_truth.csv` should pass `dedupe_parks=False` to keep every labelled id.
    """
    tables = {}
    for name in ("apartments", "parks", "hospitals"):
        path = os.path.join(data_dir, f"{name}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected dataset file not found: {path}")
        tables[name] = pd.read_csv(path, dtype={"park_id": str} if name == "parks" else None)
    if dedupe_parks:
        from .park_dedup import dedupe_parks as _dedupe

        gt_path = os.path.join(data_dir, "park_ground_truth.csv")
        labelled = (pd.read_csv(gt_path, dtype={"park_id": str})["park_id"]
                    if os.path.exists(gt_path) else None)
        parks, report = _dedupe(tables["parks"], labelled_ids=labelled)
        parks.attrs["park_dedup_report"] = report.to_dict("records")
        tables["parks"] = parks
    tables["apartments"].attrs["semop_data_dir"] = os.path.abspath(data_dir)
    return tables


def make_sample_dataset() -> BenchmarkDataset:
    """
    Build a realistic mini-dataset modeled after the BKMS1 project proposal:
    - Apartments across Gwanak-gu (<=10억 and >10억) and other districts (Gangnam, Mapo, Nowon)
    - Parks across Seoul, including tricky negation/trap descriptions where simple
      keyword matching (Baseline 1) produces false positives, while LLM reasoning succeeds
    - Large and small hospitals across Seoul
    """
    apartments = pd.DataFrame([
        # Gwanak-gu, <= 10억, near Dorimcheon/Boramae good parks
        {"apt_id": "A01", "apt_name": "신림도림힐스", "district": "관악구", "price_manwon": 82000, "area_m2": 84.9, "lat": 37.4848, "lon": 126.9292},
        {"apt_id": "A02", "apt_name": "보라매파크뷰", "district": "관악구", "price_manwon": 95000, "area_m2": 84.5, "lat": 37.4926, "lon": 126.9218},
        {"apt_id": "A03", "apt_name": "봉천평온단지", "district": "관악구", "price_manwon": 78000, "area_m2": 59.8, "lat": 37.4792, "lon": 126.9522},
        # Gwanak-gu, <= 10억, ONLY near trap/unsuitable parks (steep stairs / closed trail)
        {"apt_id": "A04", "apt_name": "관악급경사빌리지", "district": "관악구", "price_manwon": 74000, "area_m2": 84.0, "lat": 37.4685, "lon": 126.9460},
        {"apt_id": "A05", "apt_name": "신림공사인근아파트", "district": "관악구", "price_manwon": 71000, "area_m2": 59.9, "lat": 37.4742, "lon": 126.9150},
        # Gwanak-gu, > 10억 (filtered out by SQLFilter)
        {"apt_id": "A06", "apt_name": "관악프리미엄타워", "district": "관악구", "price_manwon": 135000, "area_m2": 114.2, "lat": 37.4850, "lon": 126.9295},
        # Other districts (filtered out by SQLFilter)
        {"apt_id": "A07", "apt_name": "강남리버사이드", "district": "강남구", "price_manwon": 98000, "area_m2": 59.5, "lat": 37.5172, "lon": 127.0473},
        {"apt_id": "A08", "apt_name": "마포월드컵단지", "district": "마포구", "price_manwon": 92000, "area_m2": 84.1, "lat": 37.5640, "lon": 126.8980},
        {"apt_id": "A09", "apt_name": "노원중랑천아파트", "district": "노원구", "price_manwon": 68000, "area_m2": 84.0, "lat": 37.6542, "lon": 127.0568},
        {"apt_id": "A10", "apt_name": "서초양재힐스", "district": "서초구", "price_manwon": 99000, "area_m2": 59.9, "lat": 37.4705, "lon": 127.0365},
    ])

    parks_rows = [
        # --- Gwanak-gu parks ---
        {
            "park_id": "P01", "name": "도림천 수변산책공원", "district": "관악구",
            "lat": 37.4846, "lon": 126.9296,
            "description": "도림천을 따라 평탄한 수변 산책로와 무장애 데크길이 조성되어 있어 고령자와 유모차도 안전하게 산책할 수 있다.",
            "facilities": "수변 산책로, 그늘막 벤치, 정자 쉼터, 화장실, 조명시설",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P02", "name": "보라매 평지쉼터공원", "district": "관악구",
            "lat": 37.4923, "lon": 126.9222,
            "description": "넓은 연못과 평지 순환 산책로가 잘 정비되어 있으며, 곳곳에 벤치와 휴게 정자가 많아 어르신 산책에 매우 적합하다.",
            "facilities": "연못, 평지 보행로, 벤치 20개, 정자, 운동기구",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P03", "name": "낙성대 완만둘레공원", "district": "관악구",
            "lat": 37.4795, "lon": 126.9526,
            "description": "완만한 경사의 무장애 흙길 산책로와 쉼터가 이어져 있어 고령자도 무리 없이 걸을 수 있으나 하천이나 연못 같은 수변 시설은 없다.",
            "facilities": "무장애 산책로, 목재 벤치, 팔각정 쉼터",
            "gt_water": False, "gt_trail": True, "gt_rest": True, "gt_slope": "완만", "gt_senior": True, "gt_suitable": True,
        },
        # --- Gwanak-gu TRAP parks (keywords present, but NEGATED / unsuitable!) ---
        {
            "park_id": "P04", "name": "관악산 급경사 전망공원", "district": "관악구",
            "lat": 37.4688, "lon": 126.9463,
            "description": "산책로와 계단이 이어지지만 전체 구간이 가파른 급경사 암반 계단으로 이루어져 고령자나 보행 약자의 산책에는 적합하지 않다. 수변 시설도 없다.",
            "facilities": "등산로 계단, 전망대(쉼터 없음)",
            "gt_water": False, "gt_trail": True, "gt_rest": False, "gt_slope": "급경사", "gt_senior": False, "gt_suitable": False,
        },
        {
            "park_id": "P05", "name": "신림 하천변 정비예정지", "district": "관악구",
            "lat": 37.4744, "lon": 126.9154,
            "description": "인근에 하천이 흐르나 수변 산책로와 쉼터 조성 공사로 인해 전면 출입이 통제되어 현재 보행 및 산책 이용이 불가능하다.",
            "facilities": "공사 가림막(산책로 폐쇄, 벤치 미설치)",
            "gt_water": False, "gt_trail": False, "gt_rest": False, "gt_slope": "정보없음", "gt_senior": False, "gt_suitable": False,
        },
        # --- Non-Gwanak parks (to demonstrate Filter Pushdown savings in Baseline 2 vs Optimized!) ---
        {
            "park_id": "P06", "name": "양재천 수변공원", "district": "서초구",
            "lat": 37.4708, "lon": 127.0369,
            "description": "양재천을 따라 평탄한 수변 산책로와 쉼터 벤치가 길게 이어져 고령자 산책에 좋다.",
            "facilities": "수변 산책로, 벤치, 화장실",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P07", "name": "월드컵 평화의공원", "district": "마포구",
            "lat": 37.5635, "lon": 126.8985,
            "description": "난지연못 수변 데크길과 평지 보행로, 충분한 벤치가 마련되어 모든 연령이 걷기 좋다.",
            "facilities": "연못, 데크 산책로, 쉼터, 화장실",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P08", "name": "중랑천 수변트랙", "district": "노원구",
            "lat": 37.6545, "lon": 127.0570,
            "description": "중랑천 변 평탄한 보행로와 쉼터 정자가 조성되어 있으나 자전거 통행이 매우 많아 주의가 필요하다.",
            "facilities": "하천 산책로, 정자, 벤치",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P09", "name": "선정릉 인근 소공원", "district": "강남구",
            "lat": 37.5175, "lon": 127.0470,
            "description": "도심 소규모 녹지로 벤치 몇 개만 있으며 산책로와 수변 공간은 별도로 없다.",
            "facilities": "벤치 3개",
            "gt_water": False, "gt_trail": False, "gt_rest": True, "gt_slope": "평지", "gt_senior": False, "gt_suitable": False,
        },
        {
            "park_id": "P10", "name": "북한산 자락 급경사쉼터", "district": "강북구",
            "lat": 37.6390, "lon": 127.0150,
            "description": "가파른 산길 초입에 위치해 경사가 급하고 계단이 많아 고령자 보행에 부적합하다.",
            "facilities": "목재 계단, 안내판",
            "gt_water": False, "gt_trail": True, "gt_rest": False, "gt_slope": "급경사", "gt_senior": False, "gt_suitable": False,
        },
        {
            "park_id": "P11", "name": "석촌호수 수변산책로", "district": "송파구",
            "lat": 37.5085, "lon": 127.1005,
            "description": "호수를 둘러싼 평탄한 보행로와 벤치 쉼터가 잘 정비되어 쾌적한 산책이 가능하다.",
            "facilities": "호수 산책로, 벤치, 정자, 조명",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
        {
            "park_id": "P12", "name": "여의도 한강수변공원", "district": "영등포구",
            "lat": 37.5284, "lon": 126.9328,
            "description": "한강 수변을 따라 넓은 평지 산책로와 휴게 쉼터가 이어져 보행 편의성이 높다.",
            "facilities": "수변 보행로, 쉼터, 벤치, 편의시설",
            "gt_water": True, "gt_trail": True, "gt_rest": True, "gt_slope": "평지", "gt_senior": True, "gt_suitable": True,
        },
    ]

    parks_full = pd.DataFrame(parks_rows)
    parks = parks_full[["park_id", "name", "district", "lat", "lon", "description", "facilities"]].copy()
    park_gt = parks_full[[
        "park_id", "gt_water", "gt_trail", "gt_rest", "gt_slope", "gt_senior", "gt_suitable"
    ]].rename(columns={
        "gt_water": "has_water",
        "gt_trail": "has_walking_trail",
        "gt_rest": "has_rest_area",
        "gt_slope": "slope_level",
        "gt_senior": "senior_friendly",
        "gt_suitable": "suitable",
    }).copy()

    hospitals = pd.DataFrame([
        {"hosp_id": "H01", "name": "서울특별시 보라매병원", "district": "동작구", "is_large": True, "lat": 37.4937, "lon": 126.9240},
        {"hosp_id": "H02", "name": "중앙대학교병원", "district": "동작구", "is_large": True, "lat": 37.5067, "lon": 126.9608},
        {"hosp_id": "H03", "name": "강남세브란스병원", "district": "강남구", "is_large": True, "lat": 37.4928, "lon": 127.0462},
        {"hosp_id": "H04", "name": "관악우리의원", "district": "관악구", "is_large": False, "lat": 37.4810, "lon": 126.9520},
    ])

    # Ground truth relevant apartments for Gwanak-gu <= 10억 + within 100m suitable park + within 10km large hospital
    relevant_apt_ids = {"A01", "A02", "A03"}
    return BenchmarkDataset(
        apartments=apartments,
        parks=parks,
        hospitals=hospitals,
        park_ground_truth=park_gt,
        relevant_apt_ids=relevant_apt_ids,
    )
