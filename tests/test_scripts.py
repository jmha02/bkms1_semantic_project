import subprocess
import sys

import pandas as pd

from scripts.prepare_data import (
    merge_parks,
    standardize_apartments,
    standardize_hospitals,
    standardize_parks,
)


def test_standardize_korean_public_data_schemas():
    # New 2026 Seoul Open Data SearchParkInfoService schema
    raw_parks = pd.DataFrame([
        {
            "SN": "101",
            "PARK_NM": "도림천공원",
            "RGN": "관악구",
            "YCRD": "37.4846",
            "XCRD": "126.9296",
            "PARK_OTLN": "평탄한 수변 산책로",
            "MAIN_FCLT": "벤치, 정자",
            "MAIN_PLNT": "벚나무",
            "UTZTN_REF": "차량 출입 금지",
        }
    ])
    p = standardize_parks(raw_parks)
    assert list(p["park_id"]) == ["101"]
    assert list(p["district"]) == ["관악구"]
    assert "벚나무" in p.iloc[0]["facilities"]
    assert "차량 출입 금지" in p.iloc[0]["description"]

    # National Urban Park Standard CSV + merge deduplication
    nat_parks = pd.DataFrame([
        {
            "관리번호": "11620-00001",
            "공원명": "도림천 공원",
            "소재지도로명주소": "서울특별시 관악구 신림동",
            "위도": 37.4846,
            "경도": 126.9296,
            "공원구분": "근린공원",
            "공원면적": 12000,
            "공원보유시설(운동시설)": "배드민턴장",
            "공원보유시설(편익시설)": "화장실, 벤치",
        },
        {
            "관리번호": "11620-00002",
            "공원명": "관악어린이공원",
            "소재지도로명주소": "",
            "소재지지번주소": "서울특별시 관악구 봉천동 123",
            "위도": 37.4810,
            "경도": 126.9510,
            "공원구분": "어린이공원",
            "공원면적": 2500,
            "공원보유시설(운동시설)": "",
            "공원보유시설(편익시설)": "벤치",
        },
    ])
    merged_p = merge_parks(p, standardize_parks(nat_parks))
    assert len(merged_p) == 2
    assert set(merged_p["name"]) == {"도림천공원", "관악어린이공원"}

    # Seoul tbLnOpendataRtmsV + OpenAptInfo coordinate join
    raw_rtms = pd.DataFrame([
        {"CGG_NM": "관악구", "BLDG_NM": "신림힐스(101동)", "THING_AMT": "82,000", "ARCH_AREA": 84.9, "BLDG_USG": "아파트"},
        {"CGG_NM": "관악구", "BLDG_NM": "신림힐스(101동)", "THING_AMT": "84,000", "ARCH_AREA": 84.9, "BLDG_USG": "아파트"},
        {"CGG_NM": "관악구", "BLDG_NM": "신림오피스텔", "THING_AMT": "20,000", "ARCH_AREA": 25.0, "BLDG_USG": "오피스텔"},
    ])
    raw_open_apt = pd.DataFrame([
        {"APT_NM": "신림힐스아파트", "SGG_ADDR": "관악구", "YCRD": "37.485", "XCRD": "126.929"},
    ])
    a = standardize_apartments(raw_rtms, coords_df=raw_open_apt)
    assert len(a) == 1
    assert a.iloc[0]["district"] == "관악구"
    assert a.iloc[0]["price_manwon"] == 83000

    # Seoul LOCALDATA_010101 EPSG:5174 -> WGS84 coordinate transform + status filter
    raw_hosps = pd.DataFrame([
        {
            "MGTNO": "H1",
            "BPLCNM": "서울종합병원",
            "TRDSTATENM": "영업/정상",
            "UPTAENM": "종합병원",
            "RDNWHLADDR": "서울특별시 중랑구 상봉로 131",
            "X": "208076.386740844    ",
            "Y": "455017.528646426    ",
        },
        {
            "MGTNO": "H2",
            "BPLCNM": "폐업병원",
            "TRDSTATENM": "폐업",
            "UPTAENM": "종합병원",
            "RDNWHLADDR": "서울특별시 관악구",
            "X": "195000",
            "Y": "442000",
        },
        {
            "MGTNO": "H3",
            "BPLCNM": "국립중앙의료원",
            "TRDSTATENM": "영업/정상",
            "UPTAENM": "종합병원",
            "RDNWHLADDR": "서울특별시 중구 을지로 245, 국립중앙의료원 (을지로6가)",
            "X": "200500",
            "Y": "451900",
        },
    ])
    h = standardize_hospitals(raw_hosps)
    assert len(h) == 2
    assert set(h["district"]) == {"중랑구", "중구"}
    h1 = h[h["hosp_id"] == "H1"].iloc[0]
    assert bool(h1["is_large"]) is True
    assert 37.55 < h1["lat"] < 37.65
    assert 127.05 < h1["lon"] < 127.15


def test_run_experiments_mock_generates_tables_errors_and_plots(tmp_path):
    out_dir = tmp_path / "exp_out"
    res = subprocess.run(
        [sys.executable, "scripts/run_experiments.py", "--mock", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exp 1" in res.stdout
    for fname in (
        "exp1_extraction.csv",
        "exp2_cascade.csv",
        "exp3_pipelines.csv",
        "error_cases.csv",
        "summary.md",
        "fig1_extraction_accuracy.png",
        "fig2_cascade_pareto.png",
        "fig3_pipeline_cost_quality.png",
    ):
        p = out_dir / fname
        assert p.exists() and p.stat().st_size > 0


def test_merge_parks_and_gt_handles_overlapping_text_columns():
    from scripts.run_experiments import _merge_parks_and_gt

    parks = pd.DataFrame([{"park_id": 1, "name": "A", "description": "desc", "facilities": "fac"}])
    gt = pd.DataFrame([{
        "park_id": 1, "name": "A", "description": "desc", "facilities": "fac",
        "has_water": True, "has_walking_trail": True, "has_rest_area": True,
        "slope_level": "평지", "senior_friendly": True, "suitable": True,
    }])
    merged = _merge_parks_and_gt(parks, gt)
    assert {"name", "description", "facilities", "suitable"}.issubset(merged.columns)
    assert "name_x" not in merged.columns
    # Must NOT leak extracted GT columns into Exp 2 filter evaluation
    for leaked in ("has_water", "has_walking_trail", "has_rest_area", "slope_level", "senior_friendly"):
        assert leaked not in merged.columns


def test_exp1_extraction_handles_mixed_park_id_dtypes():
    from scripts.run_experiments import run_exp1_extraction

    parks = pd.DataFrame([{
        "park_id": 1,
        "name": "도림천 수변공원",
        "description": "평지 무장애 수변 산책로와 벤치가 있음",
        "facilities": "산책로, 벤치",
    }])
    gt = pd.DataFrame([{
        "park_id": "1",
        "has_water": True,
        "has_walking_trail": True,
        "has_rest_area": True,
        "slope_level": "평지",
        "senior_friendly": True,
        "suitable": True,
    }])
    res = run_exp1_extraction(parks, gt, "small", "small", batch_sizes=[1], workers=1, mock=True)
    assert len(res) >= 2
    assert res.loc[res["method"] == "KeywordExtract", "macro_avg"].iloc[0] == 1.0
