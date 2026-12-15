"""Walking/crosswalk queries run through the same Baseline1/Baseline2/Optimized pipelines."""
import csv

import pytest

from semop import (
    CostTracker, LLMResponse, QueryParser, build_baseline1_keyword, build_baseline2_unoptimized,
    build_optimized, load_tables,
)


def write(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header.split())
        writer.writerows(rows)


@pytest.fixture
def seoul(tmp_path):
    """One street along lat 37.5: node i at lon 127 + i*0.001 (~88 m apart); link e1 is a crosswalk.

    A1 sits next to node 0, A2 on link e2, the park next to node 3:
    A2 -> park needs no crosswalk, A1 -> park crosses e1.
    """
    walk = tmp_path / "walking"
    walk.mkdir()
    write(tmp_path / "apartments.csv", "apt_id apt_name district price_manwon area_m2 lat lon",
          [("A1", "해솔마을", "마포구", 95000, 85, 37.5001, 127.0),
           ("A2", "뜰마을", "마포구", 99000, 85, 37.5001, 127.0025),
           ("A3", "비싼마을", "마포구", 300000, 85, 37.5001, 127.002)])
    write(tmp_path / "parks.csv", "park_id name district lat lon description facilities",
          [("P1", "솔빛공원", "마포구", 37.5001, 127.003, "한강 수변 산책로가 있는 공원", "벤치")])
    write(tmp_path / "hospitals.csv", "hosp_id name district is_large lat lon",
          [("H1", "늘봄병원", "마포구", True, 37.5, 127.001)])
    write(walk / "walk_nodes.csv", "node_id lon lat", [(str(i), 127 + i * .001, 37.5) for i in range(4)])
    write(walk / "walk_edges.csv",
          "edge_id start_node_id end_node_id walkable is_crossing graph_input_status geometry_wkt_wgs84",
          [(f"e{i}", i, i + 1, 1, int(i == 1), "endpoints_present",
            f"LINESTRING ({127 + i * .001} 37.5, {127 + (i + 1) * .001} 37.5)") for i in range(3)])
    return tmp_path


class _Yes:
    """Mock LLM: every park is suitable/has water."""

    def __init__(self, tracker):
        self.tracker, self.use_cache = tracker, False

    def chat(self, prompt, model, system=None, schema=None, **kw):
        props = (schema or {}).get("properties") or {}
        if "answer" in props:
            data = {"answer": True}
            lp = [{"token": "true", "logprob": -0.01,
                   "top_logprobs": [{"token": "true", "logprob": -0.01}, {"token": "false", "logprob": -5}]}]
            return LLMResponse(str(data), data, 10, 2, 0.0, False, logprobs=lp)
        if props:
            data = {k: (True if v.get("type") == "boolean" else "평지") for k, v in props.items()}
            return LLMResponse(str(data), data, 10, 2, 0.0, False)
        return LLMResponse("요약", None, 10, 2, 0.0, False)


QUERY = "마포구 15억 원 이하 아파트 중 횡단보도 없이 걸어갈 수 있는 공원이 있고, 수변 산책을 즐길 수 있는 곳을 추천해줘."


def test_parse_rule_walking_constraints():
    q = QueryParser.parse_rule(QUERY)
    assert (q.district, q.max_price_manwon, q.park_max_walk_m, q.avoid_crossings) == ("마포구", 150000, 1000.0, True)
    assert q.park_max_dist_m == 1000.0 and "수변" in q.semantic_condition
    assert q.hospital_max_dist_m is None and not q.require_large_hospital   # no 병원 in query
    q = QueryParser.parse_rule("관악구 10억 이하, 공원까지 도보 700m 이내이고 5km 이내에 대형병원이 있는 아파트 추천")
    assert (q.park_max_walk_m, q.avoid_crossings) == (700.0, False)
    assert (q.hospital_max_dist_m, q.require_large_hospital) == (5000.0, True)
    q = QueryParser.parse_rule("관악구 10억 이하 아파트 중 걸어서 1.2km 이내에 공원이 있는 곳")
    assert q.park_max_walk_m == 1200.0
    # Straight-line queries are unchanged.
    q = QueryParser.parse_rule("관악구 10억 이하 아파트 중 800m 이내에 공원이 있고 보행환경이 좋은 곳")
    assert q.park_max_walk_m is None and q.park_max_dist_m == 800.0


@pytest.mark.parametrize("avoid, expected", [(True, ["A2"]), (False, ["A2", "A1"])])
def test_all_pipelines_apply_walking_filter(seoul, avoid, expected):
    text = QUERY if avoid else QUERY.replace("횡단보도 없이 ", "")
    q = QueryParser.parse_rule(text)
    tables = load_tables(seoul)
    t = CostTracker()
    pipes = [build_baseline1_keyword(q, tracker=t),
             build_baseline2_unoptimized(q, _Yes(t), model="m", tracker=t),
             build_optimized(q, _Yes(t), model="m", with_summary=True, tracker=t)]
    for pipe in pipes:
        res = pipe.run(tables, verbose=False)
        walked = res["walk_filter_parks"]
        assert sorted(walked.apt_id) == sorted(expected), pipe.name
        assert (walked.dist_m == walked.walk_dist_m).all()
        assert (walked.walk_dist_m >= walked.straight_dist_m).all()
        if avoid:
            assert (walked.walk_crossings == 0).all()
        assert res["score_rank"].apt_id.tolist() == expected, pipe.name


def test_walking_query_without_data_dir_explains(seoul):
    from semop import make_sample_dataset
    ds = make_sample_dataset()
    tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
    q = QueryParser.parse_rule(QUERY.replace("마포구", "관악구"))
    with pytest.raises(ValueError, match="--data-dir"):
        build_baseline1_keyword(q).run(tables, verbose=False)


def test_no_hospital_condition_skips_hospital_steps(seoul):
    q = QueryParser.parse_rule(QUERY)
    t = CostTracker()
    for pipe in [build_baseline1_keyword(q, tracker=t),
                 build_optimized(q, _Yes(t), model="m", with_summary=True, tracker=t)]:
        res = pipe.run(load_tables(seoul), verbose=False)
        assert not {"sql_hospitals", "join_hospitals", "agg_hospitals"} & set(res), pipe.name
        assert "min_hosp_dist_m" not in res["score_rank"].columns


@pytest.mark.parametrize("text, park, walk, hosp, large", [
    ("관악구 10억 이하 아파트 중 병원까지 도보 500m 이내인 곳", None, None, 500.0, False),   # no park asked
    ("관악구 공원까지는 800m, 병원까지는 3km인 아파트", 800.0, None, 3000.0, False),
    ("관악구 병원까지는 도보 500m, 공원까지도 1km인 아파트", 1000.0, None, 500.0, False),
    ("관악구 공원까지는 도보 700m, 대형병원까지는 3km인 아파트", 700.0, 700.0, 3000.0, True),
    ("관악구 10억 이하, 병원까지 도보 500m, 공원은 1km 이내인 아파트", 1000.0, None, 500.0, False),
    ("관악구 10억 이하 아파트 중 공원은 1km 이내이고 대형병원은 5km 이내", 1000.0, None, 5000.0, True),
    ("관악구 10억 이하 아파트 중 1km 이내에 대형병원이 있고 300m 이내에 공원이 있는 곳", 300.0, None, 1000.0, True),
    ("관악구 10억 이하, 병원까지 도보 500m, 횡단보도 없이 갈 수 있는 공원 800m 이내", 800.0, 800.0, 500.0, False),
    ("관악구 10억 이하 대형병원 근처 아파트 중 500m 이내 공원", 500.0, None, 10000.0, True),
])
def test_parse_rule_binds_each_distance_to_its_place(text, park, walk, hosp, large):
    q = QueryParser.parse_rule(text)
    assert (q.park_max_dist_m, q.park_max_walk_m, q.hospital_max_dist_m, q.require_large_hospital) == (
        park, walk, hosp, large)


def test_waterside_condition_excludes_fountains():
    from semop import PARK_FIELDS
    water = next(f for f in PARK_FIELDS if f.name == "has_water")
    assert "분수" in water.description and "false" in water.description
    q = QueryParser.parse_rule("마포구 아파트 중 수변 산책이 가능한 공원 500m 이내")
    assert "실제 물가" in q.semantic_condition and "약수터" in q.semantic_condition
