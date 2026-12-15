"""Park condition: dropped when the query has no park, free-form wording, park + distance only."""
import pytest
from test_domain import DeterministicMockClient

from semop import (
    CostTracker,
    LLMResponse,
    ParsedQuery,
    QueryParser,
    build_baseline1_keyword,
    build_baseline2_unoptimized,
    build_baseline_rag,
    build_optimized,
    make_sample_dataset,
)
from semop.domain import DEFAULT_SEMANTIC_CONDITION

PARK_STEPS = {"join_parks", "walk_filter_parks", "kw_extract", "kw_filter", "sem_extract_all_parks",
              "sem_filter_all_parks", "sem_extract_matched_parks", "sem_filter_matched_parks",
              "rag_filter_all_parks", "rag_filter_matched_parks"}


@pytest.mark.parametrize("text, kind", [
    # no park in the query (고령/노인 alone is not a park condition)
    ("은평구 6억 이하 아파트 찾아줘. 대형병원까지는 10km 이내면 좋겠어.", "none"),
    ("노인분이 살기 좋은 마포구 10억 이하 아파트, 병원은 1km 이내", "none"),
    ("마포구 10억 이하 아파트, 공원은 상관없고 병원은 1km 이내", "none"),
    # known words -> fixed sentences
    ("마포구 아파트 중 수변 산책이 가능한 공원 500m 이내", "tags"),
    ("동작구 12억 이하 아파트 찾아줘. 공원은 1km 이내에 노인분들도 산책하기 좋은 곳이면 돼.", "tags"),
    # 산책/휴식/쉬기 -> the team's default sentence
    ("강동구 12억 이하 아파트 찾아줘. 공원은 800m 이내에 쉬기 좋은 곳이면 돼.", "default"),
    ("서울시 강동구에서 12억 원 이하의 아파트 중 800m 이내에 산책과 휴식에 적합한 공원이 있는 아파트", "default"),
    # other wording -> the query's own words
    ("마포구 12억 이하 아파트 중 500m 이내에 놀이터가 있는 공원이 있는 곳", "free"),
    ("노원구 9억 이하 아파트 찾아줘. 공원은 1km 이내에 물가를 따라 걸을 수 있는 곳이면 돼.", "free"),
    # park + distance (or walking route) only
    ("관악구 10억 이하 100m 이내 공원 아파트", "any"),
    ("마포구 15억 원 이하 아파트 중 횡단보도 없이 걸어갈 수 있는 공원이 있는 곳", "any"),
])
def test_park_condition_kind(text, kind):
    q = QueryParser.parse_rule(text)
    assert q.park_condition_kind == kind
    assert q.has_park == (kind != "none")
    assert q.judges_parks == (kind in ("tags", "default", "free"))
    if kind == "none":
        assert q.park_max_dist_m is None and q.park_max_walk_m is None and q.semantic_condition is None
    if kind == "default":
        assert q.semantic_condition == DEFAULT_SEMANTIC_CONDITION


def test_free_condition_keeps_the_users_words():
    q = QueryParser.parse_rule("용산구 23억 이하 아파트 찾아줘. 공원은 1.5km 이내에 걷기 편한 길과 가게가 "
                               "가까운 곳이면 돼. 대형병원까지는 5km 이내면 좋겠어.")
    assert q.semantic_condition == "걷기 편한 길과 가게가 가까운 공원이다."
    assert q.park_max_dist_m == 1500.0
    q = QueryParser.parse_rule("송파구 22억 이하 아파트 찾아줘. 물가를 따라 걸을 수 있는 공원까지 걸어서 1km "
                               "안쪽이어야 하고 횡단보도는 건너지 않았으면 해.")
    assert q.semantic_condition == "물가를 따라 걸을 수 있는 공원이다."
    assert (q.park_max_walk_m, q.avoid_crossings) == (1000.0, True)


class _ConditionLLM:
    def __init__(self, data):
        self.data, self.calls = data, 0

    def chat(self, prompt, model, system=None, schema=None, **kw):
        self.calls += 1
        return LLMResponse(str(self.data), self.data, 10, 5, 0.0, False)


def test_refine_park_condition_uses_llm_only_for_unknown_wording():
    free = QueryParser.parse_rule("마포구 아파트 중 500m 이내에 강아지와 함께 갈 수 있는 조용한 공원이 있는 곳")
    llm = _ConditionLLM({"park_condition": "반려견과 함께 이용할 수 있는 조용한 공원이다"})
    QueryParser.refine_park_condition(free, llm, "m")
    assert (free.park_condition_kind, free.semantic_condition) == ("free", "반려견과 함께 이용할 수 있는 조용한 공원이다.")

    junk = QueryParser.parse_rule("마포구 아파트 중 500m 이내에 놀이터가 있는 공원이 있는 곳")
    QueryParser.refine_park_condition(junk, _ConditionLLM({"park_condition": None}), "m")
    assert (junk.park_condition_kind, junk.semantic_condition) == ("any", None)

    broken = QueryParser.parse_rule("마포구 아파트 중 500m 이내에 놀이터가 있는 공원이 있는 곳")
    QueryParser.refine_park_condition(broken, _ConditionLLM(None), "m")   # unparsable -> rule result stays
    assert broken.semantic_condition == "놀이터가 있는 공원이다."

    for text in ("마포구 아파트 중 수변 산책이 가능한 공원 500m 이내", "마포구 10억 이하 아파트, 병원은 1km 이내"):
        llm = _ConditionLLM({"park_condition": "x"})
        QueryParser.refine_park_condition(QueryParser.parse_rule(text), llm, "m")
        assert llm.calls == 0


def _tables():
    ds = make_sample_dataset()
    return ds, {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}


def _all_pipelines(q, t):
    return [build_baseline1_keyword(q, tracker=t),
            build_baseline2_unoptimized(q, DeterministicMockClient(t), model="m", tracker=t),
            build_baseline_rag(q, DeterministicMockClient(t), model="m", pushdown=False, tracker=t),
            build_baseline_rag(q, DeterministicMockClient(t), model="m", pushdown=True, tracker=t),
            build_optimized(q, DeterministicMockClient(t), model="m", tracker=t)]


def test_no_park_condition_skips_park_steps_in_every_pipeline():
    ds, tables = _tables()
    q = QueryParser.parse_rule("관악구 10억 이하 아파트 중 10km 이내에 대형병원이 있는 곳")
    assert not q.has_park
    t = CostTracker()
    expected = set(ds.apartments.query("district == '관악구' and price_manwon <= 100000")["apt_id"])
    for pipe in _all_pipelines(q, t):
        res = pipe.run(tables, verbose=False)
        assert not PARK_STEPS & set(res), pipe.name
        assert set(res["agg_apartments"]["apt_id"]) == expected, pipe.name
        assert "min_hosp_dist_m" in res["score_rank"].columns
        assert not {"suitable_parks", "min_park_dist_m"} & set(res["score_rank"].columns)
    assert not t.records   # no LLM call anywhere


def test_park_with_distance_only_keeps_every_park_in_range():
    ds, tables = _tables()
    q = QueryParser.parse_rule("관악구 10억 이하 100m 이내 공원 아파트")
    q.hospital_max_dist_m = None
    t = CostTracker()
    for pipe in _all_pipelines(q, t):
        res = pipe.run(tables, verbose=False)
        assert "join_parks" in res, pipe.name
        assert not (PARK_STEPS - {"join_parks"}) & set(res), pipe.name
        assert set(res["agg_apartments"]["apt_id"]) == set(res["join_parks"]["apt_id"])
    assert not t.records
    # Same query with a park condition still judges the parks.
    judged = QueryParser.parse_rule("관악구 10억 이하 100m 이내 산책과 휴식에 적합한 공원 아파트")
    judged.hospital_max_dist_m = None
    res = build_optimized(judged, DeterministicMockClient(t), model="m", tracker=t).run(tables, verbose=False)
    assert set(res["score_rank"]["apt_id"]) == ds.relevant_apt_ids and t.records


@pytest.mark.parametrize("text, banned", [
    ("관악구 10억 이하 아파트 중 10km 이내에 대형병원이 있는 곳", "적합공원"),
    ("관악구 10억 이하 100m 이내 공원 아파트", "수변="),
])
def test_summary_without_judged_parks(text, banned):
    _, tables = _tables()
    q = QueryParser.parse_rule(text)
    t = CostTracker()
    prompts = []

    class _Spy(DeterministicMockClient):
        def chat(self, prompt, model, **kw):
            prompts.append(prompt)
            return super().chat(prompt, model, **kw)

    res = build_optimized(q, _Spy(t), model="m", with_summary=True, tracker=t).run(tables, verbose=False)
    assert res.output.iloc[0]["answer"] == "추천 요약입니다."
    assert len(prompts) == 1 and banned not in prompts[0]


def test_default_parsed_query_is_unchanged():
    q = ParsedQuery()
    assert q.park_max_dist_m == 500.0 and q.semantic_condition == DEFAULT_SEMANTIC_CONDITION and q.judges_parks


def test_eval_parser_slots_for_no_park_and_free_wording():
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import run_eval as rv

    no_park = {"district": "은평구", "max_price_manwon": 60000, "park": None, "tags": [],
               "hospital": {"dist_m": 10000.0, "large": True}}
    q = QueryParser.parse_rule("서울시 은평구에서 6억 원 이하의 아파트 중 10km 이내에 대형병원이 있는 아파트를 추천해줘.")
    sm = rv.slot_match(rv.parsed_slots(q), no_park)
    assert all(sm.values())

    gold = {"district": "노원구", "max_price_manwon": 90000, "tags": ["water"], "hospital": None,
            "park": {"mode": "straight", "dist_m": 1000.0, "avoid_crossings": False}}
    q = QueryParser.parse_rule("노원구 9억 이하 아파트 찾아줘. 공원은 1km 이내에 물가를 따라 걸을 수 있는 곳이면 돼.")
    sm = rv.slot_match(rv.parsed_slots(q), gold)
    assert sm["tags"] is None and sm["park"] and json.dumps(rv.parsed_slots(q), ensure_ascii=False)
    assert rv.slot_match(rv.parsed_slots(q), gold, strict_tags=True)["tags"] is False
    # Free wording for a default-condition query is a parse error, not "not scored".
    assert rv.slot_match(rv.parsed_slots(q), {**gold, "tags": []})["tags"] is False
