import pandas as pd
import pytest

from semop.domain import (
    QueryParser,
    build_baseline1_keyword,
    build_baseline2_unoptimized,
    build_optimized,
)
from semop.eval import precision_at_k, ranking_metrics, recall_at_k
from semop.llm import CallRecord, CostTracker, LLMResponse
from semop.ops_relational import KeywordExtract, KeywordFilter
from semop.sample_data import make_sample_dataset


class DeterministicMockClient:
    def __init__(self, tracker: CostTracker, use_cache: bool = False):
        self.tracker = tracker
        self.use_cache = use_cache
        self._cache = {}

    def chat(self, prompt, model, system=None, schema=None, temperature=0.0,
             logprobs=False, top_logprobs=5, num_predict=512, think=False):
        key = (model, prompt, str(schema))
        if self.use_cache and key in self._cache:
            self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0, cached=True))
            return LLMResponse(**{**self._cache[key].__dict__, "cached": True})

        if schema and "answer" in (schema.get("properties") or {}):
            is_bad = any(k in prompt for k in ("부적합", "적합하지 않", "불가능", "폐쇄", "별도로 없다"))
            ans = not is_bad
            data = {"answer": ans}
            lp = [{"token": "true" if ans else "false", "logprob": -0.05,
                   "top_logprobs": [{"token": "true" if ans else "false", "logprob": -0.05},
                                    {"token": "false" if ans else "true", "logprob": -3.0}]}]
            resp = LLMResponse(str(data), data, 80, 5, 0.01, False, logprobs=lp)
        elif schema and "has_water" in str(schema):
            is_closed = "폐쇄" in prompt or "불가능" in prompt
            is_steep = "급경사" in prompt
            has_water = (not is_closed) and any(k in prompt for k in ("도림천", "연못", "양재천", "중랑천", "호수", "한강"))
            has_trail = (not is_closed) and any(k in prompt for k in ("산책로", "보행로", "둘레길", "데크길"))
            has_rest = (not is_closed) and ("쉼터 없음" not in prompt) and any(k in prompt for k in ("벤치", "정자", "쉼터"))
            slope = "급경사" if is_steep else ("완만" if "완만" in prompt else ("평지" if "평지" in prompt or "평탄" in prompt else "정보없음"))
            senior = (not is_closed) and (not is_steep) and has_trail
            data = {
                "has_water": has_water,
                "has_walking_trail": has_trail,
                "has_rest_area": has_rest,
                "slope_level": slope,
                "senior_friendly": senior,
            }
            if "park_has_water" in str(schema):
                data = {f"park_{k}": v for k, v in data.items()}
            resp = LLMResponse(str(data), data, 120, 30, 0.01, False)
        else:
            resp = LLMResponse("추천 요약입니다.", None, 100, 25, 0.01, False)

        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, resp.latency_s, cached=False))
        if self.use_cache:
            self._cache[key] = resp
        return resp


def test_query_parser_rule_extracts_korean_constraints():
    q = "서울시 관악구에서 10억 원 이하의 아파트 중 100m 이내에 공원이 있고, 10km 이내에 대형병원이 있는 환경과 근방에 보행환경이 좋은 상권이 있는 아파트를 추천해줘."
    pq = QueryParser().parse_rule(q)
    assert pq.district == "관악구"
    assert pq.max_price_manwon == 100_000
    assert pq.park_max_dist_m == 100.0
    assert pq.hospital_max_dist_m == 10_000.0
    assert pq.require_large_hospital is True

    # Two-character district ("중구") must be parsed accurately
    pq_jung = QueryParser().parse_rule("서울시 중구 12억 이하 500m 이내 공원 아파트 추천")
    assert pq_jung.district == "중구"
    assert pq_jung.max_price_manwon == 120_000
    assert pq_jung.park_max_dist_m == 500.0


@pytest.mark.parametrize("query, expected_hosp, expected_large, expected_tags", [
    ("관악구 10억 이하, 800m 이내에 수변 산책 공원, 병원까지는 3km인 아파트", 3000.0, False, ["water"]),
    ("강동구 12억 이하, 공원까지는 1km 보행환경이 좋은 곳, 대형병원까지도 5km 이내", 5000.0, True, ["walkenv"]),
    ("은평구 8억 이하, 공원은 500m 이내 고령자가 이용하기 편한 곳, 병원에서는 2km 이내", 2000.0, False, ["senior"]),
    ("송파구 18억 이하, 공원은 800m 이내에 수변 산책로가 있고 노인분들도 산책하기 좋은 곳, 병원까지는 2km", 2000.0, False, ["water", "senior"]),
])
def test_parse_rule_compound_particles_and_canonical_tags(query, expected_hosp, expected_large, expected_tags):
    pq = QueryParser.parse_rule(query)
    assert pq.hospital_max_dist_m == expected_hosp
    assert pq.require_large_hospital is expected_large
    assert pq.semantic_tags == expected_tags
    assert pq.park_max_walk_m is None


@pytest.mark.parametrize("synonym_phrase", [
    "물가를 따라 걸을 수 있는",
    "걷기 편한 길과 가게가 가까운",
    "어르신이 다니기 편한",
])
def test_parse_rule_does_not_hardcode_test_synonyms(synonym_phrase):
    pq = QueryParser.parse_rule(
        f"관악구 10억 이하, 공원은 800m 이내에 {synonym_phrase} 곳이면 돼. 병원까지는 3km 이내면 좋겠어."
    )
    assert pq.hospital_max_dist_m == 3000.0
    assert pq.semantic_tags == []


def test_gold_slots_and_parse_rule_share_identical_semantic_condition(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "eval"))
    from run_eval import from_gold_slots

    cases = [
        ("산책과 휴식에 적합한", []),
        ("수변 산책이 가능한", ["water"]),
        ("보행환경이 좋은", ["walkenv"]),
        ("고령자가 이용하기 편한", ["senior"]),
        ("수변 산책이 가능하고 고령자가 이용하기 편한", ["water", "senior"]),
        ("수변 산책이 가능하고 보행환경이 좋고 고령자가 이용하기 편한", ["water", "walkenv", "senior"]),
    ]
    for phrase, tags in cases:
        q = f"관악구 10억 이하, 800m 이내에 {phrase} 공원이 있는 아파트"
        pq_rule = QueryParser.parse_rule(q)
        slots = {
            "district": "관악구", "max_price_manwon": 100000,
            "park": {"mode": "straight", "dist_m": 800.0, "avoid_crossings": False},
            "tags": tags, "hospital": None,
        }
        pq_gold = from_gold_slots(slots, q)
        assert pq_rule.semantic_tags == tags
        assert pq_rule.semantic_condition == pq_gold.semantic_condition


def test_baseline2_and_optimized_send_identical_llm_prompts_and_schemas():
    """R4 fairness check: Pushdown+Dedup must send identical LLM prompts/schemas per park."""
    class RecordingMockClient(DeterministicMockClient):
        def __init__(self, tracker: CostTracker):
            super().__init__(tracker, use_cache=False)
            self.calls: list[tuple[str, str, str | None, dict | None]] = []

        def chat(self, prompt, model, system=None, schema=None, **kwargs):
            self.calls.append((self.tracker.current_op, prompt, system, schema))
            return super().chat(prompt, model, system=system, schema=schema, **kwargs)

    ds = make_sample_dataset()
    tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
    pq = QueryParser.parse_rule(
        "서울시 관악구에서 10억 원 이하의 아파트 중 100m 이내에 산책과 휴식에 적합한 공원이 있고, 10km 이내에 대형병원이 있는 아파트를 추천해줘."
    )

    t2, t3 = CostTracker(), CostTracker()
    c2, c3 = RecordingMockClient(t2), RecordingMockClient(t3)
    r2 = build_baseline2_unoptimized(pq, c2, model="small", max_workers=1, tracker=t2).run(tables, verbose=False)
    r3 = build_optimized(pq, c3, model="small", max_workers=1, tracker=t3).run(tables, verbose=False)

    assert set(r2["score_rank"]["apt_id"]) == set(r3["score_rank"]["apt_id"])

    b2_extract = {(p, s, str(sc)) for _, p, s, sc in c2.calls if sc and "has_water" in (sc.get("properties") or {})}
    opt_extract = {(p, s, str(sc)) for _, p, s, sc in c3.calls if sc and "has_water" in (sc.get("properties") or {})}
    assert len(opt_extract) > 0 and opt_extract.issubset(b2_extract)
    assert all("park_has_water" not in p and "park_has_water" not in sc for p, _, sc in opt_extract)

    b2_filter = {(p, s, str(sc)) for _, p, s, sc in c2.calls if sc and "answer" in (sc.get("properties") or {})}
    opt_filter = {(p, s, str(sc)) for _, p, s, sc in c3.calls if sc and "answer" in (sc.get("properties") or {})}
    assert len(opt_filter) > 0 and opt_filter.issubset(b2_filter)


def test_parse_hybrid_handles_synonyms_no_park_and_extra_condition():
    from semop.query_plan import QueryParseError

    class StubHybridClient:
        def __init__(self, responses):
            self.tracker = CostTracker()
            self._responses = iter(responses)
            self.calls = 0

        def chat(self, prompt, model, system=None, schema=None, **kwargs):
            self.calls += 1
            data = next(self._responses)
            return LLMResponse(str(data), data, 50, 20, 0.01, False)

    # 1) C5 no-park query: skips LLM completely (0 calls)
    c0 = StubHybridClient([])
    pq0 = QueryParser().parse(
        "은평구 6억 이하 아파트 찾아줘. 대형병원까지는 10km 이내면 좋겠어.",
        client=c0, model="qwen3.5:2b", strategy="hybrid",
    )
    assert c0.calls == 0
    assert pq0.park_required is False
    assert pq0.district == "은평구"
    assert pq0.max_price_manwon == 60000
    assert pq0.hospital_max_dist_m == 10000.0
    assert pq0.require_large_hospital is True

    # 2) Synonym query: deterministic quant + LLM qualitative tags -> exact canonical condition
    c1 = StubHybridClient([{"water": True, "walkenv": False, "senior": True, "extra_condition": "그늘이 많은"}])
    pq1 = QueryParser().parse(
        "송파구 22억 이하 아파트 찾아줘. 그늘이 많은 물가를 따라 걸을 수 있고 어르신이 다니기 편한 공원까지 걸어서 1km 안쪽이어야 하고 횡단보도는 건너지 않았으면 해. 병원까지는 3km 이내면 좋겠어.",
        client=c1, model="qwen3.5:2b", strategy="hybrid",
    )
    assert c1.calls == 1
    assert pq1.parser_source == "hybrid"
    assert pq1.park_required is True
    assert pq1.park_max_walk_m == 1000.0
    assert pq1.avoid_crossings is True
    assert pq1.hospital_max_dist_m == 3000.0
    assert pq1.semantic_tags == ["water", "senior"]
    assert "추가 요구: 그늘이 많은" in pq1.semantic_condition

    # 3) Malformed LLM response raises explicit QueryParseError
    c2 = StubHybridClient([None])
    with pytest.raises(QueryParseError):
        QueryParser().parse("관악구 10억 이하 800m 이내 공원", client=c2, model="qwen3.5:2b", strategy="hybrid")


def test_pipelines_work_without_hospital_constraint():
    ds = make_sample_dataset()
    tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
    pq = QueryParser().parse_rule("관악구 10억 이하 100m 이내 산책과 휴식에 적합한 공원 아파트")
    pq.hospital_max_dist_m = None

    r1 = build_baseline1_keyword(pq, tracker=CostTracker()).run(tables, verbose=False)
    assert len(r1["score_rank"]) > 0
    assert "min_hosp_dist_m" not in r1["score_rank"].columns

    t3 = CostTracker()
    c3 = DeterministicMockClient(t3)
    r3 = build_optimized(pq, c3, model="small", with_summary=True, tracker=t3).run(tables, verbose=False)
    assert set(r3["score_rank"]["apt_id"]) == ds.relevant_apt_ids
    assert r3.output.iloc[0]["answer"] == "추천 요약입니다."


def test_keyword_extract_and_filter():
    df = pd.DataFrame([
        {"desc": "평탄한 수변 산책로와 벤치가 있음"},
        {"desc": "산책로 공사 폐쇄, 출입 불가"},
    ])
    ex = KeywordExtract(
        columns=["desc"],
        bool_rules={"has_water": ["수변", "하천"]},
        enum_rules={"slope": ("정보없음", [("평지", ["평탄", "평지"])])},
    ).run(df)
    assert list(ex["has_water"]) == [True, False]
    assert list(ex["slope"]) == ["평지", "정보없음"]

    flt = KeywordFilter(columns=["desc"], keywords=["산책로"], exclude_keywords=["폐쇄"]).run(ex)
    assert len(flt) == 1


def test_ranking_metrics():
    assert precision_at_k(["A", "B", "C", "D"], {"A", "C"}, k=2) == 0.5
    assert precision_at_k(["A", "C"], {"A", "C"}, k=5) == 0.4  # divides by k, not len(top_k)
    assert recall_at_k(["A", "B", "C", "D"], {"A", "C"}, k=2) == 0.5
    m = ranking_metrics(["A", "A", "B", "C"], {"A", "C"}, ks=(2, 3))
    assert m["P@2"] == 0.5
    assert m["R@3"] == 1.0


def test_baseline1_vs_baseline2_vs_optimized_end_to_end():
    ds = make_sample_dataset()
    tables = {"apartments": ds.apartments, "parks": ds.parks, "hospitals": ds.hospitals}
    pq = QueryParser().parse_rule(
        "서울시 관악구에서 10억 원 이하의 아파트 중 100m 이내에 산책과 휴식에 적합한 공원이 있고, "
        "10km 이내에 대형병원이 있는 아파트를 추천해줘."
    )

    # Baseline 1: keyword matching includes trap parks (A04/A05) -> lower precision
    r1 = build_baseline1_keyword(pq, tracker=CostTracker()).run(tables, verbose=False)
    b1_ids = set(r1["score_rank"]["apt_id"])
    assert r1.report()["llm_calls"].sum() == 0
    assert len(b1_ids - ds.relevant_apt_ids) >= 1  # false positive due to negation trap

    # Baseline 2: semantic operators run on ALL 12 parks before SQL/Spatial pushdown
    t2 = CostTracker()
    c2 = DeterministicMockClient(t2)
    r2 = build_baseline2_unoptimized(pq, c2, model="small", tracker=t2).run(tables, verbose=False)
    b2_calls = int(r2.report()["llm_calls"].sum())
    assert set(r2["score_rank"]["apt_id"]) == ds.relevant_apt_ids

    # Optimized: filter pushdown reduces LLM calls drastically while matching exact ground truth
    t3 = CostTracker()
    c3 = DeterministicMockClient(t3, use_cache=True)
    p_opt = build_optimized(pq, c3, model="small", with_summary=True, tracker=t3)
    r3_cold = p_opt.run(tables, verbose=False)
    opt_cold_calls = int(r3_cold.report()["llm_calls"].sum())
    assert set(r3_cold["score_rank"]["apt_id"]) == ds.relevant_apt_ids
    assert opt_cold_calls < b2_calls  # pushdown strictly saves LLM calls
    assert r3_cold.output.iloc[0]["answer"] == "추천 요약입니다."

    # Cached warm run -> 0 new LLM calls
    r3_warm = p_opt.run(tables, verbose=False)
    assert int(r3_warm.report()["llm_calls"].sum()) == 0
    assert int(r3_warm.report()["cache_hits"].sum()) == opt_cold_calls
