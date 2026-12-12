"""
Domain-specific query parser, semantic operators, and comparison pipelines
for the BKMS1 Assignment 3 Seoul Apartment Recommendation project.

Implements the architecture from the project proposal:
- QueryParser / ParsedQuery: natural-language query -> quantitative + semantic constraints
- SemParkFeatureExtract: extracts water/trail/rest/slope/senior-friendliness from park text
- SemSuitabilityFilter : judges qualitative walkability/suitability (supports model cascade)
- Baseline 1 (Keyword) vs Baseline 2 (Unoptimized, SemOp-first) vs Optimized (Pushdown + Dedup + Batch + Cascade + Cache)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import TRACKER, CostTracker, LLMClient
from .ops_relational import GroupAgg, KeywordExtract, KeywordFilter, ScoreRank, SpatialJoin, SQLFilter
from .ops_semantic import Field, RAGFilter, SemAgg, SemExtract, SemFilter
from .pipeline import Pipeline
from .sample_data import SEOUL_DISTRICTS
from .walking_filter import WalkingParkFilter
from .query_plan import (QueryIntent, QueryParseError, UnsupportedQueryError, SCHEMA, SYSTEM,
                         compile_intent, validate_intent)
from .walking_query import looks_like_walking_query, wants_no_crossings

_SEOUL_GU_RE = re.compile(
    "(?:" + "|".join(sorted(SEOUL_DISTRICTS, key=len, reverse=True)) + ")"
)


# ---------------------------------------------------------------------------
# Query Parser / Planner
# ---------------------------------------------------------------------------
@dataclass
class ParsedQuery:
    district: str | None = None
    max_price_manwon: int | None = None      # e.g. 10억 원 -> 100000 (만원)
    park_max_dist_m: float = 500.0
    hospital_max_dist_m: float | None = 10_000.0
    require_large_hospital: bool = True
    semantic_condition: str = "수변 또는 산책로와 휴식공간이 있고 경사가 완만하여 고령자도 쾌적하게 산책하기 적합한 공원이다."
    raw_query: str = ""
    park_required: bool = True
    parser_source: str = "manual"
    intent: QueryIntent | None = None
    semantic_tags: list[str] = field(default_factory=list)
    defaults_applied: dict[str, float] = field(default_factory=dict)
    parse_warnings: list[str] = field(default_factory=list)
    # Pedestrian-network constraints (set when the query mentions 도보/걸어서/횡단보도/보행망 ...).
    # When `park_max_walk_m` is set, park pairs are re-checked on the Seoul walking network.
    park_max_walk_m: float | None = None
    avoid_crossings: bool = False


DEFAULT_PARK_MAX_WALK_M = 1000.0   # used when a walking query gives no distance for the park

_DIST = r"(?P<v>\d+(?:\.\d+)?)\s*(?P<u>km|m)"
_WALK_WORD = r"(?:(?:도보|걸어서|직선(?:거리)?)\s*(?:로\s*)?)?"
# "10km 이내에 대형병원" / "도보 500m 이내 병원"
_HOSP_BEFORE_RE = re.compile(_WALK_WORD + _DIST + r"\s*이내(?:(?!공원)[^.,\d])*?병원", re.I)
# "병원까지 (도보로) 500m", "대형병원은 1km 이내"
_PLACE_PARTICLE = r"(?:까지(?:는|도)?|에서는|에서|은|는|이|가|과|와)?"
_HOSP_AFTER_RE = re.compile(r"병원" + _PLACE_PARTICLE + r"\s*(?:의\s*)?(?:거리(?:는|가)?\s*)?" + _WALK_WORD + _DIST, re.I)
_PARK_BEFORE_RE = re.compile(_DIST + r"\s*이내(?:(?!병원)[^.,\d])*?공원", re.I)
_PARK_AFTER_RE = re.compile(r"공원" + _PLACE_PARTICLE + r"\s*(?:의\s*)?(?:거리(?:는|가)?\s*)?" + _WALK_WORD + _DIST, re.I)

# Canonical qualitative clues for the deterministic rule parser.
# Intentionally kept to canonical domain terms (not expanded with test-set R_synonym phrases)
# so robustness evaluation on unseen paraphrases stays uncontaminated.
_WATER_CLUE = re.compile(r"수변")
_WALKENV_CLUE = re.compile(r"보행환경|상권")
_SENIOR_CLUE = re.compile(r"고령|노인")
_PARK_MENTION_RE = re.compile(r"공원|녹지|산책로|수변")
_NO_PARK_RE = re.compile(r"공원(?:은|이|도|까지)?\s*(?:필요\s*없|없어도\s*(?:돼|됨|좋)|상관\s*없|제외)")

_HYBRID_QUAL_SYSTEM = (
    "너는 서울시 아파트 추천 질의에서 사용자가 공원에 대해 요구하는 '정성적 성격'만 분류하는 도우미다. "
    "자치구·가격·거리·병원 조건은 무시하고, 공원 환경에 대한 정성 요구만 판단해 JSON으로 답하라.\n"
    "판단 기준:\n"
    "- water: 강·하천·호수·연못·물가 등 실제 물가(수변)에서의 산책·휴식을 요구하면 true, 언급이 없으면 false.\n"
    "- walkenv: 공원 주변의 보행환경·걷기 편한 길·주변 상권·가게·생활편의시설을 요구하면 true. "
    "단, 보행환경·길·상권 언급 없이 공원까지의 이동 거리('도보 800m', '걸어서 1km', '횡단보도 없이')만 있으면 false.\n"
    "- senior: 고령자·노인·어르신·노약자·연세 드신 분 등이 안전하고 편하게 이용하길 요구하면 true, 언급이 없으면 false.\n"
    "- '산책과 휴식에 적합한', '쉬기 좋은' 같은 일반적인 기본 표현만 있으면 water/walkenv/senior 모두 false다.\n"
    "- extra_condition: 위 3가지 외에 추가로 명시된 구체적 공원 정성 요구(예: 그늘, 조용함, 반려견) 원문. 없으면 빈 문자열.\n"
    "예시:\n"
    "- '도보 500m 이내 산책과 휴식에 적합한 공원' -> {\"water\": false, \"walkenv\": false, \"senior\": false, \"extra_condition\": \"\"}\n"
    "- '보행환경이 쾌적하고 주변 편의시설이 가까운 공원까지 걸어서 600m' -> {\"water\": false, \"walkenv\": true, \"senior\": false, \"extra_condition\": \"\"}\n"
    "- '강가 산책로가 있고 노약자가 안전하게 이용할 수 있는 공원' -> {\"water\": true, \"walkenv\": false, \"senior\": true, \"extra_condition\": \"\"}"
)
_HYBRID_QUAL_SCHEMA = {
    "type": "object",
    "properties": {
        "water": {"type": "boolean", "description": "실제 물가(강·하천·호수·연못·수변) 산책/환경 요구 여부"},
        "walkenv": {"type": "boolean", "description": "보행환경·걷기 편한 길·주변 상권/가게/생활편의 요구 여부 (단순 이동거리 '도보/걸어서 Nm' 제외)"},
        "senior": {"type": "boolean", "description": "고령자·노인·어르신·노약자 친화 요구 여부"},
        "extra_condition": {"type": "string", "description": "위 3가지 외의 구체적 공원 정성 요구 원문 (없으면 빈 문자열)"},
    },
    "required": ["water", "walkenv", "senior", "extra_condition"],
    "additionalProperties": False,
}
_GENERIC_EXTRA_PHRASES = {
    "", "없음", "없다", "해당없음", "해당 없음", "none", "null",
    "산책", "휴식", "쉬기 좋은", "쉬기 좋은 곳", "산책과 휴식", "산책과 휴식에 적합한",
    "산책하기 좋은", "산책하기 좋은 곳",
}

DEFAULT_SEMANTIC_CONDITION = (
    "수변 또는 산책로와 휴식공간이 있고 경사가 완만하여 고령자도 쾌적하게 산책하기 적합한 공원이다."
)
_TAG_CLAUSES = (
    ("water", "하천·호수·연못 등 실제 물가를 따라 수변 산책이 가능하고(분수·바닥분수·약수터만 있는 곳은 해당 없음)"),
    ("walkenv", "보행환경과 생활 편의성이 좋으며"),
    ("senior", "고령자가 안전하게 이용하기에"),
)


def build_semantic_condition(tags: list[str] | tuple[str, ...]) -> str:
    """Build the canonical Korean semantic filter condition for a set of qualitative tags.

    Shared by `QueryParser.parse_rule` and `eval/run_eval.py:from_gold_slots` so that
    oracle-slot vs rule-parser comparisons use identical prompt phrasing.
    """
    tag_set = set(tags)
    clauses = [clause for tag, clause in _TAG_CLAUSES if tag in tag_set]
    if not clauses:
        return DEFAULT_SEMANTIC_CONDITION
    return " ".join(clauses) + " 산책 및 휴식에 적합한 공원 환경이다."


class QueryParser:
    """
    Parses a Korean natural-language apartment query into quantitative SQL/spatial
    constraints and a qualitative semantic condition.

    `parse` requires an LLM and validates evidence before compilation.
    `parse_rule` explicitly selects the legacy deterministic comparison parser.
    """

    SYSTEM = SYSTEM
    SCHEMA = SCHEMA

    @staticmethod
    def parse_rule(query: str) -> ParsedQuery:
        pq = ParsedQuery(raw_query=query, parser_source="rule",
                         parse_warnings=["규칙 파서: 제한된 표현만 지원하며 조건 누락 가능"])

        m_gu = _SEOUL_GU_RE.search(query)
        if m_gu:
            pq.district = m_gu.group(0)

        m_price = re.search(r"(\d+(?:\.\d+)?)\s*억", query)
        if m_price:
            pq.max_price_manwon = int(round(float(m_price.group(1)) * 10_000))

        def _meters(m):
            val, unit = float(m.group("v")), m.group("u").lower()
            return val * 1000.0 if unit == "km" else val

        def _mask(text, span):
            a, b = span
            return text[:a] + " " * (b - a) + text[b:]

        # Distances: "공원은 1km" (number after the noun) is bound first, then the hospital
        # ("병원까지 (도보) 500m" / "10km 이내에 대형병원", always straight-line), then
        # "800m 이내에 공원". Matched spans are masked so one number is never used twice,
        # and a walking phrase about the hospital is not applied to the park.
        m_park_after = _PARK_AFTER_RE.search(query)
        masked = _mask(query, m_park_after.span()) if m_park_after else query
        m_hosp = _HOSP_AFTER_RE.search(masked) or _HOSP_BEFORE_RE.search(masked)
        park_text = query
        if m_hosp:
            pq.hospital_max_dist_m = _meters(m_hosp)
            masked = _mask(masked, m_hosp.span())
            park_text = _mask(query, m_hosp.span())
        m_park = m_park_after or _PARK_BEFORE_RE.search(masked)
        if m_park:
            pq.park_max_dist_m = _meters(m_park)

        pq.require_large_hospital = any(k in query for k in ("대형병원", "종합병원", "대학병원"))
        if "병원" not in query:
            # No hospital condition in the query -> no hospital join at all.
            pq.hospital_max_dist_m = None
            pq.require_large_hospital = False

        if "공원" in park_text and looks_like_walking_query(park_text):
            # "공원까지 도보 700m", "도보 700m 이내 공원" -> walking limit; none given -> default.
            m_walk = (re.search(r"공원[^.,]*?(?:도보|걸어서)\s*(?:로\s*)?(\d+(?:\.\d+)?)\s*(km|m)", park_text, re.I)
                      or re.search(r"(?:도보|걸어서)\s*(?:로\s*)?(\d+(?:\.\d+)?)\s*(km|m)[^.,]*?공원", park_text, re.I))
            if m_walk:
                val, unit = float(m_walk.group(1)), m_walk.group(2).lower()
                pq.park_max_walk_m = val * 1000.0 if unit == "km" else val
            elif m_park:
                pq.park_max_walk_m = pq.park_max_dist_m
            else:
                pq.park_max_walk_m = DEFAULT_PARK_MAX_WALK_M
            # Walking distance >= straight-line distance, so the straight-line join is a safe pre-filter.
            pq.park_max_dist_m = pq.park_max_walk_m
            pq.avoid_crossings = wants_no_crossings(park_text)

        pq.semantic_tags = [tag for tag, pattern in
                            (("water", _WATER_CLUE), ("walkenv", _WALKENV_CLUE), ("senior", _SENIOR_CLUE))
                            if pattern.search(query)]
        pq.semantic_condition = build_semantic_condition(pq.semantic_tags)
        return pq

    @classmethod
    def parse_hybrid(cls, query: str, client: LLMClient, model: str) -> ParsedQuery:
        """Hybrid parser: deterministic quantitative slots + LLM qualitative park intent.

        Applies the core `semop` design principle to query parsing itself:
        - Quantitative constraints (district, price, distances, walking/crossings, hospital,
          park presence) are extracted deterministically with zero numeric hallucination.
        - Qualitative park requirements (including unseen Korean synonyms/paraphrases) are
          interpreted by a lightweight structured LLM call ONLY when a park is requested.
        """
        if client is None or not model:
            raise QueryParseError("hybrid 파서에는 client와 model이 필요합니다.")

        pq = cls.parse_rule(query)
        pq.parser_source = "hybrid"
        pq.parse_warnings = []

        # Quantitative-only queries (e.g., C5_no_park) skip park filters and LLM calls entirely.
        has_park_signal = (
            bool(_PARK_MENTION_RE.search(query))
            or bool(_PARK_AFTER_RE.search(query))
            or bool(_PARK_BEFORE_RE.search(query))
        )
        if _NO_PARK_RE.search(query) or not has_park_signal:
            pq.park_required = False
            pq.park_max_walk_m = None
            pq.avoid_crossings = False
            pq.semantic_tags = []
            pq.semantic_condition = DEFAULT_SEMANTIC_CONDITION
            return pq

        prompt = f"다음 아파트 추천 질의에서 공원에 대한 정성적 요구사항을 분류하라:\n{query}"
        with client.tracker.scope("query_parse"):
            response = client.chat(
                prompt,
                model=model,
                system=_HYBRID_QUAL_SYSTEM,
                schema=_HYBRID_QUAL_SCHEMA,
                num_predict=128,
            )
        data = response.data
        if not isinstance(data, dict):
            raise QueryParseError("정성 조건 분류 응답을 JSON으로 해석하지 못했습니다.")

        tags = [t for t in ("water", "walkenv", "senior") if bool(data.get(t))]
        pq.semantic_tags = tags
        base_cond = build_semantic_condition(tags)
        extra = str(data.get("extra_condition") or "").strip()
        if extra and extra.lower() not in _GENERIC_EXTRA_PHRASES and extra in query:
            pq.semantic_condition = f"{base_cond} 추가 요구: {extra}"
        else:
            pq.semantic_condition = base_cond
        return pq

    def parse(self, query: str, client: LLMClient | None = None,
              model: str | None = None, *, strategy: str = "grounded") -> ParsedQuery:
        if client is None or not model:
            raise QueryParseError("LLM 파서에는 client와 model이 필요합니다. 규칙 비교는 parse_rule을 사용하세요.")
        if strategy == "hybrid":
            return self.parse_hybrid(query, client=client, model=model)
        if strategy not in ("extract", "grounded"):
            raise QueryParseError("알 수 없는 파싱 방식: " + strategy)
        schema = self.SCHEMA
        system = self.SYSTEM
        if strategy == "grounded":
            from .query_grounding import grounded_schema, GROUNDING_INSTRUCTION
            schema = grounded_schema(query)
            system += GROUNDING_INSTRUCTION
        errors = []
        previous = None
        for attempt in range(2):
            prompt = f"다음 아파트 질의를 구조화하라:\n{query}"
            if errors:
                prompt += "\n이전 추출 JSON: " + str(previous)
                prompt += "\n수정할 오류: " + errors[-1] + "\n원문에 근거하여 전체 JSON을 다시 출력하라."
            try:
                with client.tracker.scope("query_parse"):
                    response = client.chat(prompt, model=model, system=system,
                                           schema=schema, num_predict=1536)
                previous = response.text
                data = response.data
                ignored = []
                if strategy == "grounded" and isinstance(data, dict):
                    data = dict(data)
                    ignored = data.pop("ignored", None)
                    if not isinstance(ignored, list) or any(not isinstance(t, str) or not t.strip() or t not in query for t in ignored):
                        raise QueryParseError("무관 조건의 원문 근거 오류")
                intent = validate_intent(data, query, SEOUL_DISTRICTS)
                intent.ignored = ignored
                result = compile_intent(intent, query)
                result.parser_source = strategy
                result.parse_warnings = errors
                return result
            except UnsupportedQueryError:
                raise
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(str(exc))
        raise QueryParseError("질의 해석 실패: " + errors[-1])


# ---------------------------------------------------------------------------
# Domain Semantic Operators (Proposal Section 3.2)
# ---------------------------------------------------------------------------
PARK_FIELDS: list[Field] = [
    Field("has_water", "boolean",
          "하천, 한강, 호수, 연못, 저수지, 실개천, 계곡, 수변 산책로 등 실제 물가(수변 공간)가 있는지 여부. "
          "분수, 바닥분수, 약수터, 물놀이장, 인공 수경시설만 있으면 false"),
    Field("has_walking_trail", "boolean", "산책로, 보행로, 둘레길, 데크길, 순환로, 숲길 등 걷기 좋은 길이 있는지 여부 (폐쇄/공사중이면 false)"),
    Field("has_rest_area", "boolean", "벤치, 정자, 쉼터, 광장, 잔디마당, 휴게/편의시설 등 휴식 공간이 있는지 여부"),
    Field(
        "slope_level", "string",
        "지형·경사 수준: 산악·등산로·해발고도/정상/급경사/암반 계단 위주면 '급경사', 구릉·야산·언덕·완만한 숲길이면 '완만', 하천/한강/호수변·도심 평지·광장형이면 '평지', 판단 근거가 전혀 없으면 '정보없음'",
        enum=["평지", "완만", "급경사", "정보없음"],
    ),
    Field(
        "senior_friendly", "boolean",
        "급경사 등산·공사 폐쇄가 아니며 평탄/완만한 산책로·광장·쉼터·무장애 시설 등이 있어 고령자도 안전하게 산책·휴식할 수 있는지 여부",
    ),
]

DEFAULT_PARK_TEMPLATE = "공원명: {name}\n설명: {description}\n주요시설: {facilities}"
DEFAULT_SUITABILITY_TEMPLATE = (
    "공원명: {name}\n설명: {description}\n주요시설: {facilities}\n"
    "추출속성: 수변={has_water}, 산책로={has_walking_trail}, 쉼터={has_rest_area}, "
    "경사={slope_level}, 고령자친화={senior_friendly}"
)


class SemParkFeatureExtract(SemExtract):
    """Domain preset of `SemExtract` for urban park descriptions (proposal 3.2)."""
    name = "SemParkFeatureExtract"

    def __init__(self, client: LLMClient, model: str,
                 template: str = DEFAULT_PARK_TEMPLATE,
                 fields: list[Field] | None = None,
                 dedup: bool = True, batch_size: int = 1, max_workers: int = 4,
                 output_prefix: str = ""):
        super().__init__(
            client=client,
            model=model,
            template=template,
            fields=fields or PARK_FIELDS,
            dedup=dedup,
            batch_size=batch_size,
            max_workers=max_workers,
            instruction="다음 도시공원 소개와 시설 설명을 읽고, 부정 표현(불가/폐쇄/없음/부적합 등)을 정확히 구분하여 아래 속성을 추출하라.",
            output_prefix=output_prefix,
        )


class SemSuitabilityFilter(SemFilter):
    """Domain preset of `SemFilter` for qualitative walking/living suitability (proposal 3.2)."""
    name = "SemSuitabilityFilter"

    def __init__(self, client: LLMClient, model: str, condition: str,
                 template: str = DEFAULT_SUITABILITY_TEMPLATE,
                 cascade_model: str | None = None, lo: float = 0.2, hi: float = 0.9,
                 dedup: bool = True, max_workers: int = 4, keep_all: bool = False,
                 prefix: str = "sem_"):
        super().__init__(
            client=client,
            model=model,
            condition=condition,
            template=template,
            cascade_model=cascade_model,
            lo=lo,
            hi=hi,
            dedup=dedup,
            max_workers=max_workers,
            keep_all=keep_all,
            prefix=prefix,
        )


# ---------------------------------------------------------------------------
# Proposal Comparison Pipelines (Section 4.1)
# ---------------------------------------------------------------------------
def _add_park_join(p: Pipeline, pq: ParsedQuery, apt_step: str, parks_step: str,
                   walking_data_dir=None) -> str:
    """Straight-line SpatialJoin, plus a walking-network re-check for walking queries."""
    p.add(
        "join_parks",
        lambda ctx: SpatialJoin(pq.park_max_dist_m, right_prefix="park_").run(ctx[apt_step], ctx[parks_step]),
        inputs=[apt_step, parks_step],
    )
    if pq.park_max_walk_m is None:
        return "join_parks"

    def _walk(ctx):
        data_dir = walking_data_dir or ctx["apartments"].attrs.get("semop_data_dir")
        return WalkingParkFilter(data_dir, pq.park_max_walk_m, pq.avoid_crossings).run(ctx["join_parks"])

    p.add("walk_filter_parks", _walk, inputs=["join_parks"])
    return "walk_filter_parks"


def _apt_where_clause(pq: ParsedQuery) -> str:
    clauses = []
    if pq.district:
        safe_gu = pq.district.replace("'", "''")
        clauses.append(f"district = '{safe_gu}'")
    if pq.max_price_manwon is not None:
        clauses.append(f"price_manwon <= {int(pq.max_price_manwon)}")
    return " AND ".join(clauses) if clauses else "1 = 1"


def _add_hospital_steps(p: Pipeline, pq: ParsedQuery, apt_step: str) -> str:
    if pq.hospital_max_dist_m is None:
        return apt_step
    if pq.require_large_hospital:
        p.add(
            "sql_hospitals",
            lambda ctx: SQLFilter("is_large = true").run(ctx["hospitals"]),
            inputs="hospitals",
        )
        hosp_src = "sql_hospitals"
    else:
        hosp_src = "hospitals"

    p.add(
        "join_hospitals",
        lambda ctx, a=apt_step, h=hosp_src: SpatialJoin(
            pq.hospital_max_dist_m, right_prefix="hosp_"
        ).run(ctx[a], ctx[h]),
        inputs=[apt_step, hosp_src],
    )
    p.add(
        "agg_hospitals",
        lambda ctx: GroupAgg(
            by=["apt_id", "apt_name", "district", "price_manwon", "area_m2", "lat", "lon"],
            aggs={
                "min_hosp_dist_m": ("dist_m", "min"),
                "hosp_count": ("hosp_hosp_id", "count"),
            },
        ).run(ctx["join_hospitals"]),
        inputs="join_hospitals",
    )
    return "agg_hospitals"


def _add_final_rank_steps(p: Pipeline, park_join_step: str, top_k: int = 10) -> None:
    def _agg_apts(ctx):
        df = ctx[park_join_step]
        aggs = {
            "suitable_parks": ("park_park_id", "nunique"),
            "min_park_dist_m": ("dist_m", "min"),
            "water_parks": ("park_has_water", "sum"),
            "senior_parks": ("park_senior_friendly", "sum"),
        }
        if "min_hosp_dist_m" in df.columns:
            aggs["min_hosp_dist_m"] = ("min_hosp_dist_m", "min")
        return GroupAgg(
            by=["apt_id", "apt_name", "district", "price_manwon", "area_m2"],
            aggs=aggs,
        ).run(df)

    p.add("agg_apartments", _agg_apts, inputs=park_join_step)
    p.add(
        "score_rank",
        lambda ctx: ScoreRank(
            weights={
                "suitable_parks": 0.35,
                "water_parks": 0.20,
                "senior_parks": 0.20,
                "min_park_dist_m": -0.15,
                "price_manwon": -0.10,
            },
            k=top_k,
        ).run(ctx["agg_apartments"]),
        inputs="agg_apartments",
    )


def _quantitative_only(pq, name, top_k, tracker):
    p = Pipeline(name, tracker=tracker)
    p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
          inputs="apartments")
    ready = _add_hospital_steps(p, pq, "sql_apartments")
    p.add("agg_apartments", lambda ctx: ctx[ready].copy(), inputs=ready)
    p.add("score_rank", lambda ctx: ScoreRank(weights={"price_manwon": -1.0}, k=top_k).run(ctx["agg_apartments"]),
          inputs="agg_apartments")
    return p


def build_baseline1_keyword(pq: ParsedQuery, top_k: int = 10,
                            tracker: CostTracker = TRACKER, walking_data_dir=None) -> Pipeline:
    """Baseline 1: SQL + SpatialJoin + deterministic keyword extraction & filter (0 LLM calls)."""
    if not pq.park_required:
        return _quantitative_only(pq, "Baseline1_Keyword", top_k, tracker)
    p = Pipeline("Baseline1_Keyword", tracker=tracker)
    p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
          inputs="apartments")
    apt_ready = _add_hospital_steps(p, pq, "sql_apartments")
    joined = _add_park_join(p, pq, apt_ready, "parks", walking_data_dir)
    p.add(
        "kw_extract",
        lambda ctx: KeywordExtract(
            columns=["park_name", "park_description", "park_facilities"],
            bool_rules={
                "park_has_water": ["하천", "수변", "연못", "호수", "분수", "도림천"],
                "park_has_walking_trail": ["산책로", "보행로", "둘레길", "데크길", "트랙"],
                "park_has_rest_area": ["벤치", "정자", "쉼터", "휴게"],
                "park_senior_friendly": ["무장애", "평지", "완만", "고령자", "유모차"],
            },
            enum_rules={
                "park_slope_level": ("정보없음", [
                    ("급경사", ["급경사", "가파른", "계단"]),
                    ("평지", ["평지", "평탄"]),
                    ("완만", ["완만", "무장애"]),
                ])
            },
        ).run(ctx[joined]),
        inputs=joined,
    )
    p.add(
        "kw_filter",
        lambda ctx: KeywordFilter(
            columns=["park_name", "park_description", "park_facilities"],
            keywords=["산책로", "수변", "보행로", "쉼터", "데크길"],
            mode="any",
        ).run(ctx["kw_extract"]),
        inputs="kw_extract",
    )
    _add_final_rank_steps(p, "kw_filter", top_k=top_k)
    return p


def build_baseline2_unoptimized(pq: ParsedQuery, client: LLMClient, model: str,
                                top_k: int = 10, max_workers: int = 4,
                                tracker: CostTracker = TRACKER, walking_data_dir=None) -> Pipeline:
    """
    Baseline 2 (Unoptimized): runs SemParkFeatureExtract and SemSuitabilityFilter
    across ALL parks BEFORE SQL/Spatial filter pushdown (dedup=False, batch_size=1, no cascade).
    """
    if not pq.park_required:
        return _quantitative_only(pq, "Baseline2_Unoptimized", top_k, tracker)
    p = Pipeline("Baseline2_Unoptimized", tracker=tracker)
    p.add(
        "sem_extract_all_parks",
        lambda ctx: SemParkFeatureExtract(
            client, model=model, dedup=False, batch_size=1, max_workers=max_workers
        ).run(ctx["parks"]),
        semantic=True,
        inputs="parks",
    )
    p.add(
        "sem_filter_all_parks",
        lambda ctx: SemSuitabilityFilter(
            client, model=model, condition=pq.semantic_condition,
            dedup=False, max_workers=max_workers,
        ).run(ctx["sem_extract_all_parks"]),
        semantic=True,
        inputs="sem_extract_all_parks",
    )
    p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
          inputs="apartments")
    apt_ready = _add_hospital_steps(p, pq, "sql_apartments")
    joined = _add_park_join(p, pq, apt_ready, "sem_filter_all_parks", walking_data_dir)
    _add_final_rank_steps(p, joined, top_k=top_k)
    return p


def build_optimized(pq: ParsedQuery, client: LLMClient, model: str,
                    cascade_model: str | None = None, lo: float = 0.2, hi: float = 0.9,
                    batch_size: int = 1, max_workers: int = 4, top_k: int = 10,
                    with_summary: bool = False, summary_model: str | None = None,
                    tracker: CostTracker = TRACKER, walking_data_dir=None) -> Pipeline:
    """
    Optimized pipeline (Proposal 4.1 + Assignment R4):
      1) SQLFilter + SpatialJoin pushdown BEFORE any LLM call
      2) SemParkFeatureExtract with dedup=True (and optional batch_size > 1)
      3) SemSuitabilityFilter with dedup=True and optional model cascade
      4) GroupAgg + ScoreRank (+ optional SemAgg recommendation summary)
    """
    if not pq.park_required:
        return _quantitative_only(pq, "Optimized_Pushdown", top_k, tracker)
    p = Pipeline("Optimized_Pushdown", tracker=tracker)
    p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
          inputs="apartments")
    apt_ready = _add_hospital_steps(p, pq, "sql_apartments")
    joined = _add_park_join(p, pq, apt_ready, "parks", walking_data_dir)

    park_template = "공원명: {park_name}\n설명: {park_description}\n주요시설: {park_facilities}"
    suitability_template = (
        "공원명: {park_name}\n설명: {park_description}\n주요시설: {park_facilities}\n"
        "추출속성: 수변={park_has_water}, 산책로={park_has_walking_trail}, 쉼터={park_has_rest_area}, "
        "경사={park_slope_level}, 고령자친화={park_senior_friendly}"
    )

    p.add(
        "sem_extract_matched_parks",
        lambda ctx: SemParkFeatureExtract(
            client, model=model, template=park_template, fields=PARK_FIELDS,
            dedup=True, batch_size=batch_size, max_workers=max_workers,
            output_prefix="park_",
        ).run(ctx[joined]),
        semantic=True,
        inputs=joined,
    )
    p.add(
        "sem_filter_matched_parks",
        lambda ctx: SemSuitabilityFilter(
            client, model=model, condition=pq.semantic_condition,
            template=suitability_template,
            cascade_model=cascade_model, lo=lo, hi=hi,
            dedup=True, max_workers=max_workers,
        ).run(ctx["sem_extract_matched_parks"]),
        semantic=True,
        inputs="sem_extract_matched_parks",
    )
    _add_final_rank_steps(p, "sem_filter_matched_parks", top_k=top_k)

    if with_summary:
        def _run_summary(ctx):
            rank_df = ctx["score_rank"].copy()
            if "price_manwon" in rank_df.columns:
                rank_df["price_eok"] = (rank_df["price_manwon"] / 10_000.0).round(2)
            has_hosp = "min_hosp_dist_m" in rank_df.columns
            hosp_label = "최근접대형병원" if pq.require_large_hospital else "최근접병원"
            hosp_part = f", {hosp_label}={{min_hosp_dist_m}}m" if has_hosp else ""
            access = "공원/병원 접근성" if has_hosp else "공원 접근성(병원은 언급하지 말 것)"
            tpl = (
                "아파트={apt_name} ({district}), 가격={price_eok}억원, "
                "적합공원={suitable_parks}개 (수변={water_parks}, 고령자친화={senior_parks}), "
                f"최근접공원={{min_park_dist_m}}m{hosp_part}, 점수={{score}}"
            )
            return SemAgg(
                client,
                model=summary_model or cascade_model or model,
                instruction=f"추천된 상위 아파트들의 가격(억원), {access}, 수변·고령자 친화 공원 특징을 비교해 3문장 이내로 추천 요약을 작성하라.",
                template=tpl,
            ).run(rank_df)

        p.add("sem_summary", _run_summary, semantic=True, inputs="score_rank")
    return p


def build_baseline_rag(pq: ParsedQuery, client: LLMClient, model: str,
                       embed_model: str | None = None, top_k_retrieve: int = 20,
                       pushdown: bool = False, top_k: int = 10,
                       tracker: CostTracker = TRACKER) -> Pipeline:
    """
    RAG Baseline (Assignment Section 2.2):
      - `pushdown=False` (Global RAG): retrieves `top_k_retrieve` parks across ALL parks
        via vector similarity, filters them in ONE LLM call, then joins with apartments.
      - `pushdown=True` (Pushdown RAG): filters/joins apartments first, then retrieves
        `top_k_retrieve` unique nearby parks and judges them in ONE LLM call.

    Because RAG produces no per-row structured attributes (`has_water`, `senior_friendly`),
    those bonus columns default to 0 during ranking.
    """
    name = f"Baseline_RAG_{'Pushdown' if pushdown else 'Global'}_k{top_k_retrieve}"
    if not pq.park_required:
        return _quantitative_only(pq, name, top_k, tracker)
    p = Pipeline(name, tracker=tracker)

    def _add_zero_attrs(df):
        out = df.copy()
        if "park_has_water" not in out.columns:
            out["park_has_water"] = 0
        if "park_senior_friendly" not in out.columns:
            out["park_senior_friendly"] = 0
        return out

    if not pushdown:
        p.add(
            "rag_filter_all_parks",
            lambda ctx: RAGFilter(
                client, model=model, condition=pq.semantic_condition,
                template=DEFAULT_PARK_TEMPLATE,
                top_k=top_k_retrieve, embed_model=embed_model,
            ).run(ctx["parks"]),
            semantic=True,
            inputs="parks",
        )
        p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
              inputs="apartments")
        apt_ready = _add_hospital_steps(p, pq, "sql_apartments")
        p.add(
            "join_parks",
            lambda ctx: _add_zero_attrs(
                SpatialJoin(pq.park_max_dist_m, right_prefix="park_").run(
                    ctx[apt_ready], ctx["rag_filter_all_parks"]
                )
            ),
            inputs=[apt_ready, "rag_filter_all_parks"],
        )
        _add_final_rank_steps(p, "join_parks", top_k=top_k)
    else:
        p.add("sql_apartments", lambda ctx: SQLFilter(_apt_where_clause(pq)).run(ctx["apartments"]),
              inputs="apartments")
        apt_ready = _add_hospital_steps(p, pq, "sql_apartments")
        p.add(
            "join_parks",
            lambda ctx: SpatialJoin(pq.park_max_dist_m, right_prefix="park_").run(ctx[apt_ready], ctx["parks"]),
            inputs=[apt_ready, "parks"],
        )

        def _rag_on_unique_parks(ctx):
            jp = ctx["join_parks"]
            if len(jp) == 0:
                return _add_zero_attrs(jp)
            uniq_parks = jp[["park_park_id", "park_name", "park_description", "park_facilities"]].drop_duplicates(
                subset=["park_park_id"]
            ).reset_index(drop=True)
            matched_parks = RAGFilter(
                client, model=model, condition=pq.semantic_condition,
                template="공원명: {park_name}\n설명: {park_description}\n주요시설: {park_facilities}",
                top_k=top_k_retrieve, embed_model=embed_model,
            ).run(uniq_parks)
            keep_ids = set(matched_parks["park_park_id"])
            return _add_zero_attrs(jp[jp["park_park_id"].isin(keep_ids)].reset_index(drop=True))

        p.add("rag_filter_matched_parks", _rag_on_unique_parks, semantic=True, inputs="join_parks")
        _add_final_rank_steps(p, "rag_filter_matched_parks", top_k=top_k)

    return p
