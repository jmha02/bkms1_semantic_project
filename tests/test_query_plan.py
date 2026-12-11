from copy import deepcopy
import json

import pytest

from semop import CostTracker, LLMResponse, QueryParser, build_optimized
from semop.query_plan import QueryParseError, compile_intent, distance_m, price_manwon, validate_intent
from semop.sample_data import SEOUL_DISTRICTS, make_sample_dataset


def facility(evidence, distance=None, mode='straight', **extra):
    return dict(evidence=evidence, distance_text=distance, mode=mode,
                large=False, avoid_crossings=False) | extra


def payload(**extra):
    return dict(district=None, price_text=None, park=None, hospital=None,
                semantics=[], unsupported=[]) | extra


class PlannerClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.tracker = CostTracker()
        self.prompts = []

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        data = next(self.responses)
        if isinstance(data, dict) and 'ignored' in kwargs.get('schema', {}).get('properties', {}):
            data = {'ignored': [], **data}
        return LLMResponse(json.dumps(data, ensure_ascii=False), data, 10, 10, .01, False)


def parse(query, data):
    return compile_intent(validate_intent(data, query, SEOUL_DISTRICTS), query)


@pytest.mark.parametrize('text,expected', [('3km', 3000), ('3킬로미터', 3000), ('800 미터', 800), ('1.2KM', 1200)])
def test_distances(text, expected):
    assert distance_m(text) == expected


@pytest.mark.parametrize('text,expected', [('10억 5천만원', 105000), ('10.5억 원', 105000), ('5천만원', 5000), ('8,000만원', 8000)])
def test_prices(text, expected):
    assert price_manwon(text) == expected


@pytest.mark.parametrize('text', ['-3km', '0m', 'nanm', '3~5km', '도보 10분'])
def test_invalid_distances(text):
    with pytest.raises(QueryParseError):
        distance_m(text)


def test_explicit_clauses_and_no_invented_conditions():
    query = '관악구 10억 5천만원 이하, 공원까지는 도보 800미터, 병원까지는 3킬로미터'
    data = payload(district='관악구', price_text='10억 5천만원',
                   park=facility('공원까지는 도보 800미터', '800미터', 'walk'),
                   hospital=facility('병원까지는 3킬로미터', '3킬로미터'))
    client = PlannerClient(data)
    result = QueryParser().parse(query, client, 'planner')
    assert result.max_price_manwon == 105000
    assert result.park_max_walk_m == 800
    assert result.hospital_max_dist_m == 3000
    assert not result.require_large_hospital
    assert result.defaults_applied == {}
    assert '고령' not in result.semantic_condition
    assert len(client.prompts) == 1  # Walking queries also reach the model.


def test_absence_and_irrelevance_are_not_exclusion():
    result = parse('병원은 필요 없고 관악구 10억 이하 아파트',
                   payload(district='관악구', price_text='10억'))
    assert result.hospital_max_dist_m is None
    assert not result.park_required
    assert result.defaults_applied == {}


def test_defaults_are_only_for_requested_facilities():
    result = parse('공원이 가까운 아파트', payload(park=facility('공원이 가까운')))
    assert result.defaults_applied == {'park_distance_m': 500}
    assert result.hospital_max_dist_m is None


def test_semantic_original_is_preserved_and_not_expanded():
    query = '수변은 필요 없고 그늘이 많고 걷기 좋은 공원'
    semantics = [dict(text=t, evidence=t, kind='required', tag=tag)
                 for t, tag in [('그늘이 많고', None), ('걷기 좋은', 'walkenv')]]
    result = parse(query, payload(park=facility(query), semantics=semantics))
    assert '그늘이 많고' in result.semantic_condition
    assert '걷기 좋은' in result.semantic_condition
    assert '생활 편의' not in result.semantic_condition
    assert '수변' not in result.semantic_condition
    assert result.semantic_tags == ['walkenv']


def test_negative_condition_keeps_polarity():
    text = '수변이 없는 공원'
    result = parse(text, payload(park=facility(text), semantics=[
        dict(text='수변이 없는', evidence='수변이 없는', kind='excluded', tag='water')]))
    assert '수변이 없는' in result.semantic_condition
    assert result.semantic_tags == []


@pytest.mark.parametrize('change', [
    {'mode': 'walk'}, {'large': 'false'}, {'distance_text': '5km'},
])
def test_invalid_hospital_plan_is_rejected(change):
    data = payload(hospital=facility('병원 3km', '3km') | change)
    with pytest.raises(QueryParseError):
        parse('병원 3km', data)


def test_no_silent_rule_fallback_and_validation_retry():
    good = payload(hospital=facility('병원까지는 3km', '3km'))
    bad = deepcopy(good)
    bad['hospital']['distance_text'] = '10km'
    client = PlannerClient(bad, good)
    result = QueryParser().parse('병원까지는 3km', client, 'planner')
    assert result.hospital_max_dist_m == 3000
    assert result.parse_warnings
    assert len(client.prompts) == 2
    with pytest.raises(QueryParseError):
        QueryParser().parse('병원까지는 3km', PlannerClient(bad, bad), 'planner')


@pytest.mark.parametrize('data', [payload(unsupported=['공원 없는']),
    payload(park=facility('그늘이 있으면 좋은 공원'), semantics=[
        dict(text='그늘이 있으면 좋은', evidence='그늘이 있으면 좋은', kind='preferred', tag=None)])])
def test_unsupported_constraints_are_explicit(data):
    with pytest.raises(QueryParseError):
        parse('공원 없는 또는 그늘이 있으면 좋은 공원', data)


def test_quantitative_only_skips_park_operators():
    query = parse('관악구 10억 이하', payload(district='관악구', price_text='10억'))
    sample = make_sample_dataset()
    tracker = CostTracker()
    pipeline = build_optimized(query, PlannerClient(), 'unused', tracker=tracker)
    result = pipeline.run(dict(apartments=sample.apartments, parks=sample.parks,
                               hospitals=sample.hospitals), verbose=False)
    expected = set(sample.apartments.loc[(sample.apartments.district == '관악구') &
                                       (sample.apartments.price_manwon <= 100000), 'apt_id'])
    assert set(result['agg_apartments'].apt_id) == expected
    assert 'join_parks' not in result
    assert not tracker.records


def test_structured_evaluation_and_gold_round_trip(monkeypatch):
    import csv
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'eval'))
    from run_eval import from_gold_slots, parsed_slots
    with (root / 'eval/queries.csv').open(encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            slots = json.loads(row['slots'])
            assert parsed_slots(from_gold_slots(slots, row['query'])) == (slots | {'tags': sorted(slots['tags'])})
    # Evaluation uses the structured tag, not keywords in generated prose.
    result = parse('물가를 걷는 공원', payload(park=facility('물가를 걷는 공원'), semantics=[
        dict(text='물가를 걷는', evidence='물가를 걷는', kind='required', tag='water')]))
    assert '수변' not in result.semantic_condition
    assert parsed_slots(result)['tags'] == ['water']


def test_evaluation_records_parser_failure_and_continues(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'eval'))
    from run_eval import run_one
    slots = dict(district=None, max_price_manwon=None, park=None, hospital=None, tags=[])
    row = dict(qid='bad', group='bad', form='A', category='C5_no_park', split='dev',
               query='아파트', slots=json.dumps(slots))
    gold = dict(gold_apts=[], candidate_parks=[], positive_parks=[])
    args = SimpleNamespace(mock=True, parser='llm', small_model='planner', data_dir=None)
    result = run_one('Optimized_Pushdown', row, gold, {}, PlannerClient(None, None), args)
    assert result['parser_error']
    assert not result['parse_ok']
    assert result['error']
    assert result['pred_apts'] == []
    assert result['f1'] == 0.0
    assert not result['exact_match']


@pytest.mark.parametrize('query,data', [
    ('관악구 10억 이하 공원 800m 병원 3km', payload()),
    ('10억 5천만원 이하', payload(price_text='10억')),
    ('관악구 또는 마포구', payload(district='관악구')),
    ('공원 800m 병원 3km', payload(hospital=facility('공원 800m', '800m'))),
    ('공원까지 800m', payload(park=facility('공원까지 800m'))),
])
def test_omitted_and_misbound_quantities_rejected(query, data):
    with pytest.raises(QueryParseError):
        parse(query, data)


@pytest.mark.parametrize('text,expected', [('10억 이하', 100000), ('10억 5천만원 이하', 105000)])
def test_copied_upper_bound_clause_is_valid(text, expected):
    assert price_manwon(text) == expected


def test_coverage_accepts_complete_quantities():
    query = '공원까지 800m 이내, 병원까지 3km 이내, 10억 5000만원 이하'
    result = parse(query, payload(price_text='10억 5000만원 이하',
        park=facility('공원까지 800m 이내', '800m 이내'),
        hospital=facility('병원까지 3km 이내', '3km 이내')))
    assert result.max_price_manwon == 105000
    assert result.hospital_max_dist_m == 3000


@pytest.mark.parametrize('query,data', [
    ('횡단보도 없이 공원까지 도보 700m', payload(park=facility('횡단보도 없이 공원까지 도보 700m', '700m', 'walk'))),
    ('종합병원까지 3km', payload(hospital=facility('종합병원까지 3km', '3km'))),
    ('공원 500m', payload(park=facility('공원 500m','500m'), semantics=[
        dict(text='500m', evidence='500m', kind='required', tag=None)])),
])
def test_real_model_field_omissions_rejected(query, data):
    with pytest.raises(QueryParseError):
        parse(query, data)



def test_source_grammar_separates_facilities_and_quantities():
    from semop.query_grounding import grounded_schema
    query = '관악구 10억 5천만원 이하, 그늘이 풍부한 공원까지 800m, 병원까지 3km'
    schema = grounded_schema(query)
    props = schema['properties']
    assert props['price_text']['enum'] == ['10억 5천만원', None]
    park = props['park']['anyOf'][0]['properties']
    hospital = props['hospital']['anyOf'][0]['properties']
    assert park is not hospital
    assert all('공원' in t and t in query for t in park['evidence']['enum'])
    assert all('병원' in t and t in query for t in hospital['evidence']['enum'])
    assert '서울' not in props['district']['enum']
    assert '그늘이 풍부한' in props['semantics']['items']['properties']['text']['enum']
    assert all(t in query for t in props['semantics']['items']['properties']['text']['enum'])
    assert '10억' not in props['price_text']['enum']


def test_grounded_parser_preserves_ignored_conditions():
    query = '관악구 10억 이하 아파트, 병원은 필요 없어'
    data = payload(district='관악구', price_text='10억') | {'ignored':['병원은 필요 없어']}
    parsed = QueryParser().parse(query, PlannerClient(data), 'planner')
    assert parsed.parser_source == 'grounded'
    assert parsed.intent.ignored == ['병원은 필요 없어']
    assert parsed.hospital_max_dist_m is None
    assert not parsed.park_required


@pytest.mark.parametrize('query', ['', '단어 ' * 81])
def test_source_grammar_has_size_bound(query):
    from semop.query_grounding import grounded_schema
    with pytest.raises(QueryParseError):
        grounded_schema(query)


@pytest.mark.parametrize('query,data', [
    ('공원까지 도보 300m 이상', payload(park=facility('공원까지 도보 300m 이상','300m','walk'))),
    ('10억 이상 아파트', payload(price_text='10억')),
])
def test_lower_bound_cannot_be_executed_as_upper_bound(query,data):
    with pytest.raises(QueryParseError,match='지원하지 않는 조건'):
        parse(query,data)


def test_error_taxonomy_handles_missing_parser_error_and_supported_no_park(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'eval'))
    from analyze_eval import error_type
    base = dict(error=None, parser_error=float('nan'), exact_match=True,
                category='C5_no_park', parse_ok=True, park_fp=0, park_fn=0)
    assert error_type(base) == 'correct'
    assert error_type(base | dict(exact_match=False)) == 'other'
    assert error_type(base | dict(error='failed', parser_error='bad parse', exact_match=False)) == 'parse_error'


def test_two_failed_empty_outputs_are_not_paraphrase_success(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'eval'))
    from analyze_eval import successful_pair_agrees
    failed = dict(error='parse failed', pred_apts=[])
    valid_empty = dict(error=None, pred_apts=[])
    assert not successful_pair_agrees([failed, failed])
    assert not successful_pair_agrees([failed, valid_empty])
    assert successful_pair_agrees([valid_empty, valid_empty])
    assert successful_pair_agrees([dict(error=None, pred_apts=['A','B']), dict(error=None, pred_apts=['B','A'])])
