"""Build a source-specific output grammar: values must exist in the input."""
from copy import deepcopy
import re

from .query_plan import QueryParseError, SCHEMA, _PRICE_LITERAL, _DISTANCE_LITERAL
from .sample_data import SEOUL_DISTRICTS


def grounded_schema(query):
    spans = [match.span() for match in re.finditer(r'\S+', query)]
    if not spans or len(spans) > 80 or len(query) > 4000:
        raise QueryParseError('질의는 비어 있지 않은 80어절/4000자 이내여야 합니다')
    excerpts = sorted({query[start[0]:end[1]]
                       for i, start in enumerate(spans) for end in spans[i:]})
    qualities = [text for text in excerpts
                 if not _PRICE_LITERAL.search(text) and not _DISTANCE_LITERAL.search(text)]
    schema = deepcopy(SCHEMA)
    properties = schema['properties']
    properties['district'] = {'enum': [name for name in SEOUL_DISTRICTS if name in query] + [None]}
    properties['price_text'] = {
        'enum': list(dict.fromkeys(match[0] for match in _PRICE_LITERAL.finditer(query))) + [None]}
    distances = list(dict.fromkeys(match[0] for match in _DISTANCE_LITERAL.finditer(query))) + [None]
    for name, word in [('park', '공원'), ('hospital', '병원')]:
        # The static schema shares its facility definition. Break that alias
        # before setting separate park/hospital evidence choices.
        properties[name]['anyOf'][0] = deepcopy(properties[name]['anyOf'][0])
        facility = properties[name]['anyOf'][0]['properties']
        facility['distance_text'] = {'enum': distances}
        facility['evidence'] = {'enum': [text for text in excerpts if word in text] or ['']}
    semantics = properties['semantics']['items']['properties']
    semantics['text'] = {'enum': qualities or ['']}
    semantics['evidence'] = {'enum': qualities or ['']}
    properties['unsupported']['items'] = {'enum': excerpts or ['']}
    properties['ignored'] = {'type': 'array', 'items': {'enum': excerpts or ['']}}
    schema['required'].append('ignored')
    return schema


GROUNDING_INSTRUCTION = """
출력 값은 원문 구절만 선택할 수 있다. 원문에 '있고'라고 쓰였으면 '있는'으로 바꾸지 마라.
추가 필드 ignored에는 '상관없어/필요 없어' 등 무관한 원문 조건을 기록하라.
ignored의 내용은 실행 조건도 unsupported도 아니다. 병원/공원을 모두 원치 않으면 둘 다 null이다.
'의원 말고 대형병원'은 대형병원 선택이지 미지원 조건이 아니다.
무관한 수변 조건이 있어도 나머지 공원 속성 요구는 그대로 추출하라.
가격과 거리 필드에는 허용된 원문 수량만 선택한다. 정성 조건에는 수량을 포함하지 마라.
"""
