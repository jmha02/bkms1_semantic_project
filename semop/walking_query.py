"""Detect pedestrian-network clues (도보, 걸어서, 횡단보도, 보행망 ...) in a Korean query.

The recommendation pipelines use this to decide whether the apartment–park pairs
from the straight-line join must be re-checked on the Seoul walking network.
"""
from __future__ import annotations

import re
import unicodedata

# General park-description words such as 산책로 and 보행환경 stay with the semantic
# park filter; only explicit walking-distance / network clues trigger routing.
_WALKING = re.compile(
    r"보행망|보행\s*(?:링크|노드|네트워크|도로|경로|거리)|"
    r"도보|걸어서|걸어갈|걸어가|횡단보도|보행로|보행길|걷는\s*거리"
)
# "횡단보도 없이 / 건너지 않고 / 피해서 ..." -> avoid links flagged as crosswalks.
_AVOID = re.compile(
    r"횡단보도(?:를|가|는|도)?\s*(?:하나도\s*|한\s*번도\s*|한\s*곳도\s*)?"
    r"(?:없|없어|없는|없이|제외|배제|빼|피하|피한|피해|미포함|0\s*(?:개|회|번)|"
    r"(?:건너|거치|지나|통과하|이용하|포함하)지\s*(?:않|말)|안\s*(?:건너|지나|거치))"
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def looks_like_walking_query(text: str) -> bool:
    return bool(_WALKING.search(_normalize(text)))


def wants_no_crossings(text: str) -> bool:
    return bool(_AVOID.search(_normalize(text)))
