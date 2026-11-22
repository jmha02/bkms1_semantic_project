"""
Semantic operators. They call the LLM per row (or per batch of rows) and return a new table.

- SemExtract  (newly implemented operator, assignment R2-1)
    input : table with free-text columns
    output: same table + new *structured* columns defined by a schema
            (e.g. park description -> has_water, has_walking_trail, slope_level, ...)
    Semantics differ from a filter: it never drops rows, it adds attributes (columns).

- SemFilter
    input : table + natural-language condition
    output: only the rows that satisfy the condition
    Supports a model cascade: a small model decides confident rows, and only the
    uncertain rows are re-judged by a larger model.

Shared optimization switches
- dedup=True   : rows whose prompt-relevant column values are identical trigger only one
                 LLM call (removes duplicates created by joins)
- batch_size>1 : several rows are packed into one prompt (fewer calls / fewer instruction
                 tokens, at the risk of lower accuracy)
- max_workers  : number of concurrent requests (same #calls, lower wall-clock time)
"""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from .llm import LLMClient
from .pipeline import Operator

_FIELD_RE = re.compile(r"\{(\w+)\}")


def _template_cols(template: str) -> list[str]:
    """Column names referenced as {col} in a prompt template."""
    return list(dict.fromkeys(_FIELD_RE.findall(template)))


def _render(template: str, row: dict) -> str:
    return template.format(**{k: ("" if pd.isna(v) else v) for k, v in row.items()})


def _map_unique(df: pd.DataFrame, cols: list[str], dedup: bool):
    """
    If dedup, keep only unique rows w.r.t. `cols` and return
    (unique_rows, mapping) where mapping[i] = index of original row i in unique_rows.
    """
    if not dedup:
        return df[cols].reset_index(drop=True), list(range(len(df)))
    keys = df[cols].astype(str).agg("\x1f".join, axis=1)
    codes, _ = pd.factorize(keys)
    first_idx = pd.Series(range(len(df))).groupby(codes).first().to_numpy()
    return df[cols].iloc[first_idx].reset_index(drop=True), list(codes)


# ===========================================================================
# SemExtract (new operator)
# ===========================================================================
@dataclass
class Field:
    name: str
    type: str                 # "boolean" | "integer" | "number" | "string"
    description: str          # shown to the LLM (may be Korean)
    enum: list | None = None  # fixed set of allowed values, if any


class SemExtract(Operator):
    """
    Extracts a fixed set of attributes from free text and appends them as columns.

        SemExtract(
            client, model="qwen2.5:14b",
            template="Name: {name}\\nDescription: {description}\\nFacilities: {facilities}",
            fields=[Field("has_water", "boolean", "..."), ...],
        )
    """
    name = "SemExtract"
    semantic = True

    SYSTEM = ("너는 도시공원 데이터를 분석하는 도우미다. 주어진 텍스트에 근거해서만 답하고, "
              "텍스트에 근거가 없으면 boolean은 false, 숫자는 0, 문자열은 '정보없음'으로 답한다.")

    def __init__(self, client: LLMClient, model: str, template: str, fields: list[Field],
                 dedup: bool = True, batch_size: int = 1, max_workers: int = 4,
                 instruction: str = "다음 텍스트에서 아래 속성들을 추출하라."):
        self.client, self.model, self.template = client, model, template
        self.fields, self.dedup, self.batch_size = fields, dedup, batch_size
        self.max_workers, self.instruction = max_workers, instruction
        self.cols = _template_cols(template)
        self.n_failed = 0     # number of rows whose answer could not be parsed

    # --- JSON schema ------------------------------------------------------
    def _item_schema(self) -> dict:
        props = {}
        for f in self.fields:
            p = {"type": f.type, "description": f.description}
            if f.enum:
                p["enum"] = f.enum
            props[f.name] = p
        return {"type": "object", "properties": props, "required": [f.name for f in self.fields]}

    def _field_doc(self) -> str:
        lines = []
        for f in self.fields:
            choice = f" (선택지: {', '.join(map(str, f.enum))})" if f.enum else ""
            lines.append(f"- {f.name} ({f.type}): {f.description}{choice}")
        return "\n".join(lines)

    # --- one row / one batch per call ----------------------------------------
    def _extract_one(self, row: dict) -> dict | None:
        prompt = f"{self.instruction}\n\n[텍스트]\n{_render(self.template, row)}\n\n[속성]\n{self._field_doc()}"
        r = self.client.chat(prompt, self.model, system=self.SYSTEM, schema=self._item_schema())
        return r.data

    def _extract_batch(self, rows: list[dict]) -> list[dict | None]:
        body = "\n\n".join(f"[텍스트 {i}]\n{_render(self.template, row)}" for i, row in enumerate(rows))
        item = self._item_schema()
        schema = {"type": "object", "properties": {"items": {
            "type": "array", "items": {"type": "object",
                                       "properties": {"idx": {"type": "integer"}, **item["properties"]},
                                       "required": ["idx"] + item["required"]}}},
            "required": ["items"]}
        prompt = (f"{self.instruction} 텍스트가 {len(rows)}개 있다. 각 텍스트마다 하나씩, idx를 붙여 답하라.\n\n"
                  f"{body}\n\n[속성]\n{self._field_doc()}")
        r = self.client.chat(prompt, self.model, system=self.SYSTEM, schema=schema,
                             num_predict=256 * len(rows))
        out: list[dict | None] = [None] * len(rows)
        for it in (r.data or {}).get("items", []):
            i = it.pop("idx", None)
            if isinstance(i, int) and 0 <= i < len(rows):
                out[i] = it
        return out

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        uniq, mapping = _map_unique(df, self.cols, self.dedup)
        rows = uniq.to_dict("records")

        if self.batch_size <= 1:
            with ThreadPoolExecutor(self.max_workers) as ex:
                results = list(ex.map(self._extract_one, rows))
        else:
            chunks = [rows[i:i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
            with ThreadPoolExecutor(self.max_workers) as ex:
                results = [x for chunk in ex.map(self._extract_batch, chunks) for x in chunk]

        self.n_failed = sum(r is None for r in results)
        default = {f.name: None for f in self.fields}
        extracted = pd.DataFrame([{**default, **(r or {})} for r in results],
                                 columns=[f.name for f in self.fields])
        out = df.reset_index(drop=True).copy()
        for f in self.fields:
            out[f.name] = extracted[f.name].to_numpy()[mapping] if len(out) else []
        return out

    def describe(self):
        return f"SemExtract({', '.join(f.name for f in self.fields)}; model={self.model})"


# ===========================================================================
# SemFilter (+ model cascade)
# ===========================================================================
def p_true_from_logprobs(logprobs: list | None) -> float | None:
    """
    For an answer of the form {"answer": true/false}, find the 'true'/'false' token
    and compute P(true) from its top-k alternatives. Returns None if no logprobs.
    """
    if not logprobs:
        return None
    for tok in logprobs:
        t = tok.get("token", "").strip().lower()
        if t in ("true", "false"):
            cands = tok.get("top_logprobs") or [{"token": tok["token"], "logprob": tok["logprob"]}]
            pt = sum(math.exp(c["logprob"]) for c in cands if c["token"].strip().lower() == "true")
            pf = sum(math.exp(c["logprob"]) for c in cands if c["token"].strip().lower() == "false")
            if pt + pf == 0:
                return 1.0 if t == "true" else 0.0
            return pt / (pt + pf)
    return None


class SemFilter(Operator):
    """
    Keeps only the rows that satisfy a natural-language condition.

    With `cascade_model` set, it runs as a model cascade:
      1) the small `model` judges every row and yields P(true);
      2) P(true) >= hi -> keep, P(true) <= lo -> drop   (confident rows);
      3) only uncertain rows (lo < P(true) < hi) are re-judged by `cascade_model`.
    Sweeping (lo, hi) produces an accuracy-vs-cost curve.

    With keep_all=True no row is dropped; the decision columns
    (sem_pass, sem_p_true, sem_judge_model) are attached instead (useful for evaluation).
    """
    name = "SemFilter"
    semantic = True

    SYSTEM = "너는 주어진 정보만 근거로 조건 충족 여부를 판정하는 심사관이다. 근거가 부족하면 false로 답한다."
    SCHEMA = {"type": "object", "properties": {"answer": {"type": "boolean"}}, "required": ["answer"]}

    def __init__(self, client: LLMClient, model: str, condition: str, template: str,
                 cascade_model: str | None = None, lo: float = 0.2, hi: float = 0.8,
                 dedup: bool = True, max_workers: int = 4, keep_all: bool = False):
        self.client, self.model, self.condition, self.template = client, model, condition, template
        self.cascade_model, self.lo, self.hi = cascade_model, lo, hi
        self.dedup, self.max_workers, self.keep_all = dedup, max_workers, keep_all
        self.cols = _template_cols(template)
        self.stats: dict = {}

    def _prompt(self, row: dict) -> str:
        return (f"[정보]\n{_render(self.template, row)}\n\n[조건]\n{self.condition}\n\n"
                f"위 정보가 조건을 만족하면 answer=true, 아니면 false로 JSON으로 답하라.")

    def _judge(self, row: dict, model: str) -> tuple[bool, float]:
        r = self.client.chat(self._prompt(row), model, system=self.SYSTEM, schema=self.SCHEMA,
                             logprobs=True, num_predict=16)
        ans = bool((r.data or {}).get("answer", False))
        p = p_true_from_logprobs(r.logprobs)
        return ans, (p if p is not None else float(ans))

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        uniq, mapping = _map_unique(df, self.cols, self.dedup)
        rows = uniq.to_dict("records")

        with ThreadPoolExecutor(self.max_workers) as ex:
            first = list(ex.map(lambda r: self._judge(r, self.model), rows))
        ans = [a for a, _ in first]
        prob = [p for _, p in first]
        judged_by = [self.model] * len(rows)

        if self.cascade_model:
            unsure = [i for i, p in enumerate(prob) if self.lo < p < self.hi]
            with ThreadPoolExecutor(self.max_workers) as ex:
                second = list(ex.map(lambda i: self._judge(rows[i], self.cascade_model), unsure))
            for i, (a, p) in zip(unsure, second):
                ans[i], prob[i], judged_by[i] = a, p, self.cascade_model
            self.stats = {"rows": len(rows), "escalated": len(unsure),
                          "escalation_rate": round(len(unsure) / max(len(rows), 1), 3)}

        out = df.reset_index(drop=True).copy()
        out["sem_pass"] = [ans[m] for m in mapping]
        out["sem_p_true"] = [round(prob[m], 4) for m in mapping]
        out["sem_judge_model"] = [judged_by[m] for m in mapping]
        return out if self.keep_all else out[out["sem_pass"]].reset_index(drop=True)

    def describe(self):
        c = f", cascade->{self.cascade_model} ({self.lo},{self.hi})" if self.cascade_model else ""
        return f"SemFilter('{self.condition}'; model={self.model}{c})"
