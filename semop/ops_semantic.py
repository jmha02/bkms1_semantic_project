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

- SemAgg
    input : table + natural-language aggregation instruction
    output: one-row table with `answer` and `sources` (row indices cited)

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
from dataclasses import dataclass
from string import Formatter

import pandas as pd

from .llm import LLMClient, parallel_map
from .pipeline import Operator

_FIELD_RE = re.compile(r"\{(\w+)\}")


def _template_cols(template: str) -> list[str]:
    """Column names referenced as {col} in a prompt template."""
    names = [name for _, name, _, _ in Formatter().parse(template) if name]
    if not names:
        names = _FIELD_RE.findall(template)
    return list(dict.fromkeys(names))


def check_columns(template: str, df: pd.DataFrame) -> list[str]:
    """Validate that `template` references at least one column and all exist in `df`."""
    cols = _template_cols(template)
    if not cols:
        raise ValueError(
            f"template/instruction must reference at least one column in braces, e.g. '{{name}}': {template!r}"
        )
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns {missing} are not in the table; available: {list(df.columns)}")
    return cols


def _render(template: str, row: dict) -> str:
    return template.format(**{k: ("" if pd.isna(v) else v) for k, v in row.items()})


def _cell_key(v):
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return (True, None)
    try:
        hash(v)
        return (False, v)
    except TypeError:
        return (False, repr(v))


def _map_unique(df: pd.DataFrame, cols: list[str], dedup: bool):
    """
    If dedup, keep only unique rows w.r.t. `cols` and return
    (unique_rows, mapping) where mapping[i] = index of original row i in unique_rows.
    """
    if len(df) == 0:
        return df[cols].iloc[0:0].reset_index(drop=True), []
    if not dedup:
        return df[cols].reset_index(drop=True), list(range(len(df)))

    keys = [tuple(_cell_key(v) for v in row) for row in df[cols].itertuples(index=False, name=None)]
    codes, _ = pd.factorize(pd.Series(keys, dtype=object))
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
            client, model="qwen3.5:9b",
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
                 instruction: str = "다음 텍스트에서 아래 속성들을 추출하라.",
                 output_prefix: str = ""):
        if not fields:
            raise ValueError("SemExtract requires at least one Field")
        self.client, self.model, self.template = client, model, template
        self.fields, self.dedup, self.batch_size = fields, dedup, batch_size
        self.max_workers, self.instruction = max_workers, instruction
        self.output_prefix = output_prefix
        self.cols = _template_cols(template)
        if not self.cols:
            raise ValueError(f"template references no columns in braces: {template!r}")
        self.n_failed = 0     # number of rows whose answer failed or could not be parsed

    # --- JSON schema ------------------------------------------------------
    def _item_schema(self) -> dict:
        props = {}
        for f in self.fields:
            p: dict = {"type": f.type, "description": f.description}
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
        return r.data if isinstance(r.data, dict) else None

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
        num_predict = max(512, 128 * len(self.fields) * len(rows))
        r = self.client.chat(prompt, self.model, system=self.SYSTEM, schema=schema,
                             num_predict=num_predict)
        out: list[dict | None] = [None] * len(rows)
        if not isinstance(r.data, dict):
            return out
        items = r.data.get("items")
        if not isinstance(items, list):
            return out
        for it in items:
            if not isinstance(it, dict):
                continue
            row_dict = dict(it)
            i = row_dict.pop("idx", None)
            if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(rows):
                out[i] = row_dict
        return out

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        check_columns(self.template, df)
        out = df.reset_index(drop=True).copy()
        if len(out) == 0:
            self.n_failed = 0
            for f in self.fields:
                out[f"{self.output_prefix}{f.name}"] = pd.Series(dtype=object)
            return out

        uniq, mapping = _map_unique(out, self.cols, self.dedup)
        rows = uniq.to_dict("records")

        if self.batch_size <= 1:
            results = parallel_map(self._extract_one, rows, self.max_workers)
        else:
            chunks = [rows[i:i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
            chunk_results = parallel_map(self._extract_batch, chunks, self.max_workers)
            results = []
            for chunk, res in zip(chunks, chunk_results):
                if res is None:
                    results.extend([None] * len(chunk))
                else:
                    results.extend(res)

        self.n_failed = sum(r is None for r in results)
        default = {f.name: None for f in self.fields}
        extracted = pd.DataFrame([{**default, **(r or {})} for r in results],
                                 columns=[f.name for f in self.fields])
        for f in self.fields:
            out[f"{self.output_prefix}{f.name}"] = extracted[f.name].to_numpy()[mapping]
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
    ({prefix}pass, {prefix}p_true, {prefix}judge_model, {prefix}failed)
    are attached instead (useful for evaluation).
    """
    name = "SemFilter"
    semantic = True

    SYSTEM = "너는 주어진 정보만 근거로 조건 충족 여부를 판정하는 심사관이다."
    SCHEMA = {"type": "object", "properties": {"answer": {"type": "boolean"}}, "required": ["answer"]}

    def __init__(self, client: LLMClient, model: str, condition: str, template: str,
                 cascade_model: str | None = None, lo: float = 0.2, hi: float = 0.9,
                 dedup: bool = True, max_workers: int = 4, keep_all: bool = False,
                 prefix: str = "sem_"):
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(f"Expected 0.0 <= lo <= hi <= 1.0, got lo={lo}, hi={hi}")
        self.client, self.model, self.condition, self.template = client, model, condition, template
        self.cascade_model, self.lo, self.hi = cascade_model, lo, hi
        self.dedup, self.max_workers, self.keep_all = dedup, max_workers, keep_all
        self.prefix = prefix
        self.cols = _template_cols(template)
        if not self.cols:
            raise ValueError(f"template references no columns in braces: {template!r}")
        self.n_failed = 0
        self.stats: dict = {}

    def _prompt(self, row: dict) -> str:
        return (f"[정보]\n{_render(self.template, row)}\n\n[조건]\n{self.condition}\n\n"
                f"위 정보가 조건을 만족하면 answer=true, 아니면 false로 JSON으로 답하라.")

    def _judge(self, row: dict, model: str) -> tuple[bool, float, bool]:
        r = self.client.chat(self._prompt(row), model, system=self.SYSTEM, schema=self.SCHEMA,
                             logprobs=True, top_logprobs=10, num_predict=16)
        if not isinstance(r.data, dict) or "answer" not in r.data:
            return False, 0.0, False
        ans = bool(r.data["answer"])
        p = p_true_from_logprobs(r.logprobs)
        return ans, (p if p is not None else float(ans)), True

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        check_columns(self.template, df)
        out = df.reset_index(drop=True).copy()
        p_col = f"{self.prefix}pass"
        prob_col = f"{self.prefix}p_true"
        model_col = f"{self.prefix}judge_model"
        fail_col = f"{self.prefix}failed"

        if len(out) == 0:
            self.n_failed = 0
            self.stats = {"rows": 0, "escalated": 0, "escalation_rate": 0.0, "failed": 0}
            out[p_col] = pd.Series(dtype=bool)
            out[prob_col] = pd.Series(dtype="float64")
            out[model_col] = pd.Series(dtype=object)
            out[fail_col] = pd.Series(dtype=bool)
            return out

        uniq, mapping = _map_unique(out, self.cols, self.dedup)
        rows = uniq.to_dict("records")

        first = parallel_map(lambda r: self._judge(r, self.model), rows, self.max_workers)
        ans = [item[0] if item is not None else False for item in first]
        prob = [item[1] if item is not None else 0.0 for item in first]
        ok = [item[2] if item is not None else False for item in first]
        judged_by = [self.model] * len(rows)

        escalated = 0
        if self.cascade_model:
            unsure = [i for i, (p, is_ok) in enumerate(zip(prob, ok)) if is_ok and self.lo < p < self.hi]
            escalated = len(unsure)
            if unsure:
                second = parallel_map(
                    lambda i: self._judge(rows[i], self.cascade_model), unsure, self.max_workers
                )
                for i, item in zip(unsure, second):
                    judged_by[i] = self.cascade_model
                    if item is None:
                        ans[i], prob[i], ok[i] = False, 0.0, False
                    else:
                        ans[i], prob[i], ok[i] = item

        self.n_failed = sum(1 for is_ok in ok if not is_ok)
        self.stats = {
            "rows": len(rows),
            "escalated": escalated,
            "escalation_rate": round(escalated / max(len(rows), 1), 3),
            "failed": self.n_failed,
        }

        out[p_col] = [ans[m] for m in mapping]
        out[prob_col] = [round(prob[m], 4) for m in mapping]
        out[model_col] = [judged_by[m] for m in mapping]
        out[fail_col] = [not ok[m] for m in mapping]
        return out if self.keep_all else out[out[p_col]].reset_index(drop=True)

    def describe(self):
        c = f", cascade->{self.cascade_model} ({self.lo},{self.hi})" if self.cascade_model else ""
        return f"SemFilter('{self.condition}'; model={self.model}{c})"


# ===========================================================================
# SemAgg
# ===========================================================================
class SemAgg(Operator):
    """
    Combines all input rows into a single summary/answer row using one LLM call.

    Returns a 1-row DataFrame with columns `answer` (text or parsed dict if `schema`
    is provided) and `sources` (list of input DataFrame index values).
    """
    name = "SemAgg"
    semantic = True

    SYSTEM = ("너는 여러 개의 레코드를 종합해 하나의 답을 작성하는 분석가다. "
              "주어진 레코드 내용만 근거로 답하고, 근거가 되는 레코드의 id를 인용하라.")

    def __init__(self, client: LLMClient, model: str, instruction: str,
                 template: str | None = None, schema: dict | None = None,
                 num_predict: int = 1024):
        self.client, self.model = client, model
        self.instruction, self.template = instruction, template
        self.schema, self.num_predict = schema, num_predict
        self.cols = _template_cols(template or instruction)
        if not self.cols:
            raise ValueError(
                "SemAgg requires at least one column placeholder in `template` or `instruction`"
            )
        self.n_failed = 0

    def _render_row(self, row: pd.Series) -> str:
        if self.template is not None:
            return _render(self.template, row.to_dict())
        return "\n".join(f"{c}: {'' if pd.isna(row[c]) else row[c]}" for c in self.cols)

    def _task_instruction(self) -> str:
        if self.template is not None:
            return self.instruction
        return self.instruction.format(**{c: c for c in self.cols})

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        source_spec = self.template if self.template is not None else self.instruction
        check_columns(source_spec, df)

        if len(df) == 0:
            self.n_failed = 0
            return pd.DataFrame([{"answer": None, "sources": []}])

        body = "\n\n".join(f"[id: {idx}]\n{self._render_row(row)}" for idx, row in df.iterrows())
        prompt = f"{self._task_instruction()}\n\n[레코드]\n{body}"
        r = self.client.chat(prompt, self.model, system=self.SYSTEM,
                             schema=self.schema, num_predict=self.num_predict)
        if self.schema is not None:
            answer = r.data
            self.n_failed = 0 if isinstance(r.data, dict) else 1
        else:
            answer = r.text
            self.n_failed = 0
        return pd.DataFrame([{"answer": answer, "sources": list(df.index)}])

    def describe(self):
        return f"SemAgg('{self.instruction}'; model={self.model})"


# ===========================================================================
# RAGFilter (Baseline comparison for Assignment Section 2.2)
# ===========================================================================
def _cosine_similarities(query_text: str, doc_texts: list[str],
                         client: LLMClient | None = None,
                         embed_model: str | None = None) -> list[float]:
    """Compute cosine similarity between `query_text` and each doc using Ollama embeddings or TF-IDF."""
    import numpy as np

    if not doc_texts:
        return []
    if embed_model and client is not None and hasattr(client, "embed"):
        vecs = np.asarray(client.embed([query_text] + doc_texts, model=embed_model), dtype=float)
        q = vecs[0]
        D = vecs[1:]
        q_norm = np.linalg.norm(q) or 1.0
        d_norms = np.linalg.norm(D, axis=1)
        d_norms[d_norms == 0] = 1.0
        return (D @ q / (d_norms * q_norm)).tolist()

    # Lightweight character/word TF-IDF fallback (works offline & in unit tests)
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    mat = vec.fit_transform([query_text] + doc_texts)
    sims = (mat[1:] @ mat[0].T).toarray().ravel()
    return [float(x) for x in sims]


class RAGFilter(Operator):
    """
    Standard top-k RAG baseline (Assignment Section 2.2):
      1) Retrieve top-`top_k` rows most similar to `condition` (dense embeddings or TF-IDF)
      2) Send ONLY those retrieved rows in ONE single LLM call to pick matching indices.

    Demonstrates why RAG struggles on bulk-processing queries:
      - Fixed `top_k` causes recall collapse when many rows satisfy the condition
      - Embedding similarity does not reliably handle negation ("급경사가 아니며...")
    """
    name = "RAGFilter"
    semantic = True

    SYSTEM = (
        "너는 검색된 공원 목록 중 주어진 조건을 만족하는 공원의 id만 골라 JSON으로 답하는 도우미다. "
        "조건에 맞지 않거나 근거가 부족한 공원은 제외하라."
    )
    SCHEMA = {
        "type": "object",
        "properties": {"matched_ids": {"type": "array", "items": {"type": "integer"}}},
        "required": ["matched_ids"],
    }

    def __init__(self, client: LLMClient, model: str, condition: str, template: str,
                 top_k: int = 20, embed_model: str | None = None,
                 keep_all: bool = False, prefix: str = "rag_", num_predict: int = 512):
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        self.client, self.model = client, model
        self.condition, self.template = condition, template
        self.top_k, self.embed_model = top_k, embed_model
        self.keep_all, self.prefix = keep_all, prefix
        self.num_predict = num_predict
        self.cols = _template_cols(template)
        if not self.cols:
            raise ValueError(f"template references no columns in braces: {template!r}")
        self.n_failed = 0
        self.stats: dict = {}

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        check_columns(self.template, df)
        out = df.reset_index(drop=True).copy()
        pass_col = f"{self.prefix}pass"
        ret_col = f"{self.prefix}retrieved"
        sim_col = f"{self.prefix}sim"

        if len(out) == 0:
            self.n_failed = 0
            self.stats = {"rows": 0, "retrieved": 0, "matched": 0}
            out[pass_col] = pd.Series(dtype=bool)
            out[ret_col] = pd.Series(dtype=bool)
            out[sim_col] = pd.Series(dtype="float64")
            return out

        docs = [_render(self.template, row) for row in out[self.cols].to_dict("records")]
        sims = _cosine_similarities(self.condition, docs, client=self.client, embed_model=self.embed_model)

        k = min(self.top_k, len(out))
        top_indices = sorted(range(len(out)), key=lambda i: sims[i], reverse=True)[:k]
        top_set = set(top_indices)

        # Single LLM call over retrieved top-k documents (standard RAG pattern).
        # Truncate long narrative descriptions first while preserving trailing facility info.
        max_snip = min(500, max(160, 10000 // max(k, 1)))
        snippets = []
        for idx in top_indices:
            doc = docs[idx]
            if len(doc) <= max_snip:
                text_snip = doc
            elif "\n주요시설:" in doc:
                head, fac = doc.split("\n주요시설:", 1)
                fac_budget = min(len(fac), max(70, max_snip // 2))
                head_budget = max(40, max_snip - fac_budget - 8)
                text_snip = f"{head[:head_budget]}...\n주요시설:{fac[:fac_budget]}"
            else:
                text_snip = doc[:max_snip]
            snippets.append(f"[id={idx}]\n{text_snip}")
        prompt = (
            f"[조건]\n{self.condition}\n\n"
            f"[검색된 후보 공원 {k}개]\n" + "\n\n".join(snippets) + "\n\n"
            "위 후보 공원 중 [조건]을 모두 만족하는 공원의 id 번호만 matched_ids 배열로 반환하라."
        )
        r = self.client.chat(
            prompt, self.model, system=self.SYSTEM, schema=self.SCHEMA,
            num_predict=self.num_predict,
        )
        matched: set[int] = set()
        if isinstance(r.data, dict) and isinstance(r.data.get("matched_ids"), list):
            for x in r.data["matched_ids"]:
                if isinstance(x, int) and not isinstance(x, bool) and x in top_set:
                    matched.add(x)
            self.n_failed = 0
        else:
            self.n_failed = 1

        self.stats = {"rows": len(out), "retrieved": k, "matched": len(matched)}
        out[sim_col] = [round(s, 4) for s in sims]
        out[ret_col] = [i in top_set for i in range(len(out))]
        out[pass_col] = [i in matched for i in range(len(out))]
        return out if self.keep_all else out[out[pass_col]].reset_index(drop=True)

    def describe(self):
        return f"RAGFilter(top_k={self.top_k}, embed={self.embed_model or 'tfidf'}, model={self.model})"
