import pandas as pd
import pytest

from semop.llm import CostTracker, FatalLLMError, LLMResponse
from semop.ops_semantic import (
    Field,
    RAGFilter,
    SemAgg,
    SemExtract,
    SemFilter,
    _map_unique,
    check_columns,
    p_true_from_logprobs,
)


class StubClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.tracker = CostTracker()

    def chat(self, prompt, model, system=None, schema=None, temperature=0.0,
             logprobs=False, top_logprobs=5, num_predict=512, think=False):
        self.calls.append({"prompt": prompt, "model": model, "schema": schema})
        return self.handler(prompt=prompt, model=model, schema=schema, logprobs=logprobs)


def test_check_columns_and_map_unique_nan_safety():
    df = pd.DataFrame({"a": [None, "None", "x\x1fy", "x\x1fy"], "b": [1, 1, 2, 2]})
    with pytest.raises(ValueError):
        check_columns("no placeholders here", df)
    with pytest.raises(KeyError):
        check_columns("{missing_col}", df)

    uniq, mapping = _map_unique(df, ["a", "b"], dedup=True)
    # None vs "None" must not collide; duplicate "x\x1fy" rows must collapse
    assert len(uniq) == 3
    assert mapping == [0, 1, 2, 2]


def test_sem_extract_single_batch_dedup_and_failures():
    def handler(prompt, model, schema, logprobs):
        if "idx" in str(schema):
            return LLMResponse(
                text="{}",
                data={"items": [{"idx": 0, "has_water": True}, {"idx": 99, "has_water": False}]},
                prompt_tokens=10, output_tokens=5, latency_s=0.1, cached=False,
            )
        if "park_bad" in prompt:
            raise RuntimeError("temporary failure")
        return LLMResponse(
            text='{"has_water": true}',
            data={"has_water": True},
            prompt_tokens=10, output_tokens=5, latency_s=0.1, cached=False,
        )

    df = pd.DataFrame([
        {"name": "park_a", "desc": "lake"},
        {"name": "park_a", "desc": "lake"},
        {"name": "park_bad", "desc": "tree"},
    ])
    fields = [Field("has_water", "boolean", "has water feature")]

    # Single mode with dedup=True -> 2 calls; park_bad fails cleanly
    client1 = StubClient(handler)
    op1 = SemExtract(client1, "small", "{name}: {desc}", fields, dedup=True, batch_size=1)
    out1 = op1.run(df)
    assert len(client1.calls) == 2
    assert op1.n_failed == 1
    assert list(out1["has_water"]) == [True, True, None]

    # Batch mode -> missing/out-of-range idx leaves row 1 as None
    client2 = StubClient(handler)
    op2 = SemExtract(client2, "small", "{name}: {desc}", fields, dedup=True, batch_size=5)
    out2 = op2.run(df)
    assert len(client2.calls) == 1
    assert op2.n_failed == 1
    assert list(out2["has_water"]) == [True, True, None]

    # Empty DataFrame -> 0 calls, preserves schema
    empty_out = op1.run(df.iloc[0:0])
    assert len(empty_out) == 0
    assert "has_water" in empty_out.columns


def test_sem_filter_cascade_prefix_and_failures():
    def handler(prompt, model, schema, logprobs):
        if "broken" in prompt:
            return LLMResponse("bad json", None, 5, 1, 0.05, False, logprobs=None)
        if "uncertain" in prompt:
            if model == "small":
                return LLMResponse(
                    '{"answer": false}', {"answer": False}, 5, 2, 0.05, False,
                    logprobs=[{"token": "false", "logprob": -0.6, "top_logprobs": [
                        {"token": "false", "logprob": -0.6},
                        {"token": "true", "logprob": -0.8},
                    ]}],
                )
            return LLMResponse(
                '{"answer": true}', {"answer": True}, 8, 2, 0.1, False,
                logprobs=[{"token": "true", "logprob": -0.05, "top_logprobs": [
                    {"token": "true", "logprob": -0.05},
                    {"token": "false", "logprob": -3.0},
                ]}],
            )
        return LLMResponse(
            '{"answer": true}', {"answer": True}, 5, 2, 0.05, False,
            logprobs=[{"token": "true", "logprob": -0.01, "top_logprobs": [
                {"token": "true", "logprob": -0.01},
                {"token": "false", "logprob": -5.0},
            ]}],
        )

    client = StubClient(handler)
    df = pd.DataFrame([
        {"text": "confident"},
        {"text": "uncertain"},
        {"text": "broken"},
    ])
    op = SemFilter(
        client, model="small", condition="good", template="{text}",
        cascade_model="large", lo=0.2, hi=0.8, keep_all=True, prefix="f1_",
    )
    out = op.run(df)

    assert op.stats == {"rows": 3, "escalated": 1, "escalation_rate": 0.333, "failed": 1}
    assert list(out["f1_pass"]) == [True, True, False]
    assert list(out["f1_judge_model"]) == ["small", "large", "small"]
    assert list(out["f1_failed"]) == [False, False, True]


def test_p_true_from_logprobs():
    assert p_true_from_logprobs(None) is None
    assert p_true_from_logprobs([{"token": "{", "logprob": -0.1}]) is None
    p = p_true_from_logprobs([{
        "token": "true", "logprob": 0.0,
        "top_logprobs": [{"token": "true", "logprob": 0.0}, {"token": "false", "logprob": 0.0}],
    }])
    assert pytest.approx(p, 1e-6) == 0.5


def test_sem_filter_fatal_error_propagates():
    def handler(**kwargs):
        raise FatalLLMError("unauthorized")

    op = SemFilter(StubClient(handler), "m", "ok", "{text}")
    with pytest.raises(FatalLLMError):
        op.run(pd.DataFrame([{"text": "a"}]))


def test_sem_agg_structured_unstructured_and_empty():
    def handler(prompt, model, schema, logprobs):
        if schema is not None:
            return LLMResponse('{"best": "A"}', {"best": "A"}, 10, 4, 0.1, False)
        return LLMResponse("Summary citing id 10", None, 10, 6, 0.1, False)

    client = StubClient(handler)
    df = pd.DataFrame({"name": ["Park A", "Park B"]}, index=[10, 20])

    agg_text = SemAgg(client, "m", "Summarize {name}")
    res_text = agg_text.run(df)
    assert len(res_text) == 1
    assert res_text.iloc[0]["answer"] == "Summary citing id 10"
    assert res_text.iloc[0]["sources"] == [10, 20]

    agg_json = SemAgg(
        client, "m", "Pick best", template="{name}",
        schema={"type": "object", "properties": {"best": {"type": "string"}}, "required": ["best"]},
    )
    res_json = agg_json.run(df)
    assert res_json.iloc[0]["answer"] == {"best": "A"}
    assert agg_json.n_failed == 0

    empty_res = agg_text.run(df.iloc[0:0])
    assert empty_res.iloc[0]["answer"] is None
    assert empty_res.iloc[0]["sources"] == []


def test_rag_filter_retrieves_top_k_and_calls_llm_once():
    def handler(prompt, model, schema, logprobs):
        assert "[id=0]" in prompt
        return LLMResponse('{"matched_ids": [0, 999]}', {"matched_ids": [0, 999]}, 20, 5, 0.05, False)

    client = StubClient(handler)
    df = pd.DataFrame([
        {"name": "도림천 수변공원", "desc": "평탄한 수변 산책로와 쉼터"},
        {"name": "어린이놀이터", "desc": "그네와 미끄럼틀"},
        {"name": "산악등산로", "desc": "급경사 암반 계단"},
    ])
    op = RAGFilter(client, model="m", condition="수변 산책로 쉼터", template="{name}: {desc}", top_k=2, keep_all=True)
    out = op.run(df)
    assert len(client.calls) == 1
    assert op.stats == {"rows": 3, "retrieved": 2, "matched": 1}
    assert list(out["rag_pass"]) == [True, False, False]
    assert int(out["rag_retrieved"].sum()) == 2


def test_sem_extract_output_prefix_preserves_llm_schema():
    seen = []

    def handler(prompt, model, schema, logprobs):
        seen.append((prompt, schema))
        if "items" in schema["properties"]:
            return LLMResponse('{"items":[{"idx":0,"has_water":true}]}',
                               {"items": [{"idx": 0, "has_water": True}]}, 10, 5, 0.01, False)
        return LLMResponse('{"has_water": true}', {"has_water": True}, 10, 5, 0.01, False)

    client = StubClient(handler)
    fields = [Field("has_water", "boolean", "수변 여부")]
    df = pd.DataFrame([{"park_name": "도림천", "park_desc": "하천변 산책로"}])

    op = SemExtract(client, "m", "{park_name}: {park_desc}", fields, output_prefix="park_")
    out = op.run(df)
    assert "park_has_water" in out.columns and "has_water" not in out.columns
    assert list(out["park_has_water"]) == [True]
    assert list(seen[0][1]["properties"].keys()) == ["has_water"]
    assert "park_has_water" not in seen[0][0]

    # Empty DataFrame also creates prefixed columns
    empty = op.run(df.iloc[0:0])
    assert "park_has_water" in empty.columns and len(empty) == 0

    # Batch mode also preserves unprefixed schema and prefixes output columns
    op_batch = SemExtract(client, "m", "{park_name}: {park_desc}", fields, batch_size=2, output_prefix="park_")
    out_b = op_batch.run(df)
    assert list(out_b["park_has_water"]) == [True]
    item_props = seen[1][1]["properties"]["items"]["items"]["properties"]
    assert "has_water" in item_props and "park_has_water" not in item_props
