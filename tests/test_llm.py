import json
from unittest.mock import Mock

import pytest
import requests

from semop.llm import (
    CostTracker,
    FatalLLMError,
    LLMClient,
    parallel_map,
)


def _fake_http_response(status_code=200, payload=None, text=""):
    resp = Mock()
    resp.status_code = status_code
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    if status_code >= 400:
        err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_retries_transient_error_then_succeeds(monkeypatch):
    monkeypatch.setattr("semop.llm.time.sleep", lambda _: None)
    tracker = CostTracker()
    client = LLMClient(tracker=tracker, max_retries=2, retry_backoff_s=0.01)

    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(json)
        if len(calls) < 3:
            return _fake_http_response(503, text="service unavailable")
        return _fake_http_response(
            200,
            {
                "message": {"content": '{"answer": true}'},
                "prompt_eval_count": 10,
                "eval_count": 4,
            },
        )

    client._get_session = lambda: Mock(post=fake_post)

    with tracker.scope("step1"):
        r = client.chat("hi", model="qwen3.5:9b", schema={"type": "object"})

    assert len(calls) == 3
    assert r.data == {"answer": True}
    summary = tracker.summary(by="op")
    assert summary[0]["llm_calls"] == 1
    assert summary[0]["failures"] == 0
    assert summary[0]["total_tokens"] == 14


def test_fatal_error_not_retried_and_tracked():
    tracker = CostTracker()
    client = LLMClient(tracker=tracker, max_retries=3)
    attempts = 0

    def fake_post(url, json=None, timeout=None):
        nonlocal attempts
        attempts += 1
        return _fake_http_response(404, text="model not found")

    client._get_session = lambda: Mock(post=fake_post)

    with pytest.raises(FatalLLMError):
        client.chat("hi", model="missing-model")

    assert attempts == 1
    summary = tracker.summary()
    assert summary[0]["llm_calls"] == 0
    assert summary[0]["failures"] == 1


def test_think_flag_auto_dropped_on_400():
    tracker = CostTracker()
    client = LLMClient(tracker=tracker, max_retries=0)
    payloads = []

    def fake_post(url, json=None, timeout=None):
        payloads.append(dict(json))
        if "think" in json:
            return _fake_http_response(400, text="unknown field: think")
        return _fake_http_response(
            200,
            {"message": {"content": "ok"}, "prompt_eval_count": 5, "eval_count": 2},
        )

    client._get_session = lambda: Mock(post=fake_post)
    r = client.chat("hello", model="llama3.2")
    assert r.text == "ok"
    assert "think" in payloads[0]
    assert "think" not in payloads[1]

    # Second call remembers the model does not support `think`
    client.chat("hello again", model="llama3.2")
    assert "think" not in payloads[2]


def test_cache_key_respects_top_logprobs_and_skips_malformed_json(tmp_path):
    tracker = CostTracker()
    client = LLMClient(
        tracker=tracker,
        cache_path=str(tmp_path / "cache.sqlite"),
        use_cache=True,
    )
    responses = [
        _fake_http_response(200, {"message": {"content": "not-json"}, "prompt_eval_count": 3, "eval_count": 1}),
        _fake_http_response(200, {"message": {"content": '{"ok": 1}'}, "prompt_eval_count": 3, "eval_count": 2}),
        _fake_http_response(200, {"message": {"content": '{"ok": 1}'}, "prompt_eval_count": 4, "eval_count": 2}),
    ]
    client._get_session = lambda: Mock(post=lambda *a, **kw: responses.pop(0))

    # Malformed JSON should NOT be cached
    r_bad = client.chat("p", model="m", schema={"type": "object"})
    assert r_bad.data is None
    assert not r_bad.cached

    # Valid JSON is cached
    r1 = client.chat("p", model="m", schema={"type": "object"}, logprobs=True, top_logprobs=3)
    assert r1.data == {"ok": 1}
    assert not r1.cached

    # Same top_logprobs -> cache hit
    r1_hit = client.chat("p", model="m", schema={"type": "object"}, logprobs=True, top_logprobs=3)
    assert r1_hit.cached

    # Different top_logprobs -> cache miss (must call backend again)
    r2 = client.chat("p", model="m", schema={"type": "object"}, logprobs=True, top_logprobs=5)
    assert not r2.cached

    s = tracker.summary()[0]
    assert s["llm_calls"] == 3
    assert s["cache_hits"] == 1
    assert s["failures"] == 1


def test_parallel_map_isolates_item_errors_and_propagates_fatal():
    def worker(x):
        if x == 2:
            raise RuntimeError("transient error")
        return x * 10

    assert parallel_map(worker, [1, 2, 3], max_workers=2) == [10, None, 30]

    def fatal_worker(x):
        if x == 2:
            raise FatalLLMError("bad key")
        return x

    with pytest.raises(FatalLLMError):
        parallel_map(fatal_worker, [1, 2, 3], max_workers=2)
