"""
LLM client wrapper + cost tracker.

Every semantic operator calls the LLM *only* through `LLMClient`, so the number of
LLM calls, tokens and latency are measured in exactly one place (assignment R4/R5).

- Backend: Ollama (http://127.0.0.1:11434)
- Structured output: passing a JSON Schema as Ollama's `format` forces the model to
  answer in that shape.
- Cache: identical (model, prompt, schema, options) requests can be stored in SQLite
  and reused. For fair measurements the cache is OFF by default and only turned on
  in the caching optimization experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


# ---------------------------------------------------------------------------
# Cost records
# ---------------------------------------------------------------------------
@dataclass
class CallRecord:
    op: str                 # which pipeline step issued the call
    model: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool            # True if served from cache (no real LLM call)


@dataclass
class CostTracker:
    """Collects LLM call records and summarizes them per step / per model."""
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _op_stack: list[str] = field(default_factory=list, repr=False)

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    @contextmanager
    def scope(self, op_name: str):
        """Calls made inside `with tracker.scope("step"):` are attributed to that step."""
        self._op_stack.append(op_name)
        try:
            yield
        finally:
            self._op_stack.pop()

    @property
    def current_op(self) -> str:
        return self._op_stack[-1] if self._op_stack else "unknown"

    def reset(self) -> None:
        with self._lock:
            self.records.clear()

    def summary(self, by: str | None = None) -> list[dict]:
        """by=None -> overall totals; by="op" or "model" -> totals per group."""
        groups: dict[str, list[CallRecord]] = {}
        for r in self.records:
            key = "TOTAL" if by is None else getattr(r, by)
            groups.setdefault(key, []).append(r)
        out = []
        for key, rs in groups.items():
            real = [r for r in rs if not r.cached]
            out.append({
                (by or "scope"): key,
                "llm_calls": len(real),
                "cache_hits": len(rs) - len(real),
                "prompt_tokens": sum(r.prompt_tokens for r in real),
                "output_tokens": sum(r.output_tokens for r in real),
                "total_tokens": sum(r.prompt_tokens + r.output_tokens for r in real),
                # Sum of per-call latency (larger than wall-clock time when calls run in parallel)
                "llm_time_s": round(sum(r.latency_s for r in real), 2),
            })
        return out


# Default tracker shared by the whole program
TRACKER = CostTracker()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
class DiskCache:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, k: str):
        with self._lock:
            row = self._conn.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, k: str, v) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)",
                               (k, json.dumps(v, ensure_ascii=False)))
            self._conn.commit()


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
@dataclass
class LLMResponse:
    text: str
    data: dict | None          # parsed JSON when a schema was given
    prompt_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool
    logprobs: list | None = None   # used by the cascade to compute confidence


class LLMClient:
    def __init__(self, tracker: CostTracker = TRACKER, cache_path: str | None = None,
                 use_cache: bool = False, timeout: int = 300, num_ctx: int = 8192):
        """
        num_ctx: context window requested from Ollama. Keep it small: Ollama otherwise
        allocates the model's maximum context (e.g. 256K tokens), which can push the
        KV cache out of GPU memory and make every call several times slower.
        """
        self.tracker = tracker
        self.use_cache = use_cache
        self.cache = DiskCache(cache_path) if cache_path else None
        self.timeout = timeout
        self.num_ctx = num_ctx
        self._session = requests.Session()
        self._no_think_models: set[str] = set()   # models that reject the `think` flag

    @staticmethod
    def _key(model, system, prompt, schema, options, logprobs) -> str:
        blob = json.dumps([model, system, prompt, schema, options, logprobs],
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, prompt: str, model: str, system: str | None = None,
             schema: dict | None = None, temperature: float = 0.0,
             logprobs: bool = False, top_logprobs: int = 5,
             num_predict: int = 512, think: bool = False) -> LLMResponse:
        """
        Send one chat request.

        `think=False` disables the reasoning ("thinking") phase of hybrid reasoning
        models such as Qwen3.x; reasoning text would otherwise inflate tokens and
        latency and can break JSON-only answers. For models without a thinking mode
        the flag is dropped automatically.
        """
        # Penalties are disabled explicitly: some model defaults (e.g. qwen3.5 ships with
        # presence_penalty=1.5) penalize words already in the prompt, which biases
        # yes/no answers toward whichever of "true"/"false" appears less often.
        options = {"temperature": temperature, "num_predict": num_predict, "seed": 42,
                   "num_ctx": self.num_ctx, "presence_penalty": 0.0,
                   "frequency_penalty": 0.0, "repeat_penalty": 1.0}
        key = self._key(model, system, prompt, schema, options, [logprobs, think])

        # 1) cache lookup
        if self.use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0, True))
                return LLMResponse(**{**hit, "cached": True})

        # 2) real LLM call
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        body = {"model": model, "messages": messages, "stream": False, "options": options}
        if schema is not None:
            body["format"] = schema
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs

        if model not in self._no_think_models:
            body["think"] = think

        t0 = time.perf_counter()
        r = self._session.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=self.timeout)
        if r.status_code == 400 and "think" in body and "think" in r.text.lower():
            # The model has no thinking mode: remember that and retry without the flag.
            self._no_think_models.add(model)
            body.pop("think")
            t0 = time.perf_counter()
            r = self._session.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        latency = time.perf_counter() - t0

        text = j["message"]["content"]
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None   # malformed answer; the operator decides how to handle it
        resp = LLMResponse(
            text=text, data=data,
            prompt_tokens=j.get("prompt_eval_count", 0),
            output_tokens=j.get("eval_count", 0),
            latency_s=latency, cached=False,
            logprobs=j.get("logprobs"),
        )
        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, latency, False))

        if self.use_cache and self.cache is not None:
            d = asdict(resp)
            d.pop("cached")
            self.cache.set(key, d)
        return resp
