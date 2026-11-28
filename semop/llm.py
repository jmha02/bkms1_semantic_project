"""
LLM client wrapper + cost tracker.

Every semantic operator calls the LLM *only* through `LLMClient`, so the number of
LLM calls, tokens, failures, cache hits, and latency are measured in one place
(assignment R4/R5).

- Backend: Ollama (default http://127.0.0.1:11434, configurable via `base_url` or `OLLAMA_URL`)
- Structured output: passing a JSON Schema as Ollama's `format` forces the model to
  answer in that shape.
- Cache: identical (model, system, prompt, schema, options, logprobs, top_logprobs, think)
  requests can be stored in SQLite and reused. Off by default for fair measurements.
- Resilience: retries transient HTTP/network failures with exponential backoff;
  `parallel_map` isolates per-item non-fatal errors so one bad row does not abort a batch.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, TypeVar

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
FATAL_STATUS_CODES = frozenset({401, 402, 403, 404})

log = logging.getLogger("semop")
T = TypeVar("T")
R = TypeVar("R")


class FatalLLMError(RuntimeError):
    """Non-retryable LLM error (e.g. bad credentials, unknown model)."""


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
    failed: bool = False    # True if the request failed after retries
    parse_ok: bool = True   # False if a schema was requested and JSON parsing failed


@dataclass
class CostTracker:
    """Collects LLM call records and summarizes them per step / per model."""
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _local: threading.local = field(default_factory=threading.local, repr=False)

    def _stack(self) -> list[str]:
        stack = getattr(self._local, "op_stack", None)
        if stack is None:
            stack = []
            self._local.op_stack = stack
        return stack

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    @contextmanager
    def scope(self, op_name: str):
        """Calls made inside `with tracker.scope("step"):` are attributed to that step."""
        stack = self._stack()
        stack.append(op_name)
        try:
            yield
        finally:
            stack.pop()

    @property
    def current_op(self) -> str:
        stack = self._stack()
        return stack[-1] if stack else "unknown"

    def reset(self) -> None:
        with self._lock:
            self.records.clear()

    def summary(self, by: str | None = None) -> list[dict]:
        """by=None -> overall totals; by="op" or "model" -> totals per group."""
        with self._lock:
            snapshot = list(self.records)

        groups: dict[str, list[CallRecord]] = {}
        for r in snapshot:
            key = "TOTAL" if by is None else getattr(r, by)
            groups.setdefault(key, []).append(r)

        out = []
        for key, rs in groups.items():
            real = [r for r in rs if not r.cached and not r.failed]
            cache_hits = sum(1 for r in rs if r.cached)
            failures = sum(1 for r in rs if r.failed or not r.parse_ok)
            out.append({
                (by or "scope"): key,
                "llm_calls": len(real),
                "cache_hits": cache_hits,
                "failures": failures,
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
                 use_cache: bool = False, timeout: int = 300, num_ctx: int = 8192,
                 base_url: str | None = None, max_retries: int = 2,
                 retry_backoff_s: float = 1.0, rpm: float | None = None):
        """
        num_ctx: context window requested from Ollama. Keep it small: Ollama otherwise
        allocates the model's maximum context (e.g. 256K tokens), which can push the
        KV cache out of GPU memory and make every call several times slower.
        rpm: optional requests-per-minute rate limit across threads.
        """
        self.tracker = tracker
        self.use_cache = use_cache
        self.cache = DiskCache(cache_path) if cache_path else None
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.base_url = (base_url or OLLAMA_URL).rstrip("/")
        self.max_retries = max(0, max_retries)
        self.retry_backoff_s = retry_backoff_s
        self._interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next_slot = 0.0
        self._rate_lock = threading.Lock()
        self._thread_local = threading.local()
        self._no_think_lock = threading.Lock()
        self._no_think_models: set[str] = set()   # models that reject the `think` flag

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    def _wait_for_slot(self) -> None:
        if self._interval <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        if slot > now:
            time.sleep(slot - now)

    @staticmethod
    def _key(model, system, prompt, schema, options, extra) -> str:
        blob = json.dumps([model, system, prompt, schema, options, extra],
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _post_with_retries(self, body: dict, model: str) -> tuple[dict, float]:
        sess = self._get_session()
        url = f"{self.base_url}/api/chat"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._wait_for_slot()
            t0 = time.perf_counter()
            try:
                r = sess.post(url, json=body, timeout=self.timeout)
                if r.status_code == 400 and "think" in body and "think" in r.text.lower():
                    with self._no_think_lock:
                        self._no_think_models.add(model)
                    body.pop("think")
                    t0 = time.perf_counter()
                    r = sess.post(url, json=body, timeout=self.timeout)

                if r.status_code in FATAL_STATUS_CODES:
                    r.raise_for_status()
                if r.status_code in TRANSIENT_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue

                r.raise_for_status()
                return r.json(), time.perf_counter() - t0

            except requests.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if status in FATAL_STATUS_CODES:
                    raise FatalLLMError(f"HTTP {status} from {url}: {e}") from e
                last_exc = e
                if status in TRANSIENT_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise
            except requests.RequestException as e:
                last_exc = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise

        assert last_exc is not None
        raise last_exc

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
        extra = [logprobs, top_logprobs if logprobs else None, think]
        key = self._key(model, system, prompt, schema, options, extra)

        # 1) cache lookup
        if self.use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                parse_ok = True if schema is None else (hit.get("data") is not None)
                self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0,
                                            cached=True, failed=False, parse_ok=parse_ok))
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

        with self._no_think_lock:
            use_think = model not in self._no_think_models
        if use_think:
            body["think"] = think

        try:
            j, latency = self._post_with_retries(body, model)
        except Exception:
            self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0,
                                        cached=False, failed=True, parse_ok=False))
            raise

        text = j["message"]["content"]
        data = None
        parse_ok = True
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None   # malformed answer; the operator decides how to handle it
                parse_ok = False
                log.warning("Failed to parse JSON response from model=%s: %r", model, text[:200])

        resp = LLMResponse(
            text=text, data=data,
            prompt_tokens=j.get("prompt_eval_count", 0),
            output_tokens=j.get("eval_count", 0),
            latency_s=latency, cached=False,
            logprobs=j.get("logprobs"),
        )
        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, latency, cached=False,
                                    failed=False, parse_ok=parse_ok))

        if self.use_cache and self.cache is not None and parse_ok:
            d = asdict(resp)
            d.pop("cached")
            self.cache.set(key, d)
        return resp

    def embed(self, texts: list[str], model: str, batch_size: int = 64) -> list[list[float]]:
        """Compute dense embeddings via Ollama `/api/embed` in batches."""
        if not texts:
            return []
        sess = self._get_session()
        url = f"{self.base_url}/api/embed"
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            r = sess.post(url, json={"model": model, "input": chunk}, timeout=self.timeout)
            r.raise_for_status()
            vecs = r.json().get("embeddings")
            if not isinstance(vecs, list) or len(vecs) != len(chunk):
                raise RuntimeError(f"Unexpected /api/embed response from model={model}")
            all_vecs.extend(vecs)
        return all_vecs


def parallel_map(fn: Callable[[T], R], items: Iterable[T], max_workers: int = 4) -> list[R | None]:
    """Run `fn(item)` across up to `max_workers` threads, preserving input order.

    Per-item transient/unexpected errors are logged and yield `None` so one bad row
    does not abort an entire batch. `FatalLLMError` is re-raised immediately.
    """
    items_list = list(items)
    if not items_list:
        return []

    def _safe(item: T) -> R | None:
        try:
            return fn(item)
        except FatalLLMError:
            raise
        except Exception as e:
            log.warning("LLM item call failed (%s): %s", type(e).__name__, str(e)[:300])
            return None

    workers = max(1, max_workers)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(_safe, items_list))
