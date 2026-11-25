"""
Operator and Pipeline base classes.

One rule: **every operator takes a table (pandas DataFrame) and returns a table.**
That is what lets relational operators (SQL filter, joins, ...) and semantic
operators (LLM filter, extraction, ...) be chained freely, like relational algebra.

A Pipeline records every intermediate table and per-step statistics
(rows in/out, wall time, LLM calls, cache hits, failures, tokens), which can be
inspected via `result.report()` or `pipeline.report()`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .llm import TRACKER, CostTracker


class Operator:
    """Base class for all operators. Subclasses implement `run(df)`."""
    name: str = "Operator"
    semantic: bool = False      # True if the operator calls an LLM

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


@dataclass
class StepResult:
    step: str
    semantic: bool
    rows_in: int
    rows_out: int
    wall_s: float
    llm_calls: int
    cache_hits: int
    failures: int
    total_tokens: int
    output: pd.DataFrame = field(repr=False)


class PipelineResult(dict):
    """
    Mapping of `{table_name: DataFrame}` returned by `Pipeline.run(...)`,
    enriched with per-step trace (`steps`, `output`, `wall_s`, `report()`).
    Subclasses `dict` for backwards compatibility with `ctx["step_name"]`.
    """

    def __init__(self, ctx: dict[str, pd.DataFrame], steps: list[StepResult]):
        super().__init__(ctx)
        self.steps = steps

    @property
    def output(self) -> pd.DataFrame | None:
        return self.steps[-1].output if self.steps else None

    @property
    def wall_s(self) -> float:
        return round(sum(s.wall_s for s in self.steps), 2)

    def report(self) -> pd.DataFrame:
        """Per-step statistics table."""
        return pd.DataFrame([{k: v for k, v in r.__dict__.items() if k != "output"}
                             for r in self.steps])


class Pipeline:
    """
    Runs steps in order.

    Each step is a `(name, fn)` pair; `fn` receives `ctx` (a dict holding the input
    tables and the outputs of all previous steps) and returns a DataFrame. This
    naturally supports steps with several inputs, e.g. joining the previous
    step's output with another table.

        p = Pipeline("optimized")
        p.add("sql_filter", lambda ctx: SQLFilter("price <= 100000").run(ctx["apartments"]), inputs="apartments")
        p.add("spatial_join", lambda ctx: SpatialJoin(500).run(ctx["sql_filter"], ctx["parks"]),
              inputs=["sql_filter", "parks"])
    """

    def __init__(self, name: str, tracker: CostTracker = TRACKER):
        self.name = name
        self.tracker = tracker
        self.steps: list[tuple[str, Callable[[dict], pd.DataFrame], bool, list[str] | None]] = []
        self.results: list[StepResult] = []

    def add(self, name: str, fn: Callable[[dict], pd.DataFrame], semantic: bool = False,
            inputs: str | list[str] | None = None) -> "Pipeline":
        input_keys = [inputs] if isinstance(inputs, str) else list(inputs) if inputs else None
        self.steps.append((name, fn, semantic, input_keys))
        return self

    def run(self, inputs: dict[str, pd.DataFrame], verbose: bool = True) -> PipelineResult:
        ctx = dict(inputs)
        results: list[StepResult] = []
        last_rows = len(next(iter(inputs.values()))) if len(inputs) == 1 else None

        for name, fn, semantic, input_keys in self.steps:
            if input_keys:
                rows_in = sum(len(ctx[k]) for k in input_keys if k in ctx)
            else:
                rows_in = last_rows if last_rows is not None else -1

            n_before = len(self.tracker.records)
            t0 = time.perf_counter()
            with self.tracker.scope(name):
                out = fn(ctx)
            wall = time.perf_counter() - t0

            step_recs = self.tracker.records[n_before:]
            real = [r for r in step_recs if not r.cached and not r.failed]
            cache_hits = sum(1 for r in step_recs if r.cached)
            failures = sum(1 for r in step_recs if r.failed or not r.parse_ok)

            res = StepResult(
                step=name, semantic=semantic,
                rows_in=rows_in,
                rows_out=len(out), wall_s=round(wall, 2),
                llm_calls=len(real),
                cache_hits=cache_hits,
                failures=failures,
                total_tokens=sum(r.prompt_tokens + r.output_tokens for r in real),
                output=out,
            )
            results.append(res)
            ctx[name] = out
            last_rows = len(out)
            if verbose:
                tag = "SEM" if semantic else "REL"
                print(f"[{self.name}] {tag} {name:<28} rows_in={res.rows_in:>6}  rows_out={len(out):>6}  "
                      f"llm_calls={res.llm_calls:>5}  cache={res.cache_hits:>4}  "
                      f"fail={res.failures:>3}  tokens={res.total_tokens:>8}  wall={wall:6.1f}s")

        self.results = results
        return PipelineResult(ctx, results)

    def report(self) -> pd.DataFrame:
        """Per-step statistics table from the most recent run."""
        return pd.DataFrame([{k: v for k, v in r.__dict__.items() if k != "output"}
                             for r in self.results])
