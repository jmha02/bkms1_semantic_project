"""
Operator and Pipeline base classes.

One rule: **every operator takes a table (pandas DataFrame) and returns a table.**
That is what lets relational operators (SQL filter, joins, ...) and semantic
operators (LLM filter, extraction, ...) be chained freely, like relational algebra.

A Pipeline records every intermediate table and per-step statistics
(rows in/out, wall time, LLM calls, tokens), which can be shown directly as the
"execution example (input, output, intermediate results)" in the final deck.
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
    total_tokens: int
    output: pd.DataFrame = field(repr=False)


class Pipeline:
    """
    Runs steps in order.

    Each step is a (name, fn) pair; `fn` receives `ctx` (a dict holding the input
    tables and the outputs of all previous steps) and returns a DataFrame. This
    naturally supports steps with several inputs, e.g. joining the previous
    step's output with another table.

        p = Pipeline("optimized")
        p.add("sql_filter", lambda ctx: SQLFilter("price <= 100000").run(ctx["apartments"]))
        p.add("spatial_join", lambda ctx: SpatialJoin(500).run(ctx["sql_filter"], ctx["parks"]))
    """

    def __init__(self, name: str, tracker: CostTracker = TRACKER):
        self.name = name
        self.tracker = tracker
        self.steps: list[tuple[str, Callable[[dict], pd.DataFrame], bool]] = []
        self.results: list[StepResult] = []

    def add(self, name: str, fn: Callable[[dict], pd.DataFrame], semantic: bool = False) -> "Pipeline":
        self.steps.append((name, fn, semantic))
        return self

    def run(self, inputs: dict[str, pd.DataFrame], verbose: bool = True) -> dict[str, pd.DataFrame]:
        ctx = dict(inputs)
        self.results = []
        last_rows = None
        for name, fn, semantic in self.steps:
            n_before = len(self.tracker.records)
            t0 = time.perf_counter()
            with self.tracker.scope(name):
                out = fn(ctx)
            wall = time.perf_counter() - t0
            new = [r for r in self.tracker.records[n_before:] if not r.cached]
            res = StepResult(
                step=name, semantic=semantic,
                rows_in=last_rows if last_rows is not None else -1,
                rows_out=len(out), wall_s=round(wall, 2),
                llm_calls=len(new),
                total_tokens=sum(r.prompt_tokens + r.output_tokens for r in new),
                output=out,
            )
            self.results.append(res)
            ctx[name] = out
            last_rows = len(out)
            if verbose:
                tag = "SEM" if semantic else "REL"
                print(f"[{self.name}] {tag} {name:<28} rows_out={len(out):>6}  "
                      f"llm_calls={res.llm_calls:>5}  tokens={res.total_tokens:>8}  wall={wall:6.1f}s")
        return ctx

    def report(self) -> pd.DataFrame:
        """Per-step statistics table."""
        return pd.DataFrame([{k: v for k, v in r.__dict__.items() if k != "output"}
                             for r in self.results])
