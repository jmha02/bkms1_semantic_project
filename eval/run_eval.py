"""
Run pipeline configurations over the evaluation queries and record per-query results.

For every (config, query) one JSON line is appended to <out-dir>/<config>.jsonl with:
  - parser slots vs gold slots (QueryParser accuracy)
  - predicted vs gold apartment set (end-to-end accuracy), top-k list
  - park-level confusion counts on the gold candidate parks (semantic filter accuracy)
  - cost: LLM calls, prompt/output tokens, cache hits, failures, wall time, calls per model

Runs are resumable: queries already in the jsonl file are skipped, so the cost recorded
is always the first (cold) run. Delete the file to re-run a config.

Usage:
    python eval/run_eval.py --split test                                        # team configs
    python eval/run_eval.py --configs Baseline2_Unoptimized,Optimized_Large --sample 30   # expensive, subset
    python eval/run_eval.py --configs all --mock --limit 10                     # offline smoke test
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import tempfile
import time
import traceback
from pathlib import Path

import pandas as pd

from common import DEFAULT_DATA_DIR, EVAL_DIR, ROOT, load_eval_tables, read_jsonl
from semop import (CostTracker, LLMClient, ParsedQuery, QueryParser, build_baseline1_keyword,
                   build_baseline2_unoptimized, build_baseline_rag, build_optimized,
                   build_semantic_condition)

# Team configs use the pipeline names of semop/domain.py and the settings of
# scripts/run_rag_benchmark.py: RAG judged by the large model with k=20 (global) / k=5
# (pushdown); cascade band 0.3-0.7 with summary, cold run on an empty per-query cache
# followed by a warm re-run (warm_* fields = the team's "Optimized_Cached").
TEAM_CONFIGS = ["Baseline1_Keyword", "Baseline_RAG_Global", "Baseline_RAG_Pushdown",
                "Optimized_Pushdown", "Optimized_Cascade"]
# Extra analysis configs: no-pushdown cost, large model alone, wide cascade band (0.2-0.9),
# and cache reuse across queries.
EXTRA_CONFIGS = ["Baseline2_Unoptimized", "Optimized_Large", "Optimized_Cascade_Wide",
                 "Optimized_Cascade_Wide_Cached"]
CONFIGS = TEAM_CONFIGS + EXTRA_CONFIGS
TEAM_RAG = {"Baseline_RAG_Global": (False, 20), "Baseline_RAG_Pushdown": (True, 5)}
WARM_CONFIGS = {"Optimized_Cascade"}
CACHED_CONFIGS = {"Optimized_Cascade_Wide_Cached"}


def build(cfg: str, pq: ParsedQuery, client, a, tracker: CostTracker, data_dir: str):
    common = dict(top_k=a.top_k, tracker=tracker)
    if cfg == "Baseline1_Keyword":
        return build_baseline1_keyword(pq, walking_data_dir=data_dir, **common)
    if cfg in TEAM_RAG:
        pushdown, k = TEAM_RAG[cfg]
        return build_baseline_rag(pq, client, model=a.large_model, embed_model=a.embed_model,
                                  top_k_retrieve=k, pushdown=pushdown, **common)
    if cfg == "Optimized_Cascade":
        return build_optimized(pq, client, model=a.small_model, cascade_model=a.large_model,
                               lo=0.30, hi=0.70, with_summary=True, max_workers=a.workers,
                               walking_data_dir=data_dir, **common)
    if cfg == "Baseline2_Unoptimized":
        return build_baseline2_unoptimized(pq, client, model=a.small_model, max_workers=a.workers,
                                           walking_data_dir=data_dir, **common)
    model = a.large_model if cfg == "Optimized_Large" else a.small_model
    cascade = a.large_model if cfg.startswith("Optimized_Cascade_Wide") else None
    return build_optimized(pq, client, model=model, cascade_model=cascade, max_workers=a.workers,
                           walking_data_dir=data_dir, **common)


# Parsed-tag markers for conditions that are not one of the canonical tags.
FREE_TAG, ANY_TAG = "<free>", "<any>"


def from_gold_slots(slots, query):
    """Oracle conditions isolate operator quality from parser quality (not E2E).

    Uses the same `build_semantic_condition` helper as `QueryParser.parse_rule` so that
    gold-slot vs rule-parser differences reflect parser accuracy rather than prompt wording.
    """
    park, hospital = slots['park'], slots['hospital']
    pq = ParsedQuery(district=slots['district'], max_price_manwon=slots['max_price_manwon'],
                     raw_query=query, parser_source='gold',
                     semantic_tags=list(slots['tags']), hospital_max_dist_m=None,
                     require_large_hospital=False,
                     semantic_condition=build_semantic_condition(slots['tags']))
    if park:
        pq.park_max_dist_m = park['dist_m']
        pq.park_max_walk_m = park['dist_m'] if park['mode'] == 'walk' else None
        pq.avoid_crossings = park['avoid_crossings']
    else:
        pq.park_max_dist_m = pq.semantic_condition = None
        pq.park_condition_kind = "none"
    if hospital:
        pq.hospital_max_dist_m = hospital['dist_m']
        pq.require_large_hospital = hospital['large']
    return pq


def parsed_slots(pq: ParsedQuery) -> dict:
    if not pq.has_park:
        tags = []
    elif pq.semantic_tags:
        tags = list(pq.semantic_tags)
    else:   # no canonical tag: the query's own words / park + distance only / default condition
        tags = {"free": [FREE_TAG], "any": [ANY_TAG]}.get(pq.park_condition_kind, [])
    walk = pq.park_max_walk_m is not None
    park = None
    if pq.has_park:
        park = {"mode": "walk" if walk else "straight",
                "dist_m": float(pq.park_max_walk_m if walk else pq.park_max_dist_m),
                "avoid_crossings": bool(pq.avoid_crossings)}
    return {
        "district": pq.district, "max_price_manwon": pq.max_price_manwon,
        "park": park,
        "tags": sorted(tags),
        "hospital": None if pq.hospital_max_dist_m is None else
        {"dist_m": float(pq.hospital_max_dist_m), "large": bool(pq.require_large_hospital)},
    }


def slot_match(pred: dict, gold: dict, *, strict_tags: bool = False) -> dict:
    """True/False per slot. The tag slot is None (not scored) when the parser passed the
    query's own words to the park judge for a query with gold tags: whether such a sentence
    means "water"/"senior"/... is judged by the park-level metrics, not here."""
    g = {**gold, "tags": sorted(gold["tags"])}
    out = {k: pred[k] == g[k] for k in ("district", "max_price_manwon", "park", "tags", "hospital")}
    if not strict_tags and pred["tags"] == [FREE_TAG] and g["tags"]:
        out["tags"] = None
    return out


def set_prf(pred: set, gold: set) -> dict:
    if not pred and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def survivors(res) -> set:
    """Park ids in the table fed into `agg_apartments` = parks the pipeline accepted."""
    names = [s.step for s in res.steps]
    if "agg_apartments" not in names:
        return set()
    df = res.steps[names.index("agg_apartments") - 1].output
    return set(df["park_park_id"].astype(str)) if "park_park_id" in df.columns else set()


def run_one(cfg, q, gold, tables, client, a) -> dict:
    tracker = CostTracker()
    tmp = None
    if cfg in WARM_CONFIGS and not a.mock:
        tmp = tempfile.TemporaryDirectory()
        client = LLMClient(cache_path=os.path.join(tmp.name, "cache.sqlite"), use_cache=True)
    client.tracker = tracker
    gold_slots = json.loads(q["slots"])
    parse_start = time.perf_counter()
    parse_error = None
    try:
        pq = (from_gold_slots(gold_slots, q["query"]) if a.parser == "gold" else
              QueryParser.parse_rule(q["query"]) if a.parser == "rule" else
              # rule parser + one LLM call for unknown park wording (default of scripts/run_query.py)
              QueryParser.refine_park_condition(QueryParser.parse_rule(q["query"]), client, a.large_model)
              if a.parser == "refine" else
              QueryParser().parse(q["query"], client=client, model=getattr(a, "parser_model", a.small_model), strategy=getattr(a, "parser_strategy", "grounded")))
    except Exception as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
        pq = ParsedQuery(parser_source="failed")
    parse_wall = time.perf_counter() - parse_start
    pslots = parsed_slots(pq)
    # Hybrid explicitly predicts tags. Free text alone is not an exact tag prediction.
    strict = a.parser == "llm" and getattr(a, "parser_strategy", None) == "hybrid"
    sm = slot_match(pslots, gold_slots, strict_tags=strict) if parse_error is None else {k: False for k in pslots}
    rec = {"config": cfg, "qid": q["qid"], "group": q["group"], "form": q["form"],
           "category": q["category"], "split": q["split"], "parsed_slots": pslots,
           "parser": a.parser,
           "parser_strategy": getattr(a, "parser_strategy", "grounded") if a.parser == "llm" else None,
           "intent": asdict(pq.intent) if pq.intent else None,
           "parser_error": parse_error, "parser_wall_s": parse_wall,
           "parser_calls": sum(not r.cached for r in tracker.records),
           "parser_tokens": sum(r.prompt_tokens + r.output_tokens for r in tracker.records),
           "defaults_applied": pq.defaults_applied, "parse_warnings": pq.parse_warnings,
           "slot_match": sm, "parse_ok": all(v for v in sm.values() if v is not None)}

    t0 = time.perf_counter()
    pipe = None
    try:
        if parse_error:
            raise ValueError(parse_error)
        pipe = build(cfg, pq, client, a, tracker, a.data_dir)
        res = pipe.run(tables, verbose=False)
        err = None
    except Exception as e:  # keep going; the failure itself is a result
        res, err = None, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    rec["pipeline_wall_s"] = round(time.perf_counter() - t0, 2)
    rec["wall_s"] = rec["pipeline_wall_s"] + parse_wall
    rec["error"] = err

    gold_apts = set(gold["gold_apts"])
    if res is not None and "agg_apartments" in res:
        pred_apts = set(res["agg_apartments"]["apt_id"].astype(str))
        ranked = res["score_rank"]["apt_id"].astype(str).tolist() if "score_rank" in res else []
    else:
        pred_apts, ranked = set(), []
    rec.update({"pred_apts": sorted(pred_apts), "ranked": ranked, "n_gold": len(gold_apts),
                "n_pred": len(pred_apts), "exact_match": pred_apts == gold_apts,
                **set_prf(pred_apts, gold_apts)})
    for k in (1, 3, 5):
        top = ranked[:k]
        rec[f"P@{k}"] = (sum(x in gold_apts for x in top) / len(top)) if top else float(not gold_apts)

    # An execution failure is not a correct empty answer, even if gold is empty.
    if err is not None:
        rec.update(precision=0.0, recall=0.0, f1=0.0, exact_match=False)
        for k in (1, 3, 5):
            rec[f"P@{k}"] = 0.0

    # Park-level confusion on gold candidate parks (meaningful when the parse is correct).
    acc = survivors(res) if res is not None else set()
    cand, pos = set(gold["candidate_parks"]), set(gold["positive_parks"])
    rec.update({"park_tp": len(cand & pos & acc), "park_fp": len((cand - pos) & acc),
                "park_fn": len((cand & pos) - acc), "park_tn": len(cand - pos - acc)})

    tot = tracker.summary()[0] if tracker.records else {}
    rec.update({"llm_calls": tot.get("llm_calls", 0), "cache_hits": tot.get("cache_hits", 0),
                "failures": tot.get("failures", 0), "prompt_tokens": tot.get("prompt_tokens", 0),
                "output_tokens": tot.get("output_tokens", 0), "total_tokens": tot.get("total_tokens", 0),
                "llm_time_s": tot.get("llm_time_s", 0.0),
                "calls_by_model": {r["model"]: r["llm_calls"] for r in tracker.summary(by="model")}})

    if tmp is not None:
        # Warm re-run of the same query on the cache filled by the cold run.
        if err is None:
            warm = CostTracker()
            client.tracker = warm
            pipe.tracker = warm
            t1 = time.perf_counter()
            pipe.run(tables, verbose=False)
            w = warm.summary()[0] if warm.records else {}
            rec.update({"warm_wall_s": round(time.perf_counter() - t1, 2),
                        "warm_llm_calls": w.get("llm_calls", 0),
                        "warm_cache_hits": w.get("cache_hits", 0),
                        "warm_total_tokens": w.get("total_tokens", 0)})
        tmp.cleanup()
    return rec


def select_queries(qs: pd.DataFrame, a) -> pd.DataFrame:
    if a.split != "all":
        qs = qs[qs["split"] == a.split]
    if a.categories:
        qs = qs[qs["category"].isin(a.categories.split(","))]
    if a.sample:
        # Stratified by category, whole paraphrase groups kept together.
        groups = qs.drop_duplicates("group")
        per = max(1, round(a.sample / groups["category"].nunique() / 2))
        keep = groups.groupby("category", group_keys=False).apply(
            lambda g: g.sample(min(len(g), per), random_state=0), include_groups=False)["group"]
        qs = qs[qs["group"].isin(set(keep))]
    if a.limit:
        qs = qs.head(a.limit)
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="team",
                    help=f"'team', 'all' or comma list of: {','.join(CONFIGS)}")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--queries", default=str(EVAL_DIR / "queries.csv"))
    ap.add_argument("--gold", default=str(EVAL_DIR / "gold.jsonl"))
    ap.add_argument("--scope", choices=["labeled", "all"], default="labeled",
                    help="must match the scope build_gold.py was run with")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--categories", default=None)
    ap.add_argument("--sample", type=int, default=None, help="stratified subset of ~N queries")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--parser", choices=["rule", "refine", "llm", "gold"], default="rule",
                    help="rule: regex parser only; refine: rule + LLM park-condition sentence for wording "
                         "the rules do not know (default of scripts/run_query.py); llm: LLM parser, see "
                         "--parser-strategy; gold: gold slots, no parser")
    ap.add_argument("--parser-strategy", choices=["hybrid", "grounded", "extract"], default="hybrid")
    ap.add_argument("--parser-model", default="qwen3.5:9b")
    ap.add_argument("--small-model", default="qwen3.5:2b")
    ap.add_argument("--large-model", default="qwen3.5:9b")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mock", action="store_true", help="offline deterministic mock LLM (smoke test)")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "eval"))
    a = ap.parse_args()

    if a.mock and a.parser == "llm":
        ap.error("--mock에는 --parser rule 또는 --parser gold를 명시하세요 (LLM 파서 검증은 실제 모델 필요).")

    cfgs = {"all": CONFIGS, "team": TEAM_CONFIGS}.get(a.configs) or a.configs.split(",")
    unknown = set(cfgs) - set(CONFIGS)
    if unknown:
        ap.error(f"unknown configs: {sorted(unknown)}")
    out_dir = Path(a.out_dir) / (a.parser + ("_" + a.parser_strategy if a.parser == "llm" else "")) / ("mock" if a.mock else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = load_eval_tables(a.data_dir, scope=a.scope)
    gold = {g["qid"]: g for g in read_jsonl(a.gold)}
    if next(iter(gold.values()))["scope"] != a.scope:
        ap.error("gold.jsonl was built with a different --scope; re-run build_gold.py")
    qs = select_queries(pd.read_csv(a.queries), a)
    print(f"{len(qs)} queries x {len(cfgs)} configs -> {out_dir}")

    for cfg in cfgs:
        path = out_dir / f"{cfg}.jsonl"
        done = {r["qid"] for r in read_jsonl(path)} if path.exists() else set()
        if a.mock:
            import sys
            sys.path.insert(0, str(ROOT / "tests"))
            from test_domain import DeterministicMockClient
            client = DeterministicMockClient(CostTracker(), use_cache=cfg in CACHED_CONFIGS)
            a.embed_model = None   # RAGFilter falls back to TF-IDF retrieval
        else:
            cache = str(out_dir / f"cache_{cfg}.sqlite") if cfg in CACHED_CONFIGS else None
            client = LLMClient(cache_path=cache, use_cache=cache is not None)
        todo = qs[~qs["qid"].isin(done)]
        print(f"[{cfg}] {len(done)} done, {len(todo)} to run")
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(todo.to_dict("records"), 1):
                rec = run_one(cfg, q, gold[q["qid"]], tables, client, a)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  [{cfg}] {i}/{len(todo)} {q['qid']} f1={rec['f1']:.2f} "
                      f"calls={rec['llm_calls']} wall={rec['wall_s']}s{' ERR' if rec['error'] else ''}")


if __name__ == "__main__":
    main()
