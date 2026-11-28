import pandas as pd
import pytest

from semop.eval import field_accuracy, precision_recall_f1
from semop.llm import CallRecord, CostTracker
from semop.ops_relational import GroupAgg, ScoreRank, SpatialJoin, SQLFilter
from semop.pipeline import Pipeline


def test_spatial_join_normal_left_and_empty_schema():
    apts = pd.DataFrame([
        {"apt_id": 1, "lat": 37.5000, "lon": 127.0000},
        {"apt_id": 2, "lat": 37.6000, "lon": 127.0000},
    ])
    parks = pd.DataFrame([
        {"park_id": "p1", "lat": 37.5010, "lon": 127.0000},
    ])

    inner = SpatialJoin(max_dist_m=500).run(apts, parks)
    assert list(inner["apt_id"]) == [1]
    assert "r_park_id" in inner.columns
    assert inner.iloc[0]["dist_m"] < 500

    left = SpatialJoin(max_dist_m=500, how="left").run(apts, parks)
    assert list(left["apt_id"]) == [1, 2]
    assert pd.isna(left.iloc[1]["r_park_id"])

    # Empty right table must still preserve r_ columns for downstream operators
    empty_r = SpatialJoin(max_dist_m=500).run(apts, parks.iloc[0:0])
    assert len(empty_r) == 0
    assert {"apt_id", "r_park_id", "dist_m"}.issubset(empty_r.columns)

    empty_l_left = SpatialJoin(max_dist_m=500, how="left").run(apts.iloc[0:0], parks)
    assert len(empty_l_left) == 0
    assert {"apt_id", "r_park_id", "dist_m"}.issubset(empty_l_left.columns)


def test_group_agg_and_score_rank():
    df = pd.DataFrame([
        {"apt": "A", "dist": 100.0, "trees": 10},
        {"apt": "A", "dist": 200.0, "trees": 20},
        {"apt": "B", "dist": 300.0, "trees": 5},
    ])
    grouped = GroupAgg(["apt"], {"min_dist": ("dist", "min"), "n": ("trees", "count")}).run(df)
    assert len(grouped) == 2

    ranked = ScoreRank({"min_dist": -0.5, "n": 0.5}, k=1).run(grouped)
    assert len(ranked) == 1
    assert ranked.iloc[0]["apt"] == "A"

    empty_ranked = ScoreRank({"min_dist": -1.0}, k=5).run(grouped.iloc[0:0])
    assert len(empty_ranked) == 0
    assert "score" in empty_ranked.columns


def test_sql_filter_if_duckdb_available():
    pytest.importorskip("duckdb")
    df = pd.DataFrame([{"id": 1, "price": 50}, {"id": 2, "price": 150}])
    out = SQLFilter("price <= 100").run(df)
    assert list(out["id"]) == [1]


def test_pipeline_result_tracks_rows_in_cache_and_failures():
    tracker = CostTracker()
    p = Pipeline("demo", tracker=tracker)
    p.add("filter_a", lambda ctx: ctx["apts"][ctx["apts"]["price"] <= 100], inputs="apts")

    def fake_sem(ctx):
        with tracker.scope("sem_step"):
            tracker.add(CallRecord("sem_step", "m", 10, 5, 0.2, cached=False, failed=False, parse_ok=True))
            tracker.add(CallRecord("sem_step", "m", 0, 0, 0.0, cached=True, failed=False, parse_ok=True))
            tracker.add(CallRecord("sem_step", "m", 0, 0, 0.0, cached=False, failed=True, parse_ok=False))
        return ctx["filter_a"]

    p.add("sem_step", fake_sem, semantic=True, inputs="filter_a")

    apts = pd.DataFrame([{"id": 1, "price": 50}, {"id": 2, "price": 150}])
    res = p.run({"apts": apts}, verbose=False)

    # Backwards-compatible dict access + independent PipelineResult methods
    assert len(res["filter_a"]) == 1
    assert len(res.output) == 1
    rep = res.report().set_index("step")
    assert rep.loc["filter_a", "rows_in"] == 2
    assert rep.loc["filter_a", "rows_out"] == 1
    assert rep.loc["sem_step", "rows_in"] == 1
    assert rep.loc["sem_step", "llm_calls"] == 1
    assert rep.loc["sem_step", "cache_hits"] == 1
    assert rep.loc["sem_step", "failures"] == 1
    assert rep.loc["sem_step", "total_tokens"] == 15


def test_eval_metrics():
    set_scores = precision_recall_f1({1, 2, 3}, {2, 3, 4})
    assert pytest.approx(set_scores["precision"], 1e-6) == 2 / 3
    assert pytest.approx(set_scores["recall"], 1e-6) == 2 / 3

    bool_scores = precision_recall_f1([True, False, True, False], [True, True, False, False])
    assert bool_scores["accuracy"] == 0.5
    assert bool_scores["f1"] == 0.5

    pred_df = pd.DataFrame({"id": [1, 2], "water": [True, False], "slope": ["flat", None]})
    truth_df = pd.DataFrame({"id": [2, 1], "water": [True, True], "slope": [None, "flat"]})
    fa = field_accuracy(pred_df, truth_df, ["water", "slope"], id_col="id")
    assert fa["water"] == 0.5
    assert fa["slope"] == 1.0
    assert fa["macro_avg"] == 0.75
