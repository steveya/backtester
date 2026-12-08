from dataclasses import replace

import pandas as pd
import pytest

from backtester.nested import fold_view, nested_walk_forward, select_inner_candidate


def test_outer_and_inner_folds_respect_label_maturity_and_retain_tail():
    decisions = pd.date_range("2000-01-01", periods=30, freq="MS")
    ready = pd.Series(decisions + pd.DateOffset(months=2), index=decisions)
    folds = nested_walk_forward(
        decisions,
        ready,
        first_evaluation=decisions[16],
        outer_size=5,
        inner_size=3,
        inner_count=2,
        min_history=6,
    )
    assert [len(fold.outer.eval_dates) for fold in folds] == [5, 5, 4]
    for fold in folds:
        assert not fold.outer.eval_dates.intersection(fold.outer.train_dates).size
        for inner in fold.inner:
            assert inner.eval_dates.isin(fold.outer.train_dates).all()
            assert (ready.loc[inner.train_dates] <= inner.eval_dates[0]).all()
            assert inner.train_dates.max() < inner.eval_dates[0]


def test_failing_trial_is_recorded_and_ties_follow_frozen_grid_order():
    dates = pd.date_range("2000-01-01", periods=20, freq="MS")
    ready = pd.Series(dates, index=dates)
    folds = nested_walk_forward(
        dates,
        ready,
        first_evaluation=dates[12],
        outer_size=5,
        inner_size=2,
        inner_count=2,
        min_history=4,
    )
    data = pd.DataFrame({"return": range(len(dates))}, index=dates)

    def score(inner, parameter):
        assert inner[0].evaluation.index.equals(folds[0].inner[0].eval_dates)
        if parameter == 1.0:
            raise ValueError("infeasible")
        return 0.5

    result = select_inner_candidate(data, ready, folds[0], (1.0, 0.75, 0.5), score)
    assert result.parameter == 0.75
    assert result.trials[0].error == "infeasible"
    with pytest.raises(ValueError, match="Every inner trial failed"):
        select_inner_candidate(data, ready, folds[0], (1.0,), score)


def test_trial_views_exclude_outer_and_future_rows_and_isolate_mutations():
    dates = pd.date_range("2000-01-01", periods=30, freq="MS").delete([6, 11])
    ready = pd.Series(dates + pd.DateOffset(months=2), index=dates)
    fold = nested_walk_forward(
        dates,
        ready,
        first_evaluation=dates[16],
        outer_size=5,
        inner_size=3,
        inner_count=2,
        min_history=4,
        gap=1,
    )[0]
    data = pd.DataFrame({"return": range(len(dates))}, index=dates)

    def score(views, parameter):
        result = 0.0
        for view in views:
            assert view.evaluation.index.isin(fold.outer.train_dates).all()
            with pytest.raises(KeyError):
                view.training_at(fold.outer.eval_dates[0])
            for date in view.evaluation.index:
                candidates = dates[dates < date][: -fold.gap]
                expected = candidates[ready.loc[candidates] <= date]
                history = view.training_at(date)
                pd.testing.assert_index_equal(history.index, expected)
                result += history["return"].sum() + view.evaluation.at[date, "return"]
                history.iloc[:, 0] = -999
                history.index.asi8[0] += 1000
            view.evaluation.iloc[:, 0] = -999
            view.evaluation.index.asi8[0] += 1000
        return result + parameter

    result = select_inner_candidate(data, ready, fold, (0.0, 1.0), score)
    changed = data.copy()
    changed.loc[fold.outer.eval_dates[0] :, "return"] += 10_000
    assert select_inner_candidate(changed, ready, fold, (0.0, 1.0), score) == result
    assert result.parameter == 1.0
    assert result.trials[1].score == result.trials[0].score + 1.0
    assert (data["return"] >= 0).all()
    outer = fold_view(data, ready, fold.outer, gap=fold.gap)
    pd.testing.assert_index_equal(outer.evaluation.index, fold.outer.eval_dates)
    unsafe = replace(fold, inner=(fold.outer,))
    with pytest.raises(ValueError, match="inner evaluation"):
        select_inner_candidate(data, ready, unsafe, (1.0,), score)
    objects = data.assign(mutable=[[1] for _ in dates])
    with pytest.raises(ValueError, match="scalar values"):
        select_inner_candidate(objects, ready, fold, (1.0,), score)
