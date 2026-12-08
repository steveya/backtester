import pandas as pd
import pytest

from backtester.nested import nested_walk_forward, select_inner_candidate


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

    def score(inner, parameter):
        assert inner == folds[0].inner
        if parameter == 1.0:
            raise ValueError("infeasible")
        return 0.5

    result = select_inner_candidate(folds[0].inner, (1.0, 0.75, 0.5), score)
    assert result.parameter == 0.75
    assert result.trials[0].error == "infeasible"
    with pytest.raises(ValueError, match="Every inner trial failed"):
        select_inner_candidate(folds[0].inner, (1.0,), score)
