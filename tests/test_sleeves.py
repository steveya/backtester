import numpy as np
import pandas as pd
import pytest

from backtester.sleeves import sleeve_ledger


def test_drift_and_cost_reconciliation_survive_segment_boundaries():
    dates = pd.date_range("2020-01-01", periods=2, freq="MS")
    targets = pd.DataFrame([[0.6, 0.6], [0.6, 0.6]], index=dates, columns=["A", "B"])
    gross = pd.DataFrame([[0.1, 0.0], [0.0, 0.0]], index=dates, columns=targets.columns)
    net = gross - 0.01
    costs = dict(turnover_bps=10, financing_bps=60)
    result = sleeve_ledger(targets, gross, net, **costs)
    first = result.periods.iloc[0]
    assert first["gross_return"] == pytest.approx(0.06)
    assert first["embedded_cost"] == pytest.approx(0.012)
    assert first["incremental_cost"] == pytest.approx(0.0012)
    assert first["financing_cost"] == pytest.approx(0.0001)
    assert first["net_return"] == pytest.approx(0.0467)
    prior = 0.6 * np.array([1.09, 0.99]) / 1.0467
    assert result.periods["turnover"].iloc[1] == pytest.approx(np.abs(0.6 - prior).sum())
    segment = sleeve_ledger(targets.iloc[:1], gross.iloc[:1], net.iloc[:1], **costs)
    continuation = sleeve_ledger(
        targets.iloc[1:],
        gross.iloc[1:],
        net.iloc[1:],
        **costs,
        initial_weights=segment.ending_weights,
    )
    pd.testing.assert_frame_equal(continuation.periods, result.periods.iloc[1:])


def test_missing_held_return_errors_but_unheld_missing_is_ignored():
    target = pd.DataFrame({"A": [0.5], "B": [0.0]})
    panel = pd.DataFrame({"A": [0.1], "B": [np.nan]})
    costs = dict(turnover_bps=0.0, financing_bps=0.0)
    assert sleeve_ledger(target, panel, panel, **costs).periods.net_return.iloc[0] == 0.05
    with pytest.raises(ValueError, match="unknown return"):
        sleeve_ledger(target + 0.01, panel, panel, **costs)


def test_paired_block_interval_is_deterministic_and_rejects_alignment_errors():
    from backtester.statistical import paired_block_sharpe_interval

    sample = pd.Series(np.linspace(-0.05, 0.05, 30))
    assert paired_block_sharpe_interval(sample, sample, block_length=6, draws=100, seed=12) == (
        0.0,
        0.0,
    )
    with pytest.raises(ValueError, match="unaligned"):
        paired_block_sharpe_interval(sample, sample.iloc[::-1], block_length=6, draws=100, seed=12)
