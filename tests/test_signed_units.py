import pandas as pd
import pytest

from backtester import ExecutionCosts, reconcile_signed_units, signed_unit_ledger


def test_signed_positions_drift_and_fees_use_the_fill_clock():
    dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"])
    marks = pd.DataFrame({"A": [1.1, 1.21, 1.2], "B": [1.0, 0.90, 0.9]}, index=dates)
    targets = pd.DataFrame({"A": [0.5, 0.0], "B": [-0.5, 0.0]}, index=dates[[0, 2]])
    fills = pd.DataFrame({"A": [1.0, 1.21], "B": [1.0, 0.9]}, index=targets.index)
    result = signed_unit_ledger(marks, fills, targets, fee_bps=10, short_financing_bps=365)
    assert result["nav"].tolist() == pytest.approx([1.049, 1.15385, 1.15275])
    assert result["trade_cost"].iloc[0] == pytest.approx(0.001)
    assert result["financing_cost"].iloc[1] == pytest.approx(0.00015 / 1.049)
    assert result["financing_cost"].iloc[2] == pytest.approx(0.000045 / 1.15385)
    assert result["gross"].iloc[2] == 0


def test_reject_misaligned_fills_and_nonpositive_prices():
    dates = pd.date_range("2024-01-01", periods=2)
    marks = pd.DataFrame({"A": [1.0, 1.1]}, index=dates)
    targets = pd.DataFrame({"A": [1.0]}, index=dates[:1])
    with pytest.raises(ValueError, match="aligned"):
        signed_unit_ledger(marks, marks.iloc[1:], targets, fee_bps=1)
    with pytest.raises(ValueError, match="positive finite price"):
        signed_unit_ledger(marks * 0, marks.iloc[:1], targets, fee_bps=1)


def test_separate_trade_costs_and_financing_reconcile_fills_cash_and_marks():
    dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"])
    marks = pd.DataFrame({"A": [1.1, 1.21, 1.2], "B": [1.0, 0.90, 0.9]}, index=dates)
    targets = pd.DataFrame({"A": [0.5, 0.0], "B": [-0.5, 0.0]}, index=dates[[0, 2]])
    fills = pd.DataFrame({"A": [1.0, 1.21], "B": [1.0, 0.9]}, index=targets.index)
    costs = ExecutionCosts(spread_bps=10, fee_bps=20, impact_bps=30, short_financing_bps=365)
    result = reconcile_signed_units(marks, fills, targets, costs=costs)
    ledger, trades = result.ledger, result.trades

    assert ledger["nav"].tolist() == pytest.approx([1.044, 1.14885, 1.142475])
    assert ledger["cash"].tolist() == pytest.approx([0.994, 0.99385, 1.142475])
    assert ledger["market_value"].tolist() == pytest.approx([0.05, 0.155, 0])
    assert ledger["spread_amount"].tolist() == pytest.approx([0.001, 0, 0.001055])
    assert ledger["fee_amount"].tolist() == pytest.approx([0.002, 0, 0.00211])
    assert ledger["impact_amount"].tolist() == pytest.approx([0.003, 0, 0.003165])
    assert ledger["financing_amount"].tolist() == pytest.approx([0, 0.00015, 0.000045])
    exit_trades = trades.loc[dates[-1]]
    assert exit_trades["delta_units"].to_dict() == {"A": -0.5, "B": 0.5}
    assert exit_trades["signed_notional"].to_dict() == pytest.approx({"A": -0.605, "B": 0.45})
    cost_columns = ["spread_amount", "fee_amount", "impact_amount"]
    trade_charges = trades.groupby(level=0)[cost_columns].sum().reindex(dates, fill_value=0)
    pd.testing.assert_frame_equal(trade_charges.rename_axis(None), ledger[cost_columns])
    assert (ledger["cash"] + ledger["market_value"]).tolist() == pytest.approx(ledger["nav"])
    signed_trade_cash = (
        trades.groupby(level=0)["signed_notional"].sum().reindex(dates, fill_value=0)
    )
    assert ledger["cash"].diff().iloc[1:].tolist() == pytest.approx(
        (
            -signed_trade_cash
            - ledger[["spread_amount", "fee_amount", "impact_amount", "financing_amount"]].sum(
                axis=1
            )
        ).iloc[1:]
    )
    legacy = signed_unit_ledger(marks, fills, targets, fee_bps=60, short_financing_bps=365)
    pd.testing.assert_frame_equal(ledger[legacy.columns], legacy)


@pytest.mark.parametrize("rate", [-0.1, float("inf"), float("nan"), True, "1"])
def test_component_cost_rates_must_be_finite_nonnegative_numbers(rate):
    with pytest.raises(ValueError, match="finite nonnegative"):
        ExecutionCosts(impact_bps=rate)
