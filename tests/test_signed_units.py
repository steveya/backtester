import pandas as pd
import pytest

from backtester import signed_unit_ledger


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
