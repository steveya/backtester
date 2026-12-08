"""Mark-to-market accounting for positions held in signed units."""

from __future__ import annotations

import numpy as np
import pandas as pd


def signed_unit_ledger(
    marks: pd.DataFrame,
    fills: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    fee_bps: float,
    short_financing_bps: float = 0.0,
) -> pd.DataFrame:
    """Track signed units and cash using predetermined fills and common marks.

    Both price panels are expressed in the portfolio accounting currency.
    Each target row contains pre-cost NAV fractions and uses the given fill
    prices before the corresponding reporting mark. Costs are charged on
    absolute traded notional. The optional short charge uses the preceding
    short notional and whole elapsed 24-hour periods on an ACT/365 basis.
    The strategy chooses which fills and marks were observable or executable.
    """
    if (
        marks.empty
        or targets.empty
        or not isinstance(marks.index, pd.DatetimeIndex)
        or not isinstance(targets.index, pd.DatetimeIndex)
        or marks.index.hasnans
        or targets.index.hasnans
        or not marks.columns.is_unique
        or not marks.index.is_unique
        or not marks.index.is_monotonic_increasing
        or not targets.index.is_unique
        or not targets.index.is_monotonic_increasing
        or not targets.index.isin(marks.index).all()
        or not fills.index.equals(targets.index)
        or not targets.columns.equals(marks.columns)
        or not fills.columns.equals(marks.columns)
    ):
        raise ValueError("Fill, mark and target inputs must have aligned assets and dates")
    if (
        not np.isfinite([fee_bps, short_financing_bps]).all()
        or min(fee_bps, short_financing_bps) < 0
    ):
        raise ValueError("Cost rates must be finite and nonnegative")
    prices, fill_prices, weights = (
        frame.to_numpy(dtype=float) for frame in (marks, fills, targets)
    )
    if (
        not all(np.isfinite(array).all() for array in (prices, fill_prices, weights))
        or (prices <= 0).any()
        or (fill_prices <= 0).any()
    ):
        raise ValueError("Targets require complete weights and positive finite price marks")

    events = dict(zip(marks.index.get_indexer(targets.index), range(len(targets)), strict=True))
    units = np.zeros(marks.shape[1])
    prior_nav, cash = 1.0, 1.0
    rows = []
    for i, price in enumerate(prices):
        financing = 0.0
        if i and short_financing_bps:
            elapsed = (marks.index[i] - marks.index[i - 1]).days
            prior_short = np.maximum(-units, 0.0) @ prices[i - 1]
            financing = float(prior_short * short_financing_bps / 1e4 * elapsed / 365)
            cash -= financing
        turnover, trade_cost = 0.0, 0.0
        if (event := events.get(i)) is not None:
            fill = fill_prices[event]
            equity = cash + units @ fill
            if equity <= 0:
                raise ValueError(f"Nonpositive portfolio equity before trading at {marks.index[i]}")
            new_units = equity * weights[event] / fill
            delta = (new_units - units) * fill
            notional = np.abs(delta).sum()
            turnover = notional / equity
            trade_cost = notional * fee_bps / 1e4
            cash -= float(delta.sum() + trade_cost)
            units = new_units
        value = units * price
        nav = float(cash + value.sum())
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f"Nonpositive portfolio equity at {marks.index[i]}")
        rows.append(
            (
                nav / prior_nav - 1,
                turnover,
                trade_cost / prior_nav,
                financing / prior_nav,
                np.abs(value).sum() / nav,
                nav,
            )
        )
        prior_nav = nav
    return pd.DataFrame(
        rows,
        index=marks.index,
        columns=["net_return", "turnover", "trade_cost", "financing_cost", "gross", "nav"],
    )
