"""Mark-to-market accounting for positions held in signed units."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import NamedTuple

import numpy as np
import pandas as pd


class TradeCostAmounts(NamedTuple):
    """Cash charges in the portfolio accounting currency."""

    spread: float
    fee: float
    impact: float

    @property
    def total(self) -> float:
        return self.spread + self.fee + self.impact


@dataclass(frozen=True)
class ExecutionCosts:
    """One-way trade charges and an annual, short-only financing charge in bps."""

    spread_bps: float = 0.0
    fee_bps: float = 0.0
    impact_bps: float = 0.0
    short_financing_bps: float = 0.0

    def __post_init__(self) -> None:
        for value in (self.spread_bps, self.fee_bps, self.impact_bps, self.short_financing_bps):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError("Cost components must be finite nonnegative numbers")

    def trade_amounts(self, absolute_notional: float) -> TradeCostAmounts:
        """Apply the one-way rates to absolute traded notional at the fill clock."""
        if not isfinite(absolute_notional) or absolute_notional < 0:
            raise ValueError("Traded notional must be finite and nonnegative")
        return TradeCostAmounts(
            absolute_notional * self.spread_bps / 1e4,
            absolute_notional * self.fee_bps / 1e4,
            absolute_notional * self.impact_bps / 1e4,
        )


@dataclass(frozen=True)
class SignedUnitExecution:
    """Reporting ledger and per-asset trade rows keyed by their reporting marks."""

    ledger: pd.DataFrame
    trades: pd.DataFrame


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
        not np.isfinite([fee_bps, short_financing_bps]).all()
        or min(fee_bps, short_financing_bps) < 0
    ):
        raise ValueError("Cost rates must be finite and nonnegative")
    costs = ExecutionCosts(fee_bps=float(fee_bps), short_financing_bps=float(short_financing_bps))
    return _run(marks, fills, targets, costs, audit=False).ledger


def reconcile_signed_units(
    marks: pd.DataFrame,
    fills: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    costs: ExecutionCosts,
) -> SignedUnitExecution:
    """Return the signed-unit ledger, cash charges and trades for an explicit cost scenario.

    Supply reference fill prices before the separately modeled spread and impact.
    If those costs are already embedded in the fill prices, leave their add-ons at zero.
    The accounting uses the same sizing, marks and short financing as signed_unit_ledger.
    """
    return _run(marks, fills, targets, costs, audit=True)


def _run(
    marks: pd.DataFrame,
    fills: pd.DataFrame,
    targets: pd.DataFrame,
    costs: ExecutionCosts,
    *,
    audit: bool,
) -> SignedUnitExecution:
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
    audit_rows = []
    trades = []
    for i, price in enumerate(prices):
        financing = 0.0
        if i and costs.short_financing_bps:
            elapsed = (marks.index[i] - marks.index[i - 1]).days
            prior_short = np.maximum(-units, 0.0) @ prices[i - 1]
            financing = float(prior_short * costs.short_financing_bps / 1e4 * elapsed / 365)
            cash -= financing
        turnover, notional = 0.0, 0.0
        amounts = TradeCostAmounts(0.0, 0.0, 0.0)
        if (event := events.get(i)) is not None:
            fill = fill_prices[event]
            equity = cash + units @ fill
            if equity <= 0:
                raise ValueError(f"Nonpositive portfolio equity before trading at {marks.index[i]}")
            new_units = equity * weights[event] / fill
            delta = (new_units - units) * fill
            notional = np.abs(delta).sum()
            turnover = notional / equity
            amounts = costs.trade_amounts(notional)
            cash -= float(delta.sum() + amounts.total)
            if audit:
                for j in np.flatnonzero(delta):
                    trades.append(
                        (
                            marks.index[i],
                            marks.columns[j],
                            fill[j],
                            new_units[j] - units[j],
                            delta[j],
                            *costs.trade_amounts(abs(delta[j])),
                        )
                    )
            units = new_units
        value = units * price
        market_value = value.sum()
        nav = float(cash + market_value)
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f"Nonpositive portfolio equity at {marks.index[i]}")
        rows.append(
            (
                nav / prior_nav - 1,
                turnover,
                amounts.total / prior_nav,
                financing / prior_nav,
                np.abs(value).sum() / nav,
                nav,
            )
        )
        if audit:
            audit_rows.append((cash, market_value, notional, *amounts, financing))
        prior_nav = nav
    ledger = pd.DataFrame(
        rows,
        index=marks.index,
        columns=["net_return", "turnover", "trade_cost", "financing_cost", "gross", "nav"],
    )
    if audit:
        ledger[
            [
                "cash",
                "market_value",
                "traded_notional",
                "spread_amount",
                "fee_amount",
                "impact_amount",
                "financing_amount",
            ]
        ] = audit_rows
    trade_log = pd.DataFrame(
        trades,
        columns=[
            "mark_at",
            "asset",
            "fill_price",
            "delta_units",
            "signed_notional",
            "spread_amount",
            "fee_amount",
            "impact_amount",
        ],
    ).set_index(["mark_at", "asset"])
    return SignedUnitExecution(ledger, trade_log)
