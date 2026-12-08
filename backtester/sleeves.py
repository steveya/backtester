"""Accounting for periodic allocations of precomputed gross and net sleeves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SleeveLedger:
    periods: pd.DataFrame
    gross_contributions: pd.DataFrame
    embedded_contributions: pd.DataFrame
    pretrade_weights: pd.DataFrame
    ending_weights: pd.Series


def sleeve_ledger(
    targets: pd.DataFrame,
    gross: pd.DataFrame,
    net: pd.DataFrame,
    *,
    turnover_bps: float,
    financing_bps: float,
    periods_per_year: int = 12,
    initial_weights: pd.Series | None = None,
    target_available_at: pd.Series | None = None,
) -> SleeveLedger:
    """Book exposure from targets set before each return, with cash financing at period end.

    Turnover is the sum of absolute risky-sleeve trades as fractions of starting
    wealth. Sleeve NAV drifts with net returns. Allocator costs are paid from
    cash and affect the denominator for the next portfolio weights. The caller
    supplies targets aligned with the subsequent return periods. If availability
    is supplied, each row index is its decision time and the target must be
    available by then.
    """
    if (
        periods_per_year < 1
        or min(turnover_bps, financing_bps) < 0
        or not np.isfinite([turnover_bps, financing_bps]).all()
    ):
        raise ValueError("Invalid costs or annualization frequency")
    if (
        targets.empty
        or not targets.index.is_unique
        or targets.index.hasnans
        or not targets.index.is_monotonic_increasing
        or not targets.columns.is_unique
        or not gross.index.equals(targets.index)
        or not net.index.equals(targets.index)
        or not gross.columns.equals(targets.columns)
        or not net.columns.equals(targets.columns)
    ):
        raise ValueError("Targets and return histories must be unique, ordered and aligned")
    if target_available_at is not None:
        if (
            not isinstance(targets.index, pd.DatetimeIndex)
            or not target_available_at.index.equals(targets.index)
            or not pd.api.types.is_datetime64_any_dtype(target_available_at.dtype)
            or target_available_at.isna().any()
            or (target_available_at.dt.tz is None) != (targets.index.tz is None)
            or (target_available_at > targets.index).any()
        ):
            raise ValueError("Each target must have been available by its decision time")
    weights = targets.to_numpy(dtype=float)
    gross_values, net_values = gross.to_numpy(dtype=float), net.to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Targets must be finite, long-only risky weights")
    held = weights != 0.0
    if not np.isfinite(gross_values[held]).all() or not np.isfinite(net_values[held]).all():
        raise ValueError("A held sleeve has an unknown return")
    if (net_values[held] <= -1).any():
        raise ValueError("A held sleeve has nonpositive ending value")
    gross_values = np.where(held, gross_values, 0.0)
    net_values = np.where(held, net_values, 0.0)
    if initial_weights is None:
        prior = np.zeros(targets.shape[1], dtype=float)
    else:
        if not initial_weights.index.equals(targets.columns):
            raise ValueError("Initial weights must align to the sleeve universe")
        prior = initial_weights.to_numpy(dtype=float)
        if not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError("Initial sleeve weights must be finite and nonnegative")

    gross_contributions = weights * gross_values
    embedded = weights * (gross_values - net_values)
    pretrade = np.empty_like(weights)
    rows = []
    for i, weight in enumerate(weights):
        pretrade[i] = prior
        turnover = np.abs(weight - prior).sum()
        incremental = turnover * turnover_bps / 10_000
        gross_weight = weight.sum()
        financing = max(gross_weight - 1.0, 0.0) * financing_bps / (10_000 * periods_per_year)
        gross_return = gross_contributions[i].sum()
        embedded_cost = embedded[i].sum()
        net_return = gross_return - embedded_cost - incremental - financing
        growth = 1.0 + net_return
        if growth <= 0 or not np.isfinite(growth):
            raise ValueError(f"Nonpositive portfolio wealth at {targets.index[i]}")
        prior = weight * (1 + net_values[i]) / growth
        rows.append(
            (
                gross_return,
                embedded_cost,
                incremental,
                financing,
                net_return,
                turnover,
                gross_weight,
                1.0 - gross_weight,
            )
        )
    columns = [
        "gross_return",
        "embedded_cost",
        "incremental_cost",
        "financing_cost",
        "net_return",
        "turnover",
        "gross_weight",
        "cash_weight",
    ]
    return SleeveLedger(
        pd.DataFrame(rows, columns=columns, index=targets.index),
        pd.DataFrame(gross_contributions, columns=targets.columns, index=targets.index),
        pd.DataFrame(embedded, columns=targets.columns, index=targets.index),
        pd.DataFrame(pretrade, columns=targets.columns, index=targets.index),
        pd.Series(prior, index=targets.columns, name="ending_weight"),
    )
