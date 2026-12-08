"""Past-only nested fold planning and deterministic inner selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .cv import CVSplit


@dataclass(frozen=True)
class NestedFold:
    outer: CVSplit
    inner: tuple[CVSplit, ...]


@dataclass(frozen=True)
class Trial:
    parameter: float
    score: float | None
    error: str | None = None


@dataclass(frozen=True)
class Selection:
    parameter: float
    trials: tuple[Trial, ...]


def nested_walk_forward(
    decisions: pd.DatetimeIndex,
    label_ready: pd.Series,
    *,
    first_evaluation: pd.Timestamp,
    outer_size: int,
    inner_size: int,
    inner_count: int,
    min_history: int,
    gap: int = 0,
) -> tuple[NestedFold, ...]:
    """Build nonoverlapping outer folds and trailing fully mature inner folds.

    Decision timestamps are the row keys. Label maturity includes settlement,
    publication or the endpoint of the outcome interval, as applicable.
    """
    if (
        not len(decisions)
        or not decisions.is_unique
        or not decisions.is_monotonic_increasing
        or decisions.hasnans
        or not label_ready.index.equals(decisions)
        or label_ready.isna().any()
        or (label_ready < decisions).any()
    ):
        raise ValueError("Decisions and label maturity must be ordered, complete and aligned")
    if min(outer_size, inner_size, inner_count, min_history) < 1 or gap < 0:
        raise ValueError("Invalid fold sizes or gap")
    start = decisions.searchsorted(first_evaluation)
    if start >= len(decisions) or decisions[start] != first_evaluation:
        raise ValueError("The first evaluation decision must exist")

    def split(evaluation: pd.DatetimeIndex, name: str) -> CVSplit:
        first = evaluation[0]
        before = decisions[: decisions.searchsorted(first)]
        candidates = before[: max(0, len(before) - gap)]
        history = candidates[label_ready.loc[candidates] <= first]
        if len(history) < min_history:
            raise ValueError(f"Insufficient mature history for {name}")
        return CVSplit(name, history, evaluation, before.difference(history, sort=False))

    output = []
    for fold_number, pos in enumerate(range(start, len(decisions), outer_size)):
        outer = split(decisions[pos : pos + outer_size], f"outer_{fold_number}")
        inner_total = inner_size * inner_count
        if len(outer.train_dates) < inner_total:
            raise ValueError("Insufficient mature labels for complete inner folds")
        inner_path = outer.train_dates[-inner_total:]
        inner = tuple(
            split(inner_path[i : i + inner_size], f"{outer.fold_id}_inner_{i // inner_size}")
            for i in range(0, inner_total, inner_size)
        )
        output.append(NestedFold(outer, inner))
    return tuple(output)


def select_inner_candidate(
    folds: tuple[CVSplit, ...],
    parameters: tuple[float, ...],
    score: Callable[[tuple[CVSplit, ...], float], float],
    *,
    tie_tolerance: float = 0.0,
) -> Selection:
    """Score only the supplied inner folds and prefer grid order on ties."""
    if (
        not folds
        or not parameters
        or len(set(parameters)) != len(parameters)
        or not np.isfinite(parameters).all()
        or not np.isfinite(tie_tolerance)
        or tie_tolerance < 0
    ):
        raise ValueError("Invalid inner folds, candidate grid or tie tolerance")
    trials = []
    for parameter in parameters:
        try:
            value = float(score(folds, parameter))
            if not np.isfinite(value):
                raise ValueError("Nonfinite candidate score")
        except (ValueError, ArithmeticError) as error:
            trials.append(Trial(parameter, None, str(error)))
        else:
            trials.append(Trial(parameter, value))
    maximum = max((trial.score for trial in trials if trial.score is not None), default=None)
    if maximum is None:
        raise ValueError(f"Every inner trial failed: {trials!r}")
    winner = next(
        trial
        for trial in trials
        if trial.score is not None and maximum - trial.score <= tie_tolerance
    )
    return Selection(winner.parameter, tuple(trials))
