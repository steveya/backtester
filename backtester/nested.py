"""Past-only nested fold planning and deterministic inner selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cv import CVSplit


@dataclass(frozen=True)
class NestedFold:
    outer: CVSplit
    inner: tuple[CVSplit, ...]
    gap: int = 0


@dataclass(frozen=True)
class FoldView:
    """Local evaluation rows and point-in-time training history."""

    evaluation: pd.DataFrame
    _history: pd.DataFrame
    _training_dates: dict[pd.Timestamp, pd.DatetimeIndex]

    def training_at(self, decision: pd.Timestamp) -> pd.DataFrame:
        """Return a fresh copy of the mature training rows for this decision."""
        return _copy_rows(self._history.loc[self._training_dates[decision]])


@dataclass(frozen=True)
class Trial:
    parameter: float
    score: float | None
    error: str | None = None


@dataclass(frozen=True)
class Selection:
    parameter: float
    trials: tuple[Trial, ...]


def _validate_calendar(decisions: pd.Index, label_ready: pd.Series) -> None:
    if (
        not isinstance(decisions, pd.DatetimeIndex)
        or not len(decisions)
        or not decisions.is_unique
        or not decisions.is_monotonic_increasing
        or decisions.hasnans
        or not label_ready.index.equals(decisions)
        or label_ready.isna().any()
        or (label_ready < decisions).any()
    ):
        raise ValueError("Decisions and label maturity must be ordered, complete and aligned")


def _validate_data(data: pd.DataFrame, label_ready: pd.Series) -> None:
    _validate_calendar(data.index, label_ready)
    object_values = data.select_dtypes(include="object").to_numpy()
    if any(not pd.api.types.is_scalar(value) for value in object_values.flat):
        raise ValueError("Fold data must contain scalar values")


def _copy_rows(rows: pd.DataFrame) -> pd.DataFrame:
    copy = rows.copy()
    copy.index = rows.index.copy(deep=True)
    copy.columns = rows.columns.copy(deep=True)
    return copy


def _mature_dates(
    decisions: pd.DatetimeIndex, label_ready: pd.Series, decision: pd.Timestamp, gap: int
) -> pd.DatetimeIndex:
    stop = max(0, decisions.searchsorted(decision) - gap)
    past = decisions[:stop]
    return past[label_ready.loc[past] <= decision]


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
    _validate_calendar(decisions, label_ready)
    if min(outer_size, inner_size, inner_count, min_history) < 1 or gap < 0:
        raise ValueError("Invalid fold sizes or gap")
    start = decisions.searchsorted(first_evaluation)
    if start >= len(decisions) or decisions[start] != first_evaluation:
        raise ValueError("The first evaluation decision must exist")

    def split(evaluation: pd.DatetimeIndex, name: str) -> CVSplit:
        first = evaluation[0]
        before = decisions[: decisions.searchsorted(first)]
        history = _mature_dates(decisions, label_ready, first, gap)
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
        output.append(NestedFold(outer, inner, gap))
    return tuple(output)


def _validate_evaluation(
    decisions: pd.DatetimeIndex, evaluation: pd.DatetimeIndex, gap: int
) -> None:
    if (
        gap < 0
        or not len(evaluation)
        or not evaluation.is_unique
        or not evaluation.is_monotonic_increasing
        or not evaluation.isin(decisions).all()
    ):
        raise ValueError("Invalid fold evaluation dates or gap")


def fold_view(
    data: pd.DataFrame,
    label_ready: pd.Series,
    split: CVSplit,
    *,
    gap: int = 0,
) -> FoldView:
    """Materialize one fold without passing the backing panel to its consumer."""
    _validate_data(data, label_ready)
    evaluation = split.eval_dates
    _validate_evaluation(data.index, evaluation, gap)
    training = {
        decision: _mature_dates(data.index, label_ready, decision, gap) for decision in evaluation
    }
    if not training[evaluation[0]].equals(split.train_dates):
        raise ValueError("Fold training dates do not match label maturity and gap")
    # Eligible history only grows as the evaluation clock advances.
    return FoldView(
        evaluation=_copy_rows(data.loc[evaluation]),
        _history=_copy_rows(data.loc[training[evaluation[-1]]]),
        _training_dates=training,
    )


def select_inner_candidate(
    data: pd.DataFrame,
    label_ready: pd.Series,
    fold: NestedFold,
    parameters: tuple[float, ...],
    score: Callable[[tuple[FoldView, ...], float], float],
    *,
    tie_tolerance: float = 0.0,
) -> Selection:
    """Score fresh inner data views and prefer grid order on ties."""
    if (
        not fold.inner
        or not parameters
        or len(set(parameters)) != len(parameters)
        or not np.isfinite(parameters).all()
        or not np.isfinite(tie_tolerance)
        or tie_tolerance < 0
    ):
        raise ValueError("Invalid inner folds, candidate grid or tie tolerance")
    _validate_data(data, label_ready)
    _validate_evaluation(data.index, fold.outer.eval_dates, fold.gap)
    first_outer_decision = fold.outer.eval_dates[0]
    mature = _mature_dates(data.index, label_ready, first_outer_decision, fold.gap)
    if not mature.equals(fold.outer.train_dates):
        raise ValueError("Outer training dates do not match label maturity and gap")
    dates = fold.inner[0].eval_dates.append([split.eval_dates for split in fold.inner[1:]])
    if not dates.is_unique or not dates.is_monotonic_increasing or not dates.isin(mature).all():
        raise ValueError("Invalid inner evaluation dates outside mature outer training")
    # Limit even view construction to the history available when outer tuning starts.
    # Keep the earlier calendar for gap and maturity checks on each decision.
    prior = data.loc[data.index < first_outer_decision]
    prior_ready = label_ready.loc[prior.index]
    views = tuple(fold_view(prior, prior_ready, split, gap=fold.gap) for split in fold.inner)
    trials = []
    for parameter in parameters:
        fresh = tuple(
            FoldView(_copy_rows(view.evaluation), view._history, view._training_dates)
            for view in views
        )
        try:
            value = float(score(fresh, parameter))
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
