# Integration Guide

This guide describes the intended boundary between an application package and
`backtester`.

## Ownership boundary

The application package owns:

- data loading
- signal construction
- release and decision timing assumptions
- instrument-specific sizing logic

`backtester` owns:

- execution-clock data contracts
- cross-validation on the decision index
- fold orchestration
- execution simulation
- fold/result aggregation

That means `backtester` should receive prepared inputs, not provider configs,
artifact roots, or raw ingestion workflows.

## Required inputs

The execution-clock runner needs three inputs:

1. `ExecutionBarFrame`
2. decision index as `DatetimeIndex`
3. fold-aware target generator returning `TargetSchedule`

The minimal integration shape is:

```python
import pandas as pd
from backtester import (
    EventRebalanceEngine,
    ExecutionBarFrame,
    TargetSchedule,
    WalkForwardCV,
    WalkForwardExecutionRunner,
)

bars = ExecutionBarFrame.from_frame(
    data=execution_df,
    timestamp_col="available_at_utc",
    asset_col="series_key",
    close_col="close",
    volume_col="volume",
)

decision_index = pd.DatetimeIndex(signal_release_times_utc)

def generate_targets(context):
    target_matrix = build_targets_for(context)
    return TargetSchedule(target_matrix, target_kind="weights")

runner = WalkForwardExecutionRunner(
    cv=WalkForwardCV(eval_window=4, step=4, min_train=12),
    objectives=[...],
    engine=EventRebalanceEngine(),
)

result = runner.run(bars, decision_index, generate_targets)
```

## Timestamp semantics

`ExecutionBarFrame.ts` should be interpreted as the first eligible execution
timestamp for that row.

If your provider exposes 5-minute bars keyed by an availability timestamp such
as `available_at_utc`, pass that field directly as `ts`. Do not relabel it as a
bar-start time inside the backtester.

The runner uses the decision index to define fold boundaries, then maps each
selected decision timestamp to its holding interval on the execution clock until
the next decision boundary.

## Preserved metadata

`ExecutionBarFrame` preserves non-standard columns from the application-owned
input frame. This is the right place to carry execution metadata such as:

- `active_contract_id`
- `roll_flag`
- venue/session labels
- participation or liquidity fields

The current execution engine only requires `close`, but preserved metadata lets
later cost and execution layers stay causal without changing the input contract.

## Target generation contract

The target generator receives `ExecutionFoldContext`, which exposes:

- `train_decision_times`
- `eval_decision_times`
- `purge_decision_times`
- `train_bars`
- `eval_bars`

The generator must return targets only for `eval_decision_times`.

This keeps signal construction and release logic in the application package
while ensuring the backtester controls fold boundaries and execution intervals.

## Example

The repository includes a runnable synthetic example in
`examples/execution_walkforward_synthetic.py`.

Run it from the repository root:

```bash
python examples/execution_walkforward_synthetic.py
```

## Signed-unit accounting

Use `backtester.signed_unit_ledger` when the strategy specifies target weights but
needs actual position units carried to later marks. All input prices must use
one accounting currency. Pass dense reporting marks and sparse fills and
targets indexed by the applicable reporting date. Each fill occurs before
or at that day's mark. The application owns the mapping from eligible fill
timestamps to reporting dates.

The ledger sizes signed units from pre-fee equity, tracks cash, and marks
held units through the next eligible trade. It returns net return, turnover,
trading costs, modeled short financing, gross exposure and NAV. A zero
target exits that position. The fee is a one-way charge on absolute traded
notional. The optional short charge uses prior marked short exposure and
whole elapsed days on an ACT/365 basis.

Use `reconcile_signed_units(marks, fills, targets, costs=ExecutionCosts(...))`
for component attribution. The result has a reporting ledger and a trade log.
`spread_bps`, `fee_bps` and `impact_bps` are one-way charges on the same
absolute traded notional. Supply reference fill prices that exclude any
charge you add there. The annual `short_financing_bps` uses the same ACT/365
convention as the original ledger throughout the holding period.

The ledger records cash, marked position value, absolute traded notional and
each cash charge in the accounting currency. The trade log gives each asset's
reference fill price, signed unit change, signed notional and attributed
trade charges, indexed by the related reporting mark. Signed buy notional is positive and signed sale
notional is negative. Reconcile ending cash by subtracting signed notional and
all cash charges from beginning cash. Adding the marked position value gives
NAV. `ExecutionCosts.trade_amounts` exposes the same trade-charge arithmetic
for estimating costs on a proposed absolute notional. The application
decides which rates it can support and where they came from.
