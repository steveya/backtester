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

## Listed-futures account replay

The replay snapshot exposes fresh reporting-currency conversion marks with
their observation and availability clocks in `fx_rates`. Use
`reporting_rate(currency)` for the same cutoff valuation in a downstream
paper order or margin check.

`backtester.futures_positions.replay_futures_account` consumes a fixed
opening account, resolved expiry terms, an account-scoped event journal and
a timezone-aware cutoff. The strategy resolves canonical contract IDs and
supplies each contract's settlement currency, multiplier, and exchange timezone. The
opening checkpoint carries prior settlements for any open positions.
Start the journal at sequence one with no outstanding opening orders. Use
sequences consistently across a restart and freeze the opening snapshot and
the contract terms with the journal.

```python
from datetime import datetime, timezone
from decimal import Decimal

from backtester.futures_positions import (
    ContractTerms,
    FuturesEvent,
    OpeningAccount,
    Order,
    replay_futures_account,
)

contract = "CME/ES/2026-06"
now = datetime(2026, 6, 2, 15, tzinfo=timezone.utc)
opening = OpeningAccount("paper", "USD", now, {"USD": Decimal("10000")})
order = FuturesEvent("paper", 1, now, now, Order("rebalance-1", contract, 2))
account = replay_futures_account(
    opening,
    [ContractTerms(contract, "USD", Decimal("50"), "America/Chicago", 2)],
    [order],
    as_of=now,
)
assert account.positions == ()
assert account.exposures[0].maximum == 2
```

Use `occurred_at` for the event's economic time and `available_at` for when
the journal could have used it. The replay requires a contiguous visible
sequence and ignores exact retransmissions of an order or execution ID.
Conflicting records, overfills and inconsistent cumulative quantities raise
errors. When a terminal acknowledgment arrives ahead of its executions, the
order stays in `awaiting_fills` and retains its full remaining exposure until
the executions reconcile. A replacement uses a new ID after the old order's
cancellation and confirmed fills agree. Use `cancel_rejected` for a declined
cancellation request. Its economic timestamp distinguishes it from older
requests and responses for the same order.
For opposing orders, use the exposure minimum and maximum rather than the
all-fills projection for worst-case checks.

Fill and settlement records carry their exchange clearing dates. The ledger
accepts fills assigned to their exchange-local trade date or its following
date, and settlements dated to their exchange-local fixing date. Supply
sessions within those bounds and use the exchange calendar when assigning
dates. A late fill revises the relevant clearing calculation on a later replay,
including a fill executed after the fixing time on the same clearing date.
Variation comes from the previous settlement on opening lots and from the
fill price on trades assigned to the current settlement cycle. With
`settlement_decimals` supplied, each per-contract monetary price is rounded
before taking differences and multiplying by signed quantities. Leave that
field empty for exact decimal accounting without per-contract rounding.
Supply each clearing cycle required to reconstruct the cash history. [CME settlement variation](https://www.cmegroup.com/education/articles-and-reports/money-calculations-for-futures-and-options)

Native cash reflects posted variation and explicit cash fees. Futures orders
and fills carry the actual trade prices and do not debit the contract notional.
Margin requirements carry their observation and availability timestamps and
are reported separately from cash. Cash movements use FX rates known by the
movement's availability and observed by its economic time. Current cash and
margin use rates as of the replay cutoff. Missing or stale conversion rates
leave affected reporting totals unavailable and preserve native amounts.
Use `fx_max_age` to set the freshness limit.

Use `reconcile_positions` with a dated external position snapshot before
planning new orders. Its diagnostics distinguish stale data, an unobserved
snapshot, a snapshot predating a fill, the wrong account, unconfirmed fills,
and quantity differences. Use the resulting `ready` gate alongside working-order,
risk, and margin checks in the strategy. Use `account.to_record()` for a
JSON-ready receipt that preserves monetary amounts as decimal strings.
