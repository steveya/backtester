# Nested sleeve evaluation

`nested_walk_forward` plans nonoverlapping outer evaluation folds and inner paths
with labels mature at the start of the outer fold. Supply the decision dates, the
time each label became available, and any gap in decision rows.

Call `select_inner_candidate(data, label_ready, fold, parameters, score)` to tune
one outer fold. The score callback receives fresh inner `FoldView` objects.
Use `view.training_at(date)` to fit a decision with mature data and
`view.evaluation` for the inner score. Call `fold_view` on the outer split after
choosing the parameter. Training history updates as labels mature. This API
leaves the existing `BacktestRunner` callback contract intact.

`sleeve_ledger` takes precomputed weights aligned to the return periods they govern.
If targets have availability timestamps, pass them as `target_available_at` and
use the decision times as the row index. The ledger deducts embedded gross-to-net
costs once and reports turnover costs and financing separately. Pass the ending
weights into the next contiguous segment to preserve pre-trade drift.
