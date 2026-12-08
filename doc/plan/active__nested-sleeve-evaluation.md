# Nested sleeve evaluation

[BAC-11](https://linear.app/quant-macro/issue/BAC-11) isolates inner candidate selection from outer scoring with matured labels. [BAC-12](https://linear.app/quant-macro/issue/BAC-12) introduces continuous periodic sleeve accounting and paired block inference. Both support the [MAC-2 epic](https://linear.app/quant-macro/issue/MAC-2). The nested path is additive and does not change the existing runner's callback contract.

Run synthetic split, maturity, failure and determinism tests, hand-reconciled cost/drift tests, and the full Backtester suite. The application owns preregistration, input versions, capture times and the final holdout.
