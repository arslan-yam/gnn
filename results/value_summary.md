# C: value map and residual

Mean ARI of the directed rule (minp) against the partition after 4000 layers; networks with unresolved < 0.05 and no divergence only (counts of the others in the last columns).

| variant | networks | sv(W_V) median max | t1=0 | t1=5 | t1=20 | t1=K | acc K | acc T | unresolved | diverged |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 60 | 1.093 | 0.017 | 0.122 | 0.343 | 0.396 | 0.688 | 0.460 | 6 | 38 |
| lazy0.25 | 61 | nan | 0.054 | 0.129 | 0.475 | 0.490 | 0.866 | 0.600 | 39 | 0 |
| lazy0.5 | 53 | nan | 0.053 | 0.352 | 0.757 | 0.718 | 0.822 | 0.658 | 47 | 0 |
| lazy_free0.5 | 57 | 1.146 | 0.016 | 0.105 | 0.288 | 0.261 | 0.771 | 0.462 | 16 | 33 |
| orth | 67 | 1.000 | 0.026 | 0.273 | 0.398 | 0.368 | 0.758 | 0.322 | 33 | 0 |
| res | 50 | 0.241 | 0.000 | 0.003 | 0.232 | 0.260 | 0.905 | 0.494 | 14 | 46 |
| none (qk_cool) | 77 | -- | 0.243 | 0.534 | 0.791 | -- | 0.751 | 0.553 | -- | -- |
