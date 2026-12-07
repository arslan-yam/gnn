# B1: layer-dependent scores

Mean ARI of the directed rule (minp) against the partition after 4000 layers; networks with unresolved < 0.05 only. 'own' = score of layer t1, 'last' = last trained layer.

| lam | networks | drift max (median) | t1=0 own | t1=5 own | t1=20 own | t1=K own | t1=0 last | t1=20 last | acc K | acc T |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 80 | 0.350 | 0.233 | 0.453 | 0.760 | 0.747 | 0.274 | 0.746 | 0.767 | 0.550 |
| 0.001 | 81 | 0.230 | 0.219 | 0.480 | 0.771 | 0.777 | 0.312 | 0.777 | 0.776 | 0.532 |
| 0.01 | 81 | 0.168 | 0.303 | 0.492 | 0.805 | 0.847 | 0.411 | 0.841 | 0.788 | 0.525 |
| 0.1 | 84 | 0.080 | 0.309 | 0.541 | 0.814 | 0.834 | 0.386 | 0.845 | 0.784 | 0.527 |
| tied (qk_cool) | 77 | 0 | 0.243 | 0.534 | 0.791 | -- | -- | -- | 0.751 | 0.553 |
