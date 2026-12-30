# Paired conditional acceptance pooling ablation

This experiment compares the opt-in pooled calibration with the default
depth-specific calibration. Each uses the same fixed illustrative cost
forecasts, prior strength 2, exploration interval 4, and window 8. The window
is global for pooling and per-depth otherwise, so the comparison measures
the full feature, not pooling independently of effective sample retention.

For each of eight seeds, three stationary marginal probabilities (0.2, 0.5,
0.8), and two persistence values (0, 0.85), replay 240 target tokens using
the same frozen trace for every policy. Run two artificial proposal laws:

- Shared: both K=1 and K=2 propose token 2.
- Depth-dependent negative control: K=1 proposes token 2; K=2 proposes token
  3. The trace contains only tokens 2 and 3, so requesting K=2 reverses the
  match law. The drafter sees no future trace.

Compare fixed K=0, 1, 2 and paired isolated/pooled policies at probe budgets
0, 0.125 and unlimited (864 replays in total). A fresh controller is used
for each policy and seed; the exact greedy replay checks the entire emitted
continuation. Report pooled cost ratios and per-seed win/loss/tie counts,
not averages of speedup ratios. The best fixed depth is chosen by aggregate
cost across seeds, not separately per seed. The existing hindsight bound
is valid only for the shared proposal law and is omitted for the negative
control.

```sh
python3 -m unittest discover -s tests -p test_pooling_ablation.py -v
python3 -m speculative.pooling_ablation
python3 -m unittest discover -s tests -v
```

All costs are modeled. These artificial proposal laws do not represent a
trained model, physical DRAM traffic, elapsed inference time or NPU
execution. Seed results are paired within each case; the cases share seeds
and are not independent statistical replications. No controller defaults
change.
