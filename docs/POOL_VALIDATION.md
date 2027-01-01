# Checking two-layer sequence learning

Run from the engine root. The checker exits with status 1 for unmet learning
targets. It runs separately from unit tests so an algorithm failure remains
visible even when every implementation check passes.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_pool_suite
python3 tools/diagnostics/check_pools.py --run ./build/htm_pool_suite
python3 -m unittest discover -s tools/diagnostics
```

## What the tests cover

Eight paired cases use 64 to 512 input bits, 96 to 384 columns per layer,
6 to 24 winners, four to eight patterns and lengths from 6 to 16.
The pairs vary shared interiors, immediate repeats, one-bit swaps during
scoring, fixed winner counts and fixed sparsity. Each case has a fresh
network. Layer 1 learns spatial and sequence representations. Layer 2
runs with temporal pooling off and on. Both use Taskflow and real inhibition.

After 200 shuffled training passes freeze the winning columns for each
input and the repeated nonbursting winners for each second half. Score
five further passes while learning continues. The stream contains no reset
or marker. Labels and midpoints exist only in the scorer.

- Spatial accuracy matches layer 1 winners to input references. This
  measures recognition under continuing learning, not unseen category learning.
- [Entry precision and recall](SEQUENCE_LEARNING.md) count new winners
  and penalise every false forecast. Exclude shuffled transitions between patterns.
- Retention counts winners that also won one step earlier. Compare within
  patterns, across pattern boundaries and with pooling disabled. Shared
  inputs alone can cause retention. The boundary control includes any
  coincidental repeat between passes.
- The upper reference contains columns that won without bursting at least
  twice during the second half. Recognition matches the observed set to
  frozen references by Dice similarity. An empty set, zero score or tie
  gives no match.
- Forecasts use the upper predictive columns immediately before the second
  half starts. Joint success requires a correct forecast followed by correct
  recognition. The denominator includes every trial, even an empty reference.

- The active-cell forecast uses only layer 2 active cell identities on the
  last step before the midpoint. Compare them with frozen sets of cells
  active at least twice in the second half. `active_joint` also requires the
  observed ending to match. All active cells, including bursts, contribute.
  Compare burst rates and the off control before attributing success to pooling.

The proposed acceptance targets are engineering goals. They never enter the
learner. Require at least 90% spatial and pool recognition, at least 80%
entry precision, entry recall and both joint scores, and at most 10%
bursting among new and all winners separately. The active joint score
must also match or beat the off control.
Retention must exceed both controls. Pool recognition and joint success must
match or beat the off control. The sensory result must match between runs.
Require all cases to pass. This finite suite cannot prove generalisation.
Use fresh held-out patterns before accepting a change tuned on these cases.

## Historical results after 20 training passes

These files use all winners for recall. They lack new-winner counts
and active-cell forecasts. The current checker rejects them explicitly.

Each column covers 2,000 scored inputs and 200 pattern presentations.
Both off runs produced identical counts. Neither enabled rule passed any
complete case. Raw counts are in [local.txt](results/local.txt) and
[repeated.txt](results/repeated.txt).

| Measure | Pooling off | Previous local | Repeated evidence |
|---|---:|---:|---:|
| Sensory recognition | 1975/2000 | 1975/2000 | 1975/2000 |
| Within-pattern retention | 2933/27080 | 3343/27080 | 3171/27080 |
| Across-boundary retention | 199/2600 | 213/2600 | 216/2600 |
| Next-step precision | 16068/25263 | 15532/24642 | 16006/24853 |
| Next-step recall | 16068/27080 | 15532/27080 | 16006/27080 |
| Bursting winners | 9384/27080 | 9737/27080 | 9406/27080 |
| Nonempty pools | 130 | 135 | 134 |
| Recognised pools | 81 | 86 | 76 |
| Correct early forecasts | 47 | 53 | 53 |
| Forecast and recognition both correct | 40 | 47 | 48 |

The earlier whole-pattern diagnostic gave 79/120 correct with repeated
evidence and 63/120 with the previous rule. It counts any repeated winner,
including bursts. It uses different streams, reference matching and training
duration. The broader test above shows why that improvement is insufficient.

## First three paired checks with the revised scoring

[Six network runs](results/entry_pairs.txt) cover the first three cases
after 200 training passes. This is a partial run. The checker requires
all eight pairs for acceptance. With pooling on, current active cells
matched the future cell pool in 0/60 trials. The off control also scored
0/60. Predictive columns identified the future column pool in 19/60
trials with pooling on and 20/60 with it off. These are different readouts
and reference sets. The trained patterns are familiar to the network.
