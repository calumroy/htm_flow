# Direct column prediction on generated streams

The experimental allocator and persistence rule improved next-step prediction
on these streams. Most of the gain came from sequence memory. This test
bypasses encoding, spatial learning, inhibition and proximal pooling.
It cannot show whether the layer learns stable, distinct pools or fixes
the text forecasts.

## Reproduce

From a configured engine build, run these commands from the repository root.

```sh
cmake --build build --target htm_generated_stream
./build/htm_generated_stream
./build/htm_generated_stream --long
```

Each row gives columns, winners, patterns, seed, distal pooling (0 or 1),
hits, predictions, actual winners and bursts. The next seven counts use the
[recognition format](SEQUENCE_LEARNING.md). Exclude the first input
of each shuffled pattern from transition scores. A hit is a predicted column that wins on the
next step. Count each column once. A correct later prediction can count
as a next-step error.

Each run starts fresh. Generate random symbols as sparse sets of columns.
Draw sequences of 4 to 13 symbols with replacement. Half the sequences
form pairs with shared interiors and different starts and endings. Shuffle
each pass. Only the test generator knows the boundaries. Learning stays on
during the five scoring passes. These tests measure learning on fresh
streams and recall of trained transitions. They do not test prediction of
unseen transitions.

The historical tables below use all winners and include boundaries.
Those rates cannot be converted to new-feature scores from totals alone.
Use the two-layer suite to test forecasts from higher-layer active cells.

## Results after 20 passes

Seeds 7013, 8127 and 9481 were separate from development runs. Each
version ran 36 streams with distal pooling on and the same 36 with it off.
The local build used serial iteration in place of Taskflow. The original
engine used both repeat and disjoint learning. The removal baseline kept
distinct targets and slot protection, with standard least-used allocation
and entry-history pooling. All versions used the same segment dimensions
and thresholds for each stream.

| Version | Precision | Recall | Bursts per winner | Extra predictions |
|---|---:|---:|---:|---:|
| bf87bab | 47.3% | 37.8% | 58.8% | 154950 |
| Removal baseline | 43.9% | 14.5% | 84.4% | 68275 |
| New, pooling off | 70.8% | 64.1% | 29.2% | 97116 |
| New, pooling on | 70.4% | 66.7% | 28.7% | 103114 |

| Columns | Winners | Original precision / recall | New precision / recall |
|---:|---:|---:|---:|
| 96 | 8 | 47.5% / 36.7% | 67.6% / 53.9% |
| 192 | 8 | 46.4% / 69.8% | 66.4% / 74.6% |
| 192 | 16 | 47.8% / 32.6% | 71.0% / 66.9% |
| 384 | 32 | 47.5% / 32.6% | 72.0% / 67.9% |

With 12 patterns, recall slipped from 75.4% to 75.3%. With 24 patterns
it rose from 9.4% to 57.5%, but extra predictions rose from 22003 to
52398. Increasing the load still hurts.

## Separate 120-pass check

Seed 17013 used 96 columns and eight winners. Across 4, 12 and 24 patterns
with pooling on, precision rose from 43.5% to 64.5% and recall from 19.3%
to 51.1%. Extra predictions rose from 3453 to 3865. This single seed
does not establish long-term retention. Compare precision, burst rate,
pool separation and retention in full layers before adopting the rules
as defaults.
