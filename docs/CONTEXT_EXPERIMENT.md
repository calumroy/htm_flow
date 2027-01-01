# Separating histories after a false forecast

Experimental only. The [recognition scores](SEQUENCE_LEARNING.md) and
[constitution](HTM_FLOW_CONSTITUTION.md) define the comparison. A useful
rule must reduce wrong endings without forgetting either path.

## What changes

When a forecast loses, look back one transition. Mark source cells
that contributed through reinforced synapses and had themselves just
been predicted and entered learning. Several downstream errors on the
same step count once. For a partial match, remember one reinforced cue
that was absent and one active cue outside that segment.

If that pair recurs on a later failure, the next occurrence can recruit an
unused cell. A stronger matching predicted cell takes priority. Tied cells
keep the previous behaviour. No existing segment is evicted to make room.
Continuing columns use the original code path. The rule uses the existing
learning-context and distinct-target modes and adds no tuning parameter.

Two limitations matter. A missing cue can be noise. A history that merged
more than one transition before an error can already be indistinguishable.
The trace uses the current synapses and the latest segment firing time.
Updates or a second firing may hide earlier evidence. The first alternative
cue and last missing cue depend on traversal order. No sequence label or
position enters learning.

## Cost

For N cells, S segments per cell, W synapses per segment and K previous
learning cells, the added worst-case work is O(N S W + N K W) per step.
Each cell stores two indices and a flag. A temporary atomic flag per cell
combines reports from different receivers. Taskflow orders the parallel
clear, mark and record operations before selecting cells. The extra graph,
allocation and search are costs to test at scale.

## Results

With five shared inputs across seeds 6301 and 9221, using the original
200 training and 20 scoring passes, layer 1 still predicted the competing
path 705 times. Layer 2 went from 409 to 384. At the fork, layer 2
predicted 777/1,122 newly active features, up from 680/1,124. False
predictions at that fork fell from 650 to 575. All-position layer 2
entry precision rose from 79.25% to 80.16% and recall from 88.52% to
91.07%. Both layers kept learning. Temporal pooling was off.

The [isolated test](results/cue_fork.txt) still fails. At width three the
original ending kept all 60 hits. The alternative kept 45/60. Wrong-ending
predictions fell from 120 to 81. The two paths used identical learning
cells in 4/20 pairs, down from 20/20. The common-ending control stayed
correct. Widths five and nine had the same proportions.

Repeat with the commands in [sequence learning](SEQUENCE_LEARNING.md).
Use the same random seeds for both versions. The controlled test returns
a failure until both endings are predicted without the competing ending.

## Independent check

With zero shared inputs the 128-column network had layer 2 entry precision
of 81.37% and recall of 94.06%, up from 80.17% and 93.44%.

A fresh 192-column network reversed the result. In the same paired
test harness, replace the case loop in `htm_pool_suite` with the
following call to reproduce the additional run on either branch.

```cpp
run({256,192,12,6,4,3,0,0,27479}, false);
```

This runs the complete two-layer network with 256 input bits, 12 winners,
four sequences of six inputs, three shared positions and pooling off.
Training lasted 200 passes and scoring lasted five passes with learning on.

| Layer 2 | [Baseline](results/larger_control.txt) | [Experiment](results/larger_cues.txt) |
|---|---:|---:|
| Entry precision | 909/1036 | 872/1025 |
| Entry recall | 909/973 | 872/958 |
| False predictions | 127 | 153 |
| Steps without bursts | 69/100 | 66/100 |

Both recognised 120/120 layer 1 inputs. Elapsed times were 59.2 and
59.5 seconds in concurrent runs. This is insufficient to estimate the
speed cost. Pattern length, sparsity and seed also changed. This is a
counterexample to general improvement and does not isolate network size
as the cause. Keep this rule out of the default learner.
