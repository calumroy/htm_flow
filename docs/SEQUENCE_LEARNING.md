# Why sequence predictions fail after training

## Recognition and reconstruction

Suppose ABC is followed by BCD and the forecast is D. The network predicted
one of one new features. Coverage of the entire next set is one of three.
It could recognise the transition without a burst while still lacking
information about which features will disappear. Preserve the existing
cell state for continued activity. A continued burst remains visible.

For each step, compare the prior forecast with the new winners. Entry
recall is the fraction of new winners predicted. Entry precision divides
those hits by those hits plus **all** predicted columns that failed to win,
including a forecast of A in the example. Correct forecasts of continuing
features earn no new credit. Sum counts before dividing. A zero denominator
gives no evidence. Separately report transitions with no burst anywhere.
These scores measure columns. A correct column can still select the wrong cell.

The four C++ stream diagnostics append seven counts in order.

```text
added found false_alarms new_bursts continued_bursts transitions burst_free
```

The [rescored traces](results/entries.txt) use the original training runs.
Entry precision and recall exclude transitions between shuffled sequences.

| Shared inputs | L1 precision | L1 recall | L2 precision | L2 recall | L2 steps without bursts |
|---|---:|---:|---:|---:|---:|
| 0 | 95.73% | 99.73% | 80.17% | 93.44% | 87.05% |
| 1 | 95.33% | 98.83% | 89.21% | 96.50% | 93.04% |
| 3 | 87.97% | 97.48% | 80.91% | 94.81% | 81.79% |
| 5 | 90.80% | 96.70% | 79.25% | 88.52% | 75.18% |

On the new scores, three of sixteen seed and layer comparisons exceeded
a three percentage point range late in training. Both layers varied with
three shared inputs and layer 2 varied with five, all for seed 6301.

The longer term goal is to recognise sequences and anticipate their
continuations from upper-layer active cells alone. Test that separately
from one-step predictive states. See [pool validation](POOL_VALIDATION.md).

## Original coverage of all winners

The [window and position results](results/sequence.txt) are from engine eeee382.
Both layers ran the production Taskflow network, including spatial overlap,
inhibition, proximal learning and sequence learning. Temporal pooling was off
in both layers to isolate sequence memory. Each layer had 128 columns, eight
winners and four cells per column.

Each pass presented four sequences of eight inputs. Each sequence started
with a distinct token. Pairs then shared zero, one, three or five consecutive
tokens before taking different paths. Random tokens used 16 of 128 bits.
Distinct tokens could share bits. No labels, resets or boundaries reached the network.

Each run trained for 200 passes (6,400 inputs), then continued learning for
20 scored passes with a fresh shuffle seed. We compared each forecast with
the next active columns, excluding the first input of each sequence.
These are online results on familiar sequences in a new order.
They do not measure recall with learning frozen or performance on new sequences.

Precision is the percentage of predicted columns that won. Recall is the
percentage of winners predicted. Each row combines two seeds and 8,960
winning columns per layer. The scores count individual columns, not exact patterns.

| Shared tokens | Layer 1 precision | Layer 1 recall | Layer 2 precision | Layer 2 recall |
|---|---:|---:|---:|---:|
| 0 | 95.74% | 94.03% | 80.19% | 85.26% |
| 1 | 95.33% | 93.36% | 89.22% | 91.45% |
| 3 | 87.99% | 90.90% | 80.96% | 82.23% |
| 5 | 90.84% | 92.40% | 79.29% | 79.16% |

With zero shared tokens, layer 2 recall rose from 62.91% over passes 2–20
to 85.98% over passes 181–200. We compared precision and recall separately
over passes 141–160, 161–180 and 181–200 for each seed and layer. Using a
three percentage point range as a descriptive check after the runs, 14 of
16 comparisons settled. Seed 6301 still varied with three shared tokens
in layer 1 (3.75 points) and five in layer 2 (3.93 points). Treat those
results as provisional. This check cannot establish convergence.

## Where full coverage falls short

With zero shared tokens, layer 1 chose the same winning columns as on
the previous pass throughout scoring. It predicted 8,417 of 8,440 newly
active columns but only 8 of 520 columns that stayed active. Layer 2
predicted 7,629 of 8,165 newly active columns and 10 of 795 continuing columns.

[Active cell selection](../src/sequence_pooler/active_cells/active_cells.cpp)
carries a continuing column's previous state forward, including a burst.
It skips the usual selection of a cell for the new transition.
[Sequence learning](../src/sequence_pooler/sequence_learning/sequence_learning.cpp)
only reinforces a cell when it enters the learning state. A cell that stays
in that state misses this update. A column can therefore stay active without
the network learning to predict it.

Three controls used seed 6301 only, with zero shared tokens.

| Control | Layer 1 misses on continuing columns | Layer 2 misses on continuing columns |
|---|---:|---:|
| Same presentation order throughout | 300 / 300 | 460 / 460 |
| Four bits per token, no shared bits | 420 / 514 | 639 / 808 |
| Four random bits per token | 80 / 189 | 32 / 217 |

The effect varies with the encoding. The disjoint control's layer 1 precision
still varied by 3.89 points. The fixed order lets the network learn the
preceding sequence. It is a diagnostic control only.

Layer 2 also struggles after a change of predecessor. With zero shared tokens,
20.70% of winners at the second input differed from the previous pass.
Recall was 68.83% there and 97.03% at the third input. Layer 2 receives
active cells, including bursts. The first layer's winning columns stayed
stable while its learning cells changed. A separate experiment is needed
to isolate the effect of bursts from changes in cell identity.

## Where the false predictions occur

With five shared tokens, the two histories produced identical layer 1
learning cells on the last shared input in 46 of 80 paired comparisons.
The scorer counts both directions, giving 92 of 160 presentations.
At the next input, 705 of 721 extra column predictions matched the other
path's winners. Of these, 571 occurred when the learning sets were identical.
Layer 2 predicted only 680 of 1,280 winners at that fork. Whole-sequence
averages hide the loss of context.

A forecast needs five connected synapses matching learning cells on one
segment. We reconstructed every scored forecast from the pre-update connections.
With zero shared tokens, accepting four matches on the same recorded states
would recover 37 misses and add 1,866 false predictions in layer 1.
Layer 2 would recover 319 and add 3,607 false predictions. Of its existing
1,887 false predictions, 1,058 already had seven or eight matches.
These counts exclude any effect on later learning.

## Context loss at a fork

With five shared inputs, layer 1 predicted 1,007 of 1,260 new winners
at the fork. It also predicted 721 columns that lost. Layer 2 predicted
680 of 1,124 new winners and added 650 false forecasts. This is a
recognition problem even when continued activity costs nothing.

## Controlled context collision

Run `htm_context_fork` to isolate a single cause. This calculator test
preloads return connections from either ending to the prefix cells.
It leaves the shared input and its endings untrained. The two prefixes
differ by one feature. After 50 passes on the original path, teach both
paths in shuffled order through pass 200. Score the next 20 passes. A
control gives both prefixes the same ending. No reset or label reaches
the learner.

With width three, the first path teaches a segment to recognise ABC.
XBC still supplies two connections, enough for that segment to fire.
If the same cells represent the shared input, the ending segments see
the same evidence for both paths. In the [baseline](results/context_fork.txt),
the network predicted every correct ending feature and every competing
ending feature. The control produced no competing forecasts. All three
widths reproduce the failure. The diagnostic returns a failure until
both paths retain the expected ending without also forecasting its rival.

This is a controlled mechanism test. Its seeded prefix connections and
direct column inputs cannot establish a benefit in a complete network.

## Reproduce

Use Python 3.10 or newer and the project's build dependencies. Run from the
engine root. The trace program exits on a prediction replay mismatch.

```sh
set -e
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_sequence_trace htm_context_fork
mkdir -p traces
for seed in 6301 9221; do
  for n in 0 1 3 5; do
    ./build/htm_sequence_trace "$n" "$seed" > "traces/${seed}_$n"
  done
done
for mode in disjoint sparse fixed; do
  ./build/htm_sequence_trace 0 6301 200 "$mode" > "traces/${mode}0"
done
python3 tools/diagnostics/sequence_scores.py traces
./build/htm_context_fork
```

## What failed in the full network

These comparisons use both seeds, five shared inputs, 200 training passes
and 20 online scoring passes. The first two columns count forecasts at the
fork that belonged to the competing path. They include false forecasts
only. Smaller counts can also reflect fewer forecasts overall.

| Rule | Layer 1 wrong path | Layer 2 wrong path | Layer 2 entry precision | Layer 2 entry recall |
|---|---:|---:|---:|---:|
| Baseline | 705 | 409 | 79.25% | 88.52% |
| Prefer strongest predicted cell | 705 | 499 | 74.96% | 85.69% |
| Split on a changed presynaptic cell | 767 | 569 | 79.54% | 85.58% |
| Remember failed context and allow unused segments on occupied cells | 626 | 862 | 78.28% | 89.25% |
| Require stronger synapses and an unused cell | 705 | 377 | 77.99% | 89.95% |
| Reject fallback reuse on any conflicting presynaptic cell | 394 | 495 | 51.64% | 37.31% |

The stronger-synapse trial remembered the previous learning set of a
source cell implicated in an incorrect forecast. A recurring partial
match could claim an unused cell. At the layer 2 fork, hits rose from
680/1,124 to 781/1,122 and false predictions fell from 650 to 586.
Whole-stream precision fell and the layer 1 fork stayed unchanged.
None of these results justify replacing the default rule. A full set of
prior cells per source also scales poorly as the number of winners grows.
