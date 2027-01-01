# Why sequence predictions fail after training

The first change worth testing is how a column learns when it wins twice in a row.
The next is how cells keep different histories through a shared sequence.
Neither proposal has been applied to the learner.

## What we measured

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

## Where the misses occur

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

## Experiments in priority order

1. Let a continuing column select and reinforce a transition using the
   previous learning cells. Compare its forecast before the input arrives.
   Keep the usual limits on synapses and segments. Repeated activity could
   reinforce persistence too strongly. Simply predicting all previous winners
   would add 8,340 false predictions in layer 1 on the zero shared case.
2. When a segment predicts incompatible outcomes repeatedly, track which
   presynaptic cells distinguish successes from errors. Preserve the old
   transition and allocate a separate cell for a reliably different history.
   If histories have already merged, track the error back to where they
   were still distinct. This needs bounded local history and uses more memory.
   Splitting on noise would waste cells and damage genuinely ambiguous paths.
3. Compare the current layer 2 input with a sparse version that passes only
   selected cells during bursts. This may reduce changes after an unexpected
   predecessor. It could also hide uncertainty and propagate a wrong choice.

Test one change at a time. Repeat across fresh seeds, input densities, sequence
lengths, repetitions, ambiguous branches and network sizes. Measure false
predictions, recall, segment use and step time. Check old paths again after
learning new ones. Then compare layer 2 pooling on and off with layer 1 pooling
off, including prediction at pool changes. This run establishes no pooling benefit.

## Reproduce

Use Python 3.10 or newer and the project's build dependencies. Run from the
engine root. The trace program exits on a prediction replay mismatch.

```sh
set -e
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_sequence_trace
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
```
