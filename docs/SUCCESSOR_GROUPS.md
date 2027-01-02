# Does learning separate groups make a useful temporal pool?

**Keep this rule experimental.** Learning several groups of successor
cells can keep an output stable without changing the underlying network.
Letting those groups compete for ordinary columns broke predictions.
A score based on persistence alone would have favoured the wrong change.

The [follow-up investigation](POOL_BOUNDARIES.md) checks how much of
the overlap comes from the order of presentation. It distinguishes
retained cells from cells that independently win a second time.

## What prior tests ruled out

- The [text investigation](https://github.com/calumroy/chat_htm/blob/22a4db9/docs/TEMPORAL_POOLING_INVESTIGATION.md)
  found that a cue could keep its columns and lose the cells that
  identified the history. Sequence memory could also reuse a segment that
  pooling still needed. This experiment leaves those segment slots alone.
- The [local rule](LOCAL_POOLING.md) can strengthen an unrelated successor.
  [Earlier comparisons](POOL_VALIDATION.md) found that more repeated
  winners could coincide with worse recognition. A new pool must survive
  changes inside a sequence and release cells when a different sequence starts.
- The [distal bus trials](DISTAL_BUS.md) used one extra set of connections
  per cell. Letting it compete raised bursting. A separate output could
  grow and carry activity across boundaries. Here we keep the ordinary
  winner budget as a separate limit on the number of output cells.

## What we changed

In the [diagnostic](../tools/diagnostics/successor_groups.hpp) a newly
winning column contributes a cell only if the exact cell was predicted
and the column did not burst. Every cell in the previous pool can learn
up to six groups of those new lower-layer cells. Each group has the
existing segment width. Separate groups allow learning one successor
without weakening the connections to another.

For these full-width input patches, count confirmed entries and subtract
predictions of cells that failed to activate. If that balance does not
exceed the existing activation threshold, release the previous pool.
Otherwise, a cell can remain if one learned group has enough connected
matches after the same error deduction. Different cells can use different
groups. There is no sequence identifier, time limit or reset.

Use the group with the most matching live synapses above threshold.
If none matches, allocate a new group or reuse the least recently matched
one. Score connections before adjusting them. An active synapse gains
0.12 and an inactive one loses 0.05. A new connection needs three
uninterrupted observations to exceed 0.30. Continued activity cannot
supply a new confirmation. Freshly confirmed upper cells fill vacant
places in a fixed seeded order.

The control called **carry** applies the same error check, capacity and
order but skips the learned group match. It tests whether recent activity
alone explains the result. The separate output never enters the ordinary
column competition. The suite compares the complete ordinary trace with
the control, including the predictive cell masks.

## Why competing groups caused bursts

We compared two fresh three-layer networks with the same inputs and
seed. On B, the first change in layer 2 winners occurred on pass 8.
Step numbers below start at one. Column IDs start at zero.

| Step | Ordinary winners | With competing groups | What happened |
|---|---|---|---|
| 175 | 58–63 | 48, 49, 58–61 | Two earlier winners stayed. Neither layer burst. |
| 176 | 11–16 | 12, 15, 58–61 | Both networks had predicted 11–16. Four continuing columns displaced four predicted entries. |
| 177 | 85–90 | 85–90 | The control had predicted all six and some extras. The changed network predicted 11–16. All six winning columns burst. |

On A, the first change was at step 118. By step 120 both networks had
the same eight winners. All eight burst in the changed network and
none burst in the control. The question to ask at a pooling decision is
which evidence the next prediction loses when a column stays active.

| Stream | Layer 2 three-step retention | With competition | Ordinary bursting | With competition |
|---|---:|---:|---:|---:|
| A | 0.00% | 24.71% | 7.28% | 37.10% |
| B | 1.83% | 18.21% | 15.15% | 41.59% |

These are actual winning columns. A retained column must keep at least
one identical active cell without a burst for all three steps.

## What the separate output learned

The next table uses layer 2 output cells. It counts the fraction of
cells present now that were also present on the previous two inputs.
The boundary columns count cells present on both sides of a change
between different sequences. Lower boundary retention is better.
These percentages use the output size as denominator. Empty outputs
are counted separately in the results.

| Stream | Carry three steps | Learned three steps | Carry across boundary | Learned across boundary | Carry joint | Learned joint |
|---|---:|---:|---:|---:|---:|---:|
| A | 66.78% | 46.52% | 27.54% | 14.65% | 0/80 | 28/80 |
| B | 73.64% | 45.25% | 47.83% | 44.93% | 0/40 | 0/40 |
| C | 45.39% | 35.21% | 47.17% | 20.73% | 6/80 | 7/80 |
| D | 57.61% | 36.82% | 36.27% | 22.29% | 3/80 | 0/80 |
| E | 44.28% | 36.32% | 60.25% | 23.22% | 27/80 | 32/80 |
| F | 84.98% | 62.71% | 40.62% | 1.87% | 5/80 | 7/80 |

A joint success requires two correct matches. Before the first different
input, match the current output to a frozen reference for each ending.
Then match the observed ending to the same references. Each reference
contains cells seen twice or more in that ending on pass 200. Ties,
empty references and wrong answers receive zero credit. We also score
the midpoint independently because a short ending leaves little room
for any repeated cell. Sequence identity is available only to the scorer.

Pooling with learned groups retained fewer cells than carry across
sequence changes on all six streams. It also retained fewer within
sequences. Layer 2 joint success improved from 41/440 to 74/440 across
presentations. At the midpoint it rose from 143/440 to 194/440. On D,
the joint score at the split fell from 3/80 to 0/80. On B, neither
ending produced a repeated cell in the pass 200 reference. Every
forecast therefore failed. That is a failure to form a reference pool.

Layer 2 identified the current history on 211/440 presentations, up
from 149/440 with carry but close to 208/440 using ordinary non-bursting
cells. Layer 3 joint success was only 14/440 with learned groups.
The extra output on layer 2 is not the forward input to layer 3.
Both layers calculate their separate outputs from ordinary activity.

Across all six streams the layer 2 output retained 42.46% of its cells
for three steps, down from 58.91% with carry. Retention across changes
fell from 42.62% to 19.44%. Learned groups gave an empty output on
504/3,840 inputs versus 496 with carry. At the split, 84/440 forecasts
identified the later pool and 74 were also confirmed by observation.

The ordinary traces from passes 141–220 were byte-for-byte identical
for the control, carry and learned groups on each stream. The separate
output did not improve ordinary layer 2 retention, reduce existing bursts
or change next-input recall. It did not add bursts either.

## Does passing the output down help layer 1?

The bus reads the previous upper output and uses the same signed votes
as the earlier experiment. Precision and recall count [new features](SEQUENCE_LEARNING.md)
at the first different input. Bursting covers all within-sequence winning
columns. Correct ending counts forecasts closest to the right frozen
first-ending pattern. This is a different test from recognising the
entire later pool above.

| Stream | Bus | Precision | Recall | Bursting | Correct ending |
|---|---|---:|---:|---:|---:|
| A | Off | 59.42% | 76.88% | 3.55% | 24/80 |
| A | Carry | 83.51% | 87.03% | 2.30% | 66/80 |
| A | Groups | 88.84% | 89.53% | 2.86% | 70/80 |
| B | Off | 50.00% | 100.00% | 0.53% | 0/40 |
| B | Carry | 65.46% | 97.92% | 1.44% | 27/40 |
| B | Groups | 46.15% | 50.00% | 6.70% | 18/40 |
| D | Off | 58.71% | 87.97% | 3.66% | 14/80 |
| D | Carry | 72.52% | 92.34% | 2.72% | 63/80 |
| D | Groups | 78.83% | 80.31% | 5.45% | 62/80 |

On A the learned bus improved layer 1 ending matches from 24 to 70.
Carry alone reached 66. On D, the second seed, carry reached 63 and
the learned bus reached 62. Layer 2 bursting rose from 13.95% to 24.17%
on D with the learned bus. On B, layer 1 missed half the new features.
The bus can veto a local forecast, so a wrong vote can create a burst.
The results do not justify enabling either bus by default.

The next test should isolate ambiguous transitions such as B. Check
whether a pooled cell recognises a specific history when two histories
reliably predict the same features. Compare against carry. Preserve
the ordinary winners and test the effect on the next transition before
letting a pooled signal suppress a local forecast.

## Test conditions

| Stream | Input bits | Columns per layer | Winners | Length | Shared inputs | Patterns | Seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 128 | 128 | 8 | 8 | 5 | 4 | 6301 |
| B | 96 | 96 | 6 | 12 | 9 | 2 | 17431 |
| C | 160 | 160 | 10 | 9 | 4 | 4 | 8923 |
| D | 128 | 128 | 8 | 8 | 5 | 4 | 2179 |
| E | 192 | 192 | 12 | 10 | 6 | 4 | 3187 |
| F | 256 | 192 | 8 | 7 | 0 | 4 | 7193 |

A and B informed the design. C and D repeat prior streams. E and F
are new. F has no shared interior, so its first decision follows only
one input. Each network learns online for 200 shuffled passes, then
continues learning for 20 scored passes with a different shuffle seed.
This tests familiar patterns. All runs use Taskflow, spatial learning,
inhibition and sequence memory. Layer 1 never pools.

[Raw counts and percentages](results/groups.csv) include windows ending
at passes 180, 200 and 220. Use 220 for the tables. The run suffixes
are off for pooling disabled, no suffix for ordinary upper pooling,
r for carry, g for learned groups, p for competition, u for carry with
the bus and v for learned groups with the bus. The source column
distinguishes the extra output from ordinary non-bursting cells.
The native columns always measure the actual network.

Run from the engine root with the usual dependencies installed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
python3 -m unittest discover -s tools/diagnostics
python3 tools/diagnostics/group_suite.py traces --run ./build/htm_feedback_trace > groups.csv
```

Omit the executable argument and its flag to rescore. The standard trace
starts at pass 141. For the early comparison we recorded from the first
pass by removing the output guard on `net.write` and compared the first
40 passes of A and B against their competing runs.

The experiment stores up to K groups of S synapses per upper cell.
For N cells the additional connection storage is O(NKS). With W active
pool cells and I confirmed inputs, checking the groups costs O(WKS)
and updating them costs O(WIS) with the current linear searches.
Taskflow updates independent banks in parallel. Counting confirmations
also scans the input cells. All columns here see the full input. The
error count would need to cover each receptive field separately in a
network with local patches.

We compiled the CPU diagnostic directly with GCC and used two Taskflow
workers per process. On B a further run took 67.67 seconds for the
control and 63.12 seconds for the separate output. Peak resident memory
was 8,704 KiB for each run. Other trials ran concurrently and the load
changed. These single measurements cannot establish a speed improvement
or equal memory requirements.
