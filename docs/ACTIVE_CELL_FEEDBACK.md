# Can activity in a higher layer help predict a long sequence?

The [distal bus experiment](DISTAL_BUS.md) tests the next step without reserving input positions.

The test starts from `99fd55a`. It uses the existing learning rules.
Layer 1 performs spatial and sequence learning. Only the higher layers
can learn temporal pools. They use the same learning rates so that the
third layer has to earn any increase in persistence.

## How feedback enters the network

[The diagnostic](../tools/diagnostics/feedback_trace.cpp) calls the
production `HTMLayer::step` once per layer per input. Taskflow runs
overlap, inhibition, spatial learning, cell selection, prediction,
sequence learning and the enabled temporal pooling calculations.
The diagnostic handles the connections between layers. It leaves
the normal region, its configuration and its feedforward path unchanged.

| Input at step t | Forward positions | Reserved positions |
|---|---|---|
| Layer 1 | Sensory input at t | Layer 2 active cells at t−1 |
| Layer 2 | Layer 1 active cells at t | Layer 3 active cells at t−1 if present |
| Layer 3 | Layer 2 active cells at t | None |

The first feedback vector is zero. Each upper cell has its own binary
position. A lower layer reads the previous upper output before the upper
layer steps. A change in layer 3 therefore takes two steps to reach
layer 1. Only active cells enter the feedback path. The network receives
no expected endings, sequence labels, separators or resets.

The silent control uses identical dimensions with zeros in the reserved
positions. A separate control omits the reserved positions entirely.
There are two layouts. One appends all feedback after the forward input.
The other distributes the forward positions evenly across the combined
input and fills the remaining positions with feedback in order. Both
preserve all forward bits. Layer 1 in case A has 128 forward bits and
512 feedback slots. Layer 2 has 512 forward bits and another 512 slots
when layer 3 is present.

The raw feedback path includes every active cell in bursting columns.
The persistent variant sends cells active in both previous steps. It
excludes any column with all its cells active on either of those steps.
It uses only the output bits. The staged variant starts raw feedback
after 100 passes of training with silent slots. This schedule tests
whether learning without feedback at first avoids a self-sustaining
loop. It does not establish that the pools have settled by pass 100.

## Streams and controls

| Stream | Input bits | Columns per layer | Winners | Patterns | Length | Shared interior | Seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 128 | 128 | 8 | 4 | 8 | 5 | 6301 |
| B | 96 | 96 | 6 | 2 | 12 | 9 | 17431 |

Each pattern starts with a different token. Pairs share an interior and
then take different paths. Each token has one eighth of its bits active.
Each new run starts with an empty network. Shuffle the pattern order on
each of 200 training passes. Use a new order seed for 20 scored passes
with learning still on. We test familiar sequences in a different order.
The two streams vary several properties together. They cannot isolate
the effect of network size or establish generalisation.

[The suite](../tools/diagnostics/feedback_suite.py) defines the cases.
In a run name such as `i-3_1_2`, the numbers identify depth, upper-layer
pooling (0 off or 1 on) and feedback. The final number is −1 for no slots,
0 for silent slots, 1 for layer 2 to layer 1, and 2 for both adjacent
feedback paths. The group letters identify the following comparisons.

| Group | Stream | Layout | Feedback when enabled |
|---|---|---|---|
| a | A | Appended or no slots | All active cells |
| b | B | Appended | All active cells |
| i | A | Interleaved | All active cells |
| j | B | Interleaved | All active cells |
| p | A | Interleaved | Persistent active cells |
| q | B | Interleaved | Persistent active cells |
| s | A | Interleaved | All active cells after warm-up |

## How to read the scores

[Raw counts and percentages](results/feedback.csv) include two late
training windows and the scored window ending at pass 220. The scorer
freezes references from the pass immediately before each window.
Use the rows ending at 220 for comparisons. Do not infer convergence
from a fixed number of passes.

- Input recognition uses the unique best Dice match between winning
  columns and the frozen reference for each token. For shared tokens
  the last presentation supplies the reference. A tie or zero overlap
  gives no answer. This check uses the external token identity even if
  feedback changes which columns win.
- [Entry precision and recall](SEQUENCE_LEARNING.md) measure newly active
  columns. A false forecast always costs precision. Continued wins need
  no fresh forecast. Empty denominators are blank. A fixed pattern cannot
  pass by predicting nothing.
- Bursting is the percentage of winning columns that burst, including
  continuing bursts. A clean step has no burst anywhere in the layer.
- Retention counts a winning column once if at least one identical cell
  stayed active without a burst across two steps. Triple retention requires
  the same cell on three steps. Compare against retention between patterns
  and with pooling off. Shared features alone can cause persistence.
- The fork is the first different input after the shared interior. Score
  its forecast before presenting it. Count extra predicted columns and how
  many also won on the competing path in that pass. An unchanged active
  cell set on both paths counts as a merge in both directions.
  `same_forecast` counts identical column forecasts for both paths.
  Where both paths have new winners (`paired_entries`), `covers_both`
  counts forecasts containing all new winners from both paths.
- At the fork, `state_correct` compares the last shared active cells
  with the reference at the same position on each path. The separate
  `prefix_correct` check uses cells that persisted anywhere in the shared
  interior. A layer can carry context even when its cells keep changing.
- Read feedback availability on the **sending** layer. For a fork at t
  the receiver makes its forecast at t−1 using upper activity from t−2.
  The persistent filter also needs activity at t−3. `raw_equal` and
  `held_equal` count trials where the two paths supply identical bits
  before and after filtering. `held_empty` counts empty filtered vectors.
  `held_bits` sums their active bits. Silent runs show what was available
  had the connection been enabled. The raw and held correctness and
  abstention counts compare these delayed vectors with the corresponding
  frozen references. Each comparison uses only the available bits.
- Prefix recognition compares only the active cells on the last shared
  input with frozen sets of cells held across consecutive shared inputs.
  Ending recognition compares the earlier predictive columns with frozen
  first-ending winners. Joint success also requires the observed winners
  to identify the correct ending. The chain score requires all three.
  Abstentions count in the denominator. A and B have 80 and 40 trials.
  Their different numbers of possible endings affect chance performance.
- Inspect distinct activity and new winner counts before interpreting
  low bursting or high persistence. An identical output for every sequence
  fails even when none of its cells burst.

## Reproduce

Run from the repository root with the engine dependencies installed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
./build/htm_feedback_trace --check
python3 -m unittest discover -s tools/diagnostics
python3 tools/diagnostics/feedback_suite.py traces --run ./build/htm_feedback_trace > feedback.csv
```

Omit `--run ./build/htm_feedback_trace` to rescore the existing files.
For one comparison, run the following commands.

```sh
./build/htm_feedback_trace 128 128 8 8 4 5 6301 3 1 0 --interleave > silent
./build/htm_feedback_trace 128 128 8 8 4 5 6301 3 1 2 --interleave > feedback
python3 tools/diagnostics/feedback_scores.py silent feedback
```

The wiring check compares the input actually stored by each layer with
the expected forward and delayed bits, including the initial zeros and
a step with feedback muted. The trace starts at pass 141. Scoring can
therefore use a complete reference before the first reported window.

## Measurements

Across 23 runs, feeding back higher-layer activity failed to improve
layer 1's ability to distinguish the two endings. The clearest improvement
was in layer 2 on stream A. We still lack a reliable way to pass that
information to layer 1.

### Did upper cells stay active for the right sequence?

All percentages below cover passes 201–220. The two-step and three-step
columns measure retention within a sequence. The boundary column measures
two-step retention across consecutive shuffled sequences.

| Stream | Run | Layer | Bursting | Two steps | Boundary | Three steps |
|---|---|---:|---:|---:|---:|---:|
| A | Pooling off, no slots | 2 | 11.47% | 4.15% | 4.38% | 0% |
| A | Pooling on, no slots | 2 | 7.28% | 8.57% | 8.44% | 0% |
| A | Silent | 3 | 13.93% | 4.87% | 9.06% | 0% |
| A | Persistent, both links | 2 | 7.14% | 8.39% | 16.41% | 0% |
| A | Persistent, both links | 3 | 27.77% | 7.34% | 19.84% | 0% |
| B | Silent | 2 | 15.15% | 9.36% | 17.08% | 1.83% |
| B | Silent | 3 | 19.39% | 13.64% | 12.50% | 3.50% |
| B | Persistent, both links | 2 | 10.61% | 15.45% | 10.42% | 0% |
| B | Persistent, both links | 3 | 11.89% | 19.62% | 10.00% | 0% |

On A, enabling layer 2 pooling reduced bursting. Cells were about as
likely to persist across a boundary as within a sequence. Layer 3 was
still changing. Its silent control burst rate fell from 24.11% to
19.67% to 13.93% over the three windows. On B, filtered feedback gave
layer 3 more two-step retention than layer 2. No cell survived three
consecutive steps without a burst in either layer in that run.

### Did layer 1 predict the right ending?

Appending silent feedback positions reduced layer 1 input recognition on
A from 100% to 43.75%. Moving the sensory positions changed which columns
won even before feedback started. With interleaved silent positions,
all 5,120 recorded rows for layers 1 and 2 matched the unpadded two-layer
run with pooling enabled. The table uses interleaved positions throughout.
Precision and recall cover new features at the fork. A dash means the
network produced no new winners and no false forecasts.

| Stream | Feedback | Input recognition | Bursting | Precision | Recall | Covers both endings |
|---|---|---:|---:|---:|---:|---:|
| A | Silent | 100% | 3.55% | 59.42% | 76.88% | 28/80 |
| A | All, 2 to 1 | 0% | 50.00% | — | — | — |
| A | All, both links | 6.25% | 63.57% | 5.66% | 5.00% | 0/40 |
| A | All, both after 100 passes | 0% | 62.50% | — | — | — |
| A | Persistent, 2 to 1 | 100% | 4.58% | 50.97% | 77.97% | 40/80 |
| A | Persistent, both links | 100% | 4.58% | 50.97% | 77.97% | 40/80 |
| B | Silent | 66.67% | 0.53% | 50.00% | 100% | 40/40 |
| B | All, both links | 0% | 16.67% | — | — | — |
| B | Persistent, both links | 66.67% | 0% | 50.00% | 100% | 40/40 |

With raw feedback on both links, the upper layers on A and all three
layers on B each produced one fixed active pattern. Delaying feedback on
A also left all three layers stuck. Filtering preserved sensory recognition.
On B, layer 1 then predicted all 220 new winners and 220 extra columns.
Every extra column won on the other path. The forecast was identical
for both histories on every trial.

### Where did the context go?

On A with both filtered links, layer 2 improved its fork precision from
44.39% to 69.08% and recall from 69.72% to 84.98% against the silent
control. Its forecasts identified the correct ending on 66 of 80 trials,
up from 47. Of those 66, the observed winners confirmed 62. Only 12 also
identified the sequence using persistent prefix cells. The last shared
active cells alone identified it on 57 trials.

At the instant layer 1 made its forecast, the earlier raw layer 2
activity differed between the two paths in all 80 trials. Filtering
left **zero bits on all 80 trials**. Layer 1 had identical active cells
on the last shared step for each pair. On B, filtering left an empty
vector on 30 of 40 trials.

Can we identify the history using only this delayed layer 2 output?
These are offline matches against pass 200. The network never sees
the reference patterns or their labels.

| Stream, both filtered links | Raw correct | Raw wrong | Filtered correct | Filtered abstentions |
|---|---:|---:|---:|---:|
| A | 64/80 | 16/80 | 0/80 | 80/80 |
| B | 22/40 | 18/40 | 10/40 | 30/40 |

On A the filter discarded useful context. On B the raw output barely
exceeded the 20 correct answers expected from guessing between two
paths. These are repeated trials on the same trained networks.

The next test should first check whether the delayed layer 2 cells
consistently identify the right history across independent runs. Then
test whether those cells help select a cell within a column that already
won on sensory evidence. This keeps feedback out of the competition
between sensory columns. The risk is that unreliable context could
still select the wrong cell. Compare against silent and shuffled feedback
and require better fork precision without losing recall or recognition.
Test more seeds, larger layers and different overlaps before changing
the normal network.
