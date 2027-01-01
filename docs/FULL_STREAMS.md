# Full-layer learning and execution

## What runs

[Full stream](../tools/diagnostics/full_stream.cpp) feeds binary inputs to
`HTMLayer::step`. The production layer calculates overlap, selects winners
by inhibition, updates spatial permanence, learns sequences, predicts cells
and updates distal and proximal pooling. There are no injected winners or
resets. The [direct column test](GENERATED_STREAMS.md) bypasses the first
three stages and proximal learning. Use it to isolate sequence memory.

Build and run from the engine repository.

```sh
cmake --build build --target htm_full_stream
./build/htm_full_stream
./build/htm_full_stream --controls
./build/htm_full_stream --shuffle
./build/htm_full_stream --quick
```

The default runs all stages. Controls add runs without temporal pooling
(mode 0) and with distal pooling only (mode 1). Mode 2 uses both.
The quick run measures 470 steps including scoring. Its time excludes
construction and includes input handling and scoring.

Read the output in this order.

```text
columns input_bits requested_winners patterns seed mode hits predicted actual bursts recognised scored ambiguous steps seconds
```

A hit is a predicted column that wins on the next step. Calculate precision
as hits divided by predicted columns and recall as hits divided by actual
winners. The burst fraction includes continued bursts. Recognition compares
the current winners with a frozen reference for each symbol. Count a tie
or zero overlap as ambiguous. A high prediction score can hide identical
representations for different inputs.

## Test design

Each binary input has one eighth of its bits set. Generate sequences of
4 to 13 symbols with repetition. Half form pairs with a shared interior
and different starts and endings. Shuffle every pass. Train for 20 passes,
then score five passes with learning still enabled. Only the generator
knows the boundaries. Seeds are 7013, 8127 and 9481.

The three cases change input size, network size and pattern count together.
They measure performance under increasing load. They cannot isolate the
cost of changing any one dimension or establish generalisation to unseen
transitions. The two-layer chat tests use the word encoder and different
learning rates. Report those scores separately.

## Changes

The overlap graph used to add connection and sum tasks during execution.
The first submission could finish without computing the scores. Build
all tasks before submitting the graph once. Extract patches in parallel
across columns, including grids with only one row.

The layer shares Taskflow workers. Both inhibition rankings can run in
parallel. Selecting winners stays ordered because nearby candidates spend
the same remaining capacity. Update the count for each affected
neighbourhood when a column wins. Do not rescan all its neighbours for
each candidate. Keep score buffers read-only, even when both rankings
receive the same vector. Spatial learning updates each winning column's
previous input in the same task as its permanence update.

With distinct targets, an empty predecessor set no longer consumes a
sequence slot. Keep the new learning cell so the next step can learn from
it. This also prevents a blank input from causing an empty replacement.
In the forecast diagnostic a spurious first claim rotated the context
cells on later repetitions and confused the two outcomes of a shared input.

The experimental `overlap.shuffle_potential_ties` option gives each column
a deterministic shuffle of input ranks. It only affects the
potential overlap score. Its default is false. Compare paired streams
before enabling it. Changing ranks can separate some inputs and merge
others.

## Results

The previous direct-column experiment used a serial substitute. Rebuilding
the four calculators at 9eba48c with Taskflow reproduced every count in
all 72 rows. That verifies the isolated result. It does not establish the
same accuracy when the layer chooses its own winners.

These runs use real Taskflow. The full layer receives raw binary inputs.
Each row combines three seeds. The two numbers in each score are next-step
precision and recall. The first column of scores uses the execution changes
at 0a611a4. The second includes the empty-history fix. The third also enables
shuffled potential ranks.

| Columns / input bits / patterns | Before allocation fix | After allocation fix | With shuffled ranks |
|---|---:|---:|---:|
| 96 / 64 / 4 | 59.1% / 60.1% | 61.4% / 61.4% | 62.8% / 64.6% |
| 192 / 128 / 12 | 70.1% / 59.3% | 70.8% / 61.5% | 71.9% / 63.3% |
| 384 / 256 / 24 | 72.8% / 43.7% | 72.3% / 43.6% | 71.8% / 49.4% |
| All | 71.3% / 47.4% | 71.3% / 47.8% | 71.4% / 52.7% |

The largest case still misses about half the next winners. With default
ranking the allocation fix slightly reduced recall in this case. Across
all sizes the fix increased ambiguous recognition trials from 160 to 175.
Shuffling reduced the count to 90. Compare both recognition and prediction
before drawing a conclusion about learning.

## What proximal pooling changed

At `e137ede` each mode ran 28,775 steps across the same nine streams.
The default run matched the control run with both stages on every count.

| Temporal pooling | Precision | Recall | Bursting | Recognition |
|---|---:|---:|---:|---:|
| Off | 71.73% | 47.62% | 45.10% | 95.05% |
| Distal only | 71.33% | 48.41% | 44.45% | 95.05% |
| Distal and proximal | 71.33% | 47.83% | 45.68% | 96.96% |

Proximal updates helped distinguish inputs on the smallest network.
At 384 columns both modes recognised every scored input. Adding proximal
updates reduced recall from 44.70% to 43.62%. Recognition alone cannot
explain lost context. The next check is to track which cells represent
each recognised input and which of their synapses survive competition.

## Execution checks

Three runs per version used 96 columns and 470 steps. Median times were
5.24 seconds at `9eba48c`, 0.81 seconds at `0a611a4` and 0.39 seconds at
`e137ede`. The first two gave 965 hits, 1874 predictions, 1880 winners
and 804 bursts. The last gave one fewer prediction. The updated timings
varied from 0.35 to 0.97 seconds. This small CPU test cannot establish
how throughput scales with network size or worker count.

At `e137ede`, 150 of 154 enabled engine tests passed. Three failures
cover the same repeating sequence. The fourth requires a larger increase
in pooling from layer zero to layer one. One test was disabled.
The two-layer text test lost recall with the allocation fix, so the chat
repository keeps `0a611a4` while that regression is open.

The build used GCC, C++17, Taskflow, yaml-cpp and GoogleTest. The CPU tests
ran without a GPU or GUI. The first-run overlap test uses one worker and
four workers, changes the inputs, checks both outputs and verifies that
the task graph does not grow on replay.
