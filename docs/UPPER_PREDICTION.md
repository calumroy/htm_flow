# Why layer 2 predicted both endings

**Four shared cells were enough to activate three segments for the wrong
ending.** Layer 2 still predicted all six winning columns. The paths had
different active cells, but each of those three segments also received
enough evidence to fire. This explains the first additional false forecast
we traced. Other errors need separate checks.

## What changed during learning?

We compared the [current allocator](ALLOCATION_TRANSFER.md) with a rule
that protects recently successful segments when a column is full. Only
layer 1 used the trial rule. Both networks continued learning with the
same initial conditions, input order and upper learning rule. Each layer
ran the Taskflow spatial, inhibition, proximal and sequence calculations.
Layer 1 had pooling off. Layer 2 received only layer 1 active cells.
There was no feedback.

The first replacement choice changed during training. Later a bursting
column chose a different cell for learning. A burst activates all the
cells in that column, so the upper layer initially received exactly the
same signal. Three later inputs produced different signals before the
first difference in upper winners. By then the lower outputs matched
again. The upper layers had already learned from different histories.

In the first scored disagreement that added false forecasts, one of
the three segments had previously fired correctly with six sources on
the other path. Four of those sources were active on this path. Each of
the three segments saw those same four sources, above the threshold of
three. The network could recognise the correct ending while predicting
parts of the other one.

We replayed each upper layer from the start. For the last seven inputs
before the ending we exchanged the two lower output streams. Two inputs
actually changed. We kept the input at the ending fixed in each run.
The replay matched the original upper trace up to the exchange. The
forecast and resulting activity also matched each run's own result.
One upper layer still made zero false forecasts and the other still
made three. Changing just the current presentation could not reverse
what the networks had learned earlier in this example.

## How common was the problem?

Six paths formed three pairs. Each had four distinct inputs, three shared
inputs and four ending inputs. The network received continuous 128-bit
rows without labels or resets. We trained for 100 shuffled passes and
scored the first ending input over 20 more. The following counts cover
240 decisions across two seeds, with 96 columns and six winners per layer.

| Different endings, pooling on | Current | Protect in layer 1 |
|---|---:|---:|
| Layer 1 correctly predicted new winners | 1,112 / 1,300 | 1,193 / 1,300 |
| Layer 2 correctly predicted new winners | 1,299 / 1,328 | 1,114 / 1,320 |
| Layer 2 false forecasts | 212 | 488 |
| Layer 2 new winners that burst | 29 | 206 |
| Layer 1 repeated its exact active cells after the other path | 137 / 188 | 151 / 188 |
| Layer 2 repeated its exact active cells after the other path | 145 / 188 | 85 / 188 |

A return means the paired path occurred since the previous visit. Other
paths can intervene. We compared the active cells just before the ending.
This measures repeatability across visits. It does not measure how long
a pool stays active within a sequence.

We also compared each path with the latest visit to its competitor.
Layer 1 matched exactly on 52 of 240 final shared inputs with the current
rule and 39 with the trial. In the trial, 21 matches lasted one input
and 18 lasted two. The earlier cues were still distinct. Layer 2 matched
exactly on zero and three visits respectively. With common endings layer 1
never matched exactly at that point, while layer 2 matched on 40 and 14
visits. Whole patterns rarely had to coincide for a false forecast.

The trial removed 177 false forecasts and added 453. Of those additions,
449 came from changed forecasts and four from changed winners alone.
For 353, all firing segments for the false column were last allocated
at the other path's first ending input. Allocation alone cannot show
what a segment still represents.

For 265 additions, at least one segment had correctly predicted its
destination cell entering on the other path since its last growth.
In 110 additions a segment used a strict subset of its earlier sources.
In 122 it used exactly the same sources. Multiple segments can predict
one column, so these counts can overlap.

## How sensitive was the result?

Each entry shows false forecasts and bursts of newly winning columns in
layer 2. The larger networks used the same fresh seed as the smaller
network in the last three rows. Each of those rows covers 120 decisions.

| Endings | Pooling | Columns / winners | Current false / bursts | Trial false / bursts |
|---|---|---:|---:|---:|
| Different | On | 96 / 6 | 212 / 29 | 488 / 206 |
| Different | Off | 96 / 6 | 552 / 108 | 494 / 215 |
| Common | On | 96 / 6 | 301 / 93 | 288 / 147 |
| Common | Off | 96 / 6 | 251 / 8 | 348 / 187 |
| Different, fresh seed | On | 96 / 6 | 95 / 13 | 100 / 3 |
| Different, fresh seed | On | 192 / 6 | 302 / 56 | 288 / 75 |
| Different, fresh seed | On | 192 / 12 | 841 / 184 | 547 / 154 |

The benefit changed with the network. Increasing winners also changes
segment capacity and the activation threshold in this diagnostic. One
seed cannot isolate which of those changes mattered.

## Does weaker support predict an error on later visits?

For each upper segment we saved the sources active on its last correct
new-cell prediction during training. We discarded that record on growth
and never added scoring examples to it. At forecast time we compared
the active sources with this record. We included only columns with one
firing segment and a surviving record. We then checked whether the
column won. These are **false forecasts / eligible forecasts** for the
unchanged network with pooling on.

| Endings | Columns / winners | Same sources | Strict subset |
|---|---:|---:|---:|
| Different, original seeds | 96 / 6 | 7 / 969 | 166 / 444 |
| Common, original seeds | 96 / 6 | 240 / 1,061 | 48 / 120 |
| Different, fresh seed | 96 / 6 | 8 / 664 | 34 / 40 |
| Different, fresh seed | 192 / 6 | 55 / 285 | 36 / 122 |
| Different, fresh seed | 192 / 12 | 4 / 626 | 310 / 414 |
| Random, fresh seed | 96 / 6 | 147 / 279 | 7 / 19 |

A partial match often carried more risk. Yet 86 of 122 partial matches
on the larger network with six winners predicted a column that won.
Rejecting every partial match would suppress them too. The random control
used a separate coin flip for each ending after the same lead-in.
Even identical support was wrong about half the time in that control.
The counts describe column forecasts, not guesses of the coin flip.
Repeated visits to the same paths are correlated.

## Next test

Keep the current learning rule. Trace each segment from growth to its
first correct and first incorrect forecast. Check whether sources that
distinguish the paths were missing at growth, never connected or later
weakened. Compare sources present during success with those present
during failure. Test whether the distinction predicts future errors
before using it to change learning. A source that is equally active in
both cases gives the segment no basis for choosing between the endings.

## Reproduce the comparison

Use a disposable engine worktree. The [patch](../tools/diagnostics/allocation_trace.patch)
adds recording and replay only to that build. The [scorer](../tools/diagnostics/paired_transfer.py)
runs 14 paired comparisons and exchanges the lead-in on the first pair.
The measurements used two Taskflow workers per process. Worker counts
and hardware can affect reproducibility.

```sh
git worktree add --detach ../htm-pair HEAD
cd ../htm-pair
git apply tools/diagnostics/allocation_trace.patch
sh setup.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
build/htm_feedback_trace --check
python3 -B tools/diagnostics/paired_transfer.py build/pairs \
  --generate build/htm_feedback_trace --swap build/htm_feedback_trace > build/pairs.csv
python3 -B -m unittest discover -s tools/diagnostics
```

Omit `--generate` to reuse recorded data. Each raw trace has one row per
step and layer. The matching `.seg` file records learning cells (L),
allocations (A), growth claims (G) and firing slots with their active
sources (S). The scorer checks alignment and matches firing slots to
forecast columns. Step numbers start at one. The first differences and
first additional trial error are shared by both rows of each pair.
Blank replay fields mean the exchange was not run.
