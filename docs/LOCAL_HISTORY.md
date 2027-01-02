# Can a cell tell when two histories need different predictions?

**Keep the default learning rate. Do not split cells on this evidence.**
Slower sequence learning improved ending recognition in some runs but
increased false predictions across the stream. One segment could use
its own synapses to distinguish two histories. The same test detected
only 56 of 4,549 branch errors across eight runs, all in one run.

This study used engine `54a1725` plus the diagnostic changes here.
The learning rates changed in live networks. The history checks ran
on recorded lower-layer activity. They marked forecasts they would
reject. They did not silence a cell, move a segment or alter learning.

## Example: one useful synapse

In stream `k`, segment 4529 had eight synapse positions. It could fire
whether or not the second synapse contributed. The cell could therefore
make the same forecast from two different sets of sources.

1. **Select.** In 16 resolved forecasts, all four without the second
   synapse failed. Of the 12 with it, ten succeeded. The rule selected
   this synapse at training pass 143.
2. **Verify.** The rule kept the choice fixed. In the next 16 forecasts,
   all three without that synapse failed. All 13 with it succeeded.
   Verification finished at pass 160.
3. **Score.** During evaluation, all eight forecasts without that synapse
   failed. All 12 with it succeeded. The two firing masks were 185 and
   187. Only the second bit differed.

This is a reason to investigate that segment. It is not evidence that
the earlier source cell should move. A distinction already reaches this
segment. In other cases the same sources support both outcomes.

## What the cell knows

The [local trial](../tools/diagnostics/local_history.py) uses only the
segment's connected synapses that fired, whether another segment also
predicted the same cell, and what happened to that cell next. The
[predictor](../src/sequence_pooler/predict_cells/predict_cells.cpp)
already records those bits. The trial adds bounded local memory. It
does not read other columns' histories, input identities, pattern
positions, scoring windows or later labels to choose a distinction.

A hit requires a fresh predicted entry, not a burst or continued win.
An absent predicted cell is a failure. Skip ambiguous credit when several
segments predicted the cell. Count the destination once in the totals.
Discard the segment's trial on a new growth version.

Each batch contains twice the segment width in resolved observations.
This gives wider segments more observations to compare more candidate
synapses. It is a diagnostic budget, not a statistical guarantee.

- **Immediate:** choose the synapse whose presence and absence give
  opposite outcomes. Require a margin of at least two on each side.
  Maximise the smaller margin. Start flagging the losing side immediately
  after selection.
- **Verified:** choose the same way. Require another disjoint batch with
  at least two failures and no hits on the losing side. The other side
  must still have at least two more hits than failures.
- **Exact mask:** apply the same verification to the worst complete
  firing mask against all other masks on that segment.

For all three, a subsequent hit on the flagged side cancels the rule.
The decision precedes that hit. The batches do not reuse observations.
Repeated patterns in a stream are not statistically independent.

## What verification changed

At the default rate, 5,317 correct and 4,549 incorrect lower-layer
**cell** forecasts occurred at the first different input after a shared
sequence. The immediate rule flagged 88 errors and 15 hits. Verification
flagged 56 errors and no hits. The exact mask flagged 16 errors and no
hits. Neither verified rule flagged any branch forecast at either slower
rate. Silence does not establish accurate separation.

In 3,248 of the 4,549 errors, the same segment version and firing mask
had already produced a correct entry in training. Both observations had
only one firing segment for that destination. This comparison is for
scoring only. A rule that reads only the current mask cannot distinguish
those observations. A slower update does not supply the missing input.

The [controlled trials](../tools/diagnostics/test_local_history.py)
isolate the decision from the network. With seed 85513 and eight synapses,
one source was randomly present or absent. After 256 warm-up observations:

- When that source determined the outcome, verification flagged all
  1,913 errors and none of 1,927 hits. With a common successful outcome,
  it flagged nothing.
- With independent random outcomes, immediate selection flagged 42
  errors and 40 hits. Verification flagged neither.
- When the association reversed, verification flagged 1,891 of 1,907
  errors and one hit. It needed that hit to retire the old rule.

These controls use two masks. They do not establish safety on rare masks,
many competing sources or changing input distributions.

## Slower learning in the running network

The [trace executable](../tools/diagnostics/feedback_trace.cpp) scaled
both the lower layer's sequence permanence increment and decrement.
It left initial permanence, thresholds, spatial learning, upper-layer
rates and capacity unchanged. Each rate used the same inputs and order
with upper pooling off and on. Lower activity and segment traces matched
between each pair. Count the lower layer once.

Each entry below gives **correct / false column forecasts** at the branch.
These are columns, not cells. A hit must newly win. A false prediction
does not win. The `New` column counts actual new winners.

| Stream | Seed | Columns / winners | New | 0.05 | 0.025 | 0.0125 |
|---|---:|---:|---:|---:|---:|---:|
| b | 17431 | 96 / 6 | 240 | 240 / 240 | 240 / 240 | 240 / 240 |
| n | 17431 | 96 / 6 | 240 | 234 / 222 | 240 / 240 | 228 / 192 |
| k | 23149 | 256 / 8 | 640 | 616 / 494 | 584 / 460 | 626 / 437 |
| l | 23149 | 256 / 16 | 1,280 | 1,217 / 953 | 1,217 / 970 | 1,220 / 982 |
| p | 59359 | 128 / 8 | 900 | 828 / 801 | 817 / 794 | 831 / 824 |
| small | 85513 | 128 / 8 | 620 | 589 / 461 | 599 / 592 | 610 / 605 |
| wide | 85513 | 256 / 8 | 637 | 608 / 620 | 621 / 655 | 610 / 594 |
| dense | 85513 | 256 / 16 | 1,103 | 973 / 746 | 973 / 769 | 1,027 / 694 |

`b` and `n` vary the training order with the same evaluation order.
The last three runs use new patterns and compare a larger layer at fixed
winner count and fixed sparsity. The gains on `dense` did not carry over
to `small`: quarter speed added 21 hits and 144 false forecasts there.

| Lower-layer measure | Default | Half | Quarter |
|---|---:|---:|---:|
| Branch precision | 53.90% | 52.85% | 54.14% |
| Branch recall | 93.73% | 93.48% | 95.27% |
| Whole-stream precision | 83.33% | 81.86% | 80.48% |
| Whole-stream recall | 94.11% | 94.13% | 94.51% |
| False forecasts | 12,029 | 13,326 | 14,646 |
| New bursts | 3,761 | 3,752 | 3,506 |
| Continuing bursts | 304 | 323 | 289 |

Quarter speed added 255 correct entries and 2,617 false predictions.
Fewer bursts did not mean better separation.

## Did the upper layer learn a better sequence?

Freeze the last training reference for each pattern. Compare the current
upper active cells before divergence with the context and ending references
separately. An ending reference contains nonbursting cells retained across
adjacent ending inputs. Score the observed ending independently. Require
a unique positive best Dice score. Empty references, ties and abstentions
remain in the denominator. Learning continues during scoring.

| Upper layer, out of 600 | Default | Half | Quarter |
|---|---:|---:|---:|
| Recognised context, pooling on | 136 | 130 | 163 |
| Forecast from active cells, on | 4 | 0 | 4 |
| Forecast from predictive cells, on | 153 | 188 | 234 |
| Recognised ending, on | 294 | 312 | 397 |
| Empty ending reference, on | 160 | 180 | 100 |
| Context, active forecast and ending all correct, on | 0 | 0 | 1 |
| Forecast from active cells, off | 8 | 12 | 4 |
| Recognised ending, off | 181 | 224 | 190 |
| All three correct, off | 0 | 0 | 0 |

Quarter speed improved recognition after the ending arrived. It did
not improve the active-cell forecast before the ending arrived.
Predictive cells answer a separate question. These measurements use
the ordinary layer, not a separate pool or a horizon-based readout.

## Decision and limits

The [constitution](HTM_FLOW_CONSTITUTION.md) requires the network to
keep useful history, not just reduce false predictions. The segment
test uses local evidence but lacks coverage. Its only verified branch
gain came from `k`. Do not use it to allocate a second cell.

The [cell route study](CELL_ROUTES.md) checks whether different incoming
segments on the same cell preserve a distinction after another sequence
intervenes. If the local evidence and the local outcomes are both identical,
a later error is not sufficient grounds to change that cell.

For width W the diagnostic stores up to 2W masks of W bits per segment
per trial and scans O(W²) bit positions when selecting a candidate.
With C cells and K slots per cell, worst-case storage and work per step
are O(CKW²) bits and bit checks respectively. The offline training-hit
comparison is separate from the rule. No parallel learning update or
new production setting was added. A live change still needs tests for
worker ordering, unchanged credit, old-path recall and cost.

## Repeat the study

From the engine root, build with C++17 and use a new output folder.
The 48 runs use 200 training and 20 scoring presentations per pattern.
`--jobs` runs independent networks. Omit `--generate` to rescore the
saved traces. Lower-layer columns repeat across pooling pairs in the CSV.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
build/htm_feedback_trace --check
python3 -B tools/diagnostics/local_history.py build/local-runs \
  --generate build/htm_feedback_trace --jobs 4 > build/local-scores.csv
python3 -B -m unittest discover -s tools/diagnostics
```
