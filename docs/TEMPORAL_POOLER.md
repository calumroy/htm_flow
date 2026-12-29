# Temporal pooling in HTM Flow

HTM Flow tries to represent a familiar sequence with some of the same
columns as the input changes. The aim is for the cells in those columns
to predict the next sequence before it starts.

If you know Numenta's Temporal Memory, this repository calls that part
**sequence memory**. The code calls the cells selected for learning
**learning cells**. Temporal pooling is an additional learning rule in
the same layer. It changes proximal and distal synapses. It does not
produce a second output or advance time by a whole sequence.

## What would count as a prediction?

Consider a stream of inputs `A B C D E F`. The letters stand for different
input SDRs. Suppose the following columns win after training:

```text
Input             A       B       C       D       E       F
Active columns   1,4     1,7     1,8     2,5     2,6     2,9
```

Column 1 represents something common to `A B C`. Column 2 does the same
for `D E F`. The other columns still distinguish individual inputs.
The layer receives no separator between C and D.

After C, a cell in column 2 might be predictive. If column 2 distinguishes
`D E F` from other possible sequences, that prediction tells us more than
which columns will win for D. It does not tell us the order of E and F.

There are three different questions:

1. **Recognition:** After seeing `D E F`, can we identify it from the
   columns that won more than once?
2. **Prediction:** Before D, do the layer's predictive cells identify
   those columns better than copying the current active columns?
3. **Which cells made the prediction?** Would the same distal segments
   still fire with only the cells that were active more than once in
   `A B C` and are still active at C? If only cells specific to C suffice,
   the test has not established that the pooled representation was needed.

The numbers above illustrate the idea. A real segment usually needs
several connected synapses to fire. A column that was active at A and B
but not C cannot supply current activity at C.

## What happens on one timestep

[`HTMLayer::step_once`](../src/htm_layer.cpp) processes one input at a time.
Let `t` be the current timestep.

1. The spatial pooler calculates overlap, selects active columns by
   inhibition and updates their proximal synapses.
2. [Sequence memory](../src/sequence_pooler/active_cells/active_cells.cpp)
   selects active and learning cells. A newly active column uses predictions
   made at `t-1`. If no cell predicted it, the column bursts. A column
   that stays active carries its state forward, including a burst.
3. [Prediction](../src/sequence_pooler/predict_cells/predict_cells.cpp)
   tests each distal segment against the current cells. The layer uses
   learning cells when `use_learning_context` is on, otherwise active cells.
   A segment fires if the number of active connected synapses **exceeds**
   `activation_threshold`. Its cell becomes predictive for `t+1`.
4. [Sequence learning](../src/sequence_pooler/sequence_learning/sequence_learning.cpp)
   updates distal synapses using the outcome of earlier predictions.
5. [Temporal pooling](../src/temporal_pooler/temporal_pooler.cpp), if
   enabled, updates distal and then proximal synapses. These updates
   affect later steps. They cannot change the winners or predictions
   already recorded at `t`.

In a [stack of layers](../src/htm_region.cpp), the next layer receives
the current active cells on every step. It does not receive a list of
columns accumulated over a sequence. The layer does not need pattern
lengths or markers between sequences.

### Which cells supply context?

A newly active column can have several correctly predicted cells.
They all become active and enter the learning state. A burst also
activates several cells, but the layer selects just one learning cell.

During a burst, sequence memory first looks for a matching segment.
If none matches, it prefers an unused cell. If all cells have been used,
it looks for a cell with a free segment and a segment whose live synapses
all point to previously active columns. It learns the new context on a
separate segment. Otherwise it prefers the cell with the fewest used
segments. This choice affects which cells can predict the next input.

## How one column can learn two inputs

Suppose a cell in column 1 was predictive after A. The column wins for B
and that cell becomes active without a burst. The pooler can now change
two kinds of synapse.

### Distal synapses: predict the column again

`update_distal()` builds one list of candidate cells for the step.
The code calls it `prev2`. It is **not** the state at `t-2`.
The pooler then looks for cells that were predictive at `t-1`, are
active at `t` and are not in a bursting column. For each such cell:

1. Skip every segment that sequence memory claimed during a burst, even
   if it has never fired. Of the remaining segments, choose the one with
   the most live synapses to the candidates. A match must exceed
   `min_num_syn_threshold`. A live synapse has positive permanence;
   it need not be connected yet.
2. On a match, increase permanence to the candidates and decrease it to
   other cells. Reuse empty synapses. Otherwise replace the eligible
   segment that fired least recently. With no eligible segment, skip
   the distal change. The column can still learn proximally.

### Which cells can activate a new segment?

A synapse on a distal segment of cell X points to another cell, called
its *target* in the code. Activity in the target helps predict X, not
the other way round. The pooler can also select X itself.

The pooler records each cell when it **enters** the learning state.
Staying in that state does not create another entry. To select targets
at `t`, it reads these entries from newest to oldest:

1. Include entries from the current step. Skip any cell that was active
   at `t-1`, even if it appears in an older entry. Skip duplicates.
2. Continue until there are at least `max_synapses_per_segment`
   candidates or the history runs out. Include all eligible cells from
   the last step considered.
3. Sample from that list to fill the segment. With
   `unique_sequence_targets` on, a cell can appear only once per segment.
   Without it, more than one synapse can point to the same cell.

If enough targets are active for B, the next B can make X predictive
for C. But the pooler may combine cells that never fire together.
The prediction stage counts only targets active **now**.

The [unit test](../test/unit/test_temporal_pooler.cpp)
`NewSegmentCanMixCellsFromDifferentSteps` demonstrates the difference.
In this separate example each column has one cell. Three successive
inputs have disjoint learning cells:

- A: cells 0 and 1.
- B: cells 2, 3 and 4. A sequence segment on cell 5 fires.
- C: cells 5 and 6. Cell 5 was predicted, so the pooler can give it
  a second segment.

The new segment has four connected synapses. It targets 5 and 6 from C,
skips B and takes 0 and 1 from A. With `activation_threshold: 2` the
segment needs three active targets. Neither A nor C supplies three.
Replaying A, B and C never activates this segment. Presenting 0, 1 and 6
together does. Increasing permanence cannot fix this example: all four
synapses are already connected.

### Proximal synapses: let the column win for C

Back in the column 1 example, `update_proximal()` uses the prediction
made **after B**, before seeing C.
It increases permanence only to active bits of C. There are two cases:

- **Predicted and won:** If a predicted cell is active without a burst,
  strengthen the input the column already won for.
- **Predicted but lost:** Strengthen the input even though the column
  lost inhibition. After enough repetitions the column may win for C as
  well as B. The increase is halved unless a correctly predicted cell in
  that column became newly active at B.

Each column gets at most one such increase per step, even if several
cells predicted it. A prediction made after C is for the following input.
It cannot justify learning C.

## How to test temporal pooling

The tests use two measures of column activity:

- **Retention** is the fraction of the previous step's active columns
  still active now. It measures consecutive steps.
- A **pool** in the replay tests is the set of columns
  active at least twice in a specified part of the stream. The two
  occurrences need not be consecutive. The test counts them after the
  inputs arrive. The layer does not store this set.

Neither measure proves that temporal pooling caused the overlap.
Similar inputs can activate the same columns with pooling off. A column
that keeps bursting can also score high on both measures.

The [moving-line tests](../test/integration/test_temporal_pooling_replay.cpp)
use a vertical line at positions 0–7. The test groups positions 0–3 and
4–7 separately. It checks that each group has a nonempty pool, replay
recovers at least 75% of it, and the two pools share at most 25% of the
smaller pool. It also checks retention and bursting. Those tests measure
recognition, not prediction of the next group.

With seed 123 the two groups shared no pooled columns after 40 cycles
in fixed order or 100 cycles in fixed or shuffled order. Replay recovered
all of the first group's pool. In the separate four-position test,
pooling raised retention from 0% to 33% without bursts between moves.

From the HTM Flow root, with the tests built:

```bash
./build/htm_flow_tests --gtest_filter='TemporalPoolingReplay.*:TemporalPooler.NewSegmentCanMixCellsFromDifferentSteps'
```

To test prediction, record the predictive cells **before** the next
sequence starts. For each correct column, check which segment fired.
Sequence memory can claim a segment once used by pooling. Check the
current claim with `HTMLayer::sequence_segments_time()` as well as
`query_distal().last_temporal_pooling_update`. A correct prediction
from a sequence segment is not evidence that a pooling segment fired.

## Further reading

- [Configure temporal pooling](TEMPORAL_POOLING_CONFIG.md): settings,
  defaults and an example using a moving line.
- [Diagnose bursting](TEMPORAL_POOLING_BURSTING.md): how to distinguish
  a missing prediction from a burst carried over from an earlier step.
- Implementation limit: `learn_entry_log_` retains every transition
  into the learning state for the lifetime of the layer. Memory use
  therefore grows with training time.
