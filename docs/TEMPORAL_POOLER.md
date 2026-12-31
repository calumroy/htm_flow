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

During a burst, [sequence memory](../src/sequence_pooler/active_cells/active_cells.cpp)
first looks for a matching segment. If none matches, it prefers an unused
cell. After every cell has a sequence claim, the allocator can reuse a
cell with room for another claim. Ordinarily every live target on one of
its sequence segments must point to a previously active column.

With `unique_sequence_targets`, a second route opens once at least one
cell in the column has no empty slots. Both sequence claims and live
pooling synapses occupy space. A previously fired sequence slot can
match **more than half the configured segment
width** in exact predecessor cells with positive permanence. For example,
six matches out of ten can guide the learning cell when a few earlier
winners changed. They cannot fire a segment with an activation threshold
of eight. The column still bursts. Both routes prefer more exact matches,
then fewer sequence claims. With neither route available the usual
least-used cell wins.

### How sequence memory competes with pooling

Both use the same slots. On the distinct-target path, sequence memory
prefers a genuinely empty slot within the chosen cell. A slot with live
synapses and no sequence claim may already predict a pool. If that slot
has fired, compare every slot in the cell by the later of its sequence
claim and last firing. Recycle the oldest, retaining the original choice
on ties. This lets a stale sequence claim give way to a new sequence
while a more recent pool survives. It also allows an older pool to be
replaced. A slot that never fired has no such protection. If every slot
is sequence-owned the existing sequence timestamp rule still applies.

A firing records activity, including false predictions. It does not
establish correctness or identify which version of a slot fired. These
heuristics reduce some conflicts but cannot guarantee retention. See the
[allocation tests](../test/unit/test_context_allocation.cpp).

## How one column can learn two inputs

Suppose a cell in column 1 was predictive after A. The column wins for B
and that cell becomes active without a burst. The pooler can now change
two kinds of synapse.

### Distal synapses: predict the column again

By default, `update_distal()` builds a shared list of candidates from
learning entries. The code calls this list `prev2`. It can mix steps.
With `use_repeat_context`, the layer can choose a different group for
each column as described below.
The pooler then looks for cells that were predictive at `t-1`, are
active at `t` and are not in a bursting column. For each such cell:

1. Skip every segment that sequence memory claimed during a burst, even
   if it has never fired. Of the remaining segments, choose the one with
   the most live synapses to the candidates. A match must exceed
   `min_num_syn_threshold`. A live synapse has positive permanence;
   it need not be connected yet.
2. On a match, increase permanence to the candidates and decrease it to
   other cells. Reuse empty synapses. Otherwise replace the eligible
   segment that fired least recently. Ties normally favour the first
   slot. With `learn_disjoint_inputs`, a column that also won at t−1
   takes the last eligible empty slot first. Empty here means no firing
   history and no positive synapses. This gives the earlier cue a chance
   to survive the next unrelated write, which starts at the other end.
   Matching segments still take priority. With no empty slot the original
   replacement rule applies. With no eligible segment, skip the distal
   change. The column can still learn proximally. See
   `ConsecutiveWinKeepsCueThroughUnrelatedWriteBeforeReplay`.
3. With `use_repeat_context`, skip an unmatched replacement if the chosen
   slot has fired and more than `min_num_syn_threshold` synapses have
   permanence strictly above `new_syn_permanence`. Matching updates still
   proceed. This preserves reinforced contexts but can block a new one
   even if a more recently active slot is weak. It does not suppress
   penalties from sequence memory.

### Learning across the first continuation

When `learn_disjoint_inputs` is enabled, the first continuation of a
correctly predicted win can also update a distal segment. This addresses
a case where the cell stayed active without a fresh prediction and
could never learn the transition from the earlier cue.

For an update at t, all these conditions must hold.

- The column was absent from the nonempty group at t−2. The same cell
  was predictive at t−2, then active and learning at both t−1 and t.
  Neither win was a burst.
- A different column that was absent at t−1 wins at t with a correct
  prediction and no burst. This gives independent evidence for the transition.
- The group at t−3 contains more than `min_num_syn_threshold` distinct
  target cells. The same matching, allocation and protection rules apply.

The extra update learns from t−3. It cannot set the prediction flag,
grant active-predict proximal credit or authorise a third consecutive
win. A fresh prediction can still qualify through the ordinary rule.
The earlier input can qualify for the separate maintenance rule below.
See `FirstContinuationLearnsOnlyFromConfirmedTransition` for a cue
replay and negative controls.

### Which cells can activate a new segment?

A synapse on a distal segment of cell X points to another cell, called
its *target* in the code. Activity in the target helps predict X, not
the other way round. The pooler can also select X itself.

With `temporal_pooling.use_repeat_context` enabled, the layer keeps the
learning cells from the current and five preceding steps. If more than
half the distinct learning columns at both t−3 and t−2 are shared, the
pooler treats them as one run for a returning column. This requires a
nonempty context at t−5. A continued win at t−1 takes priority.

| First matching condition for the current column | Candidate learning cells at t |
|---|---|
| Won at t−1 | t−3 |
| Won at either t−3 or t−2 and the groups share a majority | t−5 |
| Won at t−2 | t−4 |
| Won at t−3 in the interleaved case below | t−5 |
| Another winner continued from t−1 | t−2 |
| None of the above | Default entry history |

For example, if two successive steps have 12 learning columns each,
seven shared columns qualify. Six do not. The shared columns determine
which earlier step to use. All candidates for that return come from the
same step. The pooler never takes the union of their learning cells as
targets. The test `JoinOnlyWhenBothGroupsShareAMajority` verifies firing
on replay and checks the exact half-overlap case.

An **interleaved return** is a second way to reach the older context.
For the order X A B A C B, the final B has a winner from the first B.
The two A groups must share a column. Each adjacent pair from the
first A onward must be disjoint. C must also be disjoint from the
first B, and the last B must be disjoint from the second A. X must
be nonempty. These checks avoid extending every lookup to three steps.
A nearer repeat anywhere in the current group blocks this fallback.
See `InterleavedReturnNeedsAnEarlierRepeatAndNoNearerMatch`.

Sequence memory already learns the immediate transition. Looking two
steps before a previous win allows the pooler to use targets that were
active together earlier. The chosen group controls matching, growth and
reinforcement. The recent history is local to the layer and clears on
a gap in pooling updates. No labels, lookahead or changes to the firing
threshold are involved. See `RepeatContextUsesOneEarlierGroupPerSegment`
in the [unit tests](../test/unit/test_temporal_pooler.cpp).

For the default entry history, the pooler records each cell when it
**enters** the learning state.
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
The default update strengthens active bits of C in two cases.

- **Predicted and won:** If a predicted cell is active without a burst,
  strengthen the input the column already won for.
- **Predicted but lost:** Strengthen the input even though the column
  lost inhibition. After enough repetitions the column may win for C as
  well as B. The increase is halved unless a correctly predicted cell in
  that column became newly active at B.

Each column gets at most one such increase per step, even if several
cells predicted it. A prediction made after C is for the following input.
It cannot justify learning C.

### Learning a shared winner from disjoint groups

The opt-in `learn_disjoint_inputs` update uses the same correctly predicted,
non-bursting winners. It requires `use_repeat_context`. It stores one step
of potential input activity per layer, one byte per potential synapse.
All five groups from t−4 through t must be present. The learning columns
at t−2 must be disjoint from the other four groups.

Count distinct columns shared by t−1 and t−3 as returns, and distinct
columns shared by t−1 and t as carryovers. If there are no returns, any
number of carryovers is allowed. Otherwise allow only two overlaps in
total. A column in all three groups counts once in each comparison.
This experimental limit allows an isolated return to coexist with the
first adjacent repeat while restricting further growth of a pool.
See `SparseReturnAllowsLearningUntilMultipleWinnersCarryOver`.

For each distinct learning column at t−1, count its active input bits
from t−1 with permanence strictly above `overlap.connected_perm`, using
the current permanences before the proximal pooling update. Compare
the total against **all** potential active bits now on those same columns.
If the first total is larger, confirmed current winners may learn their
own previous input.

When that comparison fails, a second check allows the first shared
winner to form. It requires all of the following conditions.

- There are no returns and no carryovers.
- On the previous winners' fields, the previous input has more active
  bits than the current input. More than half of those previous bits
  are connected.
- Every distinct current learning column has a correct prediction.
  More than half of those columns have at least one active input bit
  and connect to every active bit in their own field.

This lets established winners learn a denser preceding input even if
that input still has some weak connections. Once a column repeats,
only the original comparison can extend the pool. Neither check admits
equal densities in full receptive fields. The majority requirements
are experimental. See `FirstSharedWinnerRequiresPredictedAndConnectedColumns`.

Eligible synapses earn one `spatial_permanence_inc` in addition to any
ordinary current-input credit, capped at one. A gap breaks eligibility.
Multiple cells in a column do not multiply the increase. No transient
bonus is added to inhibition. The new winners must compete on later
presentations. See `DisjointInputCreditRequiresPredictedWinAndStrongerPreviousInput`.

### Maintaining an earlier input during a confirmed continuation

When disjoint learning is enabled, the first continuation described
above can maintain the previous input's connections. The previous win
must have been a new predicted win in this column. The immediately
preceding proximal trace must be available. The learning columns at
t−2 must be disjoint from both t−1 and t.

Within this column's receptive field, the earlier pattern must have
more active bits than the current one, and more than half of those
earlier bits must still be connected. Add one `spatial_permanence_inc`
to each of those connected bits. A bit at or below the connection
threshold gets no maintenance increase. A fresh prediction and a
continuation in the same column cannot double this increase.

The continuation itself earns no current-input credit. The normal
spatial decrement remains in force on other wins. This can preserve a
distinguishing column before it disconnects. It cannot revive a lost
connection or distinguish patterns that already share all their
winning columns. See `ConfirmedContinuationMaintainsOnlyEstablishedInputs`.

### Preventing several columns from learning the same missing bit

A column that has earned maintenance credit keeps a flag during
continuous learning. This is one bit in the existing column support
value. A gap in distal or proximal updates clears it. A prediction or
continuation on its own lasts only one step.

Before applying ordinary backward credit, check whether a column
already repeats between the two steps. If so, count distinct current
learning columns that meet all four conditions.

- They have earned maintenance credit before this step.
- They were predicted correctly on this step.
- They were absent from the previous learning group.
- They connect to more than half, but fewer than all, of the previous
  pattern's active bits in their own receptive fields.

With at least two candidates, previously retained columns that already
connect to a majority of the previous pattern may strengthen existing
connections only. The limit applies to backward credit. Ordinary
current-input learning continues. An unmarked column can still form
a new connection. Decide this before updates run in parallel so that
one column's update cannot affect another's eligibility in the same step.

The history bit belongs to the column and carries no word or cell ID.
A long stream can leave many columns marked. The threshold of two
is experimental. Check transitions to new patterns after long runs
to see whether this restriction slows useful learning. See
`LimitGrowthOnlyWhenSeveralRetainedColumnsPartiallyMatch` for the
positive case and controls for one candidate, no repeat, no confirming
prediction and a gap.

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
