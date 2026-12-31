# Diagnose bursting during temporal pooling

A burst is expected when a column becomes active in an unfamiliar
context. Frequent bursts on a *familiar* sequence need investigation.
In HTM Flow, a burst can persist for as long as a column stays active.
This matters because temporal pooling aims to keep columns active across
several inputs. A layer can appear to pool well while it fails to predict.

## Which prediction counts?

Suppose a layer processes `A B C`. Column 7 was inactive for A and
wins inhibition for B.

- If a cell in column 7 was predictive **after A**, with an active
  distal segment, that cell becomes active for B. Several cells may
  qualify. This is not a burst.
- If none qualified, all cells in column 7 become active for B.
  [Sequence memory](../src/sequence_pooler/active_cells/active_cells.cpp)
  selects one learning cell. This is a new burst.
- If column 7 burst for B and also wins for C, it keeps bursting. The
  layer carries all its active cells and the same learning cell into C.
  If it did not burst for B, it carries one active cell into C instead.
  In neither case does it check a fresh prediction. It must first lose
  inhibition for a step before the layer checks for a new burst.

The GUI shows predictive cells **after** the current input. At B they
predict C. They did not predict B. Do not infer a burst from the number
of active cells. Read `HTMLayer::burst_columns_time()` instead.

## Why a familiar sequence can start bursting

Proximal synapses determine which columns compete for the input.
Distal synapses determine which cells predict it. The two can change
independently. Two earlier failures illustrate the difference.

### A column learns the wrong input

Suppose column 7 loses for B and becomes predictive **after B**.
An earlier rule used that prediction to strengthen its proximal
synapses to B. The prediction was for C. On a later pass, column 7
could win for B even though nothing in A predicted it. It then burst.
The current rule requires a prediction made after A to learn B.

Even with the correct timing, a prediction made after A can teach a
column to win for B when the stream later contains `X B`. The proximal
synapses see B in both cases. The distal segment may recognise only A.

### A column loses the segment that predicted it

Sequence memory and temporal pooling use the same distal segment slots.
Sequence memory can select a slot during a burst and start learning
`A → B` before that segment has ever fired. Choosing a slot for pooling
by its last firing time alone made that slot look unused. Overwriting
it removed the prediction without changing which columns won for B.
This failure can appear after many repetitions, even when enabling
pooling caused no immediate increase in bursts.

There is a second way to lose a prediction. If a segment fires after
A but its cell is inactive for B, [sequence learning](../src/sequence_pooler/sequence_learning/sequence_learning.cpp)
weakens the synapses that fired. This applies to pooling segments too.
The column may be learning B through its proximal synapses while the
distal connection to A weakens. Check whether the segment still fires
when the column finally wins.

### The same winners can carry different context

Compare learning masks as well as column IDs. Trace back to the first
changed predecessor, especially if several columns burst together on
the next step. Compare like histories in a continuous stream. A different
earlier sequence can select a different cell for the same input.

For a missing forecast, count connected targets against both the saved
and current cue. A strong match only on the saved cue indicates drift.
If the sequence claim changed, check the targets before and after the
[replacement](TEMPORAL_POOLER.md#how-sequence-memory-competes-with-pooling).
A low burst rate can coexist with lost predictions of later winners.

## What the pooler does to prevent bursts

The [pooler](../src/temporal_pooler/temporal_pooler.cpp) cannot mark a
cell predictive or extend a prediction by changing its timestamp. Only
the [prediction stage](../src/sequence_pooler/predict_cells/predict_cells.cpp)
can do that.

- Activity in a bursting column does not count as a correct prediction.
- A column that lost inhibition can learn the input only if a cell in
  that column predicted it on the previous step. A burst or a continuing
  win on the previous step cannot earn the full increase.
- The pooler skips distal segments claimed by sequence memory, even
  before they first fire. It uses the same candidate cells to select
  and reinforce a segment. If no segment is available, it skips the
  distal update for that cell.

These checks reduce the risk of a burst. They cannot guarantee that a
prediction will still exist the next time an input occurs.

## Locate the failure

1. **Find the first burst.** For each step, divide the number of bursting
   winners by the number of winners. The [test helper](../test/test_utils/tp_metrics.hpp)
   reads two timestamps per column. A timestamp of `t` marks a burst.
   If the other is `t-1`, the burst continued. Trace it back to its start.
2. **Save the prediction before advancing.** For the first burst at B,
   check `predict_cells_time()` and `active_segments_time()` after A.
   Each segment stores only its last firing time. Reading it after B
   may hide a firing at A.
3. **Check the segment's targets.** Use `query_distal()` to inspect the
   connected synapses before prediction. Count targets active together
   at A, or learning together if `use_learning_context` is on. A
   [full segment can still miss the threshold](TEMPORAL_POOLER.md#which-cells-can-activate-a-new-segment).
4. **Check what changed.** Compare winners for B across repetitions.
   A new winner suggests a change in proximal input or inhibition.
   The same winner with different predictions suggests a change in
   context or distal connections.
5. **Run a control from the same initial state.** Keep the input order
   and seed fixed. Set `temporal_pooling.enabled` to `false` in a fresh
   layer. If the problem persists, inspect sequence memory and, in a
   stack, the actual cells supplied by the lower layer.
6. **Separate the two updates.** Setting `temporal_pooling.spatial_permanence_inc`
   to zero stops proximal pooling but leaves distal pooling on.
   Setting `sequence_permanence_inc` to zero is not the reverse control:
   it also stops recording correctly predicted wins. To isolate distal
   writes, keep the checks for correct predictions running and skip only
   segment changes in a test build.

## Run the checks

From the HTM Flow root, with tests built:

```bash
./build/htm_flow_tests --gtest_filter='TemporalPooler.*:TemporalPoolingReplay.*:TemporalPoolingIntegrationSuite5.*'
```

The [unit tests](../test/unit/test_temporal_pooler.cpp) check prediction
timing, bursts and protection of sequence segments. The
[replay tests](../test/integration/test_temporal_pooling_replay.cpp)
check whether two sequences stay distinct. The
[two-layer test](../test/integration/test_temporal_pooling_integration_suite5.cpp)
trains on a moving line for 3,000 steps. Over the next three cycles,
Layer 1 must retain at least 65% of the preceding step's winners,
exceed Layer 0 by at least 50 percentage points and average at most
10% bursting. These are test limits, not learning rules.

With seed 123 the two-layer test measured 21.7% retention in Layer 0
and 75.2% in Layer 1. Neither layer burst during measurement. This
shows that high retention need not come from continuing bursts.
The test uses one repeating sequence, so it cannot establish whether
the layer distinguishes different sequences or predicts the next one.
