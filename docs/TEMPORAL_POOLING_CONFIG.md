# Configure temporal pooling

In HTM Flow, temporal pooling changes the synapses of an existing layer.
The aim is for some columns to stay active as the input changes within
a learned sequence. Different sequences should still be distinguishable.
Turning pooling off leaves spatial learning and sequence memory on.

This guide explains the `temporal_pooling` block in each layer's YAML.
For the learning rule and a worked example, see
[Temporal pooling in HTM Flow](TEMPORAL_POOLER.md).

## Example: a moving line

The [replay test](../test/integration/test_temporal_pooling_replay.cpp)
moves a vertical line across an 8 × 8 input. A single layer of 96
columns learns the sequence. These are the pooling settings used when
pooling is on, expressed as YAML:

```yaml
temporal_pooling:
  enabled: true
  spatial_permanence_inc: 0.12
  active_predict_proximal_scale: 0.25
  prev_predict_proximal_scale: 0.5
  sequence_permanence_inc: 0.21
  sequence_permanence_dec: 0.002
```

For a multilayer example, [top_layer_pooling.yaml](../configs/top_layer_pooling.yaml)
enables pooling only in the third layer. It omits both scale settings,
so the defaults below apply. To measure the effect of pooling, train
two fresh networks with the same seed and inputs. Change only `enabled`.
Switching pooling off in a trained layer does not undo earlier learning.

## What the settings change

Suppose a cell was predictive after B. The next input is C.
The pooler uses that prediction to decide whether to strengthen the
column's proximal synapses to active bits of C.

- `enabled` controls both proximal and distal pooling updates.
- `use_repeat_context` defaults to false. Set it at startup with
  `sequence_memory.unique_sequence_targets: true` to select cells that
  learned together before a repeated win. See the [target selection
  table](TEMPORAL_POOLER.md#which-cells-can-activate-a-new-segment).
  It also protects previously fired and reinforced pooling segments
  against unrelated replacements. The segment budget is unchanged.
- `learn_disjoint_inputs` defaults to false. Set it at startup together
  with `use_repeat_context` to allow correctly predicted winners to learn
  the previous input when recent groups meet the
  [overlap checks](TEMPORAL_POOLER.md#learning-a-shared-winner-from-disjoint-groups).
  A qualifying winner earns one base increment on those synapses,
  independent of the two scales below. This requires nonzero spatial
  and sequence increments. The same flag also permits a
  [distal update on the first continuation](TEMPORAL_POOLER.md#learning-across-the-first-continuation)
  when another predicted winner confirms the transition.
- `spatial_permanence_inc` is the base increase for proximal synapses.
  This is separate from `spatial_learning.permanence_inc`.
- `active_predict_proximal_scale` applies if the predicted cell is
  active for C and the column did not burst. In the example above,
  the increase is `0.12 × 0.25 = 0.03`. Several correctly predicted
  cells in one column still give one increase.
- `prev_predict_proximal_scale` applies if the column was predicted
  for C but lost inhibition. This lets it learn to win for C. The
  increase is `0.12 × 0.5 = 0.06` if a correctly predicted cell in
  the column became newly active for B without a burst. Otherwise
  it is half that, `0.03`. With a scale of zero this update stops.
  Columns can still repeat because their receptive fields overlap.
- `sequence_permanence_inc` strengthens distal synapses to the recent
  learning cells used to match a pooling segment. At zero the pooler
  skips distal learning and does not record correctly predicted wins
  for proximal reinforcement. Predicted columns that lose can still
  receive proximal updates.
- `sequence_permanence_dec` weakens live synapses on that segment
  whose targets were not in the selected set.

The rates and scales are non-negative. Permanence cannot exceed 1.
The [C++ defaults](../include/htm_flow/config.hpp) enable pooling with
a proximal increase of `0.01`, scales of `0.25` and `0.0` respectively,
and distal increases and decreases of `0.02` and `0.01`.

## Check sequence memory before changing rates

These settings are under `sequence_memory`. The same distal segments
serve sequence memory and temporal pooling.

- `cells_per_column` limits how many cells can represent different
  contexts for the same column. `max_segments_per_cell` limits how many
  segments each cell can use. Pooling cannot change a segment claimed
  by sequence memory.
- `max_synapses_per_segment` limits the number of synapses on a segment.
  `new_syn_permanence` sets their starting permanence. For prediction a
  synapse must have permanence **greater than** `connect_permanence`.
- `min_num_syn_threshold` controls reuse. A pooling segment must have
  more than this many matching synapses with positive permanence.
  `activation_threshold` controls firing. Only connected synapses to
  current context cells count. A value of 8 means at least 9, not 8.
- `use_learning_context` uses learning cells for prediction and segment
  matching. A burst still activates all cells, but only the selected
  learning cell supplies context from that column.
- `unique_sequence_targets` starts with empty segments and prevents a
  target cell from counting twice on one segment. If only six distinct
  cells are available, no permanence increase can make them meet a
  nine-cell requirement. The same option enables
  [context reuse and replacement based on recent activity](TEMPORAL_POOLER.md#which-cells-supply-context)
  during a burst. Neither rule lowers the prediction threshold.

Check how many targets are active **together**. A segment with four
connected synapses split between two disjoint pairs cannot fire from
either pair if `activation_threshold` is 2. See the
[target selection example](TEMPORAL_POOLER.md#which-cells-can-activate-a-new-segment).

## Tune against a control

1. Train with pooling off. Record predictions and bursts on familiar
   inputs. Fix any loss of context in lower layers first.
2. Enable pooling with the same input order and random seeds. Check
   that more columns stay active across successive inputs and that
   unrelated sequences still use different columns.
3. If no additional columns repeat, check whether cells predict columns
   that then lose inhibition. With no such predictions, increasing
   `prev_predict_proximal_scale` has nothing to act on. Check connected
   distal synapses and available segments first.
4. If predicted columns lose repeatedly, compare the proximal increase
   with the distance to `overlap.connected_perm` and normal spatial
   decay. If unrelated inputs recruit the same columns, reduce the
   increase. Recheck after longer training.
5. Measure predictions **before** the next sequence starts. Compare
   with copying the current columns and with pooling off. Check
   [bursting](TEMPORAL_POOLING_BURSTING.md) separately.
