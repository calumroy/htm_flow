# Configure a network for learning

Use the [YAML profiles](../configs) to define the network.
[The loader](../src/config_loader.cpp) resolves the dimensions and
[the layer configuration](../include/htm_flow/config.hpp) defines
the defaults. Set pooling explicitly on each layer.

## Size the receptive fields

Start with the input dimensions and the number of active features
visible in a typical patch. The upper layer receives one bit per
lower cell. Its input width is the lower column width multiplied by
the number of cells per column. Its input height is the lower column
height.

- Set `overlap.pot_width` and `overlap.pot_height` to cover the required
  input area. The value `full` follows the input extent on that axis.
- Set `inhibition.width` and `inhibition.height` to define which columns
  compete. Here `full` follows the column grid. Increasing this area
  without increasing `desired_local_activity` changes the sparsity.
- Full coverage increases the work and storage per column. A smaller
  field must still contain enough evidence to distinguish inputs.

## Establish spatial recognition

Check winner counts and overlap on repeated, similar and unrelated
inputs. `overlap.connected_perm` controls which proximal synapses
count. `min_overlap` and `min_potential_overlap` govern eligibility.
Inspect overlap before inhibition if the layer produces too few winners.
If unrelated inputs select the same columns, inspect receptive fields
and the distribution of learned proximal connections.

The `spatial_learning` block controls the ordinary permanence changes.
Measure whether the representation settles before judging sequence
learning. A changing representation can invalidate an otherwise
correct forecast.

## Size sequence memory

The following settings belong to `sequence_memory`.

| Setting | Engineering effect |
|---|---|
| `cells_per_column` | More cells let a feature represent more histories. Each extra cell also increases the next layer's input width. |
| `max_segments_per_cell` | Limits the different distal contexts a cell can store. Inspect replacement before increasing capacity. |
| `max_synapses_per_segment` | Bounds the evidence available to one segment. |
| `min_num_syn_threshold` | Matching for learning requires more than this many qualifying synapses. |
| `activation_threshold` | Prediction requires more than this many active connected synapses. Keep it below the attainable support. |
| `connect_permanence`, `new_syn_permanence` | Determine whether a new distal connection can contribute immediately. |
| `permanence_inc`, `permanence_dec` | Control reinforcement and loss of distal connections. |
| `use_learning_context` | Uses learning cells for context instead of all active cells. |
| `unique_sequence_targets` | Samples distinct source cells and enables the corresponding allocation and pooling rules. |

The diagnostics enable both context options. Check the selected profile
before comparing results. Lowering a threshold can revive a missed
prediction and also make an unrelated history match. Compare false
forecasts, new bursts and continued bursts together.

## Add temporal pooling

Train fresh, matched networks. Disable `temporal_pooling.enabled` on
layer 1. Compare layer 2 with pooling disabled and enabled. Disabling
pooling after training leaves learned connections in place.

| Key under `temporal_pooling` | Effect |
|---|---|
| `enabled` | Controls proximal and distal pooling updates. |
| `spatial_permanence_inc` | Base proximal increase for pooling. |
| `active_predict_proximal_scale` | Multiplier for a confirmed active column. |
| `prev_predict_proximal_scale` | Multiplier for learning a following input when the column loses. Zero disables this extension. |
| `sequence_permanence_inc`, `sequence_permanence_dec` | Adjust distal pooling connections. |

If persistence improves and new bursts rise, check which previously
predicted entries lost inhibition. If many unrelated inputs share a
pool, inspect which predictions supplied credit. The
[separate pool](TEMPORAL_POOLER.md) is a diagnostic and has no
production YAML setting.
