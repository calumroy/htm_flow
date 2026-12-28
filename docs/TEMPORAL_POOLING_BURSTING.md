# Temporal Pooling And Bursting

## Two ways to cause a burst

1. Proximal learning makes a column win for an input before any cell predicts
   it. The old rule used the wrong timestep. The current rule uses the
   prediction made at `t-1` for `t`.
2. Distal pooling changes or replaces a segment that sequence memory needs.
   The column can still win, but it loses the prediction. This failure appeared
   after extended training, even when enabling pooling caused no spike.

### What isolated the second failure?

We trained on three shuffled sentences for 20 passes, then continued to 60.
We changed only which temporal pooling (TP) updates could write after pass 20.
Normal spatial and sequence learning continued. We measured the mean fraction
of Layer 1 winners that burst over the next 75 words, including carried bursts.
Network seed: 123. Training order: 42. Scoring order: 43.

- Old rule: about 81% burst. Stopping proximal TP updates alone still gave 81%.
- Stopping distal TP writes instead reduced bursting to about 1%, but Layer 1
  ranked only 5/15 endings correctly two words ahead.
- Protecting sequence segments and reducing the credit for some missed wins
  kept both updates on. Bursting fell to 3.6%. The two-word score rose from
  0/15 to 13/15. Carrying the current winners forward scored 0/15.

This fixes the training collapse in this case. It does not solve all prediction
errors. After the animal, the model predicted the right pooled suffix only
1/15 times. After seeing the suffix, it recognised it 15/15 times. The
representations were distinguishable. The forecast was poor.

### Local checks

The current calculator applies local safeguards:

- TP proximal reinforcement only applies to columns that had active-predict
  cells in the current temporal-pooler distal update, or columns that had a
  predictive cell at `t-1` and did not win inhibition at `t`.
- Cells made active because their column is currently bursting cannot count as
  active-predict support for TP distal or proximal learning.
- `temporal_pooling.spatial_permanence_inc` now strengthens real proximal
  permanences for those supported columns instead of adding a temporary overlap
  bonus.
- TP proximal reinforcement is split into two scale knobs:
  `active_predict_proximal_scale` for columns that were predicted and won, and
  `prev_predict_proximal_scale` for columns that were predicted and lost.
- TP distal reinforcement now rewards synapses targeting the same `prev2`
  learning-cell context used to select a temporal-pooling segment.

## Implemented Fixes

Several local fixes are now in place.

1. **Persistence was removed.**

   Temporal pooling used to have an optional persistence mode. It kept a cell
   predictive for a few timesteps after its active-predict streak ended, and
   copied the cell's active segment timestamp forward so the active-cells
   stage treated the prediction as valid and did not burst the column. Those
   predictions had no support from current distal input,
   and the GUI showed predictive cells with no segment over threshold.

   The temporal pooler now reads `predict_cells_time` and `active_segs_time`
   but never writes them. Only `PredictCellsCalculator` sets predictive state.

2. **TP proximal learning is trust-gated.**

   `TemporalPoolerCalculator::update_proximal()` is now the runtime proximal
   TP update. It consumes active-predict support recorded by the preceding
   `update_distal()` call, plus predictive-cell timestamps, before changing
   proximal permanence.

   This keeps high `temporal_pooling.spatial_permanence_inc` values from being
   a generic spatial-learning shortcut. TP proximal learning only reinforces
   columns with local distal evidence: active-predict support, or a
   prediction at `t-1` for a column that lost inhibition at `t`.

   Active-predict support also requires that the column did not burst on the
   current timestep. A burst activates every cell, so treating that activity as
   a successful prediction would let a prediction created after one burst
   reinforce itself during a later burst.

Both fixes use local per-cell/per-column state already available in the layer.
No global burst-rate rule or layer-wide normalization was added.

3. **Active-predict support reinforces proximal permanence.**

   `TemporalPoolerCalculator` records which columns had active-predict cells
   during its distal update. After that same update, `HTMLayer::step_once()` asks
   the temporal pooler to run `update_proximal()` and reinforce active proximal
   inputs for those columns using `temporal_pooling.spatial_permanence_inc`.

   This means temporal pooling improves the real proximal support that future
   overlap calculations use. It is deliberately not a new synapse or long-lived
   trace; the bookkeeping is derived from the same active-predict condition that
   TP distal learning uses to reinforce or create segments.

   This path only fires for columns that already won. It cannot add a new
   input to a column, so on its own it produces no temporal pooling.

4. **TP distal matching and reinforcement use the same context.**

   `TemporalPoolerCalculator::update_distal()` selects a best-matching segment
   by counting synapses whose targets are in the `prev2` learning-cell context.
   It now reinforces synapses targeting that same `prev2` context.

   Previously, a segment could be selected because it matched `prev2`, but then
   reinforced according to cells active at the current timestep. That mismatch
   made it hard for TP-created distal synapses to become connected and later
   drive earlier/later predictive state.

5. **A column only learns a new input if it was predicted for that input.**

   `prev_predict_proximal_scale` controls the one proximal update that can
   add an input to a column. It fires when:

   - a cell in the column was predictive at `t-1`, and
   - the column did not win at `t`.

   The column's proximal synapses to the input at `t` are strengthened.

   When a column becomes active, `ActiveCellsCalculator` looks for the same
   `t-1` prediction. If a cell in the column was predictive at `t-1` (and so
   had an active segment at `t-1`), the predicted cells activate. Otherwise
   every cell activates: the column bursts.

   A proximal update that uses any other evidence, such as prediction at `t`
   (which forecasts `t+1`), teaches the column an input it was never predicted
   for. When the column later wins that input, no cell was predictive at
   `t-1`, and the column bursts. That is the `no_prev_prediction` burst.

6. **Protect sequence segments.**

   Sequence memory marks each slot it selects during a burst. TP skips those
   slots for both reinforcement and replacement, even if they have never
   fired. If none remain, TP skips that cell's distal write. This preserves
   sequence learning without adding slots. It also limits pooling when a
   cell has no spare slots.

7. **Give a new predicted win more weight.**

   A predicted column that loses at `t` gets the full proximal increase if a
   correctly predicted cell became newly active in it at `t-1`. Otherwise it
   gets half. A burst or a carried win cannot earn the full increase.
   Requiring a past success on the same segment before allowing any learning
   left both pools empty in the fixed-order replay.

## Why Bursting Happens

For newly active columns, the burst/no-burst decision is made in:

- `htm_flow/src/sequence_pooler/active_cells/active_cells.cpp`

The key rule is:

- if no cell in the column was predictive at `t-1` and had an active segment at
  `t-1`, the column bursts

Prediction is calculated after active cells. A cell displayed as predictive at
time `t` is forecasting `t+1`; it did not predict or prevent a burst at `t`.
After a burst, all cells are active and can therefore make segments predictive.
The temporal pooler excludes that burst-created activity from active-predict
learning while the column is still bursting.

A column that was active at `t-1` and wins again at `t` is not checked for a
prediction. Its cells keep the state they had at `t-1`. If it was bursting at
`t-1`, it is bursting at `t`. A column that temporal pooling makes win every
position of a sequence therefore bursts once and then bursts for as long as it
keeps winning. Such a column looks perfectly pooled at the column level. So
measure pooling on winning columns and, separately, the fraction of winning
columns that are bursting, read from `ActiveCellsCalculator`'s
`burst_cols_time`. That record is stamped for new and continuing bursts. Do not
infer bursting from all cells in a column being active; several correctly
predicted cells give the same picture.

Important supporting code paths:

- `htm_flow/src/htm_layer.cpp`
  - step order is: overlap -> inhibition -> spatial learning -> active cells ->
    predict cells -> sequence learning -> temporal pooler
  - TP runs after normal sequence memory work and writes back into shared state
  - TP distal records active-predict support, then TP proximal reinforces active
    proximal inputs for those supported columns so the effect appears in later
    overlap calculations
- `htm_flow/src/temporal_pooler/temporal_pooler.cpp`
  - `update_proximal()` changes `col_syn_perm_`
  - TP proximal reinforcement requires active-predict support from the current
    TP distal update, or a prediction at `t-1` for a column that did not win
    inhibition at `t`
  - current bursting columns do not produce active-predict support
  - `active_predict_proximal_scale` and `prev_predict_proximal_scale` control
    how much each path contributes
  - `update_distal()` changes `distal_synapses_`
  - reused TP distal segments are matched and reinforced against `prev2`
    learning-cell context
- `htm_flow/src/sequence_pooler/predict_cells/predict_cells.cpp`
  - `predict_cells_time_` and `active_segs_time_` are produced only here,
    from connected distal support
  - connected active synapses are saved as packed bits for one timestep
- `htm_flow/src/sequence_pooler/sequence_learning/sequence_learning.cpp`
  - each segment that predicted an inactive cell loses permanence on the
    synapses that caused that prediction
  - another active segment can keep the cell predictive, but it cannot hide the
    failed segment
  - the current best segment is queued for positive learning on the next
    timestep

## Important Investigation Notes

- Temporal pooling is not a separate clean layer of logic. It shares learning
  tensors with the normal layer algorithm.
- The burst spike observed when turning TP on later was useful as a diagnosis,
  but the real goal is a static config that works from the start.
- At the moment, the safest configuration is to keep TP proximal learning weak
  and active-predict-gated, using `temporal_pooling.spatial_permanence_inc` as
  the main "more TP / less TP" proximal knob.
- The current proximal reinforcement model is intentionally local:
  - active-predict winners reinforce the input that made them win
  - columns predicted at `t-1` that lost inhibition at `t` learn the input at
    `t`
- Because TP proximal is now trust-gated, stronger TP settings can be explored
  with less risk of immediately reintroducing Layer 1 burst spikes.
- `no_prev_prediction` means a winning column had no prediction. It does not
  tell us why. Check for a change of context, loss of distal support or a
  change of winners before adjusting learning rates.
- The `prev_predict` path needs candidate columns: columns predicted at `t-1`
  that lose at `t`. In a well-learned sequence, sequence memory alone produces
  almost none, because its predictions are correct. The candidates come from
  TP distal segments, which predict a column for the position after the one it
  just won. If `temporal_pooling.sequence_permanence_inc` is `0.0`, no TP
  segments are built and the `prev_predict` path has nothing to act on.
- A layer with temporal pooling off can still show some column persistence.
  When a column's receptive field spans several sequence positions, spatial
  learning raises its permanence to every input it wins for, and it can win
  two adjacent positions. That is spatial-pooler behavior, not a
  temporal-pooling leak, and it does not cause bursting.

## Current Config Direction

The delayed-runtime reference config is:

- `configs/word_rows_2layer_delayed_temporal_pooling_text.yaml`
- `configs/overrides/word_rows_2layer_enable_temporal_pooling.yaml`

Layer 1 temporal pooling is enabled at timestep 1000 with:

- `spatial_permanence_inc: 0.12`
- `active_predict_proximal_scale: 0.25`
- `prev_predict_proximal_scale: 0.5`
- moderate TP distal learning

The delayed profile uses four cells per column and `activation_threshold: 4`.
On two alternating sentences, Layer 1 retained 5.8% of winners before the
switch and 55% over words 1901–2000. Bursting averaged 1.25% over the first
100 words after the switch and 2.58% over the last 100. These measurements
include transitions between sentences. The input has no boundary markers.

Generic `HTMLayerConfig` defaults now also bias toward safer TP startup
(`temp_sequence_permanence_inc > temp_spatial_permanence_inc`).

This is meant to avoid temporary selection effects that make columns win without
improving their real proximal support. TP proximal learning now changes the same
permanences that future overlap calculations inspect, but only for columns that
had active-predict support or were predicted at `t-1`. Runtime logs
now report only the number of reinforced active proximal inputs. If that count
is non-zero but active columns do not broaden over time,
`temporal_pooling.spatial_permanence_inc` may be too small relative to
`connected_perm` and normal proximal decay. If a small set of columns dominates
every timestep, the value may be too large or the temporal support gates may be
too permissive.

## How To Test

The main regression coverage is in:

- `tests/integration/test_text_htm.cpp`

Relevant tests:

- `TextHTMIntegration.DelayedProfilePoolsWithoutSustainedBursting`
  - uses the shipped override and checks retention as well as bursting
- `TextHTMIntegration.ExtendedPoolingKeepsTwoStepPredictions`
  - checks the 60-pass result against carrying the current winners forward
- `TextHTMIntegration.RuntimeEnableTemporalPoolingDoesNotSpikeLayer1Bursting`
  - keeps the original diagnostic scenario where TP is applied at runtime
- `TextHTMIntegration.AlwaysOnTemporalPoolingDoesNotRaiseLayer1BurstingVsNoTP`
  - compares always-on TP against a TP-off control
- `TextHTMIntegration.StrongTemporalPoolingDoesNotRaiseLayer1BurstingVsNoTP`
  - verifies that a much stronger Layer 1 TP setup does not automatically bring
    back the old burst failure mode

Calculator-level coverage lives in:

- `htm_flow/test/unit/test_temporal_pooler.cpp`
  - checks active-predict-gated TP proximal updates
  - checks that a column predicted at `t-1` with an active segment that lost
    inhibition at `t` learns the input at `t`
  - checks that a prediction made at `t` does not authorize learning the input
    at `t`
  - checks that a prediction at `t-1` still counts when its segment fired
    again at `t` and overwrote the `t-1` stamp

Two-layer column pooling with a separate bursting-fraction assertion:

- `htm_flow/test/integration/test_temporal_pooling_integration_suite5.cpp`

Run them with:

```bash
cmake --build build --target chat_htm_tests
./build/chat_htm_tests --gtest_filter='*DelayedProfilePools*:*ExtendedPooling*'
./build/chat_htm_tests --gtest_filter=TextHTMIntegration.RuntimeEnableTemporalPoolingDoesNotSpikeLayer1Bursting:TextHTMIntegration.AlwaysOnTemporalPoolingDoesNotRaiseLayer1BurstingVsNoTP
```

For stronger TP tuning experiments, also run:

```bash
./build/chat_htm_tests --gtest_filter=TextHTMIntegration.StrongTemporalPoolingDoesNotRaiseLayer1BurstingVsNoTP
```

## What To Look At During Debugging

When investigating this issue again, check:

- whether Layer 1 active columns are increasing without a matching increase in
  predictive coverage
- whether bursting rises because TP proximal learning is bypassing the intended
  local temporal-support gate
- whether distal learning rates and thresholds make it too hard for TP-created
  synapses to become useful before new columns start winning
- whether TP distal segment creation/reuse is actually producing connected
  synapses that meet `activation_threshold` in `PredictCellsCalculator`
- whether TP proximal reinforcement is firing outside the old saturated winner
  set; add temporary instrumentation around `update_proximal()` if the aggregate
  `reinforced_inputs` log is not enough
- whether `temporal_pooling.spatial_permanence_inc` is too small to overcome
  normal proximal decay or so large that active-predict-supported columns become
  overly sticky
- the bursting fraction of winning columns alongside the pooling number; high
  pooling with high bursting is not evidence of temporal pooling

## Open problems

1. **The column score gets worse closer to the ending.** After 60 passes
   it drops from 13/15 after “likes” to 9/15 after “warm”. Four wrong
   choices and two ties account for the six misses. In a separate check,
   matching predicted cells against each ending's learning cells instead
   scored 7/15 and 11/15. Cell identity helped at “warm” but hurt at
   “likes”. Changing the decoder alone would trade one error for another.
2. **Four short sentences still fail.** After 20 passes Layer 0 tied on
   all 20 endings. Layer 1 scored 6/20 with 25.8% bursting. Layer 0 has
   pooling off, so changing Layer 1 cannot fix the first failure.
3. **Protected slots can run out.** Count how often a cell has no slot
   available for pooling before increasing the network size. A slot claimed
   by sequence memory stays reserved even if it stops firing.
4. **A continuing burst lasts until the column loses inhibition.** A new
   prediction during a burst can come from the burst itself. Do not clear
   the burst flag just to improve the score.
