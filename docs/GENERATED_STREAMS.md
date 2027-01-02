# Validate sequence learning and temporal pooling

The [engineering summary](TEMPORAL_POOLER.md) reports the current
results. Generate per-run data from the repository root. Use a local
output directory outside the documentation tree. The audit requires
Python 3.10 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
python3 -m unittest discover -s tools/diagnostics
./build/htm_feedback_trace --check
python3 tools/diagnostics/segment_audit.py build/audit ./build/htm_feedback_trace --generate > build/segments.csv
```

Omit `--generate` to replay saved activity. The command writes segment
counts to standard output and pool scores to `build/audit/pool_scores.csv`.
Use [the stream definitions](../tools/diagnostics/boundary_suite.py)
to identify network sizes, seeds, overlap and presentation order.
The [scorer](../tools/diagnostics/segment_audit.py) checks timestamps,
segment bounds, connected synapse counts and agreement with the
forecast cell masks.

## Scope

The comparison uses 17 runs with 96–256 input bits, 96–256 columns
per layer, 6–16 winners, four cells per column and two to six patterns.
Patterns contain 7–16 inputs with varying amounts of shared history.
The streams are continuous. Each pattern appears 200 times before
scoring and 20 times during scoring. Learning continues.

The network runs the CPU Taskflow pipeline with spatial learning,
inhibition and sequence memory. Layer 1 has pooling off. Layer 2 has
ordinary pooling on. The additional pool sees the same activity in
every comparison. The experiment isolates its output. A separate
comparison with pooling disabled is needed to assess ordinary pooling.

Some runs share training data or network seeds. To isolate presentation
order, keep training exposure and evaluation order fixed. The scorer
checks that matched runs use the same evaluation inputs and that runs
sharing mixed training have identical training activity.

## Read the segment counts

- A forecast at one step is judged against the next step. The final
  unresolved forecast is excluded. A destination counts once even if
  multiple segments fire. Continued activity and bursts earn no credit.
- `mixed_cell`, `mixed_segment` and `same_mask` count false forecasts
  for which the scoring window also contains a correct entry with
  that evidence. A matching mask requires the same segment and the
  same connected synapse positions. Split starts and interior steps
  using the `start_` and `inside_` columns.
- Growth proposals retire the old segment identity after resolving
  its pending forecast. This prevents slot reuse from combining
  unrelated histories. It can also separate observations after
  partial growth that left the relevant connections intact.
- `single_same_mask` requires one firing segment for the destination
  on both occasions. `same_active` also requires the same preceding
  active cells without a burst. The input comparison uses generated
  token identity. These checks are retrospective and never reach
  the learner.

## Read the pool scores

Score switches between different patterns separately from repeated
presentations. `events` counts switches that retained at least one
cell. `held` counts retained cells. `readmitted` counts cells released
and immediately selected again. Three-step retention counts current
cells also present on the previous two steps inside a presentation.
Check empty outputs to detect lost coverage.

Freeze the final training reference for each pattern. Before the
continuations diverge, compare the current pool with the context
references and separately with the ending references. Each ending
contains cells present at least twice in its suffix. Use the unique
highest positive Dice similarity. Count ties, missing references and
abstentions as failures. Check the observed ending independently.

`joint` requires correct context recognition, ending forecast and
ending recognition. `mid_joint` repeats the test at the midpoint.
Short suffixes can give empty references. Compare `empty_ref` before
interpreting the score. Aggregate counts across runs before dividing.
Inspect individual runs for regressions.

## Limits and cost

These tests cover familiar binary inputs with full receptive fields.
They do not establish generalisation to text, noisy streams or new
patterns introduced after training. Compare both fixed winner counts
and fixed sparsity when scaling. Evaluate feedback separately since
it can change the next network state.

For N cells and K segments per cell, the segment trial adds N × K
balances. It updates only firing segments and growth markers. Recording
the evidence scans the segment slots and reads the packed synapse
masks of predictions. The offline scorer keeps observations for the
scoring window. The learner needs no growing history of inputs.

The original and per-cell controls reproduced the recorded outputs
across all runs. Replays on two network sizes produced identical
output with one and two Taskflow workers. Two-worker replay of all
three alternatives took 0.90–2.51 seconds in those checks. Peak
child process memory was 10,752 KiB. These measurements exclude
network training and do not establish a speed advantage.

## Other checks

- [Group comparison](../tools/diagnostics/group_suite.py) tests
  pooling off, ordinary pooling, separate outputs and competition.
- [Boundary comparison](../tools/diagnostics/boundary_suite.py) tests
  training order, feedback-free persistence and alternative checks on
  predictive evidence.
- [Distal comparison](../tools/diagnostics/distal_suite.py) tests the
  effect of higher-layer evidence on local predictions.
- The `htm_generated_stream` target injects winning columns directly.
  Use it to isolate sequence memory. Use `htm_full_stream` or the
  layer diagnostics to include the spatial calculations.
