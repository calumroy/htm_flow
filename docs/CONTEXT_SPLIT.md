# Separating learning cells after prediction errors

This experiment starts from the engine pinned by chat, `0a611a4`.
It is off by default. Enable it with a separate build.

```sh
cmake -S . -B build-split -DHTM_FLOW_CONTEXT_SPLIT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-split --target htm_full_stream htm_flow_tests
./build-split/htm_flow_tests --gtest_filter="ContextSplitTest.*"
./build-split/htm_full_stream
```

For the chat comparison use the same option when building chat with this
engine as its submodule. Run the [two training orders and trace](https://github.com/calumroy/chat_htm/blob/58240961c116da5c2ade56099647b0a4178ba0e9/docs/CONTEXT_TRACE.md).
The chat tests include an assertion on ending accuracy. Keep it enabled.

## What the rule learns

When one sequence segment predicts a newly winning column, track the
cell it activated. On the next step look for an outgoing prediction
supported by that cell. Keep the first confirmed downstream column as
a reference. Compare later predictions of that same column with its
actual wins and losses.

For each source cell keep the most recent successful and failed sets of
active connected targets on its incoming segment. When the segment fires
again, compare the fraction of each set present in the current context.
Choose an unused cell for learning only if the failed set has greater
coverage and some support. Keep the original active so the sequence
learner does not punish a correct prediction of this column. The alternate
provides the context for predicting what follows. The previous transition
remains available when the original context returns.

The learner sees no words, labels, sequence boundaries or training order.
It needs both learning-cell context and distinct targets. No split occurs
on a tie, a burst, a continuing winner or competing firing segments.
The spare must have no sequence claims or live synapses. Normal learning
can later use the spare. This rule cannot guarantee permanent separation.

The Taskflow jobs choose cells independently by column. Before those jobs
start, a serial scan of segment timestamps gathers prediction outcomes.
Only fired segments need a scan of their targets. Storage per cell is
bounded by two segment widths plus bookkeeping. The reference can be
biased by column order. A single unrepresentative error can also displace
the last failed sample. Validate both limitations before wider use.

## Checks

Five focused tests passed with the option both on and off. The tests supply
the winning columns and distal connections to isolate the choice of cell.
One test uses the prediction calculator to verify the original continuation
after an intervening alternative. This verifies routing with known connections.
It does not establish that a full network will learn both connections.

The full runs used Taskflow, spatial learning, inhibition, sequence learning
and temporal pooling. No thresholds changed. The training and scoring stream
ran continuously. A collision counts a trial whose exact learning cell set
also occurred for a different ending at the same word in the same order.

| Upper layer after 120 passes | Pinned engine | Split enabled |
|---|---:|---:|
| Learning cell collisions at “finds”, order 5 | 10/20 | 0/20 |
| Learning cell collisions at “finds”, order 31 | 0/20 | 0/20 |
| Next winner hits / predictions, order 5 | 234/234 | 239/239 |
| Next winner hits / predictions, order 31 | 224/246 | 212/248 |
| Next winner hits / actual, combined | 458/480 | 451/480 |
| Empty ending pools | 35/40 | 35/40 |
| Correct early ending forecasts | 0/40 | 0/40 |

The changed training trajectory removed the measured collision. It also
created three observations with identical predicted cell sets after “and”
in order 31. Distinct states alone do not show that the network uses the
right history. Both chat regression tests still fail.

A stricter version required an active target seen only on a failure. This
left ten learning cell collisions in order 5. Comparing coverage allows
a missing success cue to affect the decision.

Keep the option off. Before adopting a split, test whether repeated errors
on the same downstream choices justify it and whether those errors fall
on later presentations. A spare cell is useful only when the resulting
predictions distinguish the continuations reliably.

## Generated inputs and cost

All counts matched the pinned engine across the nine [full streams](../tools/diagnostics/full_stream.cpp)
and six additional runs. The extra runs used seeds 16001 and 24001,
128 input bits, eight patterns and 20 training passes. The column and
winner counts were 128/8, 256/8 and 256/16. Together the suites covered
40,175 steps. These runs show no general prediction gain.

Three local 470-step quick runs per build gave median times of 0.92 seconds
for the pinned engine and 1.98 seconds with splitting. Peak resident memory
ranged from 3,496 to 3,736 KiB and 3,492 to 3,628 KiB respectively.
The timings varied substantially. Profile the extra scans before any
larger deployment.
