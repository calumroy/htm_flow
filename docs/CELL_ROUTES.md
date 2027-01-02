# What a cell remembers about its incoming segments

**A cell can distinguish two ways it became active. The next cell need
not see that distinction.** At the default learning rate, 86 returns to
a familiar sequence had the same active cells as the competing sequence
just before the inputs diverged. In 65 of those returns, at least one
cell had distinguished the histories earlier. In none of the 65 was a
cell carrying the most recent distinction still active at the decision.

This is a [local replay](../tools/diagnostics/cell_routes.py) of the
[learning rate study](LOCAL_HISTORY.md), 2 January 2027. It changes
neither the recorded activity nor the production learner.

## Example: “camp” and “home”

The lower layer in the chat trace received `camp → and → finds → meat`
and `home → and → finds → milk`. In order 31, pass 123:

1. After “camp” at step 4907, segment 268 predicted cell 89 for “and”.
   After “home” at 4917, segments 267 and 269 predicted that same cell.
   Cell 89 can tell the two cases apart from its own firing segments.
2. On “and”, cells 89, 335 and 443 were active in both cases. All three
   had different incoming segments on the two paths.
3. Cell 118, which represents part of “finds”, received all three cells
   through **the same segment, 354**, on both paths. Its synapses did not
   receive the identity of segment 268, 267 or 269. The other four cells
   for “finds” also received the same three sources on the same segments.

Both paths correctly predicted “and”. Local confirmation tells cell 89
that each route worked. It does not tell it that “meat” or “milk” will
be required later. This example comes from the text trace, not the
generated stream counts below.

## Local rule

A route is the set of incoming segments that fired together on one cell.
The second variant also records which connected synapses fired on each
segment. A cell keeps at most one record per available segment slot
(six records here). It evicts the least recently resolved record when
full. Replacing or refreshing a slot clears all routes that used it.

- A correct new entry confirms the route once, even if several segments
  fired. An absent predicted cell counts as a failure. A burst or a
  continued win provides no new confirmation.
- A signed counter records up to four consecutive hits or failures of
  that route. An opposite outcome starts a new count. A route is familiar
  after two hits **before** its current use.
- A separate trial keeps the route while that same cell remains active.
  It drops the route on inactivity, bursting or slot replacement. It
  cannot pass the record to another cell.

The cell uses only its own incoming segments, their growth, its own
activation and its column's burst and continuation state. It receives
no other cell's route, labels, positions, sequence boundaries or resets.
The scorer alone compares different presentations. It does not update
the cell. No forecast is credited after seeing the outcome.

## Did the distinction survive interference?

At each shared input, the scorer examines consecutive presentations
within a pair. A/B/A means the original path returned after its rival.
Other pairs can intervene. A restoration requires the **same cell** to
use a familiar route on both visits to A, with the same slot versions,
and a different familiar route on B. One qualifying cell suffices.
There is no requirement that the rest of the layer match.

At the default rate, the last shared input had 157 A/B/A comparisons.
Fourteen restored a segment distinction. In all 14 the active cells
already differed between B and the returning A. The harder subset is
the 86 comparisons where the complete active sets matched.

| Stream | Seed | Matching active sets | Earlier distinction | One step before the last shared input |
|---|---:|---:|---:|---:|
| b | 17431 | 0 | 0 | 0 |
| n | 17431 | 0 | 0 | 0 |
| k | 23149 | 8 | 6 | 0 |
| l | 23149 | 10 | 8 | 6 |
| p | 59359 | 27 | 26 | 0 |
| small | 85513 | 10 | 3 | 2 |
| wide | 85513 | 20 | 15 | 11 |
| dense | 85513 | 11 | 7 | 0 |

Of the 86, 19 had a recoverable distinction just one step earlier.
Another 46 had one further back. For the remaining 21 this test found
none. It cannot establish that those inputs were unpredictable.

**Control:** A/A/A compares three visits to the same path. On 98 returns
with matching active sets, 16 also had an earlier change and return of
route. Some variation therefore occurs without a change of ending.
Neither the 65 cases nor this control establish that a split would help.
Counts overlap across visits and are not independent trials.

| Rate | Matching active sets at the last shared input | Restored using segments | Restored including synapse masks |
|---|---:|---:|---:|
| Default | 86 | 0 | 0 |
| Half | 93 | 0 | 0 |
| Quarter | 77 | 1 | 7 |

Keeping the record during continued activity did not change these counts.
Six of the seven quarter-rate mask cases came from `small`, one from
`wide`. The A/A/A control also produced one mask restoration in 99 cases
at that rate. The number of matching active sets changes with the rate.

## Would a cell know when to reject its own prediction?

Before the next input, mark a forecast if the current route repeatedly
failed and another route on the same cell repeatedly succeeded. Test
two and four consecutive outcomes per side. These are local evidence
budgets, not independent validation sets. This check uses **all** branch
forecasts, not just the 86 comparisons above.

| Default rate, 4,549 false and 5,317 correct forecasts | False flagged | Correct flagged |
|---|---:|---:|
| Segment identities, two outcomes | 622 | 610 |
| Segment identities, four outcomes | 123 | 98 |
| Include firing masks, two outcomes | 767 | 677 |
| Include firing masks, four outcomes | 162 | 90 |

Four outcomes reduced false alarms but missed most errors. At quarter
rate the four-outcome mask check flagged 320 false and 132 correct
forecasts. These are potential losses, not a live network improvement.

## Decision

Keep the records diagnostic. They meet the local evidence constraint
but do not show that reassignment would improve future predictions.
Forcing cells to stay active could displace other winners. Giving
downstream synapses a segment identifier would change what a cell sends.
Neither change follows from these results.

The next local experiment should start **one transition earlier**, where
different segments still fire. In the 19 immediate cases, check whether
the original column had an alternative learning cell when it assigned
the second route. Compare the cost of using it with the cost of replacing
its previous association. Test common endings as well as different ones.
Do not use the scorer's knowledge of which cases failed to drive allocation.

With K slots and W synapses per slot, storing K combinations costs at
most O(K²) bits per cell for segment membership or O(K²W) bits with
firing masks, plus counters and recency. Comparing K full records costs
O(K²W) bit checks per cell. The scorer's presentation history and growth
versions are outside the rule. No parallel update or output change was
introduced. The [constitution](HTM_FLOW_CONSTITUTION.md) still requires
live retention, transfer, burst and worker-order tests before adoption.

## Reproduce

Generate the [matched traces](LOCAL_HISTORY.md#repeat-the-study) first.
Run from the engine root:

```sh
python3 -B tools/diagnostics/cell_routes.py build/local-runs --jobs 4 > build/routes.csv
python3 -B -m unittest discover -s tools/diagnostics
```

The replay uses 24 lower-layer recordings: eight streams at three rates.
The paired upper-pooling runs have identical lower-layer traces and no
feedback. Each recording yields a segment row and a mask row. Do not
sum their native totals. `last_same_earlier` counts earlier restorations
for matching active sets. `last_same_still_active` checks the cells from
the most recent restoration. `verified` denotes the four-outcome check.
