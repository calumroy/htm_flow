# When should a column choose a different cell?

**Keep the current allocator.** Six local alternatives each made prediction
worse on at least one new input family. All six reduced both precision and
recall in the upper layer when two paths needed different continuations.
The rule that helped most on text also made the network worse at predicting
a common continuation.

2 January 2027. Engine `e48b4c0`, chat `51d27f8`. These were live experiments
in separate builds. The production learner and its settings have not changed.

## Example: two machines reach the same state

Imagine two machines send different startup signals. Both then send the
same three readings. What should the network remember?

- **Common ending:** both machines next send the same reading. Knowing
  which machine started the sequence adds nothing to that prediction.
- **Different endings:** one next signals heating, the other cooling.
  The earlier difference now matters. Predicting both is a false alarm
  on every visit.

The test used random binary patterns, not machine names or sensor labels.
The two runs used the same starts, shared readings and presentation order.
Only the endings changed. The network received no boundaries or resets.

One rule used an empty slot on another cell instead of replacing a segment
on a full cell with a partial match. With common endings, upper-layer false
forecasts fell from **301 to 102**. With different endings they rose from
**212 to 506**. Both results came from the same rule. Available space tells
the column where it can learn. It does not tell it what it needs to remember.

## Was there room on another cell?

The [cell route study](CELL_ROUTES.md) found 19 returns where a cell
distinguished two paths one step before their active cells became identical.
Several cells could distinguish the same pair, and repeated visits could
reuse the same allocation. The 147 observations traced back to **42 distinct
allocations** across three streams.

| Stream | Returns | Cell observations | Distinct allocations | Another cell had room | Replaced despite room elsewhere |
|---|---:|---:|---:|---:|---:|
| `l` | 6 | 94 | 31 | 26 | 8 |
| `small` | 2 | 9 | 7 | 2 | 2 |
| `wide` | 11 | 44 | 4 | 4 | 2 |

Of the 42, ten had no room anywhere. In 20 the allocator used an empty
slot and another cell also had room. In 12 it replaced a segment despite
room elsewhere. **No column had a completely unused cell.** Putting a new
segment on another cell could therefore make it share a different history.
These counts describe selected collisions, not their frequency in all learning.

The [audit](../tools/diagnostics/route_capacity.py) compares the B and
returning A visits in A/B/A. For each qualifying cell, ignore segments
that fired on both paths. Find the most recent allocation among the rest.
Count claims in that column immediately **before** allocation. Deduplicate
by stream, step and slot. Replaying the last growth instead gave the same
capacity totals here, but growth can also refresh an existing segment.
An instrumented rerun checked actual allocations and empty slots. Its
activity matched the original recordings byte for byte.

## What changed in each trial?

The [current allocator](../src/sequence_pooler/active_cells/active_cells.cpp)
first looks for a matching segment. Failing that, it normally chooses
the cell with the fewest claims. An unusually strong, unique partial
match can override that choice. A claim records a learning update, not
a successful prediction.

Each trial changed only allocation after a burst with no normal match and
at least one previous learning cell. The first four applied only when all
slots in the column had sequence claims. The first three compared each
cell's oldest claim as a replacement candidate.

1. **Similarity.** Prefer the cell whose remaining segments have the most
   live synapses to previous learning cells. This can group related inputs
   but also counts repeated evidence across segments.
2. **Separation.** Prefer the cell with the fewest remaining confirmed
   segments that share no sources with the incoming context. It protects
   some unrelated histories but cannot tell whether they have different futures.
3. **Oldest confirmation.** Replace the candidate whose last confirmed
   prediction was longest ago. Unconfirmed candidates go first. This can
   remove a new segment before it has a chance to work.
4. **Protect recent success.** Keep the chosen cell. Replace the slot
   with the oldest `max(last claim, last confirmation)`. This protects
   recent predictions but can displace a useful infrequent one.
5. **Early similarity.** When the chosen cell has an empty slot and the
   minimum nonzero claim count, compare cells tied at that count with
   empty slots. Prefer the highest total live overlap. This can change
   which histories share a cell before any replacement is necessary.
6. **Use spare space.** If a partial match would replace an occupied slot
   and the original fallback slot is empty, keep the fallback. This saves
   the segment but can break a useful association with a similar context.

Ties kept the original choice unless a strictly better candidate appeared.
A live synapse has positive permanence. A confirmation requires one firing
segment on the cell followed by a correct new entry. No credit for a burst,
continued win, multiple firing segments on that cell or a claim on the
prediction step. A new allocation clears the slot's confirmation.

## Results on new inputs

Each network received a continuous stream of 128-bit rows. Both layers had
96 columns, six winners, four cells per column and six slots per cell.
There was no feedback. Learning continued during scoring. The scorer alone
knew the input family and scoring windows.

For the machine example, six paths formed three pairs. Each path had four
distinct inputs, three shared inputs and four ending inputs. Train for 100
shuffled passes, then score the first ending input for 20 passes. These are
**next-column** forecasts, not classifications of whole endings.

| Seed | Ending | Current: hits / false / new | Protect recent success | Use spare space |
|---|---|---:|---:|---:|
| 47363 | Common | 649 / 61 / 660 | 405 / 257 / 660 | 632 / 14 / 647 |
| 89179 | Common | 398 / 240 / 480 | 383 / 253 / 480 | 551 / 88 / 558 |
| 47363 | Different | 720 / 47 / 720 | 669 / 160 / 720 | 670 / 191 / 720 |
| 89179 | Different | 579 / 165 / 608 | 547 / 109 / 580 | 525 / 315 / 619 |

The previous forecast earns a hit for a newly winning column. Predictions
outside all current winners count as false. A continued winner earns no
fresh credit. Precision is hits divided by hits plus false forecasts.
Recall is hits divided by new winners. The upper layer can change which
columns win, so the denominators need not match.

Upper-layer precision / recall (%), summed counts across both seeds:

| Rule | Common, pooling on | Different, pooling on | Different, pooling off |
|---|---:|---:|---:|
| Current | 77.7 / 91.8 | 86.0 / 97.8 | 69.1 / 91.9 |
| Similarity | 78.7 / 92.8 | 52.2 / 64.0 | 42.6 / 70.1 |
| Separation | 81.1 / 93.9 | 66.1 / 87.2 | 60.2 / 85.1 |
| Oldest confirmation | 55.4 / 64.6 | 34.4 / 40.4 | 35.6 / 41.2 |
| Protect recent success | 60.7 / 69.1 | 81.9 / 93.5 | 62.3 / 83.6 |
| Early similarity | 73.2 / 93.2 | 61.2 / 82.9 | 52.0 / 72.6 |
| Use spare space | 92.1 / 98.2 | 70.3 / 89.2 | 54.5 / 75.1 |

### Did the lower layer improve?

Sometimes. On different endings, protecting recent success improved
lower-layer precision / recall from 70.0 / 85.5 to 76.6 / 91.8. But the
upper layer got worse **even when only the lower allocator changed**.

| Where the rule ran | Upper precision / recall | Upper false forecasts |
|---|---:|---:|
| Neither layer | 86.0 / 97.8 | 212 |
| Lower only | 69.5 / 84.4 | 488 |
| Upper only | 75.0 / 88.9 | 395 |
| Both | 81.9 / 93.5 | 269 |

Changing only the lower layer also increased upper false forecasts to 603
for similarity and 568 for separation. This rules out blaming only the
upper allocator. It does not establish which change in lower-cell activity
caused the loss.

### Other signals

- **Noisy scalar:** a sliding window moved in both directions with one
  position of jitter. After learning two other paths, early similarity
  improved upper precision / recall from 27.5 / 32.6 to 30.3 / 38.9.
  Without jitter, precision fell from 31.2 to 30.8 while recall rose
  from 42.5 to 45.6.
- **Motion:** two channels traced a figure eight. Shift each channel by
  one position in opposite directions after training. On the first 24
  unseen inputs, early similarity gave 30 hits and 56 false forecasts
  per seed, against 46 and 26. Each seed had 96 new winners. The four
  full-column rules never triggered with pooling on. Identical scores
  there tell us nothing about their ability to generalise.
- **Binary events:** lengths varied from 7 to 12 and set bits from 8 to
  24. On returning to old paths after interference, protecting recent
  success improved upper precision / recall from 52.9 / 43.9 to 56.2 / 51.1.
  False forecasts rose from 428 to 470 on seed 47363 and fell from 530
  to 524 on 89179.
- **Independent random inputs:** oldest confirmation raised recall from
  2.4 to 7.1 but raised false forecasts from 2,453 to 7,473. Precision
  stayed near 6%. Making more guesses is not evidence of learning.

## Why the text result is misleading

At step 3288 in training order 31, cell 89 replaced slot 268. Its last
claim was at 2248, but it had correctly predicted an entry at 3258, only
30 steps earlier. Slot 269 had a newer claim at 2478 but no confirmation
since 2498. On that snapshot, protecting recent success would replace
269 instead. A live network can diverge before this step.

After 120 passes, protecting recent success raised correct early ending
forecasts from 19/40 to 23/40. All four extra hits came from order 31.
In order 5, correct next-input entries fell from 225/240 to 191/240.
Across orders, new and continuing bursts rose from 648 and 234 to 721
and 266 out of 4,800 winners. All six variants and the baseline failed
both strict text checks.

## Did the active cells predict the whole ending?

The [eight earlier streams](LOCAL_HISTORY.md) test longer shared paths,
different training orders and network size. Freeze context and ending
references after training. Before the paths diverge, compare the upper
active cells to each reference set separately. Then check the observed
ending. A joint success requires all three answers to be right. Ties,
empty references and abstentions stay in the 600 trials.

| Rule | Context | Active forecast | Predictive forecast | Ending recognised | Empty reference | Joint | Joint, pooling off |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 136 | 4 | 153 | 294 | 160 | 0 | 0 |
| Similarity | 160 | 1 | 209 | 381 | 100 | 0 | 0 |
| Separation | 143 | 20 | 227 | 377 | 140 | 0 | 0 |
| Oldest confirmation | 210 | 0 | 18 | 46 | 420 | 0 | 0 |
| Protect recent success | 134 | 20 | 191 | 273 | 200 | 0 | 0 |
| Early similarity | 158 | 20 | 157 | 344 | 140 | 5 | 0 |
| Use spare space | 297 | 0 | 160 | 362 | 140 | 0 | 0 |

Only early similarity got any joint successes. All five came from
`small` (128 columns, eight winners). None survived doubling the columns
with either eight or sixteen winners. Using spare space more than doubled
context recognition but made **zero** correct active-cell forecasts.
Knowing which path just occurred is different from predicting its ending.

## Decision and next test

The [constitution](HTM_FLOW_CONSTITUTION.md) requires useful history,
not just fewer errors in one layer. None of these rules tests whether a
particular distinction predicts a different future. They use local
overlap, capacity or previous success as substitutes. None warrants a
default change.

Next, hold the upper learner fixed and trace the first different lower
learning cell in the paired tests. Check whether the new cell stays
consistent when the same path returns, whether it changes the upper
winners, and which upper segment first loses or gains support. Compare
against common endings. Use this comparison only for diagnosis. Do not
give a lower cell the expected ending or a global error signal.

## Repeat the diagnostics

From the engine root, generate the [original traces](LOCAL_HISTORY.md#repeat-the-study).
Then run:

```sh
build/htm_feedback_trace --check
python3 -B tools/diagnostics/route_capacity.py build/local-runs
python3 -B tools/diagnostics/input_transfer.py build/htm_feedback_trace > build/transfer.csv
python3 -B -m unittest discover -s tools/diagnostics
```

The first audit uses last growth. For exact allocations, log `time_step`
and flat slot for every lower-layer `!match_found` selection before
`set_learn_cell` in `ActiveCellsCalculator`. Write one pair per line to
`<stream>.alloc` and pass the directory with `--allocations`. Check the
activity against the original before joining the logs.

The [transfer runner](../tools/diagnostics/input_transfer.py) sends only
binary rows to `htm_feedback_trace --input-trace bits columns winners seed pooling`.
It runs the supplied executable, not the six temporary variants. To repeat
a comparison, apply one rule above to an isolated build and run the same
command with that executable. No trial switch is part of the learner.

The unmodified learner reproduced every baseline score across 28 transfer
runs (seven families, two seeds, pooling on and off). The sequential
rerun took 111 seconds with a peak child process size of 25,404 KiB.
Other trials ran concurrently for part of that time. This checks the
baseline, not the relative speed of the alternatives.

For C cells per column, K slots per cell and W synapses per slot, the extra
scan costs at most O(CKW) per allocating column. Confirmation needs one
timestamp per slot, O(CK) per column. The scorer's history is separate.
These are rejection tests with two new seeds, not independent estimates
for every input type. A candidate that passes still needs fresh streams,
worker-order tests and measured runtime and memory comparisons.
