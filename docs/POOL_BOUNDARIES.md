# Why layer 2 keeps cells when the input changes

**Keep the separate pool experimental.** Two different effects can
make cells persist across a change of sequence. The training order can
teach the network a real transition between two patterns. The network
can also predict an uncertain transition correctly on one occasion and
give that success too much weight.

The [earlier experiment](SUCCESSOR_GROUPS.md) showed how keeping old
columns could displace useful predictions. Here the ordinary network
kept all its winners. Only the separate layer 2 output changed. Layer 1
had temporal pooling off. Layer 2 had ordinary temporal pooling on.
There was no feedback.

## What the cells saw

On stream B, at pass 202, pattern 0 gave way to pattern 1. All six new
layer 1 cells had been predicted. Layer 2 confirmed five cells and made
three incorrect predictions. Four cells stayed in the separate pool.
During training, exactly the same set of active layer 1 cells had been
followed by the first input of pattern 1 on **80 of 81** occasions.
All 11 switches with retained cells on B were in this direction.
A learner that sees only the stream has good reason to associate them.

On stream M, at pass 205, pattern 2 gave way to pattern 3 twice.
The preceding active cells had been followed by four different inputs
28, 35, 33 and 34 times. On the first switch layer 1 made six errors
and the pool released its cells. On the second switch both layers
confirmed six cells without error. Two pool cells stayed. A correct
prediction on that step tells us little about how reliable the
transition is.

These counts use the exact previous active mask, including bursts.
Other network state may also carry information. The counts describe
what followed that mask. They do not establish an upper bound on what
a better predictor could learn.

## Changing only the training order

With two patterns, shuffling once per pass forces a change halfway
through each pass. The expected switch rate is about 75%. Shuffling
the whole training window reduces it to about 50%. Each pattern
appears 200 times either way. We kept the subsequent 40 presentations
identical within each pair. Learning continued throughout.

| Seed | Training | Switches with retained cells | Three-step retention | Correct context |
|---|---|---:|---:|---:|
| 17431 | Per pass, B | 11/30 | 45.25% | 22/40 |
| 17431 | Mixed, N | 1/30 | 30.14% | 11/40 |
| 47057 | Per pass, H | 18/29 | 37.24% | 15/40 |
| 47057 | Mixed, O | 0/30 | 50.18% | 13/40 |

The final training pattern can differ, so the switch into evaluation
can differ too. Mixing both windows gave 0/18 and 0/28 on G and I.
The change in order is a control for the experiment. It cannot serve
as a learning rule. Real inputs arrive in their own order.

## What we tested

The [replay program](../tools/diagnostics/pool_replay.hpp) receives
active cells, predictions and burst flags in time order. It has no
access to pattern identity, position, input token or training window.
Every variant uses the same bounded successor groups. A match is scored
before learning. Fresh upper cells can fill vacancies after a rejection.

| Variant | Change from the original |
|---|---|
| original | Compare confirmed new lower cells with each anchor's learned groups. Deduct false cell predictions. |
| misses | Also deduct newly winning lower columns that burst. |
| agreement | Require the upper layer to pass the same evidence check before retaining or training a group. |
| credit | Apply the upper check only to learning. An established group may still match. |
| history | For each preceding sensory column, track confirmed entries minus false cells and new bursts in its input patch. Require the mean of the prior balances to exceed the activation threshold. |
| cell | For each predicted lower cell, track success on new entries and failure to activate. Only cells with a positive prior balance can support a group. |
| contextual | Keep that balance separately for each preceding non-bursting source cell and predicted destination. Require a positive sum over the sources present. |

The last three trials use the existing temporal learning increment
as the weight of the latest observation in a running average. Cell
scores move towards +1 for confirmed entries and −1 for false forecasts.
A burst or continued win earns no credit. In the contextual trial the
sources are candidates. The mask does not identify the distal segment
that made the prediction. This distinction matters when several
contexts activate the same destination.

## Results by stream

Each group of three numbers gives the original, cell and contextual
results in that order. Events count switches. Joint counts complete
successful trials at the split. Bursts refer to ordinary layer 2.

| Stream | Events | Three-step retention (%) | Joint | Switches | Trials | Bursts (%) |
|---|---|---|---|---:|---:|---:|
| A | 9 / 2 / 2 | 46.52 / 49.79 / 48.35 | 28 / 24 / 28 | 75 | 80 | 7.28 |
| B | 11 / 11 / 11 | 45.25 / 46.42 / 47.55 | 0 / 0 / 0 | 30 | 40 | 15.15 |
| C | 9 / 0 / 0 | 35.21 / 35.97 / 35.81 | 7 / 0 / 6 | 74 | 80 | 12.28 |
| D | 9 / 2 / 0 | 36.82 / 38.85 / 38.66 | 0 / 0 / 0 | 76 | 80 | 13.95 |
| E | 9 / 6 / 0 | 36.32 / 35.22 / 36.82 | 29 / 28 / 29 | 72 | 80 | 11.79 |
| F | 4 / 1 / 0 | 62.71 / 65.75 / 66.86 | 7 / 7 / 7 | 74 | 80 | 3.7 |
| G | 0 / 0 / 0 | 32.24 / 31.35 / 32.01 | 0 / 0 / 1 | 18 | 40 | 9.85 |
| H | 18 / 11 / 19 | 37.24 / 38.84 / 34.36 | 3 / 0 / 4 | 29 | 40 | 5.34 |
| I | 0 / 0 / 0 | 50.73 / 47.45 / 44.45 | 0 / 0 / 0 | 28 | 40 | 0.87 |
| J | 0 / 0 / 0 | 35.25 / 34.75 / 34.46 | 0 / 0 / 0 | 63 | 80 | 17.05 |
| K | 4 / 2 / 0 | 40.41 / 40.4 / 40.45 | 0 / 0 / 0 | 60 | 80 | 18.04 |
| L | 5 / 0 / 0 | 44.71 / 44.47 / 45.03 | 6 / 5 / 5 | 60 | 80 | 11.15 |
| M | 9 / 0 / 0 | 31.47 / 32.98 / 32.91 | 0 / 0 / 0 | 65 | 80 | 8.67 |
| N | 1 / 1 / 1 | 30.14 / 29.83 / 29.81 | 0 / 0 / 0 | 30 | 40 | 14.92 |
| O | 0 / 0 / 0 | 50.18 / 47.18 / 43.39 | 0 / 0 / 0 | 30 | 40 | 0.95 |
| P | 0 / 0 / 0 | 37.91 / 37.51 / 38.47 | 4 / 8 / 4 | 100 | 120 | 21.27 |
| Q | 1 / 0 / 0 | 32.88 / 32.4 / 33.05 | 21 / 21 / 19 | 97 | 120 | 25.9 |

The contextual rule eliminated retention events on M, K and L.
On H it increased them from 18 to 19. On the six-pattern tests,
P had no such events to remove. Q lost its only event but also lost
two complete forecasts. Length alone does not explain the problem.

## All 17 runs

These totals weight each event or trial equally. Several runs share
patterns and seeds. They are comparisons of the rules on these streams,
not 17 independent estimates of general performance.

| Variant | Events out of 981 | Cells held | Three-step retention | Context out of 1,200 | Joint out of 1,200 | Midpoint joint out of 1,200 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 89 | 391 | 39.43% | 553 | 105 | 439 |
| Misses | 89 | 403 | 38.97% | 530 | 95 | 427 |
| Agreement | 32 | 149 | 27.23% | 434 | 34 | 297 |
| Credit | 60 | 289 | 33.69% | 522 | 44 | 414 |
| History | 22 | 104 | 31.86% | 430 | 18 | 287 |
| Cell | 36 | 175 | 39.53% | 537 | 93 | 444 |
| Contextual | 33 | 141 | 39.60% | 547 | 103 | 490 |

The contextual rule comes closest to separating the patterns while
preserving useful activity. Overlap at switches fell from 401/2,364
cells to 156/2,240. Empty frames rose from 1,513 to 1,533 out of
13,040. The three-step result barely changed. The midpoint gain depends
heavily on I, O and P. I and O share the same training activity.

At the split, the original pool forecast the correct ending 144 times,
recognised it afterwards 816 times and did both 123 times. The
contextual pool scored 141, 811 and 122 respectively. Both had empty
ending references on 200 trials. Better separation has yet to give
us reliable prediction.

**Next test.** Record which distal segments actually predicted each
lower cell. Check whether the same segment predicts both successful
and failed entries. If different segments are responsible, test
tracking their errors separately. A segment can then lose support for
an unreliable transition without penalising another segment on the
same cell. This costs storage per segment and a way to handle multiple
predicting segments. If the same segment makes both forecasts, that
change cannot distinguish them. Trace its active synapses first.

## How to read the results

A switch means the next presentation has a different label. Two
patterns can share a long interior. The labels describe the generator's
intended units. A switch is a test of separation, not proof of a mistake.
The network also sees immediate repeats. We score those separately.

- **Events** count switches where at least one group retained a cell.
  A cell released and then independently admitted contributes to
  overlap but earns no retention event. On A, 36 of the original 40
  overlapping cells stayed and four won again. On B, all 62 stayed.
- **Three-step retention** is the fraction of current pool cells present
  in both prior outputs, within a presentation. It includes readmissions.
  Empty frames contribute no cells. Check empty counts and mean size too.
- **Joint** requires correct recognition of the current context, a
  correct forecast of the ending from the current active pool, and
  recognition of the ending when it arrives. We freeze the last training
  output for each pattern. We query it immediately before the two
  paths diverge. An ending contains cells present at least twice in
  that suffix. Matching uses the unique highest positive Dice score.
  Empty references, ties and abstentions count against the total.
- **Midpoint** applies the same test halfway through each presentation.
  B leaves only two steps after the split. Both original ending
  references were empty. All 40 trials therefore failed that test.
  The midpoint measures a different, longer suffix. Neither test measures
  the prediction of a separate, randomly selected next sequence.
- **Layer 2 precision and recall** measure new column entries inside
  a presentation. All predictions outside the next winners count as
  false. Continued features earn no prediction credit. The CSV gives
  total and new bursts. Subtract new bursts to get continued bursts.
  Each replay variant uses exactly the same ordinary activity, so none
  can cause or prevent a burst in this test.

## Test conditions and limits

[A to F](SUCCESSOR_GROUPS.md#test-conditions) use the previous three-layer
runs. Replaying the network with two layers reproduced B's first two layers
exactly. The new two-layer runs have no feedback. G and N reuse B's seed.
H, I and O repeat that design at seed 47057. J mixes A. M mixes four
patterns at B's dimensions. K and L use 192 input bits, 256 columns,
eight and sixteen winners respectively, four patterns of length ten
with six shared steps and seed 23149. P and Q use six patterns.
P uses 128 bits, 128 columns, eight winners, length 16, ten shared steps
and seed 59359. Q uses 144 bits, 144 columns, nine winners, length 14,
seven shared steps and seed 81217. Q was generated after choosing the
contextual test. These are familiar binary patterns after training.
They do not settle performance on text, noise or continual learning.

The network used Taskflow, spatial learning, inhibition and sequence
memory. We built the CPU diagnostic with GCC and limited the worker
count at link time. The original replay matched all 15,360 recorded
layer 2 pool outputs over the last 80 passes of A through F. One and
two workers gave byte-identical replay output on B and L. Replaying
all seven banks with two workers took 7.12 s on B and 15.10 s on L.
Peak child process memory was 10,752 and 10,624 KiB respectively.
One worker took 5.72 s and 11.41 s. These single runs shared CPU
time with other tests. They exclude network training and do not
establish a speed benefit.

The contextual check adds at most K times S links per lower cell for
K segments of width S. For T predicted destinations and A previous
active sources the current linear searches cost at most O(T A K S)
per step, plus the mask scan. Taskflow assigns each destination to
one job. The cell-only check adds one number per lower cell. All
layers here use a full input patch. A local implementation must
restrict the evidence to the relevant receptive field.

## Reproduce

[Per-stream results](results/boundaries.csv) include all variants.
[Switches](results/switches.csv) records the original bank and the
training counts for each preceding lower state. The presentation
number distinguishes duplicate labels in a mixed pass.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
python3 -m unittest discover -s tools/diagnostics
python3 tools/diagnostics/boundary_suite.py boundary-traces ./build/htm_feedback_trace --generate > boundaries.csv
```

Omit `--generate` to reuse the network traces. The scorer also writes
`boundary-traces/switches.csv`. Keep these traces separate from the
shorter traces for the original group study.
