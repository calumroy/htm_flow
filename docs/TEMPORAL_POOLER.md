# Temporal pooling and prediction

**Keep the separate layer 2 pool experimental.** It retains activity
through changing inputs. It seldom identifies the correct ending before
two sequences diverge. Tracking reliability per distal segment reduces
carry-over but also loses correct forecasts.

## What the layer learns

The aim is to recognise a familiar sequence and anticipate its
continuation from higher-layer active cells alone. A useful pool stays
active while related inputs change and releases cells when an
unrelated sequence starts. It must keep enough information to
distinguish histories that share inputs.

The [ordinary pooler](../src/temporal_pooler/temporal_pooler.cpp) changes
connections in the layer. It produces no separate output. With distinct
sequence targets enabled, the layer can strengthen proximal connections
for a correctly predicted winner. A new confirmed winner can also
learn active inputs on the following step if it then loses inhibition
and the extension rate is enabled. A continuing win does not extend
that opportunity. Distal pooling learns persistence from confirmed
learning cells that continue without bursting.

Keeping old columns active can displace predicted features from the
limited set of winners. A later input can then burst because its
predicting context was lost. This is why the diagnostic keeps the
pool separate from the ordinary competition.

## How the separate pool works

Layer 1 learns sequences with temporal pooling disabled. Layer 2 runs
ordinary pooling and also supplies cells to a separate output. Each
cell in this output can learn several groups of confirmed lower-layer
successors. A match can retain the cell. New confirmed layer 2 cells
fill the remaining places up to the winner budget.

[Successor groups](../tools/diagnostics/successor_groups.hpp) count
exactly predicted cells entering without a burst and deduct failed
cell forecasts. Connected matches must exceed the activation threshold
before learning. The learner receives a continuous stream with no
sequence labels, positions, resets or end markers.

The separate output cannot displace a sensory winner or affect the
next network step. Feedback remains a diagnostic. Applying an
unreliable upper-layer forecast to a lower layer can suppress a correct
local forecast and cause a burst.

## Why unrelated inputs can stay together

A predictable transition can span two sequences that the evaluator
treats as unrelated. Verify the presentation order before treating
carry-over as a learning error. Conversely, an uncertain transition
can be predicted correctly on one occasion. One such success says
little about how reliable that connection is.

We traced all layer 1 segments that predicted each destination and
compared the connected synapses that fired before learning. Among
19,588 false cell forecasts in the evaluation windows, the following
counts overlap. Each row adds a stricter condition.

| Evidence also observed on a correct entry | False forecasts | Share |
|---|---:|---:|
| Same destination cell | 18,804 | 96.0% |
| Same segment on that cell | 14,047 | 71.7% |
| Same segment and firing synapses | 11,222 | 57.3% |
| Only that segment fired for the cell on both occasions | 11,115 | 56.7% |
| Same complete preceding active cells, with no bursts on either occasion | 9,680 | 49.4% |

Of the last group, 9,132 had a different next input from every
matching correct observation. The other 548 also had a correct
observation with the same next input. The active cells alone do not
describe all network state. Synapse permanence and other predictions
can still differ.

Inside sequences, 6,899 of 11,130 false forecasts shared the same
firing synapses with a correct entry. The problem therefore extends
beyond sequence boundaries. These are retrospective comparisons.
A correct observation may come after the error.

## Does tracking reliability help?

The online trial keeps a balance for each forecasting segment.
A confirmed entry moves it towards +1. A failed forecast moves it
towards −1. A continued win or burst supplies no credit. The update
weight is the existing temporal learning increment. The pool reads
the old balance before updating it. A positive balance on any
contributing segment allows one confirmation for that cell.

| Layer 2 measure | Original pool | Per cell | Per segment |
|---|---:|---:|---:|
| Switches retaining cells out of 981 | 89 | 36 | 61 |
| Current cells also present on both prior steps | 39.43% | 39.53% | 39.15% |
| Empty outputs out of 13,040 | 1,513 | 1,537 | 1,539 |
| Correct context out of 1,200 | 553 | 537 | 546 |
| Correct ending forecast | 144 | 124 | 118 |
| Ending recognised after arrival | 816 | 782 | 786 |
| Correct context, forecast and subsequent recognition | 105 | 93 | 99 |
| All three correct at the midpoint | 439 | 444 | 437 |

The segment check reduced carry-over in nine runs, increased it in
one and left it unchanged in seven. Complete forecasts improved in two
runs and declined in four. The midpoint covers a different suffix.
Neither measurement demonstrates prediction of an independently
selected next sequence.

Ordinary layer 2 entry precision was 75.48% and recall was 86.34%.
Of 99,160 winning columns inside sequences, 14,387 burst. Of these,
11,421 were new bursts. The passive comparisons use identical activity.
They cannot tell us whether introducing feedback would increase bursts.

## Engineering decision

Keep reliability checks out of the default learning path. A segment
score can distinguish two segments on a cell. It cannot select two
different outcomes when the same evidence reaches the same segment.

The [local history study](LOCAL_HISTORY.md) tests slower learning and
checks individual synapses on later observations. Neither approach
reliably separated competing endings across streams.

Trace back from those collisions to the earliest step where the
histories still differed. Check sensory winners, learning cells and
the sources that the segment could have connected to. If the history
was available, investigate why learning discarded it. If no prior
evidence distinguishes the outcomes, measure the ambiguity before
allocating more cells.

See [validation and limits](GENERATED_STREAMS.md) for the measurement
method and [sequence memory](SEQUENCE_LEARNING.md) for the update order.
