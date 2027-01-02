# Can higher cells resolve a shared sequence?

The [follow-up](SUCCESSOR_GROUPS.md) tests several groups of connections per cell.

Higher cells can help on some streams. The result depends on the stream
and on which cells the bus carries. We have no reliable improvement in
temporal pooling yet. These experiments leave the normal network and
configuration unchanged.

## Why the cells dropped out

We traced a freshly winning column when a prediction from the previous
step was correct. We then checked its connected input count and active
cells on the next step. We excluded transitions between shuffled sequences.

| Stream | Layer | Correct entries | Lost next competition | Of those, below minimum overlap | Retained a cell |
|---|---:|---:|---:|---:|---:|
| A | 2 | 3,150 | 2,766 | 2,747 | 384 |
| A | 3 | 3,003 | 2,803 | 2,672 | 200 |
| B | 2 | 1,873 | 1,763 | 1,763 | 110 |
| B | 3 | 1,648 | 1,462 | 1,462 | 186 |

In all four cases, every column that won again kept at least one of
its cells. Most losers had fewer than three connected inputs. They
could only win through the fallback competition for spare places.

The layer calculates overlap and inhibition before temporal learning.
The [pooler](../src/temporal_pooler/temporal_pooler.cpp) gives a newly
predicted winner one chance to learn the next input when it loses.
A continuing win does not renew that eligibility. In these runs a losing
column adds 0.06 to the active input connections. Spatial learning can
remove 0.05 when the column wins on another input where they are inactive.
That leaves little margin for learning multiple inputs through the same
connections. The counts locate the loss. They do not identify the cause
of every weak connection.

## Two tests of persistence

We gave each confirmed upper cell a separate set of feedforward
connections. These learn from confirmed active cells in the layer below.
A cell becomes eligible after a correct prediction and loses eligibility
on inactivity or a burst. We score the current connections before changing
them. A previously empty connection needs three observations at 0.12 to
exceed 0.30 with no intervening decay.

In the first test the stronger of the ordinary and additional matches
competes in inhibition. A confirmed match gets priority at equal connected
overlap. Layer 2 retained cells longer but lost accuracy. On A, bursting
rose from 7.28% to 28.33%. On B it rose from 15.15% to 35.91%.

In the second test the extra connections maintain a separate output.
The network keeps all its ordinary winners. A previously published cell
can remain in that output while enough learned connections match current
lower activity. A cell can therefore appear in the output after it stops
winning. **Output persistence does not count as active-cell retention.**

| Stream | Layer | Normal three steps | Competing three steps | Separate output three steps | Output two steps | Output across boundary |
|---|---:|---:|---:|---:|---:|---:|
| A | 2 | 0.00% | 16.28% | 28.03% | 57.86% | 54.70% |
| A | 3 | 0.00% | 4.24% | 21.89% | 51.77% | 60.99% |
| B | 2 | 1.83% | 14.92% | 31.11% | 63.46% | 58.09% |
| B | 3 | 3.50% | 3.33% | 26.78% | 61.55% | 66.36% |
| C | 2 | 3.43% | 21.66% | 26.53% | 55.43% | 73.07% |
| C | 3 | 3.23% | 11.68% | 23.45% | 54.54% | 53.93% |

The output carries substantial activity across unrelated sequences.
Its size can also grow beyond the number of winners. The normal and
competing columns count the fraction of winning columns retaining the
same non-bursting cell. The output columns count the fraction of current
output cells retained. Compare each measure against its own boundary rate.

## How the distal bus works

Layer 1 has no temporal pooling. Layers 2 and 3 pool. Each receiving
cell can learn sparse synapses to cells one layer above. There are no
reserved sensory bits. For a forecast made at step t, the receiver reads
the completed upper output at t−1. Its own current input arrives through
the ordinary overlap, inhibition and spatial learning stages. Layer 3
influences layer 1 through layer 2.

The bus ranks only cells whose own local distal segments already predict
the next input. Equal scores preserve ties. In the ranking test only
positive connections vote. A lone candidate always wins that comparison.
Neither A nor B had any layer 1 column with multiple predictive cells
during the scored control window. Ranking alone has little opportunity
to separate their endings.

We therefore also tested signed votes. Each receiver cell learns from
the upper cells present when its local segment made the forecast. At
the next step a correct cell gains weight and an inactive cell loses
weight. A burst cannot create a connection or earn positive weight.
It can weaken a previous veto. The diagnostic still checks suppressed
local candidates so wrong votes can recover. A connection must exceed
the existing distal threshold in magnitude to vote.

Negative net support can suppress the last candidate in a column.
If that column then wins it bursts. This explains why fewer false
forecasts can come with more misses. Neither version can create a
prediction without local support.

## Prediction at the first different input

We scored 20 shuffled passes after 200 training passes. Learning stayed
on. Each score covers repeated presentations of familiar sequences.
The reference for identifying an ending was frozen on pass 200. We count
ties and empty forecasts as unsuccessful. Precision and recall measure
[new features](SEQUENCE_LEARNING.md) at the split. Bursting covers all
winning columns inside sequences. Both counts forecasts containing every
new winner from both paths.

| Stream | Bus | Precision | Recall | Bursting | Correct ending | Both |
|---|---|---:|---:|---:|---:|---:|
| A | Off | 59.42% | 76.88% | 3.55% | 24/80 | 28/80 |
| A | Rank only | 59.42% | 76.88% | 3.55% | 24/80 | 28/80 |
| A | All non-bursting | 84.62% | 65.31% | 5.18% | 58/80 | 0/80 |
| A | Scrambled | 64.21% | 90.00% | 1.70% | 31/80 | 32/80 |
| A | Stable | 85.30% | 92.50% | 1.32% | 63/80 | 9/80 |
| A | Stable scrambled | 59.42% | 76.88% | 3.55% | 24/80 | 28/80 |
| A | Separate output | 89.62% | 63.44% | 5.89% | 58/80 | 0/80 |
| B | Off | 50.00% | 100.00% | 0.53% | 0/40 | 40/40 |
| B | Rank only | 50.00% | 100.00% | 0.53% | 0/40 | 40/40 |
| B | All non-bursting | 57.50% | 57.50% | 6.67% | 23/40 | 0/40 |
| B | Scrambled | 50.00% | 100.00% | 0.53% | 0/40 | 40/40 |
| B | Stable | 50.00% | 100.00% | 0.38% | 0/40 | 40/40 |
| B | Separate output | 57.50% | 57.50% | 6.70% | 23/40 | 0/40 |
| C | Off | 51.12% | 72.00% | 4.86% | 50/80 | 19/80 |
| C | Rank only | 53.93% | 72.00% | 5.14% | 50/80 | 19/80 |
| C | All non-bursting | 78.18% | 74.67% | 6.80% | 62/80 | 2/80 |
| C | Scrambled | 51.45% | 70.83% | 5.05% | 49/80 | 15/80 |
| C | Stable | 53.48% | 74.33% | 4.64% | 50/80 | 23/80 |
| C | Separate output | 79.56% | 59.67% | 9.64% | 78/80 | 0/80 |
| D | Off | 58.71% | 87.97% | 3.66% | 14/80 | 44/80 |
| D | Stable | 78.51% | 92.50% | 2.57% | 53/80 | 19/80 |
| D | Stable scrambled | 58.71% | 87.97% | 3.66% | 14/80 | 44/80 |

On both eight-input streams the stable bus reduced missed and false
predictions. Scrambling those cells returned layer 1 to its control
scores at the split. The effect did not carry over to longer streams.

| Stream | Empty layer 2 message when layer 1 made the forecast | Identical message on both paths |
|---|---:|---:|
| A | 12/80 | 10/80 |
| B | 40/40 | 40/40 |
| C | 80/80 | 80/80 |
| D | 15/80 | 18/80 |

These counts use the stable bus. The results file records the total bits
sent, empty messages and equal messages on the sending layer. For a
split at t the cells must have stayed active without bursting at t−3
and t−2. Earlier feedback can affect the network even if the message
is empty at that decision.

On B the stable bus forecast both alternatives every time. All
non-bursting cells gave 23 correct ending matches out of 40 but missed
102 of the 240 new features. On C the separate output gave 78 correct
ending matches out of 80 while missing 242 of 600 new features. Matching
a reference can identify the closer ending with only part of its pattern.

All 28 runs preserved the corresponding layer 1 sensory winners on every
recorded step. This isolates the effect on the cells within winning
columns. It does not establish that those winners represent every input
correctly. On B, layer 1 identified only 66.67% of the input tokens.

The next comparison should trace which upper cells reliably identify
the history earlier in B and C. Test whether a receiver can retain that
evidence until it is contradicted. Check that old context expires when
unrelated inputs arrive. Keep the stable and scrambled controls and
score missed features as well as false forecasts.

## Reproduce

Use the [same generated inputs and scoring rules](ACTIVE_CELL_FEEDBACK.md)
for A and B. C adds a different size and overlap. D repeats A with a new
seed for inputs, network and order. The learner receives no sequence
labels or resets. Input identity and sequence position are used for
scoring only.

| Stream | Input bits and columns per layer | Winners | Length | Shared steps | Patterns | Seed |
|---|---:|---:|---:|---:|---:|---:|
| A | 128 | 8 | 8 | 5 | 4 | 6301 |
| B | 96 | 6 | 12 | 9 | 2 | 17431 |
| C | 160 | 10 | 9 | 4 | 4 | 8923 |
| D | 128 | 8 | 8 | 5 | 4 | 2179 |

Run the [suite](../tools/diagnostics/distal_suite.py) from the engine root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target htm_feedback_trace
python3 -m unittest discover -s tools/diagnostics
python3 tools/diagnostics/distal_suite.py traces --run ./build/htm_feedback_trace > distal.csv
```

Omit the last command's `--run` argument and its path to rescore.
The runs used the CPU engine compiled with GCC and Taskflow. The
concurrent batches included two-worker executors to limit contention.
The study compares learning quality. It does not measure speedup.
The suite checks all recorded layer 1 winners against each stream's
control from pass 141 through 220. It also checks token identities and
trace completeness. The [results](results/distal.csv) use a stream letter
followed by a test suffix.

| Suffix | Experiment |
|---|---|
| None | No bus. A and B also record connected overlap. |
| f | Separate connections compete in inhibition |
| o | Separate pooled output with no feedback |
| r | Rank local candidates using non-bursting upper cells |
| v | Signed votes from all non-bursting upper cells |
| h | Signed votes from cells active on both previous steps without bursts |
| s | As v, with source identities shuffled afresh each step |
| z | As h, with source identities shuffled afresh each step |
| x | Signed votes from the separate pooled output |

Scrambling preserves the number of published cells each step within
that run. Subsequent activity can change as learning proceeds. It is
a control for the value of consistent cell identities.

The [experimental connections](../tools/diagnostics/layer_evidence.hpp)
use the existing segment count times synapses per segment as the per-cell
capacity. For N cells and capacity K, storage is O(NK) per connection
bank. Reading costs O(NK) in the worst case. Learning from S active
sources for M eligible cells uses O(MSK) work with linear lookup. Each
Taskflow task updates a separate cell or column. The full bank can
retain early connections at the expense of new sources. Larger networks
need tests of capacity, runtime and replacement before adoption.
