# Temporal pooling in HTM Flow

HTM Flow tries to represent a familiar sequence with some of the same
columns as the input changes. The aim is to recognise the current
sequence and anticipate what comes next from the active cells of a higher
layer alone. A separate test uses cells in the predictive state.

If you know Numenta's Temporal Memory, this repository calls that part
**sequence memory**. The code calls the cells selected for learning
**learning cells**. Temporal pooling is an additional learning rule in
the same layer. It changes proximal and distal synapses. It does not
produce a second output or advance time by a whole sequence.

## What would count as a prediction?

Consider a stream of inputs `A B C D E F`. The letters stand for different
input SDRs. Suppose the following columns win after training:

```text
Input             A       B       C       D       E       F
Active columns   1,4     1,7     1,8     2,5     2,6     2,9
```

Column 1 represents something common to `A B C`. Column 2 does the same
for `D E F`. The other columns still distinguish individual inputs.
The layer receives no separator between C and D.

After C, a cell in column 2 might be predictive. If column 2 distinguishes
`D E F` from other possible sequences, that prediction tells us more than
which columns will win for D. It does not tell us the order of E and F.

For `1,4` followed by `1,7`, predicting only 7 covers the sole new
feature. Column 1 can continue without a fresh forecast. Keep counting
a burst on 1 if it persists. See [scoring](SEQUENCE_LEARNING.md).

Ask four questions.

1. **Recognition:** After seeing `D E F`, can we identify it from the
   columns that won more than once?
2. **Prediction:** Before D, do the layer's predictive cells identify
   those columns better than copying the current active columns?
3. **Which cells made the prediction?** Would the same distal segments
   still fire with only the cells that were active more than once in
   `A B C` and are still active at C? If only cells specific to C suffice,
   the test has not established that the pooled representation was needed.

4. **Can current activity identify the continuation?** Freeze references
   for the prefix and ending. Compare the active cells at C with each
   set before D. A prefix match can suggest a learnt continuation.
   Only a separate ending match demonstrates that the current activity
   already resembles the later pool. Check against pooling off.

The numbers above illustrate the idea. A real segment usually needs
several connected synapses to fire. A column that was active at A and B
but not C cannot supply current activity at C.

## What happens on one timestep

[`HTMLayer::step_once`](../src/htm_layer.cpp) processes one input at a time.
Let `t` be the current timestep.

1. The spatial pooler calculates overlap, selects active columns by
   inhibition and updates their proximal synapses.
2. [Sequence memory](../src/sequence_pooler/active_cells/active_cells.cpp)
   selects active and learning cells. A newly active column uses predictions
   made at `t-1`. If no cell predicted it, the column bursts. A column
   that stays active carries its state forward, including a burst.
3. [Prediction](../src/sequence_pooler/predict_cells/predict_cells.cpp)
   tests each distal segment against the current cells. The layer uses
   learning cells when `use_learning_context` is on, otherwise active cells.
   A segment fires if the number of active connected synapses **exceeds**
   `activation_threshold`. Its cell becomes predictive for `t+1`.
4. [Sequence learning](../src/sequence_pooler/sequence_learning/sequence_learning.cpp)
   updates distal synapses using the outcome of earlier predictions.
5. [Temporal pooling](../src/temporal_pooler/temporal_pooler.cpp), if
   enabled, updates distal and then proximal synapses. These updates
   affect later steps. They cannot change the winners or predictions
   already recorded at `t`.

In a [stack of layers](../src/htm_region.cpp), the next layer receives
the current active cells on every step. It does not receive a list of
columns accumulated over a sequence. The layer does not need pattern
lengths or markers between sequences.

### Which cells supply context?

A newly active column can have several correctly predicted cells.
They all become active and enter the learning state. A burst also
activates several cells, but the layer selects just one learning cell.


A matching segment takes priority. Otherwise sequence memory prefers an
unused cell. When all cells have a sequence claim, the experimental
allocator can put a new segment on a cell with spare capacity.

With both learning context and distinct targets enabled, count exact
predecessor cells on each sequence segment. Estimate the expected count
as the fraction of cells learning on the previous step times the maximum
segment width. Compare the observed count to this estimate using a
Chernoff upper bound for uniform random sampling. Require the bound to
be less than one divided by the number of slots in the column. Full cells remain eligible. The usual replacement rule chooses a slot. If cells
tie or no cell qualifies, use the normal allocation rule.

This is a heuristic. Correlated inputs violate the random sampling model.
The estimate affects allocation during a burst. It cannot fire a segment.

### How sequence memory competes with pooling

Both use the same slots. On the distinct-target path, sequence memory
prefers a genuinely empty slot within the chosen cell. A slot with live
synapses and no sequence claim may already predict a pool. If that slot
has fired, compare every slot in the cell by the later of its sequence
claim and last firing. Recycle the oldest, retaining the original choice
on ties. This lets a stale sequence claim give way to a new sequence
while a more recent pool survives. It also allows an older pool to be
replaced. A slot that never fired has no such protection. If every slot
is sequence-owned the existing sequence timestamp rule still applies.

A firing records activity, including false predictions. It does not
establish correctness or identify which version of a slot fired. These
heuristics reduce some conflicts but cannot guarantee retention. See the
[allocation tests](../test/unit/test_context_allocation.cpp).


## Learning persistence

With distinct targets enabled, store the learning cells that were correctly
predicted and did not burst. On the next step, only a cell that continues
learning without bursting can learn a pooling segment from that group.
The cell itself can be among the targets. Discard the group after this
step. Do not fill unused slots with targets from unrelated steps.

This rule needs an observed continuation. It cannot start a pool on
completely disjoint winners by itself. The proximal rule below can change
which columns win. The legacy path still uses recent learning entries.

### Proximal synapses: let the column win for C

For successive inputs B and C, `update_proximal()` uses the prediction
made **after B**, before seeing C.
The default update strengthens active bits of C in two cases.

- **Predicted and won:** If a predicted cell is active without a burst,
  strengthen the input the column already won for.
- **Predicted but lost:** Strengthen the input even though the column
  lost inhibition. After enough repetitions the column may win for C as
  well as B. The increase is halved unless a correctly predicted cell in
  that column became newly active at B.

Each column gets at most one such increase per step, even if several
cells predicted it. A prediction made after C is for the following input.
It cannot justify learning C.


## Testing

Use the [generated stream diagnostic](../tools/diagnostics/generated_stream.cpp)
for direct column input. See [results and limitations](GENERATED_STREAMS.md).
Run the layer integration and continuous replay tests separately to measure
winner retention and separation after inhibition.
