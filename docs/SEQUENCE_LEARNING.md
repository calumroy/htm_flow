# Sequence memory

Columns represent current features. Different cells in a column can
represent the histories that led to that feature. A distal segment
predicts its cell when enough of its connected source cells are active.

## Processing order

[The layer](../src/htm_layer.cpp) executes these stages on each input.

1. Calculate overlap, run inhibition and update proximal synapses.
2. [Select active and learning cells](../src/sequence_pooler/active_cells/active_cells.cpp).
   A continuing column carries its state forward. A new winner activates
   its predicted cells. Without a valid prediction it bursts, activating
   every cell and selecting a learning cell.
3. [Predict the next step](../src/sequence_pooler/predict_cells/predict_cells.cpp).
   The diagnostic uses learning cells as context so a burst does not
   supply every cell in a column. Each segment needs **more than**
   `activation_threshold` connected active synapses. Several segments
   can predict the same cell. Several cells can predict the same column.
4. [Update sequence memory](../src/sequence_pooler/sequence_learning/sequence_learning.cpp).
   Learning uses the evidence saved when the previous forecast was made.
   Changes in permanence at this step cannot justify that forecast.
5. Apply [temporal pooling](TEMPORAL_POOLER.md) if enabled.

## How credit works

When a cell enters the learning state, the calculator applies pending
positive updates and proposed synapses. It queues the strongest current
predicting segment for a possible positive update on the next input.

If a predicted cell fails to activate, every segment that predicted it
loses permanence on the connections that supplied the prediction.
A fresh prediction from another segment does not excuse the failed one.
The prediction calculator records a bit for each connected synapse
that fired. These bits matter because a segment can change during
learning or its slot can be reused.

With distinct sequence targets enabled, the allocator samples without
replacement. Sequence memory and ordinary temporal pooling share
distal slots. The allocator can favour an empty slot or replace an
older one under pressure. Recency measures use, including incorrect
predictions. It does not measure reliability.

## Diagnose a lost distinction

1. Compare column winners for repeated inputs. Different winners can
   change what sequence memory receives before any distal decision.
2. Compare active and learning cells just before the histories need
   different continuations. Check which columns continued or burst.
3. For each predicted destination, inspect all firing segments and
   their connected active synapses. Check for intervening growth before
   comparing slot numbers.
4. If two outcomes use different segments, check whether one gets
   credit for the other's success. If the same connections fire, check
   whether any other learning cells still distinguish the histories.
5. If the complete preceding activity matches, work back to the first
   loss of context. A reliability score can estimate the usual outcome.
   It cannot identify the current history from identical evidence.

## What counts as a correct prediction

At the feature level, count a hit when a predicted column newly wins.
Count every forecast outside the next winners as false. A continuing
feature requires no fresh prediction. Report new and continuing bursts
separately.

At the cell level, require the exact predicted cell to activate in a
newly winning column without a burst. A prediction of an absent cell
is false even when another cell in the column wins. An active cell in
a burst or a continuing column earns no fresh confirmation.

The [validation procedure](GENERATED_STREAMS.md) keeps these measures
separate from a forecast made using the higher layer's active pool.
