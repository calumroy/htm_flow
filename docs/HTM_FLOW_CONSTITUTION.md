# HTM Flow Constitution

HTM Flow should learn patterns as they arrive, recognise familiar sequences
and predict what comes next.

1. **Represent inputs sparsely.** A small set of columns should win for each
   input. Similar inputs should share some winners.
2. **Remember context.** The same input can mean different things after
   different events. Use different cells in a column to tell those cases apart.
3. **Predict before the input arrives.** A prediction must come from an active
   distal segment. Judge it against the next input.
4. **Keep surprises visible.** Burst when a newly winning column has no valid
   prediction. Familiar transitions should rarely burst.
5. **Pool related inputs.** Some columns should keep winning across several
   steps of a familiar sequence. Preserve enough detail to predict the next step.
6. **Keep unrelated sequences distinct.** Related sequences can share columns.
   One set of winners for every sequence is a failure.
7. **Remember what was learned.** After another sequence intervenes, replaying
   the first sequence should restore its pooled columns.
8. **Learn where patterns start and end.** Give the network a continuous
   stream. Do not add boundary flags, blank steps or resets to mark a sentence
   or any other pattern. Tests may use labels to score predictions, never to
   guide learning.

## How to judge a change

Compare the same layer with temporal pooling on and off. Keep the seed,
inputs and training time fixed. Check winner retention, sequence separation
and recall. Measure bursts separately, including bursts that continue across
steps. A column that keeps bursting is not evidence of a correct prediction.
