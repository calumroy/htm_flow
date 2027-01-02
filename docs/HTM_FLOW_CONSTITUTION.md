# HTM Flow Constitution

HTM Flow should learn patterns as they arrive, recognise familiar sequences
and predict what comes next.

1. **Represent inputs sparsely.** A small set of columns should win for each
   input. Similar inputs should share some winners.
2. **Remember context.** The same input can mean different things after
   different events. Use different cells in a column to tell those cases apart.
3. **Predict before the input arrives.** A cell enters the predictive
   state through an active distal segment. Score the forecast before
   observing the next input. A separate sequence forecast can use only
   the higher layer's current active cells.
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
   guide learning. Check whether the presentation order makes one pattern
   predict another. Vary the training order while keeping exposure counts
   and evaluation order fixed. Separate cells that the pool kept from cells
   that won again independently.
9. **Learn from evidence that applies to new streams.** Explain each core
   rule in terms of activity, prediction errors or available capacity.
   Keep words, example orders, expected endings and test-specific timing
   out of the learner. A fixed pattern of repeats can encode a test case
   even when the code never names an input.
10. **Check what changes with scale.** Explain how each limit depends on
    sparsity, the number of winners, segment width or available memory.
    Justify fixed limits. Check whether the same relative evidence leads
    to the same decision when the network grows.
11. **Keep credit local.** State which cell or segment predicted, what
    confirmed it and which synapses may change. A prediction that lost,
    a burst or a continued win cannot supply a fresh confirmation.
    Test whether unrelated successors receive credit.
12. **Bound the cost of learning.** State the worst-case work and memory
    per step in terms of cells, active inputs and segment capacity. Keep
    stored evidence bounded as the stream grows. Test parallel updates
    for duplicate credit and dependence on worker order.
13. **Measure selectivity.** Compare retention within related patterns
    with retention across unrelated transitions and with pooling off.
    Measure the fraction of winners that burst. A nonempty pool alone
    cannot establish that the layer learned a sequence.
14. **Test the whole transition.** Freeze reference pools before scoring.
    Record the forecast before the first input of the next pool. Count
    empty references, ties, abstentions and wrong forecasts in the total.
    Also count trials where both pools were recognised and the forecast
    was correct. Report results by seed and input type before averaging.
15. **Keep configuration portable.** Derive dimensions from the connected
    layers where possible. Add a setting only when an existing property
    cannot express the choice. Explain its units and test its effect
    across different network sizes. Keep rejected switches out of the
    normal configuration.

16. **Distinguish recognition from reconstruction.** A feature may persist
    with the same cell. Its continued presence earns no new prediction
    credit and its unpredicted continuation incurs no recognition miss.
    Score newly appearing features, all false forecasts, new bursts and
    continued bursts. Report exact next-state reconstruction separately
    when needed. A silent predictor or a static pool cannot pass by default.
17. **Test what the active cells represent.** Aim to recognise a sequence
    and anticipate its continuation from higher-layer active cells alone.
    Freeze the reference patterns before scoring. Read the current cells
    before the continuation begins. Score recognition of the current pool,
    prediction of the next pool and subsequent confirmation independently.
    Compare with predictive cells and with pooling off. Check shared inputs
    with different histories and genuinely ambiguous continuations.
18. **Preserve useful history.** Distinguish evidence for a feature from
    evidence for a particular history. Check competing continuations at
    the point they diverge. A correct forecast of both alternatives can
    hide a lost distinction. Test retention of the old path after teaching
    a new one. Avoid splitting a context on a single surprise.

## How to judge a change

Compare the same layer with temporal pooling on and off. Keep the seed,
inputs and training time fixed. Check winner retention, sequence separation
and recall. Measure bursts separately, including bursts that continue across
steps. A column that keeps bursting is not evidence of a correct prediction.

## Evidence for a general improvement

Before changing the core, state the failure, the proposed cause and what
would disprove it. Trace the first change in winners, learning cells or
segment support. Check why support was lost before lowering a threshold.

- Compare the old and new rules on identical streams. Change one rule at
  a time. Keep a separate set of streams out of tuning. A new shuffle of
  familiar examples tests order sensitivity only.
- Train fresh networks on new patterns. Vary sequence length, gaps,
  overlap and branching. Include unrelated sequences and cases where
  only earlier context distinguishes the next input.
- Increase the number of patterns and the training duration separately.
  Test a larger network at fixed winner count and at fixed sparsity.
  Use several network seeds and training orders. Report time and memory.
- Report next-step precision and recall together. Count extra predictions
  outside both the next input and the later pool. Score later forecasts
  separately. Check that learning new patterns preserves earlier ones.
  State whether learning continued during scoring.

Record regressions and failed cases. If the benefit depends on a particular
stream or network size, keep the rule experimental and document that limit.
Require evidence on independent streams and larger networks before making
it a default.
