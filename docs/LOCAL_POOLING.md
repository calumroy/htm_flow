# Local temporal pooling

Keep sensory sequence learning on and sensory temporal pooling off. Only
the upper layer pools. A newly active cell that was predicted and won
makes its column eligible to learn the next input. If the column loses
the next competition, strengthen its active proximal inputs once.
A burst, a continuing cell or a prediction that lost cannot earn this
credit. Repeated transitions can then connect a column to both inputs.

The rule uses the column's existing win timestamp, current input and
existing learning rate. It uses the same per-column Taskflow jobs.
It adds no history buffer, serial scan, pattern boundary or tuning option.
It applies with distinct sequence targets. The older mode retains its
previous treatment of losing predictions.

## How to check stability

Build and run the two-layer diagnostic from the engine root.

```sh
cmake --build build --target htm_pool_stream
./build/htm_pool_stream
```

Read each row in this order.

```text
columns seed pooling lower_empty lower_correct upper_empty upper_correct hits predictions winners
```

Each fresh network sees six generated patterns of four to nine inputs.
Two pairs share interiors. The order changes every pass. There are no
resets between patterns. Pass 30 freezes the set of columns winning at
least twice within each pattern. The next five passes score 30 trials
while learning continues. A trial counts as correct only when its repeated
columns have a unique positive maximum overlap with the right reference.
A repeated column can also result from input overlap without pooling.
Compare the same streams with pooling off.

The last three counts score next-step predictions throughout the stream.
They do not measure whether the whole next pool was forecast. The chat
tests score that separately.

## Generated binary streams

| Upper layer | Empty pools | Correct pools | Precision | Recall |
|---|---:|---:|---:|---:|
| Pooling off | 2/120 | 73/120 | 47.9% | 42.4% |
| Previous rule | 2/120 | 78/120 | 50.2% | 46.6% |
| Local rule | 0/120 | 63/120 | 47.2% | 45.2% |

Lower layer recognition was 95/120 in all three runs. With 128 columns,
upper recognition fell from 35/60 to 28/60. With 256 it fell from 43/60
to 35/60. The new rule can link an unrelated successor after a genuine
win. The results show that more repeated winners do not guarantee better
separation. This is a regression on generated data.

## Repeated evidence experiment

This branch changes successor credit for distinct sequence targets. When
a predicted cell becomes newly active and the column loses on the next
step, save the active proximal input indices. The next time that same
cell earns successor credit, strengthen only indices shared with its
previous sample. Replace the sample with the current one. Two cells in
the same column can support the same input only once per step.

This tests repeated confirmation of the source cell and recurrence of
successor features. It does not require the source to predict the whole
successor correctly. Common features can still link unrelated inputs.
Existing spatial learning and current winner reinforcement are unchanged.

The update runs inside the per-column Taskflow job. Each cell keeps one
sparse list bounded by the size of its receptive field. With C cells in
a column, W potential inputs and K matching indices across eligible cells,
worst-case work per eligible column is O(CW + K log K), with O(CW) memory.
No setting controls the history length.

On three local 470-step quick runs per version, median times were 0.61 s
before and 0.63 s after. Peak resident memory ranged from 3468 to 3740 KiB
before and 3476 to 3712 KiB after. Other tests ran concurrently. These
small measurements do not establish performance at scale.

See [paired results](POOL_VALIDATION.md). Keep this change experimental.
