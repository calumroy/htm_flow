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

A second goal is to read the learnt sequence from the active cells in
layer 2 before its continuation. See the [paired comparison](POOL_VALIDATION.md)
and [new feature metrics](SEQUENCE_LEARNING.md).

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

Hits, predictions and winners measure coverage inside sequences. The
seven appended counts follow the [recognition format](SEQUENCE_LEARNING.md).
They do not measure whether the whole next pool was forecast. The chat
tests score that separately.

## Historical results using all winners and including boundaries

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
