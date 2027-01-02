# HTM Flow

HTM Flow learns sparse representations and predicts changes in a
continuous stream. It uses C++17 and Taskflow. Each layer calculates
input overlap, selects winning columns through inhibition, updates
proximal connections and learns sequences. Temporal pooling is optional.

## Engineering status

The network recognises many new features in familiar sequences. It
still loses the history needed to distinguish some continuations.
Keeping a layer 2 representation stable is easier than predicting
the correct ending from its active cells.

The most common error involves a distal segment that also predicted
correctly. Tracking errors per segment reduced carry-over between
patterns but reduced the number of complete, correct forecasts.
The separate pool and higher-layer feedback remain diagnostics.
The standard region passes activity from lower layers to higher layers.

| Engineering question | Reference |
|---|---|
| What works and where does learning fail? | [Temporal pooling and prediction](docs/TEMPORAL_POOLER.md) |
| Which cells and synapses receive credit? | [Sequence memory](docs/SEQUENCE_LEARNING.md) |
| How do I size and configure a layer? | [Configuration](docs/HTM_CONFIG_TUNING.md) |
| How can I reproduce the measurements? | [Validation](docs/GENERATED_STREAMS.md) |
| What must a learning rule demonstrate? | [Constitution](docs/HTM_FLOW_CONSTITUTION.md) |

## Build and run

Install CMake and a C++17 compiler. Run the following from the
repository root. The setup script installs the project dependencies.

```sh
./setup.sh
./build.sh Release
./build/htm_flow --list-configs
./build/htm_flow --config configs/small_test.yaml --steps 100
./build/htm_flow_tests
python3 -m unittest discover -s tools/diagnostics
```

Use `Debug` or `RelWithDebInfo` for debugging. Append `GUI` for Qt6
or `GPU` for CUDA support. The CPU build runs the learning diagnostics.

## Inspect a network

- [HTMLayer](include/htm_flow/htm_layer.hpp) owns the calculators,
  cell state and synapses. [HTMRegion](include/htm_flow/htm_region.hpp)
  connects the layers.
- [Configuration files](configs) describe network geometry and learning
  settings. [The loader](src/config_loader.cpp) maps YAML keys to
  [layer parameters](include/htm_flow/config.hpp).
- [The debugger](htm_gui) shows active, predictive and learning cells,
  synapse permanence and column activity. Use `--theme dark` for a dark
  interface.

For a native Qt6 build, run `./build.sh Debug GUI` followed by
`./build/htm_flow --gui`. To use the Podman container, run these commands.

```sh
cd htm_gui
./build_image.sh
./run_gui.sh
./run_debug.sh --config configs/small_test.yaml
```

To inspect a test's own network, include `test/test_utils/test_gui.hpp`
and call `htm_test_gui::startGui(htm)` before the steps of interest.
Use `./build/htm_flow_tests --gtest_list_tests` to select one test.
Pass its name to `./htm_gui/run_test_gui.sh` or use the native runner
with `--gui` and `--gtest_filter`. The test still supplies the inputs.
Closing the window allows the remaining assertions to run.

## Profile a run

```sh
./build.sh RelWithDebInfo
TF_ENABLE_PROFILER=run.json ./build/htm_flow --steps 100
valgrind --tool=callgrind ./build/htm_flow --steps 100
heaptrack ./build/htm_flow --steps 100
```

Use `taskflow.dump(std::cout)` to inspect a task graph in Graphviz.
Keep captured objects alive until the executor finishes. Compare
identical inputs and worker counts when measuring cost. Generate the
API reference with `doxygen Doxyfile`.
