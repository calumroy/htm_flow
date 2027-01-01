#include "recognition.hpp"
// Measure a full HTM layer from binary inputs. No resets or boundary cues.
#include <htm_flow/htm_layer.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

void run(int n, int bits, int w, int count, int seed, int mode, int passes) {
  htm_flow::HTMLayerConfig c;
  c.num_input_rows = c.num_column_rows = c.pot_height = c.inhibition_height = 1;
  c.num_input_cols = c.pot_width = bits;
  c.num_column_cols = c.inhibition_width = n;
  c.min_overlap = 2;
  c.min_potential_overlap = 1;
  c.desired_local_activity = w;
  c.wrap_input = c.center_pot_synapses = true;
  c.random_seed = seed;
  c.cells_per_column = 4;
  c.max_segments_per_cell = 6;
  c.max_synapses_per_segment = std::min(16, w);
  c.min_num_syn_threshold = c.activation_threshold = c.max_synapses_per_segment / 2;
  c.new_syn_permanence = 0.3f;
  c.connect_permanence = 0.2f;
  c.use_learning_context = c.unique_sequence_targets = true;
  c.temp_enabled = mode != 0;
  c.temp_spatial_permanence_inc = mode == 2 ? 0.05f : 0;
  c.temp_prev_predict_proximal_scale = 0.5f;
  c.log_timings = false;
  htm_flow::HTMLayer layer(c);
  std::mt19937 rng(seed), encoding(seed+1);
  std::vector<int> indices(bits);
  std::iota(indices.begin(), indices.end(), 0);
  std::vector<std::vector<int>> alphabet(count*3, std::vector<int>(bits));
  for (auto& input : alphabet) {
    std::shuffle(indices.begin(), indices.end(), encoding);
    for (int j = 0; j < bits/8; ++j) input[indices[j]] = 1;
  }
  std::vector<std::vector<int>> patterns(count);
  for (auto& pattern : patterns) {
    int length = 4 + rng()%10;
    while (length--) pattern.push_back(rng()%alphabet.size());
  }
  for (int i = 1; i < count; i += 4) {
    patterns[i] = patterns[i-1];
    patterns[i].front() = (patterns[i].front()+1)%alphabet.size();
    patterns[i].back() = (patterns[i].back()+1)%alphabet.size();
  }
  int hits = 0, predicted = 0, actual = 0, bursts = 0, correct = 0, scored = 0, ties = 0;
  std::vector<int> forecast(n);
  std::vector<std::vector<int>> reference(alphabet.size());
  const auto start = std::chrono::steady_clock::now();
  Recognition recognition(n);
  for (int pass = 0; pass < passes+5; ++pass) {
    std::shuffle(patterns.begin(), patterns.end(), rng);
    for (const auto& pattern : patterns) for (int pos = 0; pos < int(pattern.size()); ++pos) {
      const int symbol = pattern[pos];
      layer.set_input(alphabet[symbol]);
      layer.step();
      const auto& winners = layer.active_column_indices();
      if (pass == passes-1) reference[symbol] = winners;
      const auto& history = layer.burst_columns_time();
      recognition.observe(layer.active_column_indices(), std::accumulate(forecast.begin(), forecast.end(), 0),
          [&](int col) { return forecast[col]; },
          [&](int col) { return history[2*col] == layer.timestep() || history[2*col+1] == layer.timestep(); },
          pass >= passes && pos);
      if (pass >= passes) {
        ++scored;
        int best = 0, choice = -1;
        for (int i = 0; i < int(reference.size()); ++i) {
          if (reference[i].empty()) continue;
          int shared = 0;
          for (int j : reference[i]) shared += std::count(winners.begin(), winners.end(), j);
          if (shared > best) { best = shared; choice = i; }
          else if (shared == best) choice = -1;
        }
        ties += choice < 0;
        correct += choice == symbol;
        if (pos) {
          actual += winners.size();
          predicted += std::accumulate(forecast.begin(), forecast.end(), 0);
          for (int j : winners) hits += forecast[j];
          bursts += std::count(history.begin(), history.end(), layer.timestep());
        }
      }
      const auto& times = layer.predict_cells_time();
      for (int i = 0; i < n; ++i) {
        auto first = times.begin() + i * 2 * c.cells_per_column;
        auto last = first + 2 * c.cells_per_column;
        forecast[i] = std::find(first, last, layer.timestep()) != last;
      }
    }
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  std::cout << n << ' ' << bits << ' ' << w << ' ' << count << ' ' << seed << ' ' << mode
            << ' ' << hits << ' ' << predicted << ' ' << actual << ' ' << bursts << ' '
            << correct << ' ' << scored << ' ' << ties << ' ' << layer.timestep() << ' ' << seconds << recognition << std::endl;
}
int main(int argc, char** argv) {
  bool quick = false, all = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--quick") quick = true;
    else if (arg == "--controls") all = true;
    else return 2;
  }
  if (quick) {
    run(96, 64, 8, 4, 7013, 2, 5);
    return 0;
  }
  for (int seed : {7013, 8127, 9481}) for (int mode : {2, 0, 1}) {
    if (!all && mode != 2) continue;
    run(96, 64, 8, 4, seed, mode, 20);
    run(192, 128, 16, 12, seed, mode, 20);
    run(384, 256, 32, 24, seed, mode, 20);
  }
}
