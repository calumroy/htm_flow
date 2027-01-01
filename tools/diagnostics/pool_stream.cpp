#include "recognition.hpp"
// Measure repeated winners on both layers without sending boundaries to HTM.
#include <htm_flow/htm_region.hpp>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using Bits = std::vector<int>;

int closest(const Bits& bits, const std::vector<Bits>& references) {
  int winner = -1, best = 0;
  for (int i = 0; i < int(references.size()); ++i) {
    int overlap = std::inner_product(bits.begin(), bits.end(), references[i].begin(), 0);
    if (overlap == best) winner = -1;
    if (overlap > best) { winner = i; best = overlap; }
  }
  return winner;
}

void run(int size, int seed, bool pool) {
  htm_flow::HTMRegionConfig cfg;
  for (int i : {0, 1}) {
    htm_flow::HTMLayerConfig c;
    c.num_input_rows = c.num_column_rows = c.inhibition_height = c.pot_height = 1;
    c.num_input_cols = c.pot_width = i ? size * 4 : size;
    c.num_column_cols = c.inhibition_width = size;
    c.desired_local_activity = size / 16;
    c.cells_per_column = 4;
    c.max_segments_per_cell = 6;
    c.max_synapses_per_segment = c.desired_local_activity;
    c.activation_threshold = c.min_num_syn_threshold = c.desired_local_activity / 2;
    c.use_learning_context = c.unique_sequence_targets = true;
    c.temp_enabled = i && pool;
    c.temp_spatial_permanence_inc = .12f;
    c.temp_prev_predict_proximal_scale = .5f;
    c.random_seed = seed + i;
    cfg.layers.push_back(c);
  }
  htm_flow::HTMRegion network(cfg);
  std::mt19937 rng(seed);
  std::vector<Bits> inputs(24, Bits(size));
  for (auto& x : inputs) {
    std::fill_n(x.begin(), size / 8, 1);
    std::shuffle(x.begin(), x.end(), rng);
  }
  std::vector<Bits> sequences(6);
  for (auto& seq : sequences) {
    int length = 4 + rng() % 6;
    while (length--) seq.push_back(rng() % inputs.size());
  }
  for (int i : {1, 3}) {
    sequences[i] = sequences[i-1];
    for (int j : {0, int(sequences[i].size()) - 1})
      sequences[i][j] = (sequences[i][j] + 1) % inputs.size();
  }
  Bits order(sequences.size());
  std::iota(order.begin(), order.end(), 0);
  std::vector<Bits> refs[2];
  for (auto& r : refs) r.resize(order.size());
  int empty[2]{}, correct[2]{}, predicted = 0, hits = 0, actual = 0;
  Bits forecast(size);
  Recognition recognition(size);
  for (int pass = 1; pass <= 35; ++pass) {
    std::shuffle(order.begin(), order.end(), rng);
    for (int id : order) {
      Bits counts[2] = {Bits(size), Bits(size)};
      for (int pos = 0; pos < int(sequences[id].size()); ++pos) {
        const int token = sequences[id][pos];
        network.set_input(inputs[token]);
        network.step();
        if (pass < 30) continue;
        for (int i : {0, 1})
          for (int col : network.layer(i).active_column_indices()) ++counts[i][col];
        const auto& upper = network.layer(1);
        const auto& history = upper.burst_columns_time();
        recognition.observe(upper.active_column_indices(), std::accumulate(forecast.begin(), forecast.end(), 0),
            [&](int col) { return forecast[col]; },
            [&](int col) { return history[2*col] == upper.timestep() || history[2*col+1] == upper.timestep(); },
            pass > 30 && pos);
        if (pass > 30 && pos) {
          predicted += std::accumulate(forecast.begin(), forecast.end(), 0);
          for (int col : upper.active_column_indices()) { hits += forecast[col]; ++actual; }
        }
        auto snap = upper.snapshot();
        for (int col = 0; col < size; ++col) forecast[col] = snap.column_cell_masks[col].predictive != 0;
      }
      if (pass < 30) continue;
      for (int i : {0, 1}) {
        for (int& count : counts[i]) count = count > 1;
        if (pass == 30) refs[i][id] = counts[i];
        else {
          empty[i] += std::count(counts[i].begin(), counts[i].end(), 1) == 0;
          correct[i] += closest(counts[i], refs[i]) == id;
        }
      }
    }
  }
  std::cout << size << ' ' << seed << ' ' << pool << ' ' << empty[0] << ' ' << correct[0]
            << ' ' << empty[1] << ' ' << correct[1] << ' ' << hits << ' ' << predicted
            << ' ' << actual << recognition << std::endl;
}

int main() {
  for (int size : {128, 256}) for (int seed : {7187, 9221})
    for (bool pool : {false, true}) run(size, seed, pool);
}
