#include "recognition.hpp"
// Continuous two-layer trials. Only the scorer knows the token and phrase IDs.
#include <htm_flow/htm_region.hpp>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using Set = std::vector<int>;

int overlap(const Set& a, const Set& b) {
  int hits = 0;
  for (int x : a) hits += std::binary_search(b.begin(), b.end(), x);
  return hits;
}

int identify(const Set& x, const std::vector<Set>& refs) {
  int choice = -1;
  double best = 0;
  if (x.empty()) return choice;
  for (int j = 0; j < int(refs.size()); ++j) {
    const double score = 2.0 * overlap(x, refs[j]) / (x.size() + refs[j].size());
    if (score > best) { best = score; choice = j; }
    else if (score == best) choice = -1;
  }
  return choice;
}

struct Case {
  int bits, columns, winners, length, count, shared, repeats, noise, seed;
};

void run(Case c, bool pooling) {
  htm_flow::HTMRegionConfig cfg;
  for (int i : {0, 1}) {
    htm_flow::HTMLayerConfig layer;
    layer.num_column_rows = layer.num_input_rows = layer.pot_height = layer.inhibition_height = 1;
    layer.num_input_cols = layer.pot_width = i ? c.columns * 4 : c.bits;
    layer.num_column_cols = layer.inhibition_width = c.columns;
    layer.desired_local_activity = c.winners;
    layer.cells_per_column = 4;
    layer.max_segments_per_cell = 6;
    layer.max_synapses_per_segment = c.winners;
    layer.activation_threshold = layer.min_num_syn_threshold = c.winners / 2;
    layer.use_learning_context = layer.unique_sequence_targets = true;
    layer.temp_enabled = i && pooling;
    layer.temp_spatial_permanence_inc = .12f;
    layer.temp_prev_predict_proximal_scale = .5f;
    layer.random_seed = c.seed + i;
    cfg.layers.push_back(layer);
  }
  htm_flow::HTMRegion net(cfg);
  std::mt19937 encode(c.seed), order_rng(c.seed + 1), corrupt(c.seed + 2);
  std::vector<Set> tokens(c.count * c.length, Set(c.bits));
  for (auto& x : tokens) {
    std::fill_n(x.begin(), c.bits / 8, 1);
    std::shuffle(x.begin(), x.end(), encode);
  }
  Set order(c.count);
  std::iota(order.begin(), order.end(), 0);
  const int split = c.length / 2;
  std::vector<Set> spatial(tokens.size()), refs(c.count);
  int spatial_hits = 0, trials = 0, nonempty = 0, recognised = 0, hits = 0, guesses = 0;
  int forecast_hits = 0, joint = 0, retained = 0, within = 0, across = 0, boundaries = 0;
  int actual = 0, predicted = 0, bursts = 0, words = 0;
  Set last, prediction, active_cells;
  Recognition recognition(c.columns);
  std::vector<Set> cell_refs(c.count);
  int active_forecast = 0, active_joint = 0;
  constexpr int train = 200;
  for (int pass = 1; pass <= train + 5; ++pass) {
    std::shuffle(order.begin(), order.end(), order_rng);
    for (int id : order) {
      Set counts(c.columns);
      Set cell_counts(c.columns * cfg.layers.back().cells_per_column);
      int guess = -1, from_active = -1;
      for (int pos = 0; pos < c.length; ++pos) {
        int origin = (pos > 0 && pos <= c.shared) ? id - id % 2 : id;
        int token = origin * c.length + (c.repeats && pos == split + 1 ? split : pos);
        auto input = tokens[token];
        if (pass > train && c.noise) {
          // Swap one active and inactive bit, preserving input sparsity.
          int a = corrupt() % c.bits, b = corrupt() % c.bits;
          while (!input[a]) a = (a + 1) % c.bits;
          while (input[b]) b = (b + 1) % c.bits;
          std::swap(input[a], input[b]);
        }
        if (pass > train && pos == split) {
          guess = identify(prediction, refs);
          from_active = identify(active_cells, cell_refs);
        }
        net.set_input(input);
        net.step();
        if (pass < train) continue;
        auto lower = net.layer(0).active_column_indices();
        std::sort(lower.begin(), lower.end());
        const auto& upper = net.layer(1);
        auto active = upper.active_column_indices();
        std::sort(active.begin(), active.end());
        if (pass == train) spatial[token] = lower;
        else {
          ++words;
          spatial_hits += identify(lower, spatial) == token;
          if (pos == 0) { across += overlap(active, last); boundaries += active.size(); }
          else {
            hits += overlap(active, prediction);
            predicted += prediction.size();
            actual += active.size();
            retained += overlap(active, last);
            within += active.size();
          }
        }
        const auto& burst = upper.burst_columns_time();
        recognition.observe(active, prediction.size(),
            [&](int col) { return std::binary_search(prediction.begin(), prediction.end(), col); },
            [&](int col) { return burst[2*col] == upper.timestep() || burst[2*col+1] == upper.timestep(); },
            pass > train && pos > 0);
        active_cells.clear();
        const auto snap = upper.snapshot();
        for (int col : active) {
          const auto mask = snap.column_cell_masks[col].active;
          for (int j = 0; j < upper.config().cells_per_column; ++j) {
            if (!(mask & (1u << j))) continue;
            const int cell = col * upper.config().cells_per_column + j;
            active_cells.push_back(cell);
            if (pos >= split) ++cell_counts[cell];
          }
          const bool bursting = burst[2*col] == upper.timestep() || burst[2*col+1] == upper.timestep();
          if (pass > train && pos) bursts += bursting;
          if (pos >= split && !bursting) ++counts[col];
        }
        last = active;
        const auto& times = upper.predict_cells_time();
        prediction.clear();
        for (int col = 0; col < c.columns; ++col) {
          const auto start = times.begin() + 2 * col * upper.config().cells_per_column;
          const auto end = start + 2 * upper.config().cells_per_column;
          if (std::find(start, end, upper.timestep()) != end) prediction.push_back(col);
        }
      }
      Set pool;
      for (int col = 0; col < c.columns; ++col) if (counts[col] >= 2) pool.push_back(col);
      Set cell_pool;
      for (int j = 0; j < int(cell_counts.size()); ++j)
        if (cell_counts[j] >= 2) cell_pool.push_back(j);
      if (pass == train) {
        refs[id] = pool;
        cell_refs[id] = cell_pool;
      }
      if (pass > train) {
        ++trials;
        active_forecast += from_active == id;
        active_joint += from_active == id && identify(cell_pool, cell_refs) == id;
        nonempty += !pool.empty();
        bool correct = identify(pool, refs) == id;
        recognised += correct;
        guesses += guess >= 0;
        forecast_hits += guess == id;
        joint += correct && guess == id;
      }
    }
  }
  for (int x : {c.bits,c.columns,c.winners,c.length,c.count,c.shared,c.repeats,c.noise,c.seed,
                int(pooling),words,spatial_hits,within,retained,boundaries,across,actual,predicted,
                hits,bursts,trials,nonempty,recognised,guesses,forecast_hits,joint})
    std::cout << x << ' ';
  std::cout << active_forecast << ' ' << active_joint << recognition << std::endl;
}
}  // namespace

int main() {
  std::cout << "bits columns winners length patterns shared repeat noise seed pooling words spatial "
               "within retained boundaries across actual predicted hits bursts trials nonempty recognised guesses forecast joint active_forecast active_joint added found false_alarms new_bursts continued_bursts transitions burst_free\n";
  for (auto c : std::vector<Case>{
      {64,96,6,6,4,0,0,0,3413}, {128,128,8,8,4,0,0,0,6301},
      {128,128,8,8,4,5,0,0,6301}, {128,256,8,8,4,5,0,0,6301},
      {128,256,16,8,4,5,0,0,6301}, {256,192,12,10,6,6,1,0,8101},
      {256,192,12,10,6,6,1,1,8101}, {512,384,24,16,8,10,0,0,10949}})
    for (bool pooling : {false, true}) run(c, pooling);
}
